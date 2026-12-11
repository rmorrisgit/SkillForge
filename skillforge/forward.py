"""Bounded forward simulation for PREDICTIVE capabilities. Environment independent: no game vocabulary here. EXPERIMENTAL; not part of the production skill API.

Division of labour (docs/research/PREDICTIVE_HEADROOM.md section 6):

  infrastructure (this module + an environment's ForwardModel)       a capability (a scoring function, possibly written by an LLM)
  -----------------------------------------------------------       -------------------------------------------------------------
  enumerate the legal first actions                                  decide which outcomes are desirable
  restore an unchanged start state into a PRIVATE simulator          balance competing objectives
  simulate bounded trajectories under a continuation policy          compare candidates, recommend an action
  enforce a computational budget                                     optionally say when it applies
  return reproducible, FACTUAL outcome information (no judgement)

The live environment is never stepped: the caller passes a snapshot of it (read-only), and every candidate runs in a simulator the infrastructure owns. The same snapshot, continuation
and budget always give the same outcomes. The infrastructure contains no gameplay solution: an outcome is a dictionary of measured facts ("resources lost", "items collected", "distance
to the nearest threat"), and what to do with the facts is the capability's score function.

The continuation policy (what is assumed to happen after the first action) is a first-class, explicit choice, because predictions are only as good as that assumption
(docs/research/ADVANCED_CAPABILITY_FEASIBILITY.md section P7)."""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field


class BudgetExceeded(RuntimeError):
    pass


@dataclass(frozen=True)
class Budget:
    horizon: int = 20                 # simulated decisions per candidate, the first action included
    max_steps: int = 400              # simulated decisions per lookahead() call over all candidates; refused up front, never silently exceeded

    def check(self, candidates, horizon=None):
        need = candidates * (self.horizon if horizon is None else horizon)
        if need > self.max_steps:
            raise BudgetExceeded(f"{candidates} candidates x horizon {self.horizon if horizon is None else horizon} = {need} simulated steps exceeds the budget of {self.max_steps}")


@dataclass
class Outcome:
    action: int
    facts: dict
    steps: int
    terminal: bool                    # the branch ended before the horizon (a threshold event or the end of the game)
    continuation: str = ""


class ForwardModel(ABC):
    """A private simulator of one environment. Implemented by an environment adapter (the *_forward.py modules under skillforge/adapters/)."""
    n_actions = 0
    neutral_action = 0                # the action that keeps the current course (what a continuation "heading" plays)

    @abstractmethod
    def load(self, state):
        """Put the private simulator in `state`: either a snapshot of the LIVE environment (starts a fresh trajectory record), or a token returned by save() (continues
        the trajectory record that save() captured)."""

    @abstractmethod
    def save(self):
        """An opaque token for the PRIVATE simulator's current state and the trajectory recorded so far (for tree search). Immutable."""

    @abstractmethod
    def candidates(self):
        """The legal first actions in the loaded state (what the policy's mask would allow), in a fixed order."""

    @abstractmethod
    def step(self, action):
        """Advance the private simulator by one decision. Returns True when the branch is over (the environment's own terminal event for the outcome being measured)."""

    @abstractmethod
    def outcome(self):
        """Factual measurements of the trajectory since load(), as a dict of numbers. No judgement about good or bad."""

    @abstractmethod
    def observe(self):
        """The current private state in the form a continuation policy consumes (environment specific)."""

    def controller_action(self):
        """The environment's built-in scripted controller's action in the current private state, if it has one."""
        raise NotImplementedError

    def close(self):
        pass


# -- continuation policies: callables model -> action, with a name
class Continuation:
    name = "continuation"

    def reset(self):
        pass

    def __call__(self, model):
        raise NotImplementedError


class Heading(Continuation):
    """Keep the current course: the neutral action every step."""
    name = "heading"

    def __call__(self, model):
        return model.neutral_action


class Controller(Continuation):
    """The environment's scripted controller."""
    name = "controller"

    def __call__(self, model):
        return model.controller_action()


class Sequence(Continuation):
    """A fixed short sequence of actions, then `then` (default: heading)."""

    def __init__(self, actions, then=None):
        self.actions, self.then, self.i = list(actions), then or Heading(), 0
        self.name = f"sequence{self.actions}+{self.then.name}"

    def reset(self):
        self.i = 0
        self.then.reset()

    def __call__(self, model):
        if self.i < len(self.actions):
            a = self.actions[self.i]
            self.i += 1
            return a
        return self.then(model)


class External(Continuation):
    """Any policy given as fn(observation) -> action, for example a frozen reference policy. `name` should say which."""

    def __init__(self, fn, name="external"):
        self.fn, self.name = fn, name

    def __call__(self, model):
        return self.fn(model.observe())


def _run(model, snapshot, first_action, continuation, horizon):
    model.load(snapshot)
    continuation.reset()
    done = model.step(first_action)
    steps = 1
    while not done and steps < horizon:
        done = model.step(continuation(model))
        steps += 1
    return Outcome(first_action, model.outcome(), steps, done, continuation.name)


def lookahead(model, snapshot, continuation, budget=Budget(), candidates=None):
    """One Outcome per candidate first action (default: every legal action), each simulated for up to budget.horizon decisions with `continuation` after the first.
    Raises BudgetExceeded before simulating anything when the cost would exceed the budget. The live environment is never touched."""
    if candidates is None:
        model.load(snapshot)
        candidates = model.candidates()
    candidates = list(candidates)
    budget.check(len(candidates))
    return [_run(model, snapshot, a, continuation, budget.horizon) for a in candidates]


def choose(outcomes, score):
    """The action with the highest score(facts); ties go to the earlier candidate (a fixed order), so the choice is deterministic. Returns (action, scores)."""
    scores = [float(score(o.facts)) for o in outcomes]
    best = max(range(len(outcomes)), key=lambda i: (scores[i], -i))
    return outcomes[best].action, scores


@dataclass
class _Node:
    state: object
    first: int
    n: int
    done: bool
    score: float


def tree_search(model, snapshot, continuation, score, depth=2, width=3, budget=Budget()):
    """Bounded beam search over the first `depth` decisions: every kept node is expanded by every legal action, the best `width` partial trajectories by score(facts) are
    kept (ties: earlier expansion), and the survivors are finished with `continuation` up to budget.horizon decisions. Returns (best first action, {first action: best
    score reached}, simulated steps, truncated). It stops expanding (truncated = True) instead of exceeding budget.max_steps. Nodes are model.save() tokens, which carry the
    trajectory recorded so far, so facts are cumulative over the whole path."""
    spent, truncated, leaves = 0, False, {}
    beam = [_Node(snapshot, None, 0, False, 0.0)]
    for _ in range(depth):
        children = []
        for node in beam:
            model.load(node.state)
            for a in model.candidates():
                if spent >= budget.max_steps:
                    truncated = True
                    break
                model.load(node.state)
                done = model.step(a)
                spent += 1
                children.append(_Node(model.save(), node.first if node.first is not None else a, node.n + 1, done, float(score(model.outcome()))))
        if not children:
            break
        children.sort(key=lambda c: -c.score)                        # stable sort: equal scores keep the expansion order
        kept = children[:width]
        for c in kept:
            if c.done:
                leaves[c.first] = max(leaves.get(c.first, float("-inf")), c.score)
        beam = [c for c in kept if not c.done]
        if not beam:
            break
    for node in beam:
        model.load(node.state)
        continuation.reset()
        for _ in range(budget.horizon - node.n):
            if spent >= budget.max_steps:
                truncated = True
                break
            done = model.step(continuation(model))
            spent += 1
            if done:
                break
        leaves[node.first] = max(leaves.get(node.first, float("-inf")), float(score(model.outcome())))
    best = max(leaves, key=lambda k: (leaves[k], -k)) if leaves else None
    return best, leaves, spent, truncated

@dataclass
class PredictiveCapability:
    """A capability = how to evaluate outcomes. `score(facts) -> float` is the part an LLM (or a human) writes; `applies(facts_now) -> bool` is an optional gate on the
    current state's own facts (default: always). The infrastructure supplies the simulation; PPO decides whether and when to select the recommendation."""
    name: str
    score: object
    continuation: Continuation
    budget: Budget = field(default_factory=Budget)
    applies: object = None
    origin: str = "human_reference"                 # traceability: never presented as an autonomous discovery unless it was one

    def recommend(self, model, snapshot):
        """(action or None, scores). None when the capability does not apply or has no legal candidate."""
        outcomes = lookahead(model, snapshot, self.continuation, self.budget)
        if not outcomes:
            return None, []
        if self.applies is not None and not self.applies(outcomes):
            return None, []
        return choose(outcomes, self.score)
