"""Predictive capabilities in the restricted skill language: a scoring function over simulated outcomes, wrapped in a fixed skeleton.

The author (an LLM or a human) writes only how to JUDGE simulated futures:

    HORIZON = 20                      # optional: steps simulated per legal action (1..60; default 20)
    CONTINUATION = "controller"       # optional: policy after the first step: controller | keep | hunt (default controller)
    PARAM_W = 3                       # optional tunable parameters (discovery/params.py), as for any skill
    PARAM_W_MIN = 0
    PARAM_W_MAX = 10

    def applies(state):               # optional: when False the capability is not applicable (and nothing is simulated)
        return True

    def score(state, outcome):        # REQUIRED: a number (larger is better) or None (this action is not acceptable)
        ...

compose() adds the marker `CAPABILITY_KIND = "predictive"`, the defaults that are missing and the standard `skill(state)` skeleton:
it enumerates the legal primitive actions through predict(state, HORIZON, CONTINUATION) (skillforge.predictive.simulator), scores each
outcome, and returns the legal action with the highest score (ties: the lower action id, NOOP first) or None when every score is None.
The result is an ordinary skill source: one call returns one primitive action for one step, so the single-step capability contract,
the validator, the fingerprints, the parameter search, the library hashes and the hybrid action space all apply unchanged.

Only sources carrying the marker are compiled with predict(); reactive skills compile exactly as before and cannot reach the simulator.
predict() charges PREDICT_STEP_COST interpreter steps per simulated step it requests (horizon x legal actions), cached or not, so the
interpreter cost of a capability is a deterministic function of the state."""
import ast
import re

from skillforge.predictive import simulator as sim_mod
from skillforge.skills.api import StateHost
from skillforge.skills.helpers import BUILTINS
from skillforge.skills.lang import UNDOCUMENTED_OUTCOME_FIELDS, Rec, SkillRuntimeError, builtin, compile_program
from skillforge.skills.runtime import CompiledSkill

KIND_LINE = 'CAPABILITY_KIND = "predictive"'
PREDICT_STEP_COST = 4
_KIND_RE = re.compile(r'^CAPABILITY_KIND\s*=\s*["\']predictive["\']\s*(#.*)?$', re.M)

DEFAULT_APPLIES = '''\
def applies(state):
    return True
'''

WRAPPER = '''\
def skill(state):
    if not applies(state):
        return None
    best = None
    best_value = None
    for outcome in predict(state, HORIZON, CONTINUATION):
        value = score(state, outcome)
        if value is None:
            continue
        if best_value is None or value > best_value:
            best = outcome.action
            best_value = value
    return best
'''


class ComposeError(ValueError):
    def __init__(self, problems):
        super().__init__("; ".join(problems))
        self.problems = list(problems)


def is_predictive(source):
    return isinstance(source, str) and bool(_KIND_RE.search(source.replace("\r\n", "\n")))


@builtin
def predict(it, state, horizon, continuation):
    """Simulated outcomes of every legal primitive action from the current state: a tuple of outcome records in action order."""
    if not isinstance(state, Rec) or not isinstance(state._host, StateHost):
        raise SkillRuntimeError("bad_argument", "predict(): first argument must be the state")
    ctx = state._host.sim
    if ctx is None:
        raise SkillRuntimeError("no_simulator", "predict(): this state has no simulator attached (predictive capabilities need the live game)")
    if type(horizon) is not int or not 1 <= horizon <= ctx.simulator.max_horizon:
        raise SkillRuntimeError("bad_argument", f"predict(): horizon must be an int in 1..{ctx.simulator.max_horizon}, got {horizon!r}")
    if continuation not in sim_mod.CONTINUATIONS:
        raise SkillRuntimeError("bad_argument", f"predict(): continuation must be one of {sim_mod.CONTINUATIONS}, got {continuation!r}")
    it.charge(PREDICT_STEP_COST * horizon * len(state.get("legal_actions")))
    try:
        outs = ctx.outcomes(horizon, continuation)
    except sim_mod.SimulationBudgetExceeded as e:
        raise SkillRuntimeError("budget", f"predict(): {e}")
    return tuple(OutcomeRec(o) for o in outs)


@builtin
def future_groups(it, state, horizon, continuation):
    """tie-abstain-v2 skeleton only (skillforge/predictive/ties.py): for each primitive action id 0..4, the lowest legal action id whose simulated
    future is VERIFIED identical to that action's (SimContext.future_groups), or None for an action that is not legal. Charges PREDICT_STEP_COST
    per replayed step (min(horizon, VERIFY_STEPS) x legal actions)."""
    if not isinstance(state, Rec) or not isinstance(state._host, StateHost):
        raise SkillRuntimeError("bad_argument", "future_groups(): first argument must be the state")
    ctx = state._host.sim
    if ctx is None:
        raise SkillRuntimeError("no_simulator", "future_groups(): this state has no simulator attached")
    if type(horizon) is not int or not 1 <= horizon <= ctx.simulator.max_horizon:
        raise SkillRuntimeError("bad_argument", f"future_groups(): horizon must be an int in 1..{ctx.simulator.max_horizon}, got {horizon!r}")
    if continuation not in sim_mod.CONTINUATIONS:
        raise SkillRuntimeError("bad_argument", f"future_groups(): continuation must be one of {sim_mod.CONTINUATIONS}, got {continuation!r}")
    it.charge(PREDICT_STEP_COST * min(horizon, sim_mod.VERIFY_STEPS) * len(state.get("legal_actions")))
    try:
        groups = ctx.future_groups(horizon, continuation)
    except sim_mod.SimulationBudgetExceeded as e:
        raise SkillRuntimeError("budget", f"future_groups(): {e}")
    return tuple(groups.get(a) for a in range(5))


class OutcomeRec(Rec):
    """An outcome record: readable in full, but a 'no field' error lists only the fields of the plain outcome table."""
    UNLISTED = UNDOCUMENTED_OUTCOME_FIELDS


PREDICTIVE_BUILTINS = {**BUILTINS, "predict": predict, "future_groups": future_groups}
PREDICTIVE_KNOWN = frozenset(PREDICTIVE_BUILTINS)


def compile_predictive(source):
    skill = CompiledSkill(source, compile_program(source, PREDICTIVE_BUILTINS, PREDICTIVE_KNOWN), PREDICTIVE_BUILTINS)
    skill.kind = "predictive"
    skill.settings = settings(source)
    return skill


def _literal(node):
    try:
        return ast.literal_eval(node)
    except (ValueError, SyntaxError):
        return None


def settings(source):
    """(horizon, continuation) a predictive source declares (defaults where it does not)."""
    h, c = sim_mod.DEFAULT_HORIZON, sim_mod.DEFAULT_CONTINUATION
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return {"horizon": h, "continuation": c}
    for n in tree.body:
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
            if n.targets[0].id == "HORIZON":
                h = _literal(n.value)
            elif n.targets[0].id == "CONTINUATION":
                c = _literal(n.value)
    return {"horizon": h, "continuation": c}


def compose(score_source):
    """The complete predictive skill source for a scoring-function source. Idempotent: a composed source composes to itself, because the
    marker and a top-level `skill` function are removed first (`skill` is always the standard skeleton). Raises ComposeError."""
    text = score_source.replace("\r\n", "\n").replace("\r", "\n")
    try:
        tree = ast.parse(text)
    except SyntaxError as e:
        raise ComposeError([f"the code does not parse: {e.msg} (line {e.lineno})"])
    lines = text.split("\n")
    drop, names, problems = set(), {}, []
    for n in tree.body:
        if isinstance(n, ast.FunctionDef) and n.name == "skill":
            drop.update(range(n.lineno - 1 - len(n.decorator_list), n.end_lineno))
        elif isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "CAPABILITY_KIND":
            drop.update(range(n.lineno - 1, n.end_lineno))
        elif isinstance(n, ast.FunctionDef):
            names[n.name] = n
        elif isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
            names[n.targets[0].id] = n
    fn = names.get("score")
    if not isinstance(fn, ast.FunctionDef):
        problems.append("define `def score(state, outcome):` returning a number (larger is better) or None")
    elif len(fn.args.args) != 2:
        problems.append("score must take exactly two parameters: (state, outcome)")
    if "applies" in names and not (isinstance(names["applies"], ast.FunctionDef) and len(names["applies"].args.args) == 1):
        problems.append("applies must be a function of one parameter: def applies(state):")
    if "predict" in names:
        problems.append("do not define `predict`: it is provided (the simulator)")
    if "HORIZON" in names:
        h = _literal(names["HORIZON"].value) if isinstance(names["HORIZON"], ast.Assign) else None
        if type(h) is not int or not 1 <= h <= sim_mod.MAX_HORIZON:
            problems.append(f"HORIZON must be an int literal in 1..{sim_mod.MAX_HORIZON}")
    if "CONTINUATION" in names:
        c = _literal(names["CONTINUATION"].value) if isinstance(names["CONTINUATION"], ast.Assign) else None
        if c not in sim_mod.CONTINUATIONS:
            problems.append(f"CONTINUATION must be one of {list(sim_mod.CONTINUATIONS)}")
    if problems:
        raise ComposeError(problems)
    body = "\n".join(l for i, l in enumerate(lines) if i not in drop).strip("\n")
    body = re.sub(r"\n{3,}", "\n\n", body)
    defaults = []
    if "HORIZON" not in names:
        defaults.append(f"HORIZON = {sim_mod.DEFAULT_HORIZON}")
    if "CONTINUATION" not in names:
        defaults.append(f'CONTINUATION = "{sim_mod.DEFAULT_CONTINUATION}"')
    parts = [("\n".join(defaults) + "\n\n" if defaults else "") + body]
    if "applies" not in names:
        parts.append(DEFAULT_APPLIES.strip("\n"))
    parts.append(WRAPPER.strip("\n"))
    return KIND_LINE + "\n" + "\n\n".join(parts) + "\n"


def scoring_part(source):
    """A composed source without the marker line and the standard skeleton: the part an author writes (shown to a programmer as previous code)."""
    text = source.replace("\r\n", "\n")
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return text
    lines = text.split("\n")
    drop = set()
    for n in tree.body:
        if (isinstance(n, ast.FunctionDef) and n.name == "skill") or (isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name)
                                                                     and n.targets[0].id == "CAPABILITY_KIND"):
            drop.update(range(n.lineno - 1, n.end_lineno))
    return re.sub(r"\n{3,}", "\n\n", "\n".join(l for i, l in enumerate(lines) if i not in drop)).strip("\n") + "\n"
