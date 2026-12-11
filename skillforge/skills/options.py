"""Temporally extended execution of a capability ("option"): ONE definition, shared by evaluation and (later) hybrid training.

Single-step execution (skills/hybrid.py, STEPS_PER_SELECTION = 1) is unchanged and stays the default everywhere. This module only defines what it means to
execute a capability for several steps once something (a policy, or an evaluator at a branch state) has decided to START it:

    the capability is asked again before EVERY primitive step and keeps control while it returns a usable action;
    it ends at the first of
        capability_none   it returned None: its own termination condition (the existing skill contract; nothing new to write)
        masked            its action is not allowed by the primitive action mask (the step is not executed)
        error             it raised a runtime error (the step is not executed)
        life_lost         a life was lost in the step just executed        (interruption by the environment)
        level_clear       a level was cleared in the step just executed    (interruption by the environment)
        episode_end       the episode terminated or was truncated           (interruption by the environment)
        max_steps         it has executed max_steps primitive steps        (bounded duration)

There is no initiation rule here: when to start is decided by the caller (a learned policy in a hybrid agent). Rewards of the executed steps are
accumulated as the discounted sum the policy would receive for one decision, R = sum_k gamma^k r_k, with k = 0 for the first step; the decision's
bootstrap discount is gamma^steps (see OptionExecution.discount).

With max_steps = 1 this is exactly single-step execution: one action when the capability is usable, then control returns.

Difference from the evaluation `commit` window of the specialist and PPO-relative protocols (reference.ReferenceRunner.play): there the skill is retried
in every step of the window and the policy fills the steps in which it returns None; here the first unusable result ENDS the execution."""

VERSION = "option-v1"
TERMINATIONS = ("capability_none", "masked", "error", "life_lost", "level_clear", "episode_end", "max_steps")


class OptionExecution:
    """Book-keeping of one execution. Use: `a = ex.decide(result)`; if `a is None` the execution is over (ex.reason says why); otherwise step the
    environment with `a` and call `ex.record(reward, life_lost, level_cleared, done)`; `ex.active` turns False when it ends."""

    def __init__(self, max_steps, gamma=1.0):
        if int(max_steps) < 1:
            raise ValueError("max_steps must be >= 1")
        self.max_steps, self.gamma = int(max_steps), float(gamma)
        self.active, self.steps, self.reason = True, 0, None
        self.reward, self.discounted_reward, self.actions = 0.0, 0.0, []

    def _stop(self, reason):
        self.active, self.reason = False, reason
        return None

    def decide(self, result):
        """The action to execute now (int), or None when the execution is over. `result` is the capability's SkillResult in the current state."""
        if not self.active:
            return None
        if result.error_kind:
            return self._stop("error")
        if result.action is None:
            return self._stop("capability_none")
        if result.masked:
            return self._stop("masked")
        return int(result.action)

    def record(self, reward, life_lost=False, level_cleared=False, done=False):
        """After the environment executed the decided action."""
        if not self.active:
            raise RuntimeError("record() after the execution ended")
        self.discounted_reward += (self.gamma ** self.steps) * float(reward)
        self.reward += float(reward)
        self.steps += 1
        if life_lost:
            self._stop("life_lost")
        elif level_cleared:
            self._stop("level_clear")
        elif done:
            self._stop("episode_end")
        elif self.steps >= self.max_steps:
            self._stop("max_steps")

    @property
    def discount(self):
        """gamma ** steps: the discount of the value after this execution for the decision that started it (SMDP)."""
        return self.gamma ** self.steps

    def summary(self):
        return {"steps": self.steps, "reason": self.reason, "reward": round(self.reward, 4), "discounted_reward": round(self.discounted_reward, 4),
                "max_steps": self.max_steps, "version": VERSION}


def run_option(decide_result, step, max_steps, gamma=1.0):
    """Execute one option with callables: decide_result() -> SkillResult for the current state; step(action) -> (reward, life_lost, level_cleared, done).
    Returns the OptionExecution (its summary() and the executed actions)."""
    ex = OptionExecution(max_steps, gamma)
    while ex.active:
        a = ex.decide(decide_result())
        if a is None:
            break
        reward, life_lost, level_cleared, done = step(a)
        ex.actions.append(a)
        ex.record(reward, life_lost, level_cleared, done)
    return ex
