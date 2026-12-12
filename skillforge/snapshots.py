"""Snapshots of a WRAPPED environment: the native game state plus the Python-side state of every wrapper that influences what the next step returns.

Two different things are called "restoring an environment":
  native restore   PacmanEnv.restore_state(snapshot): the game (positions, timers, RNG, pellets, score, lives, level, ghost modes) is exactly as it was. Complete for the game.
  wrapped restore  this module: additionally the state that lives in the wrappers of skillforge.envs.make_env. Native restore alone is NOT enough for a training-equivalent
                   environment, for these measured reasons (tests/test_snapshot_layers.py):
                     RewardObjective.last   the previous score/dots/level/lives; after a native-only restore the first step's reward and reward_terms are computed against
                                            the state of whatever was played before the restore, so the first reward is wrong (typically by a whole level of pellets).
                     TimeLimit elapsed      the step counter that truncates the episode; a restored branch would otherwise be truncated at the wrong step.
                     NoopStart.noops        reported as info["noop_start"] only.
                     Monitor                the running episode's reward list (episode statistics).
                     HybridActions / SkillAvailabilityFeatures   the cached skill resolution/bits describe the OLD state until recomputed; recomputed here.
                     FeaturesV2.raw_obs     the cached raw observation that raw_observation(env) returns; recomputed here.
                   NOT restored: selection telemetry of HybridActions (a counterfactual branch should not pollute training telemetry), Monitor's completed-episode history,
                   the policy's own state (PPO has none between steps; recurrent policies would).
An unknown wrapper class raises UnsupportedWrapper instead of being silently skipped, so a new stateful wrapper cannot make a restore quietly wrong."""
from dataclasses import dataclass

import gymnasium as gym


class UnsupportedWrapper(TypeError):
    pass


@dataclass(frozen=True)
class WrappedSnapshot:
    native: object             # pacman_gym.Snapshot (PacmanEnv.save_state)
    wrappers: tuple            # ((class name, state), ...) outermost first


def _chain(env):
    """Wrappers from the outermost down to (not including) the PacmanEnv, then the PacmanEnv."""
    out = []
    while isinstance(env, gym.Wrapper):
        out.append(env)
        env = env.env
    return out, env


def _monitor_get(w):
    return {"rewards": list(w.rewards), "needs_reset": bool(w.needs_reset)}


def _monitor_set(w, s):
    w.rewards, w.needs_reset = list(s["rewards"]), s["needs_reset"]


# class name -> (capture, apply). Stateless wrappers are listed with None: their output is recomputed from the observation.
_STATE = {
    "NoopStart": (lambda w: w.noops, lambda w, s: setattr(w, "noops", s)),
    "CurriculumStart": None,                 # training-only reset starts (skillforge/curriculum.py): steps pass through; its RNG only affects the next reset
    "RewardObjective": (lambda w: w.snapshot_state(), lambda w, s: w.restore_state(s)),    # w.last alone unless an optional reward term is active
    "TimeLimit": (lambda w: w._elapsed_steps, lambda w, s: setattr(w, "_elapsed_steps", s)),
    "Monitor": (_monitor_get, _monitor_set),
    "FeaturesV2": None, "TimerFeatures": None, "ActionMasker": None, "HybridActions": None, "SkillAvailabilityFeatures": None,
}


def capture(env):
    """Snapshot of a wrapped env (single env, not a VecEnv). Does not change the game or the wrappers."""
    wrappers, pe = _chain(env)
    out = []
    for w in wrappers:
        name = type(w).__name__
        if name not in _STATE:
            raise UnsupportedWrapper(f"wrapper {name} has no snapshot rule: add it to skillforge/snapshots.py (state it carries must be captured or declared stateless)")
        rule = _STATE[name]
        out.append((name, rule[0](w) if rule else None))
    return WrappedSnapshot(pe.save_state(), tuple(out))


def restore(env, snap):
    """Restore the game and the wrappers' state; returns (observation, info) as the outermost wrapper would have produced them after the step that created the snapshot
    (info is the base info plus noop_start when a NoopStart wrapper is present)."""
    wrappers, pe = _chain(env)
    if [n for n, _ in snap.wrappers] != [type(w).__name__ for w in wrappers]:
        raise UnsupportedWrapper("the snapshot was taken from a different wrapper stack")
    obs, info = pe.restore_state(snap.native)
    for w, (name, state) in zip(reversed(wrappers), reversed(snap.wrappers)):          # inner to outer, like a step
        rule = _STATE[name]
        if rule:
            rule[1](w, state)
        if name == "NoopStart":
            info = dict(info, noop_start=state)
        if isinstance(w, gym.ObservationWrapper):
            obs = w.observation(obs)
        elif name == "SkillAvailabilityFeatures":
            obs = w._observe(obs, info)
        elif name == "HybridActions":
            w._resolve(info)
            obs = w._augment(obs)                 # the skill-aware observation key (hybrid.skill_obs); a no-op when the option is off
    return obs, info
