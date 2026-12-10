"""Environment wrappers for a controlled hybrid-PPO pilot. Nothing here trains; it fixes what the pilot needs and tests pin it.

HybridActions   Discrete(5 + N) policy actions over a FROZEN skill manifest. Index i < 5 is the primitive action i, index 5 + k runs skill k for ONE
                primitive step (the skill's action in the current state). One policy decision is one environment step, so primitive-step budgets of
                standard and hybrid runs are identical and there are no temporally extended actions. Availability (the skill applies and its action is
                allowed by the primitive action mask) and the executed action come from one evaluation per state (hybrid.Resolution), so the mask and the
                behaviour cannot disagree. action_masks() returns the 5 + N mask for MaskablePPO. Observations, rewards, the info dict and the
                primitive stationary-only mask are those of the underlying environment; the wrapper is outermost before Monitor.
TimerFeatures   INFORMATION CONTROL. Adds one observation key, "timers", with the engine timing facts the skill API exposes (frightened time left per ghost,
                level duration, scatter/chase clock, ghosts eaten with this pellet), so standard PPO can see what skills see. features_v2 itself is unchanged.

Controlled comparison (docs/HYBRID_PILOT.md): A standard MaskablePPO; B hybrid MaskablePPO with the frozen manifest; C standard MaskablePPO with
TimerFeatures (the same information as the skills, no extra actions); D hybrid with a manifest of skills that were not selected for the task
(a decoy: extra actions without task-relevant behaviour). B - A mixes "skill actions" and "timing information through the mask"; B - C removes the
information; C - A is the effect of information alone."""
import gymnasium as gym
import numpy as np
from gymnasium import spaces

from skillforge.skills.api import scatter_chase_phase
from skillforge.skills.hybrid import HybridActionSpace, SelectionTelemetry
from skillforge.skills.library import Library, load_manifest

TIMER_FEATURES = 7


def timer_vector(timers):
    left, total, round_ticks, eaten = timers[:4], max(int(timers[4]), 1), int(timers[5]), int(timers[6])
    _, until = scatter_chase_phase(round_ticks)
    return np.array([min(v / total, 1.0) for v in left] + [min(total / 360.0, 1.0), 1.0 if until < 0 else min(until, 1200) / 1200.0, eaten / 4.0], dtype=np.float32)


class TimerFeatures(gym.ObservationWrapper):
    def __init__(self, env):
        super().__init__(env)
        self.observation_space = spaces.Dict({**env.observation_space.spaces, "timers": spaces.Box(0.0, 1.0, (TIMER_FEATURES,), np.float32)})

    def observation(self, obs):
        return {**obs, "timers": timer_vector(self.env.unwrapped.timers())}


class SkillAvailabilityFeatures(gym.Wrapper):
    """INFORMATION CONTROL (capability_v1, arm C_info). The policy keeps the 5 primitive actions and its primitive mask. One observation key,
    "skill_availability", holds one bit per manifest skill: whether the skill applies (and its action is allowed) in the CURRENT state. These are exactly the
    bits a hybrid policy could infer from the mask, given as features instead, with no extra actions. The skills are never executed on the policy's behalf."""
    def __init__(self, env, space):
        super().__init__(env)
        self.space = space
        n = space.size - space.n_primitive
        self.observation_space = spaces.Dict({**env.observation_space.spaces, "skill_availability": spaces.Box(0.0, 1.0, (n,), np.float32)})
        self._bits = np.zeros(n, np.float32)
        self.simulator = None

    def _observe(self, obs, info):
        from skillforge.envs import raw_observation
        res = self.space.resolve(raw_observation(self.env), int(info["ticks"]), self.env.unwrapped.timers(), sim=_sim_context(self))
        self._bits = np.array([float(m) for m in res.mask[self.space.n_primitive:]], dtype=np.float32)
        return {**obs, "skill_availability": self._bits}

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        return self._observe(obs, info), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        info["skill_availability"] = [bool(b) for b in self._bits]       # the bits the policy saw BEFORE this step
        return self._observe(obs, info), reward, terminated, truncated, info

    def close(self):
        if self.simulator is not None:
            self.simulator.close()
            self.simulator = None
        super().close()


def _sim_context(wrapper):
    """A SimContext of the live env for one decision, or None when the space has no predictive capability. The simulator (a private PacmanEnv)
    is created on first use; the live env is only snapshotted (read-only), never stepped or restored."""
    if not wrapper.space.needs_simulation:
        return None
    if wrapper.simulator is None:
        from skillforge.predictive.simulator import Simulator
        wrapper.simulator = Simulator(mask_mode=wrapper.space.mask_mode)
    from skillforge.predictive.simulator import SimContext
    return SimContext(wrapper.simulator, live=wrapper.env.unwrapped)


class HybridActions(gym.Wrapper):
    def __init__(self, env, space):
        super().__init__(env)
        self.space = space
        self.action_space = spaces.Discrete(space.size)
        self.telemetry = SelectionTelemetry(space)
        self._resolution = None
        self.simulator = None

    def _resolve(self, info):
        from skillforge.envs import raw_observation
        self._resolution = self.space.resolve(raw_observation(self.env), int(info["ticks"]), self.env.unwrapped.timers(), sim=_sim_context(self))

    def close(self):
        if self.simulator is not None:
            self.simulator.close()
            self.simulator = None
        super().close()

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        self.telemetry.new_episode()
        self._resolve(info)
        return obs, info

    def step(self, action):
        resolved = self.telemetry.record(self._resolution, int(action))      # ValueError when the policy picked a masked action
        obs, reward, terminated, truncated, info = self.env.step(resolved.primitive_action)
        info["hybrid_action"], info["hybrid_kind"] = resolved.index, resolved.kind
        info["primitive_action"] = resolved.primitive_action                      # what the engine executed (equals hybrid_action for a primitive selection)
        info["hybrid_available"] = [bool(m) for m in self._resolution.mask]    # availability at the moment of the selection (before this step)
        self._resolve(info)
        return obs, reward, terminated, truncated, info

    def action_masks(self):
        return self._resolution.mask


def hybrid_wrappers(venv):
    """The HybridActions wrappers inside a (possibly VecNormalize-wrapped) DummyVecEnv."""
    from stable_baselines3.common.vec_env import VecEnvWrapper
    while isinstance(venv, VecEnvWrapper):
        venv = venv.venv
    return [h for h in (find_hybrid(e) for e in venv.envs) if h is not None]


def collect_telemetry(venv):
    """Summary of the selection and availability telemetry of every environment of a vector env, or None for a non-hybrid run."""
    hs = hybrid_wrappers(venv)
    return SelectionTelemetry.merged([h.telemetry for h in hs]).summary() if hs else None


def reset_telemetry(venv):
    for h in hybrid_wrappers(venv):
        h.telemetry = SelectionTelemetry(h.space)


def find_hybrid(env):
    while isinstance(env, gym.Wrapper):
        if isinstance(env, HybridActions):
            return env
        env = env.env
    return None


def build_space(cfg):
    """HybridActionSpace of cfg["hybrid"] (a frozen manifest in a library), or None when the run is not hybrid."""
    h = cfg.get("hybrid") or {}
    if not h.get("manifest"):
        return None
    from skillforge.config import mask_mode
    manifest = load_manifest(h["manifest"])
    library = Library(h["library"])
    if manifest.get("tier") == "experimental":
        from skillforge.skills.experimental import ExperimentalLibrary
        library = ExperimentalLibrary(h["library"])
    return HybridActionSpace.from_manifest(manifest, library, mask_mode=mask_mode(cfg) if mask_mode(cfg) != "none" else "stationary",
                                           allow_non_production=bool(h.get("allow_non_production")), allow_experimental=bool(h.get("allow_experimental")))
