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


# ---- optional skill-aware observation (hybrid.skill_obs; off by default, so earlier runs keep their observation space and training hash) ----------
# Per skill k, in action order: [available, one-hot(5) of the primitive action it would play] (6 numbers). With hybrid.skill_obs_outcomes, 4 more
# numbers per skill describe the simulated future of THAT action, read from the predictive cache the skill itself filled while it was resolved
# (no extra simulation; zeros for reactive skills and unavailable ones): [life lost, pellets eaten / 20, escape room (end_safe_tiles) / 60,
# ghosts eaten / 4], each clipped to [0, 1]. The policy still chooses freely: nothing here selects, rewards or forbids a skill.
SKILL_OBS_KEY = "skill_obs"
SKILL_OBS_BASE = 6
SKILL_OBS_OUTCOME_FIELDS = (("life_lost", 1.0), ("pellets_eaten", 20.0), ("end_safe_tiles", 60.0), ("ghosts_eaten", 4.0))


def skill_obs_size(space, outcomes):
    return space.n_skills * (SKILL_OBS_BASE + (len(SKILL_OBS_OUTCOME_FIELDS) if outcomes else 0))


def skill_obs_vector(space, resolution, sim, outcomes):
    """The skill-aware observation of one resolved state (see SKILL_OBS_* above). `sim` is the SimContext the skills were resolved with (or None)."""
    width = SKILL_OBS_BASE + (len(SKILL_OBS_OUTCOME_FIELDS) if outcomes else 0)
    v = np.zeros(space.n_skills * width, np.float32)
    cache = getattr(sim, "_cache", None) or {}
    for k, r in enumerate(resolution.results):
        if not r.usable:
            continue
        base = k * width
        v[base] = 1.0
        v[base + 1 + int(r.action)] = 1.0
        if outcomes:
            skill = space.skills[k]
            st = getattr(skill, "settings", None)
            if getattr(skill, "kind", "") != "predictive" or not st:
                continue
            outs = cache.get((int(st["horizon"]), st["continuation"]))
            o = next((x for x in (outs or ()) if int(x["action"]) == int(r.action)), None)
            if o is None:
                continue
            for j, (field, scale) in enumerate(SKILL_OBS_OUTCOME_FIELDS):
                v[base + SKILL_OBS_BASE + j] = float(np.clip(float(o.get(field) or 0) / scale, 0.0, 1.0))
    return v


def _with_skill_obs_space(observation_space, space, outcomes):
    return spaces.Dict({**observation_space.spaces, SKILL_OBS_KEY: spaces.Box(0.0, 1.0, (skill_obs_size(space, outcomes),), np.float32)})


class SkillAvailabilityFeatures(gym.Wrapper):
    """INFORMATION CONTROL (capability_v1, arm C_info). The policy keeps the 5 primitive actions and its primitive mask. One observation key,
    "skill_availability", holds one bit per manifest skill: whether the skill applies (and its action is allowed) in the CURRENT state. These are exactly the
    bits a hybrid policy could infer from the mask, given as features instead, with no extra actions. The skills are never executed on the policy's behalf."""
    def __init__(self, env, space, skill_obs=False, skill_obs_outcomes=False):
        super().__init__(env)
        self.space = space
        n = space.size - space.n_primitive
        self.observation_space = spaces.Dict({**env.observation_space.spaces, "skill_availability": spaces.Box(0.0, 1.0, (n,), np.float32)})
        self.skill_obs, self.skill_obs_outcomes = bool(skill_obs), bool(skill_obs_outcomes)
        if self.skill_obs:
            self.observation_space = _with_skill_obs_space(self.observation_space, space, self.skill_obs_outcomes)
        self._bits = np.zeros(n, np.float32)
        self.simulator = None

    def _observe(self, obs, info):
        from skillforge.envs import raw_observation
        sim = _sim_context(self)
        res = self.space.resolve(raw_observation(self.env), int(info["ticks"]), self.env.unwrapped.timers(), sim=sim)
        self._bits = np.array([float(m) for m in res.mask[self.space.n_primitive:]], dtype=np.float32)
        out = {**obs, "skill_availability": self._bits}
        if self.skill_obs:
            out[SKILL_OBS_KEY] = skill_obs_vector(self.space, res, sim, self.skill_obs_outcomes)
        return out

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
        cm = getattr(wrapper.env.unwrapped, "collision_mode", "legacy")
        wrapper.simulator = Simulator(mask_mode=wrapper.space.mask_mode, collision_mode=cm)
    from skillforge.predictive.simulator import SimContext
    return SimContext(wrapper.simulator, live=wrapper.env.unwrapped)


class OptionTelemetry:
    """Multi-step hybrid PPO (max_option_steps > 1): how often each capability was STARTED, how long it actually ran (primitive steps) and why it
    ended (skills/options.py TERMINATIONS), and how the episode's primitive steps split between primitive decisions and capabilities. Bookkeeping only."""

    def __init__(self, space, max_steps):
        self.space, self.max_steps = space, int(max_steps)
        self.initiations = np.zeros(space.size, dtype=np.int64)
        self.steps_by_action = np.zeros(space.size, dtype=np.int64)
        self.durations = {}                                # (action index, duration) -> count
        self.reasons = {}                                  # (action index, reason) -> count
        self.decisions = 0
        self.primitive_steps = 0

    def record(self, index, ex=None):
        self.decisions += 1
        if ex is None:                                     # a primitive decision: one step
            self.primitive_steps += 1
            self.steps_by_action[index] += 1
            return
        self.initiations[index] += 1
        self.steps_by_action[index] += ex.steps
        self.primitive_steps += ex.steps
        self.durations[(index, ex.steps)] = self.durations.get((index, ex.steps), 0) + 1
        self.reasons[(index, ex.reason)] = self.reasons.get((index, ex.reason), 0) + 1

    @classmethod
    def merged(cls, telemetries):
        out = cls(telemetries[0].space, telemetries[0].max_steps)
        for t in telemetries:
            out.initiations += t.initiations
            out.steps_by_action += t.steps_by_action
            out.decisions += t.decisions
            out.primitive_steps += t.primitive_steps
            for k, v in t.durations.items():
                out.durations[k] = out.durations.get(k, 0) + v
            for k, v in t.reasons.items():
                out.reasons[k] = out.reasons.get(k, 0) + v
        return out

    def summary(self):
        from skillforge.skills.options import VERSION
        n = max(self.primitive_steps, 1)
        per = {}
        for i in range(len(self.initiations)):
            if i < 5:
                continue
            starts = int(self.initiations[i])
            hist = {str(d): c for (j, d), c in sorted(self.durations.items()) if j == i}
            per[self.space.action_name(i)] = {
                "initiations": starts, "initiations_per_1000_steps": 1000.0 * starts / n,
                "primitive_steps": int(self.steps_by_action[i]), "share_of_primitive_steps": self.steps_by_action[i] / n,
                "mean_duration": (self.steps_by_action[i] / starts) if starts else None, "duration_histogram": hist,
                "termination_reasons": {r: c for (j, r), c in sorted(self.reasons.items()) if j == i}}
        return {"semantics": VERSION, "max_option_steps": self.max_steps, "decisions": self.decisions, "primitive_steps": self.primitive_steps,
                "primitive_steps_per_decision": self.primitive_steps / max(self.decisions, 1),
                "primitive_action_steps": int(self.steps_by_action[:5].sum()), "capability_steps": int(self.steps_by_action[5:].sum()),
                "per_capability": per}


class HybridActions(gym.Wrapper):
    """max_option_steps = 1 (default): the single-step hybrid action semantics, unchanged. max_option_steps = K > 1 (multi-step hybrid PPO): selecting a
    capability starts it as an OPTION executed by skills/options.py for up to K primitive steps inside this one step() call: it keeps control while it
    returns a usable action and ends at its own None, a masked or failing action, a lost life, a cleared level, the episode end, or K steps. Primitive
    actions stay one step. The returned reward is the undiscounted sum over the executed steps (so episode returns, Monitor and evaluation report what
    the agent actually earned); info carries the duration (option_steps), the discounted sum PPO needs (option_discounted_reward, with gamma), the executed
    primitive actions, the termination reason and the per-step stationary flags. Nothing here decides WHEN a capability starts: the policy does."""

    def __init__(self, env, space, skill_obs=False, skill_obs_outcomes=False, max_option_steps=1, gamma=0.99):
        super().__init__(env)
        self.space = space
        self.action_space = spaces.Discrete(space.size)
        self.telemetry = SelectionTelemetry(space)
        self._resolution = None
        self._sim = None
        self.simulator = None
        self.skill_obs, self.skill_obs_outcomes = bool(skill_obs), bool(skill_obs_outcomes)
        if self.skill_obs:
            self.observation_space = _with_skill_obs_space(env.observation_space, space, self.skill_obs_outcomes)
        self.max_option_steps, self.gamma = int(max_option_steps), float(gamma)
        if self.max_option_steps < 1:
            raise ValueError("max_option_steps must be >= 1")
        self.options = OptionTelemetry(space, self.max_option_steps) if self.max_option_steps > 1 else None
        self._lives = self._level = None
        self.trace = False            # evaluation tools (heatmaps) set it: info["option_trace"] = the raw observation before each executed step
        self.removed = False          # capability-removed evaluation (diagnostics/stage1_eval.py): every capability is masked out; never set in training
        self.disabled_actions = set() # individual capability ablation (diagnostics/gameplay_eval.py): capability indices (>= 5) masked out; never set in training

    def _resolve(self, info):
        from skillforge.envs import raw_observation
        self._sim = _sim_context(self)
        self._resolution = self.space.resolve(raw_observation(self.env), int(info["ticks"]), self.env.unwrapped.timers(), sim=self._sim)

    def _augment(self, obs):
        """The observation with the skill-aware key (hybrid.skill_obs) for the CURRENT resolution; unchanged when the option is off."""
        if not self.skill_obs:
            return obs
        return {**obs, SKILL_OBS_KEY: skill_obs_vector(self.space, self._resolution, self._sim, self.skill_obs_outcomes)}

    def close(self):
        if self.simulator is not None:
            self.simulator.close()
            self.simulator = None
        super().close()

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        self.telemetry.new_episode()
        self._lives, self._level = info.get("lives"), info.get("level")
        self._resolve(info)
        return self._augment(obs), info

    def step(self, action):
        if self.max_option_steps > 1:
            return self._option_step(int(action))
        resolved = self.telemetry.record(self._resolution, int(action))      # ValueError when the policy picked a masked action
        obs, reward, terminated, truncated, info = self.env.step(resolved.primitive_action)
        info["hybrid_action"], info["hybrid_kind"] = resolved.index, resolved.kind
        info["primitive_action"] = resolved.primitive_action                      # what the engine executed (equals hybrid_action for a primitive selection)
        info["hybrid_available"] = [bool(m) for m in self._resolution.mask]    # availability at the moment of the selection (before this step)
        self._resolve(info)
        return self._augment(obs), reward, terminated, truncated, info

    def _option_step(self, action):
        from skillforge.envs import raw_observation
        from skillforge.masking import stood_still
        from skillforge.skills.options import OptionExecution
        start = self._resolution
        resolved = self.telemetry.record(start, action)                     # ValueError when the policy picked a masked action
        available = [bool(m) for m in start.mask]
        if resolved.kind == "primitive":
            raw0 = raw_observation(self.env)
            obs, reward, terminated, truncated, info = self.env.step(resolved.primitive_action)
            self._lives, self._level = info.get("lives", self._lives), info.get("level", self._level)
            info.update(hybrid_action=resolved.index, hybrid_kind="primitive", primitive_action=resolved.primitive_action, hybrid_available=available,
                        option_steps=1, option_discounted_reward=float(reward), option_actions=[resolved.primitive_action], option_reason=None,
                        option_stopped=[bool(stood_still(raw0, raw_observation(self.env)))])
            if self.trace:
                info["option_trace"] = [raw0]
            self.options.record(action)
            self._resolve(info)
            return self._augment(obs), reward, terminated, truncated, info
        k = action - 5
        ex = OptionExecution(self.max_option_steps, self.gamma)
        result = start.results[k]
        total, stopped, trace = 0.0, [], []
        obs = info = None
        terminated = truncated = False
        while True:
            a = ex.decide(result)
            if a is None:
                break
            raw0 = raw_observation(self.env)
            if self.trace:
                trace.append(raw0)
            obs, reward, terminated, truncated, info = self.env.step(a)
            ex.actions.append(a)
            total += float(reward)
            stopped.append(bool(stood_still(raw0, raw_observation(self.env))))
            lives, level = info.get("lives", self._lives), info.get("level", self._level)
            ex.record(reward, life_lost=self._lives is not None and lives < self._lives, level_cleared=self._level is not None and level > self._level,
                      done=terminated or truncated)
            self._lives, self._level = lives, level
            self._resolve(info)                                             # the capability is asked again in the state it reached
            if not ex.active:
                break
            result = self._resolution.results[k]
        # the first step always executes: the capability was available (usable) in the decision state
        info.update(hybrid_action=resolved.index, hybrid_kind="skill", primitive_action=ex.actions[0], hybrid_available=available,
                    option_steps=ex.steps, option_discounted_reward=ex.discounted_reward, option_actions=list(ex.actions), option_reason=ex.reason,
                    option_stopped=stopped)
        if self.trace:
            info["option_trace"] = trace
        self.options.record(action, ex)
        return self._augment(obs), total, terminated, truncated, info

    def action_masks(self):
        if self.removed or self.disabled_actions:          # evaluation ablation: mask all (removed) or selected capability indices; never set in training
            m = self._resolution.mask.copy()
            if self.removed:
                m[5:] = False
            else:
                for idx in self.disabled_actions:
                    idx = int(idx)
                    if 5 <= idx < len(m):
                        m[idx] = False
            return m
        return self._resolution.mask


def hybrid_wrappers(venv):
    """The HybridActions wrappers inside a (possibly VecNormalize-wrapped) DummyVecEnv."""
    from stable_baselines3.common.vec_env import VecEnvWrapper
    while isinstance(venv, VecEnvWrapper):
        venv = venv.venv
    return [h for h in (find_hybrid(e) for e in venv.envs) if h is not None]


def collect_telemetry(venv):
    """Summary of the selection and availability telemetry of every environment of a vector env, or None for a non-hybrid run. Multi-step runs add
    "options" (initiations, actual durations, termination reasons) and report the actual primitive steps spent."""
    hs = hybrid_wrappers(venv)
    if not hs:
        return None
    out = SelectionTelemetry.merged([h.telemetry for h in hs]).summary()
    if hs[0].options is not None:
        opt = OptionTelemetry.merged([h.options for h in hs]).summary()
        out["options"] = opt
        out["primitive_steps_spent"] = opt["primitive_steps"]            # decisions are not steps here
    return out


def reset_telemetry(venv):
    for h in hybrid_wrappers(venv):
        h.telemetry = SelectionTelemetry(h.space)
        if h.options is not None:
            h.options = OptionTelemetry(h.space, h.max_option_steps)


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
    if manifest.get("tier") == "mixed":
        from skillforge.skills.library import MixedLibrary
        library = MixedLibrary(h.get("library"))
    else:
        from skillforge.skills.library import resolve_path
        lib_root = resolve_path(h["library"]) or h["library"]      # a recorded runs/ library that is not here: its bundled copy
        if manifest.get("tier") == "experimental":
            from skillforge.skills.experimental import ExperimentalLibrary
            library = ExperimentalLibrary(lib_root)
        else:
            library = Library(lib_root)
    return HybridActionSpace.from_manifest(manifest, library, mask_mode=mask_mode(cfg) if mask_mode(cfg) != "none" else "stationary",
                                           allow_non_production=bool(h.get("allow_non_production")), allow_experimental=bool(h.get("allow_experimental")))
