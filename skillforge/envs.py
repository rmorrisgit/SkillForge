"""The one place environments are built, so training, evaluation, replays and checks see the same setup.

Wrapper stack (inside out):
    PacmanEnv [-> CurriculumStart if [curriculum] is enabled, training env only] -> NoopStart -> RewardObjective -> FeaturesV2 [-> TimerFeatures if features.timers] -> TimeLimit
      [-> HybridActions if hybrid.manifest] -> Monitor [-> ActionMasker if masked]
vectorized with DummyVecEnv. Training wraps the VecEnv in VecNormalize for reward scaling only (features_v2 is
fixed-scale); evaluation uses the plain VecEnv. HybridActions (skills/hybrid_env.py) is outermost, so the policy's
Discrete(5 + N) action is turned into one primitive action before it reaches the unchanged inner stack."""
import functools, os
import gymnasium as gym
import numpy as np
from gymnasium.wrappers import TimeLimit
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecEnvWrapper, VecNormalize

from pacman_gym import PacmanEnv
from skillforge.config import REWARD_TERMS, collision_mode, mask_mode
from skillforge.features import FeaturesV2
from skillforge.masking import action_mask
from skillforge.metrics import PELLETS_PER_LEVEL

MONITOR_KEYS = ("score", "level", "lives", "ticks", "noop_start")


class NoopStart(gym.Wrapper):
    """After each reset, take k no-op steps, with k drawn uniformly from 0..noop_max by the env's seeded RNG.
    With noop_max = 0 no steps are taken and starts stay deterministic. k is reported as info["noop_start"]
    on reset and on every step, so (noop_start, primitive actions) is enough to replay an episode exactly.
    Points scored during the no-op steps count toward info["score"] but are not given as reward."""

    def __init__(self, env, noop_max):
        super().__init__(env)
        self.noop_max = int(noop_max)
        self.noops = 0
        self.next_noops = None        # one-shot: the next reset takes exactly this many no-ops (and draws nothing); None = the seeded draw above

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        if self.next_noops is not None:
            self.noops, self.next_noops = int(self.next_noops), None
        else:
            self.noops = int(self.np_random.integers(0, self.noop_max + 1)) if self.noop_max else 0
        for _ in range(self.noops):
            obs, _, terminated, truncated, info = self.env.step(0)
            if terminated or truncated:  # needs three deaths within noop_max steps; cannot happen for noop_max <= 100
                raise RuntimeError("episode ended during no-op start")
        info["noop_start"] = self.noops
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        info["noop_start"] = self.noops
        return obs, reward, terminated, truncated, info


class RewardObjective(gym.Wrapper):
    """Training reward = sum over terms of weight * term, per agent step:
        score        game points gained this step
        pellet       pellets eaten this step (dots and power pellets)
        level_clear  levels completed this step
        step         1 for every step
        life_loss    lives lost this step (a negative weight is a penalty)
    plus the optional terms of skillforge/rewards.py (ghost, fruit, power_pellet, pellet_progress), computed only when their weight is non-zero.
    Only the reward changes. Observations and info (score, lives, level, dots_eaten, ticks) are the game's own, so
    the game score and every evaluation metric are independent of the objective. info["reward_terms"] holds the
    step's terms (the five core terms, plus each active optional term)."""

    def __init__(self, env, weights, gamma=0.99, track_episode=False):
        super().__init__(env)
        self.weights = {t: float(weights[t]) for t in REWARD_TERMS}
        from skillforge import rewards
        self.optional = {t: float(weights[t]) for t in rewards.active_optional(weights)}       # {} for every earlier config: the original path
        self.events = any(t in self.optional for t in rewards.EVENT_TERMS + ("pill_timing",))
        # reward-terms-v3 gameplay shaping (rewards.Shaping): only when one of its terms is active, so every earlier config takes the original path
        self.shaping = rewards.Shaping(weights, gamma) if any(t in self.optional for t in rewards.SHAPING_TERMS) else None
        self.gamma = float(gamma)
        self.episode_weights = {t: w for t, w in {**self.weights, **self.optional}.items() if w} if track_episode else None
        self.episode_totals = None
        self.last = None
        self.extra = None                                  # optional-term state: (power-pellet tiles, ghost chain count, potential)

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        self.last = info["score"], info["dots_eaten"], info["level"], info["lives"]
        if self.optional:
            self.extra = self._extra_state(obs, False)
        if self.shaping is not None:
            self.shaping.reset(obs)
        if self.episode_weights is not None:
            self.episode_totals = dict.fromkeys(self.episode_weights, 0.0)
        return obs, info

    # -- optional terms (skillforge/rewards.py)
    def _extra_state(self, obs, terminated):
        from skillforge import rewards
        pills = rewards.pill_tiles(obs) if self.events else 0
        chain = int(self.env.unwrapped.timers()[6]) if self.events else 0
        phi = rewards.potential(obs, terminated) if "pellet_progress" in self.optional else 0.0
        return pills, chain, phi

    def _optional_terms(self, obs, terminated, terms):
        from skillforge import rewards
        prev = self.extra
        cur = self._extra_state(obs, terminated)
        out, pills = {}, 0
        if self.events:
            ghosts, fruits, pills = rewards.events(prev[:2], cur[:2], terms["score"], terms["pellet"], terms["level_clear"])
            out.update({k: v for k, v in (("ghost", ghosts), ("fruit", fruits), ("power_pellet", pills)) if k in self.optional})
        if "pellet_progress" in self.optional:
            out["pellet_progress"] = self.gamma * cur[2] - prev[2]
        if self.shaping is not None:
            out.update(self.shaping.step(obs, dict(terms, _pills=pills), terminated))
        self.extra = cur
        return out

    def snapshot_state(self):
        """What skillforge.snapshots captures: the original tuple when no optional term is active (unchanged), else both parts."""
        if self.shaping is not None:                         # reward-terms-v3: plus the shaping state
            state = self.last, self.extra, self.shaping.snapshot()
        else:
            state = self.last if not self.optional else (self.last, self.extra)
        return {"reward_state": state, "episode_totals": dict(self.episode_totals)} if self.episode_totals is not None else state

    def restore_state(self, state):
        if isinstance(state, dict):
            if self.episode_totals is not None:
                self.episode_totals = dict(state["episode_totals"])
            state = state["reward_state"]
        elif self.episode_totals is not None:
            raise ValueError("snapshot has no episode reward totals for this telemetry-enabled environment")
        if not self.optional:
            self.last = state
        elif self.shaping is not None:
            self.last, self.extra, sh = state
            self.shaping.restore(sh)
        else:
            self.last, self.extra = state

    def step(self, action):
        obs, _, terminated, truncated, info = self.env.step(action)
        score, dots, level, lives = self.last
        levels = info["level"] - level
        terms = {
            "score": info["score"] - score,
            "pellet": info["dots_eaten"] - dots + PELLETS_PER_LEVEL * levels,   # dots_eaten restarts each level
            "level_clear": levels,
            "step": 1,
            "life_loss": max(lives - info["lives"], 0),
        }
        self.last = info["score"], info["dots_eaten"], info["level"], info["lives"]
        reward = sum(self.weights[t] * terms[t] for t in REWARD_TERMS)
        if self.optional:
            extra = self._optional_terms(obs, terminated, terms)
            terms.update(extra)
            reward += sum(self.optional[t] * extra[t] for t in extra)
        info["reward_terms"] = terms
        if self.episode_totals is not None:
            for t, w in self.episode_weights.items():
                self.episode_totals[t] += w * terms[t]
            # Scalar columns keep the existing Monitor CSV portable. The final primitive step of an
            # option also carries the complete episode totals, including time-limit truncation.
            info.update({f"reward_{t}": total for t, total in self.episode_totals.items()})
            info["reward_episode_raw"] = sum(self.episode_totals.values())
        return obs, reward, terminated, truncated, info


def make_env(cfg, noop_max=None, monitor_path=None, curriculum=False, track_episode=False, max_episode_steps=None):
    """One environment for a resolved config. noop_max overrides env.noop_max (evaluation suites). max_episode_steps
    optionally overrides env.max_episode_steps (evaluation-only extended episodes without mutating cfg). With an action
    mask (mask.mode != "none") the env is wrapped in sb3_contrib's ActionMasker, which only adds the action_masks()
    method that MaskablePPO reads; dynamics, observations and rewards are unchanged.
    curriculum=True (make_training_env only) adds CurriculumStart innermost when the config enables [curriculum]."""
    e = cfg["env"]
    env = PacmanEnv(frame_skip=e["frame_skip"], collision_mode=collision_mode(cfg))
    if curriculum and cfg.get("curriculum"):
        from skillforge.curriculum import CurriculumStart
        env = CurriculumStart(env, cfg["curriculum"])
    env = NoopStart(env, e["noop_max"] if noop_max is None else noop_max)
    env = RewardObjective(env, cfg["reward"]["weights"], gamma=cfg["ppo"].get("gamma", 0.99), track_episode=track_episode)
    reward_keys = ("reward_episode_raw", *(f"reward_{t}" for t in env.episode_weights)) if track_episode else ()
    env = FeaturesV2(env)
    if cfg.get("features", {}).get("timers"):
        from skillforge.skills.hybrid_env import TimerFeatures
        env = TimerFeatures(env)
    limit = int(e["max_episode_steps"]) if max_episode_steps is None else int(max_episode_steps)
    env = TimeLimit(env, max_episode_steps=limit)
    hy = cfg.get("hybrid", {})
    obs_opts = {"skill_obs": bool(hy.get("skill_obs")), "skill_obs_outcomes": bool(hy.get("skill_obs_outcomes"))}   # both off unless configured
    if hy.get("manifest") and hy.get("availability_only"):
        from skillforge.skills.hybrid_env import SkillAvailabilityFeatures, build_space
        env = SkillAvailabilityFeatures(env, build_space(cfg), **obs_opts)        # information control: skills are observed, never selectable (5 actions)
    elif hy.get("manifest"):
        from skillforge.skills.hybrid_env import HybridActions, build_space
        # max_option_steps > 1: multi-step hybrid PPO (capabilities run as options); the default 1 is the single-step semantics
        env = HybridActions(env, build_space(cfg), **obs_opts, max_option_steps=int(hy.get("max_option_steps", 1)), gamma=cfg["ppo"].get("gamma", 0.99))
    keys = MONITOR_KEYS + reward_keys + (("curriculum_start", "start_level") if curriculum and cfg.get("curriculum") else ())
    env = Monitor(env, filename=monitor_path, info_keywords=keys)
    mode = mask_mode(cfg)
    if mode != "none":
        from sb3_contrib.common.wrappers import ActionMasker
        env = ActionMasker(env, functools.partial(_env_mask, mode=mode))
    return env


def _env_mask(env, mode):
    """The primitive mask, or the 5 + N hybrid mask (availability of skills included) for a hybrid run."""
    from skillforge.skills.hybrid_env import find_hybrid
    h = find_hybrid(env)
    return h.action_masks() if h is not None else action_mask(raw_observation(env), mode)


def vec_action_masks(venv, mode):
    """Masks (n_envs, 5) for the current observations of a (possibly VecNormalize-wrapped) DummyVecEnv."""
    while isinstance(venv, VecEnvWrapper):
        venv = venv.venv
    return np.stack([_env_mask(e, mode) for e in venv.envs])


def make_vec_env(cfg, n_envs, noop_max=None, monitor_dir=None, curriculum=False, max_episode_steps=None):
    if monitor_dir:
        os.makedirs(monitor_dir, exist_ok=True)
    paths = [os.path.join(monitor_dir, f"env{i}") if monitor_dir else None for i in range(n_envs)]
    return DummyVecEnv([functools.partial(make_env, cfg, noop_max, p, curriculum, track_episode=True, max_episode_steps=max_episode_steps) for p in paths])


def make_training_env(cfg, monitor_dir=None):
    venv = make_vec_env(cfg, cfg["train"]["n_envs"], monitor_dir=monitor_dir, curriculum=True)
    return VecNormalize(venv, norm_obs=False, norm_reward=bool(cfg["normalize"]["reward"]), gamma=float(cfg["ppo"]["gamma"]))


def raw_observation(env):
    """The latest raw PacmanEnv observation of a single (wrapped) env."""
    while isinstance(env, gym.Wrapper):
        if isinstance(env, FeaturesV2):
            return env.raw_obs
        env = env.env
    raise ValueError("no FeaturesV2 wrapper in this env")


def base_env(venv, index=0):
    """The PacmanEnv inside a (possibly VecNormalize-wrapped) DummyVecEnv."""
    while isinstance(venv, VecEnvWrapper):
        venv = venv.venv
    return venv.envs[index].unwrapped
