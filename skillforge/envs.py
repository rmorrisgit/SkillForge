"""The one place environments are built, so training, evaluation, replays and checks see the same setup.

Wrapper stack (inside out):
    PacmanEnv -> NoopStart -> RewardObjective -> FeaturesV2 -> TimeLimit -> Monitor [-> ActionMasker if masked]
vectorized with DummyVecEnv. Training wraps the VecEnv in VecNormalize for reward scaling only (features_v2 is
fixed-scale); evaluation uses the plain VecEnv. A future skill wrapper belongs between RewardObjective and
FeaturesV2, where actions are still primitive and observations still raw."""
import functools, os
import gymnasium as gym
import numpy as np
from gymnasium.wrappers import TimeLimit
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecEnvWrapper, VecNormalize

from pacman_gym import PacmanEnv
from skillforge.config import REWARD_TERMS, mask_mode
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

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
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
    Only the reward changes. Observations and info (score, lives, level, dots_eaten, ticks) are the game's own, so
    the game score and every evaluation metric are independent of the objective. info["reward_terms"] holds the
    step's terms."""

    def __init__(self, env, weights):
        super().__init__(env)
        self.weights = {t: float(weights[t]) for t in REWARD_TERMS}
        self.last = None

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        self.last = info["score"], info["dots_eaten"], info["level"], info["lives"]
        return obs, info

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
        info["reward_terms"] = terms
        return obs, sum(self.weights[t] * terms[t] for t in REWARD_TERMS), terminated, truncated, info


def make_env(cfg, noop_max=None, monitor_path=None):
    """One environment for a resolved config. noop_max overrides env.noop_max (evaluation suites). With an action
    mask (mask.mode != "none") the env is wrapped in sb3_contrib's ActionMasker, which only adds the action_masks()
    method that MaskablePPO reads; dynamics, observations and rewards are unchanged."""
    e = cfg["env"]
    env = PacmanEnv(frame_skip=e["frame_skip"])
    env = NoopStart(env, e["noop_max"] if noop_max is None else noop_max)
    env = RewardObjective(env, cfg["reward"]["weights"])
    env = FeaturesV2(env)
    env = TimeLimit(env, max_episode_steps=e["max_episode_steps"])
    env = Monitor(env, filename=monitor_path, info_keywords=MONITOR_KEYS)
    mode = mask_mode(cfg)
    if mode != "none":
        from sb3_contrib.common.wrappers import ActionMasker
        env = ActionMasker(env, functools.partial(_env_mask, mode=mode))
    return env


def _env_mask(env, mode):
    return action_mask(raw_observation(env), mode)


def vec_action_masks(venv, mode):
    """Masks (n_envs, 5) for the current observations of a (possibly VecNormalize-wrapped) DummyVecEnv."""
    while isinstance(venv, VecEnvWrapper):
        venv = venv.venv
    return np.stack([action_mask(raw_observation(e), mode) for e in venv.envs])


def make_vec_env(cfg, n_envs, noop_max=None, monitor_dir=None):
    if monitor_dir:
        os.makedirs(monitor_dir, exist_ok=True)
    paths = [os.path.join(monitor_dir, f"env{i}") if monitor_dir else None for i in range(n_envs)]
    return DummyVecEnv([functools.partial(make_env, cfg, noop_max, p) for p in paths])


def make_training_env(cfg, monitor_dir=None):
    venv = make_vec_env(cfg, cfg["train"]["n_envs"], monitor_dir=monitor_dir)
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
