"""The single place environments are built, so training, evaluation and checks always see the same setup.

Wrapper stack (inside out): PacmanEnv -> NoopStart -> [LifePenalty, if env.life_penalty > 0]
-> [PolicyObservation, unless env.policy_obs = "raw_v1"] -> TimeLimit -> Monitor, vectorized with DummyVecEnv
and, for PPO, wrapped in VecNormalize. With the defaults (life_penalty 0, raw_v1) the reward is the unmodified
game score delta."""
import functools, os
import gymnasium as gym
from gymnasium.wrappers import TimeLimit
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecEnvWrapper, VecNormalize

from pacman_gym import PacmanEnv
from skillforge.observations import PolicyObservation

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


class LifePenalty(gym.Wrapper):
    """Optional reward shaping: subtract `penalty` from the reward for each life lost, including the last one
    (lives drops to 0 on the game-over step). Only the reward changes: observations, info["score"] and every
    other info field are untouched, so evaluation metrics (computed from info) are unaffected. The shaping
    term of each step is reported as info["life_penalty"] (0.0 when no life was lost)."""

    def __init__(self, env, penalty):
        super().__init__(env)
        self.penalty = float(penalty)
        self.lives = None

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        self.lives = info["lives"]
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        lost = max(self.lives - info["lives"], 0)
        self.lives = info["lives"]
        info["life_penalty"] = -self.penalty * lost
        return obs, reward + info["life_penalty"], terminated, truncated, info


def make_env(cfg, rank=0, monitor_dir=None):
    """One environment for `cfg` (a resolved config from skillforge.config)."""
    if cfg["action_mode"] != "primitive":
        raise NotImplementedError("only action_mode = 'primitive' exists until Milestone 2")
    e = cfg["env"]
    env = PacmanEnv(frame_skip=e["frame_skip"])
    env = NoopStart(env, e["noop_max"])
    if e.get("life_penalty", 0.0):      # run configs written before life_penalty existed have none
        env = LifePenalty(env, e["life_penalty"])
    # Milestone 2: the skill wrapper goes here (above the penalty, so a skill's return includes it), so skills
    # always see raw observations
    representation = e.get("policy_obs", "raw_v1")   # run configs written before policy_obs existed are raw_v1
    if representation != "raw_v1":
        env = PolicyObservation(env, representation)
    env = TimeLimit(env, max_episode_steps=e["max_episode_steps"])
    path = os.path.join(monitor_dir, f"env{rank}") if monitor_dir else None
    return Monitor(env, filename=path, info_keywords=MONITOR_KEYS)


def make_vec_env(cfg, n_envs, monitor_dir=None):
    if monitor_dir:
        os.makedirs(monitor_dir, exist_ok=True)
    return DummyVecEnv([functools.partial(make_env, cfg, i, monitor_dir) for i in range(n_envs)])


def normalize(venv, cfg, training=True):
    """Wrap in VecNormalize as configured. Evaluation envs use training=False and unnormalized rewards."""
    n = cfg["normalize"]
    return VecNormalize(venv, training=training, norm_obs=bool(n["obs_keys"]), norm_obs_keys=list(n["obs_keys"]) or None,
                        norm_reward=bool(n["reward"]) and training, clip_obs=float(n["clip_obs"]),
                        gamma=float(cfg["ppo"].get("gamma", 0.99)))


def load_normalize(path, venv):
    """Load saved VecNormalize statistics for evaluation: statistics frozen, rewards unnormalized."""
    vn = VecNormalize.load(path, venv)
    vn.training = False
    vn.norm_reward = False
    return vn


def raw_observation(env):
    """The latest raw PacmanEnv observation of a (possibly feature-wrapped) single env, or None for raw_v1 envs
    (whose observations are already raw)."""
    while isinstance(env, gym.Wrapper):
        if isinstance(env, PolicyObservation):
            return env.raw_obs
        env = env.env
    return None


def base_env(venv, index=0):
    """The PacmanEnv inside a (possibly VecNormalize-wrapped) DummyVecEnv."""
    while isinstance(venv, VecEnvWrapper):
        venv = venv.venv
    return venv.envs[index].unwrapped
