"""Optional curriculum starts for TRAINING episodes: a share of training episodes begins from a varied game situation instead of a fresh game.
Disabled by default. Evaluation, replays, heatmaps and checks never use it: only skillforge.envs.make_training_env builds the wrapper, so every
evaluation suite still starts a fresh level-one game.

States (built once per configuration and process, reproducibly from curriculum.seed):
    pool_games games of the validated pathfinding controller (PacmanEnv.baseline_action, played natively by step_many with action -1), each after
    a random 0..start_noops no-op prefix so that the ghosts' arrangement relative to Pac-Man differs between games, plus an optional share
    `epsilon` of random actions. Every `interval` steps the native game state is saved (PacmanEnv.save_state, skillforge/snapshots.py's native
    layer), up to and including level `max_level`. The controller dies, so the states also differ in lives remaining.
Stages (levels as the player counts them; info["level"] is 0 for level one):
    level1_early   level 1, fewer than 82 of its 244 pellets eaten
    level1_mid     level 1, 82 to 162 pellets eaten
    level1_late    level 1, 163 or more pellets eaten
    later_levels   levels 2 to max_level
At each training reset, with probability `probability` the episode starts from a state drawn from a stage (chosen by the weight_* keys, among
the non-empty stages), uniformly within the stage; otherwise it is a fresh game. The draw uses the wrapper's own RNG, seeded from
(curriculum.seed, the env's reset seed), so with SB3's seeded vector env (train.seed + env index) training is reproducible. The rest of the
wrapper stack resets from the restored state's observation and info, so rewards, the time limit and features start from that state.
Absent or enabled = false: the configuration, its saved config.json and its training hash are exactly as before this option existed."""
import functools
import json

import gymnasium as gym
import numpy as np

from skillforge.metrics import PELLETS_PER_LEVEL

DEFAULTS = {"enabled": False, "probability": 0.5, "seed": 0, "pool_games": 32, "interval": 20, "start_noops": 60, "epsilon": 0.0, "max_level": 4,
            "weight_early": 1.0, "weight_mid": 1.0, "weight_late": 1.0, "weight_later": 1.0}
STAGES = {"level1_early": "weight_early", "level1_mid": "weight_mid", "level1_late": "weight_late", "later_levels": "weight_later",
          "close_calls": "weight_danger"}
# optional keys: recorded only when non-zero, so earlier curriculum configs and their hashes are unchanged.
# weight_danger > 0: states where a dangerous ghost is within CLOSE_CALL_TILES maze tiles of Pac-Man (any level) form their own stage, close_calls
# (difficult survival situations), instead of joining their level stage
OPTIONAL = {"weight_danger": 0.0}
CLOSE_CALL_TILES = 5
MAX_GAME_STEPS = 20000


class CurriculumError(ValueError):
    pass


def resolve(section):
    """The resolved [curriculum] section: None when absent or disabled (so nothing is saved or hashed), else every key with its default."""
    section = dict(section or {})
    unknown = set(section) - set(DEFAULTS) - set(OPTIONAL)
    if unknown:
        raise CurriculumError(f"[curriculum] unknown keys {sorted(unknown)} (keys: {sorted(DEFAULTS)})")
    if not isinstance(section.get("enabled", False), bool):
        raise CurriculumError("curriculum.enabled must be true or false")
    if not section.get("enabled"):
        return None
    c = dict(DEFAULTS, **section)
    for k, v in OPTIONAL.items():
        if c.get(k, v) == v:
            c.pop(k, None)
    w = lambda k: c.get(k, 0.0)
    num = lambda k: not isinstance(c[k], bool) and isinstance(c[k], (int, float))
    ints = ("seed", "pool_games", "interval", "start_noops", "max_level")
    if any(not isinstance(c[k], int) or isinstance(c[k], bool) for k in ints):
        raise CurriculumError(f"curriculum: {', '.join(ints)} must be integers")
    if not (c["seed"] >= 0 and c["pool_games"] >= 1 and c["interval"] >= 1 and c["start_noops"] >= 0 and 1 <= c["max_level"] <= 20):
        raise CurriculumError("curriculum: seed >= 0, pool_games >= 1, interval >= 1, start_noops >= 0, 1 <= max_level <= 20")
    if not all(num(k) for k in ("probability", "epsilon", *STAGES.values()) if k in c):
        raise CurriculumError("curriculum: probability, epsilon and weight_* must be numbers")
    if not (0.0 <= c["probability"] <= 1.0 and 0.0 <= c["epsilon"] <= 1.0) or any(w(k) < 0 for k in STAGES.values()):
        raise CurriculumError("curriculum: probability and epsilon in [0, 1], weight_* >= 0")
    if sum(w(k) for k in STAGES.values()) <= 0:
        raise CurriculumError("curriculum: at least one weight_* must be > 0")
    return c


def stage(level_index, dots_eaten):
    if level_index > 0:
        return "later_levels"
    third = PELLETS_PER_LEVEL / 3
    return "level1_early" if dots_eaten < third else "level1_mid" if dots_eaten < 2 * third else "level1_late"


@functools.lru_cache(maxsize=8)
def _pool(key):
    c, frame_skip, cm = json.loads(key)
    from pacman_gym import PacmanEnv
    env = PacmanEnv(frame_skip=frame_skip, collision_mode=cm)
    rng = np.random.default_rng([c["seed"], 1])
    pool = {s: [] for s in STAGES}
    try:
        for _ in range(c["pool_games"]):
            env.reset()
            noops = int(rng.integers(0, c["start_noops"] + 1))
            if noops:
                env.step_many(np.zeros(noops, np.int8))
            steps = noops
            while steps < MAX_GAME_STEPS:
                n = c["interval"]
                actions = np.where(rng.random(n) < c["epsilon"], rng.integers(0, 5, n), -1) if c["epsilon"] else np.full(n, -1)
                k, over, obs, info = env.step_many(actions)
                steps += k
                if over or info["level"] + 1 > c["max_level"]:
                    break
                name = stage(info["level"], info["dots_eaten"])
                if c.get("weight_danger") and _close_call(env, obs):
                    name = "close_calls"
                pool[name].append((env.save_state(), int(info["level"]) + 1, int(info["dots_eaten"]),
                                                                       int(info["lives"])))
    finally:
        env.close()
    return pool


def _close_call(env, raw):
    from skillforge.rewards import distance_matrix
    from skillforge.skills.api import DANGEROUS_MODES, ghost_tile, player_tile
    from skillforge.skills.maze import blocked_bytes, to_index
    D = distance_matrix(blocked_bytes(raw["tiles"]))
    pac = to_index(player_tile(raw))
    return any(0 <= D[pac, to_index(ghost_tile(raw, i))] <= CLOSE_CALL_TILES for i in range(4) if int(raw["ghosts"][i][3]) in DANGEROUS_MODES)


def pool(c, frame_skip, collision_mode="legacy"):
    return _pool(json.dumps([c, int(frame_skip), str(collision_mode)], sort_keys=True))


def summary(c, frame_skip, collision_mode="legacy"):
    """What the pool contains (recorded in meta.json): states per stage, per level and per lives remaining, and pellets remaining per stage."""
    p = pool(c, frame_skip, collision_mode=collision_mode)
    stages = [s for s in STAGES if STAGES[s] in c]                  # close_calls only when weight_danger is set
    rows = [r for s in stages for r in p[s]]
    hist = lambda i: {str(v): sum(1 for r in rows if r[i] == v) for v in sorted({r[i] for r in rows})}
    left = {s: [PELLETS_PER_LEVEL - r[2] for r in p[s]] for s in stages}
    out = {"settings": c, "states": len(rows), "per_stage": {s: len(p[s]) for s in stages}, "per_level": hist(1), "per_lives": hist(3),
           "pellets_left_range": {s: [min(v), max(v)] if v else None for s, v in left.items()},
           "controller": "pathfinding (PacmanEnv.baseline_action)", "applies_to": "training episodes only; evaluation starts fresh games"}
    if collision_mode != "legacy":
        out["collision_mode"] = collision_mode
    return out


class CurriculumStart(gym.Wrapper):
    """Innermost wrapper (directly around PacmanEnv). Stateless for steps; its RNG only decides the next reset's start."""

    def __init__(self, env, c):
        super().__init__(env)
        self.c = c
        self.pool = pool(c, env.unwrapped.frame_skip, collision_mode=getattr(env.unwrapped, "collision_mode", "legacy"))
        self.stages = [s for s in STAGES if self.pool[s] and c.get(STAGES[s], 0.0) > 0]
        w = np.array([c[STAGES[s]] for s in self.stages], float)
        self.p = w / w.sum() if len(w) and w.sum() > 0 else None
        self.rng = np.random.default_rng([c["seed"], 0])
        self.starts = {s: 0 for s in ("fresh", *STAGES)}

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        if seed is not None:
            self.rng = np.random.default_rng([self.c["seed"], int(seed)])
        name = "fresh"
        if self.p is not None and self.rng.random() < self.c["probability"]:
            name = self.stages[int(self.rng.choice(len(self.stages), p=self.p))]
            states = self.pool[name]
            obs, info = self.env.unwrapped.restore_state(states[int(self.rng.integers(len(states)))][0])
        self.starts[name] += 1
        self.start = (name, int(info["level"]))
        info["curriculum_start"], info["start_level"] = self.start
        return obs, info

    def step(self, action):
        """Unchanged step; the episode's start stage and level ride along in info, so the Monitor log reports training episodes per start."""
        obs, reward, terminated, truncated, info = self.env.step(action)
        info["curriculum_start"], info["start_level"] = getattr(self, "start", ("fresh", 0))
        return obs, reward, terminated, truncated, info
