"""Scenario sets: reproducible collections of raw game states for evaluating single-step skills.

A skill returns one action for one state, so its behaviour is measured on many states instead of whole games.
collect_scenarios() plays the real environment (deterministic game, seeded no-op starts and seeded exploration noise)
and keeps every `stride`-th raw observation together with the pathfinding baseline's action in that state. Two sets
are collected with different seeds: a development set (its numbers and failure examples are shown to the agents while
they refine a candidate) and a held-out set (only pass/fail of the requirements is shown; acceptance is decided on it).

Behaviour is judged by geometric one-step metrics computed on the state alone (StateFacts): where the action heads and
how the maze distance to a ghost or pellet changes. No future state or simulation result is used."""
from dataclasses import dataclass

import numpy as np

from skillforge.skills.api import DIR_TO_ACTION, ghost_tile, player_tile
from skillforge.skills.maze import blocked_bytes, graph_for, to_index

DANGER_NEAR_DISTANCE = 6


@dataclass
class Scenario:
    raw: dict
    ticks: int
    baseline_action: int
    index: int
    timers: tuple = None          # PacmanEnv.timers() at this state (frightened time left etc.)
    snapshot: object = None       # PacmanEnv.save_state() at this state (only with_snapshots=True; predictive capabilities simulate from it)


def state_key(raw):
    """Identity of a raw observation by what a skill can act on (maze, Pac-Man, ghosts; the score counters are left out, so a
    position repeated at a different score still counts as the same state)."""
    return b"".join(np.ascontiguousarray(raw[k]).tobytes() for k in ("tiles", "pacman", "ghosts"))


def collect_scenarios(seed, n_states, stride=3, noop_max=30, epsilons=(0.1, 0.5), exclude=frozenset(), with_snapshots=False):
    """n_states distinct raw observations from the real env, none of them in `exclude` (a set of state_key values). Even-numbered episodes follow the pathfinding baseline with
    probability 1 - epsilons[0] per step (random action otherwise), odd ones with 1 - epsilons[1], so the set contains
    both competent play and wandering."""
    from pacman_gym import PacmanEnv
    rng = np.random.default_rng(seed)
    env = PacmanEnv(frame_skip=4)
    out, episode, seen = [], 0, set(exclude)
    try:
        while len(out) < n_states:
            if episode > 20000:
                raise RuntimeError("could not collect enough distinct states")
            eps = epsilons[episode % len(epsilons)]
            episode += 1
            obs, info = env.reset()
            for _ in range(int(rng.integers(0, noop_max + 1))):
                obs, _, done, _, info = env.step(0)
            step, done = 0, False
            while not done and len(out) < n_states and step < 4000:
                base = env.baseline_action()
                key = state_key(obs) if step % stride == 0 else None
                if key is not None and key not in seen:
                    seen.add(key)
                    out.append(Scenario({k: np.array(v, copy=True) for k, v in obs.items()}, int(info["ticks"]), int(base), len(out), env.timers(),
                                        env.save_state() if with_snapshots else None))
                action = int(rng.integers(0, 5)) if rng.random() < eps else base
                obs, _, done, _, info = env.step(action)
                step += 1
    finally:
        env.close()
    return out


class StateFacts:
    """Maze-distance facts about one raw observation (lazy; used by situations and metrics)."""

    def __init__(self, raw):
        self.raw = raw
        self.graph = graph_for(blocked_bytes(raw["tiles"]))
        self.player = to_index(player_tile(raw))
        tiles = raw["tiles"]
        gh = [(to_index(ghost_tile(raw, i)), int(raw["ghosts"][i][3])) for i in range(4)]
        self.sources = {
            "danger": [n for n, s in gh if s in (1, 2)],
            "frightened": [n for n, s in gh if s == 3],
            "pellet": [int(y) * 28 + int(x) for y, x in zip(*np.nonzero((tiles == 2) | (tiles == 3)))],
            "pill": [int(y) * 28 + int(x) for y, x in zip(*np.nonzero(tiles == 3))],
        }
        self._maps = {}

    def dist(self, kind):
        if kind not in self._maps:
            self._maps[kind] = self.graph.bfs(self.sources[kind])[0]
        return self._maps[kind]

    def heading(self, action):
        """Node the action heads for: the neighbour in that direction (NOOP: the current direction), else the same
        node when a wall blocks it."""
        if action == 0:
            action = DIR_TO_ACTION[int(self.raw["pacman"][2])]
        for a, n in self.graph.moves[self.player]:
            if a == action:
                return n
        return self.player

    def situation(self, name):
        if name == "any":
            return True
        if name == "danger_near":
            d = self.dist("danger")[self.player]
            return 0 <= d <= DANGER_NEAR_DISTANCE
        if name == "frightened_present":
            return self.dist("frightened")[self.player] >= 0
        if name == "power_pellet_present":
            return self.dist("pill")[self.player] >= 0
        from skillforge.predictive import navigation            # additive: the option-navigation situations (nav-v1); the four above are unchanged
        if navigation.is_nav_situation(name):
            return navigation.situation(name, self)
        raise KeyError(name)

    def effect(self, metric, action):
        """Value of the metric for `action` in this state, or None when it is undefined here (no such ghost/pellet)."""
        kind, sign = {"danger_distance_gain": ("danger", 1), "pellet_distance_gain": ("pellet", -1),
                      "frightened_distance_gain": ("frightened", -1), "power_pellet_distance_gain": ("pill", -1)}[metric]
        d = self.dist(kind)
        before, after = d[self.player], d[self.heading(action)]
        if before < 0 or after < 0:
            return None
        return float(sign * (after - before))

    def describe(self):
        d = self.dist("danger")[self.player]
        tx, ty = divmod(self.player, 28)[::-1]
        return (f"player tile {(tx, ty)} facing {('right', 'down', 'left', 'up')[int(self.raw['pacman'][2])]}, "
                f"nearest dangerous ghost {'none reachable' if d < 0 else str(d) + ' steps away'}, "
                f"{len(self.sources['frightened'])} frightened ghost(s)")
