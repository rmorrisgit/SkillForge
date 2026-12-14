"""Pac-Man implementation of skillforge.forward.ForwardModel: a PRIVATE native game (its own library instance), restored from snapshots of the live game.

Facts reported by outcome() are measurements, not judgements. Distances are maze steps (shortest path through traversable tiles) taken from a distance matrix computed once per maze
layout. "Threat" means a ghost in the chase or scatter state (frightened, eaten and in-house ghosts are not threats).

  steps, ticks              decisions simulated and game ticks elapsed
  lives_lost, died          lives lost in the branch (the branch ends at the first life lost), 0/1 flag
  game_over                 the game ended
  pellets_eaten             dots and power pellets eaten (level changes accounted for)
  power_pellets_eaten       number of times a power pellet turned ghosts frightened
  ghosts_eaten              ghosts eaten
  score_delta               game points gained
  level_cleared             1 if the level counter increased
  pellets_remaining         dots and power pellets left on the board at the end
  min_threat_distance       smallest maze distance to a threat over the whole trajectory (start included); 99 if there never was a threat
  min_threat_step           decision index at which that minimum occurred
  end_threat_distance       maze distance to the nearest threat at the end (99: none)
  threats_within_6_end      threats within 6 maze steps at the end
  end_pellet_distance       maze distance to the nearest remaining pellet at the end (99: none reachable)
  frightened_left_end       frightened game ticks left, maximum over ghosts, at the end
  safe_exits_end            moves available at the end whose destination is farther from the nearest threat than the current tile is
  power_pellets_remaining   power pellets left on the board at the end
  end_power_pellet_distance maze distance to the nearest remaining power pellet at the end (99: none)
"""
import numpy as np

from pacman_gym import PacmanEnv
from skillforge.forward import ForwardModel
from skillforge.masking import action_mask
from skillforge.skills.maze import COLS, ROWS, blocked_bytes, graph_for

FAR = 99
CHASE, SCATTER, FRIGHTENED, EYES = 1, 2, 3, 4
_MATRICES = {}


def distance_matrix(blocked):
    """All-pairs maze distances (int16, -1 unreachable) for one static layout, cached. The layout is the same on every level, so this is computed once per process."""
    m = _MATRICES.get(blocked)
    if m is None:
        g = graph_for(blocked)
        m = np.full((ROWS * COLS, ROWS * COLS), -1, np.int16)
        for s in range(ROWS * COLS):
            if not blocked[s]:
                m[s] = g.bfs([s])[0]
        _MATRICES[blocked] = m
    return m


def _tile(x, y):
    tx, ty = int(x) // 8, int(y) // 8 - 3
    return ty * COLS + tx if 0 <= tx < COLS and 0 <= ty < ROWS else -1


class _Trace:
    """Accumulators of one trajectory. Copied when a token is saved."""
    __slots__ = ("steps", "start", "lives_lost", "ghosts_eaten", "frightened_onsets", "min_dist", "min_step", "prev_modes", "prev_fright", "done", "level_cleared")

    def __init__(self):
        self.steps, self.start, self.lives_lost, self.ghosts_eaten, self.frightened_onsets = 0, None, 0, 0, 0
        self.min_dist, self.min_step, self.prev_modes, self.prev_fright, self.done, self.level_cleared = FAR, 0, None, False, False, 0

    def copy(self):
        t = _Trace()
        for k in self.__slots__:
            setattr(t, k, getattr(self, k))
        return t


class PacmanForward(ForwardModel):
    n_actions = 5
    neutral_action = 0

    def __init__(self, mask_mode="stationary", frame_skip=4, collision_mode="legacy"):
        self.collision_mode = str(collision_mode)
        self.sim = PacmanEnv(frame_skip=frame_skip, collision_mode=self.collision_mode)
        if not self.sim.snapshots_supported:
            raise RuntimeError("the native library has no snapshot support (see docs/research/PREDICTIVE_HEADROOM.md)")
        self.sim.reset()
        self.mask_mode = mask_mode
        self._lib, self._o = self.sim._lib, self.sim._obs
        self._trace = _Trace()
        self._D = self._graph = None
        self.steps_simulated = 0                       # lifetime counter, for budgets and benchmarks

    # -- ForwardModel
    def load(self, state):
        fresh = not isinstance(state, tuple)
        self.sim.restore_state(state if fresh else state[0])
        if self._D is None:
            blocked = blocked_bytes(np.ctypeslib.as_array(self._o.tiles))
            self._D, self._graph = distance_matrix(blocked), graph_for(blocked)
        if fresh:
            self._trace = _Trace()
            self._start_record()
        else:
            self._trace = state[1].copy()

    def save(self):
        return self.sim.save_state(), self._trace.copy()

    def candidates(self):
        return [int(i) for i in np.nonzero(action_mask(self.sim._get_obs(), self.mask_mode))[0]]

    def observe(self):
        return self.sim._get_obs()

    def controller_action(self):
        return int(self._lib.pm_bfs_action())

    def close(self):
        self.sim.close()

    # -- recording
    def _modes(self):
        return [int(self._o.ghosts[i][3]) for i in range(4)]

    def _threat_distance(self):
        """Smallest maze distance from Pac-Man to a threat, and the number of threats within 6, from the current private state."""
        p = _tile(self._o.pacman[0], self._o.pacman[1])
        if p < 0:
            return FAR, 0
        best, near = FAR, 0
        for i in range(4):
            if int(self._o.ghosts[i][3]) in (CHASE, SCATTER):
                g = _tile(self._o.ghosts[i][0], self._o.ghosts[i][1])
                d = int(self._D[p, g]) if g >= 0 else -1
                if d >= 0:
                    best = min(best, d)
                    near += d <= 6
        return best, near

    def _start_record(self):
        o, t = self._o, self._trace
        t.start = (int(o.lives), int(o.score), int(o.dots_eaten), int(o.level), int(o.ticks))
        t.prev_modes = self._modes()
        t.prev_fright = any(m == FRIGHTENED for m in t.prev_modes)
        t.min_dist, t.min_step = self._threat_distance()[0], 0

    def step(self, action):
        action = int(action)
        if not 0 <= action < self.n_actions:
            raise ValueError(f"action {action} is not one of the {self.n_actions} primitive actions")
        t, o = self._trace, self._o
        if t.done:
            return True
        over = self._lib.pm_step(action, self.sim.frame_skip, self.sim._pobs)
        self.steps_simulated += 1
        t.steps += 1
        modes = self._modes()
        fright = any(m == FRIGHTENED for m in modes)
        t.ghosts_eaten += sum(1 for a, b in zip(t.prev_modes, modes) if a == FRIGHTENED and b == EYES)
        if fright and not t.prev_fright:
            t.frightened_onsets += 1
        t.prev_modes, t.prev_fright = modes, fright
        d = self._threat_distance()[0]
        if d < t.min_dist:
            t.min_dist, t.min_step = d, t.steps
        lives0, _, _, level0, _ = t.start
        t.lives_lost = max(lives0 - int(o.lives), 0)
        if int(o.level) > level0:
            t.level_cleared = 1
        t.done = bool(over) or t.lives_lost > 0
        return t.done

    def outcome(self):
        o, t = self._o, self._trace
        lives0, score0, dots0, level0, ticks0 = t.start
        tiles = np.ctypeslib.as_array(o.tiles)
        pellet = (tiles == 2) | (tiles == 3)
        p = _tile(o.pacman[0], o.pacman[1])
        end_d, near = self._threat_distance()
        pellet_d, exits, power_d = FAR, 0, FAR
        pills = tiles == 3
        if p >= 0:
            row = self._D[p]
            dd = row[pellet.reshape(-1)]
            dd = dd[dd > 0]
            pellet_d = int(dd.min()) if dd.size else FAR
            pd = row[pills.reshape(-1)]
            pd = pd[pd > 0]
            power_d = int(pd.min()) if pd.size else FAR
            threats = [_tile(o.ghosts[i][0], o.ghosts[i][1]) for i in range(4) if int(o.ghosts[i][3]) in (CHASE, SCATTER)]
            threats = [g for g in threats if g >= 0]
            if threats:
                here = min((int(self._D[p, g]) for g in threats if self._D[p, g] >= 0), default=FAR)
                for n in self._graph.adjacency[p]:
                    dn = min((int(self._D[n, g]) for g in threats if self._D[n, g] >= 0), default=FAR)
                    exits += dn > here
        levels = int(o.level) - level0
        fl = self.sim.timers()[:4]
        return {"steps": t.steps, "ticks": int(o.ticks) - ticks0, "lives_lost": t.lives_lost, "died": int(t.lives_lost > 0), "game_over": int(o.game_over),
                "pellets_eaten": int(o.dots_eaten) - dots0 + 244 * levels, "power_pellets_eaten": t.frightened_onsets, "ghosts_eaten": t.ghosts_eaten,
                "score_delta": int(o.score) - score0, "level_cleared": int(levels > 0), "pellets_remaining": int(pellet.sum()),
                "min_threat_distance": t.min_dist, "min_threat_step": t.min_step, "end_threat_distance": end_d, "threats_within_6_end": near,
                "end_pellet_distance": pellet_d, "frightened_left_end": max(fl), "safe_exits_end": exits,
                "power_pellets_remaining": int(pills.sum()), "end_power_pellet_distance": power_d}

    def describe(self):
        """Circumstance of the loaded state (before any step), for grouping decisions: threat distance (99: none), threats within 6, power pellets on the board, frightened
        ticks left (maximum over ghosts), pellets on the board. Pure measurement; not used by any capability unless it asks."""
        d, near = self._threat_distance()
        tiles = np.ctypeslib.as_array(self._o.tiles)
        return {"threat_distance": d, "threats_within_6": near, "power_pellets": int((tiles == 3).sum()), "frightened_left": max(self.sim.timers()[:4]),
                "pellets": int(((tiles == 2) | (tiles == 3)).sum())}


# -- Pac-Man continuation policies beyond the generic ones in skillforge.forward
class SkillContinuation:
    """Existing skill (a compiled restricted-language skill) where it applies, otherwise `fallback`. Built on the live skill API's state, so it is the same decision a hybrid
    policy's skill would take. Cost: building the skill state each step."""

    def __init__(self, skill, fallback, mask_mode="stationary", step_budget=20000, name="skill"):
        self.skill, self.fallback, self.mask_mode, self.step_budget, self.name = skill, fallback, mask_mode, step_budget, f"{name}+{fallback.name}"

    def reset(self):
        self.fallback.reset()

    def __call__(self, model):
        from skillforge.skills.api import build_state
        raw = model.sim._get_obs()
        r = self.skill.run(build_state(raw, int(model.sim._obs.ticks), self.mask_mode, timers=model.sim.timers()), self.step_budget)
        return r.action if r.usable else self.fallback(model)
