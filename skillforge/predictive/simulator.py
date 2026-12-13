"""Bounded predictive simulation from native snapshots. Strategy-free: this module simulates and reports facts; it never scores or chooses.

    sim = Simulator()                                  # owns ONE private PacmanEnv; never steps anyone else's env
    ctx = SimContext(sim, live=env)                    # one decision: snapshots `env` lazily (read-only) on first use
    ctx = SimContext(sim, snapshot=snap)               # ... or from a stored snapshot (evaluation scenarios)
    outcomes = ctx.outcomes(horizon=20, continuation="controller")
        -> tuple of Outcome dicts, one per LEGAL primitive action (the run's primitive action mask), in action order

For each legal first action the simulator restores the root snapshot into its private env, plays that action for one step and then the
continuation policy for up to `horizon - 1` more steps, stopping early at a lost life, a cleared level or game over. It records factual
outcomes only (life lost, pellets, power pellets, ghosts eaten, score, ghost distances, end-state geometry). Rollouts are deterministic, so
the same root and settings always give the same outcomes.

Shared computation: a SimContext caches outcomes per (horizon, continuation), so every predictive capability evaluated at one decision
(the hybrid wrapper resolves all skills on one state) shares the rollouts. Budget: `max_sim_steps` caps the simulated steps one context may
compute; past it, a request raises SimulationBudgetExceeded (the capability is then unavailable for that state).

Continuation policies (after the first step):
    controller   the engine's pathfinding controller (pm_bfs_action): nearest dot or pellet, avoiding tiles within 2 of a dangerous ghost.
                 DEFAULT. ADVANCED_CAPABILITY_FEASIBILITY.md P7 measured a controller-continuation lookahead at 20 steps as the best of the
                 cheap settings (0.667 advice quality on the controller oracle).
    keep         no input (NOOP): Pac-Man keeps his heading and stops at walls.
    hunt         move toward the nearest frightened ghost (maze distance) while one exists, otherwise the controller.
A learned-policy continuation is not provided (it would run the network inside every rollout); see the development document."""
import ctypes
import functools

import numpy as np

from skillforge.masking import action_mask, is_stopped
from skillforge.skills.maze import COLS, ROWS, blocked_bytes, graph_for

DIR_TO_ACTION = (4, 2, 3, 1)          # pacman.c dir_t (0 right, 1 down, 2 left, 3 up) -> primitive action (skills.api.DIR_TO_ACTION)

CONTINUATIONS = ("controller", "keep", "hunt")
DEFAULT_HORIZON = 20
DEFAULT_CONTINUATION = "controller"
MAX_HORIZON = 60
DEFAULT_MAX_SIM_STEPS = 1200          # per decision (context): about ten distinct (horizon, continuation) settings at 5 actions x 20 steps
VERIFY_STEPS = 4                      # tie-abstain-v2: steps replayed per first action to verify identical futures (future_groups)
SAFE_RADIUS = 10                      # end_safe_tiles: tiles within this maze distance that Pac-Man reaches strictly before every dangerous ghost
NEAR_PELLET_RADIUS = 6                # dangerous_near_power_pellet: Manhattan radius counted when a power pellet is eaten
DANGEROUS = (1, 2)
FRIGHTENED = 3
PELLETS_PER_LEVEL = 244
FAR = 999


class SimulationBudgetExceeded(RuntimeError):
    pass


@functools.lru_cache(maxsize=4)
def distance_table(blocked):
    """All-pairs maze distances (int16 [ROWS*COLS, ROWS*COLS], -1 unreachable) for one maze layout. About 0.1 s once per process and layout."""
    g = graph_for(blocked)
    n = ROWS * COLS
    table = np.full((n, n), -1, dtype=np.int16)
    for s in range(n):
        if not g.blocked[s]:
            table[s] = g.bfs([s])[0]
    return table


def _tile_of(px, py):
    """api._tile_of: playfield tile of a raw pixel position."""
    return min(max(px // 8, 0), COLS - 1), min(max(py // 8 - 3, 0), ROWS - 1)


class Simulator:
    """A private PacmanEnv used only for rollouts. One per live environment (it is not thread-safe). close() when done."""

    def __init__(self, max_sim_steps=DEFAULT_MAX_SIM_STEPS, max_horizon=MAX_HORIZON, mask_mode="stationary"):
        from pacman_gym import PacmanEnv
        self.env = PacmanEnv(frame_skip=4)
        self.max_sim_steps, self.max_horizon, self.mask_mode = int(max_sim_steps), int(max_horizon), mask_mode
        self._timers = (ctypes.c_int32 * 7)()
        self.stats = {"contexts": 0, "rollouts": 0, "shared_rollouts": 0, "sim_steps": 0, "cache_hits": 0}

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    # -- rollouts
    def _ghosts_eaten_counter(self):
        self.env._lib.pm_get_timers(self._timers)
        return int(self._timers[6])

    def rollouts(self, snapshot, horizon, continuation):
        """Outcomes of every legal first action from `snapshot`. Restores into the private env only."""
        if continuation not in CONTINUATIONS:
            raise ValueError(f"continuation must be one of {CONTINUATIONS}")
        if not 1 <= horizon <= self.max_horizon:
            raise ValueError(f"horizon must be in 1..{self.max_horizon}")
        env = self.env
        raw, info = env.restore_state(snapshot)
        root = _Root(raw, info, self.mask_mode)
        out, by_action = [], {}
        for a in root.legal:
            if a == root.heading and not root.blocked and 0 in by_action:
                # while Pac-Man moves, pressing his current heading and giving no input (NOOP) are the same input to the engine (pacman.c
                # input_dir defaults to the current direction), so the future is identical; reuse it (checked by tests/test_predictive.py)
                o = dict(by_action[0], action=int(a))
                self.stats["shared_rollouts"] = self.stats.get("shared_rollouts", 0) + 1
            else:
                env.restore_state(snapshot)
                o = self._rollout(root, a, horizon, continuation)
                self.stats["rollouts"] += 1
            by_action[a] = o
            out.append(o)
        return root, tuple(out)

    # -- verified equivalence of first actions (tie-abstain-v2, skillforge/predictive/ties.py). Never used by the v1 skeletons or by rollouts().
    def future_groups(self, snapshot, horizon, continuation, outcomes):
        """{legal action: representative} where actions with the same representative have VERIFIED identical simulated futures; the representative is
        the lowest action id of its group (always legal). Two first actions are grouped only when
          (a) they are the same input to the engine: NOOP and the current heading while Pac-Man moves (the rule rollouts() already shares), or
          (b) replaying them from `snapshot` (first action, then `continuation`, as in _rollout) gives a byte-identical observation and ghost timers at
              every step up to some step t < VERIFY_STEPS, and a byte-identical native game state at step t. The engine and the continuations are
              deterministic functions of that state, so the remaining steps are identical as well;
        and, in both cases, their recorded outcomes are equal apart from `action`. Equal scores, equal outcome summaries or a merge after
        VERIFY_STEPS are never taken as equivalence: such actions stay separate (and, under v2, can still tie). Restores into the private env only."""
        env = self.env
        raw, info = env.restore_state(snapshot)
        root = _Root(raw, info, self.mask_mode)
        by_action = {int(o["action"]): o for o in outcomes}
        same = lambda a, b: {k: v for k, v in by_action[a].items() if k != "action"} == {k: v for k, v in by_action[b].items() if k != "action"}
        parent = {a: a for a in root.legal}

        def find(a):
            while parent[a] != a:
                a = parent[a]
            return a

        def join(a, b):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)

        if not root.blocked and root.heading in parent and 0 in parent and same(0, root.heading):
            join(0, root.heading)
        k = min(VERIFY_STEPS, int(horizon))
        traces = {}
        for a in root.legal:
            if find(a) != a:
                continue                                  # already the same input as a lower action
            env.restore_state(snapshot)
            traces[a] = self._prefix(root, a, k, continuation)
        acts = sorted(traces)
        for i, a in enumerate(acts):
            for b in acts[i + 1:]:
                if find(a) != find(b) and same(a, b) and _merged(traces[a], traces[b]):
                    join(a, b)
        self.stats["verify_steps"] = self.stats.get("verify_steps", 0) + sum(len(t) for t in traces.values())
        return {a: find(a) for a in root.legal}

    def _prefix(self, root, first, k, continuation):
        """The first `k` steps of a rollout as (observation + ghost timers bytes, native state bytes) per step; stops where _rollout would."""
        env = self.env
        lib, o, p, fs = env._lib, env._obs, env._pobs, env.frame_skip
        lives0, level0 = o.lives, o.level
        out = []
        for t in range(k):
            a = first if t == 0 else (lib.pm_bfs_action() if continuation == "controller" else 0 if continuation == "keep" else self._hunt(root.table, root.graph))
            done = lib.pm_step(int(a), fs, p)
            lib.pm_get_timers(self._timers)
            out.append((ctypes.string_at(ctypes.addressof(o), ctypes.sizeof(o)) + bytes(self._timers), env.save_state().data))
            if o.lives < lives0 or done or o.level != level0:
                break
        return out

    def branch(self, snapshot, first, horizon, continuation=DEFAULT_CONTINUATION, lead=None, lead_steps=0, trace=False):
        """The outcome of ONE first action from `snapshot` (any horizon up to 10 x max_horizon; used by evaluations, not by capabilities).
        `lead` (optional, evaluations only): a callable(env) -> primitive action or None, asked at each of the first `lead_steps` steps; while it returns
        an action that action is played (a capability acting for several consecutive steps), and from its first None on the continuation plays.
        `first` is played at step 0 when `lead` returns None there. Without `lead` the rollout and its outcome are exactly the original ones."""
        if continuation not in CONTINUATIONS or not 1 <= horizon <= 10 * self.max_horizon:
            raise ValueError("bad continuation or horizon")
        raw, info = self.env.restore_state(snapshot)
        root = _Root(raw, info, self.mask_mode)
        self.env.restore_state(snapshot)
        return self._rollout(root, int(first), int(horizon), continuation, lead, int(lead_steps), bool(trace))

    def _rollout(self, root, first, horizon, continuation, lead=None, lead_steps=0, trace=False):
        """One rollout. `trace` (evaluations only, skillforge.predictive.navigation): the outcome also carries "trace", one (tile, heading, distance to the
        nearest dot or power pellet) per simulated step; without it the outcome is exactly the original one (predict() never asks for a trace)."""
        env = self.env
        lib, o, p, fs = env._lib, env._obs, env._pobs, env.frame_skip
        table = root.table
        lives0, level0, dots0, score0 = o.lives, o.level, o.dots_eaten, o.score
        eaten0 = self._ghosts_eaten_counter()
        eaten_prev, ghosts_eaten = eaten0, 0
        pills = list(root.pills)
        life_lost = game_over = level_cleared = False
        death_step = first_pill_step = first_dot_step = -1
        near_at_pill = -1
        power_eaten = 0
        min_ghost = FAR
        steps = 0
        first_tile = None
        leading, lead_used = lead is not None, 0
        path = [] if trace else None
        for t in range(horizon):
            led = None
            if leading and t < lead_steps:
                led = lead(env)
                if led is None:
                    leading = False
                else:
                    lead_used += 1
            if led is not None:
                a = led
            elif t == 0:
                a = first
            elif continuation == "controller":
                a = lib.pm_bfs_action()
            elif continuation == "keep":
                a = 0
            else:
                a = self._hunt(table, root.graph)
            done = lib.pm_step(int(a), fs, p)
            steps += 1
            if o.lives < lives0:
                life_lost, death_step = True, t
                game_over = bool(done)
                break
            if done:
                game_over = True
                break
            if o.level != level0:
                level_cleared = True
                break
            ptx, pty = _tile_of(o.pacman[0], o.pacman[1])
            if t == 0:
                first_tile = (ptx, pty)
            if path is not None:
                tiles_now = np.ctypeslib.as_array(o.tiles)
                pel = np.flatnonzero((tiles_now == 2) | (tiles_now == 3))
                dp = table[pty * COLS + ptx][pel] if pel.size else np.zeros(0, np.int16)
                dp = dp[dp >= 0]
                path.append(((ptx, pty), int(o.pacman[2]), int(dp.min()) if dp.size else -1))
            if first_dot_step < 0 and o.dots_eaten != dots0:
                first_dot_step = t
            near = 0
            for i in range(4):
                g = o.ghosts[i]
                if g[3] in DANGEROUS:
                    gx, gy = _tile_of(g[0], g[1])
                    d = abs(gx - ptx) + abs(gy - pty)
                    if d < min_ghost:
                        min_ghost = d
                    if d <= NEAR_PELLET_RADIUS:
                        near += 1
            if pills:
                for k in range(len(pills) - 1, -1, -1):
                    x, y = pills[k]
                    if o.tiles[y][x] != 3:
                        pills.pop(k)
                        power_eaten += 1
                        if first_pill_step < 0:
                            first_pill_step, near_at_pill = t, near
            e = self._ghosts_eaten_counter()
            if e > eaten_prev:
                ghosts_eaten += e - eaten_prev
            eaten_prev = e
        self.stats["sim_steps"] += steps
        pellets = (o.dots_eaten - dots0) + PELLETS_PER_LEVEL * (o.level - level0)       # the reward wrapper's rule (envs.RewardObjective)
        end = self._end_facts(root, table) if not (life_lost or game_over or level_cleared) else _NO_END
        if lead is not None:
            end = dict(end, lead_steps_used=lead_used)          # only lead rollouts carry the key: every original outcome dict is unchanged
        if path is not None:
            end = dict(end, trace=path)                         # only traced (evaluation) rollouts carry it
        return {
            "action": int(first), "horizon": int(horizon), "continuation": continuation, "steps": steps,
            "life_lost": life_lost, "death_step": death_step, "game_over": game_over, "level_cleared": level_cleared,
            "pellets_eaten": int(pellets), "first_pellet_step": first_dot_step, "power_pellets_eaten": power_eaten, "first_power_pellet_step": first_pill_step,
            "dangerous_near_power_pellet": near_at_pill, "ghosts_eaten": ghosts_eaten, "score_gain": int(o.score - score0),
            "min_ghost_distance": min_ghost if min_ghost < FAR else -1,
            "first_tile": first_tile if first_tile is not None else root.player_tile,
            **end,
            "isolated_pellets_start": root.isolated,
        }

    def _hunt(self, table, graph):
        o = self.env._obs
        targets = []
        for i in range(4):
            g = o.ghosts[i]
            if g[3] == FRIGHTENED:
                gx, gy = _tile_of(g[0], g[1])
                targets.append(gy * COLS + gx)
        if not targets:
            return self.env._lib.pm_bfs_action()
        px, py = _tile_of(o.pacman[0], o.pacman[1])
        best, best_d = None, None
        for a, n in graph.moves[py * COLS + px]:
            d = min((int(table[n, t]) for t in targets if table[n, t] >= 0), default=None)
            if d is not None and (best_d is None or d < best_d):
                best, best_d = a, d
        return best if best is not None else self.env._lib.pm_bfs_action()

    def _end_facts(self, root, table):
        o = self.env._obs
        ptx, pty = _tile_of(o.pacman[0], o.pacman[1])
        node = pty * COLS + ptx
        row = table[node].astype(np.int32)
        ghosts = []
        frightened_left = 0
        frightened_n = 0
        self.env._lib.pm_get_timers(self._timers)
        for i in range(4):
            g = o.ghosts[i]
            if g[3] in DANGEROUS:
                gx, gy = _tile_of(g[0], g[1])
                ghosts.append(gy * COLS + gx)
            elif g[3] == FRIGHTENED:
                frightened_n += 1
                frightened_left = max(frightened_left, int(self._timers[i]))
        tiles = np.ctypeslib.as_array(o.tiles)
        pellet = (tiles == 2) | (tiles == 3)
        pellet_nodes = np.flatnonzero(pellet)
        pill_nodes = np.flatnonzero(tiles == 3)
        dpp = row[pill_nodes] if pill_nodes.size else np.zeros(0, np.int32)
        dpp = dpp[dpp >= 0]
        end_pill = int(dpp.min()) if dpp.size else -1
        if pellet_nodes.size:
            dp = row[pellet_nodes]
            dp = dp[dp >= 0]
            end_pellet = int(dp.min()) if dp.size else -1
        else:
            end_pellet = -1
        if ghosts:
            gd = table[ghosts].astype(np.int32)
            gd[gd < 0] = FAR
            gmin = gd.min(axis=0)
            dd = gmin[node]
            end_danger = int(dd) if dd < FAR else -1
            safe = int(np.count_nonzero((row >= 0) & (row <= SAFE_RADIUS) & (row < gmin)))
        else:
            end_danger = -1
            safe = int(np.count_nonzero((row >= 0) & (row <= SAFE_RADIUS)))
        return {"end_tile": (ptx, pty), "end_danger_distance": end_danger, "end_pellet_distance": end_pellet, "end_safe_tiles": safe, "end_power_pellet_distance": end_pill,
                "end_pellets_remaining": int(pellet_nodes.size), "end_isolated_pellets": _isolated(pellet),
                "end_frightened_ghosts": frightened_n, "end_frightened_ticks_left": frightened_left}


# end-state facts are undefined once the rollout stopped at a lost life, game over or a cleared level (the engine has reset the actors)
_NO_END = {"end_tile": None, "end_danger_distance": -1, "end_pellet_distance": -1, "end_safe_tiles": 0, "end_power_pellet_distance": -1, "end_pellets_remaining": -1,
           "end_isolated_pellets": -1, "end_frightened_ghosts": 0, "end_frightened_ticks_left": 0}


def _merged(ta, tb):
    """True when two step prefixes (Simulator._prefix) observe the same at every step up to one where the native game states are identical."""
    for (obs_a, state_a), (obs_b, state_b) in zip(ta, tb):
        if obs_a != obs_b:
            return False
        if state_a == state_b:
            return True
    return False


def _isolated(pellet):
    """Pellets with no pellet in any of the four neighbouring tiles (stranded single pellets that cost a detour later)."""
    n = np.zeros_like(pellet)
    n[1:, :] |= pellet[:-1, :]
    n[:-1, :] |= pellet[1:, :]
    n[:, 1:] |= pellet[:, :-1]
    n[:, :-1] |= pellet[:, 1:]
    return int(np.count_nonzero(pellet & ~n))


class _Root:
    """Facts of the root state shared by every rollout of one context."""

    def __init__(self, raw, info, mask_mode):
        tiles = raw["tiles"]
        blocked = blocked_bytes(tiles)
        self.graph, self.table = graph_for(blocked), distance_table(blocked)
        self.legal = tuple(int(a) for a in np.flatnonzero(action_mask(raw, mask_mode)))
        self.pills = tuple((int(x), int(y)) for y, x in zip(*np.nonzero(tiles == 3)))
        self.player_tile = _tile_of(int(raw["pacman"][0]), int(raw["pacman"][1]))
        self.heading = DIR_TO_ACTION[int(raw["pacman"][2])]
        self.blocked = bool(is_stopped(raw))
        self.isolated = _isolated((tiles == 2) | (tiles == 3))
        self.ticks = int(info["ticks"])


class SimContext:
    """The simulation view of ONE decision state. Give it either the live env (`live`, snapshotted lazily and read-only) or a `snapshot`.
    outcomes() results are cached per (horizon, continuation): every capability resolved on this state shares them."""

    def __init__(self, simulator, live=None, snapshot=None):
        if (live is None) == (snapshot is None):
            raise ValueError("give exactly one of live= or snapshot=")
        self.simulator, self._live, self._snapshot = simulator, live, snapshot
        self._cache, self.sim_steps = {}, 0
        simulator.stats["contexts"] += 1

    @property
    def snapshot(self):
        if self._snapshot is None:
            self._snapshot = self._live.save_state()          # read-only: the live game is not stepped or restored
        return self._snapshot

    def outcomes(self, horizon=DEFAULT_HORIZON, continuation=DEFAULT_CONTINUATION):
        key = (int(horizon), continuation)
        if key in self._cache:
            self.simulator.stats["cache_hits"] += 1
            return self._cache[key]
        before = self.simulator.stats["sim_steps"]
        cost = int(horizon) * 5
        if self.sim_steps + cost > self.simulator.max_sim_steps:
            raise SimulationBudgetExceeded(f"simulation budget of {self.simulator.max_sim_steps} steps per decision exceeded")
        _, outs = self.simulator.rollouts(self.snapshot, int(horizon), continuation)
        self.sim_steps += self.simulator.stats["sim_steps"] - before
        self._cache[key] = outs
        return outs

    def future_groups(self, horizon=DEFAULT_HORIZON, continuation=DEFAULT_CONTINUATION):
        """Simulator.future_groups for this state's outcomes(horizon, continuation), cached like them. Only the tie-abstain-v2 skeleton asks for it;
        the replayed steps count toward the per-decision simulation budget."""
        key = ("groups", int(horizon), continuation)
        if key in self._cache:
            self.simulator.stats["cache_hits"] += 1
            return self._cache[key]
        outs = self.outcomes(horizon, continuation)
        cost = min(VERIFY_STEPS, int(horizon)) * len(outs)
        if self.sim_steps + cost > self.simulator.max_sim_steps:
            raise SimulationBudgetExceeded(f"simulation budget of {self.simulator.max_sim_steps} steps per decision exceeded")
        before = self.simulator.stats.get("verify_steps", 0)
        groups = self.simulator.future_groups(self.snapshot, int(horizon), continuation, outs)
        self.sim_steps += self.simulator.stats.get("verify_steps", 0) - before
        self._cache[key] = groups
        return groups
