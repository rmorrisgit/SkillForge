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


def _build_nbr4():
    """Precomputed (ROWS*COLS, 4) Cartesian 4-neighbour table with sentinel index ROWS*COLS for out-of-bounds."""
    n = ROWS * COLS
    nbr = np.full((n, 4), n, dtype=np.int16)
    for y in range(ROWS):
        row0 = y * COLS
        for x in range(COLS):
            idx = row0 + x
            if y > 0:
                nbr[idx, 0] = idx - COLS
            if y < ROWS - 1:
                nbr[idx, 1] = idx + COLS
            if x > 0:
                nbr[idx, 2] = idx - 1
            if x < COLS - 1:
                nbr[idx, 3] = idx + 1
    return nbr


_NBR4 = _build_nbr4()


class _DistData:
    """Derived distance lookup structures for one maze layout (cached once per process and layout)."""
    __slots__ = ("table", "table_far", "safe_nodes", "safe_dists")

    def __init__(self, blocked):
        table = distance_table(blocked)
        self.table = table
        self.table_far = np.where(table < 0, FAR, table).astype(np.int16)
        n = ROWS * COLS
        safe_nodes = []
        safe_dists = []
        for s in range(n):
            row = table[s]
            nodes = np.flatnonzero((row >= 0) & (row <= SAFE_RADIUS)).astype(np.int16)
            safe_nodes.append(nodes)
            safe_dists.append(row[nodes])
        self.safe_nodes = tuple(safe_nodes)
        self.safe_dists = tuple(safe_dists)


@functools.lru_cache(maxsize=4)
def _dist_data(blocked):
    return _DistData(blocked)


def _tile_of(px, py):
    """api._tile_of: playfield tile of a raw pixel position."""
    return min(max(px // 8, 0), COLS - 1), min(max(py // 8 - 3, 0), ROWS - 1)


class Simulator:
    """A private PacmanEnv used only for rollouts. One per live environment (it is not thread-safe). close() when done."""

    def __init__(self, max_sim_steps=DEFAULT_MAX_SIM_STEPS, max_horizon=MAX_HORIZON, mask_mode="stationary", collision_mode="legacy"):
        from pacman_gym import PacmanEnv
        self.collision_mode = str(collision_mode)
        self.env = PacmanEnv(frame_skip=4, collision_mode=self.collision_mode)
        self.max_sim_steps, self.max_horizon, self.mask_mode = int(max_sim_steps), int(max_horizon), mask_mode
        self._timers = (ctypes.c_int32 * 7)()
        # Zero-copy views onto the private env's in-place PmObs buffer (avoids per-step ctypes wrapper allocations).
        self._tiles_arr = np.ctypeslib.as_array(self.env._obs.tiles)
        self._tiles_flat = self._tiles_arr.ravel()
        self._tiles_mv = memoryview(self.env._obs.tiles).cast("B")
        self._ghosts_mv = memoryview(self.env._obs.ghosts).cast("B").cast("h")
        self._pacman_mv = memoryview(self.env._obs.pacman).cast("B").cast("h")
        self._obs_addr = ctypes.addressof(self.env._obs)
        self._obs_size = ctypes.sizeof(self.env._obs)
        self._pellet_pad = np.zeros(ROWS * COLS + 1, dtype=np.bool_)
        self.stats = {"contexts": 0, "rollouts": 0, "shared_rollouts": 0, "sim_steps": 0, "cache_hits": 0}

    def close(self):
        if self.env is not None:
            self._tiles_arr = self._tiles_flat = None
            self._tiles_mv = self._ghosts_mv = self._pacman_mv = None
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
        root, outs_by_h, _ = self.rollouts_multi(snapshot, (int(horizon),), continuation, capture_prefix=False)
        return root, outs_by_h[int(horizon)]

    def rollouts_multi(self, snapshot, horizons, continuation, root=None, capture_prefix=False):
        """Outcomes of every legal first action from `snapshot` at every horizon in `horizons` in ONE pass up to max(horizons).
        When `capture_prefix` is True, also captures the first VERIFY_STEPS (obs+timers, state) bytes in-flight so future_groups()
        can verify identical futures without replaying the engine."""
        if continuation not in CONTINUATIONS:
            raise ValueError(f"continuation must be one of {CONTINUATIONS}")
        hs = tuple(sorted({int(h) for h in horizons}))
        if not hs or hs[0] < 1 or hs[-1] > self.max_horizon:
            raise ValueError(f"horizon must be in 1..{self.max_horizon}")
        env = self.env
        already_restored = False
        if root is None:
            raw, info = env.restore_state(snapshot)
            root = _Root(raw, info, self.mask_mode)
            already_restored = True
        by_action = {}
        prefixes = {} if capture_prefix else None
        for a in root.legal:
            if a == root.heading and not root.blocked and 0 in by_action:
                # while Pac-Man moves, pressing his current heading and giving no input (NOOP) are the same input to the engine (pacman.c
                # input_dir defaults to the current direction), so the future is identical; reuse it (checked by tests/test_predictive.py)
                by_action[a] = {h: dict(by_action[0][h], action=int(a)) for h in hs}
                self.stats["shared_rollouts"] = self.stats.get("shared_rollouts", 0) + 1
            else:
                if already_restored:
                    already_restored = False
                else:
                    env.restore_state(snapshot)
                res_by_h, pref = self._rollout_multi(root, a, hs, continuation, capture_prefix=capture_prefix)
                by_action[a] = res_by_h
                if capture_prefix:
                    prefixes[a] = pref
                self.stats["rollouts"] += 1
        if len(hs) > 1:
            self.stats["fused_horizons"] = self.stats.get("fused_horizons", 0) + (len(hs) - 1)
        outs_by_h = {h: tuple(by_action[a][h] for a in root.legal) for h in hs}
        return root, outs_by_h, prefixes

    # -- verified equivalence of first actions (tie-abstain-v2, skillforge/predictive/ties.py). Never used by the v1 skeletons or by rollouts().
    def future_groups(self, snapshot, horizon, continuation, outcomes, root=None, prefixes=None):
        """{legal action: representative} where actions with the same representative have VERIFIED identical simulated futures; the representative is
        the lowest action id of its group (always legal). Two first actions are grouped only when
          (a) they are the same input to the engine: NOOP and the current heading while Pac-Man moves (the rule rollouts() already shares), or
          (b) replaying them from `snapshot` (first action, then `continuation`, as in _rollout) gives a byte-identical observation and ghost timers at
              every step up to some step t < VERIFY_STEPS, and a byte-identical native game state at step t. The engine and the continuations are
              deterministic functions of that state, so the remaining steps are identical as well;
        and, in both cases, their recorded outcomes are equal apart from `action`. Equal scores, equal outcome summaries or a merge after
        VERIFY_STEPS are never taken as equivalence: such actions stay separate (and, under v2, can still tie). Restores into the private env only."""
        env = self.env
        already_restored = False
        if root is None:
            raw, info = env.restore_state(snapshot)
            root = _Root(raw, info, self.mask_mode)
            already_restored = True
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
        replayed_steps = 0
        for a in root.legal:
            if find(a) != a:
                continue                                  # already the same input as a lower action
            if prefixes is not None and a in prefixes:
                traces[a] = prefixes[a][:k]
            else:
                if already_restored:
                    already_restored = False
                else:
                    env.restore_state(snapshot)
                tr = self._prefix(root, a, k, continuation)
                traces[a] = tr
                replayed_steps += len(tr)
        acts = sorted(traces)
        for i, a in enumerate(acts):
            for b in acts[i + 1:]:
                if find(a) != find(b) and same(a, b) and _merged(traces[a], traces[b]):
                    join(a, b)
        if replayed_steps:
            self.stats["verify_steps"] = self.stats.get("verify_steps", 0) + replayed_steps
        elif prefixes is not None:
            self.stats["prefix_cache_hits"] = self.stats.get("prefix_cache_hits", 0) + 1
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
            out.append((ctypes.string_at(self._obs_addr, self._obs_size) + bytes(self._timers), env.save_state().data))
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
        if lead is None and not trace:
            outs_by_h, _ = self._rollout_multi(root, int(first), (int(horizon),), continuation, capture_prefix=False)
            return outs_by_h[int(horizon)]
        return self._rollout(root, int(first), int(horizon), continuation, lead, int(lead_steps), bool(trace))

    def _rollout_multi(self, root, first, horizons, continuation, capture_prefix=False):
        """Single fused rollout capturing exact outcomes at every horizon in sorted tuple `horizons` and optional VERIFY_STEPS prefix traces."""
        env = self.env
        lib, o, p, fs = env._lib, env._obs, env._pobs, env.frame_skip
        dist_data = root.dist_data
        table, graph = root.table, root.graph
        tiles_mv, ghosts_mv, pacman_mv = self._tiles_mv, self._ghosts_mv, self._pacman_mv
        timers, obs_addr, obs_size = self._timers, self._obs_addr, self._obs_size
        lives0, level0, dots0, score0 = o.lives, o.level, o.dots_eaten, o.score
        lib.pm_get_timers(timers)
        eaten_prev, ghosts_eaten = int(timers[6]), 0
        score_prev = score0
        pill_idx = list(root.pill_indices)
        life_lost = game_over = level_cleared = False
        death_step = first_pill_step = first_dot_step = -1
        near_at_pill = -1
        power_eaten = 0
        min_ghost = FAR
        steps = 0
        first_tile = None
        h_max = horizons[-1]
        h_i = 0
        n_h = len(horizons)
        next_h = horizons[0]
        outcomes_by_h = {}
        prefix = [] if capture_prefix else None
        prefix_k = min(VERIFY_STEPS, h_max) if capture_prefix else 0
        is_ctrl = continuation == "controller"
        is_keep = continuation == "keep"
        pm_step = lib.pm_step
        pm_bfs = lib.pm_bfs_action
        pm_timers = lib.pm_get_timers
        first_int = int(first)
        for t in range(h_max):
            if t == 0:
                a = first_int
            elif is_ctrl:
                a = pm_bfs()
            elif is_keep:
                a = 0
            else:
                a = self._hunt(table, graph)
            done = pm_step(a, fs, p)
            steps += 1
            if prefix is not None and t < prefix_k:
                pm_timers(timers)
                prefix.append((ctypes.string_at(obs_addr, obs_size) + bytes(timers), env.save_state().data))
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
            px = pacman_mv[0] >> 3
            ptx = 0 if px < 0 else (27 if px > 27 else px)
            py = (pacman_mv[1] >> 3) - 3
            pty = 0 if py < 0 else (30 if py > 30 else py)
            if t == 0:
                first_tile = (ptx, pty)
            if first_dot_step < 0 and o.dots_eaten != dots0:
                first_dot_step = t
            near = 0
            for base in (0, 5, 10, 15):
                gs = ghosts_mv[base + 3]
                if gs == 1 or gs == 2:
                    gx = ghosts_mv[base] >> 3
                    gx = 0 if gx < 0 else (27 if gx > 27 else gx)
                    gy = (ghosts_mv[base + 1] >> 3) - 3
                    gy = 0 if gy < 0 else (30 if gy > 30 else gy)
                    d = (gx - ptx if gx >= ptx else ptx - gx) + (gy - pty if gy >= pty else pty - gy)
                    if d < min_ghost:
                        min_ghost = d
                    if d <= NEAR_PELLET_RADIUS:
                        near += 1
            if pill_idx:
                for k in range(len(pill_idx) - 1, -1, -1):
                    if tiles_mv[pill_idx[k]] != 3:
                        pill_idx.pop(k)
                        power_eaten += 1
                        if first_pill_step < 0:
                            first_pill_step, near_at_pill = t, near
            # pacman.c only mutates num_ghosts_eaten on power pill (+50) or ghost eaten (+200/+400/+800/+1600)
            cur_score = o.score
            if cur_score - score_prev >= 50:
                pm_timers(timers)
                e = int(timers[6])
                if e > eaten_prev:
                    ghosts_eaten += e - eaten_prev
                eaten_prev = e
            score_prev = cur_score
            if steps == next_h:
                pellets = (o.dots_eaten - dots0) + PELLETS_PER_LEVEL * (o.level - level0)
                end = self._end_facts(root, dist_data)
                outcomes_by_h[next_h] = {
                    "action": first_int, "horizon": next_h, "continuation": continuation, "steps": steps,
                    "life_lost": False, "death_step": -1, "game_over": False, "level_cleared": False,
                    "pellets_eaten": int(pellets), "first_pellet_step": first_dot_step, "power_pellets_eaten": power_eaten,
                    "first_power_pellet_step": first_pill_step, "dangerous_near_power_pellet": near_at_pill,
                    "ghosts_eaten": ghosts_eaten, "score_gain": int(cur_score - score0),
                    "min_ghost_distance": min_ghost if min_ghost < FAR else -1,
                    "first_tile": first_tile if first_tile is not None else root.player_tile,
                    **end,
                    "isolated_pellets_start": root.isolated,
                }
                h_i += 1
                if h_i < n_h:
                    next_h = horizons[h_i]
        self.stats["sim_steps"] += steps
        if h_i < n_h:
            pellets = (o.dots_eaten - dots0) + PELLETS_PER_LEVEL * (o.level - level0)
            base_out = {
                "action": first_int, "continuation": continuation, "steps": steps,
                "life_lost": life_lost, "death_step": death_step, "game_over": game_over, "level_cleared": level_cleared,
                "pellets_eaten": int(pellets), "first_pellet_step": first_dot_step, "power_pellets_eaten": power_eaten,
                "first_power_pellet_step": first_pill_step, "dangerous_near_power_pellet": near_at_pill,
                "ghosts_eaten": ghosts_eaten, "score_gain": int(o.score - score0),
                "min_ghost_distance": min_ghost if min_ghost < FAR else -1,
                "first_tile": first_tile if first_tile is not None else root.player_tile,
                **_NO_END,
                "isolated_pellets_start": root.isolated,
            }
            for rem_h in horizons[h_i:]:
                outcomes_by_h[rem_h] = {**base_out, "horizon": rem_h}
        return outcomes_by_h, prefix

    def _rollout(self, root, first, horizon, continuation, lead=None, lead_steps=0, trace=False):
        """One rollout with optional lead/trace (evaluations only, skillforge.predictive.navigation)."""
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
                tiles_now = self._tiles_arr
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
        end = self._end_facts(root, root.dist_data) if not (life_lost or game_over or level_cleared) else _NO_END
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
        ghosts_mv = self._ghosts_mv
        targets = []
        for base in (0, 5, 10, 15):
            if ghosts_mv[base + 3] == FRIGHTENED:
                gx = ghosts_mv[base] >> 3
                gx = 0 if gx < 0 else (27 if gx > 27 else gx)
                gy = (ghosts_mv[base + 1] >> 3) - 3
                gy = 0 if gy < 0 else (30 if gy > 30 else gy)
                targets.append(gy * COLS + gx)
        if not targets:
            return self.env._lib.pm_bfs_action()
        px, py = _tile_of(self._pacman_mv[0], self._pacman_mv[1])
        best, best_d = None, None
        for a, n in graph.moves[py * COLS + px]:
            d = min((int(table[n, t]) for t in targets if table[n, t] >= 0), default=None)
            if d is not None and (best_d is None or d < best_d):
                best, best_d = a, d
        return best if best is not None else self.env._lib.pm_bfs_action()

    def _isolated_fast(self, pellet_flat, pellet_nodes):
        if not pellet_nodes.size:
            return 0
        pad = self._pellet_pad
        pad[:ROWS * COLS] = pellet_flat
        return int(np.count_nonzero(~pad[_NBR4[pellet_nodes]].any(axis=1)))

    def _end_facts(self, root, dist_data):
        pacman_mv, ghosts_mv = self._pacman_mv, self._ghosts_mv
        px = pacman_mv[0] >> 3
        ptx = 0 if px < 0 else (27 if px > 27 else px)
        py = (pacman_mv[1] >> 3) - 3
        pty = 0 if py < 0 else (30 if py > 30 else py)
        node = pty * COLS + ptx
        ghosts = []
        frightened_ids = []
        for i, base in enumerate((0, 5, 10, 15)):
            gs = ghosts_mv[base + 3]
            if gs == 1 or gs == 2:
                gx = ghosts_mv[base] >> 3
                gx = 0 if gx < 0 else (27 if gx > 27 else gx)
                gy = (ghosts_mv[base + 1] >> 3) - 3
                gy = 0 if gy < 0 else (30 if gy > 30 else gy)
                ghosts.append(gy * COLS + gx)
            elif gs == FRIGHTENED:
                frightened_ids.append(i)
        frightened_n = len(frightened_ids)
        if frightened_n:
            self.env._lib.pm_get_timers(self._timers)
            frightened_left = max(int(self._timers[i]) for i in frightened_ids)
        else:
            frightened_left = 0
        tiles_flat = self._tiles_flat
        pellet_flat = (tiles_flat == 2) | (tiles_flat == 3)
        pellet_nodes = np.flatnonzero(pellet_flat)
        pill_nodes = np.flatnonzero(tiles_flat == 3)
        table_far = dist_data.table_far
        row_far = table_far[node]
        if pill_nodes.size:
            d = int(row_far[pill_nodes].min())
            end_pill = d if d < FAR else -1
        else:
            end_pill = -1
        if pellet_nodes.size:
            d = int(row_far[pellet_nodes].min())
            end_pellet = d if d < FAR else -1
        else:
            end_pellet = -1
        sn = dist_data.safe_nodes[node]
        if ghosts:
            dd = min(int(table_far[g, node]) for g in ghosts)
            end_danger = dd if dd < FAR else -1
            if not sn.size:
                safe = 0
            elif len(ghosts) == 1:
                safe = int(np.count_nonzero(dist_data.safe_dists[node] < table_far[ghosts[0], sn]))
            else:
                safe = int(np.count_nonzero(dist_data.safe_dists[node] < table_far[ghosts][:, sn].min(axis=0)))
        else:
            end_danger = -1
            safe = int(sn.size)
        return {"end_tile": (ptx, pty), "end_danger_distance": end_danger, "end_pellet_distance": end_pellet, "end_safe_tiles": safe, "end_power_pellet_distance": end_pill,
                "end_pellets_remaining": int(pellet_nodes.size), "end_isolated_pellets": self._isolated_fast(pellet_flat, pellet_nodes),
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
        self.graph = graph_for(blocked)
        self.dist_data = _dist_data(blocked)
        self.table = self.dist_data.table
        self.legal = tuple(int(a) for a in np.flatnonzero(action_mask(raw, mask_mode)))
        self.pills = tuple((int(x), int(y)) for y, x in zip(*np.nonzero(tiles == 3)))
        self.pill_indices = tuple(y * COLS + x for x, y in self.pills)
        self.player_tile = _tile_of(int(raw["pacman"][0]), int(raw["pacman"][1]))
        self.heading = DIR_TO_ACTION[int(raw["pacman"][2])]
        self.blocked = bool(is_stopped(raw))
        self.isolated = _isolated((tiles == 2) | (tiles == 3))
        self.ticks = int(info["ticks"])


class SimContext:
    """The simulation view of ONE decision state. Give it either the live env (`live`, snapshotted lazily and read-only) or a `snapshot`.
    outcomes() results are cached per (horizon, continuation): every capability resolved on this state shares them.
    When `set_plan(horizons_by_cont, group_horizons_by_cont)` is supplied (by HybridActionSpace), a single rollout up to the requested
    horizon captures intermediate planned horizons and in-flight VERIFY_STEPS prefixes for future_groups() with zero redundant simulation."""

    def __init__(self, simulator, live=None, snapshot=None):
        if (live is None) == (snapshot is None):
            raise ValueError("give exactly one of live= or snapshot=")
        self.simulator, self._live, self._snapshot = simulator, live, snapshot
        self._cache, self.sim_steps = {}, 0
        self._root = None
        self._prefix_cache = {}
        self._planned_horizons = {}
        self._planned_groups = {}
        simulator.stats["contexts"] += 1

    def set_plan(self, planned_horizons, planned_groups=None):
        """Hint which horizons (and which horizons need future_groups) capabilities in this decision may request per continuation.
        Only ever captures horizons <= the currently requested horizon, so non-applicable longer horizons are never simulated."""
        self._planned_horizons = planned_horizons or {}
        self._planned_groups = planned_groups or {}

    @property
    def snapshot(self):
        if self._snapshot is None:
            self._snapshot = self._live.save_state()          # read-only: the live game is not stepped or restored
        return self._snapshot

    def outcomes(self, horizon=DEFAULT_HORIZON, continuation=DEFAULT_CONTINUATION):
        h = int(horizon)
        key = (h, continuation)
        if key in self._cache:
            self.simulator.stats["cache_hits"] += 1
            return self._cache[key]
        before = self.simulator.stats["sim_steps"]
        cost = h * 5
        if self.sim_steps + cost > self.simulator.max_sim_steps:
            raise SimulationBudgetExceeded(f"simulation budget of {self.simulator.max_sim_steps} steps per decision exceeded")
        # Capture any planned shorter horizons along the way (never exceeding requested `h`).
        planned = self._planned_horizons.get(continuation, ())
        targets = tuple(sorted({h} | {ph for ph in planned if ph <= h and (ph, continuation) not in self._cache}))
        group_hs = self._planned_groups.get(continuation, ())
        capture_prefix = (continuation not in self._prefix_cache) and any(th in group_hs for th in targets)
        root, outs_by_h, prefixes = self.simulator.rollouts_multi(
            self.snapshot, targets, continuation, root=self._root, capture_prefix=capture_prefix
        )
        self._root = root
        self.sim_steps += self.simulator.stats["sim_steps"] - before
        for th, outs in outs_by_h.items():
            self._cache[(th, continuation)] = outs
        if prefixes is not None:
            self._prefix_cache[continuation] = prefixes
        return self._cache[key]

    def future_groups(self, horizon=DEFAULT_HORIZON, continuation=DEFAULT_CONTINUATION):
        """Simulator.future_groups for this state's outcomes(horizon, continuation), cached like them. Only the tie-abstain-v2 skeleton asks for it;
        the replayed steps count toward the per-decision simulation budget."""
        h = int(horizon)
        key = ("groups", h, continuation)
        if key in self._cache:
            self.simulator.stats["cache_hits"] += 1
            return self._cache[key]
        outs = self.outcomes(h, continuation)
        prefixes = self._prefix_cache.get(continuation)
        cost = min(VERIFY_STEPS, h) * len(outs)
        if self.sim_steps + cost > self.simulator.max_sim_steps:
            raise SimulationBudgetExceeded(f"simulation budget of {self.simulator.max_sim_steps} steps per decision exceeded")
        before = self.simulator.stats.get("verify_steps", 0)
        groups = self.simulator.future_groups(self.snapshot, h, continuation, outs, root=self._root, prefixes=prefixes)
        self.sim_steps += self.simulator.stats.get("verify_steps", 0) - before
        self._cache[key] = groups
        return groups
