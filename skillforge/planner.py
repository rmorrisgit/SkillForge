"""EXPERIMENTAL predictive planner for Pac-Man (no learning, no training). Human-designed: its strategies and scoring are written by hand, so it is a
planning baseline / diagnostic controller, never an LLM discovery, and nothing here is registered in a capability library.

Method: rollout policy improvement over the validated native pathfinding controller (Bertsekas-style rollout; the base policy is
PacmanEnv.baseline_action, played natively by step_many with action -1). At a decision point the live game state is saved and restored into a
private simulator copy (PacmanEnv.fork); each CANDIDATE is an open-loop prefix of held directions (depth 1 or 2 segments of `hold` steps, beam
pruned) or a named strategy, followed by the controller for the rest of `horizon` steps, simulated in a few native step_many calls. The game is
deterministic given its state, so each rollout is the exact future of that action sequence. Candidates may also come from capabilities
(`proposers`: callables raw -> action, e.g. LLM-discovered capabilities, labelled by origin) as a held first segment.

Decomposed objective estimates (kept per candidate, inspectable in `last_decision`), measured on the simulated future:
    survival     -(gamma ** t_death) if a life is lost within the horizon, else 0
    pellets      dots and power pellets eaten (244 per cleared level)
    level        levels cleared
    navigation   -(maze distance to the nearest pellet at the end) / 40      (reuses skillforge.rewards.nearest_pellet_distance)
    escape       share of nearby tiles reached before every dangerous ghost, minus 1, at the end   (rewards.Shaping escape_routes potential)
    ghosts       ghost and fruit points / 200 (score not explained by pellets)
    power        -1 per power pellet eaten while no ghost was eaten afterwards in the horizon (a wasted pellet)
    time         -(steps until the first pellet) / horizon
Aggregation: `fixed` weights, or `adaptive` priorities from the current state: survival and escape up near a dangerous ghost, navigation up when
safe or in the endgame. This is NOT hybrid reward architecture learning: there are no learned value functions, only simulated estimates.

Decisions happen at meaningful moments (replan="events"): at a junction, when a dangerous ghost is within `danger_radius`, when the committed
segment is used up, when Pac-Man stands still, after a lost life or cleared level; otherwise the committed action continues. replan="step"
plans every step."""
import time

import numpy as np

COMPONENTS = ("survival", "pellets", "level", "navigation", "escape", "ghosts", "power", "time")
FIXED = {"survival": 2000.0, "pellets": 10.0, "level": 3000.0, "navigation": 30.0, "escape": 60.0, "ghosts": 40.0, "power": 40.0, "time": 20.0}
DEFAULTS = {"horizon": 64, "hold": 6, "depth": 2, "beam": 3, "chunk": 8, "gamma": 0.98, "aggregation": "adaptive", "replan": "events",
            "danger_radius": 7, "max_hold": 12}
DOT, PILL = 2, 3


class Planner:
    def __init__(self, live, settings=None, proposers=None):
        """live: the PacmanEnv being played (only read: save_state, observation). proposers: {name: callable(raw) -> action or None}."""
        self.s = dict(DEFAULTS, **(settings or {}))
        self.live, self.sim = live, live.fork()
        self.proposers = proposers or {}
        self.plan, self.left, self.prev = None, 0, None
        self.stats = {"decisions": 0, "steps": 0, "sim_steps": 0, "plan_seconds": 0.0, "chosen": {}}
        self.last_decision = None

    def close(self):
        self.sim.close()

    # ---- geometry helpers (cached distance matrix from skillforge.rewards)
    def _geo(self, raw):
        from skillforge.rewards import distance_matrix
        from skillforge.skills.api import DANGEROUS_MODES, ghost_tile, player_tile
        from skillforge.skills.maze import blocked_bytes, to_index
        D = distance_matrix(blocked_bytes(raw["tiles"]))
        pac = to_index(player_tile(raw))
        dang = [to_index(ghost_tile(raw, i)) for i in range(4) if int(raw["ghosts"][i][3]) in DANGEROUS_MODES]
        return D, pac, dang

    def _danger(self, raw):
        D, pac, dang = self._geo(raw)
        d = [int(D[pac, g]) for g in dang if D[pac, g] >= 0]
        return min(d) if d else 99

    def _junction(self, raw):
        from skillforge.skills.api import player_tile
        from skillforge.skills.maze import COLS, ROWS
        x, y = player_tile(raw)
        t = np.asarray(raw["tiles"])
        free = lambda xx, yy: 0 <= yy < ROWS and t[yy, xx % COLS] not in (1, 4)
        return sum(free(x + dx, y + dy) for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))) >= 3

    # ---- simulation of one candidate
    def _rollout(self, snap, prefix, start):
        s, sim = self.s, self.sim
        sim.restore_state(snap)
        seq = list(prefix) + [-1] * max(s["horizon"] - len(prefix), 0)
        lives0, level0, dots0, score0, pills0 = start
        t, death, first_pellet, raw, info = 0, None, None, None, None
        dots_total = 0
        prev_dots, prev_level = dots0, level0
        for i in range(0, len(seq), s["chunk"]):
            n, over, raw, info = sim.step_many(np.asarray(seq[i:i + s["chunk"]], np.int8))
            t += n
            self.stats["sim_steps"] += n
            dots_total += (info["dots_eaten"] - prev_dots) if info["level"] == prev_level else (244 - prev_dots + info["dots_eaten"]) + 244 * (info["level"] - prev_level - 1)
            if first_pellet is None and dots_total > 0:
                first_pellet = t
            prev_dots, prev_level = info["dots_eaten"], info["level"]
            if info["lives"] < lives0 or over:
                death = t
                break
        levels = info["level"] - level0
        pills_left = int(np.count_nonzero(np.asarray(raw["tiles"]) == PILL))
        pills = (pills0 if levels else max(pills0 - pills_left, 0))
        extra = info["score"] - score0 - 10 * max(dots_total - pills, 0) - 50 * pills
        v = {"survival": -(s["gamma"] ** death) if death is not None else 0.0, "pellets": float(dots_total), "level": float(levels),
             "ghosts": max(extra, 0) / 200.0, "power": -float(pills) if pills and extra <= 0 else 0.0,
             "time": -(first_pellet if first_pellet is not None else s["horizon"]) / s["horizon"]}
        if death is None:
            from skillforge.rewards import nearest_pellet_distance
            d = nearest_pellet_distance(raw)
            v["navigation"] = -min(d if d is not None else 0, 40) / 40.0
            v["escape"] = self._escape(raw)
        else:
            v["navigation"], v["escape"] = -1.0, -1.0
        return v

    def _escape(self, raw):
        D, pac, dang = self._geo(raw)
        if not dang:
            return 0.0
        g = D[dang].astype(np.int32)
        g[g < 0] = 10_000
        gd, row = g.min(axis=0), D[pac]
        near = (row > 0) & (row <= 6)
        if not near.any() or gd[pac] > 12:
            return 0.0
        return float(np.mean(row[near] < gd[near])) - 1.0

    def _weights(self, raw):
        w = dict(FIXED)
        if self.s["aggregation"] != "adaptive":
            return w
        d = self._danger(raw)
        left = int(np.count_nonzero((np.asarray(raw["tiles"]) == DOT) | (np.asarray(raw["tiles"]) == PILL)))
        if d <= self.s["danger_radius"]:                         # dangerous encounter: survival and escape dominate
            w["survival"] *= 3; w["escape"] *= 3; w["pellets"] *= 0.5; w["time"] *= 0.5
        elif d > 2 * self.s["danger_radius"]:                    # safe: progress dominates
            w["navigation"] *= 2; w["time"] *= 2; w["escape"] *= 0.5
        if left <= 30:                                           # endgame: finish the maze
            w["navigation"] *= 3; w["level"] *= 2
        return w

    def _candidates(self, raw):
        """(label, origin, prefix). Directions 1-4 held for `hold` steps; depth 2 adds a second held segment for the `beam` best first segments."""
        h = self.s["hold"]
        out = [("controller", "native", [])]
        out += [(f"hold{a}", "planner", [a] * h) for a in (1, 2, 3, 4)]
        for name, fn in self.proposers.items():
            try:
                a = fn(raw)
            except Exception:
                a = None
            if a is not None:
                out.append((f"cap:{name}:{int(a)}", "capability", [int(a)] * h))
        return out

    def decide(self):
        """The primitive action for the live env's current state."""
        raw = self.live._get_obs()
        info = self.live._get_info()
        start = (info["lives"], info["level"], info["dots_eaten"], info["score"], int(np.count_nonzero(np.asarray(raw["tiles"]) == PILL)))
        from skillforge.skills.api import player_tile
        tile, pix = player_tile(raw), (int(raw["pacman"][0]), int(raw["pacman"][1]))
        prev_tile, prev_pix, prev_start = self.prev if self.prev else (None, None, None)
        new_tile = tile != prev_tile
        trigger = (self.s["replan"] == "step" or self.prev is None or self.left <= 0 or pix == prev_pix      # segment used up, standing still
                   or start[:2] != prev_start[:2]                                                         # life lost or level cleared
                   or self._danger(raw) <= self.s["danger_radius"] or (new_tile and self._junction(raw)))
        self.stats["steps"] += 1
        if trigger:
            t0 = time.perf_counter()
            snap = self.live.save_state()
            w = self._weights(raw)
            score = lambda v: sum(w[k] * v[k] for k in COMPONENTS)
            rows = []
            for label, origin, prefix in self._candidates(raw):
                v = self._rollout(snap, prefix, start)
                rows.append((score(v), label, origin, prefix, v))
            if self.s["depth"] >= 2:
                firsts = sorted([r for r in rows if r[3]], key=lambda r: -r[0])[: self.s["beam"]]
                for _, label, origin, prefix, _ in firsts:
                    for a in (1, 2, 3, 4):
                        p2 = prefix + [a] * self.s["hold"]
                        v = self._rollout(snap, p2, start)
                        rows.append((score(v), f"{label}>{a}", origin, p2, v))
            best = max(rows, key=lambda r: r[0])
            self.plan = best[3] if best[3] else None                  # None: follow the controller
            self.left = min(len(best[3]), self.s["max_hold"]) if best[3] else self.s["hold"]
            self.stats["decisions"] += 1
            self.stats["chosen"][best[2]] = self.stats["chosen"].get(best[2], 0) + 1
            self.stats["plan_seconds"] += time.perf_counter() - t0
            self.last_decision = {"weights": w, "candidates": [{"label": r[1], "origin": r[2], "score": round(r[0], 2),
                                                                "components": {k: round(x, 3) for k, x in r[4].items()}} for r in rows],
                                  "chosen": best[1]}
            self.pos = 0
        self.prev = (tile, pix, start)
        if self.plan is None:
            self.left -= 1
            return int(self.live.baseline_action())
        a = self.plan[min(self.pos, len(self.plan) - 1)]
        self.pos += 1
        self.left -= 1
        return int(a)
