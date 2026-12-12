"""Reward terms of the training reward (skillforge.envs.RewardObjective). Reward per PRIMITIVE environment step = sum over terms of weight * term.

Core terms (every resolved config records all five; unchanged since the first runs):
    score           game points gained this step (dots 10, power pellets 50, frightened ghosts 200/400/800/1600, fruit 100..5000)
    pellet          dots AND power pellets eaten this step (info["dots_eaten"] delta, plus 244 per level cleared: dots_eaten restarts each level)
    level_clear     levels completed this step
    step            1 for every primitive step (a negative weight is a time cost)
    life_loss       lives lost this step (a negative weight is a penalty)
Optional terms (reward-terms-v2). A resolved config records one only when its weight is non-zero, so every earlier config, its training hash and
its reward are unchanged; a term with weight 0 is not even computed:
    ghost           frightened ghosts eaten this step (a count, independent of the 200..1600 points the score term already pays)
    fruit           bonus fruits eaten this step (a count, independent of the fruit's points)
    power_pellet    power pellets eaten this step. Power pellets are ALSO counted by `pellet`; this term is an extra bonus on top of it
    pellet_progress potential-based navigation shaping toward the remaining pellets: gamma * Phi(s') - Phi(s), Phi(s) = -(maze-path distance from
                    Pac-Man's tile to the nearest dot or power pellet), Phi = 0 after the game ends. Over an episode it telescopes to
                    -Phi(start) (plus the gamma terms), so it adds no net reward for eating and does not change which policy is optimal
                    (Ng, Harada & Russell 1999); it only makes approaching pellets visible earlier. gamma is the run's PPO gamma.
Overlaps by design, not double counting: `score` pays points for every event, the count terms pay per event, and `pellet` already includes power
pellets. A profile that sets both `score` and `ghost` rewards ghosts twice on purpose; the Lab shows this next to the fields.

Event accounting uses only what the unchanged native core already reports (no engine change):
    power pellets   decrease of the power-pellet tiles (tile code 3); on a level clear every remaining one was eaten
    ghosts          PacmanEnv.timers()[6], ghosts eaten with the current power pellet (reset to 0 by a new power pellet)
    fruit           the step's score left after dots, power pellets and ghosts (fruit points are the only other score source)
All four PPO variants receive this reward per primitive step: HybridActions sits outside RewardObjective, so a capability's option sums exactly the
primitive rewards a standard policy would receive for the same primitive actions."""
import functools

import numpy as np

CORE_TERMS = ("score", "pellet", "level_clear", "step", "life_loss")
# reward-terms-v3 (Shaping below): gameplay-shaping terms, each optional, bounded per step and computed only when its weight is non-zero
SHAPING_TERMS = ("stagnation", "reversal", "repetition", "region_clear", "pill_timing",                     # event terms
                 "danger_margin", "escape_routes", "isolation", "exploration")                            # potential-based
OPTIONAL_TERMS = ("ghost", "fruit", "power_pellet", "pellet_progress") + SHAPING_TERMS
ALL_TERMS = CORE_TERMS + OPTIONAL_TERMS
VERSION = "reward-terms-v2"
VERSION_V3 = "reward-terms-v3"                       # recorded when any SHAPING_TERMS term is active (configs without one record v2 as before)
EVENT_TERMS = ("ghost", "fruit", "power_pellet")
DOT_POINTS, PILL_POINTS, GHOST_BASE_POINTS = 10, 50, 200
PILL = 3
DESCRIPTIONS = {
    "score": "game points gained (dots, power pellets, ghosts, fruit)",
    "pellet": "dots and power pellets eaten",
    "level_clear": "levels completed",
    "step": "1 per primitive environment step (negative weight = time cost)",
    "life_loss": "lives lost (negative weight = penalty)",
    "ghost": "frightened ghosts eaten (count; score already pays their points)",
    "fruit": "bonus fruits eaten (count; score already pays their points)",
    "power_pellet": "power pellets eaten (extra bonus: pellet already counts them)",
    "pellet_progress": "potential-based shaping toward the nearest remaining pellet (maze-path distance); no net reward for eating",
    "stagnation": "1 per step once no pellet has been eaten for 50 steps (negative weight = penalty for pellet droughts)",
    "reversal": "1 when Pac-Man turns back the way he came while no dangerous ghost is within 6 maze tiles (negative = penalty)",
    "repetition": "1 when Pac-Man enters a tile among his last 16 tiles without eating (negative = penalty for dithering)",
    "region_clear": "maze regions (16 blocks of about 8 x 7 tiles) emptied of pellets this step (positive = reward clearing whole regions)",
    "pill_timing": "frightened ghosts within 10 maze tiles at the moment a power pellet is eaten (0-4; positive = reward well-timed pellets)",
    "danger_margin": "potential: -(8 - maze distance of the nearest dangerous ghost) / 8, clipped at 0; positive weight = shaping away from danger",
    "escape_routes": "potential: share of tiles within 6 steps Pac-Man reaches before every dangerous ghost, minus 1 (0 without danger)",
    "isolation": "potential: -(isolated pellets, no neighbouring pellet) / 20, at most 20; positive weight = shaping against leaving strays",
    "exploration": "potential: -(maze distance to the region with most pellets left) / 40; positive weight = shaping toward uncleared regions",
}

# Shaping constants (part of the term definitions; changing one is a new term version)
STAGNATION_GRACE, REVERSAL_SAFE, REPETITION_WINDOW = 50, 6, 16
DANGER_RADIUS, ESCAPE_RADIUS, PILL_RADIUS, ISOLATION_CAP, EXPLORATION_CAP = 8, 6, 10, 20, 40
REGION_ROWS, REGION_COLS = (0, 8, 16, 24, 31), (0, 7, 14, 21, 28)
POTENTIAL_SHAPING = ("danger_margin", "escape_routes", "isolation", "exploration")
OPPOSITE_DIR = {0: 2, 1: 3, 2: 0, 3: 1}             # raw pacman direction: 0 right, 1 down, 2 left, 3 up


def resolved_weights(weights):
    """The weights a resolved config records: every core term (0.0 when absent), and an optional term only when its weight is non-zero."""
    out = {t: float(weights.get(t, 0.0)) for t in CORE_TERMS}
    out.update({t: float(weights[t]) for t in OPTIONAL_TERMS if float(weights.get(t, 0.0)) != 0.0})
    return out


def active_optional(weights):
    return tuple(t for t in OPTIONAL_TERMS if float(weights.get(t, 0.0)) != 0.0)


def terms_version(weights):
    active = active_optional(weights)
    return VERSION_V3 if any(t in SHAPING_TERMS for t in active) else VERSION if active else "core"


def ghost_points(before, after):
    """Points of the ghosts eaten between chain counts `before` and `after` (after > before): 200 * 2^(k-1) for the k-th ghost."""
    return sum(GHOST_BASE_POINTS * (1 << (k - 1)) for k in range(before + 1, after + 1))


def events(prev, cur, score_delta, dots_delta, levels):
    """(ghosts, fruits, power_pellets) eaten in one step. prev/cur: (power-pellet tiles left, ghost chain count). dots_delta is the pellet term
    (dots and power pellets). Derived from counts the engine reports; see the module docstring."""
    pills_prev, chain_prev = prev
    pills_cur, chain_cur = cur
    pills = pills_prev if levels > 0 else max(pills_prev - pills_cur, 0)
    if pills > 0 or chain_cur < chain_prev:            # a new power pellet restarts the chain at 0
        ghosts, base = chain_cur, 0
    else:
        ghosts, base = chain_cur - chain_prev, chain_prev
    rest = score_delta - DOT_POINTS * max(dots_delta - pills, 0) - PILL_POINTS * pills - ghost_points(base, base + ghosts)
    return ghosts, int(rest > 0), pills


@functools.lru_cache(maxsize=4)
def distance_matrix(blocked):
    """All-pairs maze-path distances (int16, -1 unreachable) between the walkable tiles of one wall layout, computed once per layout and process.
    About 300 BFS runs over about 300 nodes; then each step needs one numpy minimum."""
    from skillforge.skills.maze import COLS, ROWS, graph_for
    g = graph_for(blocked)
    n = ROWS * COLS
    out = np.full((n, n), -1, dtype=np.int16)
    for s in range(n):
        if not g.blocked[s]:
            out[s] = np.asarray(g.bfs([s])[0], dtype=np.int16)
    return out


def nearest_pellet_distance(raw):
    """Maze-path distance from Pac-Man's tile to the nearest dot or power pellet; None when none is left or none is reachable."""
    from skillforge.skills.api import player_tile
    from skillforge.skills.maze import blocked_bytes, to_index
    tiles = np.asarray(raw["tiles"])
    flat = tiles.reshape(-1)
    pellets = np.flatnonzero((flat == 2) | (flat == 3))
    if not len(pellets):
        return None
    row = distance_matrix(blocked_bytes(tiles))[to_index(player_tile(raw))]
    d = row[pellets]
    d = d[d >= 0]
    return int(d.min()) if len(d) else None


def potential(raw, terminated):
    """Phi(s) = -(distance to the nearest pellet); 0 at the end of the game or when no pellet is reachable."""
    if terminated:
        return 0.0
    d = nearest_pellet_distance(raw)
    return 0.0 if d is None else -float(d)


def pill_tiles(raw):
    return int(np.count_nonzero(np.asarray(raw["tiles"]) == PILL))


# ---- reward-terms-v3: gameplay shaping (skillforge.envs.RewardObjective uses one Shaping per env when any SHAPING_TERMS weight is non-zero) ----
def _dangerous_tiles(raw):
    from skillforge.skills.api import DANGEROUS_MODES, ghost_tile
    return [ghost_tile(raw, i) for i in range(4) if int(raw["ghosts"][i][3]) in DANGEROUS_MODES]


def _regions(tiles):
    """Pellets left in each of the 16 maze regions (tuple of 16 ints)."""
    p = (tiles == 2) | (tiles == 3)
    return tuple(int(p[r0:r1, c0:c1].sum()) for r0, r1 in zip(REGION_ROWS, REGION_ROWS[1:]) for c0, c1 in zip(REGION_COLS, REGION_COLS[1:]))


class Shaping:
    """State and values of the SHAPING_TERMS for one environment. Every value is bounded per step: event terms are counts in [0, 1] (region_clear
    [0, 16], pill_timing [0, 4]); potential terms are gamma * Phi(s') - Phi(s) with Phi in [-1, 0] and Phi = 0 after the game ends, so over an
    episode they telescope and do not change which policy is optimal. Only the active terms are computed. No term pays for standing still,
    hesitating near ghosts or chasing ghosts: stagnation and repetition penalise droughts and dithering, potentials pay nothing on net."""

    def __init__(self, weights, gamma):
        self.active = tuple(t for t in SHAPING_TERMS if float(weights.get(t, 0.0)) != 0.0)
        self.gamma = float(gamma)
        self.state = None

    def _ctx(self, raw):
        from skillforge.skills.api import player_tile
        from skillforge.skills.maze import blocked_bytes, to_index
        tiles = np.asarray(raw["tiles"])
        D = distance_matrix(blocked_bytes(tiles))
        pac = to_index(player_tile(raw))
        dang = [to_index(t) for t in _dangerous_tiles(raw)]
        return tiles, D, pac, dang

    def _phi(self, raw, terminated):
        if terminated:
            return {t: 0.0 for t in POTENTIAL_SHAPING if t in self.active}
        tiles, D, pac, dang = self._ctx(raw)
        out, row = {}, D[pac]
        gd = None
        if dang:
            g = D[dang].astype(np.int32)
            g[g < 0] = 10_000
            gd = g.min(axis=0)                                      # nearest dangerous ghost's maze distance to every tile
        if "danger_margin" in self.active:
            d = int(gd[pac]) if gd is not None else 10_000
            out["danger_margin"] = -max(0.0, DANGER_RADIUS - d) / DANGER_RADIUS
        if "escape_routes" in self.active:
            near = (row > 0) & (row <= ESCAPE_RADIUS)
            if gd is None or not near.any() or int(gd[pac]) > 2 * ESCAPE_RADIUS:
                out["escape_routes"] = 0.0
            else:
                out["escape_routes"] = float(np.mean(row[near] < gd[near])) - 1.0
        if "isolation" in self.active:
            p = (tiles == 2) | (tiles == 3)
            nb = np.zeros_like(p)
            nb[1:, :] |= p[:-1, :]; nb[:-1, :] |= p[1:, :]; nb[:, 1:] |= p[:, :-1]; nb[:, :-1] |= p[:, 1:]
            out["isolation"] = -min(int((p & ~nb).sum()), ISOLATION_CAP) / ISOLATION_CAP
        if "exploration" in self.active:
            regions = _regions(tiles)
            best = int(np.argmax(regions))
            if regions[best] == 0:
                out["exploration"] = 0.0
            else:
                r, c = divmod(best, 4)
                mask = np.zeros(tiles.shape, bool)
                mask[REGION_ROWS[r]:REGION_ROWS[r + 1], REGION_COLS[c]:REGION_COLS[c + 1]] = True
                idx = np.flatnonzero((((tiles == 2) | (tiles == 3)) & mask).reshape(-1))
                d = row[idx]
                d = d[d >= 0]
                out["exploration"] = -min(int(d.min()), EXPLORATION_CAP) / EXPLORATION_CAP if len(d) else 0.0
        return out

    def reset(self, raw):
        from skillforge.skills.api import player_tile
        self.state = {"phi": self._phi(raw, False), "since": 0, "dir": int(raw["pacman"][2]), "tile": player_tile(raw), "recent": (player_tile(raw),),
                      "regions": _regions(np.asarray(raw["tiles"])) if "region_clear" in self.active else None}

    def snapshot(self):
        return dict(self.state)                                     # every value is immutable (tuples, numbers, dicts rebuilt each step)

    def restore(self, s):
        self.state = dict(s)

    def step(self, raw, terms, terminated):
        """The active shaping terms for one primitive step. terms: the step's core terms (pellet, level_clear, life_loss)."""
        from skillforge.skills.api import player_tile
        s, out = self.state, {}
        ate = terms["pellet"] > 0
        tile, pdir = player_tile(raw), int(raw["pacman"][2])
        moved = tile != s["tile"]
        since = 0 if (ate or terms["life_loss"] or terms["level_clear"]) else s["since"] + 1
        if "stagnation" in self.active:
            out["stagnation"] = 1.0 if since > STAGNATION_GRACE else 0.0
        if "reversal" in self.active:
            rev = moved and pdir == OPPOSITE_DIR.get(s["dir"]) and not terms["life_loss"]
            if rev:
                tiles, D, pac, dang = self._ctx(raw)
                rev = not any(0 <= D[pac, g] <= REVERSAL_SAFE for g in dang)
            out["reversal"] = 1.0 if rev else 0.0
        if "repetition" in self.active:
            out["repetition"] = 1.0 if (moved and not ate and not terms["life_loss"] and tile in s["recent"]) else 0.0
        recent = ((s["recent"] + (tile,))[-REPETITION_WINDOW:] if moved else s["recent"]) if not (terms["life_loss"] or terms["level_clear"]) else (tile,)
        regions = s["regions"]
        if "region_clear" in self.active:
            cur = _regions(np.asarray(raw["tiles"]))
            out["region_clear"] = float(sum(1 for a in regions if a > 0)) if terms["level_clear"] else \
                float(sum(1 for a, b in zip(regions, cur) if a > 0 and b == 0))
            regions = cur
        if "pill_timing" in self.active:
            pill = terms.get("_pills", 0)
            if pill:
                from skillforge.skills.api import ghost_tile
                from skillforge.skills.maze import to_index
                tiles, D, pac, _ = self._ctx(raw)
                fr = [to_index(ghost_tile(raw, i)) for i in range(4) if int(raw["ghosts"][i][3]) == 3]
                out["pill_timing"] = float(sum(1 for g in fr if 0 <= D[pac, g] <= PILL_RADIUS))
            else:
                out["pill_timing"] = 0.0
        phi = self._phi(raw, terminated)
        for t, v in phi.items():
            out[t] = self.gamma * v - s["phi"][t]
        self.state = {"phi": phi, "since": since, "dir": pdir, "tile": tile, "recent": recent, "regions": regions}
        return out