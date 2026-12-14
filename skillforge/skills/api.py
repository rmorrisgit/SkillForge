"""Skill API: the read-only game state a skill sees (see docs/SKILL_API.md for the full contract).

build_state() converts one raw PacmanEnv observation (pacman_gym.env) into an immutable Rec tree of tuples and
numbers. It does not use features_v2. Only the current state is exposed: no future states, simulation results,
RNG, model or training information.

Coordinates: tiles are (x, y), x = column 0..27 (right is +x), y = playfield row 0..30 (down is +y), the same
indexing as raw["tiles"][y][x]. Pixels are playfield pixels (8 per tile), origin at the playfield's top-left."""
import numpy as np

from skillforge.masking import action_mask, is_stopped
from skillforge.skills.lang import Rec
from skillforge.skills.maze import COLS, ROWS, blocked_bytes, graph_for, PIXELS_PER_TILE, SCREEN_ROW0

API_VERSION = "2"        # 2 = 1 plus engine timing facts (frightened time left, speeds, scatter/chase clock); a strict superset
N_PRIMITIVE = 5
ACTION_NAMES = ("noop", "up", "down", "left", "right")
GHOST_NAMES = ("blinky", "pinky", "inky", "clyde")
GHOST_MODE_NAMES = ("none", "chase", "scatter", "frightened", "eyes", "house", "leave_house", "enter_house")
DANGEROUS_MODES = (1, 2)                       # chase, scatter: touching Pac-Man costs a life
DIR_TO_ACTION = (4, 2, 3, 1)                   # pacman.c dir_t (0 right, 1 down, 2 left, 3 up) -> primitive action id
PIXEL_OFFSET_Y = SCREEN_ROW0 * PIXELS_PER_TILE  # raw pixel y includes three screen rows above the playfield
FRAME_SKIP = 4
# Engine constants copied from pacman.c (levelspec_table.fright_ticks, game_ghost_speed, game_pacman_should_move,
# game_scatter_chase_phase). tests/test_skill_timing.py checks them against the native engine.
FRIGHT_TICKS_BY_LEVEL = (360, 300, 240, 180, 120, 300, 120, 120, 60, 300, 120, 60, 60, 180, 60, 60, 1, 60, 1, 1, 1)
PHASE_SCHEDULE = ((420, 2), (1620, 1), (2040, 2), (3240, 1), (3540, 2), (4740, 1), (5040, 2))   # (end tick, mode); chase afterwards
PLAYER_TICKS_PER_TILE = 64 / 7                  # 7 of every 8 ticks move one pixel; a tile is 8 pixels (dot and pellet stalls come on top)
GHOST_TICKS_PER_TILE = {1: 56 / 6, 2: 56 / 6, 3: 16.0, 4: 16 / 3, 5: 16.0, 6: 16.0, 7: 16 / 3}   # by ghost mode; chase/scatter in the tunnel: 16
TUNNEL_X = (5, 22)                              # tunnel tiles: x <= 5 or x >= 22 on a tunnel row


def fright_total(level):
    return FRIGHT_TICKS_BY_LEVEL[min(max(int(level), 0), len(FRIGHT_TICKS_BY_LEVEL) - 1)]


def scatter_chase_phase(round_ticks):
    """(mode, ticks until the next change) of the global scatter/chase clock; (1, -1) once the final chase phase has begun."""
    for end, mode in PHASE_SCHEDULE:
        if round_ticks < end:
            return mode, end - round_ticks
    return 1, -1


class StateHost:
    """Host-side data attached to a state Rec (not readable from skills): the maze graph for the helpers and, for predictive
    capabilities only, the simulation context of this decision (skillforge.predictive.simulator.SimContext; None otherwise)."""
    __slots__ = ("graph", "sim", "_danger_bfs")

    def __init__(self, graph, sim=None):
        self.graph, self.sim, self._danger_bfs = graph, sim, None


def _tile_of(px, py):
    return min(max(px // PIXELS_PER_TILE, 0), COLS - 1), min(max(py // PIXELS_PER_TILE - SCREEN_ROW0, 0), ROWS - 1)


def ghost_tile(raw, i):
    g = raw["ghosts"][i]
    return _tile_of(int(g[0]), int(g[1]))


def player_tile(raw):
    return _tile_of(int(raw["pacman"][0]), int(raw["pacman"][1]))


def build_state(raw, ticks=0, mask_mode="stationary", frame_skip=FRAME_SKIP, timers=None, sim=None):
    """Immutable skill state for one raw observation. `ticks` = 60 Hz game ticks since reset (info["ticks"]);
    `mask_mode` = the primitive action-mask mode of the run (skillforge.masking) used for state.legal_actions.
    `timers` = PacmanEnv.timers() of the same moment (frightened ticks left per ghost, level frightened duration, round clock,
    ghosts eaten with this pill). Without it (hand-made test states) frightened ghosts report the level's full frightened
    duration, the round clock equals `ticks` and no ghost has been eaten; every real call site supplies it.
    `sim` = a SimContext for this exact moment (predictive capabilities); it is host data, invisible to skills except through predict()."""
    tiles = np.asarray(raw["tiles"])
    graph = graph_for(blocked_bytes(tiles))
    host = StateHost(graph, sim)
    px, py, pdir = (int(v) for v in raw["pacman"])
    stats = [int(v) for v in raw["stats"]]
    mask = action_mask(raw, mask_mode)
    pellet_mask = (tiles == 2) | (tiles == 3)
    pills = tuple((int(x), int(y)) for y, x in zip(*np.nonzero(tiles == 3)))
    level = int(stats[2])
    if timers is None:
        total = fright_total(level)
        left, round_ticks, eaten = [total if int(raw["ghosts"][i][3]) == 3 else 0 for i in range(4)], int(ticks), 0
    else:
        left, total, round_ticks, eaten = [int(v) for v in timers[:4]], int(timers[4]), int(timers[5]), int(timers[6])
    phase, phase_left = scatter_chase_phase(round_ticks)
    tunnels = tuple(y for y in range(ROWS) if graph.walkable(0, y) and graph.walkable(COLS - 1, y))
    ghosts = []
    for i in range(4):
        gx, gy, gdir, gstate, _ = (int(v) for v in raw["ghosts"][i])
        gtile = _tile_of(gx, gy)
        in_tunnel = gtile[1] in tunnels and (gtile[0] <= TUNNEL_X[0] or gtile[0] >= TUNNEL_X[1])
        tpt = 16.0 if (gstate in DANGEROUS_MODES and in_tunnel) else GHOST_TICKS_PER_TILE.get(gstate, 16.0)
        ghosts.append(Rec({
            "name": GHOST_NAMES[i], "index": i, "tile": gtile, "pixel": (gx, gy - PIXEL_OFFSET_Y),
            "direction": DIR_TO_ACTION[gdir], "mode": gstate, "mode_name": GHOST_MODE_NAMES[gstate],
            "frightened": gstate == 3, "dangerous": gstate in DANGEROUS_MODES,
            "frightened_ticks_left": left[i] if gstate == 3 else 0, "ticks_per_tile": round(tpt, 2),
        }))
    fields = {
        "tiles": tuple(tuple(r) for r in tiles.tolist()),
        "maze": Rec({"rows": ROWS, "cols": COLS, "tunnel_rows": tunnels}),
        "player": Rec({
            "tile": _tile_of(px, py), "pixel": (px, py - PIXEL_OFFSET_Y),
            "offset": (px % PIXELS_PER_TILE - PIXELS_PER_TILE // 2, py % PIXELS_PER_TILE - PIXELS_PER_TILE // 2),
            "direction": DIR_TO_ACTION[pdir], "blocked": bool(is_stopped(raw)),
            "ticks_per_tile": round(PLAYER_TICKS_PER_TILE, 2),
        }),
        "ghosts": tuple(ghosts),
        "pellets_remaining": int(pellet_mask.sum()),
        "power_pellets": pills,
        "stats": Rec({"score": stats[0], "lives": stats[1], "level": stats[2], "dots_eaten": stats[3], "fruit_active": bool(stats[4]),
                    "ghosts_eaten_this_pellet": eaten}),
        "level": Rec({"number": level, "frightened_ticks": total}),
        "time": Rec({"ticks": int(ticks), "frame_skip": int(frame_skip), "round_ticks": round_ticks,
                     "phase": phase, "phase_ticks_left": phase_left}),
        "legal_actions": tuple(int(a) for a in np.nonzero(mask)[0]),
    }
    return Rec(fields, host)


def api_doc():
    """The text of docs/SKILL_API.md (shown to the programmer agent), or '' when the docs are not installed."""
    import os
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "docs", "SKILL_API.md")
    try:
        with open(path, encoding="utf-8") as f:
            return f.read()
    except OSError:
        return ""
