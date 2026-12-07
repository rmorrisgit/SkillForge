"""Action masks over PacmanEnv's primitive actions (0 no-op, 1 up, 2 down, 3 left, 4 right).

Masks are pure functions of one raw PacmanEnv observation, so standard PPO, MaskablePPO and a future hybrid policy
(whose primitive actions sit under a skill layer) can all use the same rule.

Movement rule (pacman.c game_update_actors, on every tick in which Pac-Man moves): if the input direction can be
moved into, it becomes Pac-Man's direction; then he moves if his direction can be moved into. can_move(d) is false
only when the tile next to Pac-Man's tile in direction d is a wall or the ghost-house door AND Pac-Man is exactly at
the tile centre on d's axis (cornering lets perpendicular turns start anywhere inside the tile). can_move() below is
the same rule on the raw observation; skillforge.check verifies it against the engine.

Modes:
    none        all five actions, always (the original PPO setup)
    stationary  all five actions while Pac-Man can move. When he is stopped against a wall (his direction cannot be
                moved into), only directions that can be moved into are allowed: no-op and blocked directions would
                leave him standing still. Pac-Man is never stopped while moving, so early turns (pressing a
                direction before it opens) are untouched. Frozen phases (death, level transition, ghost eaten) are
                skipped inside PacmanEnv.step, so a policy never sees them, except at game over (lives == 0), where all
                actions stay allowed. If no direction could be moved into, all actions stay allowed, so a mask is
                never empty."""
import numpy as np

MODES = ("none", "stationary")
N_ACTIONS = 5
ACTION_DIR = {1: 3, 2: 1, 3: 2, 4: 0}               # action -> pacman.c dir_t (0 right, 1 down, 2 left, 3 up)
DIR_VEC = {0: (1, 0), 1: (0, 1), 2: (-1, 0), 3: (0, -1)}
BLOCKING = (1, 4)                                    # raw tile codes: wall, ghost-house door
TILE, ROW0, COLS, LAST_ROW = 8, 3, 28, 33            # pixels per tile; playfield screen rows 3..33


def can_move(raw, direction):
    """pacman.c can_move(pos, direction, allow_cornering=True) on a raw observation."""
    x, y = int(raw["pacman"][0]), int(raw["pacman"][1])
    dx, dy = DIR_VEC[direction]
    to_centre = (TILE // 2 - y % TILE) if dy else (TILE // 2 - x % TILE)
    tx = min(max(x // TILE + dx, 0), COLS - 1)       # pacman.c clamped_tile_pos (the tunnel row is open at both ends)
    ty = min(max(y // TILE + dy, ROW0), LAST_ROW)
    return not (raw["tiles"][ty - ROW0][tx] in BLOCKING and to_centre == 0)


def is_stopped(raw):
    """True when Pac-Man stands against a wall: his current direction cannot be moved into (and the game is on)."""
    return int(raw["stats"][1]) > 0 and not can_move(raw, int(raw["pacman"][2]))


def stood_still(raw_before, raw_after):
    """True for a step in which Pac-Man did not move and ended stopped against a wall (a stationary step)."""
    return (int(raw_before["pacman"][0]), int(raw_before["pacman"][1])) == (int(raw_after["pacman"][0]), int(raw_after["pacman"][1])) \
        and is_stopped(raw_after)


def action_mask(raw, mode="stationary"):
    """Boolean mask of allowed actions (length 5, never all False)."""
    mask = np.ones(N_ACTIONS, dtype=bool)
    if mode == "none" or not is_stopped(raw):
        return mask
    if mode != "stationary":
        raise ValueError(f"unknown mask mode {mode!r} (modes: {MODES})")
    moves = np.array([False] + [can_move(raw, ACTION_DIR[a]) for a in range(1, N_ACTIONS)])
    return moves if moves.any() else mask
