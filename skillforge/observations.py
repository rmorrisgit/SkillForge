"""Policy observation representations, selected with env.policy_obs.

    raw_v1       PacmanEnv's structured dict, unchanged (tiles, pacman, ghosts, stats)
    features_v1  fixed-scale features computed from the raw dict (below); no running normalization

The raw observation stays the source of truth. Skills (Milestone 2) sit between NoopStart and
PolicyObservation, so they always see raw observations; PolicyObservation.raw_obs holds the latest raw
observation, and features_v1(raw) is a pure function that anything can call on a raw observation.

features_v1 (all float32):
    pellets      (31, 28)  1 where a dot remains (raw tile 2), else 0; same row/column layout as raw tiles
    power_pills  (31, 28)  1 where a power pill remains (raw tile 3), else 0
    pacman       (8,)      tile x / 27, tile y / 30, offset from the tile centre in x and y / 4 (pixels, -4..3),
                           direction one-hot (right, down, left, up)
    ghosts       (4, 14)   per ghost (Blinky, Pinky, Inky, Clyde): (x - pacman x) / 224, (y - pacman y) / 248
                           (pixels; 224 x 248 is the playfield), direction one-hot (4), state one-hot (8: none,
                           chase, scatter, frightened, eyes, house, leave house, enter house)
    stats        (4,)      lives / 3, min(level, 20) / 20, dots eaten this level / 244, fruit available
The cumulative score is not a policy input (it stays in info["score"] and in the raw observation). Walls and the
ghost-house door are static and identical in every state, so they are not repeated here.

features_v2 = features_v1 (all keys, unchanged) plus an egocentric window centred on Pac-Man's tile:
    local        (5, 11, 11)  channels: 0 wall or ghost-house door, 1 pellet, 2 power pill,
                              3 dangerous ghost (chase/scatter), 4 frightened ghost; row = dy + 5, column = dx + 5
                              (dy, dx in tiles from Pac-Man). Columns wrap around horizontally (the tunnel); rows
                              outside the playfield read as wall. Ghosts in other states (eyes, in or leaving the
                              house) are harmless and not marked; their positions remain in "ghosts"."""
import gymnasium as gym
import numpy as np
from gymnasium import spaces

from pacman_gym.env import COLS, ROWS

REPRESENTATIONS = ("raw_v1", "features_v1", "features_v2")
WALL, DOOR = 1, 4                       # raw tile codes
CHASE, SCATTER, FRIGHTENED = 1, 2, 3    # raw ghost states
LOCAL_RADIUS = 5                        # features_v2 window: (2 * 5 + 1) tiles square
_LOCAL_OFFSETS = np.arange(-LOCAL_RADIUS, LOCAL_RADIUS + 1)
TILE, ROW0 = 8, 3                       # pixels per tile; the playfield starts at screen tile row 3
DOT, PILL = 2, 3                        # raw tile codes
NUM_DOTS, MAX_LIVES, LEVEL_CAP = 244, 3, 20
PLAYFIELD_W, PLAYFIELD_H = TILE * COLS, TILE * ROWS
_DIR = np.eye(4, dtype=np.float32)
_GHOST_STATE = np.eye(8, dtype=np.float32)


def features_v1_space():
    f = np.float32
    return spaces.Dict({
        "pellets": spaces.Box(0, 1, (ROWS, COLS), f),
        "power_pills": spaces.Box(0, 1, (ROWS, COLS), f),
        "pacman": spaces.Box(-1, 1, (8,), f),
        "ghosts": spaces.Box(-1, 1, (4, 14), f),
        "stats": spaces.Box(0, 1, (4,), f),
    })


def features_v1(raw):
    """Compute features_v1 from one raw PacmanEnv observation."""
    tiles, p, g, s = raw["tiles"], raw["pacman"].astype(np.int32), raw["ghosts"].astype(np.int32), raw["stats"]
    px, py = p[0], p[1]
    pacman = np.concatenate([
        np.array([(px // TILE) / (COLS - 1), (py // TILE - ROW0) / (ROWS - 1),
                  (px % TILE - TILE // 2) / 4, (py % TILE - TILE // 2) / 4], np.float32),
        _DIR[p[2]],
    ])
    ghosts = np.concatenate([
        ((g[:, 0] - px) / PLAYFIELD_W).astype(np.float32)[:, None],
        ((g[:, 1] - py) / PLAYFIELD_H).astype(np.float32)[:, None],
        _DIR[g[:, 2]], _GHOST_STATE[g[:, 3]],
    ], axis=1)
    stats = np.array([s[1] / MAX_LIVES, min(int(s[2]), LEVEL_CAP) / LEVEL_CAP, s[3] / NUM_DOTS, s[4]], np.float32)
    return {
        "pellets": (tiles == DOT).astype(np.float32),
        "power_pills": (tiles == PILL).astype(np.float32),
        "pacman": pacman, "ghosts": ghosts, "stats": stats,
    }


def features_v2_space():
    space = features_v1_space()
    n = 2 * LOCAL_RADIUS + 1
    return spaces.Dict({**space.spaces, "local": spaces.Box(0, 1, (5, n, n), np.float32)})


def local_window(raw):
    """The features_v2 egocentric window (see the module docstring) for one raw observation."""
    tiles, p, g = raw["tiles"], raw["pacman"].astype(np.int32), raw["ghosts"].astype(np.int32)
    px, py = p[0] // TILE, p[1] // TILE - ROW0
    rows, cols = py + _LOCAL_OFFSETS, (px + _LOCAL_OFFSETS) % COLS
    inside = (rows >= 0) & (rows < ROWS)
    view = tiles[np.clip(rows, 0, ROWS - 1)][:, cols]
    n = 2 * LOCAL_RADIUS + 1
    out = np.zeros((5, n, n), np.float32)
    out[0] = (view == WALL) | (view == DOOR)
    out[1] = view == DOT
    out[2] = view == PILL
    out[:, ~inside, :] = 0
    out[0, ~inside, :] = 1
    for gx, gy, state in zip(g[:, 0] // TILE, g[:, 1] // TILE - ROW0, g[:, 3]):
        ch = 3 if state in (CHASE, SCATTER) else 4 if state == FRIGHTENED else None
        dx, dy = (gx - px + COLS // 2) % COLS - COLS // 2, gy - py
        if ch is not None and abs(dx) <= LOCAL_RADIUS and abs(dy) <= LOCAL_RADIUS:
            out[ch, dy + LOCAL_RADIUS, dx + LOCAL_RADIUS] = 1
    return out


def features_v2(raw):
    """features_v1 plus the egocentric window, for one raw PacmanEnv observation."""
    return {**features_v1(raw), "local": local_window(raw)}


_BUILDERS = {"features_v1": (features_v1, features_v1_space), "features_v2": (features_v2, features_v2_space)}


class PolicyObservation(gym.ObservationWrapper):
    """Replace the raw observation with a policy representation; the raw one stays available as .raw_obs."""

    def __init__(self, env, representation):
        super().__init__(env)
        if representation not in _BUILDERS:
            raise ValueError(f"unknown policy observation {representation!r} (known: {REPRESENTATIONS})")
        self.representation = representation
        self._build, space = _BUILDERS[representation]
        self.observation_space = space()
        self.raw_obs = None

    def observation(self, observation):
        self.raw_obs = observation
        return self._build(observation)
