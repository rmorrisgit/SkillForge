"""Minimal Gymnasium env around headless pacman.c (native core via ctypes)."""
import _ctypes, ctypes, os, shutil, tempfile, weakref
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from .build import LIB

ROWS, COLS = 31, 28
# actions: 0 no-op (keep direction), 1 up, 2 down, 3 left, 4 right
ACTIONS = ("noop", "up", "down", "left", "right")


class PmObs(ctypes.Structure):  # keep in sync with pm_obs_t in pacman_core.c
    _fields_ = [
        ("score", ctypes.c_int32), ("lives", ctypes.c_int32), ("level", ctypes.c_int32),
        ("dots_eaten", ctypes.c_int32), ("game_over", ctypes.c_int32),
        ("fruit_active", ctypes.c_int32), ("ticks", ctypes.c_int32),
        ("pacman", ctypes.c_int16 * 3),
        ("ghosts", (ctypes.c_int16 * 5) * 4),
        ("tiles", (ctypes.c_uint8 * COLS) * ROWS),
    ]


_COPY_PREFIX = "pacman_core_"
_active = set()          # library paths loaded by an open env in this process


def _unload(handle):
    if os.name == "nt":
        _ctypes.FreeLibrary(handle)
    else:
        _ctypes.dlclose(handle)


def _release(handle, path, tmpdir):
    """Unload one env's library and delete its temporary copy (runs once, from close() or finalizer)."""
    try:
        _unload(handle)
    finally:
        _active.discard(path)
        if tmpdir:
            shutil.rmtree(tmpdir, ignore_errors=True)


def _load_lib():
    """pacman.c keeps its state in one static struct, so every open env needs its own loaded library.
    The first open env in a process uses LIB itself; others load a private copy from a temp dir.
    Returns (lib, path, tmpdir); tmpdir is None when LIB itself was loaded."""
    if not os.path.exists(LIB):
        raise FileNotFoundError(f"{LIB} not found, run: python pacman_gym/build.py")
    path, tmpdir = LIB, None
    if LIB in _active:
        tmpdir = tempfile.mkdtemp(prefix=_COPY_PREFIX)
        path = os.path.join(tmpdir, os.path.basename(LIB))
        shutil.copy(LIB, path)
    try:
        lib = ctypes.CDLL(path)
    except OSError:
        if tmpdir:
            shutil.rmtree(tmpdir, ignore_errors=True)
        raise
    _active.add(path)
    p = ctypes.POINTER(PmObs)
    lib.pm_reset.argtypes, lib.pm_reset.restype = [p], None
    lib.pm_step.argtypes, lib.pm_step.restype = [ctypes.c_int, ctypes.c_int, p], ctypes.c_int
    lib.pm_bfs_action.argtypes, lib.pm_bfs_action.restype = [], ctypes.c_int
    lib.pm_obs_size.restype = ctypes.c_int
    if lib.pm_obs_size() != ctypes.sizeof(PmObs):
        _release(lib._handle, path, tmpdir)
        raise RuntimeError("PmObs layout mismatch")
    return lib, path, tmpdir


class PacmanEnv(gym.Env):
    """Observation (Dict):
        tiles  (31,28) uint8   0 empty, 1 wall, 2 dot, 3 pill, 4 ghost-house door
        pacman (3,)    int16   pixel x, pixel y, direction (0 right, 1 down, 2 left, 3 up)
        ghosts (4,5)   int16   per ghost (Blinky, Pinky, Inky, Clyde): x, y, dir, state, frightened
        stats  (5,)    int32   score, lives, level, dots_eaten, fruit_active
    Reward: score gained this step (game points). Terminated: game over.
    Each step holds the action for `frame_skip` 60 Hz ticks, then skips frozen ticks
    (READY, death and level-won animations). The game is deterministic; `seed` has no effect on it.
    Each open instance has its own copy of the native library; call close() (or let the env be
    garbage-collected) to unload it and remove its temporary file.
    """
    metadata = {"render_modes": ["ansi"]}

    def __init__(self, frame_skip=4, render_mode=None):
        self.frame_skip = int(frame_skip)
        self.render_mode = render_mode
        self._lib, path, tmpdir = _load_lib()
        # unloads the library and deletes its temp copy on close(), garbage collection or interpreter exit
        self._release = weakref.finalize(self, _release, self._lib._handle, path, tmpdir)
        self._obs = PmObs()
        self._pobs = ctypes.byref(self._obs)
        self.action_space = spaces.Discrete(len(ACTIONS))
        self.observation_space = spaces.Dict({
            "tiles": spaces.Box(0, 4, (ROWS, COLS), np.uint8),
            "pacman": spaces.Box(np.array([0, 0, 0]), np.array([223, 287, 3]), dtype=np.int16),
            "ghosts": spaces.Box(np.zeros((4, 5)), np.tile([223, 287, 3, 7, 1], (4, 1)), dtype=np.int16),
            "stats": spaces.Box(np.zeros(5), np.array([2**31 - 1, 10, 255, 244, 1]), dtype=np.int32),
        })
        self._score = 0

    def _get_obs(self):
        o = self._obs
        return {
            "tiles": np.ctypeslib.as_array(o.tiles).copy(),
            "pacman": np.ctypeslib.as_array(o.pacman).copy(),
            "ghosts": np.ctypeslib.as_array(o.ghosts).copy(),
            "stats": np.array([o.score, o.lives, o.level, o.dots_eaten, o.fruit_active], np.int32),
        }

    def _get_info(self):
        o = self._obs
        return {"score": o.score, "lives": o.lives, "level": o.level,
                "dots_eaten": o.dots_eaten, "ticks": o.ticks}

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._lib.pm_reset(self._pobs)
        self._score = self._obs.score
        return self._get_obs(), self._get_info()

    def step(self, action):
        done = self._lib.pm_step(int(action), self.frame_skip, self._pobs)
        reward = float(self._obs.score - self._score)
        self._score = self._obs.score
        return self._get_obs(), reward, bool(done), False, self._get_info()

    def baseline_action(self):
        """Action chosen by the validated pathfinding controller for the current state."""
        return self._lib.pm_bfs_action()

    def render(self):
        if self.render_mode == "ansi":
            chars = np.array(list(" #.o-"))[np.ctypeslib.as_array(self._obs.tiles)]
            actors = [(g[0], g[1], "G") for g in self._obs.ghosts] + [(self._obs.pacman[0], self._obs.pacman[1], "C")]
            for x, y, ch in actors:
                ty, tx = y // 8 - 3, x // 8
                if 0 <= ty < ROWS and 0 <= tx < COLS:
                    chars[ty, tx] = ch
            return "\n".join("".join(r) for r in chars)
        return None

    def close(self):
        """Unload this env's native library and delete its temporary copy. Safe to call more than once;
        the env cannot be used afterwards."""
        self._lib = None  # drop the function pointers before the library is unloaded
        self._release()
        super().close()
