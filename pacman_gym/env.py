"""Minimal Gymnasium env around headless pacman.c (native core via ctypes)."""
import _ctypes, ctypes, os, shutil, tempfile, weakref
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from .build import LIB, LIB_STRICT

ROWS, COLS = 31, 28
TIMERS_N = 7              # int32 values returned by pm_get_timers (see pacman_core.c)
COLLISION_MODES = ("legacy", "strict")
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


def lib_path_for(collision_mode="legacy"):
    if collision_mode not in COLLISION_MODES:
        raise ValueError(f"collision_mode must be one of {COLLISION_MODES}, got {collision_mode!r}")
    return LIB_STRICT if collision_mode == "strict" else LIB


def _load_lib(collision_mode="legacy"):
    """pacman.c keeps its state in one static struct, so every open env needs its own loaded library.
    The first open env in a process uses the built library itself; others load a private copy from a temp dir.
    Returns (lib, path, tmpdir); tmpdir is None when the built library itself was loaded."""
    base_lib = lib_path_for(collision_mode)
    if not os.path.exists(base_lib):
        hint = "python pacman_gym/build.py --strict" if collision_mode == "strict" else "python pacman_gym/build.py"
        raise FileNotFoundError(f"{base_lib} not found, run: {hint}")
    path, tmpdir = base_lib, None
    if base_lib in _active:
        tmpdir = tempfile.mkdtemp(prefix=_COPY_PREFIX)
        path = os.path.join(tmpdir, os.path.basename(base_lib))
        shutil.copy(base_lib, path)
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
    lib.pm_timers_size.restype = ctypes.c_int
    lib.pm_get_timers.argtypes, lib.pm_get_timers.restype = [ctypes.POINTER(ctypes.c_int32)], None
    try:                                   # native snapshots (older builds of the library lack them; plain training does not need them)
        lib.pm_snapshot_size.restype = ctypes.c_int
        lib.pm_save.argtypes, lib.pm_save.restype = [ctypes.c_char_p], None
        lib.pm_restore.argtypes, lib.pm_restore.restype = [ctypes.c_char_p, p], None
        lib.pm_state_hash.argtypes, lib.pm_state_hash.restype = [ctypes.c_int], ctypes.c_uint64
        lib.has_snapshots = True
    except AttributeError:
        lib.has_snapshots = False
    try:                                   # batched stepping (also optional; older builds lack it)
        lib.pm_step_many.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, p, ctypes.POINTER(ctypes.c_int)]
        lib.pm_step_many.restype = ctypes.c_int
        lib.has_step_many = True
    except AttributeError:
        lib.has_step_many = False
    if lib.pm_obs_size() != ctypes.sizeof(PmObs):
        _release(lib._handle, path, tmpdir)
        raise RuntimeError("PmObs layout mismatch")
    if lib.pm_timers_size() != TIMERS_N:
        _release(lib._handle, path, tmpdir)
        raise RuntimeError("timers layout mismatch (rebuild: python pacman_gym/build.py)")
    try:
        lib.pm_collision_mode.restype = ctypes.c_int
        lib_mode = "strict" if int(lib.pm_collision_mode()) == 1 else "legacy"
    except AttributeError:
        lib_mode = "legacy"
    if lib_mode != collision_mode:
        _release(lib._handle, path, tmpdir)
        raise RuntimeError(f"loaded library reports collision_mode={lib_mode!r}, expected {collision_mode!r}")
    return lib, path, tmpdir


class Snapshot:
    """An exact, immutable copy of the native game state (see pacman_core.c, "native snapshots"): the engine's single static state
    struct including its RNG and every timer, plus the env's reward baseline and collision_mode. It holds plain bytes, so it can be
    restored into any PacmanEnv of the SAME collision_mode (each env has its own library copy) and as often as needed."""
    __slots__ = ("data", "score", "frame_skip", "collision_mode")

    def __init__(self, data, score, frame_skip, collision_mode="legacy"):
        self.data, self.score, self.frame_skip = bytes(data), int(score), int(frame_skip)
        self.collision_mode = str(collision_mode)

    def __len__(self):
        return len(self.data)

    def __hash__(self):
        return hash((self.data, self.collision_mode))

    def __eq__(self, other):
        return isinstance(other, Snapshot) and self.data == other.data and self.collision_mode == other.collision_mode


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

    def __init__(self, frame_skip=4, render_mode=None, collision_mode="legacy"):
        if collision_mode not in COLLISION_MODES:
            raise ValueError(f"collision_mode must be one of {COLLISION_MODES}, got {collision_mode!r}")
        self.frame_skip = int(frame_skip)
        self.collision_mode = str(collision_mode)
        self.render_mode = render_mode
        self._lib, path, tmpdir = _load_lib(self.collision_mode)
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

    def timers(self):
        """Engine timing facts that are not part of the observation (read-only), as a tuple of 7 ints:
        frightened game ticks left for each of the 4 ghosts (0 unless frightened), the level's frightened duration, game ticks
        since the round's scatter/chase clock started, ghosts eaten with the current power pellet. Observations, rewards and
        features are unchanged by this accessor."""
        buf = (ctypes.c_int32 * TIMERS_N)()
        self._lib.pm_get_timers(buf)
        return tuple(int(v) for v in buf)

    # -- native snapshots ---------------------------------------------------------------------------------------------------
    def _need_snapshots(self):
        if not getattr(self._lib, "has_snapshots", False):
            raise RuntimeError("this build of pacman_core has no snapshot support (rebuild: python pacman_gym/build.py)")

    def save_state(self):
        """Snapshot of the current game state (about 1 microsecond-scale memcpy). Read-only: the live game is not touched."""
        self._need_snapshots()
        buf = ctypes.create_string_buffer(self._lib.pm_snapshot_size())
        self._lib.pm_save(buf)
        return Snapshot(buf.raw, self._score, self.frame_skip, collision_mode=self.collision_mode)

    def restore_state(self, snapshot):
        """Make this env's game exactly the snapshot's state (any snapshot of the same build and collision_mode, from any env).
        Returns (obs, info) like reset(). Rewards after a restore are measured from the snapshot's score."""
        self._need_snapshots()
        if getattr(snapshot, "collision_mode", "legacy") != self.collision_mode:
            raise ValueError(
                f"snapshot collision_mode {getattr(snapshot, 'collision_mode', 'legacy')!r} does not match "
                f"env collision_mode {self.collision_mode!r}"
            )
        if len(snapshot.data) != self._lib.pm_snapshot_size():
            raise ValueError("snapshot is from a different build of the native core")
        self._lib.pm_restore(snapshot.data, self._pobs)
        self._score = snapshot.score
        return self._get_obs(), self._get_info()

    @property
    def snapshots_supported(self):
        """True when this build of the native core has snapshots (save_state / restore_state)."""
        return bool(getattr(self._lib, "has_snapshots", False))

    def step_many(self, actions):
        """Play a fixed sequence of primitive actions in ONE native call; equivalent to calling step() for each action but without per-step
        Python work. An action of -1 means "the pathfinding controller's action at that moment" (what baseline_action() returns), decided
        natively. Stops at game over. Returns (steps_executed, game_over, observation, info); rewards are not returned (use the score in info)."""
        if not getattr(self._lib, "has_step_many", False):
            raise RuntimeError("this build of pacman_core has no batched stepping (rebuild: python pacman_gym/build.py)")
        a = np.asarray(actions, dtype=np.int8)
        over = ctypes.c_int(0)
        n = int(self._lib.pm_step_many(a.tobytes(), len(a), self.frame_skip, self._pobs, ctypes.byref(over)))
        self._score = self._obs.score
        return n, bool(over.value), self._get_obs(), self._get_info()

    def fork(self):
        """A new, independent PacmanEnv (its own library copy, same collision_mode) in exactly this env's current state. Close it when done."""
        other = PacmanEnv(frame_skip=self.frame_skip, collision_mode=self.collision_mode)
        other.restore_state(self.save_state())
        return other

    def state_hash(self, full=False):
        """FNV-1a of the snapshot regions of the native state (full=True: the whole struct). Equal hashes = identical game state."""
        self._need_snapshots()
        return int(self._lib.pm_state_hash(1 if full else 0))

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
