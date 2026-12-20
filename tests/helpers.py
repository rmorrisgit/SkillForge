"""Shared helpers for the skill-discovery tests."""
import copy
import json
import os
import unittest

import numpy as np

from pacman_gym.build import LIB

NATIVE = os.path.exists(LIB)
needs_native = unittest.skipUnless(NATIVE, "native core not built (python bootstrap.py)")


def require_historical_artifacts(test, *paths):
    """Exact reproduction tests report missing inputs individually; ordinary tests use isolated fixtures."""
    missing = [os.fspath(p).replace(os.sep, "/") for p in paths if not os.path.isfile(p)]
    if missing:
        test.skipTest("historical artifacts unavailable: " + ", ".join(missing))


def synthetic_raw(player=(5, 5), direction=2, ghosts=None, lives=3):
    """A small hand-made raw observation (31 x 28 tiles: wall border, open interior, a few dots), no native core needed.
    player: tile (x, y); ghosts: list of (tile, state) for up to 4 ghosts (state 1 chase, 3 frightened, ...)."""
    tiles = np.zeros((31, 28), np.uint8)
    tiles[0, :] = tiles[30, :] = 1
    tiles[:, 0] = tiles[:, 27] = 1
    tiles[10:20, 10] = 1                       # a wall segment
    tiles[2, 2:10] = 2                         # a row of dots
    tiles[3, 3] = 3                            # one power pellet
    raw = {"tiles": tiles, "pacman": np.array([player[0] * 8 + 4, (player[1] + 3) * 8 + 4, direction], np.int16),
           "ghosts": np.zeros((4, 5), np.int16), "stats": np.array([0, lives, 0, 0, 0], np.int32)}
    for i in range(4):
        tile, st = (ghosts[i] if ghosts and i < len(ghosts) else ((20 + i, 25), 5))
        raw["ghosts"][i] = [tile[0] * 8 + 4, (tile[1] + 3) * 8 + 4, 2, st, int(st == 3)]
    return raw


def jload(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def clone(raw):
    return copy.deepcopy(raw)


def fast_config(**over):
    """Discovery config with small scenario sets and a short gameplay stage, for tests."""
    from skillforge.discovery import config as dcfg
    cfg = dcfg.resolve({
        "evaluation": {"states_per_set": 400, "stride": 3, "determinism_states": 40, "seed_ledger": "",
                       "gameplay": {"enabled": True, "episodes": 8, "max_steps": 3000},
                       "selective": {"pool_states": 300, "max_branches": 25, "horizon": 30}},
        "discovery": {"provider": "mock", "backend": "direct"},
        "llm": {"model": "test-model"},
    })
    for dotted, v in over.items():
        node = cfg
        *path, last = dotted.split(".")
        for k in path:
            node = node[k]
        node[last] = v
    return cfg


# -- a PRIVATE build of the native core with snapshot support, for tests. The shared pacman_gym/pacman_core.dll is never rebuilt or replaced.
_SNAP = {"path": None, "tried": False, "tmp": None}


def _zig_paths():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    found = [os.path.join(root, "bench", ".zig")]
    try:
        import subprocess
        common = subprocess.run(["git", "rev-parse", "--git-common-dir"], cwd=root, capture_output=True, text=True).stdout.strip()
        if common:
            found.append(os.path.join(os.path.dirname(os.path.abspath(os.path.join(root, common))), "bench", ".zig"))
    except Exception:
        pass
    return [p for p in found if os.path.isdir(p)]


def zig_test_env(directory, zig_path):
    """Isolate each compiler invocation from shared and system-managed Zig caches."""
    return dict(os.environ, PYTHONPATH=zig_path,
                ZIG_GLOBAL_CACHE_DIR=os.path.join(directory, "zig-global"),
                ZIG_LOCAL_CACHE_DIR=os.path.join(directory, "zig-local"))


def snapshot_library():
    """Path of a native library with snapshot support, or None. The library in pacman_gym/ is used when it already has the snapshot functions; otherwise the current
    pacman_core.c is compiled once per process into a temp directory (zig, or $CC)."""
    if _SNAP["tried"]:
        return _SNAP["path"]
    _SNAP["tried"] = True
    import atexit
    import ctypes
    import shutil
    import subprocess
    import sys
    import tempfile
    if NATIVE:
        try:
            lib = ctypes.CDLL(LIB)
            if hasattr(lib, "pm_save") and hasattr(lib, "pm_step_many"):          # the committed snapshots plus batched stepping
                _SNAP["path"] = LIB
                return LIB
        except OSError:
            pass
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    d = tempfile.mkdtemp(prefix="pm_snap_test_")
    _SNAP["tmp"] = d
    atexit.register(shutil.rmtree, d, True)
    out = os.path.join(d, os.path.basename(LIB))
    inc = "-I" + os.path.join(root, "pacman.c", "sokol")
    src = os.path.join(root, "pacman_gym", "pacman_core.c")
    try:
        if os.environ.get("CC"):
            subprocess.run([os.environ["CC"], "-O2", "-shared", "-fPIC", inc, src, "-o", out], check=True, capture_output=True)
        else:
            zig = _zig_paths()
            if not zig:
                return None
            subprocess.run([sys.executable, "-m", "ziglang", "cc", "-O2", "-shared", "-fPIC", inc, src, "-o", out], check=True, capture_output=True,
                           env=zig_test_env(d, zig[0]), timeout=180)
    except Exception:
        return None
    _SNAP["path"] = out
    return out


def require_snapshot_library():
    """Lazy (no compile at import time): the snapshot-enabled library path, or skip the calling test class."""
    path = snapshot_library()
    if path is None:
        raise unittest.SkipTest("no C compiler for the snapshot-enabled native core (zig or $CC)")
    return path


class use_native_library:
    """Context manager / class decorator helper: point pacman_gym.env.LIB at `path` and restore it afterwards."""

    def __init__(self, path):
        self.path, self.old = path, None

    def __enter__(self):
        import pacman_gym.env as pgenv
        self.old, pgenv.LIB = pgenv.LIB, self.path
        return self

    def __exit__(self, *exc):
        import pacman_gym.env as pgenv
        pgenv.LIB = self.old
