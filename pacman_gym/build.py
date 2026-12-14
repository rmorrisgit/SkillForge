"""Build the native core: python pacman_gym/build.py [--strict]  (uses `zig cc`, or $CC if set).
Build the WASM core:      python pacman_gym/build.py --wasm [--strict]  (needs zig; writes web/pacman_core[_strict].wasm)."""
import os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
EXT = ".dll" if os.name == "nt" else ".so"
LIB = os.path.join(HERE, "pacman_core" + EXT)
LIB_STRICT = os.path.join(HERE, "pacman_core_strict" + EXT)
WASM = os.path.join(HERE, "web", "pacman_core.wasm")
WASM_STRICT = os.path.join(HERE, "web", "pacman_core_strict.wasm")
WASM_EXPORTS = ("pm_obs_size", "pm_obs_ptr", "pm_reset_w", "pm_step_w", "pm_bfs_action")
WASM_STRICT_EXPORTS = WASM_EXPORTS + ("pm_collision_mode",)
ZIG = [sys.executable, "-m", "ziglang", "cc"]
ZIG_ENV = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "bench", ".zig"))  # pip install --target bench/.zig ziglang
INC = "-I" + os.path.join(ROOT, "pacman.c", "sokol")


def build(strict=False):
    src = os.path.join(HERE, "pacman_core_strict.c" if strict else "pacman_core.c")
    out = LIB_STRICT if strict else LIB
    if os.environ.get("CC"):
        cc, env = [os.environ["CC"]], None
    else:
        cc, env = ZIG, ZIG_ENV
    cmd = cc + ["-O2", "-shared", "-fPIC", INC, src, "-o", out]
    subprocess.run(cmd, check=True, env=env, cwd=HERE)
    return out


def build_wasm(strict=False):
    src = os.path.join(HERE, "pacman_wasm_strict.c" if strict else "pacman_wasm.c")
    out = WASM_STRICT if strict else WASM
    exports = WASM_STRICT_EXPORTS if strict else WASM_EXPORTS
    cmd = ZIG + ["--target=wasm32-wasi", "-mexec-model=reactor", "-O2", INC, src, "-o", out]
    cmd += [f"-Wl,--export={name}" for name in exports]
    subprocess.run(cmd, check=True, env=ZIG_ENV, cwd=HERE)
    return out


if __name__ == "__main__":
    strict = "--strict" in sys.argv
    print(build_wasm(strict=strict) if "--wasm" in sys.argv else build(strict=strict))
