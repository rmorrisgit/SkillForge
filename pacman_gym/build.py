"""Build the native core: python pacman_gym/build.py  (uses `zig cc`, or $CC if set).
Build the WASM core:      python pacman_gym/build.py --wasm  (needs zig; writes web/pacman_core.wasm)."""
import os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
LIB = os.path.join(HERE, "pacman_core" + (".dll" if os.name == "nt" else ".so"))
WASM = os.path.join(HERE, "web", "pacman_core.wasm")
WASM_EXPORTS = ("pm_obs_size", "pm_obs_ptr", "pm_reset_w", "pm_step_w", "pm_bfs_action")
ZIG = [sys.executable, "-m", "ziglang", "cc"]
ZIG_ENV = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "bench", ".zig"))  # pip install --target bench/.zig ziglang
INC = "-I" + os.path.join(ROOT, "pacman.c", "sokol")


def build():
    src = os.path.join(HERE, "pacman_core.c")
    if os.environ.get("CC"):
        cc, env = [os.environ["CC"]], None
    else:
        cc, env = ZIG, ZIG_ENV
    cmd = cc + ["-O2", "-shared", "-fPIC", INC, src, "-o", LIB]
    subprocess.run(cmd, check=True, env=env, cwd=HERE)
    return LIB


def build_wasm():
    src = os.path.join(HERE, "pacman_wasm.c")
    cmd = ZIG + ["--target=wasm32-wasi", "-mexec-model=reactor", "-O2", INC, src, "-o", WASM]
    cmd += [f"-Wl,--export={name}" for name in WASM_EXPORTS]
    subprocess.run(cmd, check=True, env=ZIG_ENV, cwd=HERE)
    return WASM


if __name__ == "__main__":
    print(build_wasm() if "--wasm" in sys.argv else build())
