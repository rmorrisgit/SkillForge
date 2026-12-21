"""Build step of the public deployment (see render.yaml):  python deploy/build_public.py

The public pages need two things that are not committed (both git-ignored, see .gitignore):
  1. the WASM game cores   pacman_gym/web/pacman_core.wasm and pacman_core_strict.wasm  (the replay viewer runs the game in the browser)
  2. Chart.js              pacman_gym/web/vendor/chart.umd.min.js                         (the Models page's charts)
This script produces them without the training stack: it installs the pinned Zig compiler (the pin in requirements.txt) into bench/.zig,
builds the two WASM cores with pacman_gym/build.py --wasm, and downloads the pinned, hash-checked Chart.js with bootstrap.py's own code.
It does not create a virtual environment, build the native cores or install requirements.txt.

A missing WASM core stops the build (the Replays page cannot work without it). A Chart.js download failure also stops it, so a deployment
never goes live with empty charts.
"""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import bootstrap  # noqa: E402  (importing it only defines names; its steps run from main())


def run(cmd):
    print("$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def main():
    version = bootstrap.zig_pin()
    if bootstrap.zig_installed_version() != version:
        run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "--upgrade", "--target", bootstrap.ZIG_DIR, f"ziglang=={version}"])
    for strict, output in ((False, bootstrap.WASM_LIB), (True, bootstrap.WASM_STRICT_LIB)):
        run([sys.executable, bootstrap.BUILD, "--wasm"] + (["--strict"] if strict else []))
        if not os.path.exists(output):
            sys.exit(f"build failed: {output} was not created")
    if not bootstrap.chartjs_installed():
        problem = bootstrap.install_chartjs()
        if problem:
            sys.exit(f"build failed: Chart.js: {problem}")
    os.makedirs(os.path.join(ROOT, "runs"), exist_ok=True)
    from lab import public_catalogue
    cat_path, cat_doc = public_catalogue.build_public_catalogue(verify_strict=True)
    n_models = len(cat_doc["library_response"]["entries"])
    n_gz = len(cat_doc["compressed_files"])
    print(f"public catalogue validated: {n_models} models, {n_gz} pre-compressed replays -> {os.path.relpath(cat_path, ROOT)}")
    print("public build complete", flush=True)


if __name__ == "__main__":
    main()
