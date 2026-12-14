"""Set up SkillForge for development:  python bootstrap.py [--rebuild]

1. create .venv (if missing)
2. install Python dependencies from requirements.txt (if not already satisfied)
3. install the pinned Zig compiler into bench/.zig (if missing or a different version)
4. build the native cores  (pacman_gym/build.py, legacy + --strict)
5. build the WASM cores    (pacman_gym/build.py --wasm, legacy + --strict)
6. download Chart.js       (pinned and hash-checked, into pacman_gym/web/vendor; the Lab's charts use it)
7. create the empty workspace folder runs/ (git-ignored; nothing is put into it)

Safe to re-run: satisfied steps are skipped, and builds only run when a source file is newer than
the build output (or with --rebuild). Stops at the first failing step.
"""
import base64, glob, hashlib, io, os, re, subprocess, sys, tarfile, time, urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))
VENV = os.path.join(ROOT, ".venv")
VENV_PY = os.path.join(VENV, "Scripts", "python.exe") if os.name == "nt" else os.path.join(VENV, "bin", "python")
REQUIREMENTS = os.path.join(ROOT, "requirements.txt")
ZIG_DIR = os.path.join(ROOT, "bench", ".zig")
BUILD = os.path.join(ROOT, "pacman_gym", "build.py")
EXT = ".dll" if os.name == "nt" else ".so"
NATIVE_LIB = os.path.join(ROOT, "pacman_gym", "pacman_core" + EXT)              # as in build.py
NATIVE_STRICT_LIB = os.path.join(ROOT, "pacman_gym", "pacman_core_strict" + EXT)
WASM_LIB = os.path.join(ROOT, "pacman_gym", "web", "pacman_core.wasm")
WASM_STRICT_LIB = os.path.join(ROOT, "pacman_gym", "web", "pacman_core_strict.wasm")
# Chart.js for the Lab's charts (lab/static/charts.js). Not committed: its file is over the repo's 200 KB limit
# (tests/test_bundled_evaluation.py), so it is downloaded here from the npm registry, pinned and hash-checked like the
# Zig compiler. It goes into pacman_gym/web/vendor (git-ignored), which the Lab serves at /vendor/.
CHARTJS_VERSION = "4.6.3"
CHARTJS_URL = f"https://registry.npmjs.org/chart.js/-/chart.js-{CHARTJS_VERSION}.tgz"
CHARTJS_SHA512 = "KbF9XJ3USE/eqhh5yNJh5fNIu/yDtVabYaNk2SueG86wpmN4XPAp+EAiOsTMQWdvnhUEDfvqd3RJuM37cWEKXg=="   # the registry's integrity value
CHARTJS_DIR = os.path.join(ROOT, "pacman_gym", "web", "vendor")
CHARTJS_FILES = {   # file in the package -> (saved as, sha256 of the file)
    "package/dist/chart.umd.min.js": ("chart.umd.min.js", "aa7281a46b2bee72d57d87f710ff7d4e085b6c44681b0eb79556dd2513c96ea8"),
    "package/LICENSE.md": ("chart.js-LICENSE.md", "41a84aa2caba645f966a18d9c2056b73e6d3a81d80bc0046bc0011a2634d4cce"),
}
STEPS = 8


def step(n, msg):
    print(f"[{n}/{STEPS}] {msg}", flush=True)


def info(msg):
    print(f"      {msg}", flush=True)


def run(cmd):
    inside = lambda c: os.path.isabs(c) and os.path.normcase(c).startswith(os.path.normcase(ROOT + os.sep))
    info("$ " + " ".join(os.path.relpath(c, ROOT) if inside(c) else c for c in cmd))
    t = time.time()
    r = subprocess.run(cmd, cwd=ROOT)
    if r.returncode != 0:
        print(f"\nbootstrap failed: command exited with code {r.returncode}", file=sys.stderr)
        sys.exit(r.returncode)
    info(f"done ({time.time() - t:.0f}s)")


def pinned_requirements():
    """name -> version for 'name==version' lines; None if any line is not a simple pin."""
    pins = {}
    for line in open(REQUIREMENTS, encoding="utf-8"):
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        m = re.fullmatch(r"([A-Za-z0-9_.\-]+)==([A-Za-z0-9_.\-]+)", line)
        if not m:
            return None
        pins[m.group(1)] = m.group(2)
    return pins


def requirements_satisfied():
    pins = pinned_requirements()
    if pins is None:
        return False
    check = ("import sys, importlib.metadata as m\n"
             "def v(n):\n"
             "    try: return m.version(n)\n"
             "    except m.PackageNotFoundError: return None\n"
             f"sys.exit(0 if all(v(n) == ver for n, ver in {pins!r}.items()) else 1)\n")
    return subprocess.run([VENV_PY, "-c", check], cwd=ROOT).returncode == 0


def zig_pin():
    # the Zig pin lives in requirements.txt as a comment ("... ziglang==X.Y.Z"), not as a venv dependency
    m = re.search(r"ziglang==([0-9][0-9A-Za-z.]*)", open(REQUIREMENTS, encoding="utf-8").read())
    if not m:
        print("bootstrap failed: no 'ziglang==<version>' pin found in requirements.txt", file=sys.stderr)
        sys.exit(1)
    return m.group(1)


def zig_installed_version():
    found = glob.glob(os.path.join(ZIG_DIR, "ziglang-*.dist-info"))
    if len(found) != 1 or not os.path.isdir(os.path.join(ZIG_DIR, "ziglang")):
        return None
    return os.path.basename(found[0])[len("ziglang-"):-len(".dist-info")]


def newest_mtime(paths):
    return max(os.path.getmtime(p) for p in paths)


def build_inputs(wasm, strict=False):
    core_c = "pacman_core_strict.c" if strict else "pacman_core.c"
    srcs = [BUILD, os.path.join(ROOT, "pacman_gym", core_c), os.path.join(ROOT, "pacman_gym", "pacman_headless.h"),
            os.path.join(ROOT, "pacman.c", "pacman.c")]
    srcs += glob.glob(os.path.join(ROOT, "pacman.c", "sokol", "*.h"))
    srcs += glob.glob(os.path.join(ZIG_DIR, "ziglang-*.dist-info"))  # rebuild after a compiler change
    if wasm:
        srcs.append(os.path.join(ROOT, "pacman_gym", "pacman_wasm_strict.c" if strict else "pacman_wasm.c"))
    return srcs


def chartjs_installed():
    for saved, sha in CHARTJS_FILES.values():
        path = os.path.join(CHARTJS_DIR, saved)
        if not os.path.exists(path) or hashlib.sha256(open(path, "rb").read()).hexdigest() != sha:
            return False
    return True


def install_chartjs():
    """Download the pinned package, check its hash, and save only the files in CHARTJS_FILES (nothing else is unpacked).
    Returns an error message, or None. A failure is not fatal: the Lab works without charts and says how to fix it."""
    info(f"downloading {CHARTJS_URL}")
    try:
        with urllib.request.urlopen(CHARTJS_URL, timeout=60) as r:
            data = r.read()
    except OSError as e:
        return f"download failed ({e})"
    if base64.b64encode(hashlib.sha512(data).digest()).decode() != CHARTJS_SHA512:
        return "the downloaded package does not match the pinned hash; nothing was saved"
    os.makedirs(CHARTJS_DIR, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        for member, (saved, sha) in CHARTJS_FILES.items():
            body = tar.extractfile(tar.getmember(member)).read()
            if hashlib.sha256(body).hexdigest() != sha:
                return f"{member} does not match its pinned hash; nothing more was saved"
            with open(os.path.join(CHARTJS_DIR, saved), "wb") as f:
                f.write(body)
    info(f"saved {', '.join(s for s, _ in CHARTJS_FILES.values())} ({len(data) // 1024} KB package)")
    return None


def build(n, label, output, wasm, rebuild, strict=False):
    step(n, f"Building {label} -> {os.path.relpath(output, ROOT)}")
    if not rebuild and os.path.exists(output) and os.path.getmtime(output) >= newest_mtime(build_inputs(wasm, strict=strict)):
        info("up to date, skipping (use --rebuild to force)")
        return
    flags = (["--wasm"] if wasm else []) + (["--strict"] if strict else [])
    run([VENV_PY, BUILD] + flags)
    if not os.path.exists(output):
        print(f"bootstrap failed: build of {label} finished but {output} was not created", file=sys.stderr)
        sys.exit(1)


def main():
    rebuild = "--rebuild" in sys.argv[1:]
    print(f"SkillForge bootstrap ({sys.platform}, Python {sys.version.split()[0]})", flush=True)

    step(1, "Virtual environment (.venv)")
    if os.path.exists(VENV_PY):
        info("exists, skipping")
    else:
        run([sys.executable, "-m", "venv", VENV])

    step(2, "Python dependencies (requirements.txt)")
    if requirements_satisfied():
        info("all pinned versions already installed, skipping")
    else:
        run([VENV_PY, "-m", "pip", "install", "--disable-pip-version-check", "-r", REQUIREMENTS])

    version = zig_pin()
    step(3, f"Zig compiler {version} (bench/.zig)")
    installed = zig_installed_version()
    if installed == version:
        info("installed, skipping")
    else:
        if installed:
            info(f"found version {installed}, replacing")
        run([VENV_PY, "-m", "pip", "install", "--disable-pip-version-check", "--upgrade",
             "--target", ZIG_DIR, f"ziglang=={version}"])

    build(4, "native core (legacy)", NATIVE_LIB, wasm=False, rebuild=rebuild, strict=False)
    build(5, "native core (strict)", NATIVE_STRICT_LIB, wasm=False, rebuild=rebuild, strict=True)
    build(6, "WASM core (legacy)", WASM_LIB, wasm=True, rebuild=rebuild, strict=False)
    build(7, "WASM core (strict)", WASM_STRICT_LIB, wasm=True, rebuild=rebuild, strict=True)

    step(8, f"Chart.js {CHARTJS_VERSION} ({os.path.relpath(CHARTJS_DIR, ROOT)})")
    if chartjs_installed():
        info("installed, skipping")
    else:
        chart_problem = install_chartjs()
        if chart_problem:
            info(f"WARNING: {chart_problem}. The Lab still works, but its charts stay empty until this step succeeds "
                 "(re-run python bootstrap.py when online).")

    # the workspace folder the Lab and every tool write into (git-ignored). Only the folder: no models, skills or runs are ever added.
    os.makedirs(os.path.join(ROOT, "runs"), exist_ok=True)

    # PowerShell needs the leading ".\" to run a program by relative path
    py = r".\.venv\Scripts\python" if os.name == "nt" else ".venv/bin/python"
    print("\nSetup complete. Next steps (no venv activation needed):", flush=True)
    print(f"  check the setup: {py} -m pacman_gym.check", flush=True)
    print(f"  start the Lab:   {py} -m lab.server --port 8002", flush=True)
    print("                   then open http://127.0.0.1:8002/overview.html", flush=True)
    print('  full test suite: see "Developer validation" in README.md', flush=True)


if __name__ == "__main__":
    main()
