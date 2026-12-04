"""Core checks (no Node or browser needed): C game-logic validator and pacman_gym.check.
Also creates .venv and installs requirements.txt if needed (bootstrap.py normally does this).
Writes everything to pacman_gym/check_results.txt and ends with a PASS/FAIL summary.
Exit code: 0 if every check passed, 1 if any failed."""
import os, subprocess, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VENV = os.path.join(ROOT, ".venv")
PY = os.path.join(VENV, "Scripts", "python.exe") if os.name == "nt" else os.path.join(VENV, "bin", "python")
LOG = os.path.join(ROOT, "pacman_gym", "check_results.txt")
out = open(LOG, "w")
results = []  # (name, "PASS" | "FAIL" | "SKIP", detail)


def log(s):
    out.write(s + "\n"); out.flush()


def sh(cmd, **kw):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, **kw)
    except (OSError, subprocess.TimeoutExpired) as e:
        log(f"$ {' '.join(cmd[-3:])}  ERROR {e}\n")
        return None
    log(f"$ {' '.join(cmd[-3:])}  rc={r.returncode}\n{r.stdout}{r.stderr[-3000:]}")
    return r


def record(name, problems):
    results.append((name, "FAIL" if problems else "PASS", "; ".join(problems)))


def rc_problems(r):
    if r is None:
        return ["did not run"]
    return [] if r.returncode == 0 else [f"exit code {r.returncode}"]


def check_problems(r):
    """pacman_gym.check exits 0 even when its agents report errors, so its output is checked too."""
    p = rc_problems(r)
    if r is None:
        return p
    p += [f"missing '{s}'" for s in ("check_env: passed", "check_env (gym.make): passed",
                                      "deterministic: True", "instances independent: True") if s not in r.stdout]
    for agent in ("random", "baseline"):
        line = next((l for l in r.stdout.splitlines() if l.startswith(agent + " ")), None)
        if line is None:
            p.append(f"no {agent} agent result")
        elif "errors=0" not in line.split() or "all_terminated=True" not in line.split():
            p.append(f"{agent} agent: {line.split('steps/s)')[-1].strip()}")
    return p


def validator_problems(r):
    p = rc_problems(r)
    if r is None:
        return p
    lines = [l for l in r.stdout.splitlines() if l.split()[:1] in (["fixed"], ["fixed2"], ["bfs"]) and "hash=" in l]
    if len(lines) != 3:
        p.append("expected fixed, fixed2 and bfs results")
    p += [f"{l.split()[0]} run reported errors" for l in lines if "errors=0" not in l.split()]
    if "fixed deterministic: yes" not in r.stdout:
        p.append("fixed-input runs differ")
    return p


def finish():
    log("summary:")
    for name, status, detail in results:
        line = f"  {status}  {name}" + (f"  ({detail})" if detail else "")
        log(line); print(line)
    n = {s: sum(r[1] == s for r in results) for s in ("PASS", "FAIL", "SKIP")}
    verdict = f"{'FAILED' if n['FAIL'] else 'PASSED'}: {n['PASS']} passed, {n['FAIL']} failed, {n['SKIP']} skipped"
    log(verdict); log("done")
    print(f"{verdict}  (log: {os.path.relpath(LOG, ROOT)})")
    sys.exit(1 if n["FAIL"] else 0)


def main():
    if not os.path.exists(PY):
        record(".venv created", rc_problems(sh([sys.executable, "-m", "venv", VENV])))
    record("requirements.txt installed", rc_problems(sh([PY, "-m", "pip", "install", "-q", "-r", os.path.join(ROOT, "requirements.txt")])))
    record("gymnasium and numpy import", rc_problems(sh([PY, "-c", "import gymnasium, numpy; print('gymnasium', gymnasium.__version__, 'numpy', numpy.__version__)"])))
    # validator rebuilt against the shared header must reproduce the earlier trace hashes
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "bench", ".zig"))
    build = rc_problems(sh([sys.executable, "-m", "ziglang", "cc", "-O2", "-Ipacman.c/sokol", "bench/validate_pacman_c.c", "-o", "bench/validate-O2.exe"], env=env))
    record("C validator build", build)
    if build:
        record("C validator", ["not run: build failed"])  # never run a stale binary
    else:
        record("C validator", validator_problems(sh([os.path.join(ROOT, "bench", "validate-O2.exe")])))
    record("pacman_gym.check", check_problems(sh([PY, "-m", "pacman_gym.check"])))


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # an unexpected runner error counts as a failure
        record("runner", [f"{type(e).__name__}: {e}"])
    finish()
