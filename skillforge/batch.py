"""Batch runner: runs the training jobs listed in a plan file, one after another (serial, so throughput is measured
without contention), and skips jobs whose run is already complete.

    python -m skillforge.batch configs/batches/<plan>.toml [--dry-run] [--no-checks]

Plan file:
    name = "comparison_v2_seeds"                 # log: runs/_logs/batch_<name>.txt (appended)
    checks = true                                # run `python -m skillforge.check` and pacman_gym/run_checks.py first;
                                                 # no training starts if they fail
    [[jobs]]
    config = "configs/comparison_v2.toml"
    arm = "standard"                             # optional
    seeds = [2, 3]
    timesteps = 500000                           # optional override (smoke tests); recorded in the run
    [[after]]                                    # optional: commands run after the jobs (e.g. a report)
    command = ["python", "-m", "skillforge.report", "..."]

Only one batch runs at a time: runs/_logs/exp.lock is taken exclusively, and a second runner exits at once.
Start it detached (e.g. Start-Process or a background terminal); it needs no polling, read the log when done."""
import argparse, atexit, os, subprocess, sys, time, tomllib

from skillforge import config as config_mod

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOGS = os.path.join(ROOT, "runs", "_logs")
LOCK = os.path.join(LOGS, "exp.lock")


def run_dir_for(job, seed):
    cfg = config_mod.load_config(os.path.join(ROOT, job["config"]), job.get("arm", "standard"))
    suffix = f"_t{job['timesteps']}" if job.get("timesteps") else ""
    return os.path.join(ROOT, "runs", cfg["name"], job.get("arm", "standard"), f"seed{seed}{suffix}")


def plan_jobs(plan):
    """[(label, job, seed, run_dir, complete)] in execution order."""
    out = []
    for job in plan["jobs"]:
        for seed in job["seeds"]:
            d = run_dir_for(job, seed)
            label = f"{os.path.basename(job['config'])[:-5]} seed {seed}" + (f" ({job['timesteps']} steps)" if job.get("timesteps") else "")
            out.append((label, job, seed, d, os.path.exists(os.path.join(d, "train_summary.json"))))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("plan")
    p.add_argument("--dry-run", action="store_true", help="print the jobs and which would be skipped, then exit")
    p.add_argument("--no-checks", action="store_true", help="skip the checks that normally precede training")
    a = p.parse_args(argv)
    plan = tomllib.load(open(a.plan, "rb"))
    jobs = plan_jobs(plan)
    if a.dry_run:
        for label, _, _, d, done in jobs:
            print(f"{'skip (complete)' if done else 'run'}  {label} -> {os.path.relpath(d, ROOT)}")
        return 0

    os.makedirs(LOGS, exist_ok=True)
    log_file = open(os.path.join(LOGS, f"batch_{plan['name']}.txt"), "a", encoding="utf-8")

    def log(s):
        log_file.write(f"{s}  [{time.strftime('%Y-%m-%d %H:%M:%S')}]\n")
        log_file.flush()

    try:
        os.close(os.open(LOCK, os.O_CREAT | os.O_EXCL))
    except FileExistsError:
        log(f"another runner holds {LOCK}; nothing launched (pid {os.getpid()})")
        print(f"another runner holds {LOCK}")
        return 1
    atexit.register(lambda: os.path.exists(LOCK) and os.remove(LOCK))
    log(f"batch {plan['name']} pid {os.getpid()} started: {len(jobs)} jobs")

    def sh(args, **kw):
        return subprocess.run([sys.executable, "-u"] + args, capture_output=True, text=True, errors="replace", cwd=ROOT, **kw)

    if plan.get("checks", True) and not a.no_checks:
        for args in (["-m", "skillforge.check"], [os.path.join("pacman_gym", "run_checks.py")]):
            r = sh(args)
            lines = (r.stdout + r.stderr).splitlines()
            log_file.write("\n".join(l for l in lines if l.startswith(("FAIL", "PASSED", "FAILED", "Traceback")) or "passed" in l) + "\n")
            log(f"{' '.join(args)} exit {r.returncode}")
            if r.returncode:
                log("checks failed; nothing else run")
                return 1

    for label, job, seed, d, done in jobs:
        if done:
            log(f"skip {label}: complete")
            continue
        args = ["-m", "skillforge.train", "--config", job["config"], "--arm", job.get("arm", "standard"), "--seed", str(seed)]
        if job.get("timesteps"):
            args += ["--timesteps", str(job["timesteps"])]
        log(f"===== train {label} -> {os.path.relpath(d, ROOT)}")
        t = time.time()
        r = sh(args)
        log_file.write("\n".join((r.stdout + r.stderr).strip().splitlines()[-2:]) + "\n")
        log(f"----- {label} exit {r.returncode} [{time.time() - t:.0f}s]")

    for step in plan.get("after", []):
        cmd = [sys.executable if c == "python" else c for c in step["command"]]
        r = subprocess.run(cmd, capture_output=True, text=True, errors="replace", cwd=ROOT)
        log(f"after {' '.join(step['command'][:4])} exit {r.returncode}" + ("" if r.returncode == 0 else ": " + (r.stdout + r.stderr).strip()[-300:]))
    log(f"done {plan['name']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
