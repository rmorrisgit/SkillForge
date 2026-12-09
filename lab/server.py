"""SkillForge Lab: a local web UI to launch, queue and compare PPO training runs.

    .\\.venv\\Scripts\\python -m lab.server            # then open http://127.0.0.1:8002/

The Lab is a front end only. It runs the existing commands as subprocesses
    python -m skillforge.train ...            (one at a time, from an in-memory queue)
    python -m skillforge.replay record ...
and reads the files they write under runs/<name>/. It never imports or changes the training, evaluation or
environment code, apart from skillforge.config.load_config, which it calls to validate a run's settings before the
run starts. Standard library only.

Pages (lab/static/): index.html (Lab: configure, validate, queue, watch, record replays) and compare.html (Compare:
evaluation curves, final results, settings diff). The replay viewer (pacman_gym/web) is also served at /viewer/.
The queue lives in server memory and is lost when the server stops; finished runs stay on disk. Subprocess output is
also written to lab/logs/ (git-ignored)."""
import argparse, atexit, collections, csv, itertools, json, os, posixpath, re, subprocess, sys, threading, time, tomllib
import urllib.parse
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

LAB_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(LAB_DIR)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from skillforge import config as config_mod          # noqa: E402  (light: stable_baselines3 is imported lazily)

STATIC_DIR = os.path.join(LAB_DIR, "static")
LOG_DIR = os.path.join(LAB_DIR, "logs")
RUNS_DIR = os.path.join(ROOT, "runs")
WEB_DIR = os.path.join(ROOT, "pacman_gym", "web")
HOST, DEFAULT_PORT = "127.0.0.1", 8002
LIVE_FILE = "live.json"                              # written by skillforge.live during training with --live
DISPLAY_PYTHON = r".\.venv\Scripts\python" if os.name == "nt" else ".venv/bin/python"

NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")
SELECT_RE = re.compile(r"^(max_pellets|max_score|cleared|index:\d+)$")
CHECKPOINT_RE = re.compile(r"^model_(\d+)_steps\.zip$")
LOG_LINES = 600
# Optional settings shown in the Lab's "Advanced" section: (config key, help text). Values are pre-filled from
# configs/default.toml and passed as --set only when changed.
ADVANCED = [
    ("env.noop_max", "random 0..N no-op steps after each training reset (0 = fixed start)"),
    ("ppo.ent_coef", "entropy bonus; lower values collapsed in research"),
    ("ppo.learning_rate", "Adam learning rate"),
    ("ppo.gamma", "discount factor"),
    ("ppo.n_steps", "rollout steps per env (rollout = n_steps * n_envs)"),
    ("ppo.batch_size", "minibatch size"),
    ("ppo.n_epochs", "optimisation epochs per rollout"),
    ("ppo.clip_range", "PPO clip range"),
    ("policy.net_arch", "hidden layer sizes, e.g. [256, 256]"),
    ("train.n_envs", "parallel training environments"),
    ("train.checkpoint_freq", "save checkpoints/model_<N>_steps.zip every N steps"),
    ("eval.freq", "evaluate every N steps (changes nothing in eval_hash)"),
]


# ---- config helpers --------------------------------------------------------------------------------------------

def raw_defaults():
    """configs/default.toml as written (presets unresolved)."""
    with open(config_mod.DEFAULT, "rb") as f:
        return tomllib.load(f)


def get_path(d, dotted):
    for k in dotted.split("."):
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def parse_value(text):
    """A value typed on the page, read as TOML (like --set does). Returns (ok, value)."""
    text = str(text).strip()
    if not text:
        return False, None
    try:
        return True, tomllib.loads(f"v = {text}")["v"]
    except tomllib.TOMLDecodeError:
        return False, None


def toml_text(v):
    """Python value -> TOML literal for --set."""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if v != v or v in (float("inf"), float("-inf")):
            raise ValueError("inf and nan are not allowed")
        return repr(v)
    if isinstance(v, str):
        return json.dumps(v)
    if isinstance(v, list):
        return "[" + ",".join(toml_text(x) for x in v) + "]"
    raise ValueError(f"unsupported value {v!r}")


def same_value(a, b):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        return float(a) == float(b)
    return a == b


def default_name(objective, timesteps, seed, noop_max):
    """Same rule as skillforge.train.default_name."""
    budget = f"{timesteps / 1e6:g}M" if timesteps >= 1_000_000 else f"{timesteps / 1e3:g}k"
    noop = f"_noop{noop_max}" if noop_max else ""
    return f"{objective}_{budget}{noop}_seed{seed}"


def shell_quote(arg):
    """Quote one argument for display so it can be pasted into PowerShell or cmd."""
    if re.fullmatch(r"[A-Za-z0-9_.:=+\-/\\]+", arg):
        return arg
    return '"' + arg.replace('"', '\\"') + '"'


def display_command(args):
    return " ".join([DISPLAY_PYTHON] + [shell_quote(a) for a in args])


def run_dir_taken(name):
    """training refuses a run directory that exists and is not empty"""
    d = os.path.join(RUNS_DIR, name)
    return os.path.isdir(d) and bool(os.listdir(d))


def build_run(spec):
    """Turn the Lab form into the training command. Returns a dict with ok/errors/warnings, the --set list, the
    argument list for `python`, the display command, and the resolved config if it validated."""
    errors, warnings = [], []
    raw = raw_defaults()
    objective = str(spec.get("objective", ""))
    if objective not in config_mod.OBJECTIVES:
        errors.append(f"objective must be one of {', '.join(config_mod.OBJECTIVES)}")
        return {"ok": False, "errors": errors, "warnings": warnings}

    def int_field(key, label, minimum):
        ok, v = parse_value(spec.get(key, ""))
        if not ok or isinstance(v, bool) or not isinstance(v, int) or v < minimum:
            errors.append(f"{label} must be a whole number >= {minimum}")
            return None
        return v

    timesteps = int_field("timesteps", "timesteps", 1)
    seed = int_field("seed", "seed", 0)

    sets = []
    preset = get_path(raw, f"reward.presets.{objective}") or {}
    weights = spec.get("weights") or {}
    for term in config_mod.REWARD_TERMS:
        text = weights.get(term, "")
        if str(text).strip() == "":
            continue                                          # blank = keep the preset value
        ok, v = parse_value(text)
        if not ok or isinstance(v, bool) or not isinstance(v, (int, float)):
            errors.append(f"reward weight {term!r} must be a number, got {text!r}")
            continue
        if not same_value(v, preset.get(term, 0.0)):
            sets.append(f"reward.presets.{objective}.{term}={toml_text(v)}")

    advanced = spec.get("advanced") or {}
    for key, _ in ADVANCED:
        text = advanced.get(key, "")
        if str(text).strip() == "":
            continue
        ok, v = parse_value(text)
        if not ok:
            errors.append(f"{key}: {text!r} is not a valid value (TOML syntax, e.g. 0.02 or [256, 256])")
            continue
        if not same_value(v, get_path(raw, key)):
            sets.append(f"{key}={toml_text(v)}")

    for line in str(spec.get("extra_sets", "")).splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("--set"):
            line = line[5:].strip().lstrip("=").strip()
        if "=" not in line:
            errors.append(f"extra --set line {line!r} must look like section.key=value")
            continue
        sets.append(line)

    input_errors = list(errors)                    # problems with the settings themselves (block validation)
    name = str(spec.get("name", "")).strip()
    noop = get_path(raw, "env.noop_max") or 0
    for s in sets:
        if s.startswith("env.noop_max="):
            ok, v = parse_value(s.split("=", 1)[1])
            noop = v if ok and isinstance(v, int) else noop
    suggested = default_name(objective, timesteps, seed, noop) if timesteps and seed is not None else None
    if not name:
        errors.append("run name is required")
    elif not NAME_RE.match(name):
        errors.append("run name may use letters, digits, '.', '_' and '-' only (no spaces or slashes)")
    elif run_dir_taken(name):
        errors.append(f"runs/{name} already exists and training never overwrites a run; choose another name")

    args = ["-m", "skillforge.train", "--objective", objective, "--timesteps", str(timesteps or ""),
            "--seed", str(seed if seed is not None else ""), "--name", name]
    for s in sets:
        args += ["--set", s]
    if spec.get("live", True) is not False:
        args.append("--live")                       # live.json for the Live page; does not change training

    resolved = None
    if not input_errors:
        # exactly what skillforge.train does: user --set items first, then the flags as sets
        all_sets = sets + [f'reward.objective="{objective}"', f"train.total_timesteps={timesteps}", f"train.seed={seed}"]
        try:
            resolved = config_mod.load_config(None, all_sets)
        except config_mod.ConfigError as e:
            errors.insert(0, f"ConfigError: {e}")
        except Exception as e:                                   # e.g. a section that is not a table
            errors.insert(0, f"{type(e).__name__}: {e}")
    if resolved is not None:
        for s in sets:
            if s.startswith("reward.presets.") and not s.startswith(f"reward.presets.{objective}."):
                warnings.append(f"{s.split('=')[0]} changes a preset other than {objective!r}; it has no effect on this run")

    return {"ok": not errors, "errors": errors, "warnings": warnings, "sets": sets, "args": args,
            "command": display_command(args), "name": name, "suggested_name": suggested,
            "timesteps": timesteps, "objective": objective, "seed": seed,
            "resolved": {"reward": resolved["reward"], "train": resolved["train"], "env": resolved["env"]} if resolved else None}


# ---- jobs and queues -------------------------------------------------------------------------------------------

class Job:
    _ids = itertools.count(1)

    def __init__(self, kind, name, args, command, info=None):
        self.id = next(Job._ids)
        self.kind, self.name, self.args, self.command, self.info = kind, name, args, command, info or {}
        self.status = "queued"                                 # queued | running | done | failed | stopped
        self.exit_code = None
        self.error = None
        self.created, self.started, self.finished = time.time(), None, None
        self.log = collections.deque(maxlen=LOG_LINES)
        self.log_path = None
        self.proc = None
        self.stop_requested = False

    def to_dict(self, tail=0):
        d = {"id": self.id, "kind": self.kind, "name": self.name, "command": self.command, "info": self.info,
             "status": self.status, "exit_code": self.exit_code, "error": self.error, "created": self.created,
             "started": self.started, "finished": self.finished,
             "log_file": os.path.relpath(self.log_path, ROOT) if self.log_path else None}
        if tail:
            d["log_tail"] = list(self.log)[-tail:]
        return d


class Worker:
    """Runs the queued jobs of one kind one at a time, each as a subprocess of this server's Python."""

    def __init__(self, kind, before_start=None):
        self.kind, self.before_start = kind, before_start
        self.jobs = []
        self.paused = False
        self.cond = threading.Condition()
        threading.Thread(target=self._loop, name=f"{kind}-worker", daemon=True).start()

    def add(self, job):
        with self.cond:
            self.jobs.append(job)
            self.cond.notify_all()
        return job

    def find(self, job_id):
        with self.cond:
            return next((j for j in self.jobs if j.id == job_id), None)

    def running(self):
        with self.cond:
            return next((j for j in self.jobs if j.status == "running"), None)

    def set_paused(self, paused):
        with self.cond:
            self.paused = bool(paused)
            self.cond.notify_all()

    def remove(self, job_id):
        with self.cond:
            j = next((j for j in self.jobs if j.id == job_id), None)
            if j is None or j.status == "running":
                return False
            self.jobs.remove(j)
            return True

    def move(self, job_id, delta):
        with self.cond:
            queued = [j for j in self.jobs if j.status == "queued"]
            j = next((j for j in queued if j.id == job_id), None)
            if j is None:
                return False
            k = queued.index(j) + delta
            if not 0 <= k < len(queued):
                return False
            a, b = self.jobs.index(j), self.jobs.index(queued[k])
            self.jobs[a], self.jobs[b] = self.jobs[b], self.jobs[a]
            return True

    def clear_finished(self):
        with self.cond:
            self.jobs = [j for j in self.jobs if j.status in ("queued", "running")]

    def stop(self, job_id):
        j = self.find(job_id)
        if j is None or j.status != "running" or j.proc is None:
            return False
        j.stop_requested = True
        try:
            j.proc.terminate()                    # Windows: TerminateProcess; training uses DummyVecEnv (one process)
        except OSError:
            pass
        return True

    def stop_all(self):
        for j in list(self.jobs):
            if j.status == "running" and j.proc is not None:
                j.stop_requested = True
                try:
                    j.proc.terminate()
                except OSError:
                    pass

    def _next(self):
        with self.cond:
            while True:
                if not self.paused:
                    j = next((j for j in self.jobs if j.status == "queued"), None)
                    if j is not None:
                        j.status, j.started = "running", time.time()
                        return j
                self.cond.wait(timeout=1.0)

    def _loop(self):
        while True:
            job = self._next()
            try:
                self._run(job)
            except Exception as e:                       # never let the worker thread die
                job.status, job.error, job.finished = "failed", f"{type(e).__name__}: {e}", time.time()

    def _run(self, job):
        if self.before_start:
            problem = self.before_start(job)
            if problem:
                job.status, job.error, job.finished = "failed", problem, time.time()
                job.log.append(f"[lab] not started: {problem}")
                return
        os.makedirs(LOG_DIR, exist_ok=True)
        job.log_path = os.path.join(LOG_DIR, f"{time.strftime('%Y%m%d-%H%M%S')}_{job.kind}_{job.name}.log")
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        with open(job.log_path, "w", encoding="utf-8") as log:
            header = f"[lab] {job.command}"
            log.write(header + "\n")
            job.log.append(header)
            job.proc = subprocess.Popen([sys.executable, *job.args], cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                        encoding="utf-8", errors="replace", bufsize=1)
            for line in job.proc.stdout:
                line = line.rstrip("\r\n")
                job.log.append(line)
                log.write(line + "\n")
                log.flush()
            job.exit_code = job.proc.wait()
            if job.stop_requested:
                job.status = "stopped"
            else:
                job.status = "done" if job.exit_code == 0 else "failed"
            tail = f"[lab] {job.status} (exit code {job.exit_code})"
            job.log.append(tail)
            log.write(tail + "\n")
        job.finished = time.time()
        job.proc = None
        if job.kind == "replay" and job.status == "done":
            for line in reversed(job.log):
                m = re.match(r"recorded (.+?\.json):", line)
                if m:
                    job.info["replay_file"] = os.path.basename(m.group(1))
                    break


def check_train_start(job):
    """Re-check right before launching: the queue may have waited a long time."""
    if run_dir_taken(job.name):
        return f"runs/{job.name} already exists"
    plan = build_run(job.info["spec"])
    if not plan["ok"]:
        return "; ".join(plan["errors"])
    if plan["args"] != job.args:
        return "configs/default.toml changed since this run was queued; remove it and add it again"
    return None


TRAIN = Worker("train", before_start=check_train_start)
REPLAY = Worker("replay")


@atexit.register
def _stop_children():
    TRAIN.stop_all()
    REPLAY.stop_all()


# ---- reading run folders ---------------------------------------------------------------------------------------

_cache = {}


def cached(path, parse):
    """parse(path) cached by (mtime, size); returns None when missing or unreadable mid-write."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    key = (st.st_mtime_ns, st.st_size)
    hit = _cache.get(path)
    if hit and hit[0] == key:
        return hit[1]
    try:
        value = parse(path)
    except (OSError, ValueError, KeyError, csv.Error, UnicodeDecodeError):
        return hit[1] if hit else None
    _cache[path] = (key, value)
    return value


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def number(text):
    if text is None or text == "":
        return None
    try:
        v = float(text)
    except ValueError:
        return text
    return int(v) if v.is_integer() and "." not in text and "e" not in text.lower() else v


def read_history(path):
    """eval_history.csv -> {"columns": [...], "rows": [{column: value}]}"""
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = []
        for r in reader:
            if len(r) != len(header):
                continue                                   # partial last line while training writes it
            rows.append({h: (v if h == "label" else number(v)) for h, v in zip(header, r)})
    return {"columns": header, "rows": rows}


def read_progress(path):
    """progress.csv -> the last row with a timestep (SB3 rewrites the header when new keys appear)."""
    with open(path, newline="", encoding="utf-8") as f:
        last = None
        for row in csv.DictReader(f):
            if row.get("time/total_timesteps"):
                last = row
    if last is None:
        return None
    keys = {"time/total_timesteps": "timesteps", "time/fps": "fps", "time/time_elapsed": "elapsed",
            "rollout/ep_rew_mean": "ep_rew_mean", "rollout/ep_len_mean": "ep_len_mean"}
    return {short: number(last.get(k)) for k, short in keys.items()}


def checkpoints(run):
    d = os.path.join(RUNS_DIR, run, "checkpoints")
    out = []
    if os.path.isdir(d):
        for f in os.listdir(d):
            m = CHECKPOINT_RE.match(f)
            if m:
                out.append(int(m.group(1)))
    return sorted(out)


def run_names():
    if not os.path.isdir(RUNS_DIR):
        return []
    return sorted(n for n in os.listdir(RUNS_DIR) if os.path.isdir(os.path.join(RUNS_DIR, n)))


def run_status(name):
    d = os.path.join(RUNS_DIR, name)
    if os.path.exists(os.path.join(d, "train_summary.json")):
        return "finished"
    r = TRAIN.running()
    if r is not None and r.name == name:
        return "running"
    return "incomplete"


def run_info(name):
    d = os.path.join(RUNS_DIR, name)
    cfg = cached(os.path.join(d, "config.json"), read_json) or {}
    meta = cached(os.path.join(d, "meta.json"), read_json) or {}
    summary = cached(os.path.join(d, "train_summary.json"), read_json)
    hist = cached(os.path.join(d, "eval_history.csv"), read_history)
    status = run_status(name)
    done = summary["total_timesteps"] if summary else None
    if done is None and status == "running":
        prog = cached(os.path.join(d, "progress.csv"), read_progress)
        done = prog["timesteps"] if prog else None
    if done is None and hist and hist["rows"]:
        done = hist["rows"][-1].get("timesteps")
    reward = cfg.get("reward") or {}
    return {
        "name": name, "status": status, "objective": reward.get("objective", meta.get("objective")),
        "weights": reward.get("weights"), "timesteps": get_path(cfg, "train.total_timesteps"), "timesteps_done": done,
        "seed": get_path(cfg, "train.seed") if cfg else meta.get("seed"), "started": meta.get("started"),
        "eval_hash": meta.get("eval_hash"), "training_hash": meta.get("training_hash"),
        "suites": [s["name"] for s in get_path(cfg, "eval.suites") or []],
        "has_model": os.path.exists(os.path.join(d, "model.zip")), "checkpoints": checkpoints(name),
        "evaluations": len(hist["rows"]) if hist else 0, "has_config": bool(cfg),
    }


def trimmed_summary(summary):
    if not summary:
        return None
    s = dict(summary)
    te = dict(s.get("training_episodes") or {})
    clears = te.pop("level_clears", None) or []
    te["first_level_clear_timesteps"] = clears[0]["timesteps"] if clears else None
    s["training_episodes"] = te
    return s


def flatten(obj, prefix=""):
    out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.update(flatten(v, f"{prefix}{k}."))
    elif isinstance(obj, list) and obj and all(isinstance(x, dict) and "name" in x for x in obj):
        for x in obj:                                       # eval.suites -> eval.suites.<name>.<key>
            out.update(flatten({k: v for k, v in x.items() if k != "name"}, f"{prefix}{x['name']}."))
    else:
        out[prefix[:-1]] = obj
    return out


DIFF_ORDER = ["reward.", "train.", "ppo.", "policy.", "env.", "normalize.", "eval.", "meta."]


def compare(names):
    runs, flat = [], {}
    for name in names:
        d = os.path.join(RUNS_DIR, name)
        cfg = cached(os.path.join(d, "config.json"), read_json) or {}
        meta = cached(os.path.join(d, "meta.json"), read_json) or {}
        summary = cached(os.path.join(d, "train_summary.json"), read_json)
        hist = cached(os.path.join(d, "eval_history.csv"), read_history) or {"columns": [], "rows": []}
        info = run_info(name)
        runs.append({**info, "history": hist, "summary": trimmed_summary(summary)})
        f = flatten(cfg)
        for k in ("eval_hash", "training_hash", "git_commit"):
            if k in meta:
                f[f"meta.{k}"] = meta[k]
        flat[name] = f
    keys = sorted(set().union(*flat.values()) if flat else [],
                  key=lambda k: (next((i for i, p in enumerate(DIFF_ORDER) if k.startswith(p)), 99), k))
    diff = []
    for k in keys:
        values = [flat[n].get(k, None) for n in names]
        if any(json.dumps(v, sort_keys=True) != json.dumps(values[0], sort_keys=True) for v in values[1:]):
            diff.append({"key": k, "values": dict(zip(names, values))})
    hashes = {r["name"]: r["eval_hash"] for r in runs}
    return {"runs": runs, "diff": diff, "eval_hashes": hashes,
            "eval_hash_mismatch": len(set(hashes.values())) > 1}


def live_runs():
    """Runs that have a live view (trained with --live), running ones first, then newest."""
    out = []
    for name in run_names():
        path = os.path.join(RUNS_DIR, name, LIVE_FILE)
        try:
            mtime = os.stat(path).st_mtime
        except OSError:
            continue
        out.append({"name": name, "status": run_status(name), "updated": mtime, "age": time.time() - mtime})
    return sorted(out, key=lambda r: (r["status"] != "running", -r["updated"]))


def live_snapshot(name):
    if name not in run_names():
        raise ApiError(404, f"unknown run {name!r}")
    path = os.path.join(RUNS_DIR, name, LIVE_FILE)
    snap = cached(path, read_json)
    if snap is None:
        raise ApiError(404, f"runs/{name} has no live view (it was trained without --live)")
    try:
        age = time.time() - os.stat(path).st_mtime
    except OSError:
        age = None
    return {"name": name, "status": run_status(name), "age": age, "snapshot": snap}


def live_progress(job):
    d = os.path.join(RUNS_DIR, job.name)
    prog = cached(os.path.join(d, "progress.csv"), read_progress)
    hist = cached(os.path.join(d, "eval_history.csv"), read_history)
    total = job.info.get("timesteps")
    out = {"total": total, "timesteps": None, "fps": None, "eta_seconds": None, "fraction": 0.0,
           "elapsed": time.time() - job.started if job.started else None, "latest_eval": None, "history": hist}
    if prog:
        out.update(timesteps=prog["timesteps"], fps=prog["fps"], ep_rew_mean=prog["ep_rew_mean"],
                   ep_len_mean=prog["ep_len_mean"])
        if total and prog["timesteps"] is not None:
            out["fraction"] = min(1.0, prog["timesteps"] / total)
            if prog["fps"]:
                out["eta_seconds"] = max(0.0, (total - prog["timesteps"]) / prog["fps"])
    if hist and hist["rows"]:
        out["latest_eval"] = hist["rows"][-1]
    return out


# ---- HTTP ------------------------------------------------------------------------------------------------------

class ApiError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def bootstrap_info():
    raw = raw_defaults()
    presets = {o: {t: float((get_path(raw, f"reward.presets.{o}") or {}).get(t, 0.0)) for t in config_mod.REWARD_TERMS}
               for o in config_mod.OBJECTIVES}
    return {
        "objectives": list(config_mod.OBJECTIVES), "reward_terms": list(config_mod.REWARD_TERMS),
        "presets": presets, "default_objective": get_path(raw, "reward.objective"),
        "default_timesteps": get_path(raw, "train.total_timesteps"), "default_seed": get_path(raw, "train.seed"),
        "advanced": [{"key": k, "help": h, "default": toml_text(get_path(raw, k))} for k, h in ADVANCED],
        "suites": [s["name"] for s in get_path(raw, "eval.suites")],
        "display_python": DISPLAY_PYTHON, "root": ROOT,
    }


def state():
    running = TRAIN.running()
    jobs = []
    for j in list(TRAIN.jobs):
        d = j.to_dict(tail=60 if j.status == "running" else 0)
        if j.status == "running":
            d["progress"] = live_progress(j)
        jobs.append(d)
    return {"train_jobs": jobs, "paused": TRAIN.paused,
            "replay_jobs": [j.to_dict(tail=30) for j in list(REPLAY.jobs)],
            "running": running.name if running else None}


def add_train(spec):
    plan = build_run(spec)
    if not plan["ok"]:
        raise ApiError(400, "; ".join(plan["errors"]))
    clash = next((j for j in TRAIN.jobs if j.name == plan["name"] and j.status in ("queued", "running")), None)
    if clash:
        raise ApiError(400, f"a run named {plan['name']!r} is already {clash.status}")
    job = Job("train", plan["name"], plan["args"], plan["command"],
              info={"spec": spec, "timesteps": plan["timesteps"], "objective": plan["objective"], "seed": plan["seed"],
                    "sets": plan["sets"]})
    return TRAIN.add(job).to_dict()


def replay_plan(body):
    run = str(body.get("run", ""))
    if run not in run_names():
        raise ApiError(400, f"no run {run!r} in runs/")
    info = run_info(run)
    suite = str(body.get("suite") or "sto_fixed")
    if info["suites"] and suite not in info["suites"]:
        raise ApiError(400, f"run {run} has no suite {suite!r}")
    select = str(body.get("select") or "max_pellets").strip()
    if not SELECT_RE.match(select):
        raise ApiError(400, "select must be max_pellets, max_score, cleared or index:<i>")
    checkpoint = body.get("checkpoint")
    if checkpoint in ("", None, "final"):
        checkpoint = None
        if not info["has_model"]:
            raise ApiError(400, f"runs/{run}/model.zip does not exist (unfinished run); choose a checkpoint")
    else:
        checkpoint = int(checkpoint)
        if checkpoint not in info["checkpoints"]:
            raise ApiError(400, f"runs/{run} has no checkpoint at {checkpoint} steps")
    title = str(body.get("title") or "").strip()
    args = ["-m", "skillforge.replay", "record", os.path.join("runs", run), "--suite", suite, "--select", select]
    if checkpoint is not None:
        args += ["--checkpoint", str(checkpoint)]
    if title:
        args += ["--title", title]
    return {"run": run, "args": args, "command": display_command(args), "suite": suite, "select": select,
            "checkpoint": checkpoint, "title": title}


class Handler(SimpleHTTPRequestHandler):
    server_version = "SkillForgeLab/1"
    # Python's mimetypes reads the Windows registry, where .js can be text/plain (Chrome then refuses module
    # scripts); these entries are checked before mimetypes.
    extensions_map = {
        ".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
        ".mjs": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8",
        ".json": "application/json", ".wasm": "application/wasm", ".svg": "image/svg+xml",
        ".png": "image/png", ".ico": "image/x-icon", ".txt": "text/plain; charset=utf-8", "": "application/octet-stream",
    }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=STATIC_DIR, **kwargs)

    # quiet: the pages poll every few seconds; log only errors
    def log_request(self, code="-", size="-"):
        if isinstance(code, HTTPStatus):
            code = code.value
        if str(code).isdigit() and int(code) >= 400:
            super().log_request(code, size)

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def translate_path(self, path):
        """Static files from lab/static, and /viewer/... from pacman_gym/web (same sanitising as http.server)."""
        path = path.split("?", 1)[0].split("#", 1)[0]
        base = self.directory
        if path == "/viewer" or path.startswith("/viewer/"):
            base, path = WEB_DIR, path[len("/viewer"):] or "/"
        trailing = path.rstrip().endswith("/")
        path = posixpath.normpath(urllib.parse.unquote(path))
        out = base
        for word in filter(None, path.split("/")):
            if os.path.dirname(word) or word in (os.curdir, os.pardir) or ":" in word:
                continue
            out = os.path.join(out, word)
        return out + ("/" if trailing else "")

    def do_GET(self):
        if self.path.startswith("/api/"):
            return self._api("GET")
        return super().do_GET()

    def do_HEAD(self):
        if self.path.startswith("/api/"):
            return self.send_error(405)
        return super().do_HEAD()

    def do_POST(self):
        if self.path.startswith("/api/"):
            return self._api("POST")
        self.send_error(405)

    def _json(self, status, obj):
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n > 1_000_000:
            raise ApiError(413, "request too large")
        if not n:
            return {}
        try:
            return json.loads(self.rfile.read(n))
        except json.JSONDecodeError:
            raise ApiError(400, "body must be JSON")

    def _api(self, method):
        url = urllib.parse.urlsplit(self.path)
        parts = [urllib.parse.unquote(p) for p in url.path.split("/")[2:] if p]
        query = urllib.parse.parse_qs(url.query)
        try:
            self._json(200, self._route(method, parts, query))
        except ApiError as e:
            self._json(e.status, {"error": str(e)})
        except Exception as e:
            self._json(500, {"error": f"{type(e).__name__}: {e}"})

    def _route(self, method, parts, query):
        route = (method, parts[0] if parts else "")
        if route == ("GET", "info"):
            return bootstrap_info()
        if route == ("GET", "state"):
            return state()
        if route == ("POST", "validate"):
            plan = build_run(self._body())
            plan.pop("args", None)
            plan["name_queued"] = any(j.name == plan.get("name") and j.status in ("queued", "running") for j in TRAIN.jobs)
            taken = {j.name for j in TRAIN.jobs if j.status in ("queued", "running")}
            s, base, k = plan.get("suggested_name"), plan.get("suggested_name"), 2
            while s and (run_dir_taken(s) or s in taken):
                s, k = f"{base}_{k}", k + 1
            plan["suggested_name"] = s
            return plan
        if route == ("POST", "queue"):
            return add_train(self._body())
        if route == ("POST", "pause"):
            TRAIN.set_paused(self._body().get("paused", True))
            return {"paused": TRAIN.paused}
        if route == ("POST", "clear"):
            TRAIN.clear_finished()
            REPLAY.clear_finished()
            return {"ok": True}
        if parts and parts[0] == "jobs" and len(parts) >= 2:
            job_id = int(parts[1]) if parts[1].isdigit() else -1
            worker = TRAIN if TRAIN.find(job_id) else REPLAY if REPLAY.find(job_id) else None
            if worker is None:
                raise ApiError(404, f"no job {parts[1]}")
            action = parts[2] if len(parts) > 2 else ""
            if method == "GET" and action == "log":
                return {"lines": list(worker.find(job_id).log)}
            if method == "POST" and action == "stop":
                if not worker.stop(job_id):
                    raise ApiError(400, "job is not running")
                return {"ok": True}
            if method == "POST" and action == "remove":
                if not worker.remove(job_id):
                    raise ApiError(400, "a running job cannot be removed; stop it first")
                return {"ok": True}
            if method == "POST" and action in ("up", "down"):
                return {"ok": worker.move(job_id, -1 if action == "up" else 1)}
        if route == ("GET", "live") and len(parts) == 1:
            return {"runs": live_runs()}
        if route == ("GET", "live") and len(parts) == 2:
            return live_snapshot(parts[1])
        if route == ("GET", "runs") and len(parts) == 1:
            return {"runs": [run_info(n) for n in run_names()]}
        if route == ("GET", "compare"):
            names = [n for n in ",".join(query.get("runs", [])).split(",") if n]
            known = set(run_names())
            missing = [n for n in names if n not in known]
            if missing:
                raise ApiError(404, f"unknown runs: {', '.join(missing)}")
            return compare(names)
        if route == ("POST", "replay-plan"):
            return replay_plan(self._body())
        if route == ("POST", "replay"):
            plan = replay_plan(self._body())
            job = Job("replay", plan["run"], plan["args"], plan["command"],
                      info={k: plan[k] for k in ("suite", "select", "checkpoint", "title")})
            return REPLAY.add(job).to_dict()
        raise ApiError(404, f"no API route {method} /api/{'/'.join(parts)}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"port on {HOST} (default {DEFAULT_PORT})")
    a = p.parse_args(argv)
    threading.Thread(target=config_mod.ppo_arguments, daemon=True).start()   # warm the slow SB3 import
    server = ThreadingHTTPServer((HOST, a.port), Handler)
    server.daemon_threads = True
    print(f"SkillForge Lab: http://{HOST}:{a.port}/   (Compare: /compare.html, replay viewer: /viewer/?mode=replay)")
    print(f"repo {ROOT}; runs use {sys.executable}. Ctrl+C stops the server and any running job.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopping")
    finally:
        _stop_children()
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
