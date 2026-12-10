"""SkillForge Lab: a local web UI to launch, queue and compare PPO training runs.

    .\\.venv\\Scripts\\python -m lab.server            # then open http://127.0.0.1:8002/

The Lab is a front end only. It runs the existing commands as subprocesses
    python -m skillforge.train ...            (one at a time, from an in-memory queue)
    python -m skillforge.replay record ...
    python -m skillforge.heatmap ...          (the heatmap of each model, queued when a training run finishes)
    python -m skillforge.run_replays ...      (8 games of each model, queued when a training run finishes)
and reads the files they write under runs/<name>/. It never imports or changes the training, evaluation or
environment code, apart from skillforge.config.load_config, which it calls to validate a run's settings before the
run starts. Standard library only.

Discovery runs and their tools (python -m skillforge.discovery ...) have their own queue (lab/discovery.py); training,
discovery and evaluation are "heavy" jobs, one of which runs at a time unless the server is started with --parallel.

Pages (lab/static/): experiments.html (Experiments: configure, validate, queue, watch, record replays, example experiments),
discovery.html (Discovery: configure and queue discovery runs, follow candidates, knowledge bundles), compare.html (Compare:
evaluation curves, final results, settings diff for local runs and Library experiments), runs.html (Runs: every queued and
running Lab job, a Games tab that plays 8 replays of the model at a chosen point in training, with that model's heatmap
below, and a Training tab: is it learning, is it stuck, training health, checkpoints), library.html (Library: bundled,
local and imported experiments; see lab/library.py), skills.html (Skill libraries) and replay.html (Replay: the replay
viewer inside the Lab, one module shared with the standalone page). /live.html and /heatmaps.html
(earlier pages) redirect to Runs. The standalone page (pacman_gym/web: pathfinding baseline and replays) is the site root /.
The queue lives in server memory and is lost when the server stops; finished runs stay on disk. Subprocess output is
also written to lab/logs/ (git-ignored)."""
import argparse, atexit, collections, csv, itertools, json, os, posixpath, re, subprocess, sys, tempfile, threading, time, tomllib
import urllib.parse
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

LAB_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(LAB_DIR)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from skillforge import config as config_mod          # noqa: E402  (light: stable_baselines3 is imported lazily)
from skillforge import experiment_meta              # noqa: E402
from lab import library as library_mod              # noqa: E402
from lab import skills as skills_mod                # noqa: E402
from lab import discovery as discovery_mod          # noqa: E402
from lab.library import cached, read_json, number, read_history, read_progress, trimmed_summary   # noqa: E402,F401

STATIC_DIR = os.path.join(LAB_DIR, "static")
LOG_DIR = os.path.join(LAB_DIR, "logs")
RUNS_DIR = os.path.join(ROOT, "runs")
WEB_DIR = os.path.join(ROOT, "pacman_gym", "web")
HOST, DEFAULT_PORT = "127.0.0.1", 8002
LIVE_FILE = "live.json"                              # written by skillforge.live during training with --live
HEATMAP_DIR = "heatmaps"                             # runs/<name>/heatmaps/*.json, written by skillforge.heatmap
HEATMAP_FILE_RE = re.compile(r"^[A-Za-z0-9._-]+\.json$")
HEATMAP_MAX_EPISODES = 500
DISPLAY_PYTHON = r".\.venv\Scripts\python" if os.name == "nt" else ".venv/bin/python"

NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")
SELECT_RE = re.compile(r"^(max_pellets|max_score|cleared|index:\d+)$")
CHECKPOINT_RE = re.compile(r"^model_(\d+)_steps\.zip$")
LOG_LINES = 600
# Optional settings shown in the Lab's "Advanced" section: (config key, help text). Values are pre-filled from
# configs/default.toml (or LAB_STARTING_VALUES) and passed as --set only when they differ from configs/default.toml.
ADVANCED = [
    ("env.noop_max", "random 0..N no-op steps after each training reset (0 = fixed start)"),
    ("env.frame_skip", "60 Hz game ticks per agent step (part of the training and evaluation hashes)"),
    ("env.max_episode_steps", "time limit in agent steps (part of the training and evaluation hashes)"),
    ("mask.mode", '"none" = PPO with all 5 actions, "stationary" = MaskablePPO (changes the training hash)'),
    ("normalize.reward", "VecNormalize reward scaling during training: true or false"),
    ("ppo.ent_coef", "entropy bonus; lower values collapsed in research"),
    ("ppo.learning_rate", "Adam learning rate"),
    ("ppo.gamma", "discount factor"),
    ("ppo.gae_lambda", "GAE lambda"),
    ("ppo.n_steps", "rollout steps per env (rollout = n_steps * n_envs)"),
    ("ppo.batch_size", "minibatch size"),
    ("ppo.n_epochs", "optimisation epochs per rollout"),
    ("ppo.clip_range", "PPO clip range"),
    ("ppo.vf_coef", "value loss coefficient"),
    ("ppo.max_grad_norm", "gradient clipping norm"),
    ("policy.net_arch", "hidden layer sizes, e.g. [256, 256]"),
    ("train.n_envs", "parallel training environments"),
    ("train.checkpoint_freq", "save checkpoints/model_<N>_steps.zip every N steps; the Lab starts at 200k (the "
                              "evaluation schedule) so every evaluation has replays on the Runs page; "
                              "configs/default.toml has 500k; does not change training"),
    ("eval.freq", "evaluate every N steps (changes nothing in eval_hash)"),
    ("eval.seed", "evaluation seed (part of eval_hash); the suites are set with extra --set lines"),
]
# Lab runs start from these values instead of configs/default.toml's. A checkpoint at every evaluation means the Live
# page can replay the model at each point on its learning curve (about 17 MB per checkpoint, about a minute of replay
# recording each). The checkpoint frequency is not part of training_hash: the trained model is the same.
LAB_STARTING_VALUES = {"train.checkpoint_freq": 200_000}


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
    if isinstance(v, dict):
        return "{" + ", ".join(f"{k if re.fullmatch(r'[A-Za-z0-9_-]+', k) else json.dumps(k)} = {toml_text(x)}" for k, x in v.items()) + "}"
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


# ---- saved run configurations ------------------------------------------------------------------------------------
# A saved configuration is the Lab form as the training command sees it: objective, budget, seed and the --set lines, in
# configs/experiments/<name>.json (tracked by git, so it can be shared through GitHub). It is not a second config format:
# `command` is the exact `python -m skillforge.train` invocation, and loading it rebuilds the form from those flags.
SAVED_DIR = os.path.join(ROOT, "configs", "experiments")
SAVED_FORMAT = "skillforge-run-config/1"


def saved_configs():
    rows = []
    if os.path.isdir(SAVED_DIR):
        for n in sorted(os.listdir(SAVED_DIR)):
            if not n.endswith(".json"):
                continue
            d = read_json(os.path.join(SAVED_DIR, n))
            if not isinstance(d, dict) or d.get("format") != SAVED_FORMAT:
                continue
            rows.append({"name": n[:-5], "description": d.get("description") or "", "objective": d.get("objective"),
                         "timesteps": d.get("timesteps"), "seed": d.get("seed"), "experiment_type": d.get("experiment_type"),
                         "author": d.get("author"), "created": d.get("created"), "command": d.get("command"),
                         "file": os.path.relpath(os.path.join(SAVED_DIR, n), ROOT).replace(os.sep, "/")})
    return rows


def save_config(body):
    name = str(body.get("name", "")).strip()
    if not NAME_RE.match(name):
        raise ApiError(400, "config name may use letters, digits, '.', '_' and '-' only")
    path = os.path.join(SAVED_DIR, f"{name}.json")
    if os.path.exists(path) and not body.get("overwrite"):
        raise ApiError(409, f"configs/experiments/{name}.json exists; choose another name or confirm replacing it")
    spec = dict(body.get("spec") or {}, name=name)          # the run name is chosen when training; any free name validates
    plan = build_run(spec)
    blocking = [e for e in plan["errors"] if not e.startswith("runs/")]
    if blocking:
        raise ApiError(400, "; ".join(blocking))
    hybrid = plan.get("hybrid")
    args = [a for a in plan["args"] if a != "--live"]
    i = args.index("--name")
    args = args[:i] + args[i + 2:]
    doc = {"format": SAVED_FORMAT, "name": name, "description": str(body.get("description", ""))[:500],
           "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "author": experiment_meta.author(),
           "experiment_type": plan["experiment_type"], "objective": plan["objective"], "timesteps": plan["timesteps"], "seed": plan["seed"],
           "sets": plan["sets"], "manifest_hash": hybrid["manifest"]["manifest_hash"] if hybrid else None,
           "training_hash": plan.get("training_hash"), "command": display_command(args)}
    os.makedirs(SAVED_DIR, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(doc, f, indent=1)
        f.write("\n")
    return {"saved": os.path.relpath(path, ROOT).replace(os.sep, "/"), "config": doc}


def spec_from_sets(objective, timesteps, seed, sets):
    """The training form for an objective, budget, seed and --set lines (the inverse of build_run)."""
    raw = raw_defaults()
    weights = {t: "" for t in config_mod.REWARD_TERMS}
    advanced = {k: toml_text(get_path(raw, k)) for k, _ in ADVANCED}
    keys = {k for k, _ in ADVANCED}
    hybrid, extra = {}, []
    for s in sets:
        key, _, value = s.partition("=")
        prefix = f"reward.presets.{objective}."
        if key.startswith(prefix) and key[len(prefix):] in config_mod.REWARD_TERMS:
            weights[key[len(prefix):]] = value
        elif key in keys:
            advanced[key] = value
        elif key.startswith("hybrid."):
            hybrid[key[len("hybrid."):]] = parse_value(value)[1]
        else:
            extra.append(s)
    preset = get_path(raw, f"reward.presets.{objective}") or {}
    for t in config_mod.REWARD_TERMS:
        if weights[t] == "":
            weights[t] = toml_text(float(preset.get(t, 0.0)))
    hybrid_spec = None
    if hybrid.get("manifest"):
        m = next((x for x in manifest_choices() if x["file"] == hybrid["manifest"]), None)
        if m is None:
            extra += [f"hybrid.{k}={toml_text(v)}" for k, v in hybrid.items()]
        else:
            hybrid_spec = {"manifest": m["id"], "allow_non_production": bool(hybrid.get("allow_non_production"))}
            if advanced.get("mask.mode") == toml_text(get_path(raw, "mask.mode")):
                advanced["mask.mode"] = '"stationary"'
    return {"objective": objective, "timesteps": str(timesteps), "seed": str(seed), "weights": weights, "advanced": advanced,
            "extra_sets": "\n".join(extra), "live": True, "hybrid": hybrid_spec}


def load_saved(name):
    if not NAME_RE.match(name or ""):
        raise ApiError(400, "bad config name")
    d = read_json(os.path.join(SAVED_DIR, f"{name}.json"))
    if not isinstance(d, dict) or d.get("format") != SAVED_FORMAT:
        raise ApiError(404, f"no saved configuration {name!r} in configs/experiments/")
    if d.get("objective") not in config_mod.OBJECTIVES:
        raise ApiError(409, f"configs/experiments/{name}.json names objective {d.get('objective')!r}, which this version does not have")
    spec = spec_from_sets(d["objective"], d.get("timesteps"), d.get("seed"), [str(s) for s in d.get("sets") or []])
    spec["name"] = unique_run_name(default_name(d["objective"], int(d.get("timesteps") or 1), int(d.get("seed") or 0), 0) + f"_{name}")
    return {"spec": spec, "config": d}


def manifest_choices():
    """Skill manifests a hybrid run can load, from the Skills catalogue (the same listing as Library > Skills > Manifests)."""
    rows = skills_mod.Catalogue(runs_dir=RUNS_DIR).manifests()["manifests"]
    base = os.path.relpath(RUNS_DIR, ROOT).replace(os.sep, "/")
    return [{"id": m["id"], "file": f"{base}/{m['file']}", "library": f"{base}/{m['library']}", "production": m["production"] is True,
             "tier": m.get("tier"), "manifest_hash": m["manifest_hash"], "skills": [s["name"] or s["skill_id"] for s in m["skills"]]} for m in rows]


def hybrid_sets(h, sets, errors):
    """The hybrid section of the form -> --set lines (hybrid.manifest, hybrid.library, mask.mode and the explicit opt-in flags).
    None for a standard PPO run. Non-production and experimental manifests need the user's explicit opt-in, exactly as skillforge.train does."""
    if not h.get("manifest"):
        return None
    m = next((x for x in manifest_choices() if x["id"] == h["manifest"]), None)
    if m is None:
        errors.append(f"no skill manifest {h['manifest']!r} in runs/ (Library > Skills > Manifests lists them)")
        return None
    out = [f"hybrid.manifest={json.dumps(m['file'])}", f"hybrid.library={json.dumps(m['library'])}"]
    if not any(s.startswith("mask.mode=") for s in sets):
        out.append('mask.mode="stationary"')                    # hybrid PPO needs the stationary mask (configs/default.toml [hybrid])
    allow = bool(h.get("allow_non_production"))
    if not m["production"]:
        if not allow:
            errors.append("this manifest is not a production manifest (diagnostic, fixture or experimental skills); "
                          "tick 'Allow non-production skills' to train with it. The run's metadata records the flag.")
        else:
            out.append("hybrid.allow_non_production=true")
    if m["tier"] == "experimental" and allow:
        out.append("hybrid.allow_experimental=true")
    return {"manifest": m, "sets": out}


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

    hybrid = hybrid_sets(spec.get("hybrid") or {}, sets, errors)
    sets += hybrid["sets"] if hybrid else []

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
        args.append("--live")                       # live.json for the Runs page; does not change training

    resolved = None
    if not input_errors:
        all_sets = config_mod.cli_sets(sets, objective, timesteps, seed)       # the same mapping skillforge.train applies to its flags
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

    hashes = library_mod.config_hashes(resolved) if resolved else (None, None)
    return {"ok": not errors, "errors": errors, "warnings": warnings, "sets": sets, "args": args,
            "command": display_command(args), "name": name, "suggested_name": suggested,
            "timesteps": timesteps, "objective": objective, "seed": seed,
            "auto_replay": spec.get("auto_replay", True) is not False,
            "experiment_type": "hybrid_ppo" if hybrid else "standard_ppo", "hybrid": hybrid,
            "training_hash": hashes[0], "eval_hash": hashes[1], "_config": resolved,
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


# Training, discovery and evaluation each load every CPU core (and discovery the GPU), and training records its throughput: by default only one
# of these "heavy" jobs runs at a time across their queues, so jobs never slow each other down or distort recorded steps per second.
# `python -m lab.server --parallel` lifts this. Replay recording is light and always runs on its own queue.
START_LOCK = threading.Lock()
EXCLUSIVE_HEAVY = True


def heavy_running(exclude=None):
    """The running heavy job of another queue (read without the queues' locks; statuses only change under START_LOCK or by the owning thread)."""
    for w in WORKERS:
        if w is not exclude and w.heavy:
            j = next((j for j in list(w.jobs) if j.status == "running"), None)
            if j is not None:
                return j
    return None


class Worker:
    """Runs the queued jobs of one kind one at a time, each as a subprocess of this server's Python."""

    def __init__(self, kind, before_start=None, after_finish=None, heavy=False):
        self.kind, self.before_start, self.after_finish, self.heavy = kind, before_start, after_finish, heavy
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
                        with START_LOCK:
                            if not (self.heavy and EXCLUSIVE_HEAVY and heavy_running(exclude=self)):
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
            if self.after_finish:
                try:
                    self.after_finish(job)               # follow-up work; it can never change this job's own result
                except Exception:
                    pass

    def _run(self, job):
        if self.before_start:
            problem = self.before_start(job)
            if problem:
                job.status, job.error, job.finished = "failed", problem, time.time()
                job.log.append(f"[lab] not started: {problem}")
                return
        os.makedirs(LOG_DIR, exist_ok=True)
        job.log_path = os.path.join(LOG_DIR, f"{time.strftime('%Y%m%d-%H%M%S')}_{job.kind}_{job.name}.log")
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8",
                   PYTHON_COLORS="0", NO_COLOR="1")             # plain text in the log (no ANSI colour codes)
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
        if job.kind == "heatmap" and job.status == "done":
            for line in reversed(job.log):
                m = re.match(r"heatmap written (.+?\.json)$", line)
                if m:
                    job.info["file"] = os.path.basename(m.group(1))
                    break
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


def auto_replay_suite(run):
    """The evaluation suite the automatic replay is recorded from: the Lab's usual sto_fixed when the run has it, else det_noop30,
    det_fixed, else the suite with the most games (more games, more chance of a level-completing episode)."""
    cfg = cached(os.path.join(RUNS_DIR, run, "config.json"), read_json) or {}
    suites = [s for s in get_path(cfg, "eval.suites") or [] if isinstance(s, dict) and s.get("name")]
    names = [s["name"] for s in suites]
    for preferred in ("sto_fixed", "det_noop30", "det_fixed"):
        if preferred in names:
            return preferred
    if not suites:
        raise ValueError(f"runs/{run}/config.json has no evaluation suites")
    return max(suites, key=lambda s: s.get("episodes", 0))["name"]


def schedule_auto_replay(job):
    """After a training job finished successfully, queue one replay of its final model on the replay queue, as a job of its own
    (skillforge.replay record --select auto --auto-title: a level-completing episode if the suite has one, else the most pellets).
    Recording is separate from training: whatever happens here or in that job, the training job stays 'done'. Never raises."""
    try:
        if job.kind != "train" or job.status != "done" or job.exit_code != 0 or not job.info.get("auto_replay", True):
            return
        if not os.path.isfile(os.path.join(RUNS_DIR, job.name, "model.zip")):
            job.info["replay_error"] = f"runs/{job.name}/model.zip does not exist, so there is nothing to record"
            return
        suite = auto_replay_suite(job.name)
        args = ["-m", "skillforge.replay", "record", os.path.join("runs", job.name), "--suite", suite, "--select", "auto", "--auto-title"]
        rj = Job("replay", job.name, args, display_command(args),
                 info={"suite": suite, "select": "auto", "checkpoint": None, "title": "(generated from the recorded result)",
                       "auto": True, "train_job": job.id})
        REPLAY.add(rj)
        job.info["replay_job"] = rj.id
    except Exception as e:
        job.info["replay_error"] = f"{type(e).__name__}: {e}"


def check_discovery_start(job):
    """Re-validate a queued discovery job right before it starts (configs/discovery.toml or the input files may have changed)."""
    if job.kind != "discovery":
        return None
    plan = discovery_mod.build(job.info["spec"])
    if not plan["ok"]:
        return "; ".join(plan["errors"])
    if plan["args"] != job.args:
        return "configs/discovery.toml changed since this run was queued; remove it and add it again"
    return None


def record_discovery_dir(job):
    """The run directory the discovery command printed (`records: <dir>`), for the Discovery page and the Runs page's jobs panel."""
    for line in reversed(job.log):
        m = re.match(r"\s*records: (.+)$", line)
        if m:
            job.info["run_dir"] = discovery_mod.rel(os.path.abspath(os.path.join(ROOT, m.group(1).strip())))
            return
        m = re.match(r"written (.+\.json)$", line) or re.match(r"manifest (\S+\.json)", line)
        if m and job.kind in ("evidence", "references", "manifest"):
            job.info["written"] = m.group(1).strip()
            return


def after_train_job(job):
    """Follow-up work when a training job finishes: the automatic replay (schedule_auto_replay), then the Runs page's
    game replays and heatmaps (after_training). Neither can change the training job's own result."""
    schedule_auto_replay(job)
    after_training(job)


TRAIN = Worker("train", before_start=check_train_start, after_finish=after_train_job, heavy=True)
REPLAY = Worker("replay")
EVALUATE = Worker("evaluate", heavy=True)
DISCOVERY = Worker("discovery", before_start=check_discovery_start, after_finish=record_discovery_dir, heavy=True)   # discovery runs and discovery tools
HEATMAP = Worker("heatmap")
GAMES = Worker("games")                                # run replays for the Runs page's Games tab
WORKERS = (TRAIN, REPLAY, EVALUATE, DISCOVERY, HEATMAP, GAMES)
# the queues whose jobs the jobs API (stop, remove, move, log) and "clear finished" address; the Runs page reads GAMES itself
JOB_WORKERS = (TRAIN, REPLAY, EVALUATE, DISCOVERY, HEATMAP)


@atexit.register
def _stop_children():
    for w in WORKERS:
        w.stop_all()


# ---- reading run folders (cached() is lab.library's, shared with the Library and Discovery pages) ------------------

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
        "has_live": os.path.exists(os.path.join(d, LIVE_FILE)),          # trained with --live (the Runs page polls only these)
    }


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


def local_source(name):
    d = os.path.join(RUNS_DIR, name)
    cfg = cached(os.path.join(d, "config.json"), read_json) or {}
    meta = cached(os.path.join(d, "meta.json"), read_json) or {}
    summary = cached(os.path.join(d, "train_summary.json"), read_json)
    hist = cached(os.path.join(d, "eval_history.csv"), read_history) or {"columns": [], "rows": []}
    info = {**run_info(name), "label": name, "source": "local", "replay_only": False}
    try:
        replays = library().get(f"local:{name}")["replays"]
    except library_mod.LibraryError:
        replays = []                                   # a folder in runs/ that is not an experiment (no config.json)
    return {"info": info, "cfg": cfg, "meta": meta, "summary": trimmed_summary(summary), "history": hist, "replays": replays, "folder": d}


def library_source(entry_id):
    e = library().get(entry_id)
    cfg = e["config"] or {}
    hist = e["history"] or {"columns": [], "rows": []}
    summary = e["summary"]
    info = {"name": entry_id, "label": e["name"], "source": e["source"], "status": e["status"], "objective": e["objective"],
            "weights": e["weights"], "timesteps": e["training_budget"], "timesteps_done": e["timesteps_done"], "seed": e["seed"],
            "started": e["provenance"].get("started"), "eval_hash": e["hashes"]["evaluation"] or e["hashes"]["stored_evaluation"],
            "training_hash": e["hashes"]["training"] or e["hashes"]["stored_training"], "suites": e.get("suites") or
            [s["name"] for s in (cfg.get("eval") or {}).get("suites", []) if isinstance(s, dict) and "name" in s],
            "has_model": e["artifacts"]["model"], "checkpoints": e["artifacts"]["checkpoints"], "evaluations": len(hist["rows"]),
            "has_config": e["has_config"], "replay_only": not hist["rows"] and not summary,
            "config_status": {k: e["config_status"][k] for k in ("kind", "verification", "level", "label")}}
    meta = {"eval_hash": info["eval_hash"], "training_hash": info["training_hash"], "git_commit": e["provenance"].get("git_commit")}
    folder = os.path.join(ROOT, *e["folder"].split("/")) if e.get("folder") else None     # bundled examples have no run folder
    return {"info": info, "cfg": cfg, "meta": {k: v for k, v in meta.items() if v}, "summary": summary, "history": hist,
            "replays": e["replays"], "folder": folder, "full_meta": e["_detail"]["meta"] if "_detail" in e else None}


def compare_source(key):
    """A run to compare: a bare name or local:<name> (a folder in runs/), or a Library id (bundled:/imported:)."""
    if key.startswith("local:"):
        key = key[len("local:"):]
    if ":" in key:
        return library_source(key)
    return local_source(key)


def compare(names):
    runs, flat = [], {}
    for name in names:
        src = compare_source(name)
        runs.append({**src["info"], "history": src["history"], "summary": src["summary"], "replays": src["replays"],
                     "metrics": library_mod.run_metrics(src["folder"], src["cfg"], src.get("full_meta") or src["meta"], src["summary"])})
        f = flatten(src["cfg"])
        for k in ("eval_hash", "training_hash", "git_commit"):
            if k in src["meta"]:
                f[f"meta.{k}"] = src["meta"][k]
        flat[name] = f
    keys = sorted(set().union(*flat.values()) if flat else [],
                  key=lambda k: (next((i for i, p in enumerate(DIFF_ORDER) if k.startswith(p)), 99), k))
    diff = []
    for k in keys:
        values = [flat[n].get(k, None) for n in names]
        if any(json.dumps(v, sort_keys=True) != json.dumps(values[0], sort_keys=True) for v in values[1:]):
            diff.append({"key": k, "values": dict(zip(names, values))})
    hashes = {r["name"]: r["eval_hash"] for r in runs}
    known = {h for h in hashes.values() if h}
    return {"runs": runs, "diff": diff, "eval_hashes": hashes,
            "eval_hash_mismatch": len(known) > 1,
            "eval_hash_unknown": [n for n, h in hashes.items() if not h]}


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


PROGRESS_KEYS = {"time/total_timesteps": "timesteps", "time/fps": "fps", "time/time_elapsed": "elapsed",
                 "rollout/ep_rew_mean": "ep_rew_mean",
                 "rollout/ep_len_mean": "ep_len_mean", "train/entropy_loss": "entropy_loss", "train/approx_kl": "approx_kl",
                 "train/clip_fraction": "clip_fraction", "train/explained_variance": "explained_variance",
                 "train/value_loss": "value_loss"}
PROGRESS_POINTS = 400                                # at most this many progress rows are sent (evenly spaced, last kept)


def read_progress_history(path):
    """progress.csv -> every row with a timestep, as {short name: value} (PROGRESS_KEYS), in training order."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = [{short: number(row.get(k)) for k, short in PROGRESS_KEYS.items()}
                for row in csv.DictReader(f) if row.get("time/total_timesteps")]
    return rows


def thinned(rows, limit):
    if len(rows) <= limit:
        return rows
    step = len(rows) / limit
    keep = sorted({int(i * step) for i in range(limit)} | {len(rows) - 1})
    return [rows[i] for i in keep]


def training_detail(name):
    """Everything the Runs page's Training tab shows for a run: its settings, evaluation history, PPO's own
    training statistics over time (progress.csv, thinned) and the training summary once it has finished."""
    if name not in run_names():
        raise ApiError(404, f"unknown run {name!r}")
    d = os.path.join(RUNS_DIR, name)
    cfg = cached(os.path.join(d, "config.json"), read_json) or {}
    hist = cached(os.path.join(d, "eval_history.csv"), read_history) or {"columns": [], "rows": []}
    prog = cached(os.path.join(d, "progress.csv"), read_progress_history) or []
    summary = cached(os.path.join(d, "train_summary.json"), read_json)
    return {"run": run_info(name), "history": hist, "progress": thinned(prog, PROGRESS_POINTS),
            "progress_rows": len(prog), "summary": trimmed_summary(summary),
            "n_envs": get_path(cfg, "train.n_envs"), "ent_coef": get_path(cfg, "ppo.ent_coef"),
            "eval_freq": get_path(cfg, "eval.freq"),
            "suite_episodes": {s["name"]: s.get("episodes") for s in get_path(cfg, "eval.suites") or []},
            "has_live": os.path.exists(os.path.join(d, LIVE_FILE))}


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


def heatmap_files():
    """Every heatmap on disk with what it shows (not its layers), newest first."""
    out = []
    for name in run_names():
        d = os.path.join(RUNS_DIR, name, HEATMAP_DIR)
        if not os.path.isdir(d):
            continue
        for f in os.listdir(d):
            if not HEATMAP_FILE_RE.match(f):
                continue
            h = cached(os.path.join(d, f), read_json)
            if not h or "layers" not in h:
                continue
            s = h.get("summary") or {}
            mean = lambda k: (s.get(k) or {}).get("mean")
            out.append({"run": name, "file": f, "policy": h.get("policy"), "kind": h.get("kind"), "suite": h.get("suite"),
                        "episodes": h.get("episodes"), "timesteps": h.get("timesteps"), "created": h.get("created"),
                        "score": mean("score"), "deaths": mean("deaths"), "completion_rate": s.get("completion_rate")})
    return sorted(out, key=lambda x: x["created"] or "", reverse=True)


def heatmap_file(run, file):
    if run not in run_names():
        raise ApiError(404, f"unknown run {run!r}")
    if not HEATMAP_FILE_RE.match(file):
        raise ApiError(400, "bad heatmap file name")
    h = cached(os.path.join(RUNS_DIR, run, HEATMAP_DIR, file), read_json)
    if h is None:
        raise ApiError(404, f"runs/{run}/{HEATMAP_DIR}/{file} not found")
    return h


def heatmap_plan(body):
    """Validate a heatmap request: run, policy ("final", a checkpoint's steps, "pathfinding" or "random"), suite, episodes."""
    run = str(body.get("run", ""))
    if run not in run_names():
        raise ApiError(400, f"no run {run!r} in runs/")
    info = run_info(run)
    if not info["has_config"]:
        raise ApiError(400, f"runs/{run} has no config.json")
    suite = str(body.get("suite") or "sto_fixed")
    if info["suites"] and suite not in info["suites"]:
        raise ApiError(400, f"run {run} has no suite {suite!r}")
    policy = str(body.get("policy") or "final")
    args = ["-m", "skillforge.heatmap", os.path.join("runs", run), "--suite", suite]
    if policy in ("pathfinding", "random"):
        args += ["--reference", policy]
    elif policy == "final":
        if not info["has_model"]:
            raise ApiError(400, f"runs/{run}/model.zip does not exist (unfinished run); choose a checkpoint")
    elif policy.isdigit() and int(policy) in info["checkpoints"]:
        args += ["--checkpoint", policy]
    else:
        raise ApiError(400, f"policy must be final, a checkpoint of runs/{run}, pathfinding or random")
    episodes = body.get("episodes")
    if episodes not in (None, ""):
        try:
            episodes = int(episodes)
        except (TypeError, ValueError):
            raise ApiError(400, "episodes must be a whole number")
        if not 1 <= episodes <= HEATMAP_MAX_EPISODES:
            raise ApiError(400, f"episodes must be between 1 and {HEATMAP_MAX_EPISODES}")
        args += ["--episodes", str(episodes)]
    else:
        episodes = None
    return {"run": run, "args": args, "command": display_command(args), "suite": suite, "policy": policy, "episodes": episodes}


def heatmaps_state():
    runs = [run_info(n) for n in run_names()]
    return {"runs": [{k: r[k] for k in ("name", "status", "suites", "checkpoints", "has_model")} for r in runs if r["has_config"]],
            "files": heatmap_files(), "jobs": [j.to_dict(tail=8) for j in list(HEATMAP.jobs)]}


# ---- run replays (Runs page, Games tab) ---------------------------------------------------------------------------
# A finished run gets GAME_REPLAYS replays of its final model and of every checkpoint, so the Games tab can show how
# the policy played at different points in training (python -m skillforge.run_replays, written to
# runs/<name>/replays/): queued automatically when a training job of this Lab finishes, or from the Games tab.

GAME_REPLAYS, GAME_SUITE = 8, "sto_fixed"
GAME_PICK = "spread"                                 # 8 games spread from the best to the worst of the suite
GAMES_DIR = "replays"
# <policy>__<suite>__<pick>__ep<i>.json; files without a pick (the first version) hold the first games ("first")
GAME_FILE_RE = re.compile(r"^(final|ckpt\d+)__([A-Za-z0-9]+(?:_[A-Za-z0-9]+)*)__(?:(spread|first)__)?ep(\d+)\.json$")


def game_files(run):
    """The run's game replays: [{file, policy, suite, pick, episode, rank, of, score, steps, deaths, levels_cleared}],
    each set best game first."""
    d = os.path.join(RUNS_DIR, run, GAMES_DIR)
    out = []
    if os.path.isdir(d):
        for f in os.listdir(d):
            m = GAME_FILE_RE.match(f)
            if not m:
                continue
            r = cached(os.path.join(d, f), read_json)
            if not r or "actions" not in r:
                continue
            o, s = r.get("outcome") or {}, r.get("source") or {}
            out.append({"file": f, "policy": m.group(1), "suite": m.group(2), "pick": m.group(3) or "first",
                        "episode": int(m.group(4)), "rank": s.get("rank"), "of": s.get("of"),
                        "score": o.get("score"), "steps": o.get("steps"), "deaths": o.get("deaths"),
                        "levels_cleared": o.get("levels_cleared"), "pellets_per_level": o.get("pellets_per_level")})
    return sorted(out, key=lambda x: (x["policy"] != "final", x["policy"], x["suite"], x["pick"],
                                      x["rank"] if x["rank"] is not None else x["episode"], x["episode"]))


def game_file(run, file):
    if run not in run_names():
        raise ApiError(404, f"unknown run {run!r}")
    if not GAME_FILE_RE.match(file):
        raise ApiError(400, "bad replay file name")
    r = cached(os.path.join(RUNS_DIR, run, GAMES_DIR, file), read_json)
    if r is None:
        raise ApiError(404, f"runs/{run}/{GAMES_DIR}/{file} not found")
    return r


def games_job(run, policy=None):
    """The newest replay job of a run (queued, running or finished), of one training point if given, or None."""
    return next((j for j in reversed(list(GAMES.jobs))
                 if j.name == run and (policy is None or j.info.get("policy", "final") == policy)), None)


def game_points(info):
    """The training points of a run that replays can be recorded at, earliest first: every checkpoint, then the final
    model. A checkpoint saved at the very end of training (the 1M checkpoint of a 1M run) is left out when the
    final model exists: it is the same point."""
    total = info["timesteps"]
    final = info["has_model"]
    pts = [{"policy": f"ckpt{c}", "checkpoint": c, "steps": c} for c in info["checkpoints"]
           if not (final and total and c >= total)]
    if final:
        pts.append({"policy": "final", "checkpoint": None, "steps": info["timesteps_done"] or total})
    return pts


def games_unsupported(run):
    """Why replays cannot be recorded for this run, or None. Hybrid runs (PPO choosing among moves and skills) need
    the skill-discovery work's action wrapper, which skillforge.evaluate and skillforge.replay do not have."""
    cfg = cached(os.path.join(RUNS_DIR, run, "config.json"), read_json) or {}
    if config_mod.is_hybrid(cfg):                    # a standard run's config carries an empty hybrid section
        return ("this is a hybrid run (PPO picks moves and skills), and replay recording only plays runs whose "
                "actions are the 5 moves")
    return None


def point_heatmap(run, policy):
    """The heatmap file of a run's model at one training point on the Games tab's suite (the most games), or None."""
    hs = [f for f in heatmap_files() if f["run"] == run and f["policy"] == policy and f["suite"] == GAME_SUITE]
    return max(hs, key=lambda f: f["episodes"] or 0)["file"] if hs else None


def heatmap_job(run, policy):
    """The newest heatmap job of a run's model at one training point ("final" or "ckpt<N>"), or None."""
    want = "final" if policy == "final" else policy[len("ckpt"):]
    return next((j for j in reversed(list(HEATMAP.jobs))
                 if j.name == run and str(j.info.get("policy")) == want and j.info.get("suite") == GAME_SUITE), None)


def queue_heatmap(run, point):
    """Queue the heatmap of one training point unless it exists or is queued. Returns the job, or None."""
    if point_heatmap(run, point["policy"]):
        return None
    job = heatmap_job(run, point["policy"])
    if job and job.status in ("queued", "running"):
        return job
    plan = heatmap_plan({"run": run, "suite": GAME_SUITE,
                         "policy": "final" if point["checkpoint"] is None else str(point["checkpoint"])})
    return HEATMAP.add(Job("heatmap", run, plan["args"], plan["command"],
                           info={k: plan[k] for k in ("suite", "policy", "episodes")}))


def games_state(run):
    if run not in run_names():
        raise ApiError(404, f"unknown run {run!r}")
    info = run_info(run)
    files = game_files(run)
    points = []
    for p in game_points(info) if info["status"] != "running" else []:
        job, hjob = games_job(run, p["policy"]), heatmap_job(run, p["policy"])
        points.append(dict(p, recorded=sum(1 for f in files if f["policy"] == p["policy"] and f["suite"] == GAME_SUITE
                                          and f["pick"] == GAME_PICK),
                           job=job.to_dict(tail=6) if job else None,
                           heatmap=point_heatmap(run, p["policy"]), heatmap_job=hjob.to_dict(tail=6) if hjob else None))
    return {"run": run, "status": info["status"], "has_model": info["has_model"], "files": files, "points": points,
            "games": GAME_REPLAYS, "suite": GAME_SUITE, "pick": GAME_PICK, "unsupported": games_unsupported(run)}


def queue_games(run, policy="final"):
    """Queue the run's game replays and heatmap at one training point ("final" or "ckpt<N>") unless they exist or are
    already queued. Returns the replay job, or None."""
    info = run_info(run)
    reason = games_unsupported(run)
    if reason:
        raise ApiError(400, f"cannot record replays of {run}: {reason}")
    if info["status"] == "running":
        raise ApiError(400, f"run {run} is still training: replays are made once training has finished")
    if info["suites"] and GAME_SUITE not in info["suites"]:
        raise ApiError(400, f"run {run} has no {GAME_SUITE} suite")
    point = next((p for p in game_points(info) if p["policy"] == policy), None)
    if point is None:
        if policy == "final":
            raise ApiError(400, f"runs/{run}/model.zip does not exist: the run did not finish; choose a checkpoint")
        raise ApiError(400, f"runs/{run} has no checkpoint {policy!r} to record replays of")
    queue_heatmap(run, point)                       # on its own worker, alongside the replays
    if any(f["policy"] == policy and f["suite"] == GAME_SUITE and f["pick"] == GAME_PICK for f in game_files(run)):
        return None
    job = games_job(run, policy)
    if job and job.status in ("queued", "running"):
        return job
    args = ["-m", "skillforge.run_replays", os.path.join("runs", run), "--suite", GAME_SUITE, "--games", str(GAME_REPLAYS),
            "--pick", GAME_PICK]
    if point["checkpoint"] is not None:
        args += ["--checkpoint", str(point["checkpoint"])]
    return GAMES.add(Job("games", run, args, display_command(args),
                         info={"suite": GAME_SUITE, "games": GAME_REPLAYS, "pick": GAME_PICK, "policy": policy, "steps": point["steps"]}))


def queue_all_games(run):
    """Queue replays and heatmaps at every training point that lacks them: the final model first, then the
    checkpoints, latest first (the final model is what the Games tab opens with). Returns the queued replay jobs."""
    pts = game_points(run_info(run))
    order = [p for p in pts if p["policy"] == "final"] + sorted((p for p in pts if p["policy"] != "final"),
                                                                key=lambda p: -p["steps"])
    return [j for j in (queue_games(run, p["policy"]) for p in order) if j is not None]


def after_training(job):
    """A training job of this Lab finished: record its game replays and heatmaps at the final model and every
    checkpoint (failures show on the Games tab, never here)."""
    if job.kind == "train" and job.status == "done":
        try:
            queue_all_games(job.name)
        except ApiError as e:
            job.log.append(f"[lab] game replays not queued: {e}")


# ---- experiment library ----------------------------------------------------------------------------------------

def library():
    """The experiment catalogue over this server's directories (looked up per call, so tests can point them elsewhere)."""
    return library_mod.Library(runs_dir=RUNS_DIR, replay_dir=os.path.join(WEB_DIR, "replays"),
                               running=lambda: {j.name for j in list(TRAIN.jobs) if j.status == "running"})


def with_actions(lib, e):
    return {**e, "actions": lib.model_actions(e)}


def unique_run_name(base):
    taken = {j.name for j in TRAIN.jobs if j.status in ("queued", "running")}
    name, k = base, 2
    while run_dir_taken(name) or name in taken:
        name, k = f"{base}{k}", k + 1
    return name


def form_settings(entry_id, replay_file=None, budget="original"):
    """The Lab training form filled from an experiment's stored configuration. Retraining starts a new model from
    scratch; nothing is queued. budget: 'original' (the experiment's own budget) or 'checkpoint' (the recorded checkpoint
    timestep of the chosen replay, which is a different experiment)."""
    lib = library()
    e = lib.get(entry_id)
    cfg = e["config"]
    if cfg is None:
        raise ApiError(409, "this experiment has no configuration to load")
    unsupported = e["config_status"].get("unsupported_sections") or []
    if unsupported:
        raise ApiError(409, f"this experiment's configuration has sections ({', '.join(unsupported)}) written by a different SkillForge "
                            "version; the training form cannot reproduce it. Its configuration is "
                            "still available to download and inspect.")
    replay = next((r for r in e["replays"] if r["file"] == replay_file), None) if replay_file else None
    if replay_file and replay is None:
        raise ApiError(404, f"experiment {entry_id} has no replay {replay_file!r}")
    options = library_mod.budget_options(e, replay)
    opt = next((o for o in options if o["key"] == budget), None)
    if opt is None:
        raise ApiError(400, f"budget {budget!r} is not available for this experiment (options: {', '.join(o['key'] for o in options) or 'none'})")
    raw = raw_defaults()
    notes = []
    advanced = {}
    for key, _ in ADVANCED:
        v = get_path(cfg, key)
        if v is None:
            v = get_path(raw, key)
            notes.append(f"{key} is not recorded in this configuration; the current default {toml_text(v)} is shown")
        advanced[key] = toml_text(v)
    weights = {t: toml_text(float((cfg["reward"].get("weights") or {}).get(t, 0.0))) for t in config_mod.REWARD_TERMS}
    covered = {k for k, _ in ADVANCED} | {"train.total_timesteps", "train.seed"}
    cfg = config_mod.with_optional_sections(cfg)          # a config saved before mask/hybrid/features existed means their defaults
    current = library_mod.leaves(config_mod.load_config(None, []))
    hybrid_spec = None
    if config_mod.is_hybrid(cfg):
        stored = cfg["hybrid"]
        man_hash = (e.get("hybrid") or {}).get("manifest_hash")
        m = next((x for x in manifest_choices() if x["file"] == stored.get("manifest") or (man_hash and x["manifest_hash"] == man_hash)), None)
        if m is not None:                               # the manifest is on this machine: the form's manifest picker carries it
            hybrid_spec = {"manifest": m["id"], "allow_non_production": bool(stored.get("allow_non_production"))}
            covered |= {f"hybrid.{k}" for k in stored}
        else:
            notes.append(f"The skill manifest {stored.get('manifest')} is not on this machine; its settings are kept as --set lines and the "
                         "run cannot start until the manifest and its library are present.")
    extra = []
    for k, v in library_mod.leaves(cfg).items():
        if k in covered or k.startswith("reward."):
            continue
        if current.get(k, object()) != v:
            extra.append(f"{k}={toml_text(v)}")          # settings the form has no field for, kept exactly as stored
    objective = cfg["reward"]["objective"]
    spec = {"objective": objective, "timesteps": str(opt["timesteps"]), "seed": str(get_path(cfg, "train.seed")), "weights": weights,
            "advanced": advanced, "extra_sets": "\n".join(extra), "live": True, "hybrid": hybrid_spec}
    dn = default_name(objective, opt["timesteps"], get_path(cfg, "train.seed"), get_path(cfg, "env.noop_max") or 0)
    stem, _, seed_part = dn.rpartition("_seed")
    mask = get_path(cfg, "mask.mode") or "none"
    ent = get_path(cfg, "ppo.ent_coef")
    tag = (f"_mask{mask}" if mask != "none" else "") + \
          (f"_ent{str(ent).replace('.', '')}" if ent is not None and ent != get_path(raw, "ppo.ent_coef") else "")
    spec["name"] = unique_run_name(f"{stem}{tag}_seed{seed_part}_retrain")
    plan = build_run(spec)
    resolved = plan.pop("_config", None)
    plan.pop("args", None)
    differences = sorted(k for k in set(library_mod.leaves(resolved or {})) | set(library_mod.leaves(cfg))
                         if (resolved or {}).get("reward") is not None and library_mod.leaves(resolved).get(k) != library_mod.leaves(cfg).get(k)
                         and not k.startswith("reward.presets"))
    expected = [] if budget == "original" else ["train.total_timesteps"]
    unexpected = [k for k in differences if k not in expected]
    if unexpected:
        notes.append("The form cannot reproduce these stored settings exactly: " + ", ".join(unexpected))
    stored = e["hashes"]["training"]
    same_hash = bool(plan.get("training_hash")) and plan.get("training_hash") == stored
    if budget == "checkpoint":
        notes.append(opt["note"])
    elif replay and isinstance(replay.get("checkpoint"), int) and replay["checkpoint"] < (opt["timesteps"] or 0):
        notes.append(f"The replay was recorded from the {fmt_steps_py(replay['checkpoint'])} checkpoint of this {fmt_steps_py(opt['timesteps'])} "
                     f"training run; retraining for the full budget reproduces the experiment's settings, not that checkpoint.")
    notes.append("Retraining starts a new model from scratch with these settings. Resuming a trained model is a different "
                 "operation that needs compatible model files.")
    return {"spec": spec, "plan": plan, "budget": opt, "budget_options": options, "notes": notes,
            "reproduces_settings": same_hash and not unexpected, "training_hash_matches_original": same_hash,
            "original_training_hash": stored, "differences": differences,
            "entry": {"id": e["id"], "name": e["name"], "source": e["source"], "config_status": e["config_status"]},
            "replay": replay}


def fmt_steps_py(n):
    return library_mod.fmt_steps(n)


def evaluate_plan(body):
    run = str(body.get("run", ""))
    if run not in run_names():
        raise ApiError(400, f"no run {run!r} in runs/")
    info = run_info(run)
    checkpoint = body.get("checkpoint")
    if checkpoint in ("", None, "final"):
        checkpoint = None
        if not info["has_model"]:
            raise ApiError(400, f"runs/{run}/model.zip does not exist (unfinished run); choose a checkpoint")
    else:
        checkpoint = int(checkpoint)
        if checkpoint not in info["checkpoints"]:
            raise ApiError(400, f"runs/{run} has no checkpoint at {checkpoint} steps")
    args = ["-m", "skillforge.evaluate", os.path.join("runs", run)]
    if checkpoint is not None:
        args += ["--checkpoint", str(checkpoint)]
    return {"run": run, "args": args, "command": display_command(args), "checkpoint": checkpoint}


class RawResponse:
    """A non-JSON API answer: bytes or an open file, sent with the given type and optional download name."""

    def __init__(self, body, content_type, filename=None, size=None):
        self.body, self.content_type, self.filename, self.size = body, content_type, filename, size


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
        "advanced": [{"key": k, "help": h, "default": toml_text(get_path(raw, k)),
                      "start": toml_text(LAB_STARTING_VALUES.get(k, get_path(raw, k)))} for k, h in ADVANCED],
        "suites": [s["name"] for s in get_path(raw, "eval.suites")],
        "manifests": manifest_choices(), "saved_configs": saved_configs(),
        "display_python": DISPLAY_PYTHON, "root": ROOT,
    }


def replay_of(train_job):
    """The automatic replay of a training job, for the queue: {status, file, error} or None when none was requested."""
    rid, err = train_job.info.get("replay_job"), train_job.info.get("replay_error")
    if rid is None and err is None:
        return None
    if rid is None:
        return {"status": "not_started", "file": None, "error": err}
    rj = REPLAY.find(rid)
    if rj is None:
        return {"status": "dismissed", "file": None, "error": None}
    error = rj.error or (f"recording exited with code {rj.exit_code}" if rj.status == "failed" else None)
    return {"status": rj.status, "file": rj.info.get("replay_file"), "error": error, "job": rj.id}


def state():
    running = TRAIN.running()
    jobs = []
    for j in list(TRAIN.jobs):
        d = j.to_dict(tail=60 if j.status == "running" else 0)
        if j.status == "running":
            d["progress"] = live_progress(j)
        d["replay"] = replay_of(j)
        jobs.append(d)
    return {"train_jobs": jobs, "paused": TRAIN.paused,
            "replay_jobs": [j.to_dict(tail=30) for j in list(REPLAY.jobs)],
            "eval_jobs": [j.to_dict(tail=30) for j in list(EVALUATE.jobs)],
            "discovery_jobs": [discovery_job(j) for j in list(DISCOVERY.jobs)], "discovery_paused": DISCOVERY.paused,
            # the follow-up work main queues when a training run finishes (heatmaps, the Runs page's game replays); additive keys
            "heatmap_jobs": [j.to_dict(tail=8) for j in list(HEATMAP.jobs)],
            "games_jobs": [j.to_dict(tail=8) for j in list(GAMES.jobs)],
            "heavy": heavy_status(),
            "running": running.name if running else None}


def heavy_status():
    """The running heavy job that queued training, discovery and evaluation jobs wait for (None when nothing heavy runs)."""
    j = heavy_running()
    return {"exclusive": EXCLUSIVE_HEAVY, "running": {"id": j.id, "kind": j.kind, "name": j.name} if j else None}


def discovery_job(j):
    """A discovery or evidence job with the progress of the run directory it writes (stage, candidates, failures)."""
    d = j.to_dict(tail=40 if j.status == "running" else 0)
    run_dir = j.info.get("run_dir")
    if run_dir is None and j.kind == "discovery" and j.started:
        found = discovery_mod.newest_run_dir(j.info["library"], j.started)
        run_dir = discovery_mod.rel(found) if found else None
    d["run_dir"] = run_dir
    if run_dir and j.kind == "discovery":
        try:
            d["progress"] = discovery_mod.run_progress(os.path.join(ROOT, *run_dir.split("/")))
        except OSError:
            d["progress"] = None
    return d


def add_discovery(spec):
    plan = discovery_mod.build(spec)
    if not plan["ok"]:
        raise ApiError(400, "; ".join(plan["errors"]))
    if plan["objective_to_write"]:
        discovery_mod.write_objective(plan["objective_to_write"])
    job = Job("discovery", plan["name"], plan["args"], display_command(plan["args"]),
              info={"spec": spec, "mode": plan["mode"], "library": plan["library"], "sets": plan["sets"],
                    "capability_kind": plan["capability_kind"], "config": plan["config"]})
    return DISCOVERY.add(job).to_dict()


def add_tool(spec):
    """Evidence builds, human-reference libraries and manifest snapshots: short discovery-CLI jobs on the discovery queue."""
    plan = discovery_mod.tool_plan(spec)
    if any(j.kind == plan["tool"] and j.info.get("out") == plan["out"] and j.status in ("queued", "running") for j in DISCOVERY.jobs):
        raise ApiError(400, f"{plan['out']} is already being written")
    job = Job(plan["tool"], plan["name"], plan["args"], display_command(plan["args"]),
              info={k: plan[k] for k in ("out", "run", "library") if k in plan})
    return DISCOVERY.add(job).to_dict()


def _discovery_route(method, parts, query, body):
    head = parts[0] if parts else ""
    q = lambda k, default="": (query.get(k) or [default])[0]
    if method == "GET" and head == "options":
        return discovery_mod.options(check_models=q("models", "1") != "0")
    if method == "POST" and head == "validate":
        plan = discovery_mod.build(body())
        plan["command"] = display_command(plan["args"]) if plan.get("args") else None
        plan.pop("args", None)
        return plan
    if method == "POST" and head == "queue":
        return add_discovery(body())
    if method == "POST" and head == "tool-plan":
        plan = discovery_mod.tool_plan(body())
        return {**plan, "command": display_command(plan.pop("args"))}
    if method == "POST" and head == "tool":
        return add_tool(body())
    if method == "GET" and head == "libraries":
        return {"libraries": discovery_mod.libraries(RUNS_DIR)}
    if method == "POST" and head == "pause":
        DISCOVERY.set_paused(body().get("paused", True))
        return {"paused": DISCOVERY.paused}
    if method == "GET" and head == "runs":
        return {"runs": discovery_mod.discovery_runs(RUNS_DIR)}
    if method == "GET" and head == "run":
        return discovery_mod.run_progress(discovery_mod.resolve_run_dir(q("dir"), RUNS_DIR))
    raise ApiError(404, f"no API route {method} /api/discovery/{'/'.join(parts)}")


def add_train(spec):
    plan = build_run(spec)
    if not plan["ok"]:
        raise ApiError(400, "; ".join(plan["errors"]))
    clash = next((j for j in TRAIN.jobs if j.name == plan["name"] and j.status in ("queued", "running")), None)
    if clash:
        raise ApiError(400, f"a run named {plan['name']!r} is already {clash.status}")
    job = Job("train", plan["name"], plan["args"], plan["command"],
              info={"spec": spec, "timesteps": plan["timesteps"], "objective": plan["objective"], "seed": plan["seed"],
                    "sets": plan["sets"], "auto_replay": plan["auto_replay"]})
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
        """The standalone page (pacman_gym/web/index.html) is the site root. Every other path is a Lab file (lab/static) when
        one exists, else a viewer file (pacman_gym/web: viewer.mjs, the engine, replays/ ...); the two folders share no file
        names (lab/static has no index.html). Same sanitising as http.server."""
        path = path.split("?", 1)[0].split("#", 1)[0]
        trailing = path.rstrip().endswith("/")
        if posixpath.normpath(urllib.parse.unquote(path)) in ("/", "/index.html"):
            return self._safe_join(WEB_DIR, path, trailing)
        lab_file = self._safe_join(self.directory, path, trailing)
        return lab_file if os.path.exists(lab_file) else self._safe_join(WEB_DIR, path, trailing)

    @staticmethod
    def _safe_join(base, path, trailing):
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
        page, _, query = self.path.partition("?")
        if page in ("/", "/index.html") and {"load", "config", "record"} & set(urllib.parse.parse_qs(query)):
            # the Experiments page used to be at /: its old links (?load=, ?config=, ?record=) open /experiments.html
            self.send_response(HTTPStatus.FOUND)
            self.send_header("Location", "/experiments.html?" + query)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return None
        if page in ("/live.html", "/heatmaps.html"):
            # the Runs page was called Live, and the Heatmaps page is now part of it: keep old links working
            # (a Heatmaps link ?a=<run>/<file> opens that run)
            if page == "/heatmaps.html":
                a = (urllib.parse.parse_qs(query).get("a") or [""])[0].split("/")[0]
                query = urllib.parse.urlencode({"run": a}) if a else ""
            self.send_response(HTTPStatus.MOVED_PERMANENTLY)
            self.send_header("Location", "/runs.html" + (f"?{query}" if query else ""))
            self.send_header("Content-Length", "0")
            self.end_headers()
            return None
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

    def _send_raw(self, r):
        size = r.size if r.size is not None else len(r.body)
        self.send_response(200)
        self.send_header("Content-Type", r.content_type)
        self.send_header("Content-Length", str(size))
        if r.filename:
            self.send_header("Content-Disposition", f'attachment; filename="{r.filename}"')
        self.end_headers()
        if isinstance(r.body, bytes):
            self.wfile.write(r.body)
        else:
            with r.body as f:
                while chunk := f.read(1 << 20):
                    self.wfile.write(chunk)

    def _raw_body(self, limit):
        n = int(self.headers.get("Content-Length") or 0)
        if n > limit:
            raise ApiError(413, f"upload larger than {limit // 2**20} MiB")
        return self.rfile.read(n) if n else b""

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
            result = self._route(method, parts, query)
            if isinstance(result, RawResponse):
                self._send_raw(result)
            else:
                self._json(200, result)
        except ApiError as e:
            self._json(e.status, {"error": str(e)})
        except library_mod.LibraryError as e:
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
            plan.pop("_config", None)
            plan["name_queued"] = any(j.name == plan.get("name") and j.status in ("queued", "running") for j in TRAIN.jobs)
            taken = {j.name for j in TRAIN.jobs if j.status in ("queued", "running")}
            s, base, k = plan.get("suggested_name"), plan.get("suggested_name"), 2
            while s and (run_dir_taken(s) or s in taken):
                s, k = f"{base}_{k}", k + 1
            plan["suggested_name"] = s
            return plan
        if route == ("POST", "queue"):
            return add_train(self._body())
        if route == ("GET", "configs") and len(parts) == 1:
            return {"configs": saved_configs()}
        if route == ("GET", "configs") and len(parts) == 2:
            return load_saved(parts[1])
        if route == ("POST", "configs") and parts[1:] == ["save"]:
            return save_config(self._body())
        if route == ("POST", "pause"):
            TRAIN.set_paused(self._body().get("paused", True))
            return {"paused": TRAIN.paused}
        if route == ("POST", "clear"):
            for w in JOB_WORKERS:
                w.clear_finished()
            return {"ok": True}
        if parts and parts[0] == "discovery":
            return _discovery_route(method, parts[1:], query, self._body)
        if parts and parts[0] == "jobs" and len(parts) >= 2:
            job_id = int(parts[1]) if parts[1].isdigit() else -1
            worker = next((w for w in JOB_WORKERS if w.find(job_id)), None)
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
        if parts and parts[0] == "library":
            return self._library_route(method, parts[1:], query)
        if parts and parts[0] == "skills":
            return self._skills_route(method, parts[1:], query)
        if route == ("POST", "evaluate"):
            plan = evaluate_plan(self._body())
            job = Job("evaluate", plan["run"], plan["args"], plan["command"], info={"checkpoint": plan["checkpoint"]})
            return EVALUATE.add(job).to_dict()
        if route == ("GET", "live") and len(parts) == 1:
            return {"runs": live_runs()}
        if route == ("GET", "live") and len(parts) == 2:
            return live_snapshot(parts[1])
        if route == ("GET", "runs") and len(parts) == 1:
            return {"runs": [run_info(n) for n in run_names()]}
        if route == ("GET", "training") and len(parts) == 2:
            return training_detail(parts[1])
        if route == ("GET", "compare"):
            names = [n for n in ",".join(query.get("runs", [])).split(",") if n]
            known = set(run_names())
            lib = library()
            ids = {e["id"] for e in lib.entries()}
            names = [n[len("local:"):] if n.startswith("local:") else n for n in names]
            missing = [n for n in names if n not in known and n not in ids]
            if missing:
                raise ApiError(404, f"unknown runs: {', '.join(missing)}")
            return compare(names)
        if route == ("GET", "heatmaps") and len(parts) == 1:
            return heatmaps_state()
        if route == ("GET", "heatmaps") and len(parts) == 3:
            return heatmap_file(parts[1], parts[2])
        if route == ("POST", "heatmap"):
            plan = heatmap_plan(self._body())
            job = Job("heatmap", plan["run"], plan["args"], plan["command"],
                      info={k: plan[k] for k in ("suite", "policy", "episodes")})
            return HEATMAP.add(job).to_dict()
        if route == ("GET", "games") and len(parts) == 2:
            return games_state(parts[1])
        if route == ("GET", "games") and len(parts) == 3:
            return game_file(parts[1], parts[2])
        if route == ("POST", "games"):
            body = self._body()
            run = str(body.get("run", ""))
            if run not in run_names():
                raise ApiError(400, f"no run {run!r} in runs/")
            policy = str(body.get("policy") or "final")
            if policy == "all":
                queue_all_games(run)
            else:
                queue_games(run, policy)
            return games_state(run)
        if route == ("POST", "replay-plan"):
            return replay_plan(self._body())
        if route == ("POST", "replay"):
            plan = replay_plan(self._body())
            job = Job("replay", plan["run"], plan["args"], plan["command"],
                      info={k: plan[k] for k in ("suite", "select", "checkpoint", "title")})
            return REPLAY.add(job).to_dict()
        raise ApiError(404, f"no API route {method} /api/{'/'.join(parts)}")


def _library_route(self, method, parts, query):
    q = lambda k, default="": (query.get(k) or [default])[0]
    lib = library()
    head = parts[0] if parts else ""
    if method == "GET" and not parts:
        entries = [with_actions(lib, e) for e in lib.entries()]
        return {"entries": entries, "environments": {k: {"label": v["label"]} for k, v in library_mod.ENVIRONMENTS.items()},
                "problems": lib.problems, "import_dir": os.path.relpath(lib.import_dir, ROOT).replace(os.sep, "/"),
                "limits": {"max_package_mib": library_mod.MAX_PACKAGE_BYTES // 2**20}}
    if method == "GET" and head == "examples":
        return {"examples": lib.examples(), "problems": lib.problems}
    if method == "GET" and head == "settings":
        return form_settings(q("id"), q("replay") or None, q("budget", "original"))
    if method == "GET" and head == "config":
        name, body = lib.config_download(q("id"))
        return RawResponse(body, "application/json", name)
    if method == "GET" and head == "export":
        e = lib.find(q("id"))
        tmp = tempfile.TemporaryFile()
        lib.export_package(e["id"], tmp, include_models=q("models") == "1", include_evaluations=q("evals") == "1",
                           include_capabilities=q("caps", "1") != "0")
        size = tmp.tell()
        tmp.seek(0)
        stem = re.sub(r"[^A-Za-z0-9._-]+", "_", e["name"])[:60].strip("._-") or "experiment"
        return RawResponse(tmp, "application/zip", f"{stem}.skillforge.zip", size=size)
    if method == "GET" and head == "replay" and len(parts) == 3:
        path = lib.replay_file(f"imported:{parts[1]}", parts[2])
        with open(path, "rb") as f:
            return RawResponse(f.read(), "application/json")
    if method == "POST" and head == "import":
        return lib.import_package(self._raw_body(library_mod.MAX_PACKAGE_BYTES + 1))
    if method == "GET" and len(parts) == 1:
        e = lib.get(head)
        replays = [{**r, "budget_options": library_mod.budget_options(e, r)} for r in e["replays"]]
        return {**e, "replays": replays, "budget_options": library_mod.budget_options(e, None),
                "actions": lib.model_actions(lib.find(head))}
    raise ApiError(404, f"no API route {method} /api/library/{'/'.join(parts)}")


Handler._library_route = _library_route


def _skills_route(self, method, parts, query):
    """The Skills collection of the Library (lab/skills.py): read-only catalogue of discovery artifacts; the only write is importing an inert package."""
    limit = {"import": skills_mod.MAX_PACKAGE, "run-import": skills_mod.MAX_RUN_PACKAGE}.get(parts[0] if parts else "")
    body = self._raw_body(limit + 1) if method == "POST" and limit else None
    out = skills_mod.route(method, parts, query, body=body, runs_dir=RUNS_DIR)
    if isinstance(out, skills_mod.Raw):
        return RawResponse(out.body, out.content_type, out.filename)
    return out


Handler._skills_route = _skills_route


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"port on {HOST} (default {DEFAULT_PORT})")
    p.add_argument("--parallel", action="store_true", help="let training, discovery and evaluation jobs run at the same time")
    a = p.parse_args(argv)
    global EXCLUSIVE_HEAVY
    EXCLUSIVE_HEAVY = not a.parallel
    threading.Thread(target=config_mod.ppo_arguments, daemon=True).start()   # warm the slow SB3 import
    server = ThreadingHTTPServer((HOST, a.port), Handler)
    server.daemon_threads = True
    print(f"SkillForge: http://{HOST}:{a.port}/   (Experiments: /experiments.html, Library: /library.html, Compare: /compare.html, Replay: /replay.html)")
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
