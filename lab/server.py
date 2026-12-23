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

Every page shares a left sidebar, Standard/Expert mode and a status bar (static/shell.js; the bar reads /api/state and the
cheap, cached /api/health). Pages (lab/static/): overview.html (Overview: workspace facts, jobs, recent experiments and
discovery runs, common workflows), evaluation.html (Evaluation: capability evaluation and Hybrid PPO selection analysis; library management and capability set creation are in skills.html),
experiments.html (Experiments: configure, validate, queue, watch, record replays, example experiments),
discovery.html (Discovery: configure and queue discovery runs, follow candidates, knowledge bundles), compare.html (Compare:
evaluation curves, final results, settings diff for local runs and Library experiments), runs.html (Runs: every queued and
running Lab job, and three tabs: Training stats (live progress, latest evaluation, is it learning, is it stuck, training
health, checkpoints), Heatmaps (the heatmap of the model at a chosen point in training) and Training room (8 replays of that model and its deaths)), library.html (Library: bundled,
local and imported experiments; see lab/library.py), skills.html (Skill libraries) and replay.html (Replay: the replay
viewer inside the Lab, one module shared with the standalone page). /live.html and /heatmaps.html
(earlier pages) redirect to Runs. The standalone page (pacman_gym/web: pathfinding baseline and replays) is the site root /.
The queue lives in server memory and is lost when the server stops; finished runs stay on disk. Subprocess output is
also written to lab/logs/ (git-ignored)."""
import argparse, atexit, csv, gzip, hashlib, itertools, json, os, posixpath, re, subprocess, sys, tempfile, threading, time, tomllib
import urllib.parse
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

LAB_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(LAB_DIR)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from skillforge import config as config_mod          # noqa: E402  (light: stable_baselines3 is imported lazily)
from skillforge import experiment_meta              # noqa: E402
from skillforge import lifecycle as lifecycle_mod   # noqa: E402
from skillforge import lineage as lineage_mod       # noqa: E402
from lab import library as library_mod              # noqa: E402
from lab import skills as skills_mod                # noqa: E402
from lab import discovery as discovery_mod          # noqa: E402
from lab import capabilities as capabilities_mod    # noqa: E402
from lab import workspace as workspace_mod          # noqa: E402
from lab import capsets as capsets_mod              # noqa: E402
from lab import console as console_mod              # noqa: E402
from lab import model_class                          # noqa: E402
from lab import public_mode                          # noqa: E402
from lab import public_catalogue                     # noqa: E402
from lab.library import cached, read_json, number, read_history, read_progress, trimmed_summary   # noqa: E402,F401

STATIC_DIR = os.path.join(LAB_DIR, "static")
LOG_DIR = os.path.join(LAB_DIR, "logs")
RUNS_DIR = os.path.join(ROOT, "runs")
WEB_DIR = os.path.join(ROOT, "pacman_gym", "web")
HOST, DEFAULT_PORT = "127.0.0.1", 8002
# Public-only deployment (lab/public_mode.py): SKILLFORGE_PUBLIC=1 or `--public`. Read for every request, so tests can switch it.
PUBLIC_MODE = public_mode.enabled()
PUBLIC_SOURCES = ("reference", "bundled")            # the published Model Library sources the public deployment lists
PUBLIC_PAGE_FILES = {"/": "index.html", "/index.html": "index.html", "/models": "models.html", "/models.html": "models.html",
                     "/discoveries": "discoveries.html", "/discoveries.html": "discoveries.html"}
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


def reference_dir():
    """Bundled reference_runs/ next to RUNS_DIR (so tests that redirect RUNS_DIR stay isolated)."""
    return library_mod.REFERENCE_DIR if os.path.abspath(RUNS_DIR) == os.path.abspath(library_mod.RUNS_DIR) \
        else os.path.join(os.path.dirname(os.path.abspath(RUNS_DIR)), "reference_runs")


def is_reference_run(name):
    """True when `name` resolves to a read-only bundled run under reference_runs/ rather than a local run under runs/."""
    if not name or name[0] in "._":
        return False
    local_dir = os.path.join(RUNS_DIR, name)
    r = TRAIN.running()
    # public mode: a local run of the same name never shadows the published one
    if not PUBLIC_MODE and os.path.isdir(local_dir) and (name == (r.name if r is not None else None)
                                     or os.path.isfile(os.path.join(library_mod.run_folder(RUNS_DIR, name), "config.json"))):
        return False
    ref_root = reference_dir()
    return os.path.isdir(os.path.join(ref_root, name)) and os.path.isfile(os.path.join(library_mod.run_folder(ref_root, name), "config.json"))


def run_path(name, *parts):
    """A file of run `name`: runs/<name>/... (or reference_runs/<name>/... for a bundled reference run), resolving pipeline ppo/."""
    base = reference_dir() if is_reference_run(name) else RUNS_DIR
    return os.path.join(library_mod.run_folder(base, name), *parts)


def run_arg(name):
    """The run folder as the repository-relative path a job command takes: runs/<name> or reference_runs/<name>."""
    if is_reference_run(name):
        return os.path.join("reference_runs", os.path.relpath(run_path(name), reference_dir()))
    return os.path.join("runs", os.path.relpath(run_path(name), RUNS_DIR))


# ---- saved run configurations ------------------------------------------------------------------------------------
# A saved configuration is the Lab form as the training command sees it: objective, budget, seed and the --set lines, in
# configs/experiments/<name>.json (tracked by git, so it can be shared through GitHub). It is not a second config format:
# `command` is the exact `python -m skillforge.train` invocation, and loading it rebuilds the form from those flags.
SAVED_DIR = os.path.join(ROOT, "configs", "experiments")
SAVED_FORMAT = "skillforge-run-config/1"
# hybrid.* options that the form's manifest picker (manifest + allow_non_production; hybrid_sets adds library, mask and allow_experimental) does not
# represent: they are kept as --set lines when a configuration is loaded into the form
PICKER_EXTRA_HYBRID_KEYS = ("availability_only", "skill_obs", "skill_obs_outcomes")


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
                         "policy_variant": d.get("policy_variant") or saved_variant(d), "init_mode": d.get("init_mode"),
                         "author": d.get("author"), "created": d.get("created"), "command": d.get("command"),
                         "file": os.path.relpath(os.path.join(SAVED_DIR, n), ROOT).replace(os.sep, "/")})
    return rows


def saved_variant(doc):
    """The policy variant of a saved configuration written before it recorded one: read from its --set lines (never from its name)."""
    if doc.get("experiment_type") == "standard_ppo":
        return "standard"
    if doc.get("experiment_type") != "hybrid_ppo":
        return None
    sets = [str(s) for s in doc.get("sets") or []]
    if _set_value(sets, "hybrid.availability_only") is True:
        return "skill_aware"
    steps = _set_value(sets, "hybrid.max_option_steps")
    return "hybrid_multi_step" if isinstance(steps, int) and not isinstance(steps, bool) and steps > 1 else "hybrid_single_step"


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
           "experiment_type": plan["experiment_type"], "policy_variant": plan.get("variant"), "init_mode": plan.get("init_mode", "scratch"),
           "objective": plan["objective"], "timesteps": plan["timesteps"], "seed": plan["seed"],
           "sets": plan["sets"], "manifest_hash": hybrid["manifest"]["manifest_hash"] if hybrid else None,
           "training_hash": plan.get("training_hash"), "command": display_command(args)}
    if plan.get("init_mode") == "bc" and isinstance(plan.get("pipeline_config"), dict):
        doc["pipeline_config"] = plan["pipeline_config"]
        demos_dir = str((spec.get("bc_pipeline") or {}).get("demos_dir") or "").strip()
        if demos_dir:
            doc["demos_dir"] = demos_dir
    os.makedirs(SAVED_DIR, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(doc, f, indent=1)
        f.write("\n")
    return {"saved": os.path.relpath(path, ROOT).replace(os.sep, "/"), "config": doc}


def spec_from_sets(objective, timesteps, seed, sets):
    """The training form for an objective, budget, seed and --set lines (the inverse of build_run)."""
    raw = raw_defaults()
    weights = {t: "" for t in config_mod.ALL_REWARD_TERMS}
    advanced = {k: toml_text(get_path(raw, k)) for k, _ in ADVANCED}
    keys = {k for k, _ in ADVANCED}
    hybrid, extra = {}, []
    for s in sets:
        key, _, value = s.partition("=")
        prefix = f"reward.presets.{objective}."
        if key.startswith(prefix) and key[len(prefix):] in config_mod.ALL_REWARD_TERMS:
            weights[key[len(prefix):]] = value
        elif key in keys:
            advanced[key] = value
        elif key.startswith("hybrid."):
            hybrid[key[len("hybrid."):]] = parse_value(value)[1]
        else:
            extra.append(s)
    preset = get_path(raw, f"reward.presets.{objective}") or {}
    for t in config_mod.ALL_REWARD_TERMS:
        if weights[t] == "":
            weights[t] = toml_text(float(preset.get(t, 0.0)))
    hybrid_spec = None
    if hybrid.get("manifest"):
        m = next((x for x in manifest_choices() if x["file"] == hybrid["manifest"]), None)
        if m is None:
            extra += [f"hybrid.{k}={toml_text(v)}" for k, v in hybrid.items()]
        else:
            hybrid_spec = {"manifest": m["id"], "allow_non_production": bool(hybrid.get("allow_non_production"))}
            # options the manifest picker does not carry (skill observations, availability-only) stay as --set lines, so a saved
            # skill-aware or primitive-only configuration loads as itself and not as a plain hybrid run
            extra += [f"hybrid.{k}={toml_text(v)}" for k, v in hybrid.items() if k in PICKER_EXTRA_HYBRID_KEYS and v]
            if isinstance(hybrid.get("max_option_steps"), int) and hybrid["max_option_steps"] > 1:      # multi-step: the option duration field
                extra.append(f"hybrid.max_option_steps={hybrid['max_option_steps']}")
            if advanced.get("mask.mode") == toml_text(get_path(raw, "mask.mode")):
                advanced["mask.mode"] = '"stationary"'
    init_path = _set_value(sets, "train.init_model")
    out = {"objective": objective, "timesteps": str(timesteps), "seed": str(seed), "weights": weights, "advanced": advanced,
           "extra_sets": "\n".join(extra), "live": True, "hybrid": hybrid_spec,
           "init_mode": "existing" if init_path else "scratch"}
    if init_path:
        out["init_model_path"] = str(init_path)
    return out


def spec_from_pipeline_config(pcfg, *, manifest_hash=None, demos_dir=None):
    """Rebuild a Lab Training form spec from a saved BC -> PPO pipeline_config dict."""
    raw = raw_defaults()
    pipe = pcfg.get("pipeline") or {}
    hy = pcfg.get("hybrid") or {}
    ppo = pcfg.get("ppo") or {}
    rw = (pcfg.get("reward") or {}).get("weights") or {}
    objective = pipe.get("objective") or get_path(raw, "reward.objective")
    preset = get_path(raw, f"reward.presets.{objective}") or {}
    weights = {}
    for t in config_mod.ALL_REWARD_TERMS:
        if t in rw:
            weights[t] = toml_text(float(rw[t]))
        elif t in config_mod.REWARD_TERMS:
            weights[t] = toml_text(float(preset.get(t, 0.0)))
        else:
            weights[t] = toml_text(float(preset.get(t, 0.0)))
    advanced = {k: toml_text(get_path(raw, k)) for k, _ in ADVANCED}
    PPO_TO_ADV = {
        "train.n_envs": ppo.get("n_envs"),
        "train.checkpoint_freq": ppo.get("checkpoint_freq"),
        "eval.freq": ppo.get("eval_freq"),
        "eval.seed": ppo.get("eval_seed"),
        "ppo.learning_rate": ppo.get("learning_rate"),
        "ppo.n_steps": ppo.get("n_steps"),
        "ppo.batch_size": ppo.get("batch_size"),
        "ppo.n_epochs": ppo.get("n_epochs"),
        "ppo.gamma": ppo.get("gamma"),
        "ppo.gae_lambda": ppo.get("gae_lambda"),
        "ppo.clip_range": ppo.get("clip_range"),
        "ppo.ent_coef": ppo.get("ent_coef"),
        "ppo.vf_coef": ppo.get("vf_coef"),
        "ppo.max_grad_norm": ppo.get("max_grad_norm"),
        "policy.net_arch": ppo.get("net_arch"),
        "normalize.reward": ppo.get("normalize_reward"),
        "env.noop_max": ppo.get("noop_max"),
        "env.frame_skip": ppo.get("frame_skip"),
        "env.max_episode_steps": ppo.get("max_episode_steps"),
        "env.collision_mode": pipe.get("collision_mode"),
        "mask.mode": pipe.get("mask_mode"),
    }
    for k, v in PPO_TO_ADV.items():
        if v is not None and k in advanced:
            advanced[k] = toml_text(v)
    man_file = hy.get("manifest") or ""
    m = next((x for x in manifest_choices() if x["file"] == man_file or (manifest_hash and x["manifest_hash"] == manifest_hash)), None)
    hybrid_spec = {"manifest": m["id"], "allow_non_production": bool(hy.get("allow_non_production"))} if m else None
    bc_pipe = json.loads(json.dumps(pcfg))
    if demos_dir:
        bc_pipe["demos_dir"] = demos_dir
    extra = []
    if pipe.get("timers"):
        extra.append("pipeline.timers=true")
    if pipe.get("collision_mode") and "env.collision_mode" not in advanced:
        extra.append(f"pipeline.collision_mode={toml_text(pipe['collision_mode'])}")
    spec = {
        "objective": objective,
        "timesteps": str(ppo.get("total_timesteps", 50000)),
        "seed": str(ppo.get("seed", 1)),
        "weights": weights,
        "advanced": advanced,
        "extra_sets": "\n".join(extra),
        "live": True,
        "hybrid": hybrid_spec,
        "variant": "hybrid_single_step",
        "init_mode": "bc",
        "bc_pipeline": bc_pipe,
    }
    if not m and man_file:
        spec["hybrid_unresolved"] = {"manifest": man_file, "manifest_hash": manifest_hash, "present": False, "variant": "hybrid_single_step"}
    return spec


def load_saved(name):
    if not NAME_RE.match(name or ""):
        raise ApiError(400, "bad config name")
    d = read_json(os.path.join(SAVED_DIR, f"{name}.json"))
    if not isinstance(d, dict) or d.get("format") != SAVED_FORMAT:
        raise ApiError(404, f"no saved configuration {name!r} in configs/experiments/")
    if d.get("objective") not in config_mod.OBJECTIVES:
        raise ApiError(409, f"configs/experiments/{name}.json names objective {d.get('objective')!r}, which this version does not have")
    if d.get("init_mode") == "bc" and isinstance(d.get("pipeline_config"), dict):
        spec = spec_from_pipeline_config(d["pipeline_config"], manifest_hash=d.get("manifest_hash"), demos_dir=d.get("demos_dir"))
    else:
        spec = spec_from_sets(d["objective"], d.get("timesteps"), d.get("seed"), [str(s) for s in d.get("sets") or []])
        if d.get("init_mode") in ("scratch", "existing"):
            spec["init_mode"] = d["init_mode"]
    spec["name"] = unique_run_name(default_name(d["objective"], int(d.get("timesteps") or 1), int(d.get("seed") or 0), 0) + f"_{name}")
    return {"spec": spec, "config": d}


def manifest_choices():
    """Skill manifests a hybrid run can load, from the Skills catalogue (the same listing as Library > Skills > Manifests)."""
    rows = skills_mod.Catalogue(runs_dir=RUNS_DIR).manifests()["manifests"]
    names = capsets_mod.display_names(RUNS_DIR)
    base = os.path.relpath(RUNS_DIR, ROOT).replace(os.sep, "/")
    here = lambda m, p: p if m.get("bundled") else f"{base}/{p}"       # bundled sets are already repository-relative (capabilities/...); local ones are relative to runs/
    return [{"id": m["id"], "file": here(m, m["file"]), "library": here(m, m["library"]), "bundled": bool(m.get("bundled")), "production": m["production"] is True,
             "tier": m.get("tier"), "experimental": m.get("tier") == "experimental" or bool(m.get("experimental")), "manifest_hash": m["manifest_hash"], "name": names.get(m["manifest_hash"]), "skills": [s["name"] or s["skill_id"] for s in m["skills"]]} for m in rows]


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
    if m.get("experimental") and allow:              # an experimental manifest, or a mixed one with experimental capabilities (HybridActionSpace.from_manifest)
        out.append("hybrid.allow_experimental=true")
    return {"manifest": m, "sets": out}


def _set_value(sets, key):
    """The last value a --set list gives `key` (parsed), or None."""
    val = None
    for s in sets:
        k, _, v = s.partition("=")
        if k.strip() == key:
            ok, parsed = parse_value(v)
            val = parsed if ok else None
    return val


def apply_variant(variant, hybrid, sets, errors):
    """The explicit PPO policy variant of the form (lab/model_class.py VARIANTS) -> checks on the --set lines. Nothing here trains
    differently: the variants are combinations of the existing hybrid.* settings. Skill-aware PPO is hybrid.availability_only: the
    capabilities are observed (the existing observation system), the action space stays the five primitives, and no option duration applies.
    Returns the variant id, or None when the form did not name one (older callers)."""
    if variant in (None, ""):
        return None
    if variant not in model_class.VARIANT_IDS:
        errors.append(f"policy variant must be one of {', '.join(model_class.VARIANT_IDS)}")
        return None
    label = model_class.variant_label(variant)
    if variant == "standard":
        if hybrid:
            errors.append(f"{label} uses no capability set; remove the capability set or choose a hybrid or skill-aware variant")
        return variant
    if not hybrid:
        line = _set_value(sets, "hybrid.manifest")              # a loaded configuration can carry its manifest as a --set line instead
        if isinstance(line, str) and line:
            full = line if os.path.isabs(line) else os.path.join(ROOT, line)
            if not os.path.isfile(full) and not os.path.isfile(line):
                errors.append(f"{label} needs a capability set: the capability manifest {line} (the hybrid.manifest --set line) is not on "
                              "this machine; add it and its library under runs/, or choose a capability set under Policy and capabilities")
            return variant                                         # the --set lines make it a hybrid run; the classification check follows
        if not any("no skill manifest" in e for e in errors):
            errors.append(f"{label} needs a capability set (a frozen manifest): choose one under Policy and capabilities")
        return variant
    if not hybrid["manifest"].get("skills"):
        errors.append(f"{label} needs a capability set with at least one capability; {hybrid['manifest'].get('id')} has none")
    steps, avail = _set_value(sets, "hybrid.max_option_steps"), _set_value(sets, "hybrid.availability_only")
    avail_values = [parse_value(s.partition("=")[2])[1] for s in sets if s.partition("=")[0].strip() == "hybrid.availability_only"]
    if variant == "skill_aware":
        if steps not in (None, 1):
            errors.append("Skill-aware PPO never executes capabilities, so an option duration (hybrid.max_option_steps) does not apply; remove it")
        if False in avail_values:                      # a typed "=false" line contradicts the variant, even if a later line turns it back on
            errors.append("Skill-aware PPO is hybrid.availability_only = true; the --set lines turn it off")
        elif avail is not True:
            sets.append("hybrid.availability_only=true")
    else:
        if avail:
            errors.append(f"{label} selects capabilities; hybrid.availability_only = true would make it Skill-aware PPO")
        if variant == "hybrid_single_step" and steps not in (None, 1):
            errors.append("Single-step Hybrid PPO runs one primitive step per selection; hybrid.max_option_steps must be 1 (use Multi-step Hybrid PPO for more)")
        if variant == "hybrid_multi_step" and not (isinstance(steps, int) and not isinstance(steps, bool) and steps >= 2):
            errors.append("Multi-step Hybrid PPO needs an option duration: hybrid.max_option_steps of 2 or more (up to 200)")
    return variant


INIT_KINDS = {"behaviour_cloning": ("behaviour_cloning", "behaviour-cloned weights"),
              "action_expansion_bc": ("behaviour_cloning", "behaviour-cloned action-expansion weights"),
              "action_expansion": ("action_expansion", "action-expansion warm-start weights"),
              "ppo": ("ppo", "existing PPO weights")}
_INIT_CACHE = {}


def init_model_info(path):
    """What a configured train.init_model is, for the training form: its path, and (from the artifact's own verified metadata, via
    skillforge.lineage) whether it holds behaviour-cloned or PPO-trained weights, the run it came from and the PPO steps it carries.
    None without train.init_model. Read only; the result is cached per file (path, size, mtime) because validation runs on every edit."""
    if not path:
        return None
    full = path if os.path.isabs(path) else os.path.join(ROOT, path)
    if not os.path.exists(full):
        full = os.path.abspath(path)                    # relative to the working directory, as skillforge.train resolves it
    try:
        st = os.stat(full)
        key = (os.path.normcase(os.path.abspath(full)), st.st_size, st.st_mtime_ns)
    except OSError:
        return {"path": path, "exists": False, "verified": False, "kind": None,
                "label": "existing weights (file not found on this machine)", "reasons": [f"init_model file not found: {path}"]}
    if key in _INIT_CACHE:
        return dict(_INIT_CACHE[key], path=path)
    stages, parent, reasons = lineage_mod.for_init_model(path)
    leaf = stages[-1] if stages else {}
    verified = bool(parent and parent.get("init_model_verified")) and not reasons
    kind, label = INIT_KINDS.get(leaf.get("kind"), (None, "existing weights"))
    ppo = [s for s in stages if s.get("ppo_steps") is not None]
    out = {"path": path, "exists": True, "verified": verified, "kind": kind if verified else None,
           "label": label if verified else "existing weights (origin not verified)",
           "sha256": (parent or {}).get("init_model_sha256"), "source_run": (parent or {}).get("source_run") or (parent or {}).get("via_artifact"),
           "source_checkpoint": (parent or {}).get("source_checkpoint"),
           "ppo_steps": sum(int(s["ppo_steps"]) for s in ppo) if verified and len(ppo) == len(stages) else None,
           "bc_samples": leaf.get("bc_samples") if verified and kind == "behaviour_cloning" else None,
           "reasons": list(reasons)}
    _INIT_CACHE[key] = out
    return dict(out)


PIPELINE_STAGE_LABELS = {
    "validation": "Validation",
    "demos": "Demonstration collection",
    "bc": "Behaviour cloning",
    "ppo": "PPO training",
    "evaluation": "Evaluation",
    "complete": "Complete",
}


def available_init_models():
    """Existing trained model.zip files under runs/ and reference_runs/ for the 'Initialize from existing model weights' picker."""
    out = []
    for n in run_names():
        d = run_path(n)
        mp = os.path.join(d, "model.zip")
        if not os.path.isfile(mp):
            continue
        ref = is_reference_run(n)
        rel = os.path.relpath(mp, ROOT).replace(os.sep, "/") if os.path.abspath(mp).startswith(ROOT) else mp
        cfg = cached(os.path.join(d, "config.json"), read_json) or {}
        cls = model_class.classify(cfg, None)
        out.append({"name": n, "source": "reference" if ref else "local", "path": rel,
                    "policy": (cls or {}).get("label") or "PPO", "collision_mode": config_mod.collision_mode(cfg)})
    return out


def _pipeline_defaults():
    from skillforge import hybrid_pipeline as hp
    return hp.load_pipeline_config()


def build_pipeline_run(spec):
    """Validate and build a `python -m skillforge.hybrid_pipeline` command when Model initialization = Behaviour cloning."""
    from skillforge import hybrid_pipeline as hp
    errors, warnings = [], []
    base_pcfg = _pipeline_defaults()
    pcfg = json.loads(json.dumps(base_pcfg))

    variant = str(spec.get("variant") or "")
    if variant and variant != "hybrid_single_step":
        errors.append("Behaviour cloning pipeline only supports Single-step Hybrid PPO with a capability set (not Standard, Skill-aware, or Multi-step PPO)")

    objective = str(spec.get("objective", "") or pcfg["pipeline"]["objective"])
    if objective not in config_mod.OBJECTIVES:
        errors.append(f"objective must be one of {', '.join(config_mod.OBJECTIVES)}")
    else:
        pcfg["pipeline"]["objective"] = objective

    # Core and optional/advanced reward weight overrides (only values differing from the objective preset are recorded)
    raw = raw_defaults()
    preset = get_path(raw, f"reward.presets.{objective}") or {}
    weights_in = spec.get("weights") or {}
    rw_overrides = {}
    for term in config_mod.ALL_REWARD_TERMS:
        text = weights_in.get(term, "")
        if str(text).strip() == "":
            continue
        ok, v = parse_value(text)
        if not ok or isinstance(v, bool) or not isinstance(v, (int, float)):
            errors.append(f"reward weight {term!r} must be a number, got {text!r}")
            continue
        if not same_value(v, preset.get(term, 0.0)):
            rw_overrides[term] = float(v)
    pcfg["reward"] = {"weights": rw_overrides}

    def parse_num(raw_val, label, typ, lo=None, hi=None):
        if raw_val is None or str(raw_val).strip() == "":
            return None
        ok, v = parse_value(raw_val)
        if not ok or isinstance(v, bool) or (typ is int and not isinstance(v, int)) or (typ is float and not isinstance(v, (int, float))):
            errors.append(f"{label} must be a {'whole number' if typ is int else 'number'}, got {raw_val!r}")
            return None
        v = typ(v)
        if lo is not None and v < lo:
            errors.append(f"{label} must be >= {lo}")
            return None
        if hi is not None and v > hi:
            errors.append(f"{label} must be <= {hi}")
            return None
        return v

    timesteps = parse_num(spec.get("timesteps"), "PPO timesteps", int, 1)
    seed = parse_num(spec.get("seed"), "seed", int, 0)
    if timesteps is not None:
        pcfg["ppo"]["total_timesteps"] = timesteps
    if seed is not None:
        pcfg["ppo"]["seed"] = seed

    # Capability manifest (from the shared Hybrid picker)
    hy_spec = spec.get("hybrid") or {}
    hybrid_info = hybrid_sets(hy_spec, [], errors) if hy_spec.get("manifest") else None
    if not hybrid_info:
        errors.append("Behaviour cloning requires a capability set (select a manifest under Policy and capabilities)")
    else:
        man_file = hybrid_info["manifest"]["file"]
        pcfg["hybrid"]["manifest"] = man_file
        # For manifests inside <lib>/manifests/<file>.json, pass the library directory; for mixed manifests, parent dir is fine
        man_lib = hybrid_info["manifest"].get("library") or ""
        pcfg["hybrid"]["library"] = man_lib if man_lib.startswith("capabilities/") else (f"runs/{man_lib}" if man_lib and not man_lib.startswith("runs/") else man_lib)
        pcfg["hybrid"]["allow_non_production"] = bool(hy_spec.get("allow_non_production"))
        pcfg["hybrid"]["allow_experimental"] = bool(hybrid_info["manifest"].get("tier") in ("experimental", "mixed") and bool(hy_spec.get("allow_non_production")))

    # Map shared Advanced form fields (PPO / env / eval / normalize) onto pcfg
    adv = spec.get("advanced") or {}
    ADV_TO_PPO = {
        "train.n_envs": ("ppo", "n_envs", int, 1, None),
        "train.checkpoint_freq": ("ppo", "checkpoint_freq", int, 1, None),
        "eval.freq": ("ppo", "eval_freq", int, 1, None),
        "eval.seed": ("ppo", "eval_seed", int, 0, None),
        "ppo.learning_rate": ("ppo", "learning_rate", float, 1e-8, None),
        "ppo.n_steps": ("ppo", "n_steps", int, 1, None),
        "ppo.batch_size": ("ppo", "batch_size", int, 1, None),
        "ppo.n_epochs": ("ppo", "n_epochs", int, 1, None),
        "ppo.gamma": ("ppo", "gamma", float, 0.0, 1.0),
        "ppo.gae_lambda": ("ppo", "gae_lambda", float, 0.0, 1.0),
        "ppo.clip_range": ("ppo", "clip_range", float, 1e-4, 1.0),
        "ppo.ent_coef": ("ppo", "ent_coef", float, 0.0, None),
        "ppo.vf_coef": ("ppo", "vf_coef", float, 0.0, None),
        "ppo.max_grad_norm": ("ppo", "max_grad_norm", float, 1e-4, None),
        "env.noop_max": ("ppo", "noop_max", int, 0, None),
        "env.frame_skip": ("ppo", "frame_skip", int, 1, None),
        "env.max_episode_steps": ("ppo", "max_episode_steps", int, 1, None),
    }
    for key, (sec, sub, typ, lo, hi) in ADV_TO_PPO.items():
        if key in adv and str(adv[key]).strip() != "":
            v = parse_num(adv[key], key, typ, lo, hi)
            if v is not None:
                pcfg[sec][sub] = v
    if "env.collision_mode" in adv and str(adv["env.collision_mode"]).strip() != "":
        ok, v = parse_value(adv["env.collision_mode"])
        if ok and v in config_mod.COLLISION_MODES:
            pcfg["pipeline"]["collision_mode"] = v
        else:
            errors.append(f"env.collision_mode must be one of {', '.join(config_mod.COLLISION_MODES)}")
    if "normalize.reward" in adv and str(adv["normalize.reward"]).strip() != "":
        ok, v = parse_value(adv["normalize.reward"])
        if ok and isinstance(v, bool):
            pcfg["ppo"]["normalize_reward"] = v
    if "policy.net_arch" in adv and str(adv["policy.net_arch"]).strip() != "":
        ok, v = parse_value(adv["policy.net_arch"])
        if ok and isinstance(v, list) and v and all(isinstance(x, int) and x > 0 for x in v):
            pcfg["ppo"]["net_arch"] = v

    # Behaviour cloning & demonstration settings (spec["bc_pipeline"])
    bc_in = spec.get("bc_pipeline") or {}
    d_in = bc_in.get("demos") or {}
    cur_in = d_in.get("curriculum") or {}
    pl_in = d_in.get("planner") or {}
    te_in = d_in.get("teacher") or {}
    b_in = bc_in.get("bc") or {}

    for k, typ, lo, hi in (("pairs", int, 16, None), ("segment", int, 1, None), ("explore", float, 0.0, 1.0),
                           ("fresh_share", float, 0.0, 1.0), ("noop_max", int, 0, None), ("seed", int, 0, None),
                           ("validation_mod", int, 2, None), ("validation_rem", int, 0, None)):
        if k in d_in and str(d_in[k]).strip() != "":
            v = parse_num(d_in[k], f"demos.{k}", typ, lo, hi)
            if v is not None:
                pcfg["demos"][k] = v
    if d_in.get("rollout_policy"):
        rp = str(d_in["rollout_policy"]).strip()
        if rp in ("alternating", "priority", "planner"):
            pcfg["demos"]["rollout_policy"] = rp
        else:
            errors.append("demos.rollout_policy must be alternating, priority, or planner")
    if "enabled" in cur_in:
        pcfg["demos"]["curriculum"]["enabled"] = bool(cur_in["enabled"])
    for k, typ, lo, hi in (("probability", float, 0.0, 1.0), ("weight_later", int, 0, None), ("weight_danger", int, 0, None)):
        if k in cur_in and str(cur_in[k]).strip() != "":
            v = parse_num(cur_in[k], f"demos.curriculum.{k}", typ, lo, hi)
            if v is not None:
                pcfg["demos"]["curriculum"][k] = v
    for k, typ, lo, hi in (("depth", int, 1, 5), ("horizon", int, 4, 512)):
        if k in pl_in and str(pl_in[k]).strip() != "":
            v = parse_num(pl_in[k], f"demos.planner.{k}", typ, lo, hi)
            if v is not None:
                pcfg["demos"]["planner"][k] = v
    if pl_in.get("aggregation"):
        pcfg["demos"]["planner"]["aggregation"] = str(pl_in["aggregation"]).strip()
    if te_in.get("strategy"):
        st = str(te_in["strategy"]).strip()
        if st in ("priority", "planner"):
            pcfg["demos"]["teacher"]["strategy"] = st
        else:
            errors.append("demos.teacher.strategy must be priority or planner")
    if "priority" in te_in:
        raw_p = te_in["priority"]
        if isinstance(raw_p, list):
            pcfg["demos"]["teacher"]["priority"] = [str(x).strip() for x in raw_p if str(x).strip()]
        else:
            tok = str(raw_p or "").strip()
            if not tok:
                pcfg["demos"]["teacher"]["priority"] = []
            elif tok in ("manifest_order", "reverse_manifest_order"):
                pcfg["demos"]["teacher"]["priority"] = tok
            else:
                pcfg["demos"]["teacher"]["priority"] = [s.strip() for s in tok.split(",") if s.strip()]
    for k, typ, lo, hi in (("epochs", int, 1, None), ("batch_size", int, 1, None), ("lr", float, 1e-8, None),
                           ("aux_prim_coef", float, 0.0, None), ("label_smooth", float, 0.0, 0.99),
                           ("vf_coef", float, 0.0, None), ("max_grad_norm", float, 1e-4, None),
                           ("gamma", float, 0.0, 1.0), ("seed", int, 0, None)):
        if k in b_in and str(b_in[k]).strip() != "":
            v = parse_num(b_in[k], f"bc.{k}", typ, lo, hi)
            if v is not None:
                pcfg["bc"][k] = v
    if "net_arch" in b_in and str(b_in["net_arch"]).strip() != "":
        if isinstance(b_in["net_arch"], list):
            pcfg["bc"]["net_arch"] = [int(x) for x in b_in["net_arch"]]
        else:
            ok, v = parse_value(b_in["net_arch"])
            if ok and isinstance(v, list) and v and all(isinstance(x, int) and x > 0 for x in v):
                pcfg["bc"]["net_arch"] = v
            else:
                errors.append("bc.net_arch must be a list of positive integers, e.g. [256, 256]")
    if "eval_episodes" in (bc_in.get("ppo") or {}) and str(bc_in["ppo"]["eval_episodes"]).strip() != "":
        v = parse_num(bc_in["ppo"]["eval_episodes"], "ppo.eval_episodes", int, 1, None)
        if v is not None:
            pcfg["ppo"]["eval_episodes"] = v

    demos_dir = str(bc_in.get("demos_dir") or "").strip() or None

    # Extra --set lines (applied directly to pipeline config)
    extra_sets = []
    for line in str(spec.get("extra_sets", "")).splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("--set"):
            line = line[5:].strip().lstrip("=").strip()
        if "=" not in line:
            errors.append(f"extra --set line {line!r} must look like section.key=value")
            continue
        if line.startswith("env.collision_mode="):
            ok, v = parse_value(line.split("=", 1)[1])
            if ok and v in config_mod.COLLISION_MODES:
                pcfg["pipeline"]["collision_mode"] = v
            else:
                errors.append(f"env.collision_mode must be one of {', '.join(config_mod.COLLISION_MODES)}")
            continue
        if line.startswith("reward.weights."):
            k_part, _, v_part = line.partition("=")
            term = k_part[len("reward.weights."):].strip()
            ok, v = parse_value(v_part)
            if term not in config_mod.ALL_REWARD_TERMS:
                errors.append(f"unknown reward weight {term!r}")
            elif not ok or isinstance(v, bool) or not isinstance(v, (int, float)):
                errors.append(f"reward weight {term!r} must be a number, got {v_part!r}")
            else:
                pcfg["reward"]["weights"][term] = float(v)
            continue
        extra_sets.append(line)
    if extra_sets and not errors:
        try:
            config_mod.apply_sets(pcfg, extra_sets)
        except config_mod.ConfigError as e:
            errors.append(f"ConfigError: {e}")

    name = str(spec.get("name", "")).strip()
    suggested = hp.default_run_name(pcfg)
    if not name:
        errors.append("run name is required")
    elif not NAME_RE.match(name):
        errors.append("run name may use letters, digits, '.', '_' and '-' only (no spaces or slashes)")
    elif run_dir_taken(name):
        errors.append(f"runs/{name} already exists and training never overwrites a run; choose another name")

    # Build clean CLI command invoking skillforge.hybrid_pipeline (only overriding values that differ from the reference preset)
    args = ["-m", "skillforge.hybrid_pipeline", "--config", "configs/hybrid_bc_ppo_strict_v2.toml", "--name", name]
    if demos_dir:
        args += ["--demos-dir", demos_dir]
    if spec.get("live", True) is not False:
        args.append("--live")
    diff_sets = []
    def collect_diffs(cur, base, prefix=""):
        for k, v in cur.items():
            full = f"{prefix}{k}"
            if isinstance(v, dict) and isinstance(base.get(k), dict):
                collect_diffs(v, base[k], full + ".")
            elif not same_value(v, base.get(k)):
                diff_sets.append(f"{full}={toml_text(v)}")
    collect_diffs(pcfg, base_pcfg)
    for s in diff_sets:
        args += ["--set", s]

    validated = None
    resolved_env = None
    if not errors:
        try:
            out_abs = os.path.join(RUNS_DIR, name)
            validated = hp.validate_dependencies(pcfg, out_abs, demos_dir=demos_dir, root=ROOT)
            resolved_env = hp.build_env_config(pcfg, curriculum=False, for_ppo=True, root=ROOT)
        except hp.PipelineStageError as exc:
            errors.append(str(exc))
        except Exception as exc:
            errors.append(f"{type(exc).__name__}: {exc}")

    classification = model_class.classify(resolved_env, None) if resolved_env else None
    effective = {k: toml_text(get_path(resolved_env, k)) for k, _ in ADVANCED if resolved_env and get_path(resolved_env, k) is not None}
    return {
        "ok": not errors, "errors": errors, "warnings": warnings, "sets": diff_sets, "args": args, "effective": effective,
        "command": display_command(args), "name": name, "suggested_name": suggested,
        "timesteps": pcfg["ppo"]["total_timesteps"], "objective": pcfg["pipeline"]["objective"], "seed": pcfg["ppo"]["seed"],
        "auto_replay": spec.get("auto_replay", True) is not False,
        "experiment_type": "hybrid_ppo", "hybrid": hybrid_info,
        "variant": "hybrid_single_step", "classification": classification,
        "training_hash": None, "eval_hash": library_mod.config_hashes(resolved_env)[1] if resolved_env else None,
        "_config": resolved_env, "init_mode": "bc", "init_model": None,
        "pipeline_config": pcfg,
        "pipeline_demos": int(pcfg["demos"]["pairs"]),
        "pipeline_bc_epochs": int(pcfg["bc"]["epochs"]),
        "pipeline_preview": {
            "collision_mode": pcfg["pipeline"]["collision_mode"],
            "demos_pairs": int(pcfg["demos"]["pairs"]),
            "bc_epochs": int(pcfg["bc"]["epochs"]),
            "ppo_timesteps": int(pcfg["ppo"]["total_timesteps"]),
            "teacher_labels": validated["priority_labels"] if validated else [],
            "manifest_hash": validated["manifest_hash"] if validated else None,
            "n_capabilities": validated["n_capabilities"] if validated else None,
        },
        "resolved": {"reward": resolved_env["reward"], "train": resolved_env["train"], "env": resolved_env["env"]} if resolved_env else None,
    }


def build_run(spec):
    """Turn the Lab form into the training command. Returns a dict with ok/errors/warnings, the --set list, the
    argument list for `python`, the display command, and the resolved config if it validated."""
    if str(spec.get("init_mode") or "") == "bc":
        return build_pipeline_run(spec)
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
    for term in config_mod.ALL_REWARD_TERMS:                 # core terms and the optional ones of the Advanced reward configuration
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

    if str(spec.get("init_mode") or "") == "existing":
        imp = str(spec.get("init_model_path") or "").strip()
        if not imp:
            errors.append("existing model weights path is required when 'Initialize from existing model weights' is selected")
        elif not any(s.startswith("train.init_model=") for s in sets):
            sets.append(f"train.init_model={toml_text(imp)}")

    hybrid = hybrid_sets(spec.get("hybrid") or {}, sets, errors)
    sets += hybrid["sets"] if hybrid else []
    variant = apply_variant(spec.get("variant"), hybrid, sets, errors)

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

    classification = model_class.classify(resolved, None) if resolved else None
    if classification and variant and classification["variant"] != variant:       # the settings do not make the variant that was asked for
        errors.append(f"these settings make a {classification['label']} run, not the selected {model_class.variant_label(variant)}")
    hashes = library_mod.config_hashes(resolved) if resolved else (None, None)
    # what each form setting resolves to (after the hybrid additions such as mask.mode = "stationary"), so the form can show what will run
    effective = {k: toml_text(get_path(resolved, k)) for k, _ in ADVANCED if resolved and get_path(resolved, k) is not None}
    if resolved:
        effective.update({f"hybrid.{k}": toml_text(bool(resolved["hybrid"].get(k))) for k in ("allow_non_production",) + PICKER_EXTRA_HYBRID_KEYS})
    return {"ok": not errors, "errors": errors, "warnings": warnings, "sets": sets, "args": args, "effective": effective,
            "command": display_command(args), "name": name, "suggested_name": suggested,
            "timesteps": timesteps, "objective": objective, "seed": seed,
            "auto_replay": spec.get("auto_replay", True) is not False,
            "experiment_type": "hybrid_ppo" if hybrid else "standard_ppo", "hybrid": hybrid,
            "variant": classification["variant"] if classification else variant, "classification": classification,
            "training_hash": hashes[0], "eval_hash": hashes[1], "_config": resolved,
            "init_mode": "existing" if (resolved and get_path(resolved, "train.init_model")) else str(spec.get("init_mode") or "scratch"),
            "init_model": init_model_info(get_path(resolved, "train.init_model")) if resolved else None,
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
        self.log = console_mod.LineLog(LOG_LINES)       # a deque that also counts lines (the console reads the lines after a position)
        self.log_path = None
        self.proc = None
        self.stop_requested = False
        self._launching = False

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


def _mark_job_lifecycle(job, status, error=None):
    """Best-effort lifecycle transition on disk when a Lab-managed training job is stopped or orphaned."""
    if not job or job.kind != "train" or not job.name:
        return
    top_dir = os.path.join(RUNS_DIR, job.name)
    for d in (top_dir, os.path.join(top_dir, "ppo")):
        if os.path.isdir(d):
            lifecycle_mod.mark_terminal_if_running(d, status, error=error)


def _pid_alive(pid):
    """Best-effort check that an OS process id still exists."""
    if not pid:
        return False
    if os.name == "nt":
        try:
            import ctypes
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            STILL_ACTIVE = 259
            h = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
            if not h:
                return False
            try:
                code = ctypes.c_ulong()
                if ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code)):
                    return code.value == STILL_ACTIVE
                return False
            finally:
                ctypes.windll.kernel32.CloseHandle(h)
        except Exception:
            return True
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _terminate_proc(proc):
    """Terminate a job subprocess (and its process tree on Windows so child processes cannot hang stdout)."""
    if proc is None:
        return
    try:
        proc.terminate()
    except OSError:
        pass
    if os.name == "nt" and proc.pid:
        try:
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5)
        except Exception:
            pass


def heavy_running(exclude=None):
    """The running heavy job of another queue (read without the queues' locks; statuses only change under START_LOCK or by the owning thread)."""
    for w in WORKERS:
        w.reconcile_orphans()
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

    def reconcile_orphans(self):
        """Detect running jobs whose OS process no longer exists and transition them out of 'running'."""
        now = time.time()
        changed = False
        with self.cond:
            for j in self.jobs:
                if j.status != "running":
                    continue
                if j.proc is not None:
                    rc = j.proc.poll()
                    if rc is not None or not _pid_alive(j.proc.pid):
                        j.exit_code = rc
                        j.status = "stopped" if j.stop_requested else "failed"
                        if not j.stop_requested:
                            j.error = "orphaned: process no longer exists"
                        j.finished = now
                        j.proc = None
                        j.log.append(f"[lab] {j.status}: orphaned process reconciled")
                        _mark_job_lifecycle(j, "cancelled" if j.stop_requested else "failed", error=j.error)
                        changed = True
                elif not j._launching and j.started and (now - j.started) > 5.0:
                    j.status = "stopped" if j.stop_requested else "failed"
                    if not j.stop_requested:
                        j.error = "orphaned: no active process"
                    j.finished = now
                    j.log.append(f"[lab] {j.status}: orphaned job reconciled")
                    _mark_job_lifecycle(j, "cancelled" if j.stop_requested else "failed", error=j.error)
                    changed = True
            if changed:
                self.cond.notify_all()
        return changed

    def remove(self, job_id):
        self.reconcile_orphans()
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

    def clear_finished(self, statuses=None):
        """Forget finished jobs (all of done, failed and stopped, or only `statuses`). Their logs and results on disk stay. Returns how many."""
        drop = set(statuses or ("done", "failed", "stopped")) - {"queued", "running"}
        with self.cond:
            before = len(self.jobs)
            self.jobs = [j for j in self.jobs if j.status not in drop]
            return before - len(self.jobs)

    def stop(self, job_id):
        with self.cond:
            j = next((j for j in self.jobs if j.id == job_id), None)
            if j is None or j.status != "running":
                return False
            j.stop_requested = True
            proc = j.proc
            if proc is None:
                if not j._launching:
                    j.status = "stopped"
                    j.finished = time.time()
                    _mark_job_lifecycle(j, "cancelled", error="stopped from Lab")
                    self.cond.notify_all()
                return True
            if proc.poll() is not None or not _pid_alive(proc.pid):
                j.exit_code = proc.poll()
                j.status = "stopped"
                j.finished = time.time()
                j.proc = None
                _mark_job_lifecycle(j, "cancelled", error="stopped from Lab")
                self.cond.notify_all()
                return True
        _terminate_proc(proc)
        _mark_job_lifecycle(j, "cancelled", error="stopped from Lab")
        return True

    def stop_all(self):
        for j in list(self.jobs):
            if j.status == "running" and j.proc is not None:
                j.stop_requested = True
                _terminate_proc(j.proc)

    def _next(self):
        with self.cond:
            while True:
                if not self.paused:
                    j = next((j for j in self.jobs if j.status == "queued"), None)
                    if j is not None:
                        with START_LOCK:
                            if not (self.heavy and EXCLUSIVE_HEAVY and heavy_running(exclude=self)):
                                j.status, j.started, j._launching = "running", time.time(), True
                                return j
                self.cond.wait(timeout=1.0)

    def _loop(self):
        while True:
            job = self._next()
            try:
                self._run(job)
            except Exception as e:                       # never let the worker thread die
                job._launching = False
                job.status, job.error, job.finished = "failed", f"{type(e).__name__}: {e}", time.time()
                console_mod.server_log("error", f"{self.kind} job {job.id} ({job.name}) could not run: {job.error}")
            finally:
                job._launching = False
                with self.cond:
                    self.cond.notify_all()
            if self.after_finish:
                try:
                    self.after_finish(job)               # follow-up work; it can never change this job's own result
                except Exception:
                    pass

    def _run(self, job):
        if self.before_start:
            problem = self.before_start(job)
            if problem:
                job._launching = False
                job.status, job.error, job.finished = "failed", problem, time.time()
                job.log.append(f"[lab] not started: {problem}")
                return
        if job.stop_requested:
            job._launching = False
            job.status, job.finished = "stopped", time.time()
            job.log.append("[lab] stopped before launch")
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
            job._launching = False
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
    cfg = cached(run_path(run, "config.json"), read_json) or {}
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
        if not os.path.isfile(run_path(job.name, "model.zip")):
            job.info["replay_error"] = f"runs/{job.name}/model.zip does not exist, so there is nothing to record"
            return
        suite = auto_replay_suite(job.name)
        args = ["-m", "skillforge.replay", "record", run_arg(job.name), "--suite", suite, "--select", "auto", "--auto-title"]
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
# Every queue is manageable through /api/jobs/<id>/<action> (remove, stop, up, down, log) by unique job ID.
JOB_WORKERS = WORKERS


@atexit.register
def _stop_children():
    for w in WORKERS:
        w.stop_all()


# ---- reading run folders (cached() is lab.library's, shared with the Library and Discovery pages) ------------------

def checkpoints(run):
    d = run_path(run, "checkpoints")
    out = []
    if os.path.isdir(d):
        for f in os.listdir(d):
            m = CHECKPOINT_RE.match(f)
            if m:
                out.append(int(m.group(1)))
    return sorted(out)


def local_run_names():
    """Training runs under runs/: folders with a config.json, pipeline_config.json (including interrupted hybrid
    pipelines before PPO starts), or lifecycle.json, plus the run being trained now.
    Capability libraries, discovery runs and the Lab's own folders (_archive, _lab, _source_snapshots, ...) are excluded."""
    if not os.path.isdir(RUNS_DIR):
        return []
    r = TRAIN.running()
    live = r.name if r is not None else None
    out = []
    for n in os.listdir(RUNS_DIR):
        if not n or n[0] in "_.":
            continue
        top = os.path.join(RUNS_DIR, n)
        if not os.path.isdir(top):
            continue
        if (n == live
                or os.path.isfile(os.path.join(library_mod.run_folder(RUNS_DIR, n), "config.json"))
                or os.path.isfile(os.path.join(top, "pipeline_config.json"))
                or os.path.isfile(os.path.join(top, lifecycle_mod.FILENAME))):
            out.append(n)
    return sorted(out)


def reference_run_names():
    """Tracked, read-only reference runs under reference_runs/ with a config.json."""
    ref_root = reference_dir()
    if not os.path.isdir(ref_root):
        return []
    return sorted(n for n in os.listdir(ref_root) if n[0] not in "_." and os.path.isdir(os.path.join(ref_root, n))
                  and os.path.isfile(os.path.join(library_mod.run_folder(ref_root, n), "config.json")))


def run_names():
    """All discoverable runs (local runs/ plus bundled reference_runs/), deduplicated by name (local takes precedence).
    The public deployment offers only the published reference runs: nothing generated on the machine under runs/."""
    if PUBLIC_MODE:
        return sorted(reference_run_names())
    return sorted(set(local_run_names()) | set(reference_run_names()))


def run_status(name):
    d = run_path(name)
    has_summary = os.path.exists(os.path.join(d, "train_summary.json")) or os.path.exists(os.path.join(RUNS_DIR, name, "pipeline_summary.json"))
    r = TRAIN.running()
    is_active = r is not None and r.name == name
    lc = library_mod.effective_lifecycle(d, is_active=is_active, has_summary=has_summary)
    return library_mod.status_from_lifecycle(lc, is_active=is_active, has_summary=has_summary)


def run_info(name, entries=None):
    d = run_path(name)
    cfg = cached(os.path.join(d, "config.json"), read_json) or {}
    meta = cached(os.path.join(d, "meta.json"), read_json) or {}
    summary = cached(os.path.join(d, "train_summary.json"), read_json)
    hist = cached(os.path.join(d, "eval_history.csv"), read_history)
    pcfg = cached(os.path.join(RUNS_DIR, name, "pipeline_config.json"), read_json) if not cfg else None
    pcfg = pcfg if isinstance(pcfg, dict) else {}
    has_summary = bool(summary) or os.path.exists(os.path.join(RUNS_DIR, name, "pipeline_summary.json"))
    r = TRAIN.running()
    is_active = r is not None and r.name == name
    lc = library_mod.effective_lifecycle(d, is_active=is_active, has_summary=has_summary)
    status = library_mod.status_from_lifecycle(lc, is_active=is_active, has_summary=has_summary)
    done = summary["total_timesteps"] if summary else None
    if done is None:
        # an active or incomplete run (no train_summary.json yet): the latest recorded PPO step count, from progress.csv (written after
        # every PPO update) or the evaluation history, whichever is further. Provisional until train_summary.json finalizes it.
        prog = cached(os.path.join(d, "progress.csv"), read_progress)
        recorded = [v for v in ((prog or {}).get("timesteps"), hist["rows"][-1].get("timesteps") if hist and hist["rows"] else None)
                    if isinstance(v, (int, float)) and not isinstance(v, bool)]
        done = int(max(recorded)) if recorded else None
    reward = cfg.get("reward") or {}
    lin = lineage_mod.for_run(d, current_steps=done)
    lin_c = lineage_mod.compact(lin)
    if lin_c is not None:
        lin_c["provisional"] = summary is None          # current-run steps (and so cumulative PPO) are not final until training finishes
    ref = is_reference_run(name)
    src = "reference" if ref else "local"
    display_name = name
    try:
        display_name = library().find(f"{src}:{name}", entries=entries).get("display_name") or name
    except library_mod.LibraryError:
        stub = {
            "name": name, "objective": reward.get("objective", meta.get("objective")),
            "training_budget": get_path(cfg, "train.total_timesteps"), "timesteps_done": done,
            "ent_coef": get_path(cfg, "ppo.ent_coef") if cfg else None,
            "seed": get_path(cfg, "train.seed") if cfg else meta.get("seed"),
            "hybrid": library_mod.hybrid_summary(cfg, meta),
            "classification": model_class.classify(cfg, meta),
            "lineage": lin_c, "pipeline": library_mod.pipeline_info(d),
        }
        display_name = library_mod.model_display_name(stub, cfg=cfg, full_lineage=lin)
    pipe_sec = pcfg.get("pipeline") if isinstance(pcfg.get("pipeline"), dict) else {}
    ppo_sec = pcfg.get("ppo") if isinstance(pcfg.get("ppo"), dict) else {}
    return {
        "name": name, "display_name": display_name, "source": src, "read_only": ref,
        "status": status, "lifecycle": lc,
        "objective": reward.get("objective", meta.get("objective") or pipe_sec.get("objective")),
        "weights": reward.get("weights"), "timesteps": get_path(cfg, "train.total_timesteps") or ppo_sec.get("total_timesteps"), "timesteps_done": done,
        "seed": get_path(cfg, "train.seed") if cfg else (meta.get("seed") if meta.get("seed") is not None else ppo_sec.get("seed")),
        "started": meta.get("started") or (lc or {}).get("started_at"),
        "eval_hash": meta.get("eval_hash"), "training_hash": meta.get("training_hash"),
        "max_episode_steps": get_path(cfg, "env.max_episode_steps") if cfg else None,
        "suites": [s["name"] for s in get_path(cfg, "eval.suites") or []],
        "suite_details": [
            {"name": s["name"], "episodes": int(s["episodes"]), "deterministic": bool(s["deterministic"]), "noop_max": int(s["noop_max"])}
            for s in (get_path(cfg, "eval.suites") or []) if isinstance(s, dict) and "name" in s
        ],
        "has_model": os.path.exists(os.path.join(d, "model.zip")), "checkpoints": checkpoints(name),
        "evaluations": len(hist["rows"]) if hist else 0,
        "standalone_evaluations": library_mod.standalone_evaluations(d),
        "has_config": bool(cfg),
        "has_live": os.path.exists(os.path.join(d, LIVE_FILE)),          # trained with --live (the Runs page polls only these)
        "classification": model_class.classify(cfg, meta),
        "collision_mode": config_mod.collision_mode(cfg) if cfg else (meta.get("collision_mode") or pipe_sec.get("collision_mode") or "legacy"),
        "lineage": lin_c,
    }


def run_results(name):
    """One run's headline results per evaluation suite, for the Overview leaderboard and the Training stats reference line:
    the final evaluation (train_summary.json) when the run finished, else its latest evaluation (eval_history.csv)."""
    d = run_path(name)
    info = run_info(name)
    summary = cached(os.path.join(d, "train_summary.json"), read_json) or {}
    final = {}
    for suite, fe in (summary.get("final_eval") or {}).items():
        final[suite] = {"score": (fe.get("score") or {}).get("mean"), "clears": fe.get("completion_rate"),
                        "pellets": (fe.get("first_level_fraction") or {}).get("mean"), "deaths": (fe.get("deaths") or {}).get("mean"),
                        "episodes": fe.get("episodes"), "source": "final"}
    hist = cached(os.path.join(d, "eval_history.csv"), read_history)
    if hist and hist["rows"]:
        last = hist["rows"][-1]
        for suite in info["suites"]:
            if suite not in final and last.get(f"{suite}_score") is not None:
                final[suite] = {"score": last.get(f"{suite}_score"), "clears": last.get(f"{suite}_completion_rate"),
                                "pellets": last.get(f"{suite}_first_level_fraction"), "deaths": last.get(f"{suite}_deaths"),
                                "episodes": None, "source": f"latest evaluation ({last.get('timesteps')} steps)"}
    cls = info["classification"] or {}
    return {k: info[k] for k in ("name", "display_name", "source", "read_only", "status", "objective", "timesteps", "timesteps_done", "seed", "started", "eval_hash")} | {
        "policy": cls.get("policy"), "label": cls.get("label"), "results": final}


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


def local_source(name, lib=None, entries=None):
    d = run_path(name)
    cfg = cached(os.path.join(d, "config.json"), read_json) or {}
    meta = cached(os.path.join(d, "meta.json"), read_json) or {}
    summary = cached(os.path.join(d, "train_summary.json"), read_json)
    hist = cached(os.path.join(d, "eval_history.csv"), read_history) or {"columns": [], "rows": []}
    rinfo = run_info(name, entries=entries)
    src = rinfo.get("source", "local")
    info = {**rinfo, "label": rinfo.get("display_name") or name, "display_name": rinfo.get("display_name") or name, "source": src, "replay_only": False}
    try:
        replays = (lib or library()).get(f"{src}:{name}", entries=entries, include_chart_data=False)["replays"]
    except library_mod.LibraryError:
        replays = []                                   # a folder in runs/ that is not an experiment (no config.json)
    return {"info": info, "cfg": cfg, "meta": meta, "summary": trimmed_summary(summary), "history": hist, "replays": replays, "folder": d}


def library_source(entry_id, lib=None, entries=None):
    e = (lib or library()).get(entry_id, entries=entries, include_chart_data=False)
    cfg = e["config"] or {}
    hist = e["history"] or {"columns": [], "rows": []}
    summary = e["summary"]
    info = {"name": entry_id, "label": e.get("display_name") or e["name"], "display_name": e.get("display_name") or e["name"], "source": e["source"], "status": e["status"], "objective": e["objective"],
            "weights": e["weights"], "timesteps": e["training_budget"], "timesteps_done": e["timesteps_done"], "seed": e["seed"],
            "started": e["provenance"].get("started"), "eval_hash": e["hashes"]["evaluation"] or e["hashes"]["stored_evaluation"],
            "training_hash": e["hashes"]["training"] or e["hashes"]["stored_training"], "suites": e.get("suites") or
            [s["name"] for s in (cfg.get("eval") or {}).get("suites", []) if isinstance(s, dict) and "name" in s],
            "has_model": e["artifacts"]["model"], "checkpoints": e["artifacts"]["checkpoints"], "evaluations": len(hist["rows"]),
            "max_episode_steps": e.get("max_episode_steps"),
            "standalone_evaluations": e.get("standalone_evaluations") or [],
            "has_config": e["has_config"], "classification": e["classification"], "replay_only": not hist["rows"] and not summary,
            "collision_mode": e.get("collision_mode") or "legacy",
            "lineage": lineage_mod.compact(e.get("lineage")) if isinstance(e.get("lineage"), dict) else None,
            "config_status": {k: e["config_status"][k] for k in ("kind", "verification", "level", "label")}}
    meta = {"eval_hash": info["eval_hash"], "training_hash": info["training_hash"], "git_commit": e["provenance"].get("git_commit")}
    folder = os.path.join(ROOT, *e["folder"].split("/")) if e.get("folder") else None     # bundled examples have no run folder
    return {"info": info, "cfg": cfg, "meta": {k: v for k, v in meta.items() if v}, "summary": summary, "history": hist,
            "replays": e["replays"], "folder": folder, "full_meta": e["_detail"]["meta"] if "_detail" in e else None}


def compare_source(key, lib=None, entries=None):
    """A run to compare: a bare name or local:<name> (a folder in runs/), or a Library id (bundled:/imported:)."""
    if key.startswith("local:"):
        key = key[len("local:"):]
    if ":" in key:
        return library_source(key, lib=lib, entries=entries)
    return local_source(key, lib=lib, entries=entries)


def read_eval_episodes(path):
    """evals.jsonl -> the final evaluation (else the latest) with every episode's score, levels cleared, deaths and pellets per level per suite,
    and the readable name of each capability action ("diag_001@v1" -> "diagnostic_flee_within_3") from the run's lineage."""
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    if not records:
        return None
    last = next((r for r in reversed(records) if r.get("label") == "final"), records[-1])
    suites = {name: [{"score": e.get("score"), "levels_cleared": e.get("levels_cleared"), "deaths": e.get("deaths"),
                      "steps": e.get("steps"), "truncated": bool(e.get("truncated")),
                      "pellets_per_level": e.get("pellets_per_level") if isinstance(e.get("pellets_per_level"), list) else None}
                     for e in (body.get("episodes") or [])]
              for name, body in (last.get("suites") or {}).items() if isinstance(body, dict)}
    names = {}
    for r in records:
        for c in ((r.get("lineage") or {}).get("capabilities") or []):
            if isinstance(c, dict) and c.get("skill_id") and c.get("name"):
                names[f"{c['skill_id']}@v{c.get('version', 1)}"] = c["name"]
    # every recorded evaluation's per-suite summary (game count, mean, standard deviation, best, completions), as evals.jsonl
    # recorded it, for the public Models page's Evaluation Performance chart; nothing is recomputed here
    def stat(sm, key):
        v = sm.get(key)
        return {k: v.get(k) for k in ("mean", "std", "max")} if isinstance(v, dict) else None
    stats = []
    for r in records:
        per = {}
        for name, body in (r.get("suites") or {}).items():
            sm = body.get("summary") if isinstance(body, dict) else None
            if isinstance(sm, dict):
                per[name] = {"episodes": sm.get("episodes"), "score": stat(sm, "score"), "levels_cleared": stat(sm, "levels_cleared"),
                             "deaths": stat(sm, "deaths"), "first_level_fraction": stat(sm, "first_level_fraction"),
                             "completion_rate": sm.get("completion_rate"), "completions": sm.get("episodes_completing_first_level")}
        stats.append({"label": r.get("label"), "timesteps": r.get("timesteps"), "suites": per})
    return {"label": last.get("label"), "timesteps": last.get("timesteps"), "suites": suites, "skill_names": names, "eval_stats": stats}


def read_skill_history(path):
    """hybrid_eval.jsonl -> per evaluation (in training order): timesteps and, per suite, how many decisions picked each action."""
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            out.append({"label": r.get("label"), "timesteps": r.get("timesteps"),
                        "suites": {name: {a["name"]: a.get("chosen", 0) for a in (body.get("actions") or []) if isinstance(a, dict) and "name" in a}
                                   for name, body in (r.get("suites") or {}).items() if isinstance(body, dict)}})
    return out


def compare_outcomes(folder):
    """Per-episode results of the last evaluation and the skill picks at every evaluation, for the Compare page's box plot,
    level-reached bars and skill-use chart. None for what a run did not record (or a bundled example with no folder)."""
    if not folder:
        return {"episodes": None, "skill_history": None}
    return {"episodes": cached(os.path.join(folder, "evals.jsonl"), read_eval_episodes),
            "skill_history": cached(os.path.join(folder, "hybrid_eval.jsonl"), read_skill_history)}


def _public_catalogue():
    if not PUBLIC_MODE:
        return None
    return public_catalogue.load_public_catalogue(
        reference_dir=reference_dir(),
        replay_dir=os.path.join(WEB_DIR, "replays"),
        examples_dir=library_mod.EXAMPLES_DIR,
    )


def _compare_from_sources(names, sources_by_name):
    runs, flat = [], {}
    for name in names:
        src = sources_by_name[name]
        runs.append({
            **src["info"],
            "history": src["history"],
            "summary": src["summary"],
            "replays": src["replays"],
            "metrics": src["metrics"],
            "episodes": src.get("episodes"),
            "skill_history": src.get("skill_history"),
        })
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


def compare(names, lib=None, entries=None):
    lib = lib or library()
    if entries is None:
        entries = {e["id"]: e for e in lib.all()}
    runs, flat = [], {}
    for name in names:
        src = compare_source(name, lib=lib, entries=entries)
        runs.append({**src["info"], "history": src["history"], "summary": src["summary"], "replays": src["replays"],
                     "metrics": library_mod.run_metrics(src["folder"], src["cfg"], src.get("full_meta") or src["meta"], src["summary"]),
                     **compare_outcomes(src["folder"])})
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
        path = run_path(name, LIVE_FILE)
        try:
            mtime = os.stat(path).st_mtime
        except OSError:
            continue
        out.append({"name": name, "status": run_status(name), "updated": mtime, "age": time.time() - mtime})
    return sorted(out, key=lambda r: (r["status"] != "running", -r["updated"]))


def live_snapshot(name):
    if name not in run_names():
        raise ApiError(404, f"unknown run {name!r}")
    path = run_path(name, LIVE_FILE)
    snap = cached(path, read_json)
    if snap is None:
        raise ApiError(404, f"runs/{name} has no live view (it was trained without --live)")
    try:
        age = time.time() - os.stat(path).st_mtime
    except OSError:
        age = None
    return {"name": name, "status": run_status(name), "age": age, "snapshot": snap, "progress": run_progress(name)}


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


def _replay_entry(policy, suite, episode, file, url, score, levels_cleared, pellets_per_level, steps, game_ticks, dots_final=None,
                  deaths=None, rank=None, of=None, in_run=False):
    pellets_list = [p for p in (pellets_per_level or []) if isinstance(p, (int, float))]
    pellets_total = sum(pellets_list) if pellets_list else dots_final
    pellets_next = (
        pellets_list[levels_cleared]
        if isinstance(levels_cleared, int) and 0 <= levels_cleared < len(pellets_list)
        else dots_final
    )
    duration_s = (game_ticks / 60.0) if game_ticks is not None else ((steps / 15.0) if steps is not None else None)
    return {
        "policy": policy,
        "suite": suite,
        "episode": episode,
        "file": file,
        "url": url,
        "score": score,
        "levels_cleared": levels_cleared,
        "pellets_total": pellets_total,
        "pellets_next_level": pellets_next,
        "pellets_per_level": pellets_list,
        "steps": steps,
        "game_ticks": game_ticks,
        "duration_s": duration_s,
        "deaths": deaths,
        "rank": rank,                 # the game's place by score among all the evaluation's games (1 = best), when recorded
        "of": of,
        "in_run": in_run,             # the file is in runs/<run>/replays/ (served by /api/games/<run>/<file>)
    }


def run_replay_records(run_name):
    """Existing recorded replay metadata for a run, reusing both runs/<run>/replays/ (game_files)
    and the Lab replay catalogue (library._run_replays). Never generates replays or reruns evaluations."""
    out = []
    seen = set()
    for r in game_files(run_name):
        url = f"/replay.html?replay_url={r['fetch_url']}"
        entry = _replay_entry(
            r.get("policy"), r.get("suite"), r.get("episode"), r.get("file"), url,
            r.get("score"), r.get("levels_cleared"), r.get("pellets_per_level"),
            r.get("steps"), r.get("game_ticks"), r.get("dots_eaten_final_level"),
            deaths=r.get("deaths"), rank=r.get("rank"), of=r.get("of"), in_run=True,
        )
        key = r["recording_id"]
        entry.update(recording_id=key, fetch_url=r["fetch_url"], owner_id=r["owner_id"],
                     checkpoint=r.get("checkpoint"), timesteps=r.get("timesteps"), eval_hash=r.get("eval_hash"))
        if key not in seen:
            seen.add(key)
            out.append(entry)
    try:
        lib = library()
        owner = f"{'reference' if is_reference_run(run_name) else 'local'}:{run_name}"
        cat_replays = lib.get(owner, include_chart_data=False)["replays"]
    except Exception:
        cat_replays = []
    for r in cat_replays:
        ck = r.get("checkpoint")
        policy = "final" if ck == "final" else (f"ckpt{ck}" if isinstance(ck, int) else (str(ck) if ck else None))
        o = r.get("outcome") or {}
        entry = _replay_entry(
            policy, r.get("suite"), r.get("episode"), r.get("file"), r.get("url"),
            o.get("score"), o.get("levels_cleared"), o.get("pellets_per_level"),
            o.get("steps"), o.get("game_ticks"), o.get("dots_eaten_final_level"), deaths=o.get("deaths"), rank=r.get("rank"), of=r.get("of"),
        )
        key = r["recording_id"]
        entry.update(recording_id=key, fetch_url=r["fetch_url"], owner_id=r["owner_id"],
                     checkpoint=r.get("checkpoint"), timesteps=r.get("timesteps"), eval_hash=r.get("eval_hash"))
        if key not in seen:
            seen.add(key)
            out.append(entry)
    return out


def training_detail(name):
    """Everything the Runs page's Training tab shows for a run: its settings, evaluation history, PPO's own
    training statistics over time (progress.csv, thinned) and the training summary once it has finished."""
    if name not in run_names():
        raise ApiError(404, f"unknown run {name!r}")
    d = run_path(name)
    cfg = cached(os.path.join(d, "config.json"), read_json) or {}
    meta = cached(os.path.join(d, "meta.json"), read_json) or {}
    hist = cached(os.path.join(d, "eval_history.csv"), read_history) or {"columns": [], "rows": []}
    prog = cached(os.path.join(d, "progress.csv"), read_progress_history) or []
    summary = cached(os.path.join(d, "train_summary.json"), read_json)
    info = run_info(name)
    full_lin = lineage_mod.for_run(d, current_steps=info.get("timesteps_done"))
    if isinstance(full_lin, dict):
        full_lin["provisional"] = summary is None
    env_key = meta.get("environment") or "pacman"
    env_label = (library_mod.ENVIRONMENTS.get(env_key) or {}).get("label") or env_key
    return {"run": info, "lineage": full_lin, "history": hist, "progress": thinned(prog, PROGRESS_POINTS),
            "progress_rows": len(prog), "summary": trimmed_summary(summary),
            "n_envs": get_path(cfg, "train.n_envs"),
            "learning_rate": get_path(cfg, "ppo.learning_rate"),
            "ent_coef": get_path(cfg, "ppo.ent_coef"),
            "action_mask": config_mod.mask_mode(cfg) if cfg else meta.get("action_mask"),
            "environment": env_label,
            "eval_freq": get_path(cfg, "eval.freq"),
            "suite_episodes": {s["name"]: s.get("episodes") for s in get_path(cfg, "eval.suites") or []},
            "replays": run_replay_records(name),
            "has_live": os.path.exists(os.path.join(d, LIVE_FILE)),
            "live": run_progress(name),
            "pipeline": library_mod.pipeline_info(d),
            "capabilities": capability_telemetry(d, cfg)}


def capability_telemetry(d, cfg):
    """Hybrid runs: per evaluation (hybrid_eval.jsonl, written during training), what PPO did with its capabilities: selection rate, the share of
    environment steps capabilities controlled, and for multi-step runs initiations, durations and termination reasons. None for a standard run.
    `removed` is the capability-removed evaluation (diagnostics/stage1_eval.py), when it has been run."""
    if not config_mod.is_hybrid(cfg):
        return None
    rows = []
    path = os.path.join(d, "hybrid_eval.jsonl")
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            suites = {}
            for name, t in (rec.get("suites") or {}).items():
                if not t:
                    continue
                o = t.get("options") or {}
                per = {k: {"initiations": v.get("initiations"), "mean_duration": v.get("mean_duration"), "share": v.get("share_of_primitive_steps"),
                           "durations": v.get("duration_histogram"), "reasons": v.get("termination_reasons")} for k, v in (o.get("per_capability") or {}).items()}
                skill_steps = o.get("capability_steps")
                total = o.get("primitive_steps") or t.get("primitive_steps_spent") or t.get("steps") or 0
                if skill_steps is None:                       # single-step: one primitive step per selection
                    skill_steps = int(round(t.get("skill_selection_rate", 0) * (t.get("steps") or 0)))
                suites[name] = {"decisions": t.get("steps"), "selection_rate": t.get("skill_selection_rate"),
                                "capability_step_share": (skill_steps / total) if total else None, "capabilities": per}
            rows.append({"label": rec.get("label"), "timesteps": rec.get("timesteps"), "suites": suites})
    removed = None
    s1 = cached(os.path.join(d, "stage1_eval.json"), read_json)
    if s1:
        removed = [{"label": p["label"], "timesteps": p["timesteps"], "available": p.get("available"), "removed": p.get("removed")}
                   for p in s1.get("points", []) if p.get("removed")]
    return {"max_option_steps": config_mod.option_steps(cfg), "evaluations": rows, "removed": removed}


def live_progress(job):
    d = run_path(job.name)
    prog = cached(os.path.join(d, "progress.csv"), read_progress)
    hist = cached(os.path.join(d, "eval_history.csv"), read_history)
    total = job.info.get("timesteps")
    elapsed = time.time() - job.started if job.started else None
    out = {"total": total, "timesteps": None, "fps": None, "eta_seconds": None, "fraction": 0.0,
           "elapsed": elapsed, "latest_eval": None, "history": hist}
    if job.info.get("init_mode") == "bc":
        st_path = os.path.join(RUNS_DIR, job.name, "pipeline_status.json")
        pst = cached(st_path, read_json) if os.path.isfile(st_path) else None
        stage = (pst or {}).get("stage") or "validation"
        out["stage"] = stage
        out["stage_label"] = PIPELINE_STAGE_LABELS.get(stage, stage)
        out["stage_detail"] = (pst or {}).get("detail") or ""
        out["stage_current"] = (pst or {}).get("current")
        out["stage_total"] = (pst or {}).get("total")
        out["stage_unit"] = (pst or {}).get("unit")
        if stage in ("demos", "bc") and pst:
            cur, tot = pst.get("current"), pst.get("total")
            if isinstance(cur, (int, float)) and isinstance(tot, (int, float)) and tot > 0:
                out["fraction"] = min(1.0, max(0.0, cur / tot))
            if pst.get("eta_seconds") is not None:
                out["eta_seconds"] = pst["eta_seconds"]
            out["status"] = job.status
            return out
    if prog:
        out.update(timesteps=prog["timesteps"], fps=prog["fps"], ep_rew_mean=prog["ep_rew_mean"],
                   ep_len_mean=prog["ep_len_mean"])
        if total and prog["timesteps"] is not None:
            out["fraction"] = min(1.0, prog["timesteps"] / total)
            if prog["fps"]:
                out["eta_seconds"] = max(0.0, (total - prog["timesteps"]) / prog["fps"])
            if job.info.get("init_mode") == "bc" and prog["timesteps"] >= total:
                out["stage"] = "evaluation"
                out["stage_label"] = PIPELINE_STAGE_LABELS["evaluation"]
    if hist and hist["rows"]:
        out["latest_eval"] = hist["rows"][-1]
    try:
        out["progress_age"] = time.time() - os.stat(os.path.join(d, "progress.csv")).st_mtime
    except OSError:
        out["progress_age"] = None
    out["status"] = job.status
    return out


def run_progress(name, history=False):
    """The progress of a run that is training now in this Lab (the same numbers the Training page's queue shows), or None.
    The Runs page uses this for its live tiles so both pages agree; `history` keeps the evaluation history (the queue's own copy)."""
    job = TRAIN.running()
    if job is None or job.name != name:
        return None
    p = live_progress(job)
    if not history:
        p.pop("history", None)
    return p


def heatmap_files():
    """Every heatmap on disk with what it shows (not its layers), newest first."""
    out = []
    for name in run_names():
        d = run_path(name, HEATMAP_DIR)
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
            mp = h.get("model_provenance") if isinstance(h.get("model_provenance"), dict) else {}
            out.append({"run": name, "file": f, "heatmap_id": h.get("heatmap_id"), "policy": h.get("policy"),
                        "kind": h.get("kind"), "checkpoint": h.get("checkpoint"), "suite": h.get("suite"),
                        "seed": h.get("seed"), "episodes": h.get("episodes"), "timesteps": h.get("timesteps"),
                        "eval_hash": h.get("eval_hash"), "max_episode_steps": h.get("max_episode_steps"),
                        "model_sha256": mp.get("model_sha256"), "created": h.get("created"),
                        "score": mean("score"), "deaths": mean("deaths"), "completion_rate": s.get("completion_rate")})
    return sorted(out, key=lambda x: x["created"] or "", reverse=True)


def heatmap_file(run, file):
    if run not in run_names():
        raise ApiError(404, f"unknown run {run!r}")
    if not HEATMAP_FILE_RE.match(file):
        raise ApiError(400, "bad heatmap file name")
    h = cached(run_path(run, HEATMAP_DIR, file), read_json)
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
    args = ["-m", "skillforge.heatmap", run_arg(run), "--suite", suite]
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


def _heatmap_run_summary(name):
    d = run_path(name)
    cfg = cached(os.path.join(d, "config.json"), read_json)
    if not isinstance(cfg, dict) or not cfg:
        return None
    return {
        "name": name,
        "status": run_status(name),
        "suites": [s["name"] for s in get_path(cfg, "eval.suites") or [] if isinstance(s, dict) and "name" in s],
        "checkpoints": checkpoints(name),
        "has_model": os.path.exists(os.path.join(d, "model.zip")),
    }


def heatmaps_state():
    cat = _public_catalogue()
    if cat is not None:
        return cat["heatmaps_response"]
    runs = [r for n in run_names() if (r := _heatmap_run_summary(n)) is not None]
    return {"runs": runs, "files": heatmap_files(), "jobs": [j.to_dict(tail=8) for j in list(HEATMAP.jobs)]}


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
    d = run_path(run, GAMES_DIR)
    owner = f"{'reference' if is_reference_run(run) else 'local'}:{run}"
    out = []
    if os.path.isdir(d):
        for f in os.listdir(d):
            m = GAME_FILE_RE.match(f)
            if not m:
                continue
            r = cached(os.path.join(d, f), library_mod.parse_replay)
            if not r or not isinstance(r.get("n_actions"), int):
                continue
            o, s = r.get("outcome") or {}, r.get("source") or {}
            recording_id = library_mod.scoped_replay_url(owner, f)
            checkpoint = s.get("checkpoint")
            policy = "final" if checkpoint == "final" else f"ckpt{checkpoint}" if isinstance(checkpoint, int) else m.group(1)
            if checkpoint is None:
                checkpoint = "final" if policy == "final" else int(policy[4:])
            out.append({"file": f, "policy": policy, "suite": s.get("suite") or m.group(2), "pick": m.group(3) or "first",
                        "recording_id": recording_id, "fetch_url": recording_id, "owner_id": owner,
                        "checkpoint": checkpoint, "timesteps": s.get("timesteps"), "eval_hash": s.get("eval_hash"),
                        "episode": s.get("episode") if isinstance(s.get("episode"), int) else int(m.group(4)), "rank": s.get("rank"), "of": s.get("of"),
                        "score": o.get("score"), "steps": o.get("steps"), "game_ticks": o.get("game_ticks"),
                        "deaths": o.get("deaths"), "levels_cleared": o.get("levels_cleared"),
                        "pellets_per_level": o.get("pellets_per_level"),
                        "level_clear_ticks": o.get("level_clear_ticks"),     # the replay outcome's own record (60 Hz game ticks per cleared level)
                        "dots_eaten_final_level": o.get("dots_eaten_final_level")})
    return sorted(out, key=lambda x: (x["policy"] != "final", x["policy"], x["suite"], x["pick"],
                                      x["rank"] if x["rank"] is not None else x["episode"], x["episode"]))


def _stream_replay_file(path, cat=None, immutable=False):
    if not os.path.isfile(path):
        raise ApiError(404, f"{os.path.basename(path)} not found")
    st = os.stat(path)
    gz_path = public_catalogue.precompressed_gzip_path(path, cat) if cat is not None else None
    etag = f'"{st.st_size:x}-{st.st_mtime_ns:x}"'
    cc = "public, max-age=3600" if (PUBLIC_MODE and immutable) else None
    return RawResponse(None, "application/json", size=st.st_size, file_path=path, gzip_path=gz_path, etag=etag, cache_control=cc)


def game_file(run, file):
    if run not in run_names():
        raise ApiError(404, f"unknown run {run!r}")
    if not GAME_FILE_RE.match(file):
        raise ApiError(400, "bad replay file name")
    path = run_path(run, GAMES_DIR, file)
    if not os.path.isfile(path):
        raise ApiError(404, f"runs/{run}/{GAMES_DIR}/{file} not found")
    return _stream_replay_file(path, cat=_public_catalogue(), immutable=is_reference_run(run))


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
    """Why replays cannot be recorded for this run, or None. Hybrid runs (single- and multi-step) are played with their own capability action
    space, so they need their frozen manifest and library on this machine (skillforge.run_replays.hybrid_unsupported)."""
    cfg = cached(run_path(run, "config.json"), read_json) or {}
    from skillforge.run_replays import hybrid_unsupported   # hybrid runs (single- and multi-step) are recorded when their manifest is here
    return hybrid_unsupported(cfg)


def point_heatmaps(run, policy):
    """All heatmap files of a run's model at one training point, newest first."""
    return [
        {k: f.get(k) for k in ("file", "heatmap_id", "suite", "episodes", "seed", "created", "model_sha256")}
        for f in heatmap_files()
        if f["run"] == run and f["policy"] == policy
    ]


def point_heatmap(run, policy):
    """The heatmap file of a run's model at one training point on the Games tab's suite (the most games), or None."""
    hs = [f for f in heatmap_files() if f["run"] == run and f["policy"] == policy and f["suite"] == GAME_SUITE]
    return max(hs, key=lambda f: (f["episodes"] or 0, f["created"] or ""))["file"] if hs else None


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
                           heatmap=point_heatmap(run, p["policy"]),
                           heatmaps=point_heatmaps(run, p["policy"]),
                           heatmap_job=hjob.to_dict(tail=6) if hjob else None))
    return {"run": run, "source": info["source"], "read_only": info["read_only"], "status": info["status"],
            "has_model": info["has_model"], "files": files, "points": points,
            "games": GAME_REPLAYS, "suite": GAME_SUITE, "pick": GAME_PICK, "unsupported": games_unsupported(run)}


def queue_games(run, policy="final"):
    """Queue the run's game replays and heatmap at one training point ("final" or "ckpt<N>") unless they exist or are
    already queued. Returns the replay job, or None."""
    if is_reference_run(run):
        raise ApiError(403, f"reference run {run!r} is read-only: recording games into reference_runs/ is not allowed")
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
    args = ["-m", "skillforge.run_replays", run_arg(run), "--suite", GAME_SUITE, "--games", str(GAME_REPLAYS),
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
    return library_mod.Library(runs_dir=RUNS_DIR, reference_dir=reference_dir(), replay_dir=os.path.join(WEB_DIR, "replays"),
                               running=lambda: {j.name for j in list(TRAIN.jobs) if j.status == "running"},
                               sources=PUBLIC_SOURCES if PUBLIC_MODE else None)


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
    e = lib.get(entry_id, include_chart_data=False)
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
    stored_w = cfg["reward"].get("weights") or {}
    # the core terms always; an optional term only when this run recorded it (the form fills the rest from the preset, 0)
    weights = {t: toml_text(float(stored_w.get(t, 0.0))) for t in config_mod.ALL_REWARD_TERMS if t in config_mod.REWARD_TERMS or t in stored_w}
    covered = {k for k, _ in ADVANCED} | {"train.total_timesteps", "train.seed"}
    cfg = config_mod.with_optional_sections(cfg)          # a config saved before mask/hybrid/features existed means their defaults
    current = library_mod.leaves(config_mod.load_config(None, []))
    hybrid_spec = hybrid_unresolved = None
    if config_mod.is_hybrid(cfg):
        stored = cfg["hybrid"]
        man_hash = (e.get("hybrid") or {}).get("manifest_hash")
        m = next((x for x in manifest_choices() if x["file"] == stored.get("manifest") or (man_hash and x["manifest_hash"] == man_hash)), None)
        if m is not None:                               # the manifest is on this machine: the form's manifest picker carries it
            hybrid_spec = {"manifest": m["id"], "allow_non_production": bool(stored.get("allow_non_production"))}
            covered |= {f"hybrid.{k}" for k in stored if k not in PICKER_EXTRA_HYBRID_KEYS + ("max_option_steps",)}   # skill-observation options and the option duration stay as --set lines
        else:
            path = str(stored.get("manifest") or "")
            present = bool(path) and (os.path.isfile(path) or os.path.isfile(os.path.join(ROOT, path)))
            hybrid_unresolved = {"manifest": stored.get("manifest"), "manifest_hash": man_hash, "present": present,
                                 "variant": model_class.classify(cfg, None)["variant"]}
            if present:
                notes.append(f"The skill manifest {path} is not among the listed capability sets (Library › Skills › Manifests); its settings "
                             "are kept as --set lines, which train with it exactly as stored. The form keeps the hybrid policy type: "
                             "it never falls back to Standard PPO.")
            else:
                notes.append(f"The skill manifest {path} is not on this machine; its settings are kept as --set lines and the "
                             "run cannot start until the manifest and its library are present. The form keeps the hybrid policy type: "
                             "it never falls back to Standard PPO.")
    extra = []
    for k, v in library_mod.leaves(cfg).items():
        if k in covered or k.startswith("reward."):
            continue
        if current.get(k, object()) != v:
            extra.append(f"{k}={toml_text(v)}")          # settings the form has no field for, kept exactly as stored
    objective = cfg["reward"]["objective"]
    spec = {"objective": objective, "timesteps": str(opt["timesteps"]), "seed": str(get_path(cfg, "train.seed")), "weights": weights,
            "advanced": advanced, "extra_sets": "\n".join(extra), "live": True, "hybrid": hybrid_spec}
    # If this entry is a consolidated BC -> PPO pipeline run (pipeline_config.json), reload it as Behaviour cloning mode
    entry_folder = os.path.join(ROOT, *e["folder"].split("/")) if e.get("folder") else None
    proot = library_mod.pipeline_root(entry_folder) if entry_folder else None
    pcfg_loaded = cached(os.path.join(proot, "pipeline_config.json"), read_json) if proot else None
    if isinstance(pcfg_loaded, dict):
        spec["init_mode"] = "bc"
        spec["variant"] = "hybrid_single_step"
        spec["bc_pipeline"] = pcfg_loaded
        spec["extra_sets"] = "\n".join(line for line in extra if not line.startswith(("train.init_model=", "env.collision_mode=", "hybrid.allow_experimental=")))
        notes.append("Loaded from a consolidated BC -> PPO pipeline run (pipeline_config.json): training will run demonstrations, behaviour cloning and PPO into a new folder under runs/.")
    elif get_path(cfg, "train.init_model"):
        spec["init_mode"] = "existing"
        spec["init_model_path"] = str(get_path(cfg, "train.init_model"))
    else:
        spec["init_mode"] = "scratch"
    if hybrid_unresolved:
        spec["hybrid_unresolved"] = hybrid_unresolved
        spec["variant"] = hybrid_unresolved["variant"]       # validation then names the missing manifest instead of building a Standard PPO run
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
    init = plan.get("init_model")
    if init:
        # the original run's own initialization weights, exactly as configured: never this model's final weights
        what = init["label"] + (f" from {init['source_run']}" if init.get("source_run") else "")
        notes.append(f"Retraining starts a new run initialized from the original run's initialization weights, {init['path']} ({what}), as its "
                     "configuration records; it does not start from this model's own final weights. Continuing this model is a different "
                     "operation that needs compatible model files.")
    else:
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
    if is_reference_run(run):
        raise ApiError(403, f"reference run {run!r} is read-only: evaluating directly into reference_runs/ is not allowed")
    info = run_info(run)
    cfg = cached(os.path.join(run_path(run), "config.json"), read_json)
    if not isinstance(cfg, dict):
        raise ApiError(400, f"runs/{run}/config.json is missing or unreadable")
    checkpoint = body.get("checkpoint")
    if checkpoint in ("", None, "final"):
        checkpoint = None
        if not info["has_model"]:
            raise ApiError(400, f"runs/{run}/model.zip does not exist (unfinished run); choose a checkpoint")
    else:
        checkpoint = int(checkpoint)
        if checkpoint not in info["checkpoints"]:
            raise ApiError(400, f"runs/{run} has no checkpoint at {checkpoint} steps")
    configured_steps = int(get_path(cfg, "env.max_episode_steps") or 10000)
    raw_steps = body.get("max_episode_steps")
    if raw_steps in ("", None):
        effective_steps = configured_steps
    else:
        try:
            if isinstance(raw_steps, bool):
                raise ValueError("bool")
            effective_steps = int(raw_steps)
        except (TypeError, ValueError):
            raise ApiError(400, f"max_episode_steps must be a positive integer, got {raw_steps!r}")
        if effective_steps < 1 or effective_steps > 200_000:
            raise ApiError(400, f"max_episode_steps must be between 1 and 200,000, got {effective_steps}")
    configured_suites = [s["name"] for s in (get_path(cfg, "eval.suites") or []) if isinstance(s, dict) and "name" in s]
    raw_suites = body.get("suites")
    if raw_suites is None or raw_suites == "" or raw_suites == "all":
        selected_suite_objs = config_mod.resolve_eval_suites(cfg, None)
    else:
        try:
            selected_suite_objs = config_mod.resolve_eval_suites(cfg, raw_suites)
        except config_mod.ConfigError as exc:
            raise ApiError(400, str(exc))
    selected_suites = [s["name"] for s in selected_suite_objs]
    partial_evaluation = set(selected_suites) != set(configured_suites)
    total_episodes = sum(int(s["episodes"]) for s in selected_suite_objs)
    extended = effective_steps != configured_steps
    record_replay = bool(body.get("record_replay"))
    replay_select = str(body.get("replay_select") or "auto").strip() or "auto"
    if record_replay and replay_select not in ("auto", "cleared", "max_pellets", "max_score") and not re.fullmatch(r"index:\d+", replay_select):
        raise ApiError(400, f"invalid replay_select {replay_select!r}")
    progress = bool(body.get("progress"))
    args = ["-m", "skillforge.evaluate", run_arg(run)]
    if checkpoint is not None:
        args += ["--checkpoint", str(checkpoint)]
    if partial_evaluation:
        args += ["--suite", ",".join(selected_suites)]
    if extended:
        args += ["--max-episode-steps", str(effective_steps)]
    if progress:
        args += ["--progress"]
    if record_replay:
        args += ["--record-replay", os.path.relpath(library_mod.REPLAY_DIR, ROOT)]
        if replay_select != "auto":
            args += ["--replay-select", replay_select]
    effective_eval_hash = config_mod.eval_hash(cfg, max_episode_steps=effective_steps)
    suite_eval_hashes = {s: config_mod.suite_eval_hash(cfg, s, max_episode_steps=effective_steps) for s in selected_suites}
    return {
        "run": run, "args": args, "command": display_command(args), "checkpoint": checkpoint,
        "suites": selected_suites, "configured_suites": configured_suites, "partial_evaluation": partial_evaluation,
        "total_episodes": total_episodes, "suite_eval_hashes": suite_eval_hashes,
        "configured_max_episode_steps": configured_steps, "max_episode_steps": effective_steps,
        "extended_evaluation": extended, "eval_hash": effective_eval_hash,
        "record_replay": record_replay, "replay_select": replay_select, "progress": progress,
    }


class RawResponse:
    """A non-JSON API answer: bytes, an open file, or a streamable file_path, sent with the given type and optional
    download name."""

    def __init__(self, body, content_type, filename=None, size=None, file_path=None, gzip_path=None, etag=None, cache_control=None):
        self._body = body
        self.content_type, self.filename, self.size = content_type, filename, size
        self.file_path, self.gzip_path, self.etag, self.cache_control = file_path, gzip_path, etag, cache_control

    @property
    def body(self):
        if self._body is None and self.file_path:
            with open(self.file_path, "rb") as f:
                return f.read()
        return self._body


# ---- HTTP ------------------------------------------------------------------------------------------------------

class ApiError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def bootstrap_info():
    raw = raw_defaults()
    presets = {o: {t: float((get_path(raw, f"reward.presets.{o}") or {}).get(t, 0.0)) for t in config_mod.ALL_REWARD_TERMS}
               for o in config_mod.OBJECTIVES}
    from skillforge import rewards as rewards_mod
    return {
        "objectives": list(config_mod.OBJECTIVES), "reward_terms": list(config_mod.REWARD_TERMS),
        # the Advanced reward configuration (skillforge/rewards.py): optional terms, 0 in every preset, recorded only when set
        "optional_reward_terms": list(config_mod.OPTIONAL_REWARD_TERMS), "reward_term_help": dict(rewards_mod.DESCRIPTIONS),
        "reward_overlaps": {"ghost": "score", "fruit": "score", "power_pellet": "pellet"},
        "presets": presets, "default_objective": get_path(raw, "reward.objective"),
        "default_timesteps": get_path(raw, "train.total_timesteps"), "default_seed": get_path(raw, "train.seed"),
        "advanced": [{"key": k, "help": h, "default": toml_text(get_path(raw, k)),
                      "start": toml_text(LAB_STARTING_VALUES.get(k, get_path(raw, k)))} for k, h in ADVANCED],
        "suites": [s["name"] for s in get_path(raw, "eval.suites")],
        "manifests": manifest_choices(), "saved_configs": saved_configs(), "variants": list(model_class.VARIANTS),
        "pipeline_defaults": _pipeline_defaults(), "init_models": available_init_models(),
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
    for w in WORKERS:
        w.reconcile_orphans()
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


HEALTH_TTL = 30.0                     # seconds an Ollama check is reused: the status bar asks often, Ollama is asked rarely
_HEALTH = {"time": 0.0, "llm": None}
_HEALTH_LOCK = threading.Lock()


def health():
    """The Lab status bar's cheap facts that /api/state does not carry: Ollama reachability (cached, read only: /api/tags with a
    5 s timeout, nothing is pulled or loaded) and the workspace focus."""
    with _HEALTH_LOCK:
        if _HEALTH["llm"] is None or time.time() - _HEALTH["time"] > HEALTH_TTL:
            try:
                _HEALTH["llm"] = discovery_mod.llm_status()
            except Exception as e:                      # a broken discovery config must not break the status bar
                _HEALTH["llm"] = {"available": False, "endpoint": None, "model": None, "model_installed": False, "error": f"{type(e).__name__}: {e}"}
            _HEALTH["time"] = time.time()
        llm, checked = _HEALTH["llm"], _HEALTH["time"]
    try:
        v = workspace_mod.Workspace(RUNS_DIR).view()
        view = {"focus": v.get("focus"), "focus_path": v.get("focus_path")}
    except Exception:
        view = {"focus": None, "focus_path": None}
    return {"ok": True, "llm": llm, "llm_checked": checked, "workspace_view": view}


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
              info={k: plan[k] for k in ("out", "run", "library", "checkpoint", "games") if k in plan})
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
    if head == "refconfigs":                                       # PPO-relative configurations from your own reference models (lab/reference_configs.py)
        from lab import reference_configs as refcfg_mod
        action = parts[1] if len(parts) > 1 else ""
        if method == "GET" and not action:
            return refcfg_mod.overview()
        if method == "POST" and action == "plan":
            return refcfg_mod.plan(body())
        if method == "POST" and action == "save":
            return refcfg_mod.save(body())
        if method == "POST" and action == "freeze":
            return refcfg_mod.freeze(body())
    if method == "GET" and head == "libraries":
        return {"libraries": discovery_mod.libraries(RUNS_DIR)}
    if method == "POST" and head == "pause":
        DISCOVERY.set_paused(body().get("paused", True))
        return {"paused": DISCOVERY.paused}
    if method == "GET" and head == "runs":
        limit = q("limit", "60")
        rows = discovery_mod.discovery_runs(RUNS_DIR, limit=100000 if limit == "all" else max(1, min(100000, int(limit) if limit.isdigit() else 60)))
        W = workspace_mod.Workspace
        view = W(RUNS_DIR).view()
        for r in rows:                                             # additive: the workspace id, library and hidden flag of each run
            rel = os.path.relpath(os.path.join(ROOT, *r["dir"].split("/")), RUNS_DIR).replace(os.sep, "/")
            r.update(id=f"run:{rel}", library=W.library_of_run(rel), hidden=W.is_hidden(view, f"run:{rel}"))
        return {"runs": rows, "workspace_view": {"focus": view.get("focus"), "focus_path": view.get("focus_path")}}
    if method == "GET" and head == "run":
        return discovery_mod.run_progress(discovery_mod.resolve_run_dir(q("dir"), RUNS_DIR), runs_dir=RUNS_DIR, candidates=True)
    # read-only views of the research inputs the agents receive
    if method == "GET" and head == "knowledge":
        return discovery_mod.knowledge_detail(q("bundle"))
    if method == "GET" and head == "evidence":
        return discovery_mod.evidence_summary(q("file"))
    if method == "GET" and head == "research":
        return discovery_mod.research_view(q("file"))
    if method == "GET" and head == "strategies":
        return discovery_mod.strategies()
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
                    "sets": plan["sets"], "auto_replay": plan["auto_replay"], "init_mode": plan.get("init_mode", "scratch"),
                    "pipeline_demos": plan.get("pipeline_demos"), "pipeline_bc_epochs": plan.get("pipeline_bc_epochs")})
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
    args = ["-m", "skillforge.replay", "record", run_arg(run), "--suite", suite, "--select", select]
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
            path = str(getattr(self, "path", "")).split("?", 1)[0]
            console_mod.server_log("error" if int(code) >= 500 else "warn", f"HTTP {code} {getattr(self, 'command', '')} {path}"
                                   + (f": {self._last_error}" if getattr(self, "_last_error", None) else ""))
            self._last_error = None

    def _default_cache_control(self):
        if not PUBLIC_MODE:
            return "no-store"
        override = getattr(self, "_cache_control", None)
        if override:
            return override
        path = urllib.parse.urlsplit(getattr(self, "path", "")).path
        if path.startswith("/vendor/") or path.endswith((".wasm", ".svg")):
            return "public, max-age=3600"
        if path.endswith((".mjs", ".js", ".css")):
            return "public, max-age=300"
        return "no-store"

    def _accepts_gzip(self):
        return "gzip" in (self.headers.get("Accept-Encoding") or "").lower()

    def end_headers(self):
        self.send_header("Cache-Control", self._default_cache_control())
        self._cache_control = None
        if PUBLIC_MODE:
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "same-origin")
        super().end_headers()

    # ---- public-only mode (lab/public_mode.py): a deny-by-default gate in front of every method ----------------------------------

    def _deny_public(self, status=404):
        """Answer a request public mode does not allow. 404 for paths (they do not exist as far as a visitor can tell), 405 for non-GET methods.
        A request body is read and dropped first (up to 1 MiB; a larger one closes the connection): closing a socket with unread data makes
        Windows reset the connection, and the client would see a reset instead of this answer."""
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            n = 0
        if 0 < n <= 1 << 20:
            self.rfile.read(n)
        elif n > 1 << 20:
            self.close_connection = True
        body = json.dumps({"error": public_mode.DENIED_MESSAGE}).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        if status == 405:
            self.send_header("Allow", "GET, HEAD")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)
        return None

    def _public_gate(self):
        """True when a GET or HEAD may go on. API paths pass here and are checked against the API allowlist in _route; every other path must be a
        public page, a file the public pages load, the old leaderboard link or the health check."""
        path = urllib.parse.unquote(urllib.parse.urlsplit(self.path).path)
        if path == "/api" or path.startswith("/api/") or public_mode.static_allowed(path):
            return True
        self._deny_public(404)
        return False

    def _send_public_page(self, file_name):
        """A public page (index.html, models.html, discoveries.html) without the Lab link (markup in index.html; a public visitor has no Lab to
        go to), marked as the public deployment (<html data-sf-public="1">): the navigation then builds no Lab link and does not probe for
        the Lab, the viewer and leaderboard use public wording and never link into the Lab."""
        with open(os.path.join(WEB_DIR, file_name), encoding="utf-8") as f:
            html = re.sub(r'<a id="to-workspace"[^>]*>.*?</a>', "", f.read(), flags=re.S)
        html = re.sub(r"<html(\s|>)", r'<html data-sf-public="1"\1', html, count=1)
        body = html.encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)
        return None

    def _send_public_replay_index(self, name):
        """replays/index.json (or index.local.json) with only the entries whose replay file is present, so the public Replays page never lists a
        replay it cannot open. A missing or unreadable index is an empty list. The file on disk is not changed."""
        replay_dir = os.path.join(WEB_DIR, "replays")
        doc = None
        if name != "index.local.json":                  # index.local.json lists this machine's own recordings: never published
            try:
                with open(os.path.join(replay_dir, name), encoding="utf-8") as f:
                    doc = json.load(f)
            except (OSError, ValueError):
                doc = None
        entries = doc.get("replays") if isinstance(doc, dict) and isinstance(doc.get("replays"), list) else []
        present = [e for e in entries if isinstance(e, dict) and isinstance(e.get("file"), str)
                   and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*\.json", e["file"]) and os.path.isfile(os.path.join(replay_dir, e["file"]))]
        body = json.dumps({**(doc if isinstance(doc, dict) else {}), "format": "skillforge-replay-index/1", "replays": present}).encode()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)
        return None

    def _send_health(self):
        body = b"ok\n"
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)
        return None

    def _other_method(self):
        if PUBLIC_MODE:
            return self._deny_public(405)
        return self.send_error(HTTPStatus.NOT_IMPLEMENTED, f"Unsupported method ({self.command!r})")

    do_PUT = do_DELETE = do_PATCH = do_OPTIONS = _other_method

    def translate_path(self, path):
        """The standalone page (pacman_gym/web/index.html) is the site root. Every other path is a Lab file (lab/static) when
        one exists, else a viewer file (pacman_gym/web: viewer.mjs, the engine, replays/ ...); the two folders share no file
        names (lab/static has no index.html). Same sanitising as http.server."""
        path = path.split("?", 1)[0].split("#", 1)[0]
        trailing = path.rstrip().endswith("/")
        norm = posixpath.normpath(urllib.parse.unquote(path))
        if norm in ("/", "/index.html"):
            return self._safe_join(WEB_DIR, path, trailing)
        if norm == "/discoveries":
            return self._safe_join(WEB_DIR, "/discoveries.html", False)
        if norm == "/models":
            return self._safe_join(WEB_DIR, "/models.html", False)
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
        if self.path.split("?", 1)[0] == public_mode.HEALTH_PATH:
            return self._send_health()
        if PUBLIC_MODE and not self._public_gate():
            return None
        if self.path.startswith("/api/"):
            return self._api("GET")
        page, _, query = self.path.partition("?")
        if PUBLIC_MODE and page in PUBLIC_PAGE_FILES:
            return self._send_public_page(PUBLIC_PAGE_FILES[page])
        if page in ("/leaderboard", "/leaderboard.html"):
            self.send_response(HTTPStatus.FOUND)
            self.send_header("Location", "/?mode=replay#leaderboard-section")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return None
        if page in ("/", "/index.html") and {"load", "config", "record"} & set(urllib.parse.parse_qs(query)):
            # the Experiments page used to be at /: its old links (?load=, ?config=, ?record=) open /experiments.html
            self.send_response(HTTPStatus.FOUND)
            self.send_header("Location", "/experiments.html?" + query)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return None
        if page == "/capabilities.html":
            # the Capabilities page was split: library management and capability set creation moved into the Skill Library, evaluation to its own page.
            # Old links keep working: ?tab=eval (with run=, job=) -> Evaluation, ?tab=sets -> the Skill Library's Create capability set view, anything else -> its Libraries.
            params = urllib.parse.parse_qsl(query, keep_blank_values=True)
            old_tab = next((v for k, v in params if k == "tab"), "")
            rest = [(k, v) for k, v in params if k != "tab"]
            if old_tab == "eval":
                target = "/evaluation.html"
            elif old_tab == "sets":
                target, rest = "/skills.html", [("view", "create")] + rest
            else:
                target, rest = "/skills.html", [("tab", "libraries")] + rest
            self.send_response(HTTPStatus.MOVED_PERMANENTLY)
            self.send_header("Location", target + (f"?{urllib.parse.urlencode(rest)}" if rest else ""))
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
        if PUBLIC_MODE and page in ("/replays/index.json", "/replays/index.local.json"):
            return self._send_public_replay_index(page.rsplit("/", 1)[1])
        if page in ("/replays/index.json", "/replays/index.local.json") and not os.path.isfile(os.path.join(WEB_DIR, "replays", page.rsplit("/", 1)[1])):
            # a workspace with no bundled replays or no recordings yet: an empty list, not a missing file
            body = json.dumps({"format": "skillforge-replay-index/1", "replays": []}).encode()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return None
        return super().do_GET()

    def do_HEAD(self):
        if self.path.split("?", 1)[0] == public_mode.HEALTH_PATH:
            return self._send_health()
        if PUBLIC_MODE and not self._public_gate():
            return None
        if self.path.startswith("/api/"):
            return self.send_error(405)
        return super().do_HEAD()

    def do_POST(self):
        if PUBLIC_MODE:
            return self._deny_public(405)          # nothing a visitor can POST: no training, evaluation, discovery, import or job control
        if self.path.startswith("/api/"):
            return self._api("POST")
        self.send_error(405)

    def _json(self, status, obj):
        body = json.dumps(obj).encode()
        use_gzip = status == 200 and len(body) >= 1024 and self._accepts_gzip()
        if use_gzip:
            body = gzip.compress(body, compresslevel=5)
        self._cache_control = "public, max-age=60" if (PUBLIC_MODE and status == 200) else "no-store"
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        if use_gzip:
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Vary", "Accept-Encoding")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _send_raw(self, r):
        if r.etag and self.headers.get("If-None-Match") == r.etag:
            if r._body is not None and not isinstance(r._body, bytes):
                try:
                    r._body.close()
                except OSError:
                    pass
            self._cache_control = r.cache_control or ("public, max-age=3600" if PUBLIC_MODE else "no-store")
            self.send_response(304)
            self.send_header("ETag", r.etag)
            self.end_headers()
            return
        use_pre_gz = bool(r.gzip_path and self._accepts_gzip() and os.path.isfile(r.gzip_path))
        if use_pre_gz:
            if r._body is not None and not isinstance(r._body, bytes):
                try:
                    r._body.close()
                except OSError:
                    pass
            size = os.path.getsize(r.gzip_path)
            self._cache_control = r.cache_control or ("public, max-age=3600" if PUBLIC_MODE else "no-store")
            self.send_response(200)
            self.send_header("Content-Type", r.content_type)
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Vary", "Accept-Encoding")
            if r.etag:
                self.send_header("ETag", r.etag)
            self.send_header("Content-Length", str(size))
            if r.filename:
                self.send_header("Content-Disposition", f'attachment; filename="{r.filename}"')
            self.end_headers()
            if self.command != "HEAD":
                with open(r.gzip_path, "rb") as f:
                    while chunk := f.read(1 << 20):
                        self.wfile.write(chunk)
            return
        if r.file_path:
            size = r.size if r.size is not None else os.path.getsize(r.file_path)
            self._cache_control = r.cache_control or ("public, max-age=300" if PUBLIC_MODE else "no-store")
            self.send_response(200)
            self.send_header("Content-Type", r.content_type)
            if r.etag:
                self.send_header("ETag", r.etag)
            self.send_header("Content-Length", str(size))
            if r.filename:
                self.send_header("Content-Disposition", f'attachment; filename="{r.filename}"')
            self.end_headers()
            if self.command != "HEAD":
                with open(r.file_path, "rb") as f:
                    while chunk := f.read(1 << 20):
                        self.wfile.write(chunk)
            return
        body = r._body
        size = r.size if r.size is not None else len(body)
        use_mem_gz = isinstance(body, bytes) and r.content_type == "application/json" and size >= 1024 and self._accepts_gzip()
        if use_mem_gz:
            body = gzip.compress(body, compresslevel=5)
            size = len(body)
        self._cache_control = r.cache_control or ("public, max-age=300" if PUBLIC_MODE else "no-store")
        self.send_response(200)
        self.send_header("Content-Type", r.content_type)
        if use_mem_gz:
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Vary", "Accept-Encoding")
        if r.etag:
            self.send_header("ETag", r.etag)
        self.send_header("Content-Length", str(size))
        if r.filename:
            self.send_header("Content-Disposition", f'attachment; filename="{r.filename}"')
        self.end_headers()
        if isinstance(body, bytes):
            if self.command != "HEAD":
                self.wfile.write(body)
        else:
            with body as f:
                if self.command != "HEAD":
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
        self._last_error = None
        try:
            result = self._route(method, parts, query)
            if isinstance(result, RawResponse):
                self._send_raw(result)
            else:
                self._json(200, result)
        except ApiError as e:
            self._last_error = str(e)[:300]
            self._json(e.status, {"error": str(e)})
        except library_mod.LibraryError as e:
            self._last_error = str(e)[:300]
            self._json(e.status, {"error": str(e)})
        except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
            # the browser left the page before the answer was sent: nothing failed on the server, and no answer can be sent now
            console_mod.server_log("info", f"{method} {url.path}: the browser closed the connection before the answer was sent")
        except Exception as e:
            self._last_error = f"{type(e).__name__}: {e}"[:300]
            console_mod.server_log("error", f"{method} {url.path} raised {type(e).__name__}: {e}", {"traceback": __import__("traceback").format_exc()[-3000:]})
            self._json(500, {"error": f"{type(e).__name__}: {e}"})

    def _route(self, method, parts, query):
        if PUBLIC_MODE and not public_mode.api_allowed(method, parts):
            raise ApiError(404, public_mode.DENIED_MESSAGE)         # the one place every API request passes: Lab routes and jobs are unreachable
        route = (method, parts[0] if parts else "")
        if route == ("GET", "info"):
            return bootstrap_info()
        if route == ("GET", "reward-source") and len(parts) == 1:
            return current_reward_source()
        if route == ("GET", "state"):
            return state()
        if route == ("GET", "health"):
            return health()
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
            return clear_queues(self._body())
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
                if not worker.move(job_id, -1 if action == "up" else 1):
                    raise ApiError(400, f"cannot move job {job_id} {action}: already at the edge of its queue or not queued")
                return {"ok": True}
        if parts and parts[0] == "library":
            return self._library_route(method, parts[1:], query)
        if parts and parts[0] == "skills":
            return self._skills_route(method, parts[1:], query)
        if parts and parts[0] == "capabilities":
            return self._capabilities_route(method, parts[1:], query)
        if parts and parts[0] == "workspace":
            return _workspace_route(method, parts[1:], query, self._body)
        if parts and parts[0] == "capsets":
            return _capsets_route(method, parts[1:], query, self._body)
        if parts and parts[0] == "console":
            refused = console_mod.check_request(method, self.headers)
            if refused:
                raise ApiError(403, f"console request refused: {refused}")
            return _console_route(method, parts[1:], query, self._body)
        if route == ("POST", "evaluate-plan"):
            return evaluate_plan(self._body())
        if route == ("POST", "evaluate"):
            plan = evaluate_plan(self._body())
            job = Job("evaluate", plan["run"], plan["args"], plan["command"], info={
                "checkpoint": plan["checkpoint"],
                "suites": plan["suites"],
                "configured_suites": plan["configured_suites"],
                "partial_evaluation": plan["partial_evaluation"],
                "total_episodes": plan["total_episodes"],
                "max_episode_steps": plan["max_episode_steps"],
                "configured_max_episode_steps": plan["configured_max_episode_steps"],
                "extended_evaluation": plan["extended_evaluation"],
                "eval_hash": plan["eval_hash"],
                "record_replay": plan["record_replay"],
                "replay_select": plan["replay_select"],
            })
            return EVALUATE.add(job).to_dict()
        if route == ("GET", "live") and len(parts) == 1:
            return {"runs": live_runs()}
        if route == ("GET", "live") and len(parts) == 2:
            return live_snapshot(parts[1])
        if route == ("GET", "runs") and len(parts) == 1:
            return {"runs": [run_info(n) for n in run_names()]}
        if route == ("GET", "results") and len(parts) == 1:
            return {"runs": [run_results(n) for n in run_names()]}
        if route == ("GET", "training") and len(parts) == 2:
            return training_detail(parts[1])
        if route == ("GET", "compare"):
            names = [n for n in ",".join(query.get("runs", [])).split(",") if n]
            names = [n[len("local:"):] if n.startswith("local:") else n for n in names]
            cat = _public_catalogue()
            if cat is not None:
                sources = cat["compare_sources"]
                missing = [n for n in names if n not in sources]
                if missing:
                    raise ApiError(404, f"unknown runs: {', '.join(missing)}")
                return _compare_from_sources(names, sources)
            known = set(run_names())
            lib = library()
            by_id = {e["id"]: e for e in lib.all() if not PUBLIC_MODE or e.get("source") in PUBLIC_SOURCES}
            missing = [n for n in names if n not in known and n not in by_id]
            if missing:
                raise ApiError(404, f"unknown runs: {', '.join(missing)}")
            return compare(names, lib=lib, entries=by_id)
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
        if route == ("GET", "replay") and parts[1:] == ["rewards"]:
            q = lambda k, default="": (query.get(k) or [default])[0]
            return replay_rewards(file_name=q("file") or None, url=q("url") or None)
        if route == ("POST", "replay"):
            plan = replay_plan(self._body())
            job = Job("replay", plan["run"], plan["args"], plan["command"],
                      info={k: plan[k] for k in ("suite", "select", "checkpoint", "title")})
            return REPLAY.add(job).to_dict()
        raise ApiError(404, f"no API route {method} /api/{'/'.join(parts)}")


_REPLAY_REWARDS_CACHE = {}
_REPLAY_REWARDS_LOCK = threading.Lock()
_REPLAY_REWARDS_MAX = 64


def replay_rewards(file_name=None, url=None):
    """Return recorded or accurately reconstructed raw reward telemetry for a replay file served by this server.
    Cached in memory by (path, mtime_ns, size) so repeated seeks/switches are instant."""
    from skillforge import reward_telemetry
    path, recording_id = None, None
    if file_name:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*\.json", file_name):
            raise ApiError(400, "invalid replay filename")
        path = os.path.join(WEB_DIR, "replays", file_name)
        if PUBLIC_MODE and not any(r[0] == file_name for r in library().replay_index(bundled_only=True)):
            raise ApiError(404, "replay file not found")
    elif url:
        m_lib = re.fullmatch(r"/api/library/replay/((?:(?:imported|reference|local):)?[A-Za-z0-9][A-Za-z0-9._-]*)/([A-Za-z0-9][A-Za-z0-9._-]*\.json)", url)
        m_game = re.fullmatch(r"/api/games/([A-Za-z0-9][A-Za-z0-9._-]*)/([A-Za-z0-9][A-Za-z0-9._-]*\.json)", url)
        if m_lib:
            eid = m_lib.group(1) if ":" in m_lib.group(1) else f"imported:{m_lib.group(1)}"
            if PUBLIC_MODE and eid.split(":", 1)[0] not in PUBLIC_SOURCES:
                raise ApiError(404, public_mode.DENIED_MESSAGE)
            path = library().replay_file(eid, m_lib.group(2))
            recording_id = library_mod.scoped_replay_url(eid, m_lib.group(2))
        elif m_game:
            if PUBLIC_MODE:
                raise ApiError(404, public_mode.DENIED_MESSAGE)
            path = run_path(m_game.group(1), GAMES_DIR, m_game.group(2))
        else:
            raise ApiError(400, "unsupported replay URL")
    else:
        raise ApiError(400, "specify file or url")

    if not path or not os.path.isfile(path):
        raise ApiError(404, "replay file not found")

    try:
        with open(path, "rb") as f:
            raw = f.read()
        data = json.loads(raw)
    except (OSError, ValueError) as e:
        raise ApiError(400, f"unreadable replay JSON: {e}")
    embedded = reward_telemetry.saved_result(data)
    if embedded is not None:
        return embedded
    if recording_id:
        saved = reward_telemetry.read_sidecar(path, recording_id, data, raw)
        if saved is not None:
            return saved
    if PUBLIC_MODE:
        return {"available": False, "reason": "No compatible published reward reconstruction is available for this recording."}

    st = os.stat(path)
    key = (os.path.abspath(path), st.st_mtime_ns, st.st_size)
    with _REPLAY_REWARDS_LOCK:
        hit = _REPLAY_REWARDS_CACHE.get(key)
    if hit is not None:
        return hit

    try:
        from skillforge import replay as replay_mod            # needs the training stack (torch, stable-baselines3, the native core)
    except ImportError as e:
        raise ApiError(503, f"reward reconstruction is not available here ({e.name or 'a dependency'} is not installed)")
    owner = None
    if recording_id:
        try:
            owner = reward_telemetry.owner_metadata(path, data)
        except (FileNotFoundError, reward_telemetry.OwnerEvidenceUnavailable):
            pass  # Some historical recordings do not have a verifiable owning configuration.
        except (OSError, ValueError, TypeError, KeyError) as e:
            return {"available": False, "reason": f"Incompatible owning-model reward metadata: {e}"}
    res = replay_mod.reconstruct_rewards_from_replay(data, owner=owner)
    with _REPLAY_REWARDS_LOCK:
        if len(_REPLAY_REWARDS_CACHE) >= _REPLAY_REWARDS_MAX:
            _REPLAY_REWARDS_CACHE.pop(next(iter(_REPLAY_REWARDS_CACHE)))
        _REPLAY_REWARDS_CACHE[key] = res
    return res


# What each built-in reward objective is meant to teach (shown on the public Models page's Reward Objectives comparison). An objective without an
# entry here falls back to the comment on its [reward.presets.<name>] line in configs/default.toml.
REWARD_OBJECTIVE_INTENT = {
    "score": "Maximise the game score directly. The reference objective behind the research results.",
    "speedrun": "Clear levels quickly: pellets and level completion pay, every step costs time, ghost and fruit points are ignored.",
    "balanced": "Game score plus a level-completion bonus and a small time cost, so score-chasing is nudged toward finishing levels.",
    "safe_speedrun": "Speedrun with an explicit life penalty, so fast clearing must not be bought with deaths.",
    "survival": "Progress with a large life penalty and a small time cost, so standing still earns nothing and dying costs a lot.",
    "profile_speedrun": "Rapid level completion with efficient navigation; penalises pellet droughts, dithering and needless reversals.",
    "profile_survival": "Avoid deaths: shaping away from nearby ghosts and toward escape routes, with a drought penalty against stalling.",
    "profile_progress": "Continuous pellet collection and navigation with no stagnation.",
    "profile_strategic": "Clear whole maze regions, leave no stray pellets, and eat power pellets when ghosts are close.",
    "profile_combined": "Survival, progress, efficiency and strategy together, for multi-level play.",
}


def reward_objectives():
    """Every reward objective (the [reward.presets.<name>] tables of configs/default.toml) with its configured weights, a plain-language intent and
    the meaning of each reward term. Configured weights only: nothing here is an earned reward or a game score."""
    from skillforge import rewards as rewards_mod
    with open(config_mod.DEFAULT, encoding="utf-8") as f:
        text = f.read()
    comments = {m.group(1): m.group(2).strip()
                for m in re.finditer(r"^\[reward\.presets\.([A-Za-z0-9_]+)\][ \t]*#[ \t]*(.*)$", text, re.M)}
    raw = raw_defaults()
    out = []
    for name in config_mod.OBJECTIVES:
        preset = get_path(raw, f"reward.presets.{name}") or {}
        out.append({"name": name,
                    "description": REWARD_OBJECTIVE_INTENT.get(name) or comments.get(name) or "Custom reward objective.",
                    "weights": {t: float(preset[t]) for t in config_mod.ALL_REWARD_TERMS if t in preset}})
    return {"objectives": out, "terms": list(config_mod.ALL_REWARD_TERMS), "core_terms": list(config_mod.REWARD_TERMS),
            "term_help": dict(rewards_mod.DESCRIPTIONS), "default_objective": get_path(raw, "reward.objective")}


def _library_route(self, method, parts, query):
    q = lambda k, default="": (query.get(k) or [default])[0]
    lib = library()
    head = parts[0] if parts else ""
    if method == "GET" and head == "reward-objectives":
        return reward_objectives()
    # the public deployment shows only published models (bundled reference runs and bundled examples), never this machine's runs/ or imports
    if PUBLIC_MODE and parts and head not in ("reward-objectives",):
        owner = parts[1] if head == "replay" and len(parts) > 1 else head
        if owner.split(":", 1)[0] not in PUBLIC_SOURCES or ":" not in owner:
            raise ApiError(404, public_mode.DENIED_MESSAGE)
    if method == "GET" and not parts:
        cat = _public_catalogue()
        if cat is not None:
            return cat["library_response"]
        entries = [with_actions(lib, e) for e in lib.entries() if not PUBLIC_MODE or e.get("source") in PUBLIC_SOURCES]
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
    if method == "GET" and head == "reward-source":
        return library_reward_source(lib, q("id"))
    if method == "GET" and len(parts) == 2 and parts[1] == "reward-source":
        return library_reward_source(lib, head)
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
        eid = parts[1] if ":" in parts[1] else f"imported:{parts[1]}"
        cat = _public_catalogue()
        path = None
        if cat is not None:
            rel = (cat.get("replay_file_map") or {}).get(f"{eid}/{parts[2]}")
            if rel:
                cand = os.path.join(ROOT, *rel.split("/"))
                if os.path.isfile(cand):
                    path = cand
        if path is None:
            path = lib.replay_file(eid, parts[2])
        return _stream_replay_file(path, cat=cat, immutable=eid.startswith(("reference:", "bundled:")))
    if method == "POST" and head == "import":
        return lib.import_package(self._raw_body(library_mod.MAX_PACKAGE_BYTES + 1))
    if method == "POST" and head == "name":
        b = self._json_body()
        return lib.set_custom_name(b.get("id"), b.get("name") or "")
    if method == "GET" and len(parts) == 1:
        cat = _public_catalogue()
        if cat is not None:
            detail = (cat.get("entry_details") or {}).get(head)
            if detail is None:
                raise ApiError(404, f"no experiment {head!r}")
            return detail
        e = lib.get(head)
        replays = [{**r, "budget_options": library_mod.budget_options(e, r)} for r in e["replays"]]
        return {**e, "replays": replays, "budget_options": library_mod.budget_options(e, None),
                "actions": lib.model_actions(lib.find(head))}
    raise ApiError(404, f"no API route {method} /api/library/{'/'.join(parts)}")


Handler._library_route = _library_route


_REWARD_SOURCE_CACHE = {}          # commit -> (source text, sha256 of the committed bytes); successful reads only, so a failure is retried


def _git_reward_source(commit):
    """skillforge/rewards.py at `commit` as ((text, sha256), None), or (None, reason). The committed bytes are hashed as stored and decoded
    as UTF-8 (not the locale code page); nothing is cached when the read fails."""
    if commit in _REWARD_SOURCE_CACHE:
        return _REWARD_SOURCE_CACHE[commit], None
    try:
        proc = subprocess.run(["git", "show", f"{commit}:skillforge/rewards.py"], cwd=ROOT, capture_output=True, timeout=30)
    except FileNotFoundError:
        return None, "Git is not available here, so the historical reward implementation cannot be read."
    except subprocess.TimeoutExpired:
        return None, "Reading the historical reward implementation timed out. Try again."
    except OSError as e:
        return None, f"Git could not be run here ({type(e).__name__}), so the historical reward implementation cannot be read."
    if proc.returncode != 0 or not proc.stdout.strip():
        return None, "The reward implementation recorded for this model is not in this repository's history."
    try:
        text = proc.stdout.decode("utf-8")
    except UnicodeDecodeError:
        return None, "The historical reward implementation is not valid UTF-8 text."
    got = (text, hashlib.sha256(proc.stdout).hexdigest())
    _REWARD_SOURCE_CACHE[commit] = got
    return got, None


# How exactly the shown source is the code a model trained with (the `exactness` of /api/library/reward-source); public, plain language.
REWARD_SOURCE_NOTES = {
    "hash_verified": "The reward implementation this model was trained with, verified against the fingerprint recorded at training.",
    "exact": "The reward implementation this model was trained with: training ran from a clean checkout of this code.",
    "uncommitted": "The committed reward implementation from when this model was trained. Training ran with uncommitted local changes, "
                   "so the code actually used may differ from what is shown.",
    "unknown_tree": "The committed reward implementation from when this model was trained. Whether training ran with uncommitted local "
                    "changes was not recorded, so the code actually used may differ from what is shown.",
}


def current_reward_source():
    """The current working-tree skillforge/rewards.py used for new training runs (read from disk, not git history)."""
    path = os.path.join(ROOT, "skillforge", "rewards.py")
    try:
        with open(path, "rb") as f:
            raw = f.read()
    except OSError as e:
        return {"available": False, "reason": f"Could not read the current reward implementation ({type(e).__name__})."}
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return {"available": False, "reason": "The current reward implementation is not valid UTF-8 text."}
    lines = text.replace("\r\n", "\n").split("\n")
    return {
        "available": True,
        "path": "skillforge/rewards.py",
        "source": text,
        "lines": len(lines),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def library_reward_source(lib, model_id):
    """The historical skillforge/rewards.py of a library model, read with `git show <recorded commit>:skillforge/rewards.py`; never the
    current working tree. It counts as the exact training implementation only when that is established: a recorded source hash matches,
    or the run recorded a clean working tree. A dirty or unrecorded working tree is labelled as possibly different. The commit, hashes,
    paths and working-tree flag stay on the server: the response carries the source, its exactness and plain-language notes only."""
    if not model_id:
        raise ApiError(400, "missing model id")
    e = lib.find(model_id)
    prov = e.get("provenance") if isinstance(e.get("provenance"), dict) else {}
    commit = str(prov.get("git_commit") or "").strip()
    dirty = prov.get("git_dirty") if isinstance(prov.get("git_dirty"), bool) else None      # None: not recorded

    # Read optional recorded reward implementation hash & terms_version from meta.json when present
    recorded_hash = None
    terms_version = None
    folder = e.get("folder")
    if folder:
        folder = folder if os.path.isabs(folder) else os.path.join(ROOT, *str(folder).split("/"))   # entry folders are repository-relative
        meta = read_json(os.path.join(folder, "meta.json")) or {}
        rc = meta.get("reward_configuration") if isinstance(meta.get("reward_configuration"), dict) else {}
        terms_version = rc.get("terms_version")
        recorded_hash = (
            rc.get("source_sha256")
            or rc.get("reward_source_sha256")
            or rc.get("implementation_sha256")
            or meta.get("reward_source_sha256")
            or meta.get("reward_implementation_sha256")
        )
        if isinstance(recorded_hash, str):
            recorded_hash = recorded_hash.strip().lower() or None
        else:
            recorded_hash = None

    if not re.fullmatch(r"[0-9a-fA-F]{7,40}", commit):
        return {"available": False, "reason": "No source revision was recorded for this model, so its reward implementation cannot be shown."}

    got, why = _git_reward_source(commit)
    if got is None:
        return {"available": False, "reason": why}
    src, sha = got

    # Verify against recorded reward implementation hash if present
    if recorded_hash and not sha.startswith(recorded_hash) and sha != recorded_hash:
        return {"available": False,
                "reason": "The historical reward implementation does not match the fingerprint recorded at training, so it is not shown."}

    # Verify terms_version consistency when recorded
    if (terms_version == "reward-terms-v3" and "VERSION_V3" not in src) or (terms_version == "reward-terms-v2" and "VERSION =" not in src):
        return {"available": False,
                "reason": f"The historical reward implementation does not define the reward terms version recorded at training ({terms_version}), so it is not shown."}

    exactness = "hash_verified" if recorded_hash else "exact" if dirty is False else "uncommitted" if dirty else "unknown_tree"
    return {
        "available": True,
        "source": src,
        "exact": exactness in ("hash_verified", "exact"),
        "exactness": exactness,
        "note": REWARD_SOURCE_NOTES[exactness],
        "terms_version": terms_version,
    }


def _skills_route(self, method, parts, query):
    """The Skills collection of the Library (lab/skills.py): read-only catalogue of discovery artifacts; the only write is importing an inert package."""
    limit = {"import": skills_mod.MAX_PACKAGE, "run-import": skills_mod.MAX_RUN_PACKAGE}.get(parts[0] if parts else "")
    body = self._raw_body(limit + 1) if method == "POST" and limit else None
    out = skills_mod.route(method, parts, query, body=body, runs_dir=RUNS_DIR)
    if isinstance(out, skills_mod.Raw):
        return RawResponse(out.body, out.content_type, out.filename)
    if method == "GET" and not parts and isinstance(out, dict):
        out["workspace_view"] = annotate_entries(out.get("entries") or [])
    return out


Handler._skills_route = _skills_route


def annotate_entries(entries):
    """Mark catalogue entries the active workspace hides (additive keys hidden, workspace_library); returns the view's focus and counts."""
    W = workspace_mod.Workspace
    view = W(RUNS_DIR).view()
    for e in entries:
        e["hidden"] = W.is_hidden(view, e["id"], e.get("run") if e.get("kind") != "library" else None)     # a registered version is never hidden with its run
        e["workspace_library"] = e.get("library") if e.get("kind") == "library" else W.library_of_run(e.get("run"))
    return {"focus": view.get("focus"), "focus_path": view.get("focus_path"), "hidden": sum(e["hidden"] for e in entries)}


def capability_launch(body, queue=True):
    """A hybrid PPO training run with a frozen manifest (the training form's own validation and queue: build_run / add_train). PPO decides when to
    select each capability; nothing here adds a reward, a forced activation or a selection rule."""
    objective = str(body.get("objective") or "")
    if objective not in config_mod.OBJECTIVES:
        raise ApiError(400, f"objective must be one of {', '.join(config_mod.OBJECTIVES)}")
    timesteps, seed = body.get("timesteps") or 400000, body.get("seed") if body.get("seed") not in (None, "") else 1
    spec = spec_from_sets(objective, timesteps, seed, [])
    spec["hybrid"] = {"manifest": str(body.get("manifest") or ""), "allow_non_production": bool(body.get("allow_non_production"))}
    extra = [f"hybrid.{k}=true" for k in PICKER_EXTRA_HYBRID_KEYS if body.get(k)]
    spec["extra_sets"] = "\n".join(extra)
    spec["name"] = str(body.get("name") or "").strip() or unique_run_name(default_name(objective, int(timesteps), int(seed), 0) + "_hybrid")
    if not queue:
        plan = build_run(spec)
        plan.pop("args", None)
        plan.pop("_config", None)
        return {**plan, "spec": spec}
    return add_train(spec)


def _capabilities_route(self, method, parts, query):
    """Capability workspace (lab/capabilities.py): writes only through the library code (manifests, imports, recovery) or as Lab jobs."""
    q = lambda k, default="": (query.get(k) or [default])[0]
    head = parts[0] if parts else ""
    try:
        if method == "GET" and head == "overview":
            ov = capabilities_mod.overview(RUNS_DIR)
            v = workspace_mod.Workspace(RUNS_DIR).view()
            ov["workspace_view"] = {"focus": v.get("focus"), "focus_path": v.get("focus_path")}
            return ov
        if method == "POST" and head == "combine":
            return capabilities_mod.combine(self._body(), RUNS_DIR)
        if method == "GET" and head == "evaluations":
            return capabilities_mod.evaluations(RUNS_DIR, sha256=q("sha256") or None)
        if method == "GET" and head == "options":
            return {"policy_runs": capabilities_mod.policy_runs(RUNS_DIR), "hybrid_runs": capabilities_mod.hybrid_runs(RUNS_DIR), "configs": capabilities_mod.discovery_configs(),
                    "objectives": list(config_mod.OBJECTIVES), "manifests": manifest_choices(), "hybrid_options": list(PICKER_EXTRA_HYBRID_KEYS)}
        if method == "POST" and head == "manifest":
            return capabilities_mod.build_manifest(self._body(), RUNS_DIR)
        if method == "POST" and head in ("launch", "launch-plan"):
            return capability_launch(self._body(), queue=head == "launch")
        if method == "POST" and head == "evaluate":
            body = self._body()
            # {kind: "hybrid", run}: a trained Hybrid PPO run's own capabilities and selection; otherwise one version against a Standard PPO policy
            plan = (capabilities_mod.hybrid_analysis_plan if body.get("kind") == "hybrid" else capabilities_mod.evaluation_plan)(body, RUNS_DIR)
            capabilities_mod.write_request(plan)
            job = Job("capability_eval", plan["name"], plan["args"], display_command(plan["args"]), info=capabilities_mod.job_info(plan))
            return EVALUATE.add(job).to_dict()
        if method == "POST" and head in ("validate", "refine"):
            plan = capabilities_mod.library_job_plan(head, self._body(), RUNS_DIR)
            job = Job(f"library_{head}", plan["name"], plan["args"], display_command(plan["args"]), info={"action": head})
            return DISCOVERY.add(job).to_dict()
        if method == "GET" and head == "export":
            data, pkg = capabilities_mod.export_package(RUNS_DIR, q("library"), [x for x in q("ids").split(",") if x], include_discovery=q("discovery") == "1")
            return RawResponse(data, "application/zip", f"{pkg['library_id']}.skillforge-library.zip")
        if method == "POST" and head == "import":
            from skillforge.skills.portable import MAX_PACKAGE_BYTES
            return capabilities_mod.import_package(self._raw_body(MAX_PACKAGE_BYTES), RUNS_DIR, name=q("name") or None)
        if method == "POST" and head == "recover":
            return capabilities_mod.recover(self._body(), RUNS_DIR)
    except capabilities_mod.CapabilityError:
        raise
    except (KeyError, ValueError) as e:                    # RegistrationError and PackageError are ValueErrors
        if isinstance(e, ApiError):
            raise
        raise ApiError(400, str(e))
    raise ApiError(404, f"no API route {method} /api/capabilities/{'/'.join(parts)}")


Handler._capabilities_route = _capabilities_route


# ---- workspace management (lab/workspace.py): archive, restore, delete, fresh libraries, queue clearing ------------------------------------------

QUEUE_WORKERS = {"train": TRAIN, "replay": REPLAY, "evaluate": EVALUATE, "discovery": DISCOVERY, "heatmap": HEATMAP, "games": GAMES}


def clear_queues(body):
    """Forget finished queue entries. Body {queues: [...], statuses: [...]} (both optional). Without queues every jobs-API queue is cleared, as
    before; "games" is cleared only when named. Saved results, run folders and log files are never touched."""
    names = [str(x) for x in (body or {}).get("queues") or []]
    bad = [n for n in names if n not in QUEUE_WORKERS]
    if bad:
        raise ApiError(400, f"unknown queue(s) {bad}; choose from {list(QUEUE_WORKERS)}")
    statuses = [str(x) for x in (body or {}).get("statuses") or []]
    if [s for s in statuses if s not in workspace_mod.FINISHED]:
        raise ApiError(400, f"statuses must be among {list(workspace_mod.FINISHED)}")
    workers = [QUEUE_WORKERS[n] for n in names] if names else [w for w in JOB_WORKERS if w is not GAMES]
    removed = {w.kind: w.clear_finished(statuses or None) for w in workers}
    return {"ok": True, "removed": sum(removed.values()), "by_queue": removed, "queues": [w.kind for w in workers]}


def active_jobs():
    """Queued and running jobs of every queue, with their arguments: what they name is protected from archiving and deletion."""
    out = []
    for w in WORKERS:
        for j in list(w.jobs):
            if j.status in ("queued", "running"):
                d = j.to_dict()
                d["args"] = list(j.args)
                if j.kind == "discovery" and j.status == "running" and not j.info.get("run_dir") and j.started:
                    found = discovery_mod.newest_run_dir(j.info.get("library") or "", j.started)
                    if found:
                        d["info"] = dict(d["info"], run_dir=discovery_mod.rel(found))
                out.append(d)
    return out


def workspace():
    return workspace_mod.Workspace(RUNS_DIR, jobs=active_jobs(), replay_dirs=[os.path.join(WEB_DIR, "replays")])


def capsets():
    return capsets_mod.CapabilitySets(RUNS_DIR, jobs=active_jobs(), config_dirs=[SAVED_DIR, os.path.join(ROOT, "configs")])


def _capsets_route(method, parts, query, body):
    """Capability sets (frozen manifests) of the Skill Library: lab/capsets.py. Manifest files are never written; only names, archives and deletions."""
    q = lambda k, d="": (query.get(k) or [d])[0]
    head = parts[0] if parts else ""
    if method == "GET" and not parts:
        return capsets().listing()
    if method == "GET" and head == "detail":
        return capsets().detail(q("id"))
    if method == "GET" and head == "archived":
        return capsets().archived()
    if method == "POST" and head == "meta":
        b = body()
        return capsets().set_meta(b.get("manifest_hash"), b.get("name"), b.get("description"))
    if method == "POST" and head == "preview":
        b = body()
        return capsets().preview(str(b.get("action") or ""), b.get("selection") or {})
    if method == "POST" and head == "archive":
        b = body()
        return capsets().archive(b.get("selection") or {}, b.get("plan_id"), b.get("note") or "")
    if method == "POST" and head == "restore":
        b = body()
        return capsets().restore(b.get("selection") or {}, b.get("plan_id"))
    if method == "POST" and head == "delete":
        b = body()
        return capsets().delete(b.get("selection") or {}, b.get("plan_id"), b.get("confirm"))
    raise ApiError(404, f"no API route {method} /api/capsets/{'/'.join(parts)}")


def _workspace_route(method, parts, query, body):
    head = parts[0] if parts else ""
    if method == "GET" and head == "inventory":
        return workspace().listing()
    if method == "GET" and head == "archives":
        return workspace().archives()
    if method == "POST" and head == "preview":
        b = body()
        return workspace().preview(str(b.get("action") or ""), b.get("selection") or {})
    if method == "POST" and head == "archive":
        b = body()
        return workspace().archive(b.get("selection") or {}, b.get("plan_id"), b.get("note") or "")
    if method == "POST" and head == "restore":
        b = body()
        return workspace().restore(b.get("selection") or {}, b.get("plan_id"))
    if method == "POST" and head == "delete":
        b = body()
        return workspace().delete(b.get("selection") or {}, b.get("plan_id"), b.get("confirm"))
    if method == "POST" and head == "fresh-library":
        b = body()
        return workspace().fresh_library(b.get("name"), focus=bool(b.get("focus")))
    if method == "GET" and head == "view":
        return workspace_mod.Workspace(RUNS_DIR).view()
    if method == "POST" and head == "view":
        b = body()
        ws = workspace()
        ids = lambda k: ws.select(b[k]) if isinstance(b.get(k), dict) else [str(x) for x in b.get(k) or []]
        return ws.set_view(hide=ids("hide"), unhide=ids("unhide"), note=b.get("note") or "", focus=b.get("focus"), set_focus="focus" in b)
    if method == "POST" and head == "clear-queues":
        return clear_queues(body())
    raise ApiError(404, f"no API route {method} /api/workspace/{'/'.join(parts)}")


def _console_job_dir(j):
    """The discovery run directory a Lab discovery job writes (as discovery_job finds it), or None."""
    if j.kind != "discovery":
        return None
    d = j.info.get("run_dir")
    if d is None and j.started and j.info.get("library"):
        found = discovery_mod.newest_run_dir(j.info["library"], j.started)
        d = discovery_mod.rel(found) if found else None
    return d


def console_context():
    """What lab/console.py may read and call: the job queues, the run readers and the listings other pages use. Nothing here writes."""
    return {"workers": WORKERS, "root": ROOT, "runs_dir": RUNS_DIR, "log_dir": LOG_DIR, "read_json": read_json, "cached": cached,
            "read_progress": read_progress, "read_history": read_history, "read_progress_history": read_progress_history,
            "capability_telemetry": capability_telemetry, "checkpoints": checkpoints, "discovery": discovery_mod, "lab_job_dir": _console_job_dir,
            "state": state, "health": health, "run_names": run_names, "run_info": run_info, "saved_configs": saved_configs,
            "is_hybrid_run": lambda n: config_mod.is_hybrid(cached(run_path(n, "config.json"), read_json) or {}),
            "catalogue": lambda: skills_mod.Catalogue(runs_dir=RUNS_DIR), "capsets": capsets,
            "rel": lambda p: os.path.relpath(p, ROOT).replace(os.sep, "/")}


def _console_route(method, parts, query, body):
    """The Lab terminal (lab/console.py, static/console.js). GET reads; POST cli answers one restricted command. No route starts a process."""
    q = lambda k, d="": (query.get(k) or [d])[0]
    head = parts[0] if parts else ""
    ctx = console_context()
    feed = console_mod.Feed(ctx)
    try:
        if method == "GET" and head == "poll":
            try:
                cursor = json.loads(q("c") or "{}")
            except ValueError:
                raise ApiError(400, "c must be a JSON cursor")
            return feed.poll(cursor)
        if method == "GET" and head == "llm-call":
            return console_mod.call_detail(feed, q("dir"), int(q("i", "-1")) if q("i", "").lstrip("-").isdigit() else -1)
        if method == "GET" and head == "run":
            p = feed.run_dir(q("dir"))
            if p is None:
                raise ApiError(404, f"{q('dir')!r} is not a discovery run directory under runs/")
            return feed.run_records(p, "watched", int(q("e", "0") or 0), int(q("c", "0") or 0))
        if method == "GET" and head == "candidate":
            return console_mod.candidate_detail(feed, q("dir"), q("id"))
        if method == "GET" and head == "logfiles":
            return {"files": console_mod.log_files(LOG_DIR), "dir": "lab/logs"}
        if method == "GET" and head == "logfile":
            n = int(q("lines", "2000")) if q("lines", "2000").isdigit() else 2000
            return {"name": q("name"), "lines": console_mod.log_tail(LOG_DIR, q("name"), max(1, min(20000, n)))}
        if method == "POST" and head == "cli":
            return console_mod.run_command(body().get("line"), ctx)
    except console_mod.CliError as e:
        raise ApiError(400, str(e))
    except LookupError as e:
        raise ApiError(404, str(e))
    raise ApiError(404, f"no API route {method} /api/console/{'/'.join(parts)}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=None, help=f"port (default {DEFAULT_PORT}; in public mode $PORT when set)")
    p.add_argument("--host", default=None, help=f"address to listen on (default: $SKILLFORGE_HOST; else 0.0.0.0 in public mode, {HOST} otherwise)")
    p.add_argument("--parallel", action="store_true", help="let training, discovery and evaluation jobs run at the same time")
    p.add_argument("--public", action="store_true",
                   help=f"public-only mode (also {public_mode.ENV_VAR}=1): serve only the Replays, Models and Discoveries pages and their read-only APIs; "
                        "no Lab pages, no jobs")
    a = p.parse_args(argv)
    global EXCLUSIVE_HEAVY, PUBLIC_MODE
    EXCLUSIVE_HEAVY = not a.parallel
    PUBLIC_MODE = PUBLIC_MODE or a.public
    host = a.host or os.environ.get("SKILLFORGE_HOST") or ("0.0.0.0" if PUBLIC_MODE else HOST)
    port = a.port if a.port is not None else int((os.environ.get("PORT") if PUBLIC_MODE else None) or DEFAULT_PORT)   # hosts such as Render set $PORT
    console_mod.install_warning_hook()
    if PUBLIC_MODE:
        os.makedirs(RUNS_DIR, exist_ok=True)                  # the catalogue reads runs/; a fresh checkout has none
    else:
        threading.Thread(target=config_mod.ppo_arguments, daemon=True).start()   # warm the slow SB3 import (the public deployment never needs it)
    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    if PUBLIC_MODE:
        print(f"SkillForge (public mode: Replays, Models, Discoveries; read-only) listening on {host}:{port}")
    else:
        print(f"SkillForge: http://{host}:{port}/   (Experiments: /experiments.html, Library: /library.html, Compare: /compare.html, Replay: /replay.html)")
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
