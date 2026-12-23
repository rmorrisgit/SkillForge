"""SkillForge experiment library: one catalogue of experiments for the Lab page, the Library page and Compare.

Three collections share one entry format (see Library.entries):
    bundled   the replays listed in pacman_gym/web/replays/index.json, grouped by the run that produced them, with the
              complete training configuration stored beside them in configs/examples/<run>.json. Read-only.
    local     run folders under runs/ (config.json, meta.json, train_summary.json, eval_history.csv, model.zip, ...).
    imported  experiment packages exported by teammates, stored under runs/_library/imported/<id>/. Never overwritten.

Entries hold environment-independent information (identity, algorithm, configuration, budget, seed, hashes, evaluation
history, artifact manifest, provenance) at the top level. Anything that only makes sense for one game (reward terms,
observation, replay format, gameplay metrics) is described by ENVIRONMENTS[entry["environment"]] and, in replay and
evaluation records, by the fields the game's own tools write. A second environment needs a new ENVIRONMENTS entry and
its own replay/metric renderers; the catalogue, export/import and Compare code stay the same.

Configuration provenance, in priority order (config_status.kind):
    original       the run's own config.json, or a copy of it bundled with an example
    bundled        a complete configuration shipped with an example
    exported       a complete configuration from an imported package (the exporter's claim; hashes are re-checked here)
    reconstructed  replay metadata combined with explicitly listed defaults (config_status.assumed)
    partial        some settings could not be recovered
Every configuration is re-hashed with skillforge.config.training_hash / eval_hash and compared with the stored hashes
(verification: match | mismatch | unverified). A training hash covers env, reward, ppo, policy, normalize, mask, the
training budget and n_envs. It does not cover the seed, checkpoint frequency, evaluation frequency or logging, and a
match never guarantees identical weights or gameplay.

Standard library only (skillforge.config is imported for the hash functions; stable_baselines3 is not needed).

    python -m lab.library check                          verify every bundled example (hashes, files)
    python -m lab.library freeze <replay.json> [...]     write configs/examples/<run>.json for a new bundled replay"""
import argparse, collections, contextlib, copy, csv, hashlib, io, json, math, os, re, stat, sys, tempfile, threading, time, tomllib, zipfile

LAB_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(LAB_DIR)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from skillforge import config as config_mod          # noqa: E402
from skillforge import experiment_meta               # noqa: E402
from skillforge import lifecycle as lifecycle_mod    # noqa: E402
from skillforge import lineage as lineage_mod        # noqa: E402
from skillforge import replay_meta                   # noqa: E402
try:
    from lab import model_class                      # noqa: E402
except ImportError:                                  # run as `python lab/library.py`
    import model_class                               # type: ignore  # noqa: E402

RUNS_DIR = os.path.join(ROOT, "runs")
REPLAY_DIR = os.path.join(ROOT, "pacman_gym", "web", "replays")
EXAMPLES_DIR = os.path.join(ROOT, "configs", "examples")

FORMAT_ENTRY = "skillforge-experiment/1"             # experiment.json inside packages and imported folders
FORMAT_PACKAGE = "skillforge-experiment-package/1"   # manifest.json of an exported .zip
FORMAT_EXAMPLE = "skillforge-example/1"              # configs/examples/<run>.json
FORMAT_REPLAY = "skillforge-replay/1"
EVALUATION_FORMAT = "skillforge-example-evaluation/1"   # configs/examples/<run>.evaluation.json

NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")
FILE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,119}\.json$")
LOCAL_REPLAY_INDEX = "index.local.json"              # this machine's recordings (skillforge.replay record); git-ignored
CHECKPOINT_RE = re.compile(r"^model_(\d+)_steps\.zip$")
SOURCES = ("bundled", "local", "imported", "reference")
REFERENCE_DIR = os.path.join(ROOT, "reference_runs")   # tracked, curated reference runs (read-only through the Lab); runs/ holds everything generated locally
MODEL_NAMES_FILE = ("_lab", "model_names.json")        # optional user-assigned model display names (sidecar; never modifies experiment artifacts or hashes)
MAX_DISPLAY_NAME = 100
_NAMES_LOCK = threading.Lock()


@contextlib.contextmanager
def _names_file_lock(lock_path, timeout_s=10.0):
    """Serialize read-modify-write updates to model_names.json across threads and processes."""
    with _NAMES_LOCK:
        os.makedirs(os.path.dirname(os.path.abspath(lock_path)), exist_ok=True)
        fh = open(lock_path, "a+b")
        try:
            fh.seek(0)
            if os.name == "nt":
                import msvcrt
                deadline = time.monotonic() + timeout_s
                while True:
                    try:
                        fh.seek(0)
                        msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                        break
                    except OSError:
                        if time.monotonic() >= deadline:
                            raise LibraryError("timed out waiting to update model display names", 503)
                        time.sleep(0.01)
            else:
                import fcntl
                deadline = time.monotonic() + timeout_s
                while True:
                    try:
                        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except OSError:
                        if time.monotonic() >= deadline:
                            raise LibraryError("timed out waiting to update model display names", 503)
                        time.sleep(0.01)
            try:
                yield
            finally:
                if os.name == "nt":
                    import msvcrt
                    try:
                        fh.seek(0)
                        msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                    except OSError:
                        pass
                else:
                    import fcntl
                    try:
                        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                    except OSError:
                        pass
        finally:
            fh.close()
TRAINING_HASH_COVERS = ("env, reward, ppo, policy, normalize, mask, training budget and n_envs. It does not cover the "
                        "seed, checkpoint frequency, evaluation frequency or logging, and it does not guarantee identical "
                        "trained weights or gameplay.")

# Environment-specific vocabulary, looked up by entry["environment"]. Only Pac-Man exists today.
ENVIRONMENTS = {
    "pacman": {
        "label": "Pac-Man",
        "reward_terms": list(config_mod.REWARD_TERMS),
        "observation": {"id": "features_v2", "description": "egocentric feature vector plus an 11x11 local window "
                        "(skillforge/features.py); fixed by the code, not by the configuration"},
        "actions": ["no-op", "up", "down", "left", "right"],
        "replay_format": FORMAT_REPLAY,
        "metrics": ["score", "completion_rate", "first_level_fraction", "deaths", "levels_cleared", "steps",
                    "first_level_clear_ticks"],
        # Skill Library vocabulary (lab/skills.py reads it; a new environment supplies its own). Names are the ones the discovery evaluators write.
        "skill_api": {"version": "2", "language": "skillforge-restricted-python-1", "entry": "def skill(state)",
                      "returns": "one primitive action index, or None when the skill does not apply",
                      "helpers": ["is_walkable", "moves", "neighbors", "step", "opposite", "action_between", "distance_map", "maze_distance", "shortest_path",
                                  "first_action", "nearest", "find_tiles", "danger_tiles", "is_danger_tile", "danger_distance", "manhattan"],
                      "doc": "docs/SKILL_API.md"},
        "situations": ["any", "danger_near", "frightened_present", "power_pellet_present"],
        "requirement_labels": {
            "pellet_advantage": ("Pellet advantage over the reference policy", "Objective effect"),
            "survival": ("Survival against the controller", "Gameplay"), "death_rate": ("Death rate against the controller", "Gameplay"),
            "game_over_rate": ("Game-over rate", "Gameplay"), "score": ("Game score", "Gameplay"), "pellets": ("Pellets eaten", "Gameplay"),
            "level_completion": ("First-level completion", "Gameplay"), "stationary": ("Time standing still", "Gameplay"),
        },
    },
}

# ---- package limits (imports are untrusted) --------------------------------------------------------------------

MAX_PACKAGE_BYTES = 256 * 1024 * 1024          # the uploaded .zip
MAX_TOTAL_BYTES = 512 * 1024 * 1024            # all files, uncompressed
MAX_FILES = 200
MAX_TEXT_BYTES = 32 * 1024 * 1024              # json / csv / jsonl members
MAX_REPLAY_BYTES = 64 * 1024 * 1024
MAX_MODEL_BYTES = 200 * 1024 * 1024
MAX_REPLAY_ACTIONS = 200_000
PACKAGE_FILES = {                              # allowed member name -> (kind, size limit)
    "manifest.json": ("text", MAX_TEXT_BYTES), "experiment.json": ("text", MAX_TEXT_BYTES),
    "config.json": ("text", MAX_TEXT_BYTES), "meta.json": ("text", MAX_TEXT_BYTES),
    "train_summary.json": ("text", MAX_TEXT_BYTES), "eval_history.csv": ("text", MAX_TEXT_BYTES),
    "evals.jsonl": ("text", MAX_TEXT_BYTES), "model.zip": ("model", MAX_MODEL_BYTES),
    "hybrid_eval.jsonl": ("text", MAX_TEXT_BYTES), "hybrid_telemetry.json": ("text", MAX_TEXT_BYTES),
}
REPLAY_MEMBER_RE = re.compile(r"^replays/([A-Za-z0-9][A-Za-z0-9._-]{0,119}\.json)$")
CHECKPOINT_MEMBER_RE = re.compile(r"^checkpoints/(model_\d{1,12}_steps\.zip)$")
# a hybrid experiment's frozen manifest and the capabilities it names, shipped as inert data (never executed, registered or loaded on import)
CAPABILITY_MEMBER_RE = re.compile(r"^capabilities/(manifest\.json|[A-Za-z0-9][A-Za-z0-9_.-]{0,79}/v\d{1,6}/(skill\.py|record\.json))$")
MAX_SOURCE_MEMBER = 256 * 1024


def portable(value, root=None):
    """JSON data with machine-specific paths removed: a path inside the repository becomes repository-relative (posix), any other absolute
    Windows path or path under the home directory becomes "<outside the repository>/<file name>". URLs and relative paths are unchanged."""
    root = os.path.normcase(os.path.abspath(root or ROOT))
    home = os.path.normcase(os.path.expanduser("~"))
    if isinstance(value, dict):
        return {k: portable(v, root) for k, v in value.items()}
    if isinstance(value, list):
        return [portable(v, root) for v in value]
    if not isinstance(value, str) or len(value) > 1000:
        return value
    windows = re.match(r"^[A-Za-z]:[\\/]", value)
    if not windows and not value.startswith("/"):
        return value
    norm = os.path.normcase(os.path.normpath(value))
    if norm == root or norm.startswith(root + os.sep):
        return os.path.relpath(norm, root).replace(os.sep, "/")
    runs_real = os.path.normcase(os.path.realpath(os.path.join(root, "runs")))      # runs/ may be a link to another disk or checkout
    if norm == runs_real or norm.startswith(runs_real + os.sep):
        return "runs/" + os.path.relpath(norm, runs_real).replace(os.sep, "/")
    if windows or norm.startswith(home + os.sep):
        return "<outside the repository>/" + re.split(r"[\\/]", value.rstrip("\\/"))[-1]
    return value


def portable_bytes(name, data):
    """portable() applied to a .json or .jsonl member; other files are returned unchanged."""
    try:
        if name.endswith(".json"):
            return (json.dumps(portable(json.loads(data.decode("utf-8"))), indent=1) + "\n").encode()
        if name.endswith(".jsonl"):
            lines = [json.dumps(portable(json.loads(ln))) for ln in data.decode("utf-8").splitlines() if ln.strip()]
            return ("\n".join(lines) + "\n").encode()
    except (ValueError, UnicodeDecodeError):
        pass
    return data


def format_steps_compact(n):
    """Format a step or sample count concisely for display names (e.g. 5001216 -> '5Mil', 151552 -> '150K', 15000 -> '15K')."""
    if not isinstance(n, (int, float)) or isinstance(n, bool) or not math.isfinite(n) or n <= 0:
        return None
    if n >= 1_000_000:
        m = n / 1_000_000
        r = round(m, 1)
        if abs(m - r) <= 0.025:
            return f"{r:g}Mil"
        return f"{m:.2g}Mil"
    if n >= 1_000:
        k = n / 1_000
        ten = round(k / 10) * 10
        if k >= 20 and abs(k - ten) <= max(2.0, k * 0.03):
            return f"{int(ten)}K"
        if abs(k - round(k)) <= 0.25:
            return f"{int(round(k))}K"
        return f"{k:.1f}K"
    return str(int(round(n)))


def format_objective_label(objective):
    """Convert a reward objective identifier into a readable label (e.g. 'profile_combined' -> 'Combined', 'safe_speedrun' -> 'Safe Speedrun')."""
    if not objective or not isinstance(objective, str):
        return None
    raw = objective.strip()
    if raw.startswith("profile_"):
        raw = raw[len("profile_"):]
    words = [w for w in re.split(r"[_\-\s]+", raw) if w]
    return " ".join(w.capitalize() for w in words) if words else None


def _training_methodology(entry, full_lineage=None):
    """Distinguishing hybrid training methodology from verified metadata (Pipeline, Joint, Warmstart), or None."""
    if isinstance(entry.get("pipeline"), dict) and entry["pipeline"]:
        return "Pipeline"
    lin = full_lineage if isinstance(full_lineage, dict) else {}
    bc_details = (lin.get("behaviour_cloning") or {}).get("details") or []
    for det in bc_details:
        teacher = str((det or {}).get("teacher") or "").lower()
        if "joint" in teacher:
            return "Joint"
    for st in lin.get("stages") or []:
        if (st or {}).get("kind") in ("action_expansion", "action_expansion_bc"):
            return "Warmstart"
    return None


def _effective_ppo_budget(entry, full_lineage=None):
    """Resolve cumulative PPO step budget from verified metadata without double-counting."""
    full = full_lineage if isinstance(full_lineage, dict) else {}
    compact = entry.get("lineage") if isinstance(entry.get("lineage"), dict) else {}
    inherited = full.get("inherited_ppo_steps") if full.get("inherited_ppo_steps") is not None else compact.get("inherited_ppo_steps")
    cumulative = full.get("cumulative_ppo_steps") if full.get("cumulative_ppo_steps") is not None else compact.get("cumulative_ppo_steps")
    budget = entry.get("training_budget")
    done = entry.get("timesteps_done")
    if isinstance(inherited, (int, float)) and not isinstance(inherited, bool) and inherited > 0:
        if isinstance(cumulative, (int, float)) and not isinstance(cumulative, bool) and cumulative > 0:
            return int(cumulative)
    if isinstance(budget, (int, float)) and not isinstance(budget, bool) and budget > 0:
        if not isinstance(done, (int, float)) or isinstance(done, bool) or done >= budget * 0.95:
            return int(budget)
        return int(done)
    if isinstance(cumulative, (int, float)) and not isinstance(cumulative, bool) and cumulative > 0:
        return int(cumulative)
    if isinstance(done, (int, float)) and not isinstance(done, bool) and done > 0:
        return int(done)
    return None


def _effective_bc_samples(entry, full_lineage=None):
    """Resolve unique BC sample count from verified lineage/pipeline metadata (never double-counting inherited BC)."""
    lin = full_lineage if isinstance(full_lineage, dict) else {}
    compact = entry.get("lineage") if isinstance(entry.get("lineage"), dict) else {}
    pipe = entry.get("pipeline") if isinstance(entry.get("pipeline"), dict) else {}
    for val in ((lin.get("behaviour_cloning") or {}).get("total_samples"), compact.get("bc_samples"), pipe.get("bc_samples")):
        if isinstance(val, (int, float)) and not isinstance(val, bool) and val > 0:
            return int(val)
    return None


def model_display_name(entry, *, cfg=None, full_lineage=None, include_objective=False, include_seed=False):
    """Build a configuration-based human-readable model display name from verified experiment metadata."""
    is_hybrid = bool(entry.get("hybrid")) or (entry.get("classification") or {}).get("policy") == "hybrid"
    parts = ["Hybrid" if is_hybrid else "Standard"]
    obj_label = format_objective_label(entry.get("objective"))
    method = _training_methodology(entry, full_lineage) if is_hybrid else None
    if method:
        parts.append(method)
        if include_objective and obj_label:
            parts.append(obj_label)
    elif obj_label:
        parts.append(obj_label)
    bc = _effective_bc_samples(entry, full_lineage)
    if bc:
        bc_str = format_steps_compact(bc)
        if bc_str:
            parts.append(f"BC{bc_str}")
    ppo = _effective_ppo_budget(entry, full_lineage)
    if ppo:
        ppo_str = format_steps_compact(ppo)
        if ppo_str:
            parts.append(f"PPO{ppo_str}" if (is_hybrid or bc) else ppo_str)
    ent = entry.get("ent_coef")
    if ent is None and isinstance(cfg, dict):
        ent = get_path(cfg, "ppo.ent_coef")
    if isinstance(ent, (int, float)) and not isinstance(ent, bool) and math.isfinite(ent):
        parts.append(f"Ent{ent:g}")
    if include_seed and entry.get("seed") is not None:
        parts.append(f"S{entry['seed']}")
    if len(parts) <= 1:
        return entry.get("name") or entry.get("id") or "Model"
    return " ".join(parts)


def resolve_display_names(entries, custom_names=None):
    """Assign auto_display_name, custom_name, and display_name across a catalogue, disambiguating collisions by objective/seed."""
    entries = [{**e} for e in entries]
    custom_names = custom_names if isinstance(custom_names, dict) else {}
    flags = {}
    for e in entries:
        d = e.get("_detail") or {}
        meta = d.get("meta") if isinstance(d.get("meta"), dict) else {}
        sidecar = (custom_names.get(e["id"]) or {}).get("name") if isinstance(custom_names.get(e["id"]), dict) else None
        meta_custom = meta.get("custom_name") or meta.get("display_name")
        custom = clip(sidecar, MAX_DISPLAY_NAME) or clip(meta_custom, MAX_DISPLAY_NAME)
        auto = model_display_name(e, cfg=d.get("config"), full_lineage=d.get("lineage"))
        e["auto_display_name"] = auto
        e["custom_name"] = custom or None
        e["display_name"] = custom or auto
        flags[e["id"]] = {"obj": False, "seed": False}

    def _groups():
        by = {}
        for e in entries:
            by.setdefault(e["display_name"], []).append(e)
        return [g for g in by.values() if len(g) > 1]

    # Pass 1: disambiguate colliding auto-named entries that differ in reward objective.
    for group in _groups():
        objs = {e.get("objective") for e in group}
        if len(objs) > 1:
            for e in group:
                if not e["custom_name"]:
                    d = e.get("_detail") or {}
                    flags[e["id"]]["obj"] = True
                    e["auto_display_name"] = model_display_name(e, cfg=d.get("config"), full_lineage=d.get("lineage"), include_objective=True)
                    e["display_name"] = e["auto_display_name"]

    # Pass 2: disambiguate remaining collisions by seed.
    for group in _groups():
        seeds = {e.get("seed") for e in group if e.get("seed") is not None}
        if len(seeds) > 1 or any(e.get("seed") is not None for e in group):
            for e in group:
                if not e["custom_name"] and e.get("seed") is not None:
                    d = e.get("_detail") or {}
                    f = flags[e["id"]]
                    f["seed"] = True
                    e["auto_display_name"] = model_display_name(e, cfg=d.get("config"), full_lineage=d.get("lineage"),
                                                                include_objective=f["obj"], include_seed=True)
                    e["display_name"] = e["auto_display_name"]

    # Pass 3: if identical config+seed exists across different sources (e.g. local vs reference), append source.
    for group in _groups():
        sources = {e.get("source") for e in group}
        if len(sources) > 1:
            for e in group:
                if not e["custom_name"] and e.get("source"):
                    e["auto_display_name"] = f"{e['auto_display_name']} ({e['source']})"
                    e["display_name"] = e["auto_display_name"]

    for e in entries:
        for r in e.get("replays") or []:
            r["owner_display_name"] = e["display_name"]
    return entries


class LibraryError(ValueError):
    """A problem with a request or an import, safe to show to the user."""

    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


# ---- reading files (shared with lab.server) --------------------------------------------------------------------

_cache = collections.OrderedDict()
_cache_lock = threading.Lock()
_CACHE_MAX = 512


def cached(path, parse):
    """parse(path) cached by (mtime, size) in a bounded, thread-safe LRU; returns None when missing or unreadable
    mid-write. One entry per file and parser: the same file can be read in more than one way."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    key = (st.st_mtime_ns, st.st_size)
    ckey = (path, parse)
    with _cache_lock:
        hit = _cache.get(ckey)
        if hit and hit[0] == key:
            _cache.move_to_end(ckey)
            return hit[1]
    try:
        value = parse(path)
    except (OSError, ValueError, KeyError, TypeError, csv.Error, UnicodeDecodeError):
        return hit[1] if hit else None
    with _cache_lock:
        _cache[ckey] = (key, value)
        _cache.move_to_end(ckey)
        while len(_cache) > _CACHE_MAX:
            _cache.popitem(last=False)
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


def _history_from_reader(reader):
    header = next(reader, None)
    if not header:
        raise ValueError("empty history")
    rows = []
    for r in reader:
        if len(r) != len(header):
            continue                                       # partial last line while training writes it
        rows.append({h: (v if h == "label" else number(v)) for h, v in zip(header, r)})
    return {"columns": header, "rows": rows}


def read_history(path):
    """eval_history.csv -> {"columns": [...], "rows": [{column: value}]}"""
    with open(path, newline="", encoding="utf-8") as f:
        return _history_from_reader(csv.reader(f))


def parse_history(text):
    """The same from the text of an eval_history.csv (bundled evaluations store it inline)."""
    return _history_from_reader(csv.reader(io.StringIO(text, newline="")))


PIPELINE_RECORDS = ("pipeline_config.json", "pipeline_summary.json")     # skillforge/hybrid_pipeline.py writes these at runs/<name>/


def pipeline_root(run_dir):
    """For a hybrid BC->PPO pipeline run (<root>/ppo), return <root>; else None."""
    if not run_dir:
        return None
    parent = os.path.dirname(os.path.abspath(run_dir))
    if os.path.basename(os.path.abspath(run_dir)) == "ppo" and any(os.path.isfile(os.path.join(parent, f)) for f in PIPELINE_RECORDS):
        return parent
    return None


def pipeline_info(run_dir):
    """Structured BC -> PPO pipeline metadata (demos, BC accuracy/loss/epoch, teacher, intermediate artifacts) or None."""
    root = pipeline_root(run_dir)
    if not root:
        return None
    ps = cached(os.path.join(root, "pipeline_summary.json"), read_json)
    pc = cached(os.path.join(root, "pipeline_config.json"), read_json)
    if not isinstance(ps, dict) and not isinstance(pc, dict):
        return None
    stages = (ps or {}).get("stages") or {}
    demos = stages.get("demos") or {}
    bc = stages.get("bc") or {}
    bval = bc.get("best_val") or {}
    art = (ps or {}).get("artifacts") or {}
    present = {}
    for k, rel in (("demos_npz", os.path.join("demos", "demos.npz")), ("demos_meta", os.path.join("demos", "meta.json")),
                   ("bc_model", os.path.join("bc", "model.zip")), ("bc_meta", os.path.join("bc", "meta.json")),
                   ("bc_config", os.path.join("bc", "config.json")), ("pipeline_config", "pipeline_config.json"),
                   ("pipeline_summary", "pipeline_summary.json")):
        if os.path.isfile(os.path.join(root, rel)):
            present[k] = os.path.relpath(os.path.join(root, rel), ROOT).replace(os.sep, "/") if os.path.abspath(root).startswith(ROOT) else rel.replace(os.sep, "/")
    return {
        "schema": (ps or {}).get("schema") or "skillforge-hybrid-pipeline/1",
        "has_pipeline_config": isinstance(pc, dict),
        "demos_pairs": demos.get("pairs") if demos.get("pairs") is not None else ((pc or {}).get("demos") or {}).get("pairs"),
        "demos_validation_pairs": demos.get("validation_pairs"),
        "demos_reused": bool(demos.get("reused")),
        "bc_samples": bc.get("total_samples"),
        "bc_validation_samples": bc.get("validation_samples"),
        "bc_best_epoch": bc.get("best_epoch"),
        "bc_epochs": ((pc or {}).get("bc") or {}).get("epochs"),
        "bc_val_acc": bval.get("val_acc"),
        "bc_val_nll": bval.get("val_nll"),
        "bc_val_acc5": bval.get("val_acc5"),
        "bc_val_nll5": bval.get("val_nll5"),
        "teacher": (ps or {}).get("teacher") or ((pc or {}).get("demos") or {}).get("teacher"),
        "total_wall_seconds": (ps or {}).get("total_wall_seconds"),
        "artifacts": {k: art.get(k) for k in ("demos_dir", "bc_dir", "bc_model", "ppo_dir", "ppo_model") if art.get(k)},
        "present_artifacts": present,
    }


def run_folder(runs_dir, name):
    """The folder holding run `name`'s training files: runs/<name>, or runs/<name>/ppo for a hybrid BC->PPO pipeline run
    (skillforge/hybrid_pipeline.py), whose top folder holds the pipeline record and its demos/, bc/ and ppo/ stages: the PPO stage is a
    standard training run and the trained model. Nothing is moved or copied; every other run resolves to runs/<name> as before."""
    d = os.path.join(runs_dir, name)
    if not os.path.isfile(os.path.join(d, "config.json")) and os.path.isfile(os.path.join(d, "ppo", "config.json")) \
            and any(os.path.isfile(os.path.join(d, n)) for n in PIPELINE_RECORDS):
        return os.path.join(d, "ppo")
    return d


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


def read_progress_curve(path, max_points=240):
    """progress.csv -> [{timesteps, ep_rew_mean, ep_len_mean}], thinned to at most max_points."""
    pts = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            t, r = number(row.get("time/total_timesteps")), number(row.get("rollout/ep_rew_mean"))
            if isinstance(t, (int, float)) and isinstance(r, (int, float)):
                pts.append({"timesteps": t, "ep_rew_mean": r, "ep_len_mean": number(row.get("rollout/ep_len_mean"))})
    if len(pts) > max_points:
        step = len(pts) / max_points
        pts = [pts[min(len(pts) - 1, int(i * step))] for i in range(max_points)] + [pts[-1]]
    return pts


def read_progress_series(path):
    """progress.csv -> every logged PPO update, unthinned, as columns {timesteps, ep_rew_mean, ep_len_mean} (for the public
    Models page's Training Progress chart, whose rolling average must come from the full recorded series)."""
    cols = {"timesteps": [], "ep_rew_mean": [], "ep_len_mean": []}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            t, r = number(row.get("time/total_timesteps")), number(row.get("rollout/ep_rew_mean"))
            if isinstance(t, (int, float)) and isinstance(r, (int, float)):
                ln = number(row.get("rollout/ep_len_mean"))
                cols["timesteps"].append(t)
                cols["ep_rew_mean"].append(r)
                cols["ep_len_mean"].append(ln if isinstance(ln, (int, float)) else None)
    return cols


def trimmed_summary(summary):
    """train_summary.json without the long list of training level clears (kept: the first one)."""
    if not summary:
        return None
    s = dict(summary)
    te = dict(s.get("training_episodes") or {})
    clears = te.pop("level_clears", None) or []
    te["first_level_clear_timesteps"] = clears[0]["timesteps"] if clears else None
    s["training_episodes"] = te
    return s


def read_last_jsonl(path):
    """The last complete JSON line of a .jsonl file (the latest record); None when there is none."""
    last = None
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    last = json.loads(line)
                except ValueError:
                    continue
    return last


def _usage(t, n_primitive):
    """Skill usage of one hybrid telemetry block (hybrid_telemetry.json or one suite of a hybrid_eval.jsonl record)."""
    if not isinstance(t, dict):
        return None
    acts = [a for a in t.get("actions") or [] if isinstance(a, dict)]
    num = lambda v: v if _number(v) else None
    return {"steps": num(t.get("steps")), "episodes": num(t.get("episodes")), "selection_rate": num(t.get("skill_selection_rate")),
            "mean_interpreter_steps": num(t.get("mean_interpreter_steps")),
            "never_chosen": [clip(s, 80) for s in t.get("never_chosen_skills") or []] if isinstance(t.get("never_chosen_skills"), list) else None,
            "skills": [{"name": clip(a.get("name"), 80), "chosen": num(a.get("chosen")), "chosen_rate": num(a.get("chosen_rate")),
                        "available_rate": num(a.get("available_rate")), "chosen_when_available": num(a.get("chosen_when_available"))}
                       for a in acts[n_primitive:]]}


def run_metrics(folder, cfg, meta, summary):
    """Training cost and capability usage of one experiment, exactly as its files record them. A value that was not recorded is None
    (shown as "not recorded"); a recorded zero stays 0. Nothing is estimated for older runs."""
    s = summary if isinstance(summary, dict) else {}
    num = lambda v: v if _number(v) else None
    training = {k: num(s.get(k)) for k in ("total_timesteps", "wall_seconds", "steps_per_second", "steps_per_second_excluding_eval", "eval_seconds")}
    hybrid = config_mod.is_hybrid(cfg if isinstance(cfg, dict) else {}, meta if isinstance(meta, dict) else None)
    out = {"experiment_type": "hybrid_ppo" if hybrid else "standard_ppo", "training": training, "capabilities": None}
    if not hybrid:
        return out
    hm = (meta or {}).get("hybrid") if isinstance((meta or {}).get("hybrid"), dict) else {}
    n_prim = hm.get("n_primitive") if isinstance(hm.get("n_primitive"), int) else 5
    tele = cached(os.path.join(folder, "hybrid_telemetry.json"), read_json) if folder else None
    last = cached(os.path.join(folder, "hybrid_eval.jsonl"), read_last_jsonl) if folder else None
    suites = (last or {}).get("suites") if isinstance((last or {}).get("suites"), dict) else {}
    out["capabilities"] = {
        "training": _usage(tele, n_prim), "training_source": "hybrid_telemetry.json" if tele else None,
        "evaluation": {k: _usage(v, n_prim) for k, v in suites.items()} if suites else None,
        "evaluation_label": clip((last or {}).get("label"), 40), "evaluation_source": "hybrid_eval.jsonl (latest record)" if suites else None,
        "cost_note": "mean interpreter steps per environment step, over all skills; per-skill cost is not recorded"}
    return out


def get_path(d, dotted):
    for k in dotted.split("."):
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def leaves(obj, prefix=""):
    """dict -> {"a.b.c": value}; lists are values."""
    out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.update(leaves(v, f"{prefix}{k}."))
    else:
        out[prefix[:-1]] = obj
    return out


def fmt_steps(n):
    if not isinstance(n, int):
        return "unknown"
    if n >= 1_000_000 and n % 1_000_000 == 0:
        return f"{n // 1_000_000}M"
    if n >= 1000 and n % 1000 == 0:
        return f"{n // 1000}K"
    return f"{n:,}"


def clip(value, limit=200):
    return value[:limit] if isinstance(value, str) else value


def _read_toml(path):
    with open(path, "rb") as f:
        return tomllib.load(f)


def raw_defaults(path=None):
    return cached(path or config_mod.DEFAULT, _read_toml)


# ---- configuration: hashes, verification, reconstruction -------------------------------------------------------

def config_hashes(cfg):
    """(training_hash, eval_hash) of a resolved config via skillforge.config; None where it cannot be computed. A hybrid run's
    training hash includes its skill manifest's hash, read from the manifest file: when that file is not on this machine (an
    imported or shared experiment) the training hash is None (not computable), never an error."""
    out = []
    for fn in (config_mod.training_hash, config_mod.eval_hash):
        try:
            out.append(fn(cfg))
        except (KeyError, TypeError, ValueError, AttributeError, OSError):     # OSError: a hybrid manifest that is not on this machine
            out.append(None)
    return tuple(out)


def hash_check(stored, computed):
    if computed is None:
        status = "not_computable"
    elif not stored:
        status = "not_stored"
    else:
        status = "match" if stored == computed else "mismatch"
    return {"stored": stored or None, "computed": computed, "status": status}


KIND_LABELS = {"original": "Original configuration available", "bundled": "Complete bundled configuration",
               "exported": "Complete exported configuration", "reconstructed": "Reconstructed configuration",
               "partial": "Partially reconstructed configuration"}


def config_status(cfg, kind, detail, stored_training, stored_eval, assumed=None, missing=None, notes=None):
    """Provenance and verification of a configuration. The hashes are always recomputed here, never trusted."""
    th, eh = config_hashes(cfg) if cfg else (None, None)
    t, e = hash_check(stored_training, th), hash_check(stored_eval, eh)
    unsup = experiment_meta.unsupported_sections(cfg) if cfg else []
    if unsup and t["status"] == "mismatch":
        # The stored hash was computed by a branch whose configuration has more sections than this one hashes, so a
        # difference is not evidence of a wrong configuration. Report it as not comparable, never as verified.
        t = {**t, "status": "not_comparable", "note": f"computed here from the sections this version knows, without {', '.join(unsup)}; "
                                                       "the stored hash was computed by a different SkillForge version"}
    elif unsup and t["status"] == "match":
        t = {**t, "note": f"matches for the sections this version hashes; {', '.join(unsup)} are not covered by this hash"}
    states = {t["status"], e["status"]}
    if cfg is None:
        verification, level, label = "none", "warn", "No configuration available"
    elif "mismatch" in states:
        verification, level, label = "mismatch", "bad", "Configuration hash mismatch"
    elif unsup and t["status"] != "match":
        verification, level = "unsupported_schema", "warn"
        label = (f"Unsupported configuration schema: sections {', '.join(unsup)} come from a different SkillForge version, so the training hash "
                 f"cannot be verified here" + (" (evaluation hash matches)" if e["status"] == "match" else ""))
    elif "match" in states:
        verification = "match"
        which = "training and evaluation hashes match" if states == {"match"} else "stored hash matches"
        label = f"{KIND_LABELS[kind]}, {which}" if kind in ("reconstructed", "partial") else f"{KIND_LABELS[kind]} · {which}"
        level = "warn" if kind == "partial" or unsup else "ok"
        if unsup:
            label += f" (sections {', '.join(unsup)} are not covered by this version's hash)"
    else:
        verification, level = "unverified", "warn"
        label = f"{KIND_LABELS[kind]} · no stored hashes to check"
    return {"kind": kind if cfg else "none", "detail": detail, "verification": verification, "level": level, "label": label,
            "training_hash": t, "eval_hash": e, "covers": TRAINING_HASH_COVERS, "assumed": assumed or {},
            "unsupported_sections": unsup, "missing": missing or [], "notes": notes or []}


def hybrid_summary(cfg, meta):
    """Hybrid PPO configuration and skill provenance as stored in a run's config.json / meta.json,
    reduced to scalars and short lists. None for ordinary runs. Read only: nothing here depends on the discovery code."""
    if not config_mod.is_hybrid(cfg, meta if isinstance(meta, dict) else None):
        return None
    hy = cfg.get("hybrid") if isinstance(cfg, dict) and isinstance(cfg.get("hybrid"), dict) else None
    hm = meta.get("hybrid") if isinstance(meta, dict) and isinstance(meta.get("hybrid"), dict) else None
    hy, hm = hy or {}, hm or {}
    skills = [{"skill_id": clip(s.get("skill_id"), 80), "version": s.get("version"), "sha256": clip(s.get("sha256"), 80)}
              for s in (hm.get("skills") or []) if isinstance(s, dict)][:50]
    amap = hm.get("action_map")
    feats = cfg.get("features") if isinstance(cfg, dict) and isinstance(cfg.get("features"), dict) else None
    return {"enabled": bool(hy.get("manifest")), "manifest": clip(hy.get("manifest"), 300), "library": clip(hy.get("library"), 300),
            "allow_non_production": hy.get("allow_non_production"), "manifest_hash": clip(hm.get("manifest_hash"), 100),
            "api_version": clip(hm.get("api_version"), 20), "action_space_size": hm.get("action_space_size"),
            "n_primitive": hm.get("n_primitive"), "steps_per_selection": hm.get("steps_per_selection"),
            "mask_mode": clip(hm.get("mask_mode"), 40),
            "timer_features": hm.get("timer_features") if hm.get("timer_features") is not None else (meta or {}).get("timer_features"),
            "skill_information": clip(hm.get("skill_information"), 800),
            "action_map": [clip(a, 80) for a in amap][:64] if isinstance(amap, list) else None, "skills": skills,
            "features": {k: v for k, v in feats.items() if isinstance(v, (bool, int, float, str))} if feats else None}


def _number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def reconstruct_config(source, budget=None, defaults_path=None):
    """Rebuild a training config from a replay's embedded metadata (source and source.training) and a defaults file.
    Returns (cfg or None, assumed, missing, notes): assumed maps every setting taken from the defaults (not from the
    metadata) to its value, so nothing is substituted silently. budget: the original training budget; when None the
    defaults' train.total_timesteps is used and listed as assumed. Values are applied to the parsed TOML, never
    interpolated into text, so untrusted metadata cannot inject settings."""
    source = source if isinstance(source, dict) else {}
    t = source.get("training") if isinstance(source.get("training"), dict) else {}
    raw = copy.deepcopy(raw_defaults(defaults_path))
    known, missing, notes = set(), [], []
    objective = t.get("objective", source.get("objective"))
    if objective in config_mod.OBJECTIVES:
        raw["reward"]["objective"] = objective
        known.add("reward.objective")
    else:
        missing.append("reward.objective")
    weights = t.get("reward_weights")
    # the five core terms, plus any optional term the run recorded (skillforge/rewards.py: recorded only when non-zero)
    if objective in config_mod.OBJECTIVES and isinstance(weights, dict) and set(config_mod.REWARD_TERMS) <= set(weights) <= set(config_mod.ALL_REWARD_TERMS) \
            and all(_number(v) for v in weights.values()):
        raw["reward"]["presets"][objective] = {k: float(weights[k]) for k in weights}
        known.update(f"reward.weights.{k}" for k in weights)
    else:
        missing.append("reward weights")
    for key, name in (("ent_coef", "ppo.ent_coef"), ("gamma", "ppo.gamma"), ("learning_rate", "ppo.learning_rate")):
        if _number(t.get(key)):
            raw["ppo"][key] = t[key]
            known.add(name)
        else:
            missing.append(name)
    mask = t.get("action_mask", source.get("action_mask"))
    if mask in config_mod.MASK_MODES:
        raw["mask"]["mode"] = mask
        known.add("mask.mode")
    else:
        missing.append("mask.mode")
    seed = t.get("seed", source.get("seed"))
    if isinstance(seed, int) and not isinstance(seed, bool) and seed >= 0:
        raw["train"]["seed"] = seed
        known.add("train.seed")
    else:
        missing.append("train.seed")
    if isinstance(budget, int) and budget >= 1:
        raw["train"]["total_timesteps"] = budget
        known.add("train.total_timesteps")
    try:
        cfg = config_mod.resolve(raw)
    except config_mod.ConfigError as e:
        return None, {}, missing, [f"the recovered settings do not form a valid configuration: {e}"]
    assumed = {k: v for k, v in leaves(cfg).items() if k not in known}
    if "train.total_timesteps" not in known:
        notes.append("the training budget is not recorded in the replay; the defaults file value is assumed")
    ts = source.get("timesteps")
    if isinstance(ts, int) and isinstance(budget, int) and ts != budget and source.get("checkpoint") == "final":
        notes.append(f"the replay's {ts:,} timesteps are the steps actually taken (training rounds up to whole "
                     f"rollouts), not the {budget:,}-step budget")
    return cfg, assumed, missing, notes


# ---- slim replay metadata --------------------------------------------------------------------------------------

def parse_replay(path):
    """Read lightweight metadata for a skillforge-replay/1 file.
    Uses a verified skillforge-replay-meta/1 sidecar when present and matching the replay's exact byte size and
    SHA-256; otherwise parses the full replay JSON cleanly without modifying the original recording."""
    sidecar = replay_meta.read_verified_sidecar(path)
    if sidecar is not None:
        return sidecar
    return replay_meta.extract_metadata(read_json(path))


def experiment_summary(x, parsed):
    """The embedded experiment record reduced to what the pages show: budgets, checkpoint identity, the aggregate evaluation
    of that checkpoint (never mixed up with the replay's single episode), file references and validation results."""
    t = x.get("training") if isinstance(x.get("training"), dict) else {}
    pol = x.get("policy") if isinstance(x.get("policy"), dict) else {}
    ev = x.get("evaluation") if isinstance(x.get("evaluation"), dict) else {}
    art = x.get("artifacts") if isinstance(x.get("artifacts"), dict) else {}
    problems = parsed.get("experiment_problems") or []
    ext = x.get("extensions") if isinstance(x.get("extensions"), dict) else {}
    return {"schema": clip(x.get("schema"), 60), "requested_budget": t.get("requested_budget"),
            "trained_timesteps": t.get("trained_timesteps"), "checkpoint_timesteps": t.get("checkpoint_timesteps"),
            "inherited_ppo_steps": t.get("inherited_ppo_steps"), "cumulative_ppo_steps": t.get("cumulative_ppo_steps"),
            "lineage_status": clip(t.get("lineage_status"), 20),
            "lineage": x.get("lineage") if isinstance(x.get("lineage"), dict) else (ext.get("lineage") if isinstance(ext.get("lineage"), dict) else None),
            "checkpoint_freq": t.get("checkpoint_freq"), "complete": t.get("complete"),
            "algorithm": clip(pol.get("algorithm"), 40), "observation": pol.get("observation") if isinstance(pol.get("observation"), dict) else None,
            "aggregate": None if problems else (ev.get("aggregate") if isinstance(ev.get("aggregate"), dict) else None),
            "aggregate_unavailable": clip(ev.get("aggregate_unavailable"), 200),
            "references": {"run": clip(art.get("run"), 200), "files": art.get("files") if isinstance(art.get("files"), dict) else {},
                           "model": art.get("model") if isinstance(art.get("model"), dict) else None},
            "extensions": sorted(clip(k, 40) for k in ext if isinstance(k, str))[:20],
            "problems": [clip(p, 300) for p in problems][:10], "warnings": [clip(p, 300) for p in (parsed.get("experiment_warnings") or [])][:10]}


def scoped_replay_url(owner, file):
    return f"/api/library/replay/{owner}/{file}"


def replay_summary(file, title, parsed, url):
    s = parsed.get("source") if isinstance(parsed.get("source"), dict) else {}
    o = parsed.get("outcome") if isinstance(parsed.get("outcome"), dict) else {}
    pellets = o.get("pellets_per_level") if isinstance(o.get("pellets_per_level"), list) else None
    ticks = o.get("level_clear_ticks") if isinstance(o.get("level_clear_ticks"), list) else []
    fetch_url = url.split("?replay_url=", 1)[1] if "?replay_url=" in url else f"/replays/{file}"
    engine = parsed.get("engine") if isinstance(parsed.get("engine"), dict) else {}
    cap = engine.get("max_episode_steps")
    exp_ev = ((parsed.get("experiment") or {}).get("evaluation") or {}) if isinstance(parsed.get("experiment"), dict) else {}
    ext_eval = bool(s.get("extended_evaluation") or exp_ev.get("extended"))
    cfg_cap = s.get("configured_max_episode_steps") or exp_ev.get("configured_max_episode_steps")
    reason = ("game_over" if o.get("terminated") is True else
              "time_limit" if o.get("truncated") is True and cap is not None and o.get("steps") == cap else
              "truncated" if o.get("truncated") is True else None)
    return {
        "file": file, "title": clip(title or parsed.get("title") or file, 300), "url": url, "kind": "single_episode",
        "recording_id": fetch_url, "fetch_url": fetch_url, "source_run": s.get("run"), "training": s.get("training"),
        "checkpoint": s.get("checkpoint"), "timesteps": s.get("timesteps"), "suite": s.get("suite"),
        "deterministic": s.get("deterministic"), "episode": s.get("episode"), "selected_by": s.get("selected_by"),
        "rank": s.get("rank"), "of": s.get("of"),
        "eval_seed": s.get("eval_seed"), "eval_hash": s.get("eval_hash"), "training_hash": s.get("training_hash"),
        "max_episode_steps": cap, "configured_max_episode_steps": cfg_cap, "extended_evaluation": ext_eval,
        "noop_start": parsed.get("noop_start"), "actions": parsed.get("n_actions"), "engine": parsed.get("engine"),
        "experiment": experiment_summary(parsed["experiment"], parsed) if parsed.get("experiment") else None,
        "outcome": {"score": o.get("score"), "levels_cleared": o.get("levels_cleared"), "level_clear_ticks": ticks,
                    "pellets_total": sum(pellets) if pellets is not None and all(_number(p) for p in pellets) else None, "pellets_per_level": pellets,
                    "deaths": o.get("deaths"), "steps": o.get("steps"), "game_ticks": o.get("game_ticks"),
                    "dots_eaten_final_level": o.get("dots_eaten_final_level"),
                    "terminated": o.get("terminated"), "truncated": o.get("truncated"), "termination_reason": o.get("termination_reason") or reason},
    }


def checkpoint_label(ck):
    return "final model" if ck == "final" else f"{fmt_steps(ck)} checkpoint" if isinstance(ck, int) else "unknown checkpoint"


def budget_options(entry, replay=None):
    """The training budgets offered when retraining from an entry. 'original' reproduces the experiment's settings;
    'checkpoint' (only when the replay's checkpoint timestep differs from the budget) trains a different experiment."""
    orig = entry.get("training_budget")
    if not isinstance(orig, int):
        return []
    opts = [{"key": "original", "timesteps": orig, "reproduces_original": True,
             "label": f"Original training budget ({fmt_steps(orig)})"}]
    ck = replay.get("checkpoint") if replay else None
    if isinstance(ck, int) and ck != orig:
        opts.append({"key": "checkpoint", "timesteps": ck, "reproduces_original": False,
                     "label": f"Train a new model for {fmt_steps(ck)} steps (the recorded checkpoint timestep)",
                     "note": f"Not the original experiment: its budget was {fmt_steps(orig)}, so its training hash differs, and "
                             f"the result is not the same model as the {fmt_steps(ck)} checkpoint of the original run."})
    return opts


# ---- the library -----------------------------------------------------------------------------------------------

EVAL_FILE_RE = re.compile(r"^eval_([A-Za-z0-9._-]+?)(?:__([A-Za-z0-9_-]+))?\.json$")


def _replay_eval_hash_matches(replay_eval_hash, cfg, meta, replay_max_steps=None):
    """True when a replay's eval_hash matches the owning model's default evaluation protocol or a valid
    evaluation-only extended episode step limit for the same model configuration."""
    stored_eh = (meta or {}).get("eval_hash") if isinstance(meta, dict) else None
    if not replay_eval_hash:
        return True
    if stored_eh and replay_eval_hash == stored_eh:
        return True
    if isinstance(cfg, dict) and isinstance(replay_max_steps, int) and not isinstance(replay_max_steps, bool) and replay_max_steps >= 1:
        try:
            if replay_eval_hash == config_mod.eval_hash(cfg, max_episode_steps=replay_max_steps):
                return True
        except (KeyError, TypeError, ValueError):
            pass
    return not stored_eh


def standalone_evaluations(d):
    """Repeated standalone evaluations (eval_<label>.json and eval_<label>__<eval_id>.json) in run directory `d`, newest first."""
    if not d or not os.path.isdir(d):
        return []
    cfg = cached(os.path.join(d, "config.json"), read_json)
    run_configured_steps = get_path(cfg, "env.max_episode_steps") if isinstance(cfg, dict) else None
    out = []
    for f in sorted(os.listdir(d)):
        m = EVAL_FILE_RE.match(f)
        if not m:
            continue
        p = os.path.join(d, f)
        if not os.path.isfile(p):
            continue
        rec = cached(p, read_json)
        if not isinstance(rec, dict) or not isinstance(rec.get("suites"), dict):
            continue
        suites = {}
        for sname, sdata in rec["suites"].items():
            if isinstance(sdata, dict) and isinstance(sdata.get("summary"), dict):
                sm = dict(sdata["summary"])
                eps = sdata.get("episodes") if isinstance(sdata.get("episodes"), list) else None
                if eps and "truncated_episodes" not in sm:
                    trunc = sum(1 for ep in eps if isinstance(ep, dict) and ep.get("truncated"))
                    sm["truncated_episodes"] = trunc
                    sm["natural_end_episodes"] = len(eps) - trunc
                    sm["natural_end_rate"] = (len(eps) - trunc) / len(eps)
                    if "truncated_rate" not in sm:
                        sm["truncated_rate"] = trunc / len(eps)
                suites[sname] = sm
        mp = rec.get("model_provenance") if isinstance(rec.get("model_provenance"), dict) else None
        ep_proto = rec.get("eval_protocol") if isinstance(rec.get("eval_protocol"), dict) else None
        eff_steps = rec.get("max_episode_steps")
        if eff_steps is None and ep_proto is not None:
            eff_steps = ep_proto.get("max_episode_steps")
        if eff_steps is None:
            eff_steps = run_configured_steps
        cfg_steps = rec.get("configured_max_episode_steps")
        if cfg_steps is None:
            cfg_steps = run_configured_steps
        extended = bool(rec.get("extended_evaluation")) if "extended_evaluation" in rec else (
            eff_steps is not None and cfg_steps is not None and int(eff_steps) != int(cfg_steps)
        )
        run_suites = [s["name"] for s in (get_path(cfg, "eval.suites") or []) if isinstance(s, dict) and "name" in s] if isinstance(cfg, dict) else []
        selected_suites = rec.get("selected_suites") if isinstance(rec.get("selected_suites"), list) else list(suites.keys())
        configured_suites = rec.get("configured_suites") if isinstance(rec.get("configured_suites"), list) else (run_suites or list(suites.keys()))
        partial = bool(rec.get("partial_evaluation")) if "partial_evaluation" in rec else (
            bool(configured_suites) and set(selected_suites) != set(configured_suites)
        )
        out.append({
            "file": f,
            "evaluation_id": rec.get("evaluation_id") or m.group(2) or f[:-5],
            "label": rec.get("label") or m.group(1),
            "timesteps": rec.get("timesteps"),
            "created": rec.get("created"),
            "policy": rec.get("policy"),
            "eval_hash": rec.get("eval_hash"),
            "training_hash": rec.get("training_hash"),
            "eval_protocol": ep_proto,
            "max_episode_steps": eff_steps,
            "configured_max_episode_steps": cfg_steps,
            "extended_evaluation": extended,
            "selected_suites": selected_suites,
            "configured_suites": configured_suites,
            "partial_evaluation": partial,
            "suite_eval_hashes": rec.get("suite_eval_hashes"),
            "recorded_replays": portable(rec.get("recorded_replays")) if isinstance(rec.get("recorded_replays"), dict) else None,
            "model_provenance": mp,
            "suites": suites,
            "bytes": os.path.getsize(p),
        })
    out.sort(key=lambda r: (r.get("created") or "", r["file"]), reverse=True)
    return out


def read_evaluation_records(path):
    """Completed records from evals.jsonl, retaining the original episode evidence."""
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    records.append(json.loads(line))
                except ValueError:
                    continue  # an interrupted evaluation may leave an incomplete last line
    return records


def evaluation_episode_history(folder, configured_steps, standalone):
    """One identifiable evaluation per saved record, never pooling checkpoints or protocols."""
    history = []

    def add(rec, identity, source, file, metadata):
        if not isinstance(rec, dict) or not isinstance(rec.get("suites"), dict):
            return
        suites = {name: body["episodes"] for name, body in rec["suites"].items()
                  if isinstance(body, dict) and isinstance(body.get("episodes"), list) and body["episodes"]}
        if not suites:
            return
        protocol = rec["eval_protocol"] if isinstance(rec.get("eval_protocol"), dict) else {}
        history.append({"id": identity, "source": source, "file": file,
                        "label": metadata.get("label"), "timesteps": metadata.get("timesteps"),
                        "evaluation_id": metadata.get("evaluation_id"), "created": metadata.get("created"),
                        "eval_hash": metadata.get("eval_hash"), "suite_eval_hashes": metadata.get("suite_eval_hashes"),
                        "max_episode_steps": metadata.get("max_episode_steps") or protocol.get("max_episode_steps") or configured_steps,
                        "configured_max_episode_steps": metadata.get("configured_max_episode_steps") or configured_steps,
                        "extended_evaluation": metadata.get("extended_evaluation"), "suites": suites})

    for i, rec in enumerate(cached(os.path.join(folder, "evals.jsonl"), read_evaluation_records) or []):
        add(rec, f"periodic:{i}", "periodic", "evals.jsonl", rec)
    for ev in standalone:
        file = ev["file"]
        add(cached(os.path.join(folder, file), read_json), f"standalone:{file}", "standalone", file, ev)
    return history


def read_recording_action_usage(path):
    """Exact counts from one recording; distinguish executed moves from actual policy decisions."""
    d = read_json(path)
    if not isinstance(d, dict) or d.get("format") != FORMAT_REPLAY:
        return None
    actions = d.get("actions")
    primitive_names = ["noop", "up", "down", "left", "right"]
    def counts(values, names):
        if not isinstance(values, list) or not values or not all(type(a) is int and 0 <= a < len(names) for a in values):
            return None
        c = collections.Counter(values)
        return {name: c[i] for i, name in enumerate(names)}

    executed = counts(actions, primitive_names)
    if executed is None:
        return None
    telemetry = d["telemetry"] if isinstance(d.get("telemetry"), dict) else {}
    hybrid = telemetry.get("hybrid") or d.get("hybrid") or {}
    if not isinstance(hybrid, dict):
        hybrid = {}
    decisions = telemetry.get("decisions", hybrid.get("selected"))
    action_map = hybrid.get("action_map")
    selected = None
    if (isinstance(action_map, list) and len(action_map) > len(primitive_names) and
            all(isinstance(n, str) and n for n in action_map) and len(set(action_map)) == len(action_map) and
            action_map[:5] == primitive_names and isinstance(decisions, list) and len(decisions) == len(actions)):
        option_steps = telemetry.get("option_step")
        if option_steps is not None:
            # The recording repeats the decision for every step of an option. Count only its start.
            if (isinstance(option_steps, list) and len(option_steps) == len(actions) and option_steps[0] == 0 and
                    all(type(step) is int and step >= 0 and (step == 0 or
                        (i > 0 and step == option_steps[i - 1] + 1 and decisions[i] == decisions[i - 1]))
                        for i, step in enumerate(option_steps))):
                selected = counts([a for a, step in zip(decisions, option_steps) if step == 0], action_map)
        elif hybrid.get("steps_per_selection") == 1 or ("selected" in hybrid and "decisions" not in telemetry):
            selected = counts(decisions, action_map)
    return {"executed": executed, "decisions": selected}


def effective_lifecycle(d, *, is_active=False, has_summary=False):
    """Resolve lifecycle state for a run directory `d` (checking pipeline root if `d` is `<pipeline>/ppo`)."""
    if not d:
        return None
    proot = pipeline_root(d)
    if proot:
        has_ps = has_summary or os.path.isfile(os.path.join(proot, "pipeline_summary.json"))
        lc = lifecycle_mod.effective_state(proot, is_active_job=is_active, has_summary=has_ps)
        if lc is not None:
            return lc
    return lifecycle_mod.effective_state(d, is_active_job=is_active, has_summary=has_summary)


def status_from_lifecycle(lc, *, is_active=False, has_summary=False):
    """Map lifecycle state to Lab run status ('finished' | 'running' | 'failed' | 'cancelled' | 'interrupted' | 'incomplete')."""
    if has_summary:
        return "finished"
    if is_active:
        return "running"
    if isinstance(lc, dict):
        st = lc.get("status")
        if st == "completed":
            return "finished"
        if st in ("running", "failed", "cancelled", "interrupted"):
            return st
    return "incomplete"


class Library:
    """The experiment catalogue over a set of directories (defaults: this repository). running: a callable returning
    the names of runs being trained right now."""

    def __init__(self, runs_dir=None, replay_dir=None, examples_dir=None, import_dir=None, running=None, defaults_path=None, reference_dir=None, sources=None):
        self.runs_dir = runs_dir if runs_dir is not None else RUNS_DIR
        # reference_runs/ sits next to runs/ (a test's temporary runs folder therefore has none)
        self.reference_dir = reference_dir if reference_dir is not None else (REFERENCE_DIR if runs_dir is None else os.path.join(os.path.dirname(os.path.abspath(runs_dir)), "reference_runs"))
        self.replay_dir = replay_dir if replay_dir is not None else REPLAY_DIR
        self.examples_dir = examples_dir if examples_dir is not None else EXAMPLES_DIR
        self.import_dir = import_dir if import_dir is not None else os.path.join(self.runs_dir, "_library", "imported")
        self.running = running or (lambda: set())
        self.defaults_path = defaults_path
        self.sources = tuple(s for s in SOURCES if sources is None or s in sources)
        self.problems = []                                    # files that were skipped, with the reason

    # -- replays ------------------------------------------------------------------------------------------------

    def replay_index(self, bundled_only=False):
        """[(file, title, parsed)] for the replays listed in the replay index (index.json, the bundled examples) and, unless bundled_only,
        in index.local.json (this machine's recordings, git-ignored); unreadable ones are skipped."""
        entries = []
        for name in ("index.json",) + (() if bundled_only else (LOCAL_REPLAY_INDEX,)):
            index = cached(os.path.join(self.replay_dir, name), read_json)
            entries += (index or {}).get("replays", []) if isinstance(index, dict) else []
        out = []
        seen = set()
        for e in entries:
            f = e.get("file") if isinstance(e, dict) else None
            if not isinstance(f, str) or not FILE_RE.match(f) or f in seen:
                continue
            parsed = cached(os.path.join(self.replay_dir, f), parse_replay)
            if parsed is None:
                self.problems.append(f"replay {f} is missing or not a valid replay")
                continue
            out.append((f, e.get("title"), parsed))
            seen.add(f)
        return out

    # -- shared pieces ------------------------------------------------------------------------------------------

    def _notable(self, cfg):
        """Training settings that differ from the current defaults, excluding reward, seed, budget and masking."""
        if not cfg:
            return []
        defaults = raw_defaults(self.defaults_path)
        out = []
        for key, value in leaves({s: cfg.get(s) for s in ("env", "ppo", "policy", "normalize", "train") if s in cfg}).items():
            if key in ("train.total_timesteps", "train.seed", "train.checkpoint_freq"):
                continue
            default = get_path(defaults, key)
            if default is not None and default != value:
                out.append({"key": key, "value": value, "default": default})
        return out

    def _artifacts(self, d, replays, model=None, checkpoints=None, standalone=None):
        has = lambda f: os.path.exists(os.path.join(d, f)) if d else False
        hist = cached(os.path.join(d, "eval_history.csv"), read_history) if d else None
        if checkpoints is None:
            checkpoints = []
            ck_dir = os.path.join(d, "checkpoints") if d else None
            if ck_dir and os.path.isdir(ck_dir):
                checkpoints = sorted(int(m.group(1)) for f in os.listdir(ck_dir) if (m := CHECKPOINT_RE.match(f)))
        if standalone is None:
            standalone = standalone_evaluations(d) if d and os.path.isdir(d) else []
        files = []
        if d and os.path.isdir(d):
            for name, kind, export in (("config.json", "configuration", "default"), ("meta.json", "provenance", "default"),
                                       ("train_summary.json", "training summary", "default"), ("eval_history.csv", "evaluation history", "default"),
                                       ("evals.jsonl", "evaluation records", "optional"), ("progress.csv", "training log", "not exported"),
                                       ("model.zip", "final model", "optional (weights)"),
                                       ("hybrid_eval.jsonl", "hybrid evaluation records", "optional"),
                                       ("hybrid_telemetry.json", "skill usage telemetry", "optional")):
                if has(name):
                    files.append({"name": name, "bytes": os.path.getsize(os.path.join(d, name)), "kind": kind, "export": export})
            for n in checkpoints:
                p = os.path.join(d, "checkpoints", f"model_{n}_steps.zip")
                if os.path.isfile(p):
                    files.append({"name": f"checkpoints/model_{n}_steps.zip", "bytes": os.path.getsize(p), "kind": "checkpoint", "export": "optional (weights)"})
            for ev in standalone:
                files.append({"name": ev["file"], "bytes": ev["bytes"], "kind": "standalone evaluation", "export": "optional"})
        standalone_count = len(standalone)
        return {"files": files, "config": has("config.json"), "meta": has("meta.json"), "model": has("model.zip") if model is None else model,
                "checkpoints": checkpoints, "training_progress": has("progress.csv"),
                "evaluation_history": bool(hist and hist["rows"]), "standalone_evaluations": standalone_count,
                "training_summary": has("train_summary.json"),
                "replays": len(replays), "live": has("live.json")}

    def _header(self, cfg, meta, summary, name, source, entry_id):
        reward = (cfg or {}).get("reward") or {}
        mask = config_mod.mask_mode(cfg) if cfg and isinstance(cfg.get("mask", {}), dict) else None
        budget = get_path(cfg, "train.total_timesteps") if cfg else None
        ent = get_path(cfg, "ppo.ent_coef") if cfg else None
        return {
            "format": FORMAT_ENTRY, "id": entry_id, "source": source, "name": name, "environment": "pacman",
            "objective": reward.get("objective", (meta or {}).get("objective")),
            "weights": reward.get("weights"), "seed": get_path(cfg, "train.seed") if cfg else (meta or {}).get("seed"),
            "training_budget": budget if isinstance(budget, int) else None,
            "ent_coef": ent if isinstance(ent, (int, float)) and not isinstance(ent, bool) else None,
            "n_envs": get_path(cfg, "train.n_envs") if cfg else None,
            "algorithm": (meta or {}).get("algorithm") or (("MaskablePPO" if mask == "stationary" else "PPO") if mask else None),
            "action_mask": mask or (meta or {}).get("action_mask"),
            "timesteps_done": (summary or {}).get("total_timesteps"),
        }

    def _provenance(self, meta, status, replays, export=None, imported=None, original_name=None):
        meta = meta if isinstance(meta, dict) else {}
        engine = next((r["engine"] for r in replays if isinstance(r.get("engine"), dict)), None)
        ck = next((r for r in replays if r.get("checkpoint") is not None), None)
        ckx = (ck or {}).get("experiment") or {}
        versions = {k: clip(meta.get(k), 60) for k in ("python", "torch", "stable_baselines3", "sb3_contrib", "gymnasium", "numpy")
                    if meta.get(k) is not None}
        prov = {
            "original_name": clip(original_name, 200), "git_commit": clip(meta.get("git_commit"), 64),
            "git_dirty": meta.get("git_dirty") if isinstance(meta.get("git_dirty"), bool) else None,
            "versions": versions or None, "started": clip(meta.get("started"), 40),
            "native_library_sha256": clip(meta.get("native_library_sha256") or (engine or {}).get("native_library_sha256"), 80),
            "engine": ({k: engine.get(k) for k in ("engine_source_sha256", "native_library_sha256", "frame_skip", "max_episode_steps", "collision_mode")
                        if k != "collision_mode" or engine.get(k) is not None}
                       if engine else None),
            "checkpoint": ({"checkpoint": ck["checkpoint"], "timesteps": ck["timesteps"], "trained_timesteps": ckx.get("trained_timesteps"),
                            "requested_budget": ckx.get("requested_budget")} if ck else None),
            "export": export, "import": imported,
        }
        prov["unavailable"] = [k for k in ("git_commit", "versions", "started", "engine", "checkpoint", "export", "import")
                               if prov[k] is None]
        return prov

    def _finish(self, e, cfg, cs, replays, artifacts, meta, summary, hist, extra_prov=None, run_dir=None, standalone=None):
        e.update({"config_status": cs, "artifacts": artifacts, "replays": replays, "notable": self._notable(cfg),
                  "hashes": {"training": cs["training_hash"]["computed"], "evaluation": cs["eval_hash"]["computed"],
                             "stored_training": cs["training_hash"]["stored"], "stored_evaluation": cs["eval_hash"]["stored"]},
                  "has_config": cfg is not None})
        e["provenance"] = self._provenance(meta, e.get("status"), replays, **(extra_prov or {}))
        e["hybrid"] = hybrid_summary(cfg, meta)
        e["classification"] = model_class.classify(cfg, meta, e.get("algorithm"))
        for r in replays:
            r["owner_id"] = e["id"]
            r["owner_name"] = e["name"]
            r_steps = r.get("max_episode_steps") or (r.get("engine") or {}).get("max_episode_steps")
            th_ok = bool(r.get("training_hash") and (meta or {}).get("training_hash") and r["training_hash"] == (meta or {}).get("training_hash"))
            eh_ok = bool(r.get("eval_hash") and _replay_eval_hash_matches(r["eval_hash"], cfg, meta, replay_max_steps=r_steps))
            verified = bool(cfg and cs["verification"] != "mismatch" and th_ok and eh_ok)
            if verified:
                r["classification"] = e["classification"]
                r["classification_source"] = (
                    "matching owner training and extended evaluation hashes"
                    if r.get("extended_evaluation") else "matching owner training and evaluation hashes"
                )
            if r.get("selected_by") == "max_score" and r.get("checkpoint") == "final" and verified and not r.get("extended_evaluation"):
                best = (((summary or {}).get("final_eval") or {}).get(r.get("suite")) or {}).get("score") or {}
                score = r["outcome"].get("score")
                if _number(score) and _number(best.get("max")) and score != best["max"]:
                    r["metadata_notes"] = [f"Recorded selection is max_score, but the saved final evaluation maximum is {best['max']:,} (recording: {score:,})."]
        lin = None
        if run_dir and os.path.isdir(run_dir):
            lin = lineage_mod.for_run(run_dir, current_steps=e.get("timesteps_done"))
        elif isinstance(meta, dict) and isinstance(meta.get("lineage"), dict):
            lin = meta["lineage"]
        else:
            lin = next((r["experiment"]["lineage"] for r in replays if isinstance((r.get("experiment") or {}).get("lineage"), dict)), None)
        e["lineage"] = lineage_mod.compact(lin)
        # Engine collision mode: "strict" when configured or recorded in meta/replays/lineage, else "legacy"
        cm = ("strict" if (config_mod.collision_mode(cfg) == "strict"
                           or (isinstance(meta, dict) and meta.get("collision_mode") == "strict")
                           or any(isinstance(r.get("engine"), dict) and r["engine"].get("collision_mode") == "strict" for r in replays)
                           or (isinstance(lin, dict) and lin.get("collision_mode") == "strict"))
              else "legacy")
        e["collision_mode"] = cm
        e["pipeline"] = pipeline_info(run_dir)
        e["max_episode_steps"] = get_path(cfg, "env.max_episode_steps") if isinstance(cfg, dict) else None
        if standalone is None:
            standalone = standalone_evaluations(run_dir) if run_dir and os.path.isdir(run_dir) else []
        e["standalone_evaluations"] = standalone
        e["_detail"] = {"config": cfg, "meta": meta, "summary": summary, "history": hist, "lineage": lin,
                        "standalone_evaluations": standalone, "lifecycle": e.get("lifecycle")}
        return e

    # -- bundled ------------------------------------------------------------------------------------------------

    def bundled(self):
        groups = {}
        for f, title, parsed in self.replay_index(bundled_only=True):
            s = parsed.get("source") if isinstance(parsed.get("source"), dict) else {}
            run = s.get("run") if isinstance(s.get("run"), str) and NAME_RE.match(s["run"]) else f[:-5]
            groups.setdefault(run, []).append((f, title, parsed))
        out = []
        for run, items in groups.items():
            # Replays recorded with embedded experiment metadata of a run that exists locally belong to that local run
            # (shown there); only replays that carry their own configuration (or have a stored sidecar) stand alone.
            has_sidecar = os.path.isfile(os.path.join(self.examples_dir, f"{run}.json"))
            if not has_sidecar and all(p.get("experiment") for _, _, p in items) and \
                    os.path.isfile(os.path.join(self.runs_dir, run, "config.json")):
                continue
            replays = [replay_summary(f, t, p, f"/replay.html?replay={f}") for f, t, p in items]
            first = items[0][2]["source"] if isinstance(items[0][2].get("source"), dict) else {}
            side = cached(os.path.join(self.examples_dir, f"{run}.json"), read_json)
            if isinstance(side, dict) and side.get("format") == FORMAT_EXAMPLE and isinstance(side.get("config"), dict):
                cfg = side["config"]
                src = side.get("config_source") if isinstance(side.get("config_source"), dict) else {}
                kind = src.get("kind") if src.get("kind") in ("original", "bundled", "reconstructed", "partial") else "bundled"
                cs = config_status(cfg, kind, src.get("detail") or "configs/examples sidecar",
                                   first.get("training_hash") or (side.get("hashes") or {}).get("training"),
                                   first.get("eval_hash") or (side.get("hashes") or {}).get("evaluation"),
                                   assumed=side.get("reconstruction", {}).get("assumed") if kind != "original" else None,
                                   notes=[n for n in (side.get("notes") or []) if not str(n).startswith("The training hash covers")])
                cs["reconstruction"] = side.get("reconstruction")
                cs["sidecar"] = os.path.relpath(os.path.join(self.examples_dir, f"{run}.json"), ROOT).replace(os.sep, "/")
                meta = side.get("provenance")
            elif (emb := next((p["experiment"] for _, _, p in items if p.get("experiment") and not p["experiment_problems"]
                               and isinstance(p["experiment"].get("config"), dict)), None)) is not None:
                cfg = emb["config"]
                src = emb.get("config_source") if isinstance(emb.get("config_source"), dict) else {}
                h = emb.get("hashes") if isinstance(emb.get("hashes"), dict) else {}
                cs = config_status(cfg, "bundled", f"embedded in the replay: copy of {clip(src.get('from'), 120) or 'the run config.json'}"
                                   f" (sha256 {str(src.get('sha256'))[:12]})", h.get("training") or first.get("training_hash"),
                                   h.get("evaluation") or first.get("eval_hash"))
                meta = emb.get("provenance") if isinstance(emb.get("provenance"), dict) else None
            else:
                cfg, assumed, missing, notes = reconstruct_config(first, budget=None, defaults_path=self.defaults_path)
                kind = "partial" if missing else "reconstructed"
                notes = notes + ["no configs/examples sidecar for this run: rebuilt from the replay metadata and the current "
                                 "configs/default.toml, so a later change to the defaults changes this reconstruction. Run "
                                 "`python -m lab.library freeze` to store a complete configuration."]
                cs = config_status(cfg, kind, "replay metadata + configs/default.toml", first.get("training_hash"),
                                   first.get("eval_hash"), assumed=assumed, missing=missing, notes=notes)
                meta = None
            bev = self._bundled_evaluation(run, cs)
            summary = bev["summary"] if bev else None
            hist = bev["history"] if bev else None
            e = self._header(cfg, meta, summary, "", "bundled", f"bundled:{run}")
            e["name"] = self.display_name(e, cfg)
            e["status"] = "finished" if summary else "replay_only"
            e["original_run"] = run
            e["suites"] = [s.get("name") for s in get_path(cfg, "eval.suites") or [] if isinstance(s, dict)]
            e["bundled_evaluation"] = bev["info"] if bev else None
            art = self._artifacts(None, replays, model=False, checkpoints=[])
            art["config"] = cfg is not None
            if bev:
                art["evaluation_history"] = bool(hist and hist["rows"])
                art["training_summary"] = True
                art["files"] = [{"name": bev["info"]["file"], "bytes": bev["info"]["bytes"], "kind": "bundled evaluation (aggregate)",
                                 "export": "default"}]
            ent = self._finish(e, cfg, cs, replays, art, meta, summary, hist, extra_prov={"original_name": run})
            ent["_detail"]["evaluation_records"] = bev["records"] if bev else None
            ent["_detail"]["history_csv"] = bev["csv"] if bev else None
            out.append(ent)
        return out

    def _bundled_evaluation(self, run, cs):
        """The lightweight evaluation of the original run stored with a bundled example (configs/examples/<run>.evaluation.json):
        training summary, evaluation history and per-checkpoint suite summaries, copied from the run's own files. Per-episode
        results, training logs and model weights are not part of it. None when absent or inconsistent with the configuration."""
        path = os.path.join(self.examples_dir, f"{run}.evaluation.json")
        ev = cached(path, read_json)
        if ev is None:
            return None
        try:
            if ev.get("format") != EVALUATION_FORMAT or ev.get("run") != run or not isinstance(ev.get("train_summary"), dict) \
                    or not isinstance(ev.get("records"), list):
                raise ValueError("unrecognised layout")
            history = parse_history(ev["eval_history_csv"])
            for rec in ev["records"]:
                for key, got in (("training_hash", cs["training_hash"]["stored"]), ("eval_hash", cs["eval_hash"]["stored"])):
                    if rec.get(key) is not None and got is not None and rec[key] != got:
                        raise ValueError(f"record {rec.get('label')} has a different {key} than the example's configuration")
            labels = [str(r.get("label")) for r in ev["records"]]
            if [str(r["label"]) for r in history["rows"]] != labels:
                raise ValueError("the history and the evaluation records list different checkpoints")
        except (ValueError, KeyError, TypeError) as exc:
            self.problems.append(f"{os.path.basename(path)} ignored: {exc}")
            return None
        src = ev.get("source") if isinstance(ev.get("source"), dict) else {}
        return {"summary": ev["train_summary"], "history": history, "records": ev["records"], "csv": ev["eval_history_csv"],
                "info": {"file": os.path.relpath(path, ROOT).replace(os.sep, "/") if path.startswith(ROOT) else os.path.basename(path),
                         "bytes": os.path.getsize(path), "created": clip(ev.get("created"), 20),
                         "source_files": src.get("files") if isinstance(src.get("files"), dict) else {},
                         "omitted": [clip(x, 120) for x in (src.get("omitted") or [])][:10], "records": len(ev["records"])}}

    def display_name(self, entry, cfg):
        parts = [f"seed {entry['seed']}"]
        ent = get_path(cfg, "ppo.ent_coef") if cfg else None
        default_ent = get_path(raw_defaults(self.defaults_path), "ppo.ent_coef")
        if ent is not None and ent != default_ent:
            parts.append(f"entropy coefficient {ent:g}")
        return f"{str(entry['objective']).capitalize()} — " + ", ".join(parts)

    def examples(self):
        """One row per bundled replay: the compact list shown on the Lab page."""
        rows = []
        for e in self.bundled():
            for r in e["replays"]:
                rows.append({
                    "id": e["id"], "replay_file": r["file"], "name": f"{e['name']}, {checkpoint_label(r['checkpoint'])}",
                    "objective": e["objective"], "seed": e["seed"], "training_budget": e["training_budget"],
                    "checkpoint": r["checkpoint"], "recorded_timesteps": r["timesteps"], "notable": e["notable"],
                    "action_mask": e["action_mask"], "replay": r, "config_status": e["config_status"],
                    "budgets": budget_options(e, r), "can_load": e["has_config"], "watch_url": r["url"],
                    "details_url": f"/library.html?id={e['id']}&replay={r['file']}", "ent_coef": get_path(e["_detail"]["config"], "ppo.ent_coef"),
                })
        return rows

    # -- local --------------------------------------------------------------------------------------------------

    def _run_replays(self, run, folder=None):
        out = []
        meta = cached(os.path.join(folder, "meta.json"), read_json) if folder else None
        meta = meta if isinstance(meta, dict) else {}
        cfg = cached(os.path.join(folder, "config.json"), read_json) if folder else None
        cfg = cfg if isinstance(cfg, dict) else None
        owned_path = "runs/" + os.path.relpath(folder, self.runs_dir).replace(os.sep, "/") + "/config.json" if folder else None
        actual_path = os.path.relpath(os.path.join(folder, "config.json"), ROOT).replace(os.sep, "/") if folder else None
        for f, title, parsed in self.replay_index():
            s = parsed.get("source")
            if not isinstance(s, dict):
                continue
            training = s.get("training") if isinstance(s.get("training"), dict) else {}
            recorded_path = str(training.get("from") or "").replace("\\", "/")
            path_matches = owned_path and (recorded_path in (owned_path, actual_path) or recorded_path.endswith("/" + owned_path))
            owner_matches = path_matches if recorded_path and folder else s.get("run") == run
            th_mismatch = bool(meta.get("training_hash") and s.get("training_hash") and meta["training_hash"] != s["training_hash"])
            eng = parsed.get("engine") if isinstance(parsed.get("engine"), dict) else {}
            r_steps = s.get("max_episode_steps") if isinstance(s.get("max_episode_steps"), int) else eng.get("max_episode_steps")
            eh_matches = _replay_eval_hash_matches(s.get("eval_hash"), cfg, meta, replay_max_steps=r_steps)
            if owner_matches and not th_mismatch and eh_matches:
                out.append(replay_summary(f, title, parsed, f"/replay.html?replay={f}"))
        return out

    def _folder_replays(self, folder, owner):
        out = []
        rdir = os.path.join(folder, "replays")
        if os.path.isdir(rdir):
            for f in sorted(os.listdir(rdir)):
                parsed = FILE_RE.match(f) and cached(os.path.join(rdir, f), parse_replay)
                if parsed:
                    out.append(replay_summary(f, parsed.get("title"), parsed, f"/replay.html?replay_url={scoped_replay_url(owner, f)}"))
        return out

    def local(self):
        out = []
        if not os.path.isdir(self.runs_dir):
            return out
        running = set(self.running())
        for name in sorted(os.listdir(self.runs_dir)):
            if name[0] in "_." or not NAME_RE.match(name) or not os.path.isdir(os.path.join(self.runs_dir, name)):
                continue
            top_dir = os.path.join(self.runs_dir, name)
            d = run_folder(self.runs_dir, name)                 # runs/<name>, or the PPO stage of a hybrid BC->PPO pipeline run
            cfg = cached(os.path.join(d, "config.json"), read_json)
            if isinstance(cfg, dict) and isinstance(cfg.get("train"), dict) and isinstance(cfg.get("reward"), dict):
                out.append(self._run_dir_entry(f"local:{name}", "local", name, d, cfg, running=running,
                                               replays=self._folder_replays(d, f"local:{name}") + self._run_replays(name, d)))
            elif os.path.isfile(os.path.join(top_dir, "pipeline_config.json")):
                out.append(self._pipeline_only_entry(name, top_dir, running=running))
        out.sort(key=lambda e: e["provenance"].get("started") or (e.get("lifecycle") or {}).get("started_at") or "", reverse=True)
        return out

    def _pipeline_only_entry(self, name, top_dir, running=()):
        """Entry for a hybrid BC->PPO pipeline run whose PPO stage has not written ppo/config.json yet
        (e.g., running, failed, cancelled, or interrupted during demos or BC)."""
        pc = cached(os.path.join(top_dir, "pipeline_config.json"), read_json) or {}
        bc_dir = os.path.join(top_dir, "bc")
        bc_meta = cached(os.path.join(bc_dir, "meta.json"), read_json) if os.path.isdir(bc_dir) else None
        bc_cfg = cached(os.path.join(bc_dir, "config.json"), read_json) if os.path.isdir(bc_dir) else None
        pipe = pc.get("pipeline") if isinstance(pc.get("pipeline"), dict) else {}
        ppo = pc.get("ppo") if isinstance(pc.get("ppo"), dict) else {}
        has_ps = os.path.isfile(os.path.join(top_dir, "pipeline_summary.json"))
        lc = lifecycle_mod.effective_state(top_dir, is_active_job=(name in running), has_summary=has_ps)
        st = status_from_lifecycle(lc, is_active=(name in running), has_summary=has_ps)
        cs = config_status(bc_cfg if isinstance(bc_cfg, dict) else None, "original",
                           f"runs/{name}/pipeline_config.json",
                           (bc_meta or {}).get("training_hash"), (bc_meta or {}).get("eval_hash"))
        e = {
            "format": FORMAT_ENTRY, "id": f"local:{name}", "source": "local", "name": name, "environment": "pacman",
            "objective": pipe.get("objective"), "weights": (pc.get("reward") or {}).get("weights"),
            "seed": ppo.get("seed"), "training_budget": ppo.get("total_timesteps"),
            "ent_coef": ppo.get("ent_coef"), "n_envs": ppo.get("n_envs"),
            "algorithm": "MaskablePPO" if pipe.get("mask_mode") == "stationary" else "PPO",
            "action_mask": pipe.get("mask_mode"), "timesteps_done": 0,
            "status": st, "suites": [], "started": (lc or {}).get("started_at") or (bc_meta or {}).get("started"),
            "folder": f"runs/{name}", "lifecycle": lc,
        }
        files = []
        for rel, kind in (("pipeline_config.json", "pipeline configuration"), ("lifecycle.json", "lifecycle state"),
                          ("pipeline_status.json", "pipeline progress"), ("demos/meta.json", "demonstrations metadata"),
                          ("demos/demos.npz", "demonstrations dataset"), ("bc/config.json", "BC configuration"),
                          ("bc/meta.json", "BC provenance"), ("bc/model.zip", "BC model")):
            p = os.path.join(top_dir, *rel.split("/"))
            if os.path.isfile(p):
                files.append({"name": rel, "bytes": os.path.getsize(p), "kind": kind, "export": "not exported"})
        art = {"files": files, "config": False, "meta": isinstance(bc_meta, dict), "model": os.path.isfile(os.path.join(bc_dir, "model.zip")),
               "checkpoints": [], "training_progress": False, "evaluation_history": False, "standalone_evaluations": 0,
               "training_summary": False, "replays": 0, "live": False}
        e = self._finish(e, bc_cfg if isinstance(bc_cfg, dict) else None, cs, [], art, bc_meta, None, None,
                         extra_prov={"original_name": name}, run_dir=top_dir)
        e["collision_mode"] = pipe.get("collision_mode") or e.get("collision_mode") or "legacy"
        e["lifecycle"] = lc
        e["_detail"]["lifecycle"] = lc
        e["_detail"]["pipeline_config"] = pc
        return e

    def reference(self):
        """Tracked reference runs (reference_runs/<name>): the same experiment folders as runs/, listed as source "reference" and never modified
        by the Lab. A local run of the same name is a separate experiment (id local:<name>)."""
        out = []
        if not os.path.isdir(self.reference_dir):
            return out
        for name in sorted(os.listdir(self.reference_dir)):
            if name[0] in "_." or not NAME_RE.match(name) or not os.path.isdir(os.path.join(self.reference_dir, name)):
                continue
            d = run_folder(self.reference_dir, name)
            cfg = cached(os.path.join(d, "config.json"), read_json)
            if not isinstance(cfg, dict) or not isinstance(cfg.get("train"), dict) or not isinstance(cfg.get("reward"), dict):
                continue
            replays = self._folder_replays(d, f"reference:{name}")
            e = self._run_dir_entry(f"reference:{name}", "reference", name, d, cfg, replays=replays)
            e["read_only"] = True
            out.append(e)
        out.sort(key=lambda e: e["provenance"].get("started") or "", reverse=True)
        return out

    def _run_dir_entry(self, entry_id, source, name, d, cfg, running=(), replays=(), exp=None, imported=None):
        is_active = (source == "local" and name in running)
        replays = list(replays)
        meta = cached(os.path.join(d, "meta.json"), read_json)
        meta = meta if isinstance(meta, dict) else None
        summary = cached(os.path.join(d, "train_summary.json"), read_json)
        hist = cached(os.path.join(d, "eval_history.csv"), read_history)
        if source in ("local", "reference"):
            base, top = (self.runs_dir, "runs") if source == "local" else (self.reference_dir, "reference_runs")
            cs = config_status(cfg, "original", "%s/%s/config.json" % (top, os.path.relpath(d, base).replace(os.sep, "/")), (meta or {}).get("training_hash"),
                               (meta or {}).get("eval_hash"))
        else:
            claimed = (exp.get("config_source") or {}) if isinstance(exp, dict) and isinstance(exp.get("config_source"), dict) else {}
            hashes = (exp.get("hashes") or {}) if isinstance(exp, dict) and isinstance(exp.get("hashes"), dict) else {}
            detail = f"exporter says: {clip(claimed.get('kind'), 40) or 'unspecified'}" + \
                     (f" ({clip(claimed.get('detail'), 160)})" if claimed.get("detail") else "")
            cs = config_status(cfg, "exported", detail, (meta or {}).get("training_hash") or hashes.get("training"),
                               (meta or {}).get("eval_hash") or hashes.get("evaluation"))
        e = self._header(cfg, meta, summary, name, source, entry_id)
        lc = effective_lifecycle(d, is_active=is_active, has_summary=bool(summary))
        if source == "local":
            e["status"] = status_from_lifecycle(lc, is_active=is_active, has_summary=bool(summary))
        else:
            e["status"] = "finished" if summary else "incomplete"
        e["lifecycle"] = lc
        if e["timesteps_done"] is None and hist and hist["rows"]:
            e["timesteps_done"] = hist["rows"][-1].get("timesteps")
        if e["timesteps_done"] is None and e["status"] == "running":
            prog = cached(os.path.join(d, "progress.csv"), read_progress)
            e["timesteps_done"] = prog["timesteps"] if prog else None
        e["suites"] = [s.get("name") for s in get_path(cfg, "eval.suites") or [] if isinstance(s, dict)]
        e["started"] = (meta or {}).get("started")
        standalone = standalone_evaluations(d) if d and os.path.isdir(d) else []
        art = self._artifacts(d, replays, standalone=standalone)
        extra = {"original_name": name}
        if source == "imported":
            extra.update(export=(exp or {}).get("origin") if isinstance((exp or {}).get("origin"), dict) else None, imported=imported)
            e["models_inert"] = True
        e["folder"] = os.path.relpath(d, ROOT).replace(os.sep, "/") if d.startswith(ROOT) else d
        return self._finish(e, cfg, cs, replays, art, meta, summary, hist, extra_prov=extra, run_dir=d, standalone=standalone)

    # -- imported -----------------------------------------------------------------------------------------------

    def imported(self):
        out = []
        if not os.path.isdir(self.import_dir):
            return out
        for name in sorted(os.listdir(self.import_dir)):
            d = os.path.join(self.import_dir, name)
            if name[0] in "._" or not NAME_RE.match(name) or not os.path.isdir(d):
                continue
            exp = cached(os.path.join(d, "experiment.json"), read_json)
            if not isinstance(exp, dict) or exp.get("format") != FORMAT_ENTRY:
                self.problems.append(f"imported folder {name} has no valid experiment.json")
                continue
            cfg = cached(os.path.join(d, "config.json"), read_json)
            cfg = cfg if isinstance(cfg, dict) else None
            imp = cached(os.path.join(d, "import.json"), read_json)
            imp = imp if isinstance(imp, dict) else None
            replays = self._folder_replays(d, f"imported:{name}")
            e = self._run_dir_entry(f"imported:{name}", "imported", clip(exp.get("name"), 120) or name, d, cfg,
                                    replays=replays, exp=exp, imported=imp)
            e["import_folder_id"] = name
            e["notes"] = clip(exp.get("notes"), 2000) if isinstance(exp.get("notes"), str) else None
            e["environment"] = exp.get("environment") if exp.get("environment") in ENVIRONMENTS else "pacman"
            e["environment_claimed"] = clip(exp.get("environment"), 40)
            cman = cached(os.path.join(d, "capabilities", "manifest.json"), read_json)
            e["shared_capabilities"] = ({"manifest_hash": clip(cman.get("manifest_hash"), 80), "inert": True,
                                         "skills": [{"skill_id": clip(s.get("skill_id"), 80), "version": s.get("version"), "name": clip(s.get("name"), 80),
                                                     "source": os.path.isfile(os.path.join(d, "capabilities", str(s.get("skill_id")), f"v{s.get('version')}", "skill.py"))}
                                                    for s in cman.get("skills") or [] if isinstance(s, dict)][:50]}
                                        if isinstance(cman, dict) else None)
            out.append(e)
        out.sort(key=lambda e: (e["provenance"].get("import") or {}).get("imported_at") or "", reverse=True)
        return out

    # -- custom display names (sidecar in runs/_lab/model_names.json; never alters experiment artifacts) --------

    def names_path(self):
        return os.path.join(self.runs_dir, *MODEL_NAMES_FILE)

    def custom_names(self):
        try:
            data = read_json(self.names_path())
        except (OSError, ValueError):
            return {}
        models = data.get("models") if isinstance(data, dict) else None
        return {k: v for k, v in (models or {}).items() if isinstance(k, str) and isinstance(v, dict)}

    def set_custom_name(self, entry_id, name):
        """Set or clear (empty string) a custom display name for a model. Only the sidecar changes."""
        self.find(entry_id)
        cleaned = clip(name, MAX_DISPLAY_NAME)
        path = self.names_path()
        with _names_file_lock(f"{path}.lock"):
            data = self.custom_names()
            if cleaned:
                data[entry_id] = {"name": cleaned, "updated": time.strftime("%Y-%m-%dT%H:%M:%S")}
            else:
                data.pop(entry_id, None)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            tmp = f"{path}.tmp.{os.getpid()}.{threading.get_ident()}.{time.time_ns()}"
            try:
                with open(tmp, "w", encoding="utf-8", newline="\n") as f:
                    json.dump({"schema": "skillforge-model-names/1", "models": data}, f, indent=2)
                    f.flush()
                    try:
                        os.fsync(f.fileno())
                    except OSError:
                        pass
                os.replace(tmp, path)
            finally:
                if os.path.exists(tmp):
                    try:
                        os.remove(tmp)
                    except OSError:
                        pass
        updated = self.find(entry_id)
        return {"id": updated["id"], "name": updated["name"], "display_name": updated["display_name"],
                "auto_display_name": updated["auto_display_name"], "custom_name": updated["custom_name"]}

    # -- catalogue ----------------------------------------------------------------------------------------------

    def all(self):
        self.problems = []
        entries = []
        if "bundled" in self.sources:
            entries += self.bundled()
        if "reference" in self.sources:
            entries += self.reference()
        if "local" in self.sources:
            entries += self.local()
        if "imported" in self.sources:
            entries += self.imported()
        return resolve_display_names(entries, self.custom_names())

    def entries(self):
        """All experiments, without the heavy fields (configuration and histories); see get() for those."""
        return [self.public(e) for e in self.all()]

    @staticmethod
    def public(e, detail=False):
        out = {k: v for k, v in e.items() if k != "_detail"}
        if not detail:
            return out
        d = e["_detail"]
        out["config"] = d["config"]
        out["history"] = d["history"]
        out["summary"] = trimmed_summary(d["summary"])
        if d.get("lineage") is not None:
            out["lineage"] = d["lineage"]
        return out

    def find(self, entry_id, entries=None):
        if not isinstance(entry_id, str) or ":" not in entry_id:
            raise LibraryError(f"bad experiment id {entry_id!r}", 400)
        source, _, name = entry_id.partition(":")
        if source not in SOURCES or not NAME_RE.match(name):
            raise LibraryError(f"bad experiment id {entry_id!r}", 400)
        pool = self.all() if entries is None else entries
        entry = pool.get(entry_id) if isinstance(pool, dict) else next((e for e in pool if e["id"] == entry_id), None)
        if entry is None:
            raise LibraryError(f"no experiment {entry_id!r}", 404)
        return entry

    def get(self, entry_id, entries=None, *, include_chart_data=True):
        e = self.find(entry_id, entries=entries)
        out = self.public(e, detail=True)
        d = e["_detail"]
        folder = None
        if e["source"] in ("local", "imported", "reference"):
            folder = (run_folder(self.runs_dir, e["name"]) if e["source"] == "local" else run_folder(self.reference_dir, e["name"]) if e["source"] == "reference"
                      else os.path.join(self.import_dir, e["import_folder_id"]))
            out["progress_curve"] = cached(os.path.join(folder, "progress.csv"), read_progress_curve) or []
            out["progress_series"] = cached(os.path.join(folder, "progress.csv"), read_progress_series)
        else:
            out["progress_curve"] = []
            out["progress_series"] = None
        out["environment_info"] = ENVIRONMENTS.get(e["environment"])
        out["evaluation_records"] = d.get("evaluation_records")
        if not include_chart_data:
            return out
        out["episode_history"] = evaluation_episode_history(
            folder, e.get("max_episode_steps"), e.get("standalone_evaluations") or []) if folder else []
        training = cached(os.path.join(folder, "hybrid_telemetry.json"), read_json) if folder else None
        training_source = "hybrid_telemetry.json"
        if not isinstance(training, dict):
            training = (d.get("summary") or {}).get("hybrid_training")
            training_source = "train_summary.json"
        out["training_action_usage"] = {**training, "source": training_source} if isinstance(training, dict) else None
        usage = []
        for replay in e.get("replays") or []:
            file, url = replay.get("file"), replay.get("fetch_url")
            if not isinstance(file, str) or not FILE_RE.fullmatch(file):
                continue
            if folder and url == scoped_replay_url(entry_id, file):
                path = os.path.join(folder, "replays", file)
            elif url == f"/replays/{file}":
                path = os.path.join(self.replay_dir, file)
            else:
                continue
            counts = cached(path, read_recording_action_usage)
            if counts is not None:
                usage.append({"recording_id": replay.get("recording_id") or url, "file": file,
                              "checkpoint": replay.get("checkpoint"), "timesteps": replay.get("timesteps"),
                              "suite": replay.get("suite"), "episode": replay.get("episode"),
                              "max_episode_steps": replay.get("max_episode_steps"), "eval_hash": replay.get("eval_hash"), **counts})
        out["replay_action_usage"] = usage
        return out

    def config_download(self, entry_id):
        e = self.find(entry_id)
        cfg = e["_detail"]["config"]
        if cfg is None:
            raise LibraryError("this experiment has no configuration to download", 404)
        name = re.sub(r"[^A-Za-z0-9._-]+", "_", e["name"])[:80].strip("._-") or "experiment"
        return f"{name}.config.json", (json.dumps(cfg, indent=2) + "\n").encode()

    def replay_file(self, entry_id, file):
        """Path of a recording stored inside its owning experiment folder."""
        e = self.find(entry_id)
        if e["source"] not in ("imported", "reference", "local") or not FILE_RE.match(file or "") or not any(r["fetch_url"] == scoped_replay_url(entry_id, file) for r in e["replays"]):
            raise LibraryError("no such replay", 404)
        base = os.path.join(self.import_dir, e["import_folder_id"]) if e["source"] == "imported" else run_folder(self.reference_dir if e["source"] == "reference" else self.runs_dir, e["name"])
        path = os.path.join(base, "replays", file)
        if not os.path.isfile(path):
            raise LibraryError("no such replay", 404)
        return path

    def model_actions(self, entry):
        """Which model-dependent actions an entry supports, and why not."""
        a = entry["artifacts"]
        unsup = (entry.get("config_status") or {}).get("unsupported_sections")
        if unsup:
            why = (f"This experiment's configuration has sections ({', '.join(unsup)}) written by a different SkillForge version; this version cannot "
                   "load or evaluate its model. Use the SkillForge version that trained it.")
            return {"record_replay": {"ok": False, "why": why}, "evaluate": {"ok": False, "why": why}}
        if entry["source"] == "reference":
            why = ("A bundled reference run is read-only: evaluating or recording replays would write into reference_runs/. "
                   "Copy it into a new runs/<name> folder to do that.")
            return {"record_replay": {"ok": False, "why": why}, "evaluate": {"ok": False, "why": why}}
        if entry["source"] != "local":
            why = ("Imported model weights are stored but never loaded automatically. To use them, review the package and "
                   "copy the files into a new runs/<name> folder yourself." if entry["source"] == "imported" and
                   (a["model"] or a["checkpoints"]) else
                   "Needs a local run with model weights; this is a replay-only bundled example." if entry["source"] == "bundled"
                   else "Needs model weights, which this imported package does not contain.")
            return {"record_replay": {"ok": False, "why": why}, "evaluate": {"ok": False, "why": why}}
        ok = a["model"] or bool(a["checkpoints"])
        why = None if ok else "runs/%s has no model.zip or checkpoints yet." % entry["name"]
        return {"record_replay": {"ok": ok, "why": why}, "evaluate": {"ok": ok, "why": why}}

    # -- export -------------------------------------------------------------------------------------------------

    def capability_files(self, cfg):
        """{member name: path} of a hybrid configuration's frozen manifest and the skill sources and records it names (empty for standard
        runs or when the manifest is not on this machine). Paths are resolved inside the repository only."""
        h = (cfg or {}).get("hybrid") if isinstance((cfg or {}).get("hybrid"), dict) else {}
        out = {}
        if not h.get("manifest") or not h.get("library"):
            return out
        inside = lambda p: os.path.commonpath([os.path.abspath(p), ROOT]) == ROOT
        from skillforge.skills.library import resolve_path     # a recorded runs/ path that is not here resolves to its bundled copy (capabilities/)
        man_path, lib = (resolve_path(h["manifest"], ROOT) or os.path.join(ROOT, h["manifest"])), (resolve_path(h["library"], ROOT) or os.path.join(ROOT, h["library"]))
        man = cached(man_path, read_json) if inside(man_path) else None
        if not isinstance(man, dict) or not inside(lib):
            return out
        out["capabilities/manifest.json"] = man_path
        for s in man.get("skills") or []:
            sid, ver = str((s or {}).get("skill_id")), (s or {}).get("version")
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", sid) or not isinstance(ver, int):
                continue
            d = os.path.join(lib, "skills", sid, f"v{ver}")
            for f in ("skill.py", "record.json"):
                if os.path.isfile(os.path.join(d, f)):
                    out[f"capabilities/{sid}/v{ver}/{f}"] = os.path.join(d, f)
        return out

    def export_package(self, entry_id, fileobj, include_models=False, include_evaluations=False, include_capabilities=True):
        """Write an experiment package (.zip) to fileobj and return its manifest. Model weights and the full evaluation
        records (evals.jsonl) are optional because they are large; the configuration, summaries, evaluation history, replays
        (with their embedded configuration and provenance) and hashes are always included. A hybrid experiment also carries its
        frozen manifest and capability sources (include_capabilities). JSON members are written with repository-relative paths."""
        e = self.find(entry_id)
        d = e["_detail"]
        files = {}                                              # member name -> bytes | path
        if d["config"] is not None:
            files["config.json"] = (json.dumps(d["config"], indent=2) + "\n").encode()
        folder = None
        if e["source"] in ("local", "reference"):
            folder = run_folder(self.runs_dir if e["source"] == "local" else self.reference_dir, e["name"])
        elif e["source"] == "imported":
            folder = os.path.join(self.import_dir, e["import_folder_id"])
        if folder:
            for f in ("meta.json", "train_summary.json", "eval_history.csv") + \
                     (("evals.jsonl", "hybrid_eval.jsonl", "hybrid_telemetry.json") if include_evaluations else ()):
                fp = os.path.join(folder, f)
                if os.path.isfile(fp):
                    if f == "meta.json":
                        # Exclude local source snapshot paths/uncommitted file lists from exported packages by default
                        m_obj = read_json(fp)
                        if isinstance(m_obj, dict) and isinstance(m_obj.get("source_provenance"), dict):
                            m_clean = json.loads(json.dumps(m_obj))
                            sp = m_clean["source_provenance"]
                            sp.pop("snapshot_dir", None)
                            sp.pop("modified_files", None)
                            sp.pop("untracked_files", None)
                            sp["snapshot_exported"] = False
                            files[f] = (json.dumps(m_clean, indent=2) + "\n").encode("utf-8")
                        else:
                            files[f] = fp
                    else:
                        files[f] = fp
            if include_evaluations:
                for ev in standalone_evaluations(folder):
                    files[ev["file"]] = os.path.join(folder, ev["file"])
            if include_models:
                if os.path.isfile(os.path.join(folder, "model.zip")):
                    files["model.zip"] = os.path.join(folder, "model.zip")
                for n in e["artifacts"]["checkpoints"]:
                    files[f"checkpoints/model_{n}_steps.zip"] = os.path.join(folder, "checkpoints", f"model_{n}_steps.zip")
        elif d["meta"]:
            files["meta.json"] = (json.dumps(d["meta"], indent=2) + "\n").encode()
        if e["source"] == "bundled":                           # the bundled evaluation travels as ordinary run files
            if d["summary"] is not None:
                files["train_summary.json"] = (json.dumps(d["summary"], indent=2) + "\n").encode()
            if d.get("history_csv"):
                files["eval_history.csv"] = d["history_csv"].encode()
        if include_capabilities:
            if e["source"] == "imported":                   # capabilities that came with an imported package travel on
                cdir = os.path.join(self.import_dir, e["import_folder_id"], "capabilities")
                for base, _, names in os.walk(cdir):
                    for n in names:
                        member = "capabilities/" + os.path.relpath(os.path.join(base, n), cdir).replace(os.sep, "/")
                        if CAPABILITY_MEMBER_RE.match(member):
                            files[member] = os.path.join(base, n)
            else:
                files.update(self.capability_files(d["config"]))
        replay_members = []
        for r in e["replays"]:
            path = self.replay_file(e["id"], r["file"]) if r["fetch_url"].startswith("/api/library/replay/") else os.path.join(self.replay_dir, r["file"])
            if os.path.isfile(path):
                name = r["file"]
                if f"replays/{name}" in files:
                    name = f"{name[:-5][:90]}_{hashlib.sha256(r['recording_id'].encode()).hexdigest()[:12]}.json"
                files[f"replays/{name}"] = path
                replay_members.append({"file": name, "title": r["title"]})
        cs = e["config_status"]
        exp = {"format": FORMAT_ENTRY, "name": e["name"], "environment": e["environment"], "algorithm": e["algorithm"],
               "config_source": {"kind": cs["kind"], "detail": cs["detail"]},
               "hashes": {"training": e["hashes"]["training"], "evaluation": e["hashes"]["evaluation"]},
               "replays": replay_members,
               "origin": {"id": e["id"], "source": e["source"], "name": e["name"], "exported_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                          "exporter": "skillforge-lab", "includes_model_weights": bool(include_models and any(
                              k == "model.zip" or k.startswith("checkpoints/") for k in files))},
               "notes": e.get("notes")}
        if e["source"] == "bundled" and d["meta"]:
            exp["provenance"] = d["meta"]
        files["experiment.json"] = (json.dumps(exp, indent=2) + "\n").encode()
        manifest = {"format": FORMAT_PACKAGE, "created": exp["origin"]["exported_at"], "files": {}}
        with zipfile.ZipFile(fileobj, "w", zipfile.ZIP_DEFLATED) as zf:
            for name, src in sorted(files.items()):
                if isinstance(src, bytes):
                    data = src
                else:
                    with open(src, "rb") as f:
                        data = f.read()
                if name.endswith((".json", ".jsonl")) and not name.startswith("replays/"):
                    data = portable_bytes(name, data)       # no machine-specific paths in shared files (replays keep their recorded bytes)
                manifest["files"][name] = {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}
                zf.writestr(name, data)
            zf.writestr("manifest.json", json.dumps(manifest, indent=2) + "\n")
        return manifest

    # -- import -------------------------------------------------------------------------------------------------

    def import_package(self, data):
        """Validate an uploaded package and store it as a new imported experiment. Raises LibraryError and stores
        nothing when anything is wrong. Never overwrites, extracts by fixed names only, never loads a model."""
        if not isinstance(data, (bytes, bytearray)) or not data:
            raise LibraryError("the upload is empty")
        if len(data) > MAX_PACKAGE_BYTES:
            raise LibraryError(f"package is larger than {MAX_PACKAGE_BYTES // 2**20} MiB", 413)
        try:
            zf = zipfile.ZipFile(io.BytesIO(data))
        except zipfile.BadZipFile:
            raise LibraryError("not a zip file")
        with zf:
            members = self._check_members(zf)
            blobs = {}
            total = 0
            for name, info in members.items():
                limit = self._limit(name)
                blob = zf.open(info).read(limit + 1)             # bounded read: the header sizes are not trusted
                if len(blob) > limit:
                    raise LibraryError(f"{name} is larger than {limit // 2**20} MiB")
                total += len(blob)
                if total > MAX_TOTAL_BYTES:
                    raise LibraryError("package is too large when unpacked")
                blobs[name] = blob
        manifest = self._json(blobs, "manifest.json")
        if manifest is None or manifest.get("format") != FORMAT_PACKAGE or not isinstance(manifest.get("files"), dict):
            raise LibraryError(f"manifest.json missing or not a {FORMAT_PACKAGE} manifest")
        listed = manifest["files"]
        for name in blobs:
            if name == "manifest.json":
                continue
            m = listed.get(name)
            if not isinstance(m, dict) or m.get("sha256") != hashlib.sha256(blobs[name]).hexdigest() or m.get("size") != len(blobs[name]):
                raise LibraryError(f"{name} does not match the checksum in manifest.json")
        for name in listed:
            if name not in blobs:
                raise LibraryError(f"manifest.json lists {name}, which is not in the package")
        exp = self._json(blobs, "experiment.json")
        if exp is None or exp.get("format") != FORMAT_ENTRY:
            raise LibraryError(f"experiment.json missing or not a {FORMAT_ENTRY} file")
        if not isinstance(exp.get("name"), str) or not exp["name"].strip() or len(exp["name"]) > 120:
            raise LibraryError("experiment.json: name must be a non-empty string of at most 120 characters")
        env = exp.get("environment")
        if not isinstance(env, str) or not re.fullmatch(r"[a-z0-9_]{1,32}", env):
            raise LibraryError("experiment.json: environment must be a short lowercase identifier")
        warnings = []
        if env not in ENVIRONMENTS:
            warnings.append(f"environment {env!r} is not known to this Lab; it is shown as Pac-Man data and may not render")
        cfg = self._json(blobs, "config.json") if "config.json" in blobs else None
        if "config.json" in blobs and (cfg is None or not {"train", "reward"} <= set(cfg) or
                                       not all(re.fullmatch(r"[a-z][a-z0-9_]{0,31}", k) and isinstance(v, dict) for k, v in cfg.items())):
            # sections a different SkillForge version adds are accepted as data; the Library reports them as unsupported
            raise LibraryError("config.json is not a SkillForge configuration (needs train and reward sections, every section a table)")
        for name in ("meta.json", "train_summary.json"):
            if name in blobs and self._json(blobs, name) is None:
                raise LibraryError(f"{name} is not a JSON object")
        for name in blobs:
            if EVAL_FILE_RE.match(name):
                ev = self._json(blobs, name)
                if ev is None or not isinstance(ev.get("suites"), dict):
                    raise LibraryError(f"{name} is not a valid standalone evaluation JSON object")
        for jl in ("evals.jsonl", "hybrid_eval.jsonl"):
            if jl in blobs:
                try:
                    for line in blobs[jl].decode("utf-8", "strict").splitlines():
                        if line.strip() and not isinstance(json.loads(line), dict):
                            raise ValueError
                except (ValueError, UnicodeDecodeError, RecursionError):
                    raise LibraryError(f"{jl} must hold one JSON object per line")
        if "hybrid_telemetry.json" in blobs:
            try:
                json.loads(blobs["hybrid_telemetry.json"].decode("utf-8", "strict"))
            except (ValueError, UnicodeDecodeError, RecursionError):
                raise LibraryError("hybrid_telemetry.json is not valid JSON")
        if "eval_history.csv" in blobs:
            self._check_history(blobs["eval_history.csv"])
        for name in blobs:
            if REPLAY_MEMBER_RE.match(name):
                self._check_replay(name, blobs[name])
        for name in blobs:
            if name in ("model.zip",) or CHECKPOINT_MEMBER_RE.match(name):
                if not blobs[name].startswith(b"PK"):
                    raise LibraryError(f"{name} is not a zip archive")
        warnings += self._check_capabilities(blobs)
        missing = [n for n in ("config.json", "meta.json", "train_summary.json", "eval_history.csv") if n not in blobs]
        if missing:
            warnings.append("not in the package: " + ", ".join(missing))
        if not any(n == "model.zip" or n.startswith("checkpoints/") for n in blobs):
            warnings.append("no model weights in the package (replays, configuration and retraining still work)")
        os.makedirs(self.import_dir, exist_ok=True)
        slug = re.sub(r"[^A-Za-z0-9._-]+", "_", exp["name"])[:60].strip("._-") or "experiment"
        slug = re.sub(r"^[^A-Za-z0-9]+", "", slug) or "experiment"
        stage = tempfile.mkdtemp(prefix=".incoming-", dir=self.import_dir)
        try:
            for name, blob in blobs.items():
                path = os.path.join(stage, *name.split("/"))
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "xb") as f:
                    f.write(blob)
            imp = {"imported_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "package_sha256": hashlib.sha256(data).hexdigest(),
                   "package_format": FORMAT_PACKAGE, "package_created": clip(manifest.get("created"), 40),
                   "includes_model_weights": any(n == "model.zip" or n.startswith("checkpoints/") for n in blobs)}
            with open(os.path.join(stage, "import.json"), "x", encoding="utf-8") as f:
                json.dump(imp, f, indent=2)
            final, k = slug, 1
            while True:                                           # never overwrite: os.rename onto a non-empty dir fails
                target = os.path.join(self.import_dir, final)
                if not os.path.exists(target):
                    try:
                        os.rename(stage, target)
                        break
                    except OSError:
                        if not os.path.exists(target):
                            raise
                k += 1
                final = f"{slug}-{k}"
        except BaseException:
            _rmtree(stage)
            raise
        entry = self.find(f"imported:{final}")
        if entry["config_status"]["verification"] == "mismatch":
            warnings.append("the configuration's hashes do not match the stored hashes; see the experiment's configuration status")
        return {"id": entry["id"], "name": entry["name"], "warnings": warnings}

    @staticmethod
    def _limit(name):
        if name in PACKAGE_FILES:
            return PACKAGE_FILES[name][1]
        if EVAL_FILE_RE.match(name):
            return MAX_TEXT_BYTES
        if name.startswith("capabilities/"):
            return MAX_SOURCE_MEMBER if name.endswith(".py") else MAX_TEXT_BYTES
        return MAX_REPLAY_BYTES if name.startswith("replays/") else MAX_MODEL_BYTES

    @staticmethod
    def _check_members(zf):
        infos = [i for i in zf.infolist() if not i.is_dir()]
        if len(infos) > MAX_FILES:
            raise LibraryError(f"package has more than {MAX_FILES} files")
        members = {}
        for i in infos:
            n = i.filename
            if n in members:
                raise LibraryError(f"duplicate entry {n!r}")
            if "\\" in n or n.startswith("/") or ".." in n.split("/") or ":" in n or "\x00" in n:
                raise LibraryError(f"unsafe path {n!r}")
            is_eval = len(n) <= 128 and bool(EVAL_FILE_RE.match(n))
            if n not in PACKAGE_FILES and not is_eval and not REPLAY_MEMBER_RE.match(n) and not CHECKPOINT_MEMBER_RE.match(n) and not CAPABILITY_MEMBER_RE.match(n):
                raise LibraryError(f"unexpected file {n!r} (allowed: {', '.join(sorted(PACKAGE_FILES))}, eval_<label>[__<id>].json, replays/*.json, checkpoints/model_<N>_steps.zip, "
                                   "capabilities/manifest.json, capabilities/<skill>/v<N>/skill.py|record.json)")
            if i.flag_bits & 0x1:
                raise LibraryError(f"{n!r} is encrypted")
            if stat.S_ISLNK(i.external_attr >> 16):
                raise LibraryError(f"{n!r} is a symbolic link")
            if i.file_size > Library._limit(n):
                raise LibraryError(f"{n!r} is larger than {Library._limit(n) // 2**20} MiB")
            members[n] = i
        for need in ("manifest.json", "experiment.json"):
            if need not in members:
                raise LibraryError(f"package has no {need}")
        return members

    @staticmethod
    def _check_capabilities(blobs):
        """Capability members are data: the manifest and records must be JSON, every source UTF-8 text whose hash matches the manifest row.
        Nothing is compiled or executed. Returns warnings; raises LibraryError for a member that is not what it claims."""
        names = [n for n in blobs if n.startswith("capabilities/")]
        if not names:
            return []
        if "capabilities/manifest.json" not in blobs:
            raise LibraryError("capabilities/ needs capabilities/manifest.json")
        man = Library._json(blobs, "capabilities/manifest.json")
        if man is None or not isinstance(man.get("skills"), list):
            raise LibraryError("capabilities/manifest.json is not a skill manifest")
        rows = {(str(s.get("skill_id")), s.get("version")): s for s in man["skills"] if isinstance(s, dict)}
        from lab.skills import source_hash                  # the catalogue's hash of a normalized source, as the libraries store it
        for n in names:
            if n.endswith("record.json") and Library._json(blobs, n) is None:
                raise LibraryError(f"{n} is not a JSON object")
            if n.endswith("skill.py"):
                try:
                    text = blobs[n].decode("utf-8", "strict")
                except UnicodeDecodeError:
                    raise LibraryError(f"{n} is not UTF-8 text")
                _, sid, ver, _ = n.split("/")
                row = rows.get((sid, int(ver[1:])))
                if row is None:
                    raise LibraryError(f"{n} is not named by capabilities/manifest.json")
                if row.get("sha256") != source_hash(text):
                    raise LibraryError(f"{n} does not match the hash recorded in capabilities/manifest.json")
        n_src = sum(1 for n in names if n.endswith("skill.py"))
        return [f"{n_src} capability source(s) and their manifest imported as inert data: never executed, registered or used for training here"]

    @staticmethod
    def _json(blobs, name):
        try:
            v = json.loads(blobs[name].decode("utf-8", "strict"))
        except (KeyError, ValueError, UnicodeDecodeError, RecursionError):
            return None
        return v if isinstance(v, dict) else None

    @staticmethod
    def _check_history(blob):
        try:
            rows = list(csv.reader(io.StringIO(blob.decode("utf-8", "strict"))))
        except (csv.Error, UnicodeDecodeError):
            raise LibraryError("eval_history.csv is not valid CSV")
        if not rows or "timesteps" not in rows[0] or "label" not in rows[0]:
            raise LibraryError("eval_history.csv needs label and timesteps columns")

    @staticmethod
    def _check_replay(name, blob):
        try:
            d = json.loads(blob.decode("utf-8", "strict"))
        except (ValueError, UnicodeDecodeError, RecursionError):
            raise LibraryError(f"{name} is not valid JSON")
        acts = d.get("actions") if isinstance(d, dict) else None
        if not isinstance(d, dict) or d.get("format") != FORMAT_REPLAY or not isinstance(acts, list) \
                or not isinstance(d.get("outcome"), dict) or not isinstance(d.get("source"), dict):
            raise LibraryError(f"{name} is not a {FORMAT_REPLAY} replay")
        if len(acts) > MAX_REPLAY_ACTIONS or any(type(a) is not int or not 0 <= a <= 4 for a in acts):
            raise LibraryError(f"{name}: actions must be at most {MAX_REPLAY_ACTIONS} integers from 0 to 4")


def _rmtree(path):
    import shutil
    shutil.rmtree(path, ignore_errors=True)


# ---- contributing bundled examples -----------------------------------------------------------------------------

PROVENANCE_KEYS = ("git_commit", "git_dirty", "python", "torch", "stable_baselines3", "sb3_contrib", "gymnasium", "numpy",
                   "native_library_sha256", "algorithm", "started")


def freeze_example(replay_path, original_config=None, original_meta=None, budget=None, examples_dir=None, defaults_path=None):
    """Write configs/examples/<run>.json for a replay. With original_config (the run's config.json) the stored config is
    that file; otherwise it is reconstructed from the replay metadata + the defaults + budget. Either way the result is
    checked against the replay's stored hashes and an independent reconstruction is recorded. Never overwrites."""
    replay = read_json(replay_path)
    src = replay.get("source") or {}
    run = src.get("run")
    if not isinstance(run, str) or not NAME_RE.match(run):
        raise LibraryError("the replay has no source.run")
    out_dir = examples_dir or EXAMPLES_DIR
    path = os.path.join(out_dir, f"{run}.json")
    if os.path.exists(path):
        raise LibraryError(f"{path} exists; examples are never overwritten")
    stored_t, stored_e = src.get("training_hash"), src.get("eval_hash")
    recon, assumed, missing, notes = reconstruct_config(src, budget=budget, defaults_path=defaults_path)
    rt, re_ = config_hashes(recon) if recon else (None, None)
    record = {"method": "replay source.training + configs/default.toml (at freeze time) + budget "
                        + (f"{budget:,}" if budget else "from defaults"),
              "training_hash_match": rt == stored_t, "evaluation_hash_match": re_ == stored_e,
              "assumed": assumed, "missing": missing, "notes": notes}
    if original_config:
        cfg = read_json(original_config)
        source = {"kind": "original", "detail": f"copy of runs/{run}/config.json made when the example was bundled",
                  "from": f"runs/{run}/config.json"}
        if recon:
            a, b = leaves(cfg), leaves(recon)
            record["differs_from_original"] = {k: {"original": a.get(k), "reconstructed": b.get(k)}
                                               for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)}
    else:
        if recon is None or missing:
            raise LibraryError("cannot reconstruct a complete configuration from this replay (missing: %s); pass --original-config"
                               % ", ".join(missing or ["valid settings"]))
        cfg, source = recon, {"kind": "reconstructed", "detail": "replay metadata + configs/default.toml at freeze time"}
    ct, ce = config_hashes(cfg)
    if ct != stored_t or ce != stored_e:
        raise LibraryError(f"the configuration hashes ({ct}, {ce}) do not match the replay's ({stored_t}, {stored_e}); not written")
    meta = read_json(original_meta) if original_meta else None
    side = {"format": FORMAT_EXAMPLE, "run": run, "created": time.strftime("%Y-%m-%d"), "config_source": source, "config": cfg,
            "hashes": {"training": ct, "evaluation": ce}, "reconstruction": record,
            "provenance": {k: meta[k] for k in PROVENANCE_KEYS if k in meta} if meta else None,
            "notes": ["The training hash covers " + TRAINING_HASH_COVERS,
                      "The configuration is stored in full so a later change to configs/default.toml does not change it."]}
    os.makedirs(out_dir, exist_ok=True)
    with open(path, "x", encoding="utf-8") as f:
        json.dump(side, f, indent=1)
        f.write("\n")
    return path, side


def freeze_evaluation(run_dir, examples_dir=None):
    """Write configs/examples/<run>.evaluation.json from a finished run's own artifacts: train_summary.json (verbatim),
    eval_history.csv (verbatim text) and, from evals.jsonl, each checkpoint's per-suite summary (the per-episode lists, which
    make that file about 150 KB, are left out and the file's sha256 is recorded). Nothing is re-evaluated; every record must
    carry the hashes of the run's configuration. Never overwrites."""
    run = os.path.basename(os.path.normpath(run_dir))
    if not NAME_RE.match(run):
        raise LibraryError(f"bad run folder name {run!r}")
    out_dir = examples_dir or EXAMPLES_DIR
    path = os.path.join(out_dir, f"{run}.evaluation.json")
    if os.path.exists(path):
        raise LibraryError(f"{path} exists; examples are never overwritten")
    need = {n: os.path.join(run_dir, n) for n in ("config.json", "meta.json", "train_summary.json", "eval_history.csv", "evals.jsonl")}
    missing = [n for n, p in need.items() if not os.path.isfile(p)]
    if missing:
        raise LibraryError(f"{run_dir} lacks {', '.join(missing)}")
    cfg, meta, summary = (read_json(need[n]) for n in ("config.json", "meta.json", "train_summary.json"))
    if experiment_meta.unsupported_sections(cfg):
        raise LibraryError("this run's configuration has sections this SkillForge version does not know; it cannot be bundled as an example here")
    th, eh = config_hashes(cfg)
    if (meta.get("training_hash"), meta.get("eval_hash")) != (th, eh):
        raise LibraryError("the run's stored hashes do not match its configuration; not bundling")
    with open(need["eval_history.csv"], encoding="utf-8", newline="") as f:
        csv_text = f.read()
    records = []
    with open(need["evals.jsonl"], encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("training_hash") != th or rec.get("eval_hash") != eh:
                raise LibraryError(f"evaluation record {rec.get('label')} has other hashes than the configuration; not bundling")
            records.append({**{k: rec.get(k) for k in ("label", "timesteps", "policy", "action_mask", "training_hash", "eval_hash", "eval_protocol")},
                            "suites": {name: {"summary": s["summary"]} for name, s in rec["suites"].items()}})
    history = parse_history(csv_text)
    if [str(r["label"]) for r in history["rows"]] != [str(r["label"]) for r in records]:
        raise LibraryError("eval_history.csv and evals.jsonl list different checkpoints; not bundling")
    doc = {"format": EVALUATION_FORMAT, "run": run, "created": time.strftime("%Y-%m-%d"),
           "source": {"run_folder": f"runs/{run}", "files": {n: experiment_meta.file_ref(p) for n, p in need.items()},
                      "omitted": ["per-episode results of every evaluation (evals.jsonl keeps them)", "training log (progress.csv, monitor/)",
                                  "model weights and checkpoints"]},
           "train_summary": summary, "eval_history_csv": csv_text, "records": records}
    os.makedirs(out_dir, exist_ok=True)
    with open(path, "x", encoding="utf-8", newline="") as f:
        json.dump(doc, f, separators=(",", ":"))
        f.write("\n")
    return path, doc


def check_bundled(lib=None):
    """Problems with the bundled examples (empty list = all good)."""
    lib = lib or Library()
    problems = []
    for e in lib.bundled():
        cs = e["config_status"]
        if cs["verification"] != "match":
            problems.append(f"{e['id']}: {cs['label']}")
        if not e["has_config"]:
            problems.append(f"{e['id']}: no configuration")
        elif not os.path.exists(os.path.join(lib.examples_dir, f"{e['original_run']}.json")):
            problems.append(f"{e['id']}: no sidecar in {lib.examples_dir}")
    return problems + lib.problems


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check", help="verify the bundled examples")
    f = sub.add_parser("freeze", help="write configs/examples/<run>.json for a bundled replay")
    f.add_argument("replay", help="replay file in pacman_gym/web/replays/")
    f.add_argument("--original-config", help="the run's config.json (preferred when you have it)")
    f.add_argument("--meta", help="the run's meta.json, for provenance")
    f.add_argument("--budget", type=int, help="the original training budget (train.total_timesteps) when reconstructing")
    fe = sub.add_parser("freeze-evaluation", help="write configs/examples/<run>.evaluation.json from a finished local run")
    fe.add_argument("run_dir", help="runs/<run>")
    a = p.parse_args(argv)
    if a.cmd == "freeze-evaluation":
        try:
            path, doc = freeze_evaluation(a.run_dir)
        except (LibraryError, OSError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        print(f"wrote {path}: {os.path.getsize(path):,} bytes, {len(doc['records'])} checkpoint evaluations")
        return 0
    if a.cmd == "check":
        problems = check_bundled()
        for q in problems:
            print("PROBLEM", q)
        print("bundled examples OK" if not problems else f"{len(problems)} problem(s)")
        return 1 if problems else 0
    try:
        path, side = freeze_example(a.replay, a.original_config, a.meta, a.budget)
    except LibraryError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"wrote {path}: {side['config_source']['kind']} config, training hash {side['hashes']['training']}, "
          f"evaluation hash {side['hashes']['evaluation']}")
    if promote_to_bundled(REPLAY_DIR, os.path.basename(a.replay)):
        print(f"moved {os.path.basename(a.replay)} from {LOCAL_REPLAY_INDEX} to index.json: it is now a bundled example. Recordings are "
              f"git-ignored, so add it explicitly: git add -f pacman_gym/web/replays/{os.path.basename(a.replay)}")
    return 0


def promote_to_bundled(replay_dir, file):
    """Move a local recording's entry from index.local.json to index.json (the bundled list). True when it moved."""
    local_path, path = os.path.join(replay_dir, LOCAL_REPLAY_INDEX), os.path.join(replay_dir, "index.json")
    local = read_json(local_path) if os.path.isfile(local_path) else None
    entry = next((e for e in (local or {}).get("replays", []) if isinstance(e, dict) and e.get("file") == file), None)
    if entry is None:
        return False
    bundled = read_json(path) if os.path.isfile(path) else {"format": "skillforge-replay-index/1", "replays": []}
    if not any(e.get("file") == file for e in bundled["replays"]):
        bundled["replays"].append(entry)
    local["replays"] = [e for e in local["replays"] if e is not entry]
    for p, doc in ((path, bundled), (local_path, local)):
        with open(p, "w", encoding="utf-8", newline="\n") as f:
            json.dump(doc, f, indent=2)
            f.write("\n")
    return True


if __name__ == "__main__":
    sys.exit(main())
