"""Discovery page of the Lab: builds `python -m skillforge.discovery ...` commands from the form and reads the records those commands write.

Nothing here discovers, evaluates or accepts a skill. The options, defaults and validation come from skillforge.discovery (config.DEFAULTS and
a configs/discovery*.toml preset through config.load, knowledge bundles, the objective schema), so the page and the command line accept exactly the
same runs. A run starts from one preset file (`--config`, omitted for configs/discovery.toml) and the form adds only the settings that differ from
it as `--set` lines.

Capability types are discovery.capability_kind: "reactive" (skill(state), the production tier) or "predictive" (score(state, outcome) over simulated
futures, skillforge.predictive, its own library tier with development evidence only; needs the KP bundle and a native core with snapshots).

Modes are named ways of filling the existing discovery settings:
  autonomous  the curriculum agent chooses its own objective from the knowledge bundle (mechanics and API only). No evidence, research findings or
              human objective reaches the agents; the server refuses those inputs in this mode.
  failure     failure-driven: a trajectory evidence file (`discovery evidence`, from a trained PPO run) is given to the agents and
              discovery.objective_policy = "evidence" restricts the curriculum to the top-ranked measured failures.
  knowledge   knowledge-guided: a research-findings file (`run --research`) is given to the curriculum agent in addition to the bundle.
  human       human-directed: a fixed objective (`run --objective-file`); the curriculum agent is skipped.
"""
import functools
import glob
import json
import os
import re
import time

from lab import library as L

ROOT = L.ROOT
RUN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")              # same rule as the Lab's training run names
OBJECTIVE_DIR = os.path.join("configs", "objectives")
LAB_OBJECTIVE_DIR = os.path.join("runs", "_lab", "objectives")          # objectives written from the form (runs/ is git-ignored)
MODES = {
    "autonomous": {"label": "Fully autonomous",
                   "help": "The curriculum agent chooses the objective from the knowledge bundle (game mechanics and the skill API). "
                           "No evidence, research findings or human objective is given to the agents."},
    "failure": {"label": "Failure-driven",
                "help": "The agents receive a trajectory evidence file measured from a trained PPO policy; the curriculum is restricted to the "
                        "highest-ranked measured failures (discovery.objective_policy = \"evidence\")."},
    "knowledge": {"label": "Knowledge-guided",
                  "help": "The curriculum agent receives a research-findings file (run --research) in addition to the knowledge bundle."},
    "human": {"label": "Human-directed objective",
              "help": "You fix the objective (run --objective-file); the curriculum agent is skipped and the programmer works on that objective."},
}
CAPABILITY_TYPES = {
    "reactive": {"label": "Reactive",
                 "help": "A skill function of the current game state, evaluated by the configured acceptance protocol (docs/DISCOVERY.md)."},
    "predictive": {"label": "Predictive",
                   "help": "A scoring function over simulated futures from native snapshots, evaluated by the predictive development evaluation and "
                           "registered in a predictive library (development evidence only, never production; docs/PREDICTIVE_CAPABILITY_DEVELOPMENT.md)."},
}
PRESET_GLOB = "configs/discovery*.toml"
DEFAULT_PRESET = {"reactive": "configs/discovery.toml", "predictive": "configs/discovery_predictive.toml"}


class DiscoveryError(L.LibraryError):
    def __init__(self, message, status=400):
        super().__init__(message, status)


def _dcfg():
    from skillforge.discovery import config as dcfg          # imported lazily: the Lab starts without the discovery stack
    return dcfg


def rel(path):
    return os.path.relpath(path, ROOT).replace(os.sep, "/")


def repo_file(text, what, must_exist=True, under=None):
    """A repository-relative path typed or picked on the page -> (relative posix path, absolute path). Refuses paths outside the checkout."""
    text = str(text or "").strip().replace("\\", "/")
    if not text:
        raise DiscoveryError(f"{what} is required")
    p = os.path.abspath(os.path.join(ROOT, text))
    base = os.path.abspath(os.path.join(ROOT, under)) if under else ROOT
    if os.path.commonpath([p, base]) != base:
        raise DiscoveryError(f"{what} must be inside {rel(base) if under else 'the repository'}: {text!r}")
    if must_exist and not os.path.isfile(p):
        raise DiscoveryError(f"{what} {text!r} does not exist")
    return rel(p), p


def _json_files(patterns):
    out = []
    for pat in patterns:
        for p in sorted(glob.glob(os.path.join(ROOT, pat))):
            if os.path.isfile(p) and rel(p) not in out:
                out.append(rel(p))
    return out


def evidence_files():
    rows = []
    for f in _json_files(["runs/evidence*.json", "runs/*/evidence*.json", "runs/_lab/evidence/*.json"]):
        d = L.cached(os.path.join(ROOT, f), L.read_json) or {}
        refs = d.get("references") if isinstance(d.get("references"), list) else []
        rows.append({"file": f, "primary": d.get("primary"), "games": d.get("games"), "seed": d.get("seed"),
                     "references": [r.get("run") or r.get("name") for r in refs if isinstance(r, dict)],
                     "ranked": bool(d.get("objective_candidates"))})
    return rows


def objective_files():
    """Objective catalogue: configs/objectives/*.json (catalogue "standard"), configs/objectives/<catalogue>/*.json (optional further catalogues)
    and the objectives written from this page (runs/_lab/objectives, catalogue "lab")."""
    rows = []
    for f in _json_files([os.path.join(OBJECTIVE_DIR, "*.json"), os.path.join(OBJECTIVE_DIR, "*", "*.json"), os.path.join(LAB_OBJECTIVE_DIR, "*.json")]):
        d = L.cached(os.path.join(ROOT, f), L.read_json) or {}
        parts = f.split("/")
        catalogue = "lab" if f.startswith(LAB_OBJECTIVE_DIR.replace(os.sep, "/")) else (parts[2] if len(parts) > 3 else "standard")
        rows.append({"file": f, "catalogue": catalogue, "name": d.get("name"), "situation": d.get("situation"), "metric": d.get("metric"),
                     "description": d.get("description")})
    return rows


def presets():
    """The discovery configuration files (configs/discovery*.toml), each with the defaults the form shows for it."""
    dcfg = _dcfg()
    out = []
    for f in _json_files([PRESET_GLOB]):
        try:
            cfg = dcfg.load(os.path.join(ROOT, f), [])
        except (dcfg.DiscoveryConfigError, ValueError, OSError) as e:
            out.append({"file": f, "error": f"{type(e).__name__}: {e}"})
            continue
        d = cfg["discovery"]
        with open(os.path.join(ROOT, f), encoding="utf-8") as fh:
            first = next((ln.lstrip("# ").strip() for ln in fh if ln.startswith("#")), "")
        kind = d["capability_kind"]
        out.append({"file": f, "label": first[:160], "capability_kind": kind, "error": None, "defaults": {
            "model": cfg["llm"]["model"], "knowledge": d["knowledge"], "search": d["search"], "sampling_budget": d["sampling_budget"],
            "shortlist": d["shortlist"], "max_revisions": d["max_revisions"], "proposals_per_revision": d["proposals_per_revision"],
            "optimize_parameters": d["optimize_parameters"], "optimizer_total_evaluations": d["optimizer_total_evaluations"],
            "library": cfg["predictive"]["library"] if kind == "predictive" else d["library"], "backend": d["backend"],
            "acceptance_mode": "predictive_dev" if kind == "predictive" else cfg["acceptance"]["mode"],
            "min_effect_floor": cfg["acceptance"]["min_effect_floor"], "min_coverage_floor": cfg["acceptance"]["min_coverage_floor"]}})
    return out


@functools.lru_cache(maxsize=1)
def native_snapshots():
    """Whether this checkout's native core exports the snapshot functions predictive runs need (read without starting a game)."""
    try:
        from pacman_gym import env as pgenv
        lib, path, tmpdir = pgenv._load_lib()
        ok = bool(getattr(lib, "has_snapshots", False))
        pgenv._release(lib._handle, path, tmpdir)
        return ok
    except Exception:
        return False


def models(cfg):
    """Installed Ollama models ({available, models, error}); read only, nothing is pulled or loaded."""
    from skillforge.discovery.llm import OllamaProvider
    try:
        names = OllamaProvider().models(_dcfg().agent_settings(cfg, "programmer"))
        return {"available": True, "endpoint": cfg["llm"]["endpoint"], "models": sorted(names), "error": None}
    except (OSError, ValueError) as e:
        return {"available": False, "endpoint": cfg["llm"]["endpoint"], "models": [], "error": f"{type(e).__name__}: {e}"}


def options(check_models=True):
    """Everything the form offers, from the discovery package itself."""
    dcfg = _dcfg()
    from skillforge.discovery import knowledge, schemas
    cfg = dcfg.load(None, [])
    d = cfg["discovery"]
    snaps = native_snapshots()
    types = [{"key": k, **v, "available": k != "predictive" or snaps,
              "unavailable_reason": None if k != "predictive" or snaps else "this checkout's native core has no snapshot support: python pacman_gym/build.py"}
             for k, v in CAPABILITY_TYPES.items()]
    return {
        "modes": [{"key": k, **v} for k, v in MODES.items()], "capability_types": types,
        "knowledge": knowledge.bundle_names(d["knowledge_dir"]), "search": ["independent", "refine"], "backends": ["direct", "crewai"],
        "situations": schemas.SITUATIONS, "metrics": schemas.METRICS, "compatible": schemas.COMPATIBLE,
        "presets": presets(), "default_preset": DEFAULT_PRESET,
        "evidence": evidence_files(), "objectives": objective_files(),
        "research": _json_files(["configs/research*.json", "runs/_lab/research/*.json"]),
        "llm": models(cfg) if check_models else None,
        "config_file": rel(dcfg.DEFAULT_PATH),
    }


def _toml(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    return json.dumps(str(v))


def _int(spec, key, label, minimum, errors):
    try:
        v = int(str(spec.get(key, "")).strip())
    except ValueError:
        errors.append(f"{label} must be a whole number >= {minimum}")
        return None
    if v < minimum:
        errors.append(f"{label} must be >= {minimum}")
        return None
    return v


def human_objective(spec, acceptance):
    """The objective typed on the page, validated by the same parser the curriculum agent's replies go through. Returns (dict, problems)."""
    from skillforge.discovery.schemas import SchemaError, parse_objective
    o = spec.get("objective") or {}
    data = {k: o.get(k) for k in ("name", "description", "weakness", "situation", "metric", "rationale")}
    for k in ("min_effect", "min_coverage"):
        try:
            data[k] = float(o.get(k))
        except (TypeError, ValueError):
            data[k] = None
    data["rationale"] = data["rationale"] or "Human-directed objective entered in the SkillForge Lab."
    try:
        parse_objective(json.dumps(data), acceptance)
    except SchemaError as e:
        return data, list(e.problems)
    return data, []


def build(spec):
    """Form -> discovery command. Returns {ok, errors, warnings, args, command, sets, mode, ...}; never writes anything."""
    dcfg = _dcfg()
    errors, warnings, sets, extra = [], [], [], []
    mode = str(spec.get("mode", ""))
    if mode not in MODES:
        return {"ok": False, "errors": [f"mode must be one of {', '.join(MODES)}"], "warnings": []}
    kind = str(spec.get("capability_type") or "reactive")
    if kind not in CAPABILITY_TYPES:
        return {"ok": False, "errors": [f"capability type must be one of {', '.join(CAPABILITY_TYPES)}"], "warnings": []}
    try:
        preset_rel, preset_abs = repo_file(spec.get("config") or DEFAULT_PRESET[kind], "configuration file", under="configs")
    except DiscoveryError as e:
        return {"ok": False, "errors": [str(e)], "warnings": []}
    if not re.fullmatch(r"configs/discovery[A-Za-z0-9_-]*\.toml", preset_rel):
        return {"ok": False, "errors": [f"the configuration must be one of the {PRESET_GLOB} files, not {preset_rel}"], "warnings": []}
    try:
        base = dcfg.load(preset_abs, [])
    except (dcfg.DiscoveryConfigError, ValueError) as e:
        return {"ok": False, "errors": [f"ConfigError in {preset_rel}: {e}"], "warnings": []}
    bd = base["discovery"]

    def put(key, value):
        section, _, name = key.partition(".")
        cur = base[section]
        for part in name.split("."):
            cur = cur.get(part) if isinstance(cur, dict) else None
        if cur != value:
            sets.append(f"{key}={_toml(value)}")

    put("discovery.capability_kind", kind)
    model = str(spec.get("model", "")).strip()
    if not model:
        errors.append("choose an LLM model (llm.model)")
    elif not re.fullmatch(r"[A-Za-z0-9._:/-]{1,120}", model):
        errors.append("the model name may use letters, digits and . _ : / - only")
    else:
        put("llm.model", model)
    knowledge = str(spec.get("knowledge") or bd["knowledge"])
    put("discovery.knowledge", knowledge)
    search = str(spec.get("search") or bd["search"])
    put("discovery.search", search)
    if search == "independent":
        v = _int(spec, "sampling_budget", "candidate budget", 1, errors)
        if v is not None:
            put("discovery.sampling_budget", v)
        v = _int(spec, "shortlist", "evaluation budget", 1, errors)
        if v is not None:
            put("discovery.shortlist", v)
    else:
        v = _int(spec, "max_revisions", "revision rounds", 0, errors)
        if v is not None:
            put("discovery.max_revisions", v)
        v = _int(spec, "proposals_per_revision", "proposals per round", 1, errors)
        if v is not None:
            put("discovery.proposals_per_revision", v)
    optimize = bool(spec.get("optimize_parameters"))
    put("discovery.optimize_parameters", optimize)
    if optimize:
        if search != "independent":
            errors.append("parameter optimisation is part of independent sampling (discovery.search = independent)")
        v = _int(spec, "optimizer_total_evaluations", "optimisation budget", 1, errors)
        if v is not None:
            put("discovery.optimizer_total_evaluations", v)
    backend = str(spec.get("backend") or bd["backend"])
    put("discovery.backend", backend)
    lib_key = "predictive.library" if kind == "predictive" else "discovery.library"
    library = str(spec.get("library") or (base["predictive"]["library"] if kind == "predictive" else bd["library"])).strip().replace("\\", "/")
    try:
        lib_rel, lib_abs = repo_file(library, "target library", must_exist=False, under="runs")
        put(lib_key, lib_rel)
        index = L.cached(os.path.join(lib_abs, "library.json"), L.read_json)
        origins = {s.get("origin") for s in (index or {}).get("skills") or [] if isinstance(s, dict)}
        hand_written = origins & {"human_reference", "diagnostic"}
        if hand_written:                          # origins never share a directory (skillforge/predictive/library.py, skillforge/skills/diagnostic.py)
            errors.append(f"{lib_rel} holds hand-written capabilities ({', '.join(sorted(hand_written))}); discovered capabilities go to a library of their own")
        elif kind == "reactive" and origins & {"llm_predictive", "mock_predictive"}:
            errors.append(f"{lib_rel} is a predictive library; reactive skills go to a reactive library")
    except DiscoveryError as e:
        errors.append(str(e))
        lib_rel = None

    evidence = str(spec.get("evidence", "")).strip()
    research = str(spec.get("research", "")).strip()
    objective_file = str(spec.get("objective_file", "")).strip()
    inline = mode == "human" and not objective_file and bool(spec.get("objective"))
    # inputs that do not belong to the mode are refused, not ignored: a human strategy must never reach an autonomous run
    stray = {"evidence": evidence and mode != "failure", "research findings": research and mode != "knowledge",
             "objective": (objective_file or spec.get("objective")) and mode != "human"}
    for what, bad in stray.items():
        if bad:
            errors.append(f"{MODES[mode]['label']} discovery does not take {what}; clear it or choose another mode")
    if mode == "failure":
        try:
            ev_rel, _ = repo_file(evidence, "evidence file")
            put("discovery.evidence", ev_rel)
            put("discovery.objective_policy", "evidence")
        except DiscoveryError as e:
            errors.append(str(e) + " (build one from a trained PPO run first)")
    if mode == "knowledge":
        try:
            r_rel, _ = repo_file(research, "research-findings file")
            extra += ["--research", r_rel]
        except DiscoveryError as e:
            errors.append(str(e))
    objective = None
    if mode == "human":
        if objective_file:
            try:
                o_rel, o_abs = repo_file(objective_file, "objective file")
                extra += ["--objective-file", o_rel]
                objective = L.cached(o_abs, L.read_json)
            except DiscoveryError as e:
                errors.append(str(e))
        elif inline:
            objective, problems = human_objective(spec, base["acceptance"])
            errors += [f"objective: {p}" for p in problems]
            if objective.get("name") and not problems:
                extra += ["--objective-file", objective_path(objective["name"])]
        else:
            errors.append("a human-directed run needs an objective: pick a file or fill in the objective")

    try:
        dcfg.load(preset_abs, sets)                                 # the discovery package's own validation of every key
    except (dcfg.DiscoveryConfigError, ValueError, KeyError) as e:
        errors.insert(0, f"ConfigError: {e}")
    if optimize and knowledge not in ("K1P", "K1R", "KP"):
        warnings.append("parameter optimisation only changes candidates that declare PARAM_* constants; the K1P, K1R and KP bundles ask for them")
    if kind == "predictive" and knowledge != "KP":
        warnings.append(f"{knowledge} does not describe the predictive reply format; KP does (docs/PREDICTIVE_CAPABILITY_DEVELOPMENT.md)")
    if kind == "predictive" and not native_snapshots():
        errors.append("predictive runs need a native core with snapshot support; build this checkout's core: python pacman_gym/build.py")
    args = ["-m", "skillforge.discovery", "run"] + (["--config", preset_rel] if preset_rel != DEFAULT_PRESET["reactive"] else [])
    for s in sets:
        args += ["--set", s]
    args += extra
    name = f"{kind}_{mode}_{knowledge}_{time.strftime('%Y%m%d-%H%M%S')}"
    return {"ok": not errors, "errors": errors, "warnings": warnings, "sets": sets, "args": args, "mode": mode, "name": name,
            "capability_kind": kind, "config": preset_rel, "library": lib_rel, "objective": objective, "objective_to_write": objective if inline and not errors else None}


def objective_path(name):
    return f"{LAB_OBJECTIVE_DIR.replace(os.sep, '/')}/{name}.json"


def write_objective(objective):
    """Write a form objective under runs/_lab/objectives/ (never overwrites a different objective of the same name)."""
    path = os.path.join(ROOT, *objective_path(objective["name"]).split("/"))
    if os.path.exists(path):
        if L.cached(path, L.read_json) == objective:
            return path
        raise DiscoveryError(f"{rel(path)} already holds a different objective; choose another objective name", 409)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(objective, f, indent=1, sort_keys=True)
    return path


def evidence_plan(spec):
    """Form -> `discovery evidence` command: measured failures of a trained PPO run (plays games; no LLM)."""
    run = str(spec.get("run", "")).strip()
    if not RUN_RE.match(run):
        raise DiscoveryError(f"{run!r} is not a run name (a folder directly under runs/)")
    if not os.path.isfile(os.path.join(L.RUNS_DIR, run, "model.zip")):
        raise DiscoveryError(f"runs/{run}/model.zip does not exist; choose a finished PPO run")
    out = str(spec.get("out") or f"runs/_lab/evidence/evidence_{run}.json").strip()
    out_rel, out_abs = repo_file(out, "evidence output", must_exist=False, under="runs")
    if os.path.exists(out_abs):
        raise DiscoveryError(f"{out_rel} exists and is never overwritten; choose another output name", 409)
    try:
        games = int(spec.get("games") or 40)
    except ValueError:
        raise DiscoveryError("games must be a whole number")
    if not 1 <= games <= 1000:
        raise DiscoveryError("games must be between 1 and 1000")
    ref = f'[{{name = "ppo", run = "runs/{run}"}}]'
    args = ["-m", "skillforge.discovery", "evidence", "--set", f"evaluation.ppo_relative.references={ref}",
            "--out", out_rel, "--games", str(games)]
    dcfg = _dcfg()
    try:
        dcfg.load(None, [f"evaluation.ppo_relative.references={ref}"])
    except (dcfg.DiscoveryConfigError, ValueError) as e:
        raise DiscoveryError(f"ConfigError: {e}")
    return {"tool": "evidence", "run": run, "out": out_rel, "args": args, "games": games, "name": run}


def _library_origins(lib_abs):
    index = L.cached(os.path.join(lib_abs, "library.json"), L.read_json)
    return {s.get("origin") for s in (index or {}).get("skills") or [] if isinstance(s, dict)} - {None}


def references_plan(spec):
    """Form -> `discovery predictive-references`: the hand-written predictive reference capabilities and their manifest, written into a
    predictive library of their own (no LLM, no games played)."""
    from skillforge.predictive import reference
    lib_rel, lib_abs = repo_file(spec.get("library") or "runs/predictive_library", "reference library", must_exist=False, under="runs")
    if _library_origins(lib_abs) - {"human_reference"}:
        raise DiscoveryError(f"{lib_rel} already holds capabilities of another origin; human references need a library of their own")
    names = [str(n) for n in spec.get("names") or []]
    bad = [n for n in names if n not in reference.SOURCES]
    if bad:
        raise DiscoveryError(f"unknown reference capabilities {bad}; choose from {sorted(reference.SOURCES)}")
    args = ["-m", "skillforge.discovery", "predictive-references", "--library", lib_rel] + (["--names", *names] if names else [])
    return {"tool": "references", "library": lib_rel, "args": args, "name": os.path.basename(lib_rel), "out": lib_rel}


def manifest_plan(spec):
    """Form -> `discovery library snapshot`: freeze a manifest of a library's capabilities for hybrid PPO. A predictive manifest holds one
    origin only (the CLI refuses a mix); a reactive one is the library's production snapshot."""
    lib_rel, lib_abs = repo_file(spec.get("library"), "library", must_exist=False, under="runs")
    if not os.path.isfile(os.path.join(lib_abs, "library.json")):
        raise DiscoveryError(f"{lib_rel} is not a skill library (no library.json)")
    origins = _library_origins(lib_abs)
    predictive = bool(origins & {"human_reference", "llm_predictive", "mock_predictive"})
    args = ["-m", "skillforge.discovery", "library", "snapshot", "--library", lib_rel]
    if predictive:
        origin = str(spec.get("origin") or (next(iter(origins)) if len(origins) == 1 else ""))
        if origin not in origins:
            raise DiscoveryError(f"{lib_rel} holds capabilities of {sorted(origins)}; choose one origin for the manifest")
        args = args[:3] + ["--config", DEFAULT_PRESET["predictive"]] + args[3:] + ["--origin", origin]
    elif not origins:
        raise DiscoveryError(f"{lib_rel} has no capabilities to freeze")
    return {"tool": "manifest", "library": lib_rel, "args": args, "name": os.path.basename(lib_rel), "out": f"{lib_rel}/manifests",
            "capability_kind": "predictive" if predictive else "reactive"}


TOOLS = {"evidence": evidence_plan, "references": references_plan, "manifest": manifest_plan}


def tool_plan(spec):
    tool = str(spec.get("tool") or "evidence")
    if tool not in TOOLS:
        raise DiscoveryError(f"tool must be one of {', '.join(TOOLS)}")
    return TOOLS[tool](spec)


def libraries(runs_dir=None):
    """Skill libraries under runs/ (reactive and predictive), for the manifest form."""
    from lab import skills as skills_mod
    out = []
    for d in skills_mod.Catalogue(runs_dir=runs_dir).scan()["libraries"]:
        origins = sorted(_library_origins(d))
        out.append({"library": rel(d), "origins": origins,
                    "capability_kind": "predictive" if set(origins) & {"human_reference", "llm_predictive", "mock_predictive"} else "reactive"})
    return out


# ---- progress and results, read from the records a discovery run writes --------------------------------------------------------------------------

STAGES = [("starting", "Starting"), ("objective", "Objective"), ("generating", "Generating candidates"), ("evaluating", "Evaluating"),
          ("shortlist", "Full evaluation of the shortlist"), ("optimising", "Parameter optimisation"), ("finished", "Finished")]
STAGE_OF = {"objective": "objective", "duplicate_objective": "objective", "malformed_response": "generating", "duplicate_candidate": "generating",
            "unreadable_sample": "generating", "behaviour_duplicate": "evaluating", "evaluated": "evaluating", "shortlisted": "shortlist",
            "parameters_chosen": "optimising", "finished": "finished"}


def read_events(path, limit=5000):
    out = []
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    out.append(json.loads(line))
                except ValueError:
                    continue
                if len(out) >= limit:
                    break
    except OSError:
        pass
    return out


def run_progress(run_dir):
    """Stage, counts and failures of one discovery run directory, from events.jsonl and (when finished) result.json."""
    events = read_events(os.path.join(run_dir, "events.jsonl"))
    run = L.cached(os.path.join(run_dir, "run.json"), L.read_json) or {}
    result = L.cached(os.path.join(run_dir, "result.json"), L.read_json)          # None while the run is in progress
    counts = {}
    for e in events:
        counts[e.get("kind")] = counts.get(e.get("kind"), 0) + 1
    stage = STAGE_OF.get(events[-1].get("kind"), "generating") if events else "starting"
    objectives = [{k: e.get(k) for k in ("index", "name", "situation", "metric", "description", "source", "min_effect", "min_coverage")}
                  for e in events if e.get("kind") == "objective"]
    rejected = [{"candidate": e.get("candidate"), "status": e.get("status"), "stage": e.get("last_stage"), "failed": e.get("failed") or []}
                for e in events if e.get("kind") == "evaluated" and e.get("status") != "accepted"]
    malformed = [{"candidate": e.get("candidate"), "problems": e.get("problems") or []}
                 for e in events if e.get("kind") in ("malformed_response", "unreadable_sample")]
    cfg = run.get("config") or {}
    d = cfg.get("discovery") or {}
    out = {"run_id": run.get("run_id") or os.path.basename(run_dir), "dir": rel(run_dir), "stage": stage,
           "imported": os.path.isfile(os.path.join(run_dir, "import.json")) and "/_library/discovery/" in "/" + rel(run_dir),
           "stage_label": dict(STAGES)[stage], "elapsed": events[-1].get("t") if events else None,
           "objectives": objectives,
           "counts": {"evaluated": counts.get("evaluated", 0), "accepted": sum(1 for e in events if e.get("kind") == "evaluated" and e.get("status") == "accepted"),
                      "rejected": len(rejected), "code_duplicates": counts.get("duplicate_candidate", 0),
                      "behaviour_duplicates": counts.get("behaviour_duplicate", 0), "unreadable": len(malformed),
                      "shortlisted": counts.get("shortlisted", 0), "optimised": counts.get("parameters_chosen", 0)},
           "rejected": rejected[-50:], "malformed": malformed[-20:],
           "settings": {"model": ((run.get("agents") or {}).get("programmer") or {}).get("model"), "knowledge": (run.get("knowledge") or {}).get("name") or d.get("knowledge"),
                        "search": d.get("search"), "evidence": d.get("evidence") or None, "objective_policy": d.get("objective_policy"),
                        "objective_source": run.get("objective_source"), "origin": run.get("origin"),
                        "capability_kind": d.get("capability_kind") or "reactive", "started": run.get("started"), "author": run.get("author"),
                        "acceptance_mode": "predictive_dev" if d.get("capability_kind") == "predictive" else (cfg.get("acceptance") or {}).get("mode")},
           "status": None, "finished": result is not None, "metrics": None, "accepted": []}
    if d.get("capability_kind") == "predictive":
        out["predictive"] = predictive_evaluations(run_dir)
    if isinstance(result, dict):
        m = result.get("metrics") or {}
        out["status"] = result.get("status")
        out["note"] = result.get("note")
        out["metrics"] = {k: m.get(k) for k in ("candidates_total", "candidates_evaluated", "malformed_responses", "duplicate_proposals", "behaviour_duplicates",
                                                 "distinct_behaviours", "generation_seconds", "evaluation_seconds", "discovery_rate")}
        out["accepted"] = [{"objective": (o.get("objective") or {}).get("name"), "skill_id": o.get("skill_id"), "reason": o.get("reason")}
                           for o in result.get("objectives") or [] if o.get("skill_id")]
        out["objective_results"] = [{"objective": (o.get("objective") or {}).get("name"), "status": o.get("status"), "reason": o.get("reason")}
                                    for o in result.get("objectives") or []]
    return out


def predictive_evaluations(run_dir, limit=40):
    """Per evaluated candidate of a predictive run: status, failed requirements and the branched-advice diagnostic, read from
    candidates/<id>/evaluation.json (development evidence only; nothing is recomputed). Missing fields stay None."""
    rows = []
    cdir = os.path.join(run_dir, "candidates")
    try:
        names = sorted(os.listdir(cdir))
    except OSError:
        return rows
    for n in names:
        ev = L.cached(os.path.join(cdir, n, "evaluation.json"), L.read_json)
        if not isinstance(ev, dict) or ev.get("tier") != "predictive":
            continue
        adv = (ev.get("diagnostics") or {}).get("dev_advice") or {}
        sim = ((ev.get("stages") or {}).get("structural") or {}).get("simulation") or {}
        rows.append({"candidate": n, "status": ev.get("status"), "accepted": ev.get("accepted"), "failed": ev.get("failed_requirements") or [],
                     "advice": {k: adv.get(k) for k in ("branched", "benefit", "harm", "neutral", "same_as_controller", "life_lost_delta", "pellets_delta", "horizon")}
                     if adv else None, "simulation": sim or None})
        if len(rows) >= limit:
            break
    return rows


def discovery_runs(runs_dir=None, limit=60):
    """Discovery run directories under runs/ (newest first), light rows for the run list. Found by the Skills catalogue's scan."""
    from lab import skills as skills_mod
    rows = []
    for d in skills_mod.Catalogue(runs_dir=runs_dir).scan()["runs"]:
        try:
            mtime = os.stat(os.path.join(d, "events.jsonl")).st_mtime
        except OSError:
            mtime = os.stat(os.path.join(d, "run.json")).st_mtime
        rows.append((mtime, d))
    out = []
    for mtime, d in sorted(rows, reverse=True)[:limit]:
        run = L.cached(os.path.join(d, "run.json"), L.read_json) or {}
        result = L.cached(os.path.join(d, "result.json"), L.read_json)
        cfg = run.get("config") or {}
        out.append({"dir": rel(d), "run_id": run.get("run_id") or os.path.basename(d), "updated": mtime,
                    "status": (result or {}).get("status") or "running or interrupted",
                    "model": ((run.get("agents") or {}).get("programmer") or {}).get("model"),
                    "knowledge": (run.get("knowledge") or {}).get("name"), "search": (cfg.get("discovery") or {}).get("search"),
                    "objective_source": run.get("objective_source"), "origin": run.get("origin"),
                    "capability_kind": (cfg.get("discovery") or {}).get("capability_kind") or "reactive"})
    return out


def newest_run_dir(library_rel, since):
    """The discovery run a Lab job started: the newest directory under <library>/discovery created after the job started."""
    base = os.path.join(ROOT, *library_rel.split("/"), "discovery")
    best = None
    for p in glob.glob(os.path.join(base, "*", "run.json")):
        t = os.stat(p).st_mtime
        if t >= since - 1 and (best is None or t > best[0]):
            best = (t, os.path.dirname(p))
    return best[1] if best else None


def resolve_run_dir(text, runs_dir=None):
    runs = os.path.abspath(runs_dir or L.RUNS_DIR)
    p = os.path.abspath(os.path.join(ROOT, str(text or "").replace("\\", "/")))
    if os.path.commonpath([p, runs]) != runs or not os.path.isfile(os.path.join(p, "run.json")):
        raise DiscoveryError(f"{text!r} is not a discovery run directory under runs/", 404)
    return p
