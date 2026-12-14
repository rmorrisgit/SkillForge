"""Experiment metadata embedded in replays: what the experiment Library and reproducible-training workflows need to know
about the model a replay came from, stored in replay["experiment"] (schema skillforge-replay-experiment/1).

The replay format stays skillforge-replay/1. The browser viewer, replay.mjs and older tools ignore fields they do not
know, so replays with and without "experiment" both play and verify; the five bundled replays recorded before this
existed have none and remain valid ("legacy").

Everything here is read from the run's own artifacts, never reconstructed or re-evaluated:
    config.json         the complete resolved configuration (embedded: about 2 KB)
    meta.json           git commit, package versions, native library hash, stored training_hash / eval_hash (selected keys)
    train_summary.json  actual trained timesteps of the final model
    evals.jsonl         the aggregate evaluation already recorded for this checkpoint (a small summary is embedded)
    model / checkpoint  referenced by path, size and sha256, never embedded
Large artifacts (eval_history.csv, evals.jsonl, models) are only referenced; the Library can include them in exports.

Layout of replay["experiment"]:
    schema, environment
    config            resolved config.json                   config_source  {kind, from, sha256}
    config_schema     {supported, unsupported_sections}: sections of the configuration this version's skillforge.config does not
                      know (written by a different SkillForge version); their hashes are then not verifiable here
    hashes            {training, evaluation (stored in meta.json), recomputed: {training, evaluation}, comparable, match}
    engine            {environment, frame_skip, max_episode_steps, engine_source_sha256, native_library_sha256}
    training          {requested_budget, trained_timesteps, checkpoint, checkpoint_timesteps, checkpoint_freq, n_envs, complete}
    policy            {algorithm, observation, action_mask, actions}       (environment specific, see DESCRIBERS)
    reward            {objective, weights}
    evaluation        {suite, aggregate: summary of evals.jsonl for this checkpoint or null, reference}
    provenance        flat scalar dict from meta.json
    artifacts         {run, files: {name: {bytes, sha256}}, model: {file, bytes, sha256}}
    extensions        open namespace for other experiment kinds. A configuration with a hybrid section (or meta.json with
                      hybrid provenance) fills extensions["hybrid"] (config, meta, file references) and extensions["skills"]
                      (manifest_ref, skills with sha256, usage_telemetry file) automatically. For hybrid PPO:
        extensions["skills"] = {"manifest": {...} or "manifest_ref": {"file", "sha256"}, "usage_telemetry": {"series": <key of
        replay["telemetry"]>}}; the series must have one entry per action (checked here and by replay.verify)

Standard library plus skillforge.config only (no torch), so the Lab can validate embedded metadata cheaply."""
import hashlib, json, math, os

from skillforge import config as config_mod
from skillforge import lineage as lineage_mod

SCHEMA = "skillforge-replay-experiment/1"
MAX_BYTES = 64 * 1024                       # an embedded record is about 6 KB; this only stops runaway extensions
PROVENANCE_KEYS = ("git_commit", "git_dirty", "python", "torch", "stable_baselines3", "sb3_contrib", "gymnasium", "numpy",
                   "native_library_sha256", "algorithm", "started")
ACTIONS_PACMAN = ["no-op", "up", "down", "left", "right"]


def unsupported_sections(cfg):
    """Top-level configuration sections skillforge.config does not know (written by a different SkillForge version)."""
    return sorted(set(cfg) - set(config_mod.SECTIONS) - {"curriculum"})     # [curriculum] is optional, present only when enabled


def author():
    """Who ran the experiment, best effort and never required: $SKILLFORGE_AUTHOR, else `git config user.name`, else None."""
    name = os.environ.get("SKILLFORGE_AUTHOR", "").strip()
    if name:
        return name[:100]
    try:
        import subprocess
        out = subprocess.run(["git", "config", "user.name"], cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                             capture_output=True, text=True, timeout=3)
        return out.stdout.strip()[:100] or None
    except (OSError, subprocess.SubprocessError):
        return None


def experiment_type(cfg, meta=None):
    """'hybrid_ppo' or 'standard_ppo': the one rule training records and every reader (Lab, Compare, replays) uses."""
    return "hybrid_ppo" if config_mod.is_hybrid(cfg, meta) else "standard_ppo"


def git(*args):
    """`git -C <repository> ...` output, or None (no git, not a checkout). A dirty working tree is recorded, never required."""
    import subprocess
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        r = subprocess.run(["git", "-C", root, *args], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def general(experiment_kind):
    """The general metadata every SkillForge run records (training meta.json and discovery run.json): what kind of run, who, when,
    from which commit and on what machine. Technical fields only; nothing here changes a result or a hash."""
    import platform
    import sys
    import time
    return {"experiment_type": experiment_kind, "author": author(), "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "git_commit": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain")),
            "python": sys.version.split()[0], "platform": platform.platform(), "cpu_count": os.cpu_count()}


HYBRID_FILES = ("hybrid_eval.jsonl", "hybrid_telemetry.json")


def hybrid_extensions(run_dir, cfg, meta):
    """Hybrid PPO configuration and skill provenance, copied from the run's own config.json / meta.json (never generated).
    Returns {} for ordinary runs. The discovery code that wrote these keys is not needed to read them."""
    hy_cfg, hy_meta = cfg.get("hybrid"), meta.get("hybrid")
    if not config_mod.is_hybrid(cfg, meta):            # a standard run's default (empty) hybrid section is not a hybrid run
        return {}
    hy_cfg = hy_cfg if isinstance(hy_cfg, dict) else {}
    hy_meta = hy_meta if isinstance(hy_meta, dict) else {}
    files = {n: r for n in HYBRID_FILES if (r := file_ref(os.path.join(run_dir, n)))}
    skills = {"manifest_ref": {"file": hy_cfg.get("manifest"), "manifest_hash": hy_meta.get("manifest_hash"),
                               "library": hy_cfg.get("library"), "allow_non_production": hy_cfg.get("allow_non_production")},
              "skills": hy_meta.get("skills") or [], "action_map": hy_meta.get("action_map")}
    if "hybrid_telemetry.json" in files:
        skills["usage_telemetry"] = {"file": "hybrid_telemetry.json", **files["hybrid_telemetry.json"]}
    return {"hybrid": {"config": hy_cfg, "features": cfg.get("features"), "meta": hy_meta, "files": files}, "skills": skills}


def describe_pacman(cfg):
    return {"algorithm": "MaskablePPO" if config_mod.mask_mode(cfg) != "none" else "PPO",
            "observation": {"id": "features_v2", "source": "skillforge/features.py"},
            "action_mask": config_mod.mask_mode(cfg), "actions": ACTIONS_PACMAN}


# environment id -> function(cfg) describing the policy's observation and actions. A new environment registers here.
DESCRIBERS = {"pacman": describe_pacman}


def file_ref(path):
    """{bytes, sha256} of a file, or None if it does not exist."""
    if not os.path.isfile(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return {"bytes": os.path.getsize(path), "sha256": h.hexdigest()}


def _json(path):
    try:
        with open(path, encoding="utf-8") as f:
            v = json.load(f)
        return v if isinstance(v, dict) else None
    except (OSError, ValueError):
        return None


def _rel(path):
    root = config_mod.ROOT
    try:
        if os.path.commonpath([os.path.abspath(path), root]) == root:
            return os.path.relpath(path, root).replace(os.sep, "/")
    except ValueError:
        pass
    return os.path.basename(os.path.normpath(path))


def aggregate_for(run_dir, label, suite_name):
    """The aggregate evaluation evals.jsonl already holds for this model (label 'final' or the checkpoint's timestep),
    reduced to the headline numbers. Returns (aggregate or None, reason or None). Nothing is evaluated here."""
    path = os.path.join(run_dir, "evals.jsonl")
    if not os.path.isfile(path):
        return None, "the run has no evals.jsonl"
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if str(rec.get("label")) != str(label):
                    continue
                s = ((rec.get("suites") or {}).get(suite_name) or {}).get("summary")
                if not isinstance(s, dict):
                    return None, f"the evaluation record for {label} has no suite {suite_name}"
                first = s.get("first_level_clear_ticks")
                get = lambda k, f="mean": (s.get(k) or {}).get(f) if isinstance(s.get(k), dict) else None
                return {"label": str(label), "timesteps": rec.get("timesteps"), "suite": suite_name,
                        "eval_hash": rec.get("eval_hash"), "episodes": s.get("episodes"),
                        "completion_rate": s.get("completion_rate"), "score_mean": get("score"), "score_std": get("score", "std"),
                        "score_max": get("score", "max"), "levels_cleared_mean": get("levels_cleared"),
                        "first_level_fraction_mean": get("first_level_fraction"), "deaths_mean": get("deaths"),
                        "steps_mean": get("steps"),
                        "first_level_clear_ticks_mean": first.get("mean") if isinstance(first, dict) else None}, None
    except (OSError, ValueError):
        return None, "evals.jsonl could not be read"
    return None, f"no evaluation was recorded at {label} (evals run every eval.freq steps and at the end)"


def build_experiment(run_dir, cfg, *, checkpoint, checkpoint_timesteps, suite_name, environment="pacman", extensions=None, engine=None):
    """The experiment record for a replay of run_dir's final model (checkpoint None) or a checkpoint (its timestep).
    checkpoint_timesteps: the loaded model's own num_timesteps. Returns the dict to store as replay["experiment"]."""
    describe = DESCRIBERS.get(environment)
    if describe is None:
        raise ValueError(f"unknown environment {environment!r}; register it in experiment_meta.DESCRIBERS")
    meta = _json(os.path.join(run_dir, "meta.json"))
    summary = _json(os.path.join(run_dir, "train_summary.json"))
    unavailable = [n for n, v in (("meta.json", meta), ("train_summary.json", summary)) if v is None]
    meta = meta or {}
    label = "final" if checkpoint is None else int(checkpoint)
    trained = checkpoint_timesteps
    if checkpoint is None and summary and isinstance(summary.get("total_timesteps"), int):
        trained = summary["total_timesteps"]                   # the finished run's own count, not re-derived
    th, eh = config_mod.training_hash(cfg), config_mod.eval_hash(cfg)
    stored_t, stored_e = meta.get("training_hash"), meta.get("eval_hash")
    unsup = unsupported_sections(cfg)
    comparable = not unsup                                    # the hash covers only the sections this version knows
    config_ref = file_ref(os.path.join(run_dir, "config.json"))
    files = {n: r for n in ("config.json", "meta.json", "train_summary.json", "eval_history.csv", "evals.jsonl")
             if (r := file_ref(os.path.join(run_dir, n)))}
    model_file = "model.zip" if checkpoint is None else f"checkpoints/model_{int(checkpoint)}_steps.zip"
    model = file_ref(os.path.join(run_dir, *model_file.split("/")))
    aggregate, reason = aggregate_for(run_dir, label, suite_name)
    suite = next((s for s in cfg["eval"]["suites"] if s["name"] == suite_name), {})
    lin = lineage_mod.for_run(run_dir, checkpoint=checkpoint, current_steps=int(trained))
    exp = {
        "schema": SCHEMA, "environment": environment,
        "config": cfg,
        "config_source": {"kind": "original", "from": f"{_rel(run_dir)}/config.json", "sha256": (config_ref or {}).get("sha256")},
        "config_schema": {"supported": comparable, "unsupported_sections": unsup},
        "hashes": {"training": stored_t, "evaluation": stored_e, "recomputed": {"training": th, "evaluation": eh},
                   "comparable": comparable,
                   "match": None if not (stored_t and stored_e) or not comparable else (stored_t == th and stored_e == eh)},
        "engine": {"environment": environment, **(engine or {})},
        "training": {"requested_budget": cfg["train"]["total_timesteps"], "trained_timesteps": int(trained), "checkpoint": label,
                     "checkpoint_timesteps": int(checkpoint_timesteps), "checkpoint_freq": cfg["train"].get("checkpoint_freq"),
                     "n_envs": cfg["train"].get("n_envs"), "complete": summary is not None,
                     "inherited_ppo_steps": lin.get("inherited_ppo_steps"),
                     "cumulative_ppo_steps": lin.get("cumulative_ppo_steps"),
                     "lineage_status": lin.get("status")},
        "policy": describe(cfg),
        "reward": {"objective": cfg["reward"]["objective"], "weights": cfg["reward"]["weights"],
                   **({"configuration": meta["reward_configuration"]} if isinstance(meta.get("reward_configuration"), dict) else {})},
        "evaluation": {"suite": suite_name, "deterministic": suite.get("deterministic"), "aggregate": aggregate,
                       "aggregate_unavailable": reason,
                       "reference": {"records": "evals.jsonl", "history": "eval_history.csv", "label": str(label)}},
        "provenance": {k: meta[k] for k in PROVENANCE_KEYS if k in meta},
        "artifacts": {"run": _rel(run_dir), "files": files,
                      "model": {"file": f"{_rel(run_dir)}/{model_file}", **model} if model else None},
        "lineage": lin,
        "unavailable": unavailable,
        "extensions": {**hybrid_extensions(run_dir, cfg, meta), **(extensions or {})},
    }
    return exp


def _scalar(v):
    return v is None or isinstance(v, (str, bool)) or (isinstance(v, (int, float)) and math.isfinite(v))


def validate_experiment(replay):
    """Check a replay's embedded experiment record against the rest of the replay and against skillforge.config.
    Returns (errors, warnings). A replay without the record (recorded before it existed) has neither."""
    exp = replay.get("experiment")
    if exp is None:
        return [], []
    errors, warnings = [], []
    err = errors.append
    if not isinstance(exp, dict) or exp.get("schema") != SCHEMA:
        return [f"experiment: unknown schema {exp.get('schema') if isinstance(exp, dict) else exp!r} (expected {SCHEMA})"], []
    try:
        if len(json.dumps(exp)) > MAX_BYTES:
            err(f"experiment: record is larger than {MAX_BYTES // 1024} KiB")
    except (TypeError, ValueError):
        err("experiment: record is not JSON serialisable")
        return errors, warnings
    src = replay.get("source") if isinstance(replay.get("source"), dict) else {}
    eng = replay.get("engine") if isinstance(replay.get("engine"), dict) else {}
    cfg = exp.get("config")
    if exp.get("environment") not in DESCRIBERS:
        warnings.append(f"experiment: environment {exp.get('environment')!r} is not known to this version")
    if not isinstance(cfg, dict):
        err("experiment.config must be the resolved configuration")
        return errors, warnings
    try:
        eh = config_mod.eval_hash(cfg)
    except (KeyError, TypeError, ValueError, AttributeError):
        err("experiment.config is not a complete SkillForge configuration (its hashes cannot be computed)")
        return errors, warnings
    th_missing_init = None
    try:
        th = config_mod.training_hash(cfg)
    except OSError as exc:
        init_p = (cfg.get("train") or {}).get("init_model")
        if init_p and not os.path.exists(init_p):
            th = None
            th_missing_init = init_p
            warnings.append(f"experiment: train.init_model {init_p!r} is not on this machine, so training_hash cannot be recomputed here (evaluation hash still verified)")
        else:
            err(f"experiment.config training_hash could not be computed: {exc}")
            return errors, warnings
    except (KeyError, TypeError, ValueError, AttributeError):
        err("experiment.config is not a complete SkillForge configuration (its hashes cannot be computed)")
        return errors, warnings
    h = exp.get("hashes") if isinstance(exp.get("hashes"), dict) else {}
    rec = h.get("recomputed") if isinstance(h.get("recomputed"), dict) else {}
    if (th is not None and rec.get("training") != th) or rec.get("evaluation") != eh:
        err("experiment.hashes.recomputed does not match the embedded configuration")
    unsup = unsupported_sections(cfg)
    schema = exp.get("config_schema") if isinstance(exp.get("config_schema"), dict) else {}
    if schema and schema.get("unsupported_sections") != unsup:
        err("experiment.config_schema does not match the embedded configuration's sections")
    if unsup:
        warnings.append(f"experiment: the configuration has sections {', '.join(unsup)} that this version's skillforge.config does not "
                        "know; the training hash is not verifiable here (the evaluation hash still is)")
    for name, got, label in (("training", th, "training_hash"), ("evaluation", eh, "eval_hash")):
        if got is None and th_missing_init and name == "training":
            continue
        stored = h.get(name)
        if stored is None:
            warnings.append(f"experiment: no stored {label} to compare with (meta.json missing or older)")
        elif stored != got and not (unsup and name == "training"):
            err(f"experiment: the embedded configuration hashes to {got}, but the run stored {label} {stored}")
    for key, want, label in (("training_hash", th, "training"), ("eval_hash", eh, "evaluation")):
        if want is None and th_missing_init and key == "training_hash":
            continue
        if src.get(key) is not None and src[key] != want and not (unsup and key == "training_hash"):
            err(f"experiment: source.{key} {src[key]} differs from the embedded configuration's {label} hash {want}")
    ee = exp.get("engine") if isinstance(exp.get("engine"), dict) else {}
    for k in ("frame_skip", "max_episode_steps", "engine_source_sha256", "native_library_sha256"):
        if k in ee and ee[k] is not None and eng.get(k) is not None and ee[k] != eng[k]:
            err(f"experiment.engine.{k} differs from the replay's engine block")
    checks = [("source.seed", src.get("seed"), (cfg.get("train") or {}).get("seed")),
              ("source.objective", src.get("objective"), (cfg.get("reward") or {}).get("objective")),
              ("source.action_mask", src.get("action_mask"), config_mod.mask_mode(cfg)),
              ("source.eval_seed", src.get("eval_seed"), (cfg.get("eval") or {}).get("seed")),
              ("engine.frame_skip", eng.get("frame_skip"), (cfg.get("env") or {}).get("frame_skip")),
              ("engine.max_episode_steps", eng.get("max_episode_steps"), (cfg.get("env") or {}).get("max_episode_steps"))]
    for name, a, b in checks:
        if a is not None and a != b:
            err(f"experiment: {name} is {a!r} but the embedded configuration says {b!r}")
    suite = next((s for s in (cfg.get("eval") or {}).get("suites", []) if s.get("name") == src.get("suite")), None)
    if src.get("suite") is not None and suite is None:
        err(f"experiment: suite {src.get('suite')!r} is not in the embedded configuration")
    elif suite and src.get("deterministic") is not None and suite.get("deterministic") != src["deterministic"]:
        err("experiment: source.deterministic differs from the embedded suite")
    t = exp.get("training") if isinstance(exp.get("training"), dict) else {}
    if t.get("requested_budget") != (cfg.get("train") or {}).get("total_timesteps"):
        err("experiment.training.requested_budget differs from the configuration's train.total_timesteps")
    for k in ("trained_timesteps", "checkpoint_timesteps"):
        if not isinstance(t.get(k), int) or isinstance(t.get(k), bool) or t[k] < 1:
            err(f"experiment.training.{k} must be a positive integer")
    if t.get("checkpoint") != src.get("checkpoint"):
        err(f"experiment.training.checkpoint {t.get('checkpoint')!r} differs from source.checkpoint {src.get('checkpoint')!r}")
    if src.get("timesteps") is not None and t.get("checkpoint_timesteps") != src["timesteps"]:
        err("experiment.training.checkpoint_timesteps differs from source.timesteps")
    if isinstance(t.get("checkpoint"), int) and t.get("trained_timesteps") != t["checkpoint"]:
        err("experiment.training: a checkpoint's trained_timesteps must equal its checkpoint timestep")
    if t.get("checkpoint") == "final" and isinstance(t.get("trained_timesteps"), int) and t["trained_timesteps"] < \
            (t.get("requested_budget") or 0) and t.get("complete"):
        warnings.append("experiment: the finished run trained fewer steps than requested")
    pol = exp.get("policy") if isinstance(exp.get("policy"), dict) else {}
    if pol.get("action_mask") != config_mod.mask_mode(cfg):
        err("experiment.policy.action_mask differs from the configuration")
    rw = exp.get("reward") if isinstance(exp.get("reward"), dict) else {}
    if rw.get("objective") != (cfg.get("reward") or {}).get("objective") or rw.get("weights") != (cfg.get("reward") or {}).get("weights"):
        err("experiment.reward differs from the configuration")
    prov = exp.get("provenance")
    if not isinstance(prov, dict) or not all(isinstance(k, str) and _scalar(v) for k, v in prov.items()):
        err("experiment.provenance must be a flat dict of scalars")
    elif prov.get("git_dirty"):
        warnings.append("experiment: the run was trained from a modified working tree (git_dirty)")
    agg = (exp.get("evaluation") or {}).get("aggregate")
    if agg is not None:
        if not isinstance(agg, dict) or not all(_scalar(v) for v in agg.values()):
            err("experiment.evaluation.aggregate must be a flat dict of scalars")
        elif agg.get("eval_hash") not in (None, eh):
            err("experiment.evaluation.aggregate comes from a different evaluation protocol than the configuration")
    elif (exp.get("evaluation") or {}).get("aggregate_unavailable"):
        warnings.append("experiment: " + str(exp["evaluation"]["aggregate_unavailable"]))
    ext = exp.get("extensions")
    if not isinstance(ext, dict):
        err("experiment.extensions must be a dict")
    else:
        skills = ext.get("skills")
        if skills is not None:
            if not isinstance(skills, dict):
                err("experiment.extensions.skills must be a dict")
            else:
                series = (skills.get("usage_telemetry") or {}).get("series") if isinstance(skills.get("usage_telemetry"), dict) else None
                tele = replay.get("telemetry") or {}
                if series is not None and (series not in tele or tele[series] is None):
                    err(f"experiment.extensions.skills.usage_telemetry.series {series!r} is not in the replay's telemetry")
                if "manifest" not in skills and "manifest_ref" not in skills:
                    warnings.append("experiment.extensions.skills has neither a manifest nor a manifest_ref")
    lin = exp.get("lineage") if isinstance(exp.get("lineage"), dict) else (ext.get("lineage") if isinstance(ext, dict) else None)
    if lin is not None:
        if not isinstance(lin, dict) or lin.get("schema") != lineage_mod.SCHEMA:
            err(f"experiment.lineage has invalid schema (expected {lineage_mod.SCHEMA})")
        else:
            cur_s, inh_s, cum_s = lin.get("current_ppo_steps"), lin.get("inherited_ppo_steps"), lin.get("cumulative_ppo_steps")
            if isinstance(cur_s, int) and isinstance(inh_s, int) and cum_s != cur_s + inh_s:
                err("experiment.lineage.cumulative_ppo_steps does not equal current_ppo_steps + inherited_ppo_steps")
            if lin.get("status") in ("partial", "unknown"):
                warnings.append("experiment: training lineage is " + str(lin.get("status")))
    return errors, warnings
