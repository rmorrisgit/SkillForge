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
import hashlib, json, math, os, re, shutil

from skillforge import config as config_mod
from skillforge import lineage as lineage_mod
from skillforge import normalization as norm_mod

SCHEMA = "skillforge-replay-experiment/1"
SOURCE_PROVENANCE_SCHEMA = "skillforge-source-snapshot/1"
MAX_BYTES = 64 * 1024                       # an embedded record is about 6 KB; this only stops runaway extensions
PROVENANCE_KEYS = ("git_commit", "git_dirty", "source_tree_sha256", "source_snapshot_sha256",
                   "python", "torch", "stable_baselines3", "sb3_contrib", "gymnasium", "numpy",
                   "native_library_sha256", "algorithm", "started")
ACTIONS_PACMAN = ["no-op", "up", "down", "left", "right"]

_SOURCE_EXCLUDED_DIRS = frozenset({
    ".git", ".hg", ".svn", ".venv", "venv", "env", ".env", "node_modules", "__pycache__",
    ".pytest_cache", ".mypy_cache", ".ruff_cache", ".tox", ".eggs", "dist", "build",
    "runs", "reference_runs", "capabilities", "tmp", ".tmp", ".cache", ".idea", ".vscode",
    "htmlcov", ".coverage",
})
_SOURCE_ALLOWED_EXTS = frozenset({
    ".py", ".c", ".h", ".cpp", ".hpp", ".cc", ".toml", ".json", ".yaml", ".yml",
    ".js", ".mjs", ".cjs", ".ts", ".css", ".html", ".sh", ".ps1", ".cfg", ".ini", ".txt",
})
_SOURCE_ALLOWED_ROOT_FILES = frozenset({
    "pyproject.toml", "setup.py", "setup.cfg", "package.json", "requirements.txt",
    "requirements-dev.txt", "AGENTS.md",
})
_SOURCE_ROOT_DIRS = frozenset({
    "skillforge", "pacman_gym", "lab", "configs", "knowledge", "diagnostics", "scripts",
})
_SECRET_NAME_RE = re.compile(
    r"(^|/)\.env($|\.)|(^|/)(id_rsa|id_ed25519|id_ecdsa|id_dsa)(\.|$)|"
    r"(secret|credential|password|passwd|private_key|api_key|apikey|auth_token|access_token)|"
    r"\.(pem|key|p12|pfx|jks|keystore|crt|cer|der)$|"
    r"(^|/)(\.npmrc|\.pypirc|\.netrc|auth\.json|secrets\.json|credentials\.json)$",
    re.IGNORECASE,
)
_MAX_SOURCE_FILE_BYTES = 1024 * 1024        # 1 MiB guard against accidental data/replay artifacts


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


def _git_at(root, *args, strip=True):
    """`git -C <root> ...` output, or None (no git, not a checkout)."""
    import subprocess
    try:
        r = subprocess.run(["git", "-C", root, *args], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=15)
    except (OSError, subprocess.SubprocessError):
        return None
    if r.returncode != 0:
        return None
    return r.stdout.strip() if strip else r.stdout


def git(*args):
    """`git -C <repository> ...` output, or None (no git, not a checkout). A dirty working tree is recorded, never required."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return _git_at(root, *args, strip=True)


def is_relevant_source_path(rel_path, full_path=None):
    """Whether `rel_path` (repo-relative) is a relevant source/config file to hash and snapshot.
    Excludes credentials, caches, dependencies, model weights, and research artifacts."""
    if not rel_path:
        return False
    norm = str(rel_path).replace("\\", "/").lstrip("./")
    if not norm or norm.startswith("/") or ".." in norm.split("/"):
        return False
    parts = norm.split("/")
    for seg in parts[:-1]:
        low = seg.lower()
        if low in _SOURCE_EXCLUDED_DIRS or low.endswith(".egg-info"):
            return False
    if _SECRET_NAME_RE.search(norm):
        return False
    if len(parts) == 1:
        if parts[0] not in _SOURCE_ALLOWED_ROOT_FILES:
            return False
    else:
        if parts[0] not in _SOURCE_ROOT_DIRS:
            return False
        _, ext = os.path.splitext(parts[-1])
        if ext.lower() not in _SOURCE_ALLOWED_EXTS:
            return False
    if full_path is not None and os.path.isfile(full_path):
        try:
            if os.path.getsize(full_path) > _MAX_SOURCE_FILE_BYTES:
                return False
        except OSError:
            return False
    return True


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_git_status_z(raw):
    """Parse `git status --porcelain=v1 -uall -z` into [(xy, rel_path)]."""
    if not raw:
        return []
    tokens = raw.split("\0")
    out, i = [], 0
    while i < len(tokens):
        entry = tokens[i]
        i += 1
        if not entry or len(entry) < 4:
            continue
        xy = entry[:2]
        path = entry[3:].replace("\\", "/")
        if xy[0] in ("R", "C") or xy[1] in ("R", "C"):
            if i < len(tokens):
                i += 1                                      # skip original path in rename/copy entry
        out.append((xy, path))
    return out


def _collect_source_files(repo_root):
    """Return sorted {rel_path: sha256} for all relevant source files under `repo_root`."""
    files = {}
    for name in sorted(_SOURCE_ALLOWED_ROOT_FILES):
        full = os.path.join(repo_root, name)
        if os.path.isfile(full) and is_relevant_source_path(name, full):
            files[name] = _sha256_file(full)
    for top in sorted(_SOURCE_ROOT_DIRS):
        top_dir = os.path.join(repo_root, top)
        if not os.path.isdir(top_dir):
            continue
        for dirpath, dirnames, filenames in os.walk(top_dir):
            dirnames[:] = sorted(d for d in dirnames if d.lower() not in _SOURCE_EXCLUDED_DIRS and not d.lower().endswith(".egg-info"))
            for fn in sorted(filenames):
                full = os.path.join(dirpath, fn)
                rel = os.path.relpath(full, repo_root).replace(os.sep, "/")
                if is_relevant_source_path(rel, full):
                    files[rel] = _sha256_file(full)
    return files


def capture_source_provenance(root=None, snapshot_root=None, persist=True):
    """Capture Git revision, working-tree status, source content hashes, and (when persist=True) a deduplicated
    content-addressed snapshot of uncommitted relevant source changes and untracked source files."""
    repo_root = os.path.abspath(root or config_mod.ROOT)
    git_commit = _git_at(repo_root, "rev-parse", "HEAD", strip=True)
    git_branch = _git_at(repo_root, "rev-parse", "--abbrev-ref", "HEAD", strip=True)
    status_raw = _git_at(repo_root, "status", "--porcelain=v1", "-uall", "-z", strip=False)
    git_dirty = bool(status_raw) if status_raw is not None else None

    source_files = _collect_source_files(repo_root)
    tree_hasher = hashlib.sha256()
    for rel, digest in sorted(source_files.items()):
        tree_hasher.update(f"{rel}\0{digest}\n".encode("utf-8"))
    source_tree_sha256 = tree_hasher.hexdigest()

    modified_files, untracked_files = [], []
    excluded_dirty_count = 0
    for xy, rel in _parse_git_status_z(status_raw):
        full = os.path.join(repo_root, *rel.split("/"))
        if not is_relevant_source_path(rel, full if os.path.isfile(full) else None):
            excluded_dirty_count += 1
            continue
        digest = source_files.get(rel) if os.path.isfile(full) else None
        if xy == "??":
            untracked_files.append({"path": rel, "sha256": digest})
        else:
            modified_files.append({"path": rel, "status": xy.strip() or xy, "sha256": digest})

    modified_files.sort(key=lambda r: r["path"])
    untracked_files.sort(key=lambda r: r["path"])

    diff_text = ""
    if git_commit and modified_files:
        tracked_paths = [r["path"] for r in modified_files]
        chunks = []
        for idx in range(0, len(tracked_paths), 64):
            part = _git_at(repo_root, "diff", "HEAD", "--", *tracked_paths[idx:idx + 64], strip=False)
            if part:
                chunks.append(part)
        diff_text = "".join(chunks)
    diff_sha256 = hashlib.sha256(diff_text.encode("utf-8")).hexdigest() if diff_text else None

    source_dirty = bool(modified_files or untracked_files)
    snap_identity = {
        "schema": SOURCE_PROVENANCE_SCHEMA,
        "git_commit": git_commit,
        "source_dirty": source_dirty,
        "source_tree_sha256": source_tree_sha256,
        "modified_files": modified_files,
        "untracked_files": untracked_files,
        "diff_sha256": diff_sha256,
    }
    snapshot_sha256 = hashlib.sha256(json.dumps(snap_identity, sort_keys=True).encode("utf-8")).hexdigest()

    snap_rel = None
    persisted = False
    deduplicated = False
    if persist:
        snap_base = snapshot_root or os.environ.get("SKILLFORGE_SOURCE_SNAPSHOT_DIR") or os.path.join(repo_root, "runs", "_source_snapshots")
        snap_dir = os.path.join(os.path.abspath(snap_base), snapshot_sha256)
        snap_meta_path = os.path.join(snap_dir, "snapshot.json")
        if os.path.isfile(snap_meta_path):
            persisted = True
            deduplicated = True
        else:
            tmp_dir = f"{snap_dir}.tmp.{os.getpid()}"
            try:
                if os.path.isdir(tmp_dir):
                    shutil.rmtree(tmp_dir)
                os.makedirs(tmp_dir, exist_ok=True)
                if diff_text:
                    with open(os.path.join(tmp_dir, "working_tree.diff"), "w", encoding="utf-8", newline="\n") as f:
                        f.write(diff_text)
                copied = []
                for item in modified_files + untracked_files:
                    rel = item["path"]
                    src = os.path.join(repo_root, *rel.split("/"))
                    if os.path.isfile(src):
                        dst = os.path.join(tmp_dir, "files", *rel.split("/"))
                        os.makedirs(os.path.dirname(dst), exist_ok=True)
                        shutil.copy2(src, dst)
                        copied.append(rel)
                manifest = {
                    **snap_identity,
                    "snapshot_sha256": snapshot_sha256,
                    "git_branch": git_branch,
                    "excluded_dirty_count": excluded_dirty_count,
                    "copied_files": sorted(copied),
                    "has_diff": bool(diff_text),
                    "source_files": source_files,
                }
                with open(os.path.join(tmp_dir, "snapshot.json"), "w", encoding="utf-8", newline="\n") as f:
                    json.dump(manifest, f, indent=2, sort_keys=True)
                os.makedirs(os.path.dirname(snap_dir), exist_ok=True)
                try:
                    os.replace(tmp_dir, snap_dir)
                except OSError:
                    if os.path.isfile(snap_meta_path):
                        deduplicated = True
                    else:
                        raise
                persisted = True
            finally:
                if os.path.isdir(tmp_dir):
                    shutil.rmtree(tmp_dir, ignore_errors=True)
        try:
            if os.path.commonpath([os.path.abspath(snap_dir), repo_root]) == repo_root:
                snap_rel = os.path.relpath(snap_dir, repo_root).replace(os.sep, "/")
            else:
                snap_rel = os.path.abspath(snap_dir).replace(os.sep, "/")
        except ValueError:
            snap_rel = os.path.abspath(snap_dir).replace(os.sep, "/")

    return {
        "schema": SOURCE_PROVENANCE_SCHEMA,
        "git_commit": git_commit,
        "git_branch": git_branch,
        "git_dirty": git_dirty,
        "source_tree_sha256": source_tree_sha256,
        "snapshot_sha256": snapshot_sha256,
        "snapshot_dir": snap_rel,
        "persisted": persisted,
        "deduplicated": deduplicated,
        "tracked_source_files": len(source_files),
        "modified_count": len(modified_files),
        "untracked_count": len(untracked_files),
        "excluded_dirty_count": excluded_dirty_count,
        "modified_files": [r["path"] for r in modified_files],
        "untracked_files": [r["path"] for r in untracked_files],
        "diff_sha256": diff_sha256,
    }


def general(experiment_kind, *, persist_snapshot=True, snapshot_root=None):
    """The general metadata every SkillForge run records (training meta.json and discovery run.json): what kind of run, who, when,
    from which commit, source snapshot, and on what machine. Technical fields only; nothing here changes a result or a hash."""
    import platform
    import sys
    import time
    prov = capture_source_provenance(snapshot_root=snapshot_root, persist=persist_snapshot)
    return {"experiment_type": experiment_kind, "author": author(), "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "git_commit": prov["git_commit"], "git_dirty": bool(prov["git_dirty"]),
            "source_tree_sha256": prov["source_tree_sha256"], "source_snapshot_sha256": prov["snapshot_sha256"],
            "source_provenance": prov,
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


def aggregate_for(run_dir, label, suite_name, *, expected_model_sha256=None):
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
                mp = rec.get("model_provenance") if isinstance(rec.get("model_provenance"), dict) else None
                if mp is not None:
                    if expected_model_sha256 is not None and mp.get("policy_source") == "in_memory_policy":
                        return None, f"the evaluation record for {label} came from an unsaved in-memory policy, not the saved checkpoint"
                    if expected_model_sha256 is not None and mp.get("model_sha256") and mp["model_sha256"] != expected_model_sha256:
                        return None, (
                            f"the evaluation record for {label} has model_sha256 {str(mp['model_sha256'])[:12]} "
                            f"which differs from checkpoint {str(expected_model_sha256)[:12]}"
                        )
                s = ((rec.get("suites") or {}).get(suite_name) or {}).get("summary")
                if not isinstance(s, dict):
                    return None, f"the evaluation record for {label} has no suite {suite_name}"
                first = s.get("first_level_clear_ticks")
                get = lambda k, f="mean": (s.get(k) or {}).get(f) if isinstance(s.get(k), dict) else None
                out = {"label": str(label), "timesteps": rec.get("timesteps"), "suite": suite_name,
                       "eval_hash": rec.get("eval_hash"), "episodes": s.get("episodes"),
                       "completion_rate": s.get("completion_rate"), "score_mean": get("score"), "score_std": get("score", "std"),
                       "score_max": get("score", "max"), "levels_cleared_mean": get("levels_cleared"), "levels_cleared_max": get("levels_cleared", "max"),
                       "first_level_fraction_mean": get("first_level_fraction"), "first_level_fraction_max": get("first_level_fraction", "max"), "deaths_mean": get("deaths"),
                       "steps_mean": get("steps"),
                       "first_level_clear_ticks_mean": first.get("mean") if isinstance(first, dict) else None,
                       "first_level_clear_ticks_min": first.get("min") if isinstance(first, dict) else None}
                if mp is not None:
                    if mp.get("policy_source") is not None:
                        out["policy_source"] = mp["policy_source"]
                    if mp.get("model_sha256") is not None:
                        out["model_sha256"] = mp["model_sha256"]
                return out, None
    except (OSError, ValueError):
        return None, "evals.jsonl could not be read"
    return None, f"no evaluation was recorded at {label} (evals run every eval.freq steps and at the end)"


def build_experiment(run_dir, cfg, *, checkpoint, checkpoint_timesteps, suite_name, environment="pacman", extensions=None, engine=None,
                     max_episode_steps=None):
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
    configured_steps = int(cfg["env"]["max_episode_steps"])
    effective_steps = config_mod.eval_max_episode_steps(cfg, max_episode_steps)
    extended = effective_steps != configured_steps
    th, eh = config_mod.training_hash(cfg), config_mod.eval_hash(cfg)
    effective_eh = config_mod.eval_hash(cfg, max_episode_steps=effective_steps) if extended else eh
    stored_t, stored_e = meta.get("training_hash"), meta.get("eval_hash")
    unsup = unsupported_sections(cfg)
    comparable = not unsup                                    # the hash covers only the sections this version knows
    config_ref = file_ref(os.path.join(run_dir, "config.json"))
    files = {n: r for n in ("config.json", "meta.json", "train_summary.json", "eval_history.csv", "evals.jsonl")
             if (r := file_ref(os.path.join(run_dir, n)))}
    model_file = "model.zip" if checkpoint is None else f"checkpoints/model_{int(checkpoint)}_steps.zip"
    model_abs = os.path.join(run_dir, *model_file.split("/"))
    model = file_ref(model_abs)
    norm_ref = norm_mod.artifact_ref(model_abs) if model else None
    if extended:
        aggregate = None
        reason = f"extended evaluation ({effective_steps:,} max steps vs {configured_steps:,} configured); training evals.jsonl is not comparable"
    else:
        aggregate, reason = aggregate_for(run_dir, label, suite_name, expected_model_sha256=(model or {}).get("sha256"))
    suite = next((s for s in cfg["eval"]["suites"] if s["name"] == suite_name), {})
    lin = lineage_mod.for_run(run_dir, checkpoint=checkpoint, current_steps=int(trained))
    evaluation_block = {"suite": suite_name, "deterministic": suite.get("deterministic"), "aggregate": aggregate,
                        "aggregate_unavailable": reason,
                        "reference": {"records": "evals.jsonl", "history": "eval_history.csv", "label": str(label)}}
    if extended:
        evaluation_block.update({
            "extended": True,
            "max_episode_steps": effective_steps,
            "configured_max_episode_steps": configured_steps,
            "eval_hash": effective_eh,
        })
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
        "evaluation": evaluation_block,
        "provenance": {k: meta[k] for k in PROVENANCE_KEYS if k in meta},
        "artifacts": {"run": _rel(run_dir), "files": files,
                      "model": {"file": f"{_rel(run_dir)}/{model_file}", **model} if model else None,
                      **({"normalization": norm_ref} if norm_ref is not None else {})},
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
    ev_meta = exp.get("evaluation") if isinstance(exp.get("evaluation"), dict) else {}
    ext_eval = bool(ev_meta.get("extended"))
    expected_steps = (cfg.get("env") or {}).get("max_episode_steps")
    expected_replay_eh = eh
    if ext_eval:
        ext_steps = ev_meta.get("max_episode_steps")
        if isinstance(ext_steps, bool) or not isinstance(ext_steps, int) or ext_steps < 1:
            err("experiment.evaluation.max_episode_steps must be a positive integer for an extended evaluation replay")
        else:
            expected_steps = ext_steps
            expected_replay_eh = config_mod.eval_hash(cfg, max_episode_steps=ext_steps)
            if ev_meta.get("eval_hash") is not None and ev_meta.get("eval_hash") != expected_replay_eh:
                err(f"experiment.evaluation.eval_hash {ev_meta.get('eval_hash')} differs from expected extended evaluation hash {expected_replay_eh}")
    for key, want, label in (("training_hash", th, "training"), ("eval_hash", expected_replay_eh, "evaluation")):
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
              ("engine.max_episode_steps", eng.get("max_episode_steps"), expected_steps)]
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
        elif agg.get("eval_hash") not in (None, expected_replay_eh):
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
