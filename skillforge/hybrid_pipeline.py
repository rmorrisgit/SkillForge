"""Reusable, configurable two-stage Hybrid BC -> PPO training pipeline.

Consolidates the strict_v2_a2_joint_auxprim_15k_50k procedure into one command:
    1. Validate dependencies (native library, capability manifest/libraries, teacher priority, output dir)
    2. Collect hybrid demonstrations with a configurable capability-priority + planner teacher
    3. Train a joint (5 + N)-action behaviour-cloning model with label smoothing and auxiliary primitive loss
    4. Fine-tune, evaluate, and save the final Hybrid PPO model via `skillforge.train.train`

Usage:
    python -m skillforge.hybrid_pipeline --name my_hybrid_run
    python -m skillforge.hybrid_pipeline --config configs/hybrid_bc_ppo_strict_v2.toml --name my_run
    python -m skillforge.hybrid_pipeline --manifest path/to/manifest.json --demo-pairs 5000 --ppo-timesteps 20000 --name custom_run
    python -m skillforge.hybrid_pipeline --dry-run --name check_only

Outputs under runs/<name>/ (or --out-dir, never overwritten):
    pipeline_config.json    resolved pipeline configuration
    pipeline_summary.json   stage timings, artifact hashes, BC metrics, PPO final eval, full lineage
    demos/                  demos.npz and meta.json (unless --demos-dir reuses an existing dataset)
    bc/                     joint BC model.zip, config.json, meta.json (skillforge-lineage/1 root)
    ppo/                    standard skillforge.train run (model.zip, config.json, meta.json, evals, train_summary.json)
"""
import argparse
import collections
import copy
import hashlib
import json
import os
import sys
import time
import tomllib

import numpy as np

from skillforge import config as config_mod
from skillforge import lifecycle as lifecycle_mod
from skillforge import lineage as lineage_mod
from skillforge.progress import ProgressReporter, format_duration
from skillforge.skills.api import N_PRIMITIVE

ROOT = config_mod.ROOT
DEFAULT_CONFIG_PATH = os.path.join(ROOT, "configs", "hybrid_bc_ppo_strict_v2.toml")
PIPELINE_SCHEMA = "skillforge-hybrid-pipeline/1"
REFERENCE_3CAP_MANIFEST = "runs/scratch/exp001_h60_abstain_escape_h40_mixed/mixed_manifest.json"


class PipelineStageError(RuntimeError):
    """Error raised with an explicit pipeline stage tag for clear diagnostics."""

    def __init__(self, stage, message):
        self.stage = str(stage)
        self.detail = str(message)
        super().__init__(f"[stage:{self.stage}] {self.detail}")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_path(path, root=None):
    if not path:
        return None
    if os.path.isabs(path):
        return os.path.abspath(path)
    return os.path.abspath(os.path.join(root or ROOT, path))


def _portable_path(path, root=None):
    if not path:
        return ""
    return lineage_mod._rel(path, root=root or ROOT)


def _toml_str(value):
    return json.dumps(str(value))


def _default_pipeline_config():
    return {
        "pipeline": {
            "collision_mode": "strict",
            "objective": "profile_combined",
            "mask_mode": "stationary",
            "timers": False,
        },
        "reward": {
            "weights": {},
        },
        "hybrid": {
            "manifest": REFERENCE_3CAP_MANIFEST,
            "library": "",
            "allow_non_production": True,
            "allow_experimental": True,
        },
        "demos": {
            "pairs": 15000,
            "segment": 1000,
            "explore": 0.10,
            "fresh_share": 0.40,
            "noop_max": 30,
            "seed": 9980,
            "validation_mod": 8,
            "validation_rem": 7,
            "rollout_policy": "alternating",
            "curriculum": {
                "enabled": True,
                "probability": 1.0,
                "weight_later": 2,
                "weight_danger": 2,
            },
            "planner": {
                "depth": 1,
                "horizon": 64,
                "aggregation": "fixed",
            },
            "teacher": {
                "strategy": "priority",
                "priority": ["pred_002@v1", "exp_001@v1", "pred_001@v1"],
            },
        },
        "bc": {
            "epochs": 12,
            "batch_size": 512,
            "lr": 1e-3,
            "aux_prim_coef": 0.5,
            "label_smooth": 0.08,
            "vf_coef": 0.5,
            "max_grad_norm": 0.5,
            "gamma": 0.99,
            "seed": 1,
            "net_arch": [256, 256],
        },
        "ppo": {
            "total_timesteps": 50000,
            "seed": 1,
            "n_envs": 8,
            "checkpoint_freq": 50000,
            "eval_freq": 250000,
            "normalize_reward": True,
            "learning_rate": 5e-5,
            "n_steps": 256,
            "batch_size": 512,
            "n_epochs": 4,
            "gamma": 0.99,
            "gae_lambda": 0.95,
            "clip_range": 0.1,
            "ent_coef": 0.005,
            "vf_coef": 0.5,
            "max_grad_norm": 0.5,
            "noop_max": 0,
            "frame_skip": 4,
            "max_episode_steps": 10000,
            "net_arch": [256, 256],
            "eval_seed": 10000,
        },
    }


def _deep_merge(base, overlay):
    out = copy.deepcopy(base)
    for k, v in (overlay or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_pipeline_config(path=None, sets=()):
    """Load a TOML pipeline config (defaulting to configs/hybrid_bc_ppo_strict_v2.toml) and apply --set overrides."""
    cfg_path = _resolve_path(path) if path else DEFAULT_CONFIG_PATH
    if not os.path.isfile(cfg_path):
        raise PipelineStageError("validate", f"Pipeline config not found: {cfg_path}")
    try:
        with open(cfg_path, "rb") as f:
            raw = tomllib.load(f)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise PipelineStageError("validate", f"Failed to parse pipeline config {cfg_path}: {exc}") from exc
    cfg = _deep_merge(_default_pipeline_config(), raw)
    if sets:
        other_sets = []
        for item in sets:
            if "=" not in str(item):
                raise PipelineStageError("validate", f"--set {item!r}: expected KEY=VALUE")
            k, v_str = str(item).split("=", 1)
            k = k.strip()
            if k.startswith("reward.weights."):
                term = k[len("reward.weights."):]
                if term not in config_mod.ALL_REWARD_TERMS:
                    raise PipelineStageError("validate", f"--set {item!r}: unknown reward weight {term!r}")
                try:
                    val = tomllib.loads(f"v = {v_str.strip()}")["v"]
                except tomllib.TOMLDecodeError as exc:
                    raise PipelineStageError("validate", f"--set {item!r}: invalid value ({exc})") from exc
                if isinstance(val, bool) or not isinstance(val, (int, float)):
                    raise PipelineStageError("validate", f"--set {item!r}: reward weight must be a number")
                cfg.setdefault("reward", {}).setdefault("weights", {})[term] = float(val)
            else:
                other_sets.append(item)
        if other_sets:
            try:
                config_mod.apply_sets(cfg, other_sets)
            except config_mod.ConfigError as exc:
                raise PipelineStageError("validate", str(exc)) from exc
    return cfg


def _manifest_has_experimental(manifest):
    from skillforge.skills.library import EXPERIMENTAL_ORIGIN
    tier = manifest.get("tier")
    return tier == "experimental" or (
        tier == "mixed" and any(r.get("origin") == EXPERIMENTAL_ORIGIN for r in manifest.get("skills", []))
    )


def resolve_teacher_priority(manifest, priority_spec, strategy="priority"):
    """Resolve configured teacher priority entries to ordered capability action indices (>= 5).

    Supports:
      - strategy="planner": always returns [] (pure primitive planner teacher)
      - strategy="priority":
          - priority_spec empty / None / "manifest_order": manifest capability order [5, ..., 5 + N - 1]
          - priority_spec == "reverse_manifest_order": reversed manifest order
          - list of identifiers: each item may be an action index (int or numeric str),
            "skill_id@vN", "skill_id" (if unique), or capability "name" (if unique).
    """
    if strategy not in ("priority", "planner"):
        raise PipelineStageError("validate", f"demos.teacher.strategy must be 'priority' or 'planner', got {strategy!r}")
    skills = list(manifest.get("skills") or [])
    if strategy == "planner":
        return [], []

    entries = []
    for i, row in enumerate(skills):
        idx = int(row.get("action_index", N_PRIMITIVE + i))
        sid = row.get("skill_id")
        ver = row.get("version")
        label = f"{sid}@v{ver}" if sid is not None and ver is not None else str(idx)
        entries.append({"index": idx, "label": label, "skill_id": sid, "name": row.get("name")})

    if priority_spec is None or priority_spec == [] or priority_spec == "manifest_order":
        return [e["index"] for e in entries], [e["label"] for e in entries]
    if priority_spec == "reverse_manifest_order":
        rev = list(reversed(entries))
        return [e["index"] for e in rev], [e["label"] for e in rev]

    if isinstance(priority_spec, str):
        items = [s.strip() for s in priority_spec.split(",") if s.strip()]
    elif isinstance(priority_spec, (list, tuple)):
        items = list(priority_spec)
    else:
        raise PipelineStageError("validate", f"demos.teacher.priority must be a list or string, got {type(priority_spec).__name__}")

    by_index = {e["index"]: e for e in entries}
    by_label = {e["label"]: e for e in entries}
    sid_counts = collections.Counter(e["skill_id"] for e in entries if e["skill_id"])
    name_counts = collections.Counter(e["name"] for e in entries if e["name"])

    resolved_indices, resolved_labels = [], []
    seen = set()
    available_desc = ", ".join(f"{e['index']} ({e['label']}/{e['name']})" for e in entries) or "(none)"

    for raw_item in items:
        match = None
        if isinstance(raw_item, int) and not isinstance(raw_item, bool):
            match = by_index.get(raw_item)
        else:
            token = str(raw_item).strip()
            if token.isdigit():
                match = by_index.get(int(token))
            if match is None:
                match = by_label.get(token)
            if match is None and sid_counts.get(token) == 1:
                match = next(e for e in entries if e["skill_id"] == token)
            if match is None and name_counts.get(token) == 1:
                match = next(e for e in entries if e["name"] == token)
        if match is None:
            raise PipelineStageError(
                "validate",
                f"Teacher priority entry {raw_item!r} does not match any capability in manifest. Available: {available_desc}",
            )
        if match["index"] in seen:
            raise PipelineStageError(
                "validate",
                f"Duplicate capability {match['label']} (action {match['index']}) in demos.teacher.priority",
            )
        seen.add(match["index"])
        resolved_indices.append(match["index"])
        resolved_labels.append(match["label"])

    return resolved_indices, resolved_labels


def select_teacher_action(mask, planner_action, priority_indices):
    """Choose the highest-priority available capability action, falling back to planner_action."""
    for idx in priority_indices:
        if mask[idx]:
            return int(idx)
    return int(planner_action)


def build_env_config(pcfg, *, curriculum=False, seed=None, for_ppo=False, init_model=None, root=None):
    """Build a resolved SkillForge config (for demo envs, BC policy construction, or PPO training)."""
    pipe = pcfg["pipeline"]
    hy = pcfg["hybrid"]
    ppo = pcfg["ppo"]
    bc = pcfg["bc"]
    demos = pcfg["demos"]

    manifest_abs = _resolve_path(hy["manifest"], root=root)
    lib_raw = hy.get("library") or os.path.dirname(manifest_abs)
    lib_abs = _resolve_path(lib_raw, root=root)
    manifest_rel = _portable_path(manifest_abs, root=root)
    lib_rel = _portable_path(lib_abs, root=root)

    sets = [
        f"env.collision_mode={_toml_str(pipe['collision_mode'])}",
        f"reward.objective={_toml_str(pipe['objective'])}",
        f"mask.mode={_toml_str(pipe['mask_mode'])}",
        f"hybrid.manifest={_toml_str(manifest_rel)}",
        f"hybrid.library={_toml_str(lib_rel)}",
        f"hybrid.allow_non_production={'true' if hy['allow_non_production'] else 'false'}",
        f"features.timers={'true' if pipe.get('timers') else 'false'}",
    ]
    if hy.get("allow_experimental") is True:
        sets.append("hybrid.allow_experimental=true")
    elif hy.get("allow_experimental") is False:
        sets.append("hybrid.allow_experimental=false")

    rw = (pcfg.get("reward") or {}).get("weights") or {}
    for term in sorted(rw):
        sets.append(f"reward.presets.{pipe['objective']}.{term}={float(rw[term])}")

    if for_ppo:
        sets += [
            f"env.frame_skip={int(ppo['frame_skip'])}",
            f"env.max_episode_steps={int(ppo['max_episode_steps'])}",
            f"env.noop_max={int(ppo['noop_max'])}",
            f"normalize.reward={'true' if ppo['normalize_reward'] else 'false'}",
            f"ppo.learning_rate={float(ppo['learning_rate'])}",
            f"ppo.n_steps={int(ppo['n_steps'])}",
            f"ppo.batch_size={int(ppo['batch_size'])}",
            f"ppo.n_epochs={int(ppo['n_epochs'])}",
            f"ppo.gamma={float(ppo['gamma'])}",
            f"ppo.gae_lambda={float(ppo['gae_lambda'])}",
            f"ppo.clip_range={float(ppo['clip_range'])}",
            f"ppo.ent_coef={float(ppo['ent_coef'])}",
            f"ppo.vf_coef={float(ppo['vf_coef'])}",
            f"ppo.max_grad_norm={float(ppo['max_grad_norm'])}",
            f"policy.net_arch={json.dumps([int(x) for x in ppo['net_arch']])}",
            f"train.total_timesteps={int(ppo['total_timesteps'])}",
            f"train.n_envs={int(ppo['n_envs'])}",
            f"train.seed={int(seed if seed is not None else ppo['seed'])}",
            f"train.checkpoint_freq={int(ppo['checkpoint_freq'])}",
            f"eval.freq={int(ppo['eval_freq'])}",
            f"eval.seed={int(ppo['eval_seed'])}",
        ]
        if init_model:
            sets.append(f"train.init_model={_toml_str(_portable_path(init_model, root=root))}")
    else:
        sets += [
            f"env.frame_skip={int(ppo['frame_skip'])}",
            f"env.max_episode_steps={int(ppo['max_episode_steps'])}",
            f"ppo.gamma={float(bc['gamma'])}",
            f"policy.net_arch={json.dumps([int(x) for x in bc['net_arch']])}",
            f"train.seed={int(seed if seed is not None else bc['seed'])}",
        ]
        if curriculum:
            cur = demos["curriculum"]
            sets += [
                "curriculum.enabled=true",
                f"curriculum.probability={float(cur['probability'])}",
                f"curriculum.weight_later={int(cur['weight_later'])}",
                f"curriculum.weight_danger={int(cur['weight_danger'])}",
                f"curriculum.seed={int(seed if seed is not None else demos['seed'])}",
            ]

    cfg = config_mod.load_config(None, sets)

    if for_ppo and ppo.get("eval_suites") is not None:
        cfg["eval"]["suites"] = copy.deepcopy(ppo["eval_suites"])
        cfg = config_mod.resolve(
            {**cfg, "reward": {"objective": cfg["reward"]["objective"], "presets": {cfg["reward"]["objective"]: cfg["reward"]["weights"]}}}
        )
    elif for_ppo and ppo.get("eval_episodes") is not None:
        ep = int(ppo["eval_episodes"])
        for suite in cfg["eval"]["suites"]:
            if suite["episodes"] > ep:
                suite["episodes"] = ep
    return cfg


def validate_dependencies(pcfg, out_dir, *, demos_dir=None, root=None):
    """Validate configuration, native core, capability manifest/libraries, teacher priority, and output paths.

    Returns a dict of validated facts (native_lib_sha256, manifest, manifest_path, library_path,
    n_capabilities, action_space_size, priority_indices, priority_labels, space_metadata).
    """
    from pacman_gym.env import lib_path_for
    from skillforge.skills.hybrid import HybridActionSpace
    from skillforge.skills.library import Library, MixedLibrary, load_manifest, resolve_path

    pipe = pcfg["pipeline"]
    hy = pcfg["hybrid"]
    demos = pcfg["demos"]
    bc = pcfg["bc"]
    ppo = pcfg["ppo"]

    cm = pipe.get("collision_mode")
    if cm not in config_mod.COLLISION_MODES:
        raise PipelineStageError("validate", f"pipeline.collision_mode must be one of {config_mod.COLLISION_MODES}, got {cm!r}")
    if pipe.get("objective") not in config_mod.OBJECTIVES:
        raise PipelineStageError("validate", f"pipeline.objective {pipe.get('objective')!r} not in {config_mod.OBJECTIVES}")
    if pipe.get("mask_mode") != "stationary":
        raise PipelineStageError("validate", f"Hybrid training requires pipeline.mask_mode='stationary', got {pipe.get('mask_mode')!r}")

    rw = (pcfg.get("reward") or {}).get("weights") or {}
    if not isinstance(rw, dict):
        raise PipelineStageError("validate", "reward.weights must be a table of reward term overrides")
    for term, val in rw.items():
        if term not in config_mod.ALL_REWARD_TERMS:
            raise PipelineStageError("validate", f"unknown reward weight {term!r} in reward.weights")
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise PipelineStageError("validate", f"reward weight {term!r} must be a number, got {val!r}")

    # Numeric sanity checks
    if int(demos["pairs"]) < 2:
        raise PipelineStageError("validate", f"demos.pairs must be >= 2, got {demos['pairs']!r}")
    if int(demos["segment"]) < 1:
        raise PipelineStageError("validate", f"demos.segment must be >= 1, got {demos['segment']!r}")
    if not (0.0 <= float(demos["explore"]) <= 1.0):
        raise PipelineStageError("validate", f"demos.explore must be in [0, 1], got {demos['explore']!r}")
    if not (0.0 <= float(demos["fresh_share"]) <= 1.0):
        raise PipelineStageError("validate", f"demos.fresh_share must be in [0, 1], got {demos['fresh_share']!r}")
    if demos.get("rollout_policy") not in ("alternating", "priority", "planner"):
        raise PipelineStageError("validate", f"demos.rollout_policy must be 'alternating', 'priority', or 'planner', got {demos.get('rollout_policy')!r}")
    if int(bc["epochs"]) < 1 or int(bc["batch_size"]) < 1 or float(bc["lr"]) <= 0:
        raise PipelineStageError("validate", "bc.epochs >= 1, bc.batch_size >= 1, and bc.lr > 0 are required")
    if not (0.0 <= float(bc["label_smooth"]) < 1.0):
        raise PipelineStageError("validate", f"bc.label_smooth must be in [0, 1), got {bc['label_smooth']!r}")
    if float(bc["aux_prim_coef"]) < 0.0:
        raise PipelineStageError("validate", f"bc.aux_prim_coef must be >= 0, got {bc['aux_prim_coef']!r}")
    if int(ppo["total_timesteps"]) < 1 or int(ppo["n_envs"]) < 1:
        raise PipelineStageError("validate", "ppo.total_timesteps >= 1 and ppo.n_envs >= 1 are required")

    # Output directory check (never overwrite)
    if out_dir and os.path.isdir(out_dir) and os.listdir(out_dir):
        raise PipelineStageError("validate", f"Output directory already exists and is non-empty: {out_dir}")

    # Native library check
    lib_file = lib_path_for(cm)
    if not os.path.isfile(lib_file):
        hint = "python pacman_gym/build.py --strict" if cm == "strict" else "python pacman_gym/build.py"
        raise PipelineStageError("validate", f"Native Pac-Man library for collision_mode={cm!r} not found at {lib_file}. Build it with: {hint}")
    native_sha = sha256_file(lib_file)

    # Manifest and capability library check
    manifest_raw = hy.get("manifest")
    if not manifest_raw:
        raise PipelineStageError("validate", "hybrid.manifest must be specified")
    manifest_path = _resolve_path(manifest_raw, root=root)
    manifest_historical = None                       # the recorded runs/ path of a manifest read from its bundled copy (capabilities/): runs keep recording it
    if not os.path.isfile(manifest_path):
        bundled = resolve_path(manifest_raw, root=root or ROOT)
        if bundled and os.path.isfile(bundled):
            manifest_historical, manifest_path = manifest_path, bundled
    if not os.path.isfile(manifest_path):
        hint = ""
        if os.path.normcase(manifest_raw.replace("\\", "/")) == os.path.normcase(REFERENCE_3CAP_MANIFEST):
            hint = " Run `python -m diagnostics.reproduce_3cap setup-libraries` to materialize the reference 3-cap libraries and manifest."
        raise PipelineStageError("validate", f"Capability manifest not found: {manifest_path}.{hint}")

    try:
        manifest = load_manifest(manifest_path)
    except Exception as exc:
        raise PipelineStageError("validate", f"Failed to load manifest {manifest_path}: {exc}") from exc

    n_caps = len(manifest.get("skills") or [])
    n_actions = N_PRIMITIVE + n_caps
    if int(manifest.get("action_space_size", n_actions)) != n_actions:
        raise PipelineStageError(
            "validate",
            f"Manifest action_space_size ({manifest.get('action_space_size')}) != 5 + {n_caps} capabilities",
        )

    # Resolve allow_experimental="auto"
    has_exp = _manifest_has_experimental(manifest)
    if hy.get("allow_experimental") == "auto":
        hy["allow_experimental"] = bool(has_exp)

    library_raw = hy.get("library") or os.path.dirname(manifest_historical or manifest_path)
    library_path = _resolve_path(library_raw, root=root)
    library_historical = None
    if not os.path.isdir(library_path):
        bundled = resolve_path(library_raw, root=root or ROOT)
        if bundled and os.path.isdir(bundled):
            library_historical, library_path = library_path, bundled
    if not os.path.isdir(library_path):
        raise PipelineStageError("validate", f"Capability library directory not found: {library_path}")

    # Compile and verify every capability source & hash via HybridActionSpace.from_manifest
    try:
        if manifest.get("tier") == "mixed":
            lib_obj = MixedLibrary()
        elif manifest.get("tier") == "experimental":
            from skillforge.skills.experimental import ExperimentalLibrary
            lib_obj = ExperimentalLibrary(library_path)
        else:
            lib_obj = Library(library_path)
        space = HybridActionSpace.from_manifest(
            manifest,
            lib_obj,
            mask_mode=pipe["mask_mode"],
            allow_non_production=bool(hy["allow_non_production"]),
            allow_experimental=bool(hy["allow_experimental"]),
        )
    except Exception as exc:
        raise PipelineStageError("validate", f"Failed to load/compile capabilities from {manifest_path}: {exc}") from exc

    # Resolve and validate teacher priority
    teacher_cfg = demos["teacher"]
    priority_indices, priority_labels = resolve_teacher_priority(
        manifest,
        teacher_cfg.get("priority"),
        strategy=teacher_cfg.get("strategy", "priority"),
    )

    # Validate reused demos directory if provided
    reused_demos_meta = None
    reused_demos_validation = None
    validated_core = {
        "collision_mode": cm,
        "native_library_path": lib_file,
        "native_library_sha256": native_sha,
        "manifest_path": manifest_path,
        "manifest_rel": _portable_path(manifest_historical or manifest_path, root=root),
        "library_path": library_path,
        "library_rel": _portable_path(library_historical or library_path, root=root),
        "manifest": manifest,
        "manifest_hash": manifest["manifest_hash"],
        "n_capabilities": n_caps,
        "action_space_size": n_actions,
        "priority_indices": priority_indices,
        "priority_labels": priority_labels,
        "space_metadata": space.training_metadata(),
    }
    if demos_dir:
        reused_demos_meta, reused_demos_validation = validate_demos_dataset(
            demos_dir, pcfg, validated_core, root=root, stage="validate"
        )

    return {
        **validated_core,
        "reused_demos_meta": reused_demos_meta,
        "reused_demos_validation": reused_demos_validation,
    }


def expected_observation_schema(pcfg):
    """Expected {obs_key: {"shape": [...], "dtype": "..."}} for the pipeline's feature configuration."""
    from skillforge.features import features_v2_space

    space = features_v2_space()
    schema = {k: {"shape": list(sp.shape), "dtype": str(sp.dtype)} for k, sp in space.spaces.items()}
    if pcfg.get("pipeline", {}).get("timers"):
        from skillforge.skills.hybrid_env import TIMER_FEATURES
        schema["timers"] = {"shape": [int(TIMER_FEATURES)], "dtype": "float32"}
    return schema


def _expected_capability_entries(validated):
    """Ordered capability identity list [{action_index, skill_id, version, sha256}] from the validated manifest."""
    skills = list((validated.get("manifest") or {}).get("skills") or [])
    out = []
    for i, row in enumerate(skills):
        out.append({
            "action_index": int(row.get("action_index", N_PRIMITIVE + i)),
            "skill_id": row.get("skill_id"),
            "version": row.get("version"),
            "sha256": row.get("sha256"),
        })
    return out


def validate_demos_dataset(demos_dir, pcfg, validated, *, root=None, stage="validate"):
    """Comprehensively validate a demonstration dataset (demos.npz + meta.json) for integrity and compatibility.

    Distinguishes:
      - verified incompatibility or corruption -> raises PipelineStageError(stage, ...)
      - incomplete historical metadata -> allowed only when all actual arrays, observation schema, and
        present metadata fields are compatible; returns status='compatible_incomplete_metadata' with missing_metadata.
    """
    import zipfile

    d_abs = _resolve_path(demos_dir, root=root)
    npz_p = os.path.join(d_abs, "demos.npz")
    meta_p = os.path.join(d_abs, "meta.json")
    if not os.path.isfile(npz_p) or not os.path.isfile(meta_p):
        raise PipelineStageError(stage, f"--demos-dir {d_abs} must contain both demos.npz and meta.json")
    try:
        with open(meta_p, encoding="utf-8") as f:
            meta = json.load(f)
    except Exception as exc:
        raise PipelineStageError(stage, f"Failed to read {meta_p}: {exc}") from exc
    if not isinstance(meta, dict):
        raise PipelineStageError(stage, f"{meta_p} must contain a JSON object")

    errors = []
    missing_metadata = []

    # 1. Actual dataset SHA-256 verification
    try:
        actual_sha = sha256_file(npz_p)
    except OSError as exc:
        raise PipelineStageError(stage, f"Failed to hash {npz_p}: {exc}") from exc
    recorded_sha = meta.get("demos_sha256")
    if recorded_sha:
        if str(recorded_sha) != actual_sha:
            errors.append(
                f"demos.npz SHA-256 mismatch (corrupted or modified dataset): "
                f"meta.json records {str(recorded_sha)[:12]}, file on disk is {actual_sha[:12]}"
            )
    else:
        missing_metadata.append("demos_sha256")

    # 2. Capability manifest, source hashes, and action ordering
    n_actions = int(validated["action_space_size"])
    n_caps = int(validated["n_capabilities"])
    expected_caps = _expected_capability_entries(validated)
    expected_action_map = (validated.get("space_metadata") or {}).get("action_map")

    if meta.get("manifest_hash"):
        if meta["manifest_hash"] != validated["manifest_hash"]:
            errors.append(
                f"--demos-dir manifest_hash ({str(meta['manifest_hash'])[:12]}) "
                f"does not match target manifest ({validated['manifest_hash'][:12]})"
            )
    else:
        missing_metadata.append("manifest_hash")

    if meta.get("action_space_size") is not None:
        if int(meta["action_space_size"]) != n_actions:
            errors.append(f"dataset action_space_size ({meta['action_space_size']}) != target ({n_actions})")
    else:
        missing_metadata.append("action_space_size")

    if meta.get("n_capabilities") is not None:
        if int(meta["n_capabilities"]) != n_caps:
            errors.append(f"dataset n_capabilities ({meta['n_capabilities']}) != target ({n_caps})")
    else:
        missing_metadata.append("n_capabilities")

    if "capabilities" in meta and isinstance(meta["capabilities"], list):
        rec_caps = [
            {
                "action_index": int(c.get("action_index", N_PRIMITIVE + i)),
                "skill_id": c.get("skill_id"),
                "version": c.get("version"),
                "sha256": c.get("sha256"),
            }
            for i, c in enumerate(meta["capabilities"])
            if isinstance(c, dict)
        ]
        if rec_caps != expected_caps:
            errors.append("dataset capabilities (source hashes or action ordering) do not match target manifest")
    else:
        missing_metadata.append("capabilities")

    if "action_map" in meta and meta["action_map"] is not None:
        if expected_action_map is not None and meta["action_map"] != expected_action_map:
            errors.append(f"dataset action_map ({meta['action_map']}) does not match target ({expected_action_map})")
    else:
        missing_metadata.append("action_map")

    # 3. Environment, feature, reward, and teacher configuration
    pipe = pcfg["pipeline"]
    ppo_cfg = pcfg["ppo"]
    demos_cfg = pcfg["demos"]
    cm = validated["collision_mode"]
    env_meta = meta.get("environment") if isinstance(meta.get("environment"), dict) else {}

    rec_cm = meta.get("collision_mode") or env_meta.get("collision_mode")
    if rec_cm:
        if rec_cm != cm:
            errors.append(f"--demos-dir collision_mode ({rec_cm!r}) does not match pipeline collision_mode ({cm!r})")
    else:
        missing_metadata.append("collision_mode")

    rec_mask_mode = meta.get("mask_mode") or env_meta.get("mask_mode")
    if rec_mask_mode:
        if rec_mask_mode != pipe["mask_mode"]:
            errors.append(f"dataset mask_mode ({rec_mask_mode!r}) does not match pipeline ({pipe['mask_mode']!r})")
    else:
        missing_metadata.append("mask_mode")

    if "frame_skip" in env_meta:
        if int(env_meta["frame_skip"]) != int(ppo_cfg["frame_skip"]):
            errors.append(f"dataset frame_skip ({env_meta['frame_skip']}) != target ({ppo_cfg['frame_skip']})")
    else:
        missing_metadata.append("environment.frame_skip")

    if "max_episode_steps" in env_meta:
        if int(env_meta["max_episode_steps"]) != int(ppo_cfg["max_episode_steps"]):
            errors.append(f"dataset max_episode_steps ({env_meta['max_episode_steps']}) != target ({ppo_cfg['max_episode_steps']})")
    else:
        missing_metadata.append("environment.max_episode_steps")

    if env_meta.get("native_library_sha256"):
        if env_meta["native_library_sha256"] != validated["native_library_sha256"]:
            errors.append(
                f"dataset native_library_sha256 ({str(env_meta['native_library_sha256'])[:12]}) "
                f"!= target ({validated['native_library_sha256'][:12]})"
            )
    else:
        missing_metadata.append("environment.native_library_sha256")

    feat_meta = meta.get("features") if isinstance(meta.get("features"), dict) else {}
    if "timers" in feat_meta:
        if bool(feat_meta["timers"]) != bool(pipe.get("timers")):
            errors.append(f"dataset features.timers ({bool(feat_meta['timers'])}) != target ({bool(pipe.get('timers'))})")
    else:
        missing_metadata.append("features.timers")

    expected_env_cfg = build_env_config(pcfg, curriculum=False, for_ppo=False, root=root)
    rew_meta = meta.get("reward") if isinstance(meta.get("reward"), dict) else {}
    rec_obj = meta.get("objective") or rew_meta.get("objective")
    if rec_obj:
        if rec_obj != pipe["objective"]:
            errors.append(f"dataset reward objective ({rec_obj!r}) != target ({pipe['objective']!r})")
    else:
        missing_metadata.append("objective")

    if isinstance(rew_meta.get("weights"), dict):
        if rew_meta["weights"] != expected_env_cfg["reward"]["weights"]:
            errors.append("dataset reward weights do not match target resolved reward weights")
    else:
        missing_metadata.append("reward.weights")

    teacher_meta = meta.get("teacher") if isinstance(meta.get("teacher"), dict) else {}
    if teacher_meta:
        if teacher_meta.get("strategy") and teacher_meta["strategy"] != demos_cfg["teacher"]["strategy"]:
            errors.append(
                f"dataset teacher.strategy ({teacher_meta['strategy']!r}) != target ({demos_cfg['teacher']['strategy']!r})"
            )
        if teacher_meta.get("priority_indices") is not None:
            if list(teacher_meta["priority_indices"]) != list(validated["priority_indices"]):
                errors.append(
                    f"dataset teacher.priority_indices ({teacher_meta['priority_indices']}) "
                    f"!= target ({validated['priority_indices']})"
                )
        if teacher_meta.get("priority_labels") is not None:
            if list(teacher_meta["priority_labels"]) != list(validated["priority_labels"]):
                errors.append(
                    f"dataset teacher.priority_labels ({teacher_meta['priority_labels']}) "
                    f"!= target ({validated['priority_labels']})"
                )
    else:
        missing_metadata.append("teacher")

    planner_meta = meta.get("planner") if isinstance(meta.get("planner"), dict) else None
    if planner_meta is not None:
        for pk in ("depth", "horizon", "aggregation"):
            if pk in planner_meta and planner_meta[pk] != demos_cfg["planner"].get(pk):
                errors.append(f"dataset planner.{pk} ({planner_meta[pk]!r}) != target ({demos_cfg['planner'].get(pk)!r})")
    else:
        missing_metadata.append("planner")

    # 4. Observation schema, array shapes, dtypes, and value integrity in demos.npz
    expected_obs = expected_observation_schema(pcfg)
    if isinstance(meta.get("observation_schema"), dict):
        if meta["observation_schema"] != expected_obs:
            errors.append("dataset meta.json observation_schema does not match target feature configuration")
    else:
        missing_metadata.append("observation_schema")

    n_pairs = None
    try:
        with np.load(npz_p, allow_pickle=False) as d:
            files = set(d.files)
            mask_key = "mask" if "mask" in files else ("mask8" if "mask8" in files else None)
            if mask_key is None:
                errors.append("demos.npz is missing required 'mask' array")
            else:
                mask_arr = np.asarray(d[mask_key])
                if mask_arr.ndim != 2:
                    errors.append(f"demos.npz '{mask_key}' must be 2D, got shape {mask_arr.shape}")
                else:
                    n_pairs = int(mask_arr.shape[0])
                    if n_pairs < 2:
                        errors.append(f"demos.npz must contain at least 2 pairs, got {n_pairs}")
                    if mask_arr.shape[1] != n_actions:
                        errors.append(f"demos.npz '{mask_key}' width ({mask_arr.shape[1]}) != target action space size ({n_actions})")
                    if mask_arr.dtype != np.bool_ and not np.issubdtype(mask_arr.dtype, np.integer):
                        errors.append(f"demos.npz '{mask_key}' must be bool or integer, got dtype {mask_arr.dtype}")
                    else:
                        mask_b = mask_arr.astype(bool)
                        if n_pairs > 0 and mask_b.shape[1] >= N_PRIMITIVE and not mask_b[:, :N_PRIMITIVE].any(axis=1).all():
                            errors.append("demos.npz contains states with no legal primitive action in mask")
                        if meta.get("pairs") is not None and int(meta["pairs"]) != n_pairs:
                            errors.append(f"demos.npz length ({n_pairs}) != meta.json pairs ({meta['pairs']})")

            # Validate required non-observation arrays
            req_1d = [
                ("prim_planner", "int"),
                ("label_priority", "int"),
                ("reward", "float"),
                ("trajectory", "int"),
                ("validation", "bool"),
            ]
            loaded_1d = {}
            for name, kind in req_1d:
                if name not in files:
                    errors.append(f"demos.npz is missing required '{name}' array")
                    continue
                arr = np.asarray(d[name])
                if arr.ndim != 1:
                    errors.append(f"demos.npz '{name}' must be 1D, got shape {arr.shape}")
                    continue
                if n_pairs is not None and len(arr) != n_pairs:
                    errors.append(f"demos.npz '{name}' length ({len(arr)}) != mask length ({n_pairs})")
                if kind == "int" and not np.issubdtype(arr.dtype, np.integer):
                    errors.append(f"demos.npz '{name}' must have integer dtype, got {arr.dtype}")
                elif kind == "float" and not (np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer)):
                    errors.append(f"demos.npz '{name}' must have numeric dtype, got {arr.dtype}")
                elif kind == "bool" and arr.dtype != np.bool_:
                    errors.append(f"demos.npz '{name}' must have bool dtype, got {arr.dtype}")
                if kind == "float" and not np.isfinite(arr).all():
                    errors.append(f"demos.npz '{name}' contains non-finite (NaN/Inf) values")
                loaded_1d[name] = arr

            if mask_key is not None and n_pairs is not None and mask_arr.ndim == 2 and mask_arr.shape[1] == n_actions:
                mask_b = mask_arr.astype(bool)
                if "prim_planner" in loaded_1d and len(loaded_1d["prim_planner"]) == n_pairs:
                    pp = loaded_1d["prim_planner"]
                    if np.issubdtype(pp.dtype, np.integer) and ((pp < 0).any() or (pp >= N_PRIMITIVE).any()):
                        errors.append(f"demos.npz 'prim_planner' has out-of-range action indices (expected 0..{N_PRIMITIVE - 1})")
                    elif np.issubdtype(pp.dtype, np.integer) and not mask_b[np.arange(n_pairs), pp].all():
                        errors.append("demos.npz 'prim_planner' selects masked/illegal primitive actions")
                if "label_priority" in loaded_1d and len(loaded_1d["label_priority"]) == n_pairs:
                    lp = loaded_1d["label_priority"]
                    if np.issubdtype(lp.dtype, np.integer) and ((lp < 0).any() or (lp >= n_actions).any()):
                        errors.append(f"demos.npz 'label_priority' has out-of-range action indices (expected 0..{n_actions - 1})")
                    elif np.issubdtype(lp.dtype, np.integer) and not mask_b[np.arange(n_pairs), lp].all():
                        errors.append("demos.npz 'label_priority' selects masked/illegal actions")

            if "cap_prims" in files:
                cp = np.asarray(d["cap_prims"])
                if cp.ndim != 2 or (n_pairs is not None and cp.shape != (n_pairs, n_caps)):
                    errors.append(f"demos.npz 'cap_prims' has shape {cp.shape}, expected ({n_pairs}, {n_caps})")
                elif not np.issubdtype(cp.dtype, np.integer):
                    errors.append(f"demos.npz 'cap_prims' must have integer dtype, got {cp.dtype}")

            # Validate observation arrays against expected schema
            found_obs_keys = sorted(k[4:] for k in files if k.startswith("obs_"))
            expected_obs_keys = sorted(expected_obs.keys())
            if found_obs_keys != expected_obs_keys:
                missing_obs = sorted(set(expected_obs_keys) - set(found_obs_keys))
                extra_obs = sorted(set(found_obs_keys) - set(expected_obs_keys))
                parts = []
                if missing_obs:
                    parts.append(f"missing={missing_obs}")
                if extra_obs:
                    parts.append(f"unexpected={extra_obs}")
                errors.append(f"demos.npz observation keys mismatch target feature config ({', '.join(parts)})")
            else:
                for ok in expected_obs_keys:
                    arr = np.asarray(d[f"obs_{ok}"])
                    exp_shape = tuple(expected_obs[ok]["shape"])
                    exp_dtype = np.dtype(expected_obs[ok]["dtype"])
                    if n_pairs is not None and arr.shape != (n_pairs, *exp_shape):
                        errors.append(f"demos.npz 'obs_{ok}' shape {arr.shape} != expected {(n_pairs, *exp_shape)}")
                    if arr.dtype != exp_dtype:
                        errors.append(f"demos.npz 'obs_{ok}' dtype {arr.dtype} != expected {exp_dtype}")
                    elif not np.isfinite(arr).all():
                        errors.append(f"demos.npz 'obs_{ok}' contains non-finite (NaN/Inf) values")
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        errors.append(f"demos.npz is corrupted or unreadable ({exc})")

    if errors:
        raise PipelineStageError(
            stage,
            f"Incompatible or corrupted demonstration dataset at {d_abs}: " + "; ".join(errors),
        )

    status = "compatible" if not missing_metadata else "compatible_incomplete_metadata"
    fully_verified = (not missing_metadata) and bool(recorded_sha)
    validation = {
        "status": status,
        "fully_verified": fully_verified,
        "actual_demos_sha256": actual_sha,
        "sha256_verified": bool(recorded_sha),
        "pairs": n_pairs,
        "missing_metadata": sorted(set(missing_metadata)),
        **({"verification_warning": (
            "Legacy demonstration dataset has incomplete metadata and is NOT fully verified; "
            f"unverified fields: {', '.join(sorted(set(missing_metadata)))}"
        )} if not fully_verified else {}),
    }
    return meta, validation


def _write_stage_status(out_dir, stage, *, current=None, total=None, unit=None, detail="", started_at=None, stage_started_at=None, eta_seconds=None):
    """Atomically write pipeline_status.json so Lab progress/Runs can show live stage, progress and ETA."""
    if not out_dir:
        return
    try:
        os.makedirs(out_dir, exist_ok=True)
        now = time.time()
        payload = {
            "stage": stage,
            "current": current,
            "total": total,
            "unit": unit,
            "detail": detail,
            "started_at": started_at,
            "stage_started_at": stage_started_at or now,
            "updated_at": now,
            "eta_seconds": eta_seconds,
        }
        tmp = os.path.join(out_dir, ".pipeline_status.tmp")
        dst = os.path.join(out_dir, "pipeline_status.json")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        os.replace(tmp, dst)
    except OSError:
        pass


def collect_hybrid_demos(pcfg, validated, demos_dir, *, root=None, verbose=True, on_progress=None):
    """Stage 1: Collect capability-aware hybrid demonstrations without requiring any legacy BC model."""
    from skillforge.envs import make_env
    from skillforge.planner import Planner
    from skillforge.skills.hybrid_env import find_hybrid

    demos_cfg = pcfg["demos"]
    cm = validated["collision_mode"]
    n_caps = validated["n_capabilities"]
    n_actions = validated["action_space_size"]
    priority_indices = validated["priority_indices"]
    priority_labels = validated["priority_labels"]
    planner_spec = dict(demos_cfg["planner"])

    pairs = int(demos_cfg["pairs"])
    segment = int(demos_cfg["segment"])
    explore = float(demos_cfg["explore"])
    fresh_share = float(demos_cfg["fresh_share"])
    noop_max = int(demos_cfg["noop_max"])
    seed = int(demos_cfg["seed"])
    val_mod = int(demos_cfg.get("validation_mod", 8))
    val_rem = int(demos_cfg.get("validation_rem", 7))
    rollout_policy = demos_cfg.get("rollout_policy", "alternating")
    use_curriculum = bool(demos_cfg["curriculum"].get("enabled", True)) and fresh_share < 1.0

    t0 = time.perf_counter()
    envs = {}
    try:
        cfg_fresh = build_env_config(pcfg, curriculum=False, seed=seed, for_ppo=False, root=root)
        envs["fresh"] = make_env(cfg_fresh, noop_max=noop_max)
        if use_curriculum:
            cfg_cur = build_env_config(pcfg, curriculum=True, seed=seed, for_ppo=False, root=root)
            envs["curriculum"] = make_env(cfg_cur, curriculum=True)

        for kind, env in envs.items():
            if env.unwrapped.collision_mode != cm:
                raise PipelineStageError(
                    "demos",
                    f"{kind} environment has collision_mode={env.unwrapped.collision_mode!r}, expected {cm!r}",
                )

        rng = np.random.default_rng(seed)
        keys = list(envs["fresh"].observation_space.spaces)
        buf = {k: [] for k in keys}

        mask_l, prim_planner_l, label_priority_l = [], [], []
        cap_prims_l, rew_l, traj_l, val_l, start_l = [], [], [], [], []

        overlap_counts = collections.Counter()
        agree_counts = collections.Counter()
        agree_denoms = collections.Counter()
        stats = {"decisions": 0, "lives_lost": 0, "levels": 0, "explored": 0, "planner_sim_steps": 0}
        progress = ProgressReporter(pairs, label="demos", unit="pairs")

        tid = 0
        while len(mask_l) < pairs:
            kind = "fresh" if (not use_curriculum or rng.random() < fresh_share) else "curriculum"
            if rollout_policy == "alternating":
                use_hybrid_rollout = (tid % 2 == 0)
            elif rollout_policy == "priority":
                use_hybrid_rollout = True
            else:
                use_hybrid_rollout = False

            env = envs[kind]
            h = find_hybrid(env)
            if h is None:
                raise PipelineStageError("demos", "HybridActions wrapper missing from demonstration environment")
            obs, info = env.reset(seed=int(rng.integers(1 << 30)))
            if h.simulator is not None and h.simulator.collision_mode != cm:
                raise PipelineStageError(
                    "demos",
                    f"Predictive simulator has collision_mode={h.simulator.collision_mode!r}, expected {cm!r}",
                )
            stage = info.get("curriculum_start", "fresh")
            planner = Planner(env.unwrapped, planner_spec)

            before_len = len(mask_l)
            try:
                for _ in range(segment):
                    m = np.asarray(h.action_masks(), dtype=bool)
                    m5 = m[:N_PRIMITIVE]
                    res = h._resolution
                    c_prims = [int(res.results[i].action) if m[N_PRIMITIVE + i] else -1 for i in range(n_caps)]

                    p_act = int(planner.decide())
                    if not m5[p_act]:
                        p_act = int(np.flatnonzero(m5)[0])

                    combo = ",".join(str(N_PRIMITIVE + i) for i in range(n_caps) if m[N_PRIMITIVE + i]) or "none"
                    overlap_counts[combo] += 1
                    for i in range(n_caps):
                        if m[N_PRIMITIVE + i]:
                            agree_denoms[f"c{N_PRIMITIVE + i}_vs_planner"] += 1
                            agree_counts[f"c{N_PRIMITIVE + i}_vs_planner"] += int(c_prims[i] == p_act)
                    for i in range(n_caps):
                        for j in range(i + 1, n_caps):
                            if m[N_PRIMITIVE + i] and m[N_PRIMITIVE + j]:
                                agree_denoms[f"c{N_PRIMITIVE + i}_vs_c{N_PRIMITIVE + j}"] += 1
                                agree_counts[f"c{N_PRIMITIVE + i}_vs_c{N_PRIMITIVE + j}"] += int(c_prims[i] == c_prims[j])

                    lbl_prio = select_teacher_action(m, p_act, priority_indices)
                    do = lbl_prio if use_hybrid_rollout else p_act
                    if rng.random() < explore:
                        do = int(rng.choice(np.flatnonzero(m)))
                        planner.left = 0
                        stats["explored"] += 1
                    elif do >= N_PRIMITIVE and c_prims[do - N_PRIMITIVE] != p_act:
                        planner.left = 0

                    for k in keys:
                        buf[k].append(np.asarray(obs[k]))
                    mask_l.append(m)
                    prim_planner_l.append(p_act)
                    label_priority_l.append(lbl_prio)
                    cap_prims_l.append(c_prims)
                    traj_l.append(tid)
                    val_l.append((tid % val_mod) == val_rem if val_mod > 0 else False)
                    start_l.append(stage)

                    obs, r, term, trunc, info = env.step(do)
                    rew_l.append(float(r))
                    stats["decisions"] += 1
                    stats["lives_lost"] += int(info["reward_terms"]["life_loss"])
                    stats["levels"] += int(info["reward_terms"]["level_clear"])
                    if term or trunc or len(mask_l) >= pairs:
                        break
            finally:
                stats["planner_sim_steps"] += planner.stats["sim_steps"]
                planner.close()

            tid += 1
            delta = len(mask_l) - before_len
            line = progress.update(
                delta,
                detail=f"trajs={tid} lives_lost={stats['lives_lost']} levels={stats['levels']}",
            )
            if on_progress is not None:
                done_n = len(mask_l)
                el_s = max(1e-6, time.perf_counter() - t0)
                rate = done_n / el_s if done_n > 0 else 0.0
                eta = max(0.0, (pairs - done_n) / rate) if rate > 0 else None
                on_progress(done_n, pairs, f"trajs={tid} lives_lost={stats['lives_lost']} levels={stats['levels']}", eta)
            if verbose and (tid % 5 == 0 or len(mask_l) >= pairs):
                print(line, flush=True)
    except PipelineStageError:
        raise
    except Exception as exc:
        raise PipelineStageError("demos", f"Demonstration collection failed: {exc}") from exc
    finally:
        for e in envs.values():
            e.close()

    os.makedirs(demos_dir, exist_ok=True)
    npz_path = os.path.join(demos_dir, "demos.npz")
    meta_path = os.path.join(demos_dir, "meta.json")

    mask_arr = np.stack(mask_l)
    cap_prims_arr = np.array(cap_prims_l, dtype=np.int8).reshape(len(mask_l), n_caps)
    prim_planner_arr = np.array(prim_planner_l, dtype=np.int64)
    label_priority_arr = np.array(label_priority_l, dtype=np.int64)
    reward_arr = np.array(rew_l, dtype=np.float32)
    traj_arr = np.array(traj_l, dtype=np.int32)
    val_arr = np.array(val_l, dtype=bool)
    start_arr = np.array(start_l)
    obs_arrays = {k: np.stack(v) for k, v in buf.items()}
    np.savez_compressed(
        npz_path,
        **{f"obs_{k}": arr for k, arr in obs_arrays.items()},
        mask=mask_arr,
        prim_planner=prim_planner_arr,
        label_priority=label_priority_arr,
        cap_prims=cap_prims_arr,
        reward=reward_arr,
        trajectory=traj_arr,
        validation=val_arr,
        start=start_arr,
    )

    demos_sha = sha256_file(npz_path)
    n = len(mask_l)
    wall = round(time.perf_counter() - t0, 1)
    obs_schema = {k: {"shape": list(arr.shape[1:]), "dtype": str(arr.dtype)} for k, arr in obs_arrays.items()}
    array_schema = {
        name: {"shape": list(arr.shape), "dtype": str(arr.dtype)}
        for name, arr in (
            ("mask", mask_arr),
            ("prim_planner", prim_planner_arr),
            ("label_priority", label_priority_arr),
            ("cap_prims", cap_prims_arr),
            ("reward", reward_arr),
            ("trajectory", traj_arr),
            ("validation", val_arr),
            ("start", start_arr),
        )
    }
    meta = {
        "schema": PIPELINE_SCHEMA,
        "compatibility_schema": "skillforge-demos-compat/1",
        "collision_mode": cm,
        "mask_mode": pcfg["pipeline"]["mask_mode"],
        "action_space_size": n_actions,
        "n_capabilities": n_caps,
        "pairs": n,
        "trajectories": tid,
        "validation_pairs": int(np.sum(val_l)),
        "seed": seed,
        "segment": segment,
        "explore": explore,
        "fresh_share": fresh_share,
        "noop_max": noop_max,
        "rollout_policy": rollout_policy,
        "wall_seconds": wall,
        "manifest": validated["manifest_rel"],
        "manifest_hash": validated["manifest_hash"],
        "capabilities": _expected_capability_entries(validated),
        "action_map": (validated.get("space_metadata") or {}).get("action_map"),
        "features": {"timers": bool(pcfg["pipeline"].get("timers")), "observation_id": "features_v2"},
        "environment": {
            "collision_mode": cm,
            "mask_mode": pcfg["pipeline"]["mask_mode"],
            "frame_skip": int(cfg_fresh["env"]["frame_skip"]),
            "max_episode_steps": int(cfg_fresh["env"]["max_episode_steps"]),
            "native_library_sha256": validated["native_library_sha256"],
        },
        "objective": pcfg["pipeline"]["objective"],
        "reward": {
            "objective": cfg_fresh["reward"]["objective"],
            "weights": dict(cfg_fresh["reward"]["weights"]),
        },
        "observation_schema": obs_schema,
        "array_schema": array_schema,
        "planner": planner_spec,
        "teacher": {
            "strategy": demos_cfg["teacher"]["strategy"],
            "priority_indices": priority_indices,
            "priority_labels": priority_labels,
        },
        "planner_sim_steps_per_decision": round(stats["planner_sim_steps"] / max(stats["decisions"], 1), 1),
        "lives_lost": stats["lives_lost"],
        "levels_cleared": stats["levels"],
        "explored_steps": stats["explored"],
        "starts": {s: int(np.sum(np.array(start_l) == s)) for s in sorted(set(start_l))},
        "capability_avail_rates": {
            str(N_PRIMITIVE + i): round(float(mask_arr[:, N_PRIMITIVE + i].mean()), 4) for i in range(n_caps)
        },
        "overlap_histogram": {k: {"count": v, "share": round(v / n, 4)} for k, v in sorted(overlap_counts.items())},
        "pairwise_agreement": {k: round(agree_counts[k] / max(agree_denoms[k], 1), 4) for k in sorted(agree_denoms)},
        "label_priority_hist": np.bincount(np.array(label_priority_l, dtype=np.int64), minlength=n_actions).tolist(),
        "demos_sha256": demos_sha,
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return demos_dir, meta


def compute_returns(rew, traj, val, gamma=0.99):
    """Per-trajectory discounted returns scaled by the training split's standard deviation."""
    ret = np.zeros(len(rew), np.float32)
    run = 0.0
    for i in range(len(rew) - 1, -1, -1):
        run = rew[i] + (gamma * run if i + 1 < len(rew) and traj[i + 1] == traj[i] else 0.0)
        ret[i] = run
    train_ret = ret[~val]
    scale = float(train_ret.std()) if len(train_ret) > 0 else 1.0
    if scale == 0.0:
        scale = 1.0
    return (ret / scale).astype(np.float32), scale


def masked_label_smooth_ce(logits, targets, mask, eps=0.0):
    """Masked cross-entropy with optional uniform label smoothing spread over legal actions only."""
    import torch.nn.functional as F

    masked_logits = logits.masked_fill(~mask, -1e9)
    log_probs = F.log_softmax(masked_logits, dim=-1)
    nll = -log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    if eps <= 0.0:
        return nll.mean()
    legal_f = mask.float()
    legal_cnt = legal_f.sum(dim=-1).clamp_min(1.0)
    uni_nll = -(log_probs * legal_f).sum(dim=-1) / legal_cnt
    return ((1.0 - eps) * nll + eps * uni_nll).mean()


def gradient_health(model, obs_dict, mask_arr, n_primitive=N_PRIMITIVE):
    """Per-capability probability calibration and gradient-health stats on validation states."""
    import torch

    pol = model.policy
    pol.eval()
    probs_l = []
    bs = 1024
    n = len(mask_arr)
    n_actions = mask_arr.shape[1]
    with torch.no_grad():
        for i in range(0, n, bs):
            o = {k: torch.as_tensor(v[i:i + bs]).float() for k, v in obs_dict.items()}
            m = torch.as_tensor(mask_arr[i:i + bs], dtype=torch.bool)
            p = pol.get_distribution(o, action_masks=m).distribution.probs.cpu().numpy()
            probs_l.append(p)
    probs = np.concatenate(probs_l, axis=0)
    out = {}
    for ci in range(n_primitive, n_actions):
        avail = mask_arr[:, ci]
        if not avail.any():
            out[str(ci)] = {"avail_n": 0}
            continue
        pc = probs[avail, ci]
        det_win = (probs[avail].argmax(axis=1) == ci).mean()
        out[str(ci)] = {
            "avail_n": int(avail.sum()),
            "det_win_rate": round(float(det_win), 4),
            "p_mean": round(float(pc.mean()), 4),
            "p_p10": round(float(np.percentile(pc, 10)), 4),
            "p_p50": round(float(np.percentile(pc, 50)), 4),
            "p_p90": round(float(np.percentile(pc, 90)), 4),
            "pct_gt99": round(float(np.mean(pc > 0.99)), 4),
            "mean_p1mp": round(float(np.mean(pc * (1.0 - pc))), 4),
        }
    return out


def _resolve_train_val_split(val_raw, traj):
    """Ensure both training and validation splits are non-empty, even on tiny single-trajectory datasets."""
    val = np.asarray(val_raw, dtype=bool).copy()
    if not val.any() or val.all():
        unique_trajs = np.unique(traj)
        if len(unique_trajs) >= 2:
            val = (traj == unique_trajs[-1])
        else:
            val = np.zeros(len(traj), dtype=bool)
            n_val = max(1, len(traj) // 5)
            val[-n_val:] = True
    return val


def train_joint_bc(pcfg, validated, demos_dir, demos_meta, bc_dir, *, root=None, verbose=True, on_progress=None):
    """Stage 2: Train joint (5 + N)-action behaviour-cloning policy with label smoothing and aux primitive loss."""
    import torch
    import torch.nn.functional as F

    from skillforge.envs import make_vec_env
    from skillforge.evaluate import algorithm
    from skillforge.train import run_metadata

    bc_cfg = pcfg["bc"]
    cm = validated["collision_mode"]
    n_actions = validated["action_space_size"]
    epochs = int(bc_cfg["epochs"])
    batch = int(bc_cfg["batch_size"])
    lr = float(bc_cfg["lr"])
    aux_prim_coef = float(bc_cfg["aux_prim_coef"])
    label_smooth = float(bc_cfg["label_smooth"])
    vf_coef = float(bc_cfg["vf_coef"])
    max_grad_norm = float(bc_cfg["max_grad_norm"])
    seed = int(bc_cfg["seed"])

    t0 = time.perf_counter()
    npz_path = os.path.join(demos_dir, "demos.npz")
    try:
        validated_meta, demos_validation = validate_demos_dataset(demos_dir, pcfg, validated, root=root, stage="bc")
        if not demos_meta:
            demos_meta = validated_meta
        with np.load(npz_path, allow_pickle=False) as d:
            mask_key = "mask" if "mask" in d.files else "mask8"
            mask_np = np.asarray(d[mask_key], dtype=bool)
            keys = [k[4:] for k in d.files if k.startswith("obs_")]
            obs_np = {k: np.asarray(d[f"obs_{k}"]) for k in keys}
            y_cap_np = np.asarray(d["label_priority"], dtype=np.int64)
            y_prim_np = np.asarray(d["prim_planner"], dtype=np.int64)
            rew_np = np.asarray(d["reward"], dtype=np.float32)
            traj_np = np.asarray(d["trajectory"], dtype=np.int32)
            val_raw = np.asarray(d["validation"], dtype=bool)

        torch.manual_seed(seed)
        cfg = build_env_config(pcfg, curriculum=False, seed=seed, for_ppo=False, root=root)
        venv = make_vec_env(cfg, 1)
        try:
            model = algorithm(cfg)(
                "MultiInputPolicy",
                venv,
                seed=seed,
                device="cpu",
                verbose=0,
                policy_kwargs=dict(net_arch=cfg["policy"]["net_arch"]),
                **cfg["ppo"],
            )
        finally:
            venv.close()

        pol = model.policy
        n_total = len(mask_np)
        obs_t = {k: torch.as_tensor(obs_np[k]).float() for k in keys}
        y_cap = torch.as_tensor(y_cap_np, dtype=torch.long)
        y_prim = torch.as_tensor(y_prim_np, dtype=torch.long)
        mask_t = torch.as_tensor(mask_np, dtype=torch.bool)
        m5 = mask_t[:, :N_PRIMITIVE]

        val = _resolve_train_val_split(val_raw, traj_np)
        ret_np, _ = compute_returns(rew_np, traj_np, val, float(bc_cfg["gamma"]))
        v_tgt = torch.as_tensor(ret_np)
        tr_idx, va_idx = np.flatnonzero(~val), np.flatnonzero(val)

        opt = torch.optim.Adam(pol.parameters(), lr=lr)
        rng = np.random.default_rng(seed)
        best = None
        hist = []
        progress = ProgressReporter(epochs, label="bc", unit="epochs")

        def fwd_lv(o_b):
            feats = pol.extract_features(o_b)
            lat_pi, lat_vf = pol.mlp_extractor(feats)
            return pol.action_net(lat_pi), pol.value_net(lat_vf).flatten()

        for ep in range(epochs):
            pol.train()
            perm = rng.permutation(tr_idx)
            n_batches = max(len(tr_idx) // batch, 1)
            for b in np.array_split(perm, n_batches):
                o_b = {k: v[b] for k, v in obs_t.items()}
                logits, vals = fwd_lv(o_b)
                loss = masked_label_smooth_ce(logits, y_cap[b], mask_t[b], eps=label_smooth) + vf_coef * F.mse_loss(vals, v_tgt[b])
                if aux_prim_coef > 0.0:
                    loss = loss + aux_prim_coef * masked_label_smooth_ce(logits[:, :N_PRIMITIVE], y_prim[b], m5[b], eps=0.0)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(pol.parameters(), max_grad_norm)
                opt.step()

            pol.eval()
            with torch.no_grad():
                o_v = {k: v[va_idx] for k, v in obs_t.items()}
                lg_v, vl_v = fwd_lv(o_v)
                nll_v = float(masked_label_smooth_ce(lg_v, y_cap[va_idx], mask_t[va_idx], eps=0.0))
                nll_p = float(masked_label_smooth_ce(lg_v[:, :N_PRIMITIVE], y_prim[va_idx], m5[va_idx], eps=0.0))
                acc_joint = float((lg_v.masked_fill(~mask_t[va_idx], -1e9).argmax(-1) == y_cap[va_idx]).float().mean())
                acc5 = float((lg_v[:, :N_PRIMITIVE].masked_fill(~m5[va_idx], -1e9).argmax(-1) == y_prim[va_idx]).float().mean())
                vmse = float(F.mse_loss(vl_v, v_tgt[va_idx]))

            row = {
                "epoch": ep + 1,
                "val_nll": round(nll_v, 4),
                "val_acc": round(acc_joint, 4),
                "val_nll5": round(nll_p, 4),
                "val_acc5": round(acc5, 4),
                "val_vmse": round(vmse, 4),
            }
            hist.append(row)
            is_best = best is None or nll_v < best[0]
            if is_best:
                best = (nll_v, {k: v.clone() for k, v in pol.state_dict().items()}, ep + 1)

            line = progress.update(
                1,
                detail=f"val_nll={row['val_nll']} val_acc={row['val_acc']} val_acc5={row['val_acc5']}{' *best' if is_best else ''}",
            )
            if on_progress is not None:
                done_ep = ep + 1
                el_s = max(1e-6, time.perf_counter() - t0)
                eta = max(0.0, (epochs - done_ep) * (el_s / done_ep)) if done_ep > 0 else None
                on_progress(done_ep, epochs, f"val_nll={row['val_nll']} val_acc={row['val_acc']}", eta)
            if verbose:
                print(line, flush=True)

        pol.load_state_dict(best[1])
        os.makedirs(bc_dir, exist_ok=True)
        model_path = os.path.join(bc_dir, "model.zip")
        model.save(model_path)
        with open(os.path.join(bc_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)

        model_sha = sha256_file(model_path)
        demos_sha = demos_validation["actual_demos_sha256"]
        caps_list = lineage_mod._capabilities_from_manifest(validated["manifest_path"], expected_hash=validated["manifest_hash"], root=root) or []
        teacher_strategy = pcfg["demos"]["teacher"]["strategy"]
        teacher_desc = (
            f"joint_hybrid_bc(collision={cm}, strategy={teacher_strategy}, "
            f"aux_prim={aux_prim_coef}, smooth={label_smooth})"
        )
        bc_lin = lineage_mod.for_bc_run(
            bc_dir,
            pairs=int(n_total),
            validation_pairs=int(val.sum()),
            epochs=epochs,
            best_epoch=best[2],
            teacher=teacher_desc,
            planner_sim_steps_per_decision=demos_meta.get("planner_sim_steps_per_decision"),
            model_sha256=model_sha,
            root=root,
            action_space=n_actions,
            capabilities=caps_list,
        )
        if cm != "legacy":
            bc_lin["stages"][-1]["collision_mode"] = cm

        ghealth = gradient_health(model, {k: obs_np[k][va_idx] for k in keys}, mask_np[va_idx], n_primitive=N_PRIMITIVE)
        hybrid_meta = dict(validated["space_metadata"])
        hybrid_meta["manifest"] = validated["manifest_rel"]

        wall = round(time.perf_counter() - t0, 1)
        meta = dict(
            run_metadata(cfg),
            experiment_type="planner_behaviour_cloning",
            lineage=bc_lin,
            hybrid=hybrid_meta,
            behaviour_cloning={
                "schema": PIPELINE_SCHEMA,
                "collision_mode": cm,
                "total_pairs": int(n_total),
                "validation_pairs": int(val.sum()),
                "demos_path": _portable_path(npz_path, root=root),
                "demos_sha256": demos_sha,
                "demos_validation": demos_validation,
                "optimizer": "Adam",
                "lr": lr,
                "batch_size": batch,
                "vf_coef": vf_coef,
                "max_grad_norm": max_grad_norm,
                "gamma": float(bc_cfg["gamma"]),
                "aux_prim_coef": aux_prim_coef,
                "label_smooth": label_smooth,
                "epochs": epochs,
                "best_epoch": best[2],
                "best_val": hist[best[2] - 1],
                "history": hist,
                "gradient_health_val": ghealth,
                "wall_seconds": wall,
                "data_meta": {
                    "pairs": int(n_total),
                    "validation_pairs": int(val.sum()),
                    "teacher": teacher_desc,
                    "sim_steps_per_decision": demos_meta.get("planner_sim_steps_per_decision"),
                    "demos_sha256": demos_sha,
                },
            },
        )
        with open(os.path.join(bc_dir, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        _, _, reasons = lineage_mod.for_init_model(model_path, model_sha, root=root)
        if reasons:
            raise PipelineStageError("bc", f"BC model lineage verification failed: {reasons}")

        return {
            "dir": bc_dir,
            "model_path": model_path,
            "model_sha256": model_sha,
            "total_bc_samples": int(n_total),
            "validation_samples": int(val.sum()),
            "best_epoch": best[2],
            "best_val": hist[best[2] - 1],
            "gradient_health_val": ghealth,
            "wall_seconds": wall,
            "lineage_ok": True,
        }
    except PipelineStageError:
        raise
    except Exception as exc:
        raise PipelineStageError("bc", f"Joint behaviour cloning failed: {exc}") from exc


def train_hybrid_ppo(pcfg, bc_model_path, ppo_dir, *, root=None, verbose=True, live_hz=None):
    """Stage 3: Fine-tune the joint BC model with PPO, evaluate, and save via `skillforge.train.train`."""
    from skillforge.train import train as run_ppo_train

    try:
        ppo_cfg = build_env_config(pcfg, curriculum=False, for_ppo=True, init_model=bc_model_path, root=root)
        if verbose:
            t = ppo_cfg["train"]
            print(
                f"[ppo] starting Hybrid PPO: timesteps={t['total_timesteps']} n_envs={t['n_envs']} "
                f"seed={t['seed']} collision_mode={config_mod.collision_mode(ppo_cfg)} "
                f"init_model={t['init_model']}",
                flush=True,
            )
        summary = run_ppo_train(ppo_cfg, ppo_dir, live_hz=live_hz)
        model_path = os.path.join(ppo_dir, "model.zip")
        model_sha = sha256_file(model_path)
        return {
            "dir": ppo_dir,
            "model_path": model_path,
            "model_sha256": model_sha,
            "train_summary": summary,
        }
    except PipelineStageError:
        raise
    except Exception as exc:
        raise PipelineStageError("ppo", f"Hybrid PPO fine-tuning failed: {exc}") from exc


def run_pipeline(pcfg, out_dir, *, demos_dir=None, dry_run=False, root=None, verbose=True, live_hz=None):
    """Run the full BC -> PPO pipeline (or validate only when dry_run=True)."""
    t0 = time.perf_counter()
    started_at = time.time()
    out_abs = _resolve_path(out_dir, root=root)
    validated = validate_dependencies(pcfg, out_abs, demos_dir=demos_dir, root=root)

    if verbose:
        prio_desc = " > ".join(validated["priority_labels"]) + " > planner" if validated["priority_labels"] else "planner only"
        print(
            f"[validate] ok | collision_mode={validated['collision_mode']} | "
            f"capabilities={validated['n_capabilities']} (Discrete({validated['action_space_size']})) | "
            f"manifest={validated['manifest_rel']} ({validated['manifest_hash'][:12]})",
            flush=True,
        )
        print(
            f"[validate] teacher={prio_desc} | demos={pcfg['demos']['pairs']} | "
            f"bc_epochs={pcfg['bc']['epochs']} | ppo_steps={pcfg['ppo']['total_timesteps']} | out={out_abs}",
            flush=True,
        )

    if dry_run:
        return {"dry_run": True, "validated": {k: v for k, v in validated.items() if k != "manifest"}, "config": pcfg}

    os.makedirs(out_abs, exist_ok=True)
    with open(os.path.join(out_abs, "pipeline_config.json"), "w", encoding="utf-8") as f:
        json.dump(pcfg, f, indent=2)
    lifecycle_mod.write_state(out_abs, kind="hybrid_pipeline", status="running", stage="validation", stage_status="completed", detail="dependencies validated")
    _write_stage_status(out_abs, "validation", detail="dependencies validated", started_at=started_at)

    try:
        # Stage 1: Demonstrations
        st_demos = time.time()
        lifecycle_mod.write_state(out_abs, kind="hybrid_pipeline", status="running", stage="demos", detail="reusing dataset" if demos_dir else "collecting demonstrations")
        if demos_dir:
            d_dir = _resolve_path(demos_dir, root=root)
            d_meta = validated["reused_demos_meta"]
            d_val = validated["reused_demos_validation"]
            d_sha = d_val["actual_demos_sha256"]
            if verbose:
                status_tag = d_val["status"]
                if not d_val.get("fully_verified", True):
                    print(f"[demos] WARNING: reusing legacy dataset at {d_dir} (NOT fully verified; missing_metadata={d_val['missing_metadata']})", flush=True)
                else:
                    print(f"[demos] reusing verified dataset at {d_dir} (pairs={d_val['pairs']}, sha256={d_sha[:12]}, validation={status_tag})", flush=True)
            demos_reused = True
            _write_stage_status(out_abs, "demos", current=int(d_val["pairs"] or 0), total=int(d_val["pairs"] or 0),
                                unit="pairs", detail="reused dataset", started_at=started_at, stage_started_at=st_demos, eta_seconds=0.0)
        else:
            d_dir = os.path.join(out_abs, "demos")
            _write_stage_status(out_abs, "demos", current=0, total=int(pcfg["demos"]["pairs"]), unit="pairs",
                                detail="collecting demonstrations", started_at=started_at, stage_started_at=st_demos)
            d_dir, d_meta = collect_hybrid_demos(
                pcfg, validated, d_dir, root=root, verbose=verbose,
                on_progress=lambda cur, tot, det, eta: _write_stage_status(
                    out_abs, "demos", current=cur, total=tot, unit="pairs", detail=det,
                    started_at=started_at, stage_started_at=st_demos, eta_seconds=eta,
                ),
            )
            d_sha = d_meta["demos_sha256"]
            d_val = {"status": "compatible", "fully_verified": True, "actual_demos_sha256": d_sha, "sha256_verified": True, "pairs": int(d_meta["pairs"]), "missing_metadata": []}
            demos_reused = False
        lifecycle_mod.write_state(out_abs, kind="hybrid_pipeline", status="running", stage="demos", stage_status="completed")

        # Stage 2: Joint Behaviour Cloning
        st_bc = time.time()
        bc_dir = os.path.join(out_abs, "bc")
        lifecycle_mod.write_state(out_abs, kind="hybrid_pipeline", status="running", stage="bc", detail="training joint BC policy")
        _write_stage_status(out_abs, "bc", current=0, total=int(pcfg["bc"]["epochs"]), unit="epochs",
                            detail="training joint BC policy", started_at=started_at, stage_started_at=st_bc)
        bc_res = train_joint_bc(
            pcfg, validated, d_dir, d_meta, bc_dir, root=root, verbose=verbose,
            on_progress=lambda cur, tot, det, eta: _write_stage_status(
                out_abs, "bc", current=cur, total=tot, unit="epochs", detail=det,
                started_at=started_at, stage_started_at=st_bc, eta_seconds=eta,
            ),
        )
        lifecycle_mod.write_state(out_abs, kind="hybrid_pipeline", status="running", stage="bc", stage_status="completed")

        # Stage 3: Hybrid PPO fine-tuning + evaluation + saving
        st_ppo = time.time()
        ppo_dir = os.path.join(out_abs, "ppo")
        lifecycle_mod.write_state(out_abs, kind="hybrid_pipeline", status="running", stage="ppo", detail="starting Hybrid PPO")
        _write_stage_status(out_abs, "ppo", current=0, total=int(pcfg["ppo"]["total_timesteps"]), unit="steps",
                            detail="starting Hybrid PPO", started_at=started_at, stage_started_at=st_ppo)
        ppo_res = train_hybrid_ppo(pcfg, bc_res["model_path"], ppo_dir, root=root, verbose=verbose, live_hz=live_hz)
        lifecycle_mod.write_state(out_abs, kind="hybrid_pipeline", status="running", stage="ppo", stage_status="completed")
    except KeyboardInterrupt:
        lifecycle_mod.mark_terminal_if_running(out_abs, "cancelled", error="interrupted by user (KeyboardInterrupt)")
        raise
    except BaseException as exc:
        lifecycle_mod.mark_terminal_if_running(out_abs, "failed", error=str(exc))
        raise

    total_wall = round(time.perf_counter() - t0, 1)
    ppo_summary = ppo_res["train_summary"]
    final_lineage = ppo_summary.get("lineage") or lineage_mod.for_run(ppo_dir, root=root)

    summary = {
        "schema": PIPELINE_SCHEMA,
        "collision_mode": validated["collision_mode"],
        "objective": pcfg["pipeline"]["objective"],
        "action_space_size": validated["action_space_size"],
        "n_capabilities": validated["n_capabilities"],
        "manifest": validated["manifest_rel"],
        "manifest_hash": validated["manifest_hash"],
        "native_library_sha256": validated["native_library_sha256"],
        "teacher": {
            "strategy": pcfg["demos"]["teacher"]["strategy"],
            "priority_indices": validated["priority_indices"],
            "priority_labels": validated["priority_labels"],
        },
        "artifacts": {
            "out_dir": _portable_path(out_abs, root=root),
            "demos_dir": _portable_path(d_dir, root=root),
            "demos_reused": demos_reused,
            "demos_sha256": d_sha,
            "bc_dir": _portable_path(bc_dir, root=root),
            "bc_model": _portable_path(bc_res["model_path"], root=root),
            "bc_model_sha256": bc_res["model_sha256"],
            "ppo_dir": _portable_path(ppo_dir, root=root),
            "ppo_model": _portable_path(ppo_res["model_path"], root=root),
            "ppo_model_sha256": ppo_res["model_sha256"],
        },
        "stages": {
            "demos": {
                "pairs": int(d_meta.get("pairs", d_val["pairs"])),
                "validation_pairs": int(d_meta.get("validation_pairs", 0)),
                "reused": demos_reused,
                "validation": d_val,
                "wall_seconds": 0.0 if demos_reused else d_meta.get("wall_seconds", 0.0),
            },
            "bc": {
                "total_samples": bc_res["total_bc_samples"],
                "validation_samples": bc_res["validation_samples"],
                "best_epoch": bc_res["best_epoch"],
                "best_val": bc_res["best_val"],
                "gradient_health_val": bc_res["gradient_health_val"],
                "wall_seconds": bc_res["wall_seconds"],
            },
            "ppo": {
                "total_timesteps": ppo_summary["total_timesteps"],
                "wall_seconds": ppo_summary["wall_seconds"],
                "eval_seconds": ppo_summary["eval_seconds"],
                "final_eval": ppo_summary["final_eval"],
            },
        },
        "lineage": final_lineage,
        "total_wall_seconds": total_wall,
    }
    with open(os.path.join(out_abs, "pipeline_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    lifecycle_mod.write_state(out_abs, kind="hybrid_pipeline", status="completed", stage="completed")
    try:
        os.remove(os.path.join(out_abs, "pipeline_status.json"))
    except OSError:
        pass

    if verbose:
        bc_samples = (final_lineage.get("behaviour_cloning") or {}).get("total_samples")
        print(
            f"[pipeline] complete in {format_duration(total_wall)} | "
            f"BC samples={bc_samples} | PPO steps={final_lineage.get('cumulative_ppo_steps')} | "
            f"lineage={final_lineage.get('status')} | final model={summary['artifacts']['ppo_model']}",
            flush=True,
        )
    return summary


def default_run_name(pcfg):
    cm = pcfg["pipeline"]["collision_mode"]
    pairs = int(pcfg["demos"]["pairs"])
    steps = int(pcfg["ppo"]["total_timesteps"])
    p_tag = f"{pairs / 1e3:g}k" if pairs >= 1000 else str(pairs)
    s_tag = f"{steps / 1e6:g}M" if steps >= 1_000_000 else (f"{steps / 1e3:g}k" if steps >= 1000 else str(steps))
    return f"hybrid_bc_ppo_{cm}_{p_tag}_{s_tag}_s{int(pcfg['ppo']['seed'])}"


def arg_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", help=f"TOML pipeline config (default {os.path.relpath(DEFAULT_CONFIG_PATH, ROOT)})")
    p.add_argument("--name", help="Run name under runs/<name>/")
    p.add_argument("--out-dir", help="Explicit output directory (overrides --name)")
    p.add_argument("--demos-dir", help="Reuse an existing demonstrations directory (demos.npz + meta.json) instead of collecting")
    p.add_argument("--dry-run", action="store_true", help="Validate dependencies and configuration without running training")
    p.add_argument("--live", action="store_true", help="Write ppo/live.json for the Lab Runs live view during PPO training")
    p.add_argument("--torch-threads", type=int, help="Limit PyTorch CPU threads")

    # Pipeline / environment overrides
    p.add_argument("--collision-mode", choices=config_mod.COLLISION_MODES, help="Engine collision mode (strict | legacy)")
    p.add_argument("--objective", choices=config_mod.OBJECTIVES, help="Reward objective preset")
    p.add_argument("--manifest", help="Path to frozen capability manifest JSON")
    p.add_argument("--library", help="Path to capability library directory (default: parent of manifest)")
    p.add_argument("--allow-non-production", dest="allow_non_production", action="store_true", default=None)
    p.add_argument("--no-allow-non-production", dest="allow_non_production", action="store_false")
    p.add_argument("--allow-experimental", dest="allow_experimental", action="store_true", default=None)
    p.add_argument("--no-allow-experimental", dest="allow_experimental", action="store_false")

    # Demo collection & teacher overrides
    p.add_argument("--demo-pairs", type=int, help="Demonstration pairs to collect")
    p.add_argument("--demo-segment", type=int, help="Max decisions per demonstration trajectory")
    p.add_argument("--demo-explore", type=float, help="Exploration probability during demo collection")
    p.add_argument("--demo-fresh-share", type=float, help="Share of fresh level-1 demo trajectories")
    p.add_argument("--demo-seed", type=int, help="RNG seed for demonstration collection")
    p.add_argument("--teacher-strategy", choices=("priority", "planner"), help="Teacher labeling strategy")
    p.add_argument(
        "--teacher-priority",
        help="Comma-separated capability priority order (action indices, skill_id@vN, skill_id, or name; or 'manifest_order' / 'reverse_manifest_order')",
    )
    p.add_argument("--planner-depth", type=int, help="Planner search depth")
    p.add_argument("--planner-horizon", type=int, help="Planner lookahead horizon")

    # BC overrides
    p.add_argument("--bc-epochs", type=int, help="Joint BC training epochs")
    p.add_argument("--bc-batch-size", type=int, help="Joint BC mini-batch size")
    p.add_argument("--bc-lr", type=float, help="Joint BC Adam learning rate")
    p.add_argument("--bc-aux-prim-coef", type=float, help="Auxiliary 5-way primitive CE loss weight")
    p.add_argument("--bc-label-smooth", type=float, help="Joint masked CE label smoothing epsilon")
    p.add_argument("--bc-seed", type=int, help="Joint BC RNG seed")

    # PPO overrides
    p.add_argument("--ppo-timesteps", type=int, help="PPO fine-tuning environment timesteps")
    p.add_argument("--ppo-n-envs", type=int, help="Number of parallel PPO environments")
    p.add_argument("--ppo-seed", type=int, help="PPO fine-tuning RNG seed")
    p.add_argument("--ppo-lr", type=float, help="PPO learning rate")
    p.add_argument("--ppo-eval-episodes", type=int, help="Cap evaluation episodes per suite (useful for smoke tests)")

    # Convenience seed override (sets demo/bc/ppo seeds unless individually overridden)
    p.add_argument("--seed", type=int, help="Set demos.seed, bc.seed, and ppo.seed unless individually overridden")
    p.add_argument("--set", dest="sets", action="append", default=[], metavar="SECTION.KEY=VALUE",
                   help="Override any pipeline config value (repeatable)")
    return p


def apply_cli_args(pcfg, args):
    """Apply parsed CLI arguments onto a loaded pipeline config dict (returns a new dict)."""
    cfg = copy.deepcopy(pcfg)
    if args.collision_mode is not None:
        cfg["pipeline"]["collision_mode"] = args.collision_mode
    if args.objective is not None:
        cfg["pipeline"]["objective"] = args.objective

    manifest_overridden = args.manifest is not None
    if manifest_overridden:
        cfg["hybrid"]["manifest"] = args.manifest
        if args.library is None:
            cfg["hybrid"]["library"] = ""
        if args.allow_experimental is None:
            cfg["hybrid"]["allow_experimental"] = "auto"
        if args.teacher_priority is None:
            cfg["demos"]["teacher"]["priority"] = []
    if args.library is not None:
        cfg["hybrid"]["library"] = args.library
    if args.allow_non_production is not None:
        cfg["hybrid"]["allow_non_production"] = args.allow_non_production
    if args.allow_experimental is not None:
        cfg["hybrid"]["allow_experimental"] = args.allow_experimental

    if args.seed is not None:
        cfg["demos"]["seed"] = int(args.seed)
        cfg["bc"]["seed"] = int(args.seed)
        cfg["ppo"]["seed"] = int(args.seed)

    if args.demo_pairs is not None:
        cfg["demos"]["pairs"] = int(args.demo_pairs)
    if args.demo_segment is not None:
        cfg["demos"]["segment"] = int(args.demo_segment)
    if args.demo_explore is not None:
        cfg["demos"]["explore"] = float(args.demo_explore)
    if args.demo_fresh_share is not None:
        cfg["demos"]["fresh_share"] = float(args.demo_fresh_share)
    if args.demo_seed is not None:
        cfg["demos"]["seed"] = int(args.demo_seed)
    if args.teacher_strategy is not None:
        cfg["demos"]["teacher"]["strategy"] = args.teacher_strategy
    if args.teacher_priority is not None:
        tok = args.teacher_priority.strip()
        if tok in ("manifest_order", "reverse_manifest_order"):
            cfg["demos"]["teacher"]["priority"] = tok
        else:
            cfg["demos"]["teacher"]["priority"] = [s.strip() for s in tok.split(",") if s.strip()]
    if args.planner_depth is not None:
        cfg["demos"]["planner"]["depth"] = int(args.planner_depth)
    if args.planner_horizon is not None:
        cfg["demos"]["planner"]["horizon"] = int(args.planner_horizon)

    if args.bc_epochs is not None:
        cfg["bc"]["epochs"] = int(args.bc_epochs)
    if args.bc_batch_size is not None:
        cfg["bc"]["batch_size"] = int(args.bc_batch_size)
    if args.bc_lr is not None:
        cfg["bc"]["lr"] = float(args.bc_lr)
    if args.bc_aux_prim_coef is not None:
        cfg["bc"]["aux_prim_coef"] = float(args.bc_aux_prim_coef)
    if args.bc_label_smooth is not None:
        cfg["bc"]["label_smooth"] = float(args.bc_label_smooth)
    if args.bc_seed is not None:
        cfg["bc"]["seed"] = int(args.bc_seed)

    if args.ppo_timesteps is not None:
        cfg["ppo"]["total_timesteps"] = int(args.ppo_timesteps)
    if args.ppo_n_envs is not None:
        cfg["ppo"]["n_envs"] = int(args.ppo_n_envs)
    if args.ppo_seed is not None:
        cfg["ppo"]["seed"] = int(args.ppo_seed)
    if args.ppo_lr is not None:
        cfg["ppo"]["learning_rate"] = float(args.ppo_lr)
    if args.ppo_eval_episodes is not None:
        cfg["ppo"]["eval_episodes"] = int(args.ppo_eval_episodes)

    return cfg


def main(argv=None):
    parser = arg_parser()
    args = parser.parse_args(argv)
    if args.torch_threads is not None:
        import torch
        torch.set_num_threads(int(args.torch_threads))
    try:
        pcfg = load_pipeline_config(args.config, sets=args.sets)
        pcfg = apply_cli_args(pcfg, args)
        out_dir = args.out_dir or os.path.join(ROOT, "runs", args.name or default_run_name(pcfg))
        run_pipeline(pcfg, out_dir, demos_dir=args.demos_dir, dry_run=args.dry_run, verbose=True, live_hz=2.0 if args.live else None)
        return 0
    except PipelineStageError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
