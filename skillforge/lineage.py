"""Cumulative training lineage and provenance tracking across SkillForge (schema skillforge-lineage/1).

Distinguishes strictly between:
  - current_ppo_steps       PPO environment steps trained in THIS run (or up to a specific checkpoint)
  - inherited_ppo_steps     verified PPO environment steps inherited from ancestor PPO stages up to the exact source checkpoints
  - cumulative_ppo_steps    current_ppo_steps + inherited_ppo_steps (None whenever any ancestor's PPO steps are unknown/unverified)
  - behaviour_cloning       supervised BC stages and sample counts (NEVER added to PPO environment steps)
  - predictive_simulation   inference-time simulator lookahead steps (NEVER added to PPO environment steps)
  - capabilities            frozen capability identities, action indices, origins, tiers, and source hashes
  - stages                  ordered ancestry from root (scratch PPO or BC) through action-space expansions and PPO fine-tunes

Verification policy: never guess. When an init_model file is missing, its SHA-256 mismatches, an ancestor lacks
verifiable step counts, or a warmstart artifact cannot be traced, `status` is marked "partial" or "unknown",
`inherited_ppo_steps` and `cumulative_ppo_steps` are set to None, and `unknown_reasons` records why.

Standard library plus skillforge.config only (no torch), so training, evaluation, replay and the Lab UI can all share it."""
import hashlib
import json
import os
import re

from skillforge import config as config_mod
from skillforge import normalization as norm_mod

SCHEMA = "skillforge-lineage/1"
CHECKPOINT_FILE_RE = re.compile(r"^model_(\d+)_steps\.zip$")
DISCRETE_RE = re.compile(r"^Discrete\((\d+)\)$")

_SHA_CACHE = {}


def _sha256(path):
    """Cached SHA-256 of a file, keyed by (abspath, mtime_ns, size)."""
    if not path or not os.path.isfile(path):
        return None
    ap = os.path.abspath(path)
    try:
        st = os.stat(ap)
    except OSError:
        return None
    key = (ap, st.st_mtime_ns, st.st_size)
    hit = _SHA_CACHE.get(key)
    if hit is not None:
        return hit
    h = hashlib.sha256()
    with open(ap, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    digest = h.hexdigest()
    if len(_SHA_CACHE) > 512:
        _SHA_CACHE.clear()
    _SHA_CACHE[key] = digest
    return digest


def _read_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            v = json.load(f)
        return v if isinstance(v, dict) else None
    except (OSError, ValueError):
        return None


def _rel(path, root=None):
    if not path:
        return None
    base = os.path.abspath(root or config_mod.ROOT)
    ap = os.path.abspath(path)
    try:
        if os.path.commonpath([ap, base]) == base:
            return os.path.relpath(ap, base).replace(os.sep, "/")
    except ValueError:
        pass
    return ap.replace(os.sep, "/")


def _resolve_path(path, root=None):
    if not path:
        return None
    if os.path.isabs(path):
        return os.path.abspath(path)
    base = os.path.abspath(root or config_mod.ROOT)
    cand = os.path.abspath(os.path.join(base, path))
    if os.path.exists(cand):
        return cand
    from skillforge.skills.library import bundled_location
    return bundled_location(path, base) or os.path.abspath(path)      # a runs/ path that is not here: its bundled copy under capabilities/


def _parse_discrete(val):
    if isinstance(val, int) and not isinstance(val, bool):
        return val
    if isinstance(val, str):
        m = DISCRETE_RE.match(val.strip())
        if m:
            return int(m.group(1))
    return None


def _checkpoint_artifact_identity(run_dir, checkpoint=None, *, root=None):
    """Exact artifact identity (model_file, model_sha256, normalization) for `final` or an intermediate checkpoint.
    Never falls back to `model.zip` when an intermediate checkpoint does not exist on disk."""
    model_path = (
        os.path.join(run_dir, "model.zip") if checkpoint is None
        else os.path.join(run_dir, "checkpoints", f"model_{int(checkpoint)}_steps.zip")
    )
    exists = os.path.isfile(model_path)
    return {
        "model_file": _rel(model_path, root=root) if exists else None,
        "model_sha256": _sha256(model_path) if exists else None,
        "normalization": norm_mod.artifact_ref(model_path, root=root) if exists else None,
    }


def _checkpoint_from_model_path(path):
    """Infer checkpoint timestep from .../checkpoints/model_<N>_steps.zip, or 'final' for .../model.zip."""
    if not path:
        return None, None
    norm = os.path.abspath(path)
    base = os.path.basename(norm)
    parent = os.path.dirname(norm)
    if base == "model.zip":
        return parent, None
    m = CHECKPOINT_FILE_RE.match(base)
    if m and os.path.basename(parent) == "checkpoints":
        return os.path.dirname(parent), int(m.group(1))
    return parent, None


def _capabilities_from_manifest(manifest_path, expected_hash=None, root=None):
    """Read verified capability rows from a manifest file, returning None if missing or hash mismatches."""
    mp = _resolve_path(manifest_path, root=root)
    if not mp or not os.path.isfile(mp):
        return None
    man = _read_json(mp)
    if not isinstance(man, dict) or not isinstance(man.get("skills"), list):
        return None
    if expected_hash and man.get("manifest_hash") != expected_hash:
        return None
    out = []
    for i, r in enumerate(man["skills"]):
        if not isinstance(r, dict):
            continue
        out.append({
            "action_index": int(r.get("action_index", 5 + i)),
            "skill_id": r.get("skill_id"),
            "version": r.get("version"),
            "name": r.get("name"),
            "origin": r.get("origin") or "unknown",
            "tier": r.get("tier") or man.get("tier") or "unknown",
            "sha256": r.get("sha256"),
            **({"ref": r["ref"]} if r.get("ref") else {}),
            **({"acceptance_mode": r["acceptance_mode"]} if r.get("acceptance_mode") else {}),
        })
    return out


def extract_capabilities(cfg=None, meta=None, root=None):
    """Normalized capability list [{action_index, skill_id, version, name, origin, tier, sha256, ...}] for a run."""
    cfg = cfg if isinstance(cfg, dict) else {}
    meta = meta if isinstance(meta, dict) else {}
    hy_cfg = cfg.get("hybrid") if isinstance(cfg.get("hybrid"), dict) else {}
    hy_meta = meta.get("hybrid") if isinstance(meta.get("hybrid"), dict) else {}
    if not config_mod.is_hybrid(cfg, meta):
        return []
    m_path = hy_cfg.get("manifest")
    m_hash = hy_meta.get("manifest_hash")
    from_man = _capabilities_from_manifest(m_path, expected_hash=m_hash, root=root) if m_path else None
    by_key = {(c.get("skill_id"), c.get("version"), c.get("sha256")): c for c in (from_man or [])}
    raw_skills = hy_meta.get("skills")
    if isinstance(raw_skills, list) and raw_skills:
        out = []
        for i, s in enumerate(raw_skills):
            if not isinstance(s, dict):
                continue
            man_row = by_key.get((s.get("skill_id"), s.get("version"), s.get("sha256"))) or {}
            entry = {
                "action_index": int(s.get("action_index", man_row.get("action_index", 5 + i))),
                "skill_id": s.get("skill_id"),
                "version": s.get("version"),
                "name": s.get("name") or man_row.get("name"),
                "origin": s.get("origin") or man_row.get("origin") or "unknown",
                "tier": s.get("tier") or man_row.get("tier") or hy_meta.get("tier") or "unknown",
                "sha256": s.get("sha256"),
            }
            ref = s.get("ref") or man_row.get("ref")
            if ref:
                entry["ref"] = ref
            acc = s.get("acceptance_mode") or man_row.get("acceptance_mode")
            if acc:
                entry["acceptance_mode"] = acc
            out.append(entry)
        return out
    return from_man or []


def _predictive_sim_summary(run_dir, cfg, meta):
    """Inference-time predictive simulation metadata, kept strictly separate from PPO environment steps."""
    hy_meta = (meta or {}).get("hybrid") if isinstance((meta or {}).get("hybrid"), dict) else {}
    uses_pred = bool(hy_meta.get("predictive"))
    tele = _read_json(os.path.join(run_dir, "hybrid_telemetry.json")) if run_dir else None
    mean_interp = tele.get("mean_interpreter_steps") if isinstance(tele, dict) else None
    if not uses_pred and mean_interp is None:
        return None
    return {
        "note": "Predictive simulator steps are inference-time lookahead steps, never counted as PPO environment steps.",
        "uses_predictive_capabilities": uses_pred,
        "current_run_mean_interpreter_steps": round(float(mean_interp), 1) if isinstance(mean_interp, (int, float)) else None,
    }


def _trace_init_artifact(init_path, expected_sha, root, visited, unknown_reasons):
    """Recursively trace an `init_model` file back to root stages.
    Returns `(stages_oldest_first, parent_summary, status_ok)`."""
    resolved = _resolve_path(init_path, root=root)
    rel_init = _rel(resolved, root=root) if resolved else str(init_path)
    if not resolved or not os.path.isfile(resolved):
        unknown_reasons.append(f"init_model file not found: {init_path}")
        return (
            [{"kind": "unknown", "artifact": rel_init, "ppo_steps": None, "verified": False,
              "reason": f"init_model file not found: {init_path}"}],
            {"init_model_path": str(init_path).replace("\\", "/"), "init_model_sha256": expected_sha,
             "init_model_verified": False, "source_run": None, "source_checkpoint": None},
            False,
        )

    actual_sha = _sha256(resolved)
    sha_ok = (expected_sha is None) or (actual_sha == expected_sha)
    if not sha_ok:
        unknown_reasons.append(
            f"init_model sha256 mismatch at {rel_init}: recorded {str(expected_sha)[:12]}, on disk {str(actual_sha)[:12]}"
        )
        return (
            [{"kind": "unknown", "artifact": rel_init, "model_sha256": actual_sha, "expected_sha256": expected_sha,
              "ppo_steps": None, "verified": False, "reason": "init_model sha256 mismatch"}],
            {"init_model_path": rel_init, "init_model_sha256": expected_sha,
             "init_model_verified": False, "source_run": None, "source_checkpoint": None},
            False,
        )

    art_dir, inferred_ckpt = _checkpoint_from_model_path(resolved)
    canon = os.path.normcase(os.path.abspath(art_dir))
    if canon in visited:
        unknown_reasons.append(f"lineage cycle detected at {rel_init}")
        return (
            [{"kind": "unknown", "artifact": rel_init, "ppo_steps": None, "verified": False, "reason": "lineage cycle"}],
            {"init_model_path": rel_init, "init_model_sha256": actual_sha, "init_model_verified": False,
             "source_run": None, "source_checkpoint": None},
            False,
        )
    visited = visited | {canon}

    ws = _read_json(os.path.join(art_dir, "warmstart.json"))
    if ws is not None:
        return _trace_warmstart(art_dir, resolved, actual_sha, ws, root, visited, unknown_reasons)

    meta = _read_json(os.path.join(art_dir, "meta.json"))
    if meta is not None:
        stages, ok, leaf_info = _trace_run_dir(
            art_dir, checkpoint=inferred_ckpt, expected_model_sha=actual_sha,
            root=root, visited=visited, unknown_reasons=unknown_reasons,
        )
        parent = {
            "init_model_path": rel_init,
            "init_model_sha256": actual_sha,
            "init_model_verified": bool(ok),
            "source_run": _rel(art_dir, root=root),
            "source_checkpoint": "final" if inferred_ckpt is None else int(inferred_ckpt),
            "source_checkpoint_steps": leaf_info.get("ppo_steps"),
            "source_model_file": rel_init,
            "source_model_sha256": actual_sha,
        }
        return stages, parent, ok

    unknown_reasons.append(f"no meta.json or warmstart.json found for init_model {rel_init}")
    return (
        [{"kind": "unknown", "artifact": rel_init, "model_sha256": actual_sha, "ppo_steps": None,
          "verified": False, "reason": "no meta.json or warmstart.json in init_model directory"}],
        {"init_model_path": rel_init, "init_model_sha256": actual_sha, "init_model_verified": False,
         "source_run": None, "source_checkpoint": None},
        False,
    )


def _trace_warmstart(ws_dir, model_file, actual_sha, ws, root, visited, unknown_reasons):
    rel_dir = _rel(ws_dir, root=root)
    rel_model = _rel(model_file, root=root)
    ws_sha = ws.get("model_sha256")
    if ws_sha and ws_sha != actual_sha:
        unknown_reasons.append(f"warmstart.json model_sha256 mismatch in {rel_dir}")
        return (
            [{"kind": "unknown", "artifact": rel_dir, "model_sha256": actual_sha, "ppo_steps": None,
              "verified": False, "reason": "warmstart.json model_sha256 mismatch"}],
            {"init_model_path": rel_model, "init_model_sha256": actual_sha, "init_model_verified": False,
             "via_artifact": rel_dir, "source_run": ws.get("source_run"), "source_checkpoint": ws.get("source_checkpoint")},
            False,
        )

    src_run = ws.get("source_run")
    src_ckpt = ws.get("source_checkpoint")
    src_model_sha = ws.get("source_model_sha256")
    src_dir = _resolve_path(src_run, root=root) if src_run else None

    if not src_dir or not os.path.isdir(src_dir):
        unknown_reasons.append(f"warmstart source_run not found: {src_run} (referenced by {rel_dir})")
        upstream, ok, leaf_info = (
            [{"kind": "unknown", "run": src_run, "checkpoint": "final" if src_ckpt is None else src_ckpt,
              "ppo_steps": None, "verified": False, "reason": f"source_run not found: {src_run}"}],
            False,
            {"ppo_steps": None},
        )
        src_model_rel = None
    else:
        src_model_path = (
            os.path.join(src_dir, "model.zip") if src_ckpt is None
            else os.path.join(src_dir, "checkpoints", f"model_{int(src_ckpt)}_steps.zip")
        )
        src_model_rel = _rel(src_model_path, root=root) if os.path.isfile(src_model_path) else None
        disk_src_sha = _sha256(src_model_path) if os.path.isfile(src_model_path) else None
        if src_model_sha and disk_src_sha and src_model_sha != disk_src_sha:
            unknown_reasons.append(f"source model sha256 mismatch for {src_model_rel} referenced by {rel_dir}")
            upstream, ok, leaf_info = (
                [{"kind": "unknown", "run": _rel(src_dir, root=root), "ppo_steps": None,
                  "verified": False, "reason": "source_model_sha256 mismatch"}],
                False,
                {"ppo_steps": None},
            )
        else:
            upstream, ok, leaf_info = _trace_run_dir(
                src_dir, checkpoint=src_ckpt, expected_model_sha=src_model_sha or disk_src_sha,
                root=root, visited=visited, unknown_reasons=unknown_reasons,
            )

    # Determine action-space transition & optional BC calibration stage
    to_actions = _parse_discrete(ws.get("new_action_space")) or _parse_discrete(ws.get("action_space_size"))
    from_actions = _parse_discrete(ws.get("source_action_space"))
    if from_actions is None and upstream:
        from_actions = upstream[-1].get("action_space")
    if to_actions is None and isinstance(ws.get("capabilities"), int):
        to_actions = 5 + int(ws["capabilities"])

    method = ws.get("method")
    bc_states = ws.get("bc_states")
    is_bc_expand = bool(bc_states) or (isinstance(method, str) and "bc" in method.lower())
    manifest_ref = ws.get("target_manifest") or ws.get("manifest")
    manifest_hash = ws.get("target_manifest_hash") or ws.get("manifest_hash")
    caps = _capabilities_from_manifest(manifest_ref, expected_hash=manifest_hash, root=root) if manifest_ref else None

    stage = {
        "kind": "action_expansion_bc" if is_bc_expand else "action_expansion",
        "artifact": rel_dir,
        "model_file": rel_model,
        "model_sha256": actual_sha,
        "verified": bool(ok),
        "ppo_steps": 0,
        "from_actions": from_actions,
        "to_actions": to_actions,
        "action_space": to_actions,
        "method": method or ("bias_init" if ws.get("bias") is not None else "init_prob"),
    }
    if ws.get("init_prob") is not None:
        stage["init_prob"] = ws["init_prob"]
    if ws.get("bias") is not None:
        stage["bias"] = ws["bias"]
    if ws.get("target_prob") is not None:
        stage["target_prob"] = ws["target_prob"]
    if is_bc_expand:
        stage["bc_samples"] = int(bc_states) if isinstance(bc_states, int) else None
        if ws.get("bc_seed") is not None:
            stage["bc_seed"] = ws["bc_seed"]
    if caps is not None:
        stage["capabilities"] = caps
        if from_actions is not None and to_actions is not None and to_actions > from_actions:
            stage["added_capabilities"] = [c for c in caps if c["action_index"] >= from_actions]

    parent = {
        "init_model_path": rel_model,
        "init_model_sha256": actual_sha,
        "init_model_verified": bool(ok),
        "via_artifact": rel_dir,
        "source_run": _rel(src_dir, root=root) if src_dir else src_run,
        "source_checkpoint": "final" if src_ckpt is None else int(src_ckpt),
        "source_checkpoint_steps": leaf_info.get("ppo_steps"),
        "source_model_file": src_model_rel,
        "source_model_sha256": src_model_sha or (leaf_info.get("model_sha256")),
    }
    return upstream + [stage], parent, ok


def bc_action_space(meta):
    """Policy action count of a behaviour-cloning run: the hybrid action space it recorded (meta.hybrid.action_space_size, e.g. 8 for a joint
    hybrid BC over a 3-capability manifest), else its own lineage stage, else 5 (primitive planner BC, every run without hybrid metadata)."""
    meta = meta if isinstance(meta, dict) else {}
    n = _parse_discrete((meta.get("hybrid") or {}).get("action_space_size")) if isinstance(meta.get("hybrid"), dict) else None
    if n is None and isinstance(meta.get("lineage"), dict):
        own = [s for s in meta["lineage"].get("stages") or [] if isinstance(s, dict) and s.get("kind") == "behaviour_cloning"]
        n = _parse_discrete(own[-1].get("action_space")) if own else None
    return n if isinstance(n, int) and n >= 5 else 5


def _trace_run_dir(run_dir, *, checkpoint=None, expected_model_sha=None, root=None, visited=frozenset(), unknown_reasons=None):
    """Trace a training or BC run directory (oldest stages first, ending with this run's stage)."""
    unknown_reasons = unknown_reasons if unknown_reasons is not None else []
    ap = os.path.abspath(run_dir)
    rel_run = _rel(ap, root=root)
    canon = os.path.normcase(ap)
    visited = visited | {canon}

    meta = _read_json(os.path.join(ap, "meta.json")) or {}
    cfg = _read_json(os.path.join(ap, "config.json")) or {}
    summary = _read_json(os.path.join(ap, "train_summary.json"))

    model_file = (
        os.path.join(ap, "model.zip") if checkpoint is None
        else os.path.join(ap, "checkpoints", f"model_{int(checkpoint)}_steps.zip")
    )
    model_sha = _sha256(model_file) if os.path.isfile(model_file) else None
    model_ok = (expected_model_sha is None) or (model_sha is None) or (model_sha == expected_model_sha)
    if not model_ok:
        unknown_reasons.append(f"model sha256 mismatch at {_rel(model_file, root=root)}")

    # Check if this directory is a Behaviour Cloning root/stage (not PPO!)
    exp_type = meta.get("experiment_type")
    is_bc_run = (exp_type == "planner_behaviour_cloning") or (isinstance(meta.get("behaviour_cloning"), dict) and summary is None)
    if is_bc_run:
        bc = meta.get("behaviour_cloning") if isinstance(meta.get("behaviour_cloning"), dict) else {}
        dm = bc.get("data_meta") if isinstance(bc.get("data_meta"), dict) else {}
        planner = dm.get("planner") if isinstance(dm.get("planner"), dict) else {}
        bc_actions = bc_action_space(meta)
        stage = {
            "kind": "behaviour_cloning",
            "run": rel_run,
            "checkpoint": "final" if checkpoint is None else int(checkpoint),
            "model_file": _rel(model_file, root=root) if os.path.isfile(model_file) else None,
            "model_sha256": model_sha,
            "verified": bool(model_ok),
            "ppo_steps": 0,
            "action_space": bc_actions,
            "bc_samples": int(dm["pairs"]) if isinstance(dm.get("pairs"), int) else None,
            "validation_samples": int(dm["validation_pairs"]) if isinstance(dm.get("validation_pairs"), int) else None,
            "epochs": bc.get("epochs"),
            "best_epoch": bc.get("best_epoch"),
            "teacher": dm.get("teacher") or (f"planner(depth={planner.get('depth')}, horizon={planner.get('horizon')})" if planner else None),
            "planner_sim_steps_per_decision": dm.get("sim_steps_per_decision"),
            "capabilities": extract_capabilities(cfg, meta, root=root) if bc_actions > 5 else [],
        }
        return [stage], bool(model_ok), stage

    # Otherwise this is a PPO run (standard_ppo or hybrid_ppo)
    init_meta = meta.get("init_model") if isinstance(meta.get("init_model"), dict) else None
    init_path = (init_meta or {}).get("path") or ((cfg.get("train") or {}).get("init_model"))
    init_sha = (init_meta or {}).get("sha256")

    upstream, up_ok = [], True
    if init_path:
        upstream, _, up_ok = _trace_init_artifact(init_path, init_sha, root, visited, unknown_reasons)

    # Exact PPO steps for this run at `checkpoint`
    if checkpoint is not None:
        ppo_steps = int(checkpoint)
    elif summary and isinstance(summary.get("total_timesteps"), int):
        ppo_steps = int(summary["total_timesteps"])
    else:
        ppo_steps = None
        unknown_reasons.append(f"PPO step count unavailable for {rel_run} (train_summary.json missing)")

    caps = extract_capabilities(cfg, meta, root=root)
    hy_meta = meta.get("hybrid") if isinstance(meta.get("hybrid"), dict) else {}
    action_space = hy_meta.get("action_space_size") or (5 + len(caps) if caps else 5)
    cm = config_mod.collision_mode(cfg)
    norm_ref = norm_mod.artifact_ref(model_file, root=root) if os.path.isfile(model_file) else None
    stage = {
        "kind": "ppo",
        "experiment_type": exp_type or ("hybrid_ppo" if caps else "standard_ppo"),
        "run": rel_run,
        "checkpoint": "final" if checkpoint is None else int(checkpoint),
        "model_file": _rel(model_file, root=root) if os.path.isfile(model_file) else None,
        "model_sha256": model_sha,
        **({"normalization": norm_ref} if norm_ref is not None else {}),
        "verified": bool(model_ok and ppo_steps is not None),
        "ppo_steps": ppo_steps,
        "objective": (cfg.get("reward") or {}).get("objective") or meta.get("objective"),
        "seed": (cfg.get("train") or {}).get("seed") if cfg else meta.get("seed"),
        "action_space": int(action_space),
        "capabilities": caps,
        **({"collision_mode": cm} if cm != "legacy" else {}),
    }
    return upstream + [stage], bool(up_ok and model_ok and ppo_steps is not None), stage


def _bc_summary(stages):
    details = []
    total = 0
    all_known = True
    for idx, st in enumerate(stages):
        if st.get("kind") in ("behaviour_cloning", "action_expansion_bc"):
            samples = st.get("bc_samples")
            if isinstance(samples, int):
                total += samples
            else:
                all_known = False
            item = {
                "stage_index": idx,
                "kind": st["kind"],
                "samples": samples,
            }
            for k in ("run", "artifact", "validation_samples", "teacher", "method", "target_prob", "planner_sim_steps_per_decision"):
                if st.get(k) is not None:
                    item[k] = st[k]
            details.append(item)
    return {
        "stages": len(details),
        "total_samples": total if (details and all_known) else (0 if not details else None),
        "note": "Supervised behaviour-cloning samples are tracked separately and never added to PPO environment steps.",
        "details": details,
    }


def _finalize_lineage(upstream_stages, current_stage, parent, unknown_reasons, *, reconstructed, run_dir=None, cfg=None, meta=None):
    all_stages = list(upstream_stages) + ([current_stage] if current_stage is not None else [])
    # Sum inherited PPO steps strictly from verified upstream stages (never guess if any upstream stage is unknown/missing)
    upstream_unknown = any(st.get("kind") == "unknown" or st.get("ppo_steps") is None or not st.get("verified", True) for st in upstream_stages)
    if upstream_unknown or (parent is not None and not parent.get("init_model_verified", False)):
        inherited = None
    else:
        inherited = int(sum(int(st["ppo_steps"]) for st in upstream_stages))

    cur_steps = current_stage.get("ppo_steps") if current_stage is not None else 0
    cumulative = (inherited + cur_steps) if (inherited is not None and isinstance(cur_steps, int)) else None

    if not unknown_reasons and inherited is not None:
        status = "complete"
    elif parent is not None and not parent.get("init_model_verified", False) and not any(
        st.get("kind") != "unknown" for st in upstream_stages
    ):
        status = "unknown"
    else:
        status = "partial"

    caps = (current_stage or {}).get("capabilities") or extract_capabilities(cfg, meta)
    out = {
        "schema": SCHEMA,
        "status": status,
        "reconstructed": bool(reconstructed),
        "current_ppo_steps": cur_steps,
        "inherited_ppo_steps": inherited,
        "cumulative_ppo_steps": cumulative,
        "parent": parent,
        "behaviour_cloning": _bc_summary(all_stages),
        "predictive_simulation": _predictive_sim_summary(run_dir, cfg, meta),
        "capabilities": caps,
        "stages": all_stages,
        "unknown_reasons": list(dict.fromkeys(unknown_reasons)),
    }
    return out


def for_init_model(init_model_path, init_model_sha256=None, *, root=None):
    """Resolve upstream lineage from an `init_model` path (used at training start and warm-start creation)."""
    reasons = []
    if not init_model_path:
        return [], None, reasons
    stages, parent, _ = _trace_init_artifact(init_model_path, init_model_sha256, root, frozenset(), reasons)
    return stages, parent, reasons


def for_warmstart(source_run, source_checkpoint=None, *, out_dir=None, model_sha256=None,
                  from_actions=None, to_actions=None, method=None, init_prob=None, bias=None,
                  target_prob=None, bc_samples=None, bc_seed=None, target_manifest=None, root=None):
    """Build a complete lineage record to embed in a warmstart artifact's `warmstart.json`."""
    reasons = []
    src_dir = _resolve_path(source_run, root=root)
    if not src_dir or not os.path.isdir(src_dir):
        reasons.append(f"warmstart source_run not found: {source_run}")
        upstream, parent, ok = [], {
            "init_model_path": None, "init_model_sha256": None, "init_model_verified": False,
            "source_run": source_run, "source_checkpoint": "final" if source_checkpoint is None else int(source_checkpoint),
        }, False
    else:
        src_model = (
            os.path.join(src_dir, "model.zip") if source_checkpoint is None
            else os.path.join(src_dir, "checkpoints", f"model_{int(source_checkpoint)}_steps.zip")
        )
        src_sha = _sha256(src_model) if os.path.isfile(src_model) else None
        upstream, ok, leaf = _trace_run_dir(
            src_dir, checkpoint=source_checkpoint, expected_model_sha=src_sha,
            root=root, visited=frozenset(), unknown_reasons=reasons,
        )
        parent = {
            "init_model_path": _rel(src_model, root=root) if os.path.isfile(src_model) else None,
            "init_model_sha256": src_sha,
            "init_model_verified": bool(ok),
            "source_run": _rel(src_dir, root=root),
            "source_checkpoint": "final" if source_checkpoint is None else int(source_checkpoint),
            "source_checkpoint_steps": leaf.get("ppo_steps"),
            "source_model_file": _rel(src_model, root=root) if os.path.isfile(src_model) else None,
            "source_model_sha256": src_sha,
        }

    is_bc = bool(bc_samples) or (isinstance(method, str) and "bc" in method.lower())
    caps = _capabilities_from_manifest(target_manifest, root=root) if target_manifest else []
    stage = {
        "kind": "action_expansion_bc" if is_bc else "action_expansion",
        "artifact": _rel(out_dir, root=root) if out_dir else None,
        "model_file": _rel(os.path.join(out_dir, "model.zip"), root=root) if out_dir else None,
        "model_sha256": model_sha256,
        "verified": bool(ok),
        "ppo_steps": 0,
        "from_actions": from_actions,
        "to_actions": to_actions,
        "action_space": to_actions,
        "method": method or ("bias_init" if bias is not None else "init_prob"),
    }
    if init_prob is not None:
        stage["init_prob"] = init_prob
    if bias is not None:
        stage["bias"] = bias
    if target_prob is not None:
        stage["target_prob"] = target_prob
    if is_bc:
        stage["bc_samples"] = int(bc_samples) if isinstance(bc_samples, int) else None
        if bc_seed is not None:
            stage["bc_seed"] = bc_seed
    if caps:
        stage["capabilities"] = caps
        if from_actions is not None and to_actions is not None and to_actions > from_actions:
            stage["added_capabilities"] = [c for c in caps if c["action_index"] >= from_actions]
    return _finalize_lineage(upstream, stage, parent, reasons, reconstructed=False)


def for_bc_run(run_dir, *, pairs=None, validation_pairs=None, epochs=None, best_epoch=None,
               teacher=None, planner_sim_steps_per_decision=None, model_sha256=None, root=None, action_space=5, capabilities=None):
    """Build a root lineage record for a behaviour-cloning run (0 PPO env steps). action_space: the cloned policy's action count
    (5 for primitive planner BC; 5 + N for a joint hybrid BC, with its `capabilities` rows)."""
    stage = {
        "kind": "behaviour_cloning",
        "run": _rel(run_dir, root=root),
        "checkpoint": "final",
        "model_file": _rel(os.path.join(run_dir, "model.zip"), root=root) if run_dir else None,
        "model_sha256": model_sha256,
        "verified": True,
        "ppo_steps": 0,
        "action_space": int(action_space),
        "bc_samples": int(pairs) if isinstance(pairs, int) else None,
        "validation_samples": int(validation_pairs) if isinstance(validation_pairs, int) else None,
        "epochs": epochs,
        "best_epoch": best_epoch,
        "teacher": teacher,
        "planner_sim_steps_per_decision": planner_sim_steps_per_decision,
        "capabilities": list(capabilities or []),
    }
    return _finalize_lineage([], stage, None, [], reconstructed=False)


def for_training_cfg(cfg, run_dir, *, current_steps=None, meta=None, root=None):
    """Build a lineage record during or at the end of `skillforge.train` (stored in meta.json / train_summary.json)."""
    meta = meta if isinstance(meta, dict) else {}
    init_meta = meta.get("init_model") if isinstance(meta.get("init_model"), dict) else None
    init_path = (init_meta or {}).get("path") or ((cfg.get("train") or {}).get("init_model"))
    init_sha = (init_meta or {}).get("sha256")
    upstream, parent, reasons = for_init_model(init_path, init_sha, root=root)
    caps = extract_capabilities(cfg, meta, root=root)
    hy_meta = meta.get("hybrid") if isinstance(meta.get("hybrid"), dict) else {}
    action_space = hy_meta.get("action_space_size") or (5 + len(caps) if caps else 5)
    model_file = os.path.join(run_dir, "model.zip") if run_dir else None
    norm_ref = norm_mod.artifact_ref(model_file, root=root) if (model_file and os.path.isfile(model_file)) else None
    cm = config_mod.collision_mode(cfg)
    stage = {
        "kind": "ppo",
        "experiment_type": meta.get("experiment_type") or ("hybrid_ppo" if caps else "standard_ppo"),
        "run": _rel(run_dir, root=root) if run_dir else None,
        "checkpoint": "final",
        "model_file": _rel(model_file, root=root) if (model_file and os.path.isfile(model_file)) else None,
        "model_sha256": _sha256(model_file) if (model_file and os.path.isfile(model_file)) else None,
        **({"normalization": norm_ref} if norm_ref is not None else {}),
        "verified": current_steps is not None,
        "ppo_steps": int(current_steps) if isinstance(current_steps, int) else None,
        "objective": (cfg.get("reward") or {}).get("objective") or meta.get("objective"),
        "seed": (cfg.get("train") or {}).get("seed") if cfg else meta.get("seed"),
        "action_space": int(action_space),
        "capabilities": caps,
        **({"collision_mode": cm} if cm != "legacy" else {}),
    }
    return _finalize_lineage(upstream, stage, parent, reasons, reconstructed=False, run_dir=run_dir, cfg=cfg, meta=meta)


def for_run(run_dir, *, checkpoint=None, current_steps=None, root=None, prefer_stored=True):
    """Resolve verified lineage for a run directory (at `final` or a specific `checkpoint` timestep).
    Uses stored `meta.json["lineage"]` when present and complete/consistent, otherwise reconstructs from disk
    ancestry without modifying any files."""
    ap = os.path.abspath(run_dir)
    meta = _read_json(os.path.join(ap, "meta.json")) or {}
    cfg = _read_json(os.path.join(ap, "config.json")) or {}
    summary = _read_json(os.path.join(ap, "train_summary.json"))

    # Determine current_steps cleanly
    eff_steps = current_steps
    if eff_steps is None:
        if checkpoint is not None:
            eff_steps = int(checkpoint)
        elif summary and isinstance(summary.get("total_timesteps"), int):
            eff_steps = int(summary["total_timesteps"])

    # Fast path: stored lineage in meta.json (written by new runs)
    stored = meta.get("lineage")
    if prefer_stored and isinstance(stored, dict) and stored.get("schema") == SCHEMA:
        out = json.loads(json.dumps(stored))
        ckpt_id = _checkpoint_artifact_identity(ap, checkpoint=checkpoint, root=root)
        if out.get("stages"):
            last = out["stages"][-1]
            last["checkpoint"] = "final" if checkpoint is None else int(checkpoint)
            last["model_file"] = ckpt_id["model_file"]
            last["model_sha256"] = ckpt_id["model_sha256"]
            if ckpt_id["normalization"] is not None:
                last["normalization"] = ckpt_id["normalization"]
            else:
                last.pop("normalization", None)
            if last.get("kind") == "ppo" and eff_steps is not None:
                out["current_ppo_steps"] = int(eff_steps)
                last["ppo_steps"] = int(eff_steps)
                last["verified"] = True
                inh = out.get("inherited_ppo_steps")
                out["cumulative_ppo_steps"] = (int(inh) + int(eff_steps)) if isinstance(inh, int) else None
        elif eff_steps is not None:
            out["current_ppo_steps"] = int(eff_steps)
            inh = out.get("inherited_ppo_steps")
            out["cumulative_ppo_steps"] = (int(inh) + int(eff_steps)) if isinstance(inh, int) else None
        if out.get("predictive_simulation") is None:
            out["predictive_simulation"] = _predictive_sim_summary(ap, cfg, meta)
        return out

    # Reconstruct from disk ancestry for existing runs
    reasons = []
    exp_type = meta.get("experiment_type")
    if exp_type == "planner_behaviour_cloning" or (isinstance(meta.get("behaviour_cloning"), dict) and summary is None):
        stages, _, _ = _trace_run_dir(ap, checkpoint=checkpoint, root=root, visited=frozenset(), unknown_reasons=reasons)
        return _finalize_lineage([], stages[-1], None, reasons, reconstructed=True, run_dir=ap, cfg=cfg, meta=meta)

    init_meta = meta.get("init_model") if isinstance(meta.get("init_model"), dict) else None
    init_path = (init_meta or {}).get("path") or ((cfg.get("train") or {}).get("init_model"))
    init_sha = (init_meta or {}).get("sha256")
    upstream, parent = [], None
    if init_path:
        upstream, parent, _ = _trace_init_artifact(init_path, init_sha, root, {os.path.normcase(ap)}, reasons)

    caps = extract_capabilities(cfg, meta, root=root)
    hy_meta = meta.get("hybrid") if isinstance(meta.get("hybrid"), dict) else {}
    action_space = hy_meta.get("action_space_size") or (5 + len(caps) if caps else 5)
    ckpt_id = _checkpoint_artifact_identity(ap, checkpoint=checkpoint, root=root)
    cm = config_mod.collision_mode(cfg)
    current_stage = {
        "kind": "ppo",
        "experiment_type": exp_type or ("hybrid_ppo" if caps else "standard_ppo"),
        "run": _rel(ap, root=root),
        "checkpoint": "final" if checkpoint is None else int(checkpoint),
        "model_file": ckpt_id["model_file"],
        "model_sha256": ckpt_id["model_sha256"],
        **({"normalization": ckpt_id["normalization"]} if ckpt_id["normalization"] is not None else {}),
        "verified": eff_steps is not None,
        "ppo_steps": int(eff_steps) if isinstance(eff_steps, int) else None,
        "objective": (cfg.get("reward") or {}).get("objective") or meta.get("objective"),
        "seed": (cfg.get("train") or {}).get("seed") if cfg else meta.get("seed"),
        "action_space": int(action_space),
        "capabilities": caps,
        **({"collision_mode": cm} if cm != "legacy" else {}),
    }
    return _finalize_lineage(upstream, current_stage, parent, reasons, reconstructed=True, run_dir=ap, cfg=cfg, meta=meta)


def compact(lin):
    """Small summary dict suitable for list rows (Lab /api/runs, /api/library) and replay source blocks."""
    if not isinstance(lin, dict):
        return None
    bc = lin.get("behaviour_cloning") or {}
    parent = lin.get("parent")
    return {
        "schema": lin.get("schema", SCHEMA),
        "status": lin.get("status"),
        "reconstructed": bool(lin.get("reconstructed")),
        "current_ppo_steps": lin.get("current_ppo_steps"),
        "inherited_ppo_steps": lin.get("inherited_ppo_steps"),
        "cumulative_ppo_steps": lin.get("cumulative_ppo_steps"),
        "parent_run": (parent or {}).get("source_run"),
        "parent_checkpoint": (parent or {}).get("source_checkpoint"),
        "bc_stages": bc.get("stages", 0),
        "bc_samples": bc.get("total_samples", 0),
        "stage_count": len(lin.get("stages") or []),
        "unknown_reasons": lin.get("unknown_reasons") or [],
    }
