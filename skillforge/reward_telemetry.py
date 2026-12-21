"""Portable reward telemetry contracts, usable by the public server without the training stack."""
import hashlib
import json
import math
from pathlib import Path

from skillforge import rewards

FORMAT = "skillforge-reward-reconstruction/1"
TOLERANCE = 0.000002


class OwnerEvidenceUnavailable(ValueError):
    """The owning-model metadata lacks the fields required to verify a version."""


def configuration(replay):
    source = replay.get("source") or {}
    training = source.get("training") or {}
    config = (replay.get("experiment") or {}).get("config") or {}
    reward = config.get("reward") or {}
    return (training.get("reward_weights") or reward.get("weights"),
            training.get("objective") or source.get("objective") or reward.get("objective"),
            training.get("gamma", (config.get("ppo") or {}).get("gamma")))


def recorded_terms_version(replay):
    """Version declared by the model metadata embedded in a recording, if present."""
    def find(node, depth=0):
        if depth > 6 or not isinstance(node, (dict, list)):
            return None
        if isinstance(node, dict):
            if isinstance(node.get("terms_version"), str) and node["terms_version"]:
                return node["terms_version"]
            items = node.values()
        else:
            items = node
        for value in items:
            version = find(value, depth + 1)
            if version:
                return version
        return None
    return find(replay.get("experiment")) or find((replay.get("source") or {}).get("training"))


def finite(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def active_weights(weights):
    if not isinstance(weights, dict) or any(k not in rewards.ALL_TERMS or not finite(v) for k, v in weights.items()):
        raise ValueError("invalid or unsupported reward weights")
    return {k: float(v) for k, v in weights.items() if v != 0}


def problems(replay, telemetry):
    """Validate the numerical contract and its compatibility with the recording."""
    if not isinstance(telemetry, dict):
        return ["reward telemetry must be an object"]
    n = len(replay.get("actions") or [])
    weights, objective, gamma = configuration(replay)
    try:
        actual = active_weights(telemetry.get("weights"))
        if weights is not None and actual != active_weights(weights):
            return ["reward weights differ from the recording"]
    except ValueError as e:
        return [str(e)]
    if telemetry.get("objective") is not None and objective is not None and telemetry["objective"] != objective:
        return ["reward objective differs from the recording"]
    if telemetry.get("gamma") is not None and (not finite(telemetry["gamma"]) or (gamma is not None and telemetry["gamma"] != gamma)):
        return ["reward gamma differs from the recording"]
    if telemetry.get("scale", "raw") != "raw":
        return ["reward telemetry must use raw environment rewards"]
    provenance = telemetry.get("provenance")
    if provenance is not None and (provenance not in ("captured", "reconstructed") or
            not isinstance(telemetry.get("terms_version"), str) or not telemetry["terms_version"] or not finite(telemetry.get("gamma"))):
        return ["reward telemetry has invalid implementation version, gamma or provenance"]
    components = telemetry.get("components")
    series = telemetry.get("step_components")
    if not isinstance(components, list) or any(not isinstance(c, str) for c in components) or len(components) != len(set(components)) or set(components) != set(actual):
        return ["reward telemetry components do not match the active weights"]
    if not isinstance(series, dict) or set(series) != set(components):
        return ["reward telemetry component series are incomplete"]
    total = telemetry.get("step_total")
    for name, values in [("step_total", total), *series.items()]:
        if not isinstance(values, list) or len(values) != n:
            return [f"reward telemetry {name} must have {n} entries"]
        if any(not finite(v) for v in values):
            return [f"reward telemetry {name} contains a non-finite value"]
    if any(abs(sum(series[c][i] for c in components) - value) > TOLERANCE for i, value in enumerate(total)):
        return ["reward telemetry component sums differ from step totals"]
    return []


def saved_result(replay):
    if not isinstance(replay, dict) or not isinstance(replay.get("telemetry"), dict):
        return None
    rec = replay["telemetry"].get("rewards")
    if rec is None:
        return None
    errors = problems(replay, rec)
    if errors:
        return {"available": False, "reason": "Invalid reward telemetry: " + "; ".join(errors)}
    provenance = rec.get("provenance")
    source, note = {
        "captured": ("recorded", "Captured during gameplay."),
        "reconstructed": ("reconstructed", "Reconstructed after gameplay with the evaluation reward implementation."),
    }.get(provenance, ("saved", "Saved reward telemetry; capture method is unspecified."))
    return {"available": True, "source": source, "rewards": rec, "exact": provenance in ("captured", "reconstructed"), "note": note}


def sidecar_path(recording_path):
    path = Path(recording_path)
    return path.parent.parent / "reward_telemetry" / path.name


def owner_metadata(recording_path, replay):
    """Resolve a declared historical version using the owning run's saved metadata.

    Both recorded experiment hashes and the actual reward settings must agree. A missing upstream
    warm-start artifact may prevent recomputing the full training hash; report that separately.
    """
    from skillforge import config
    base = Path(recording_path).parent.parent
    cfg = json.loads((base / "config.json").read_text(encoding="utf-8"))
    meta = json.loads((base / "meta.json").read_text(encoding="utf-8"))
    source = replay.get("source") or {}
    reward = meta.get("reward_configuration") or {}
    weights, objective, gamma = configuration(replay)
    engine = replay.get("engine") or {}
    if any(not source.get(k) or not meta.get(k) for k in ("training_hash", "eval_hash")) or not reward.get("weights") or not reward.get("terms_version"):
        raise OwnerEvidenceUnavailable("recording or owner reward metadata is incomplete")
    if any(source[k] != meta[k] for k in ("training_hash", "eval_hash")):
        raise ValueError("recording and owner experiment hashes differ")
    if (active_weights(weights) != active_weights(cfg["reward"]["weights"]) or
            active_weights(weights) != active_weights(reward.get("weights")) or
            objective != cfg["reward"]["objective"] or gamma != cfg["ppo"]["gamma"] or
            engine.get("frame_skip") != cfg["env"]["frame_skip"] or
            engine.get("collision_mode", "legacy") != config.collision_mode(cfg)):
        raise ValueError("recording reward or engine settings differ from the owner configuration")
    if config.eval_hash(cfg) != meta["eval_hash"]:
        raise ValueError("owner evaluation configuration hash differs")
    try:
        verified = config.training_hash(cfg) == meta["training_hash"]
    except (OSError, ImportError):
        verified = None
    if verified is False:
        raise ValueError("owner training configuration hash differs")
    version = reward.get("terms_version")
    if not isinstance(version, str) or not version:
        raise ValueError("owner reward implementation version is missing")
    return {"terms_version": version, "training_hash": source["training_hash"], "eval_hash": source["eval_hash"],
            "training_hash_recomputed": verified, "git_commit": meta.get("git_commit"), "git_dirty": meta.get("git_dirty")}


def read_sidecar(recording_path, recording_id, replay, raw):
    path = sidecar_path(recording_path)
    if not path.is_file():
        return None
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        if doc.get("format") != FORMAT or doc.get("recording_id") != recording_id or doc.get("recording_sha256") != hashlib.sha256(raw).hexdigest():
            raise ValueError("reward reconstruction does not match the recording identity or content hash")
        telemetry = doc.get("rewards")
        errors = problems(replay, telemetry)
        if errors:
            raise ValueError("; ".join(errors))
        if not isinstance(telemetry.get("terms_version"), str) or not telemetry["terms_version"]:
            raise ValueError("reward reconstruction is missing its implementation version")
        if telemetry.get("provenance") != "reconstructed":
            raise ValueError("invalid reconstruction provenance")
        owner = doc.get("owner_metadata") or {}
        if (owner.get("terms_version") != telemetry["terms_version"] or
                any(owner.get(k) != (replay.get("source") or {}).get(k) for k in ("training_hash", "eval_hash"))):
            raise ValueError("reward reconstruction owner metadata differs from the recording")
        version = recorded_terms_version(replay)
        if version is not None and version != telemetry["terms_version"]:
            raise ValueError("reward reconstruction implementation version differs from the recording")
        return {"available": True, "source": "reconstructed", "exact": doc.get("historical_source_verified") is True,
                "recording_id": recording_id, "recording_sha256": doc["recording_sha256"],
                "note": doc["note"], "rewards": telemetry}
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as e:
        return {"available": False, "reason": f"Invalid reward reconstruction artifact: {e}"}


def reconstruction_document(recording_path, recording_id):
    """Build an independently identifiable reconstruction without altering the original recording."""
    from skillforge import replay as replay_mod
    from skillforge import envs
    path = Path(recording_path)
    raw = path.read_bytes()
    replay = json.loads(raw)
    if saved_result(replay) is not None:
        raise ValueError("this recording already contains embedded reward telemetry")
    owner = owner_metadata(path, replay)
    result = replay_mod.reconstruct_rewards_from_replay(replay, owner=owner)
    if not result.get("available"):
        raise ValueError(result.get("reason"))
    if result["source"] != "reconstructed":
        raise ValueError("this recording already contains captured reward telemetry")
    telemetry = result["rewards"]
    errors = problems(replay, telemetry)
    if errors:
        raise ValueError("; ".join(errors))
    # Verify the actual game outcome and action sequence, independently of optional historical metadata.
    metrics, digest = replay_mod.simulate(replay["noop_start"], replay["actions"], replay["engine"]["frame_skip"],
                                          replay["engine"].get("collision_mode", "legacy"))
    if digest != replay["outcome"]["final_obs_digest"] or any(metrics[k] != replay["outcome"][k] for k in replay_mod.OUTCOME_KEYS):
        raise ValueError("recorded game outcome could not be reproduced")
    return {"format": FORMAT, "recording_id": recording_id, "recording_sha256": hashlib.sha256(raw).hexdigest(),
            "owner_metadata": owner, "historical_source_verified": False, "note": result["note"],
            "reconstruction_source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                             for p in (Path(rewards.__file__), Path(envs.__file__), Path(replay_mod.__file__))},
            "rewards": telemetry}


def write_reconstruction(recording_path, recording_id):
    """Write a new reconstruction artifact. Existing artifacts are never overwritten."""
    doc = reconstruction_document(recording_path, recording_id)
    out = sidecar_path(recording_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(doc, f, separators=(",", ":"), allow_nan=False)
        f.write("\n")
    return out
