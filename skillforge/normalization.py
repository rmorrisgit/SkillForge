"""Checkpoint-specific reward normalization state, using SB3's native persistence format."""
import hashlib
import json
import os
import re
from pathlib import Path

from skillforge import config


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _portable_path(path, root=None):
    """Repository-relative POSIX path when inside `root`, else an external-safe reference without machine prefixes."""
    base = os.path.abspath(root or config.ROOT)
    ap = os.path.abspath(str(path))
    try:
        if os.path.commonpath([ap, base]) == base:
            return os.path.relpath(ap, base).replace(os.sep, "/")
    except ValueError:
        pass
    p = Path(ap)
    if p.parent.name == "checkpoints":
        return f"<outside the repository>/checkpoints/{p.name}"
    return f"<outside the repository>/{p.name}"


def path_for_model(model_path):
    path = Path(model_path)
    match = re.fullmatch(r"model_(\d+)_steps", path.stem)
    name = f"model_vecnormalize_{match[1]}_steps.pkl" if match else f"{path.stem}_vecnormalize.pkl"
    return path.with_name(name)


def artifact_ref(model_path, *, root=None):
    """Return {file, bytes, sha256} for the checkpoint-specific normalization file if it exists, else None."""
    if not model_path:
        return None
    path = path_for_model(model_path)
    if not path.is_file():
        return None
    return {
        "file": _portable_path(path, root=root),
        "bytes": path.stat().st_size,
        "sha256": _sha256_file(path),
    }


def save(model, model_path):
    normalizer = model.get_vec_normalize_env()
    if normalizer is not None and normalizer.norm_reward:
        normalizer.save(str(path_for_model(model_path)))


def restore(venv, model_path, target_cfg):
    """Restore reward running statistics for compatible training from a local PPO checkpoint.

    A new reward objective or environment needs its own statistics. Older/BC checkpoints may
    have no saved state. Returns an explicit status for the new run's metadata.
    """
    from stable_baselines3.common.vec_env import VecNormalize
    if not isinstance(venv, VecNormalize):
        raise ValueError("training checkpoint loading requires the VecNormalize training environment")
    if not venv.norm_reward:
        return {"status": "disabled"}
    path = path_for_model(model_path)
    if not path.is_file():
        return {"status": "unavailable", "reason": "source checkpoint has no saved normalization statistics"}
    base = path.parent.parent if path.parent.name == "checkpoints" else path.parent
    try:
        with (base / "config.json").open(encoding="utf-8") as f:
            source_cfg = json.load(f)
    except FileNotFoundError:
        return {"status": "unavailable", "reason": "source checkpoint normalization configuration is missing"}
    source_env = {**source_cfg["env"], "collision_mode": config.collision_mode(source_cfg)}
    target_env = {**target_cfg["env"], "collision_mode": config.collision_mode(target_cfg)}
    if (source_cfg["reward"]["weights"] != target_cfg["reward"]["weights"] or
            source_cfg["ppo"]["gamma"] != target_cfg["ppo"]["gamma"] or
            source_env != target_env or source_cfg.get("curriculum") != target_cfg.get("curriculum") or
            config.option_steps(source_cfg) != config.option_steps(target_cfg) or
            not source_cfg["normalize"]["reward"]):
        return {"status": "fresh", "reason": "source checkpoint reward or environment configuration is different"}
    saved = VecNormalize.load(str(path), venv.venv)
    if (not saved.norm_reward or saved.norm_obs or saved.gamma != venv.gamma or
            saved.clip_reward != venv.clip_reward or saved.epsilon != venv.epsilon):
        raise ValueError(f"incompatible normalization statistics in {path}")
    venv.ret_rms = saved.ret_rms
    return {
        "status": "restored",
        "source": _portable_path(path),
        "source_sha256": _sha256_file(path),
        "source_model": _portable_path(model_path),
    }
