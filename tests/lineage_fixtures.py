"""Synthetic files for testing lineage tracing, never historical training artifacts."""
import json
from pathlib import Path

from skillforge import config as C, lineage
from skillforge.skills.library import load_manifest, resolve_path
from tests.cap3_fixtures import stage_config


def _write(directory, name, value):
    (directory / name).write_text(json.dumps(value), encoding="utf-8")


def seven_stage_lineage(root):
    """BC -> expansion -> checkpoint -> expansion -> PPO -> BC expansion -> PPO.

    Lineage traces hashes and metadata, so tiny distinct byte payloads suffice for these tests.
    They are never passed to a model loader.
    """
    runs = Path(root) / "runs"
    runs.mkdir()
    manifest_path = resolve_path("runs/scratch/exp001_h60_abstain_escape_h40_mixed/mixed_manifest.json")
    manifest = load_manifest(manifest_path)
    skills = manifest["skills"]

    def artifact(name):
        directory = runs / name
        directory.mkdir()
        (directory / "model.zip").write_bytes(f"synthetic lineage fixture: {name}".encode())
        return directory

    def expand(name, source, from_actions, to_actions, checkpoint=None, bc_samples=None):
        directory = artifact(name)
        parent = source / "model.zip" if checkpoint is None else source / "checkpoints" / f"model_{checkpoint}_steps.zip"
        meta = {"source_run": str(source), "source_checkpoint": checkpoint, "source_model_sha256": lineage._sha256(parent),
                "model_sha256": lineage._sha256(directory / "model.zip"), "source_action_space": from_actions,
                "new_action_space": to_actions, "method": "bias_init" if bc_samples is None else "bc_row7_calibrated"}
        if bc_samples is not None:
            meta["bc_states"] = bc_samples
        _write(directory, "warmstart.json", meta)
        return directory

    def ppo(name, steps, actions, init=None, checkpoint=None, cfg=None):
        directory = artifact(name)
        cfg = cfg or C.load_config(None, [])
        cfg["train"]["total_timesteps"] = steps
        cfg["train"]["init_model"] = str(init / "model.zip") if init else None
        meta = {"experiment_type": "hybrid_ppo" if actions > 5 else "standard_ppo",
                "algorithm": "MaskablePPO", "seed": cfg["train"]["seed"],
                "training_hash": C.training_hash(cfg), "eval_hash": C.eval_hash(cfg)}
        if init:
            meta["init_model"] = {"path": cfg["train"]["init_model"], "sha256": lineage._sha256(init / "model.zip")}
        if actions > 5:
            meta["hybrid"] = {"action_space_size": actions, "skills": skills[:actions - 5], "predictive": actions >= 7}
            if actions == 8:
                meta["hybrid"]["manifest_hash"] = manifest["manifest_hash"]
        _write(directory, "config.json", cfg)
        _write(directory, "meta.json", meta)
        _write(directory, "train_summary.json", {"total_timesteps": steps})
        if checkpoint is not None:
            (directory / "checkpoints").mkdir()
            (directory / "checkpoints" / f"model_{checkpoint}_steps.zip").write_bytes(b"synthetic checkpoint")
        return directory

    bc = artifact("bc")
    _write(bc, "config.json", {})
    _write(bc, "meta.json", {"experiment_type": "planner_behaviour_cloning", "behaviour_cloning": {"data_meta": {"pairs": 75}}})
    expansion6 = expand("expand6", bc, 5, 6)
    ppo6 = ppo("ppo6", 640, 6, expansion6, checkpoint=600)
    expansion7 = expand("expand7", ppo6, 6, 7, checkpoint=600)
    ppo7 = ppo("ppo7", 200, 7, expansion7)
    expansion8 = expand("expand8", ppo7, 7, 8, bc_samples=78)
    final = ppo("ppo8", 210, 8, expansion8, checkpoint=100,
                cfg=stage_config("bcft_3cap_abstain_escape_h40_bc_p80_200k"))
    scratch = ppo("scratch", 40, 5)
    return {"runs": runs, "final": final, "parent": ppo7, "expansion": expansion8, "scratch": scratch}
