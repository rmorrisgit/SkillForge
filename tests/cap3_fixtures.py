"""Small, untrained hybrid policy fixtures for general capability tests."""
import json
import os

from sb3_contrib import MaskablePPO

from skillforge import config as C
from skillforge.envs import make_vec_env
from skillforge.skills.library import load_manifest, resolve_path
from skillforge.train import load_experiment


def stage_config(experiment):
    exp = load_experiment(experiment)
    return C.load_config(None, C.cli_sets(exp["sets"], exp["objective"], exp["timesteps"], exp["seed"], None, None))


def tiny_two_capability_run(directory):
    """Build an initialized policy without training, keeping its genuine bundled capability identities."""
    cfg = stage_config("bcft_2cap_exp001_h60_200k")
    cfg["train"]["init_model"] = None
    cfg["policy"]["net_arch"] = [32, 32]
    manifest = load_manifest(resolve_path(cfg["hybrid"]["manifest"]))
    os.makedirs(directory, exist_ok=True)
    env = make_vec_env(cfg, 1, noop_max=0)
    try:
        model = MaskablePPO("MultiInputPolicy", env, seed=1, device="cpu", policy_kwargs={"net_arch": [32, 32]})
        model.save(os.path.join(directory, "model.zip"))
    finally:
        env.close()
    records = {"config.json": cfg, "meta.json": {"experiment_type": "hybrid_ppo", "training_hash": C.training_hash(cfg),
               "eval_hash": C.eval_hash(cfg), "hybrid": {"manifest_hash": manifest["manifest_hash"], "skills": manifest["skills"],
               "action_space_size": 7}}, "train_summary.json": {"total_timesteps": 0}}
    for filename, value in records.items():
        with open(os.path.join(directory, filename), "w", encoding="utf-8") as f:
            json.dump(value, f)
    return cfg
