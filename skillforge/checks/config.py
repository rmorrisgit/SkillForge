"""Config checks: hashes (seed/override invariance, effective values, optional settings), experiment configs that
change only their declared factor, and the comparison configs."""
import copy, glob, os

from skillforge import config as config_mod
from skillforge.checks import ROOT, check, flat, raises

# experiment configs whose factor is not a single setting of comparison_v1: name -> (base config, changed keys)
EXPERIMENT_FACTORS = {"o1_features_v1.toml": ("h4_ent_coef_005", ["env.policy_obs", "normalize.obs_keys"]),
                      "e1_features_v1_5m.toml": ("o1_features_v1", ["train.total_timesteps"]),
                      "s2_base.toml": ("o1_features_v1", ["train.total_timesteps", "eval.freq"])}
# Stage 2 config-only screening: each changes one PPO setting of s2_base
EXPERIMENT_FACTORS.update({f"s2_{n}.toml": ("s2_base", [f"ppo.{k}"]) for n, k in [
    ("ent_coef_000", "ent_coef"), ("ent_coef_0005", "ent_coef"), ("ent_coef_001", "ent_coef"),
    ("gamma_0995", "gamma"), ("gamma_0999", "gamma"), ("n_epochs_10", "n_epochs"), ("batch_1024", "batch_size"),
    ("gae_lambda_098", "gae_lambda"), ("n_steps_1024", "n_steps"), ("lr_1e-4", "learning_rate")]})
EXPERIMENT_FACTORS.update({
    "s2_features_v2.toml": ("s2_base", ["env.policy_obs"]),
    "s2_n_epochs_10_ent_coef_000.toml": ("s2_base", ["ppo.ent_coef", "ppo.n_epochs"]),   # combination of two factors
    "x_n_epochs_10_2m.toml": ("s2_n_epochs_10", ["train.total_timesteps"]),
    "s2_features_v2_life_penalty_250.toml": ("s2_features_v2", ["env.life_penalty"]),
    "s2_features_v2_gamma_0995.toml": ("s2_features_v2", ["ppo.gamma"]),
    "x_features_v2_3m.toml": ("s2_features_v2", ["train.total_timesteps"]),
})


def run(ctx):
    cfg = ctx["cfg"]
    h = config_mod.shared_hash
    check("shared hash ignores the arm, the seed and override metadata",
          h(cfg) == h({**cfg, "arm": "x", "seed": 7, "overrides": {"total_timesteps": 1}}))
    budget = copy.deepcopy(cfg); budget["train"]["total_timesteps"] += 1
    ent = copy.deepcopy(cfg); ent["ppo"]["ent_coef"] += 0.01
    check("shared hash includes effective values (budget, PPO hyperparameters)", len({h(cfg), h(budget), h(ent)}) == 3)
    implicit = copy.deepcopy(cfg); del implicit["ppo"]["target_kl"]
    check("omitted PPO keys hash as SB3 defaults", h(implicit) == h(cfg) and cfg["ppo"]["target_kl"] is None)
    check("eval hash ignores eval.freq and training settings",
          config_mod.eval_hash(cfg) == config_mod.eval_hash({**ent, "eval": {**cfg["eval"], "freq": 1}}))
    check("raw_v1 hashes are unchanged by the optional policy_obs setting",
          h(cfg) == h({**cfg, "env": {k: v for k, v in cfg["env"].items() if k != "policy_obs"}}))

    exp_dir = os.path.join(ROOT, "configs", "experiments")
    flat_cfg = lambda c: flat({k: v for k, v in c.items() if k != "name"})
    for path in sorted(glob.glob(os.path.join(exp_dir, "*.toml"))):
        name = os.path.basename(path)
        base_name, expected = EXPERIMENT_FACTORS.get(name, ("comparison_v1", None))
        base_cfg = cfg if base_name == "comparison_v1" else config_mod.load_config(os.path.join(exp_dir, base_name + ".toml"), "standard")
        a, b = flat_cfg(base_cfg), flat_cfg(config_mod.load_config(path, "standard"))
        diff = sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))
        ok = len(diff) == 1 if expected is None else diff == sorted(expected)
        check(f"{name} changes only its factor relative to {base_name}", ok, str(diff))

    v2 = config_mod.load_config(os.path.join(ROOT, "configs", "comparison_v2.toml"), "standard")
    x3 = config_mod.load_config(os.path.join(exp_dir, "x_features_v2_3m.toml"), "standard")
    check("comparison_v2: features_v2, H4 PPO settings, gamma 0.99, unshaped reward, 3M steps; training and eval "
          "protocol identical to x_features_v2_3m (its seed-1 run is a comparison_v2 seed-1 run)",
          v2["env"]["policy_obs"] == "features_v2" and v2["env"]["life_penalty"] == 0 and v2["ppo"]["gamma"] == 0.99
          and v2["ppo"]["ent_coef"] == 0.05 and v2["train"]["total_timesteps"] == 3_000_000 and v2["normalize"]["obs_keys"] == []
          and config_mod.training_hash(v2) == config_mod.training_hash(x3) and config_mod.eval_hash(v2) == config_mod.eval_hash(x3)
          and config_mod.eval_hash(v2) == config_mod.eval_hash(cfg),
          f"training_hash {config_mod.training_hash(v2)}, eval_hash {config_mod.eval_hash(v2)}")

    import tempfile
    tmp = tempfile.mkdtemp(prefix="sf_derive_")
    try:
        out = os.path.join(tmp, "sub", "d.toml")
        base_path = os.path.join(ROOT, "configs", "comparison_v2.toml")
        config_mod.derive(base_path, ["ppo.gamma=0.995", "env.life_penalty=250.0", "train.total_timesteps=1_000_000"], "derived", out)
        d = config_mod.load_config(out, "standard")
        changed = config_mod.changed_keys(v2, d)
        check("config derive changes only the requested settings and the name",
              changed == ["env.life_penalty", "ppo.gamma", "train.total_timesteps"] and d["name"] == "derived", str(changed))
        check("config derive never overwrites", raises_exists(lambda: config_mod.derive(base_path, ["ppo.gamma=0.9"], "x", out)))
        check("config derive rejects an unknown section", raises(lambda: config_mod.derive(base_path, ["nope.x=1"], "x", out + "2"),
                                                                  config_mod.ConfigError))
        from skillforge import batch
        import tomllib
        plan = tomllib.load(open(os.path.join(ROOT, "configs", "batches", "comparison_v2_seeds.toml"), "rb"))
        jobs = batch.plan_jobs(plan)
        check("batch plan lists comparison_v2 seeds 2 and 3 under runs/comparison_v2",
              [(j[2], os.path.basename(os.path.dirname(os.path.dirname(j[3])))) for j in jobs] == [(2, "comparison_v2"), (3, "comparison_v2")])
    finally:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)


def raises_exists(fn):
    return raises(fn, FileExistsError)
