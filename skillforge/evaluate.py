"""Evaluate a trained PPO run, its checkpoints, or a reference policy (random, pathfinding) with the shared protocol.

    python -m skillforge.evaluate --run runs/comparison_v1/standard/seed2                 # final model
    python -m skillforge.evaluate --run runs/comparison_v1/standard/seed2 --checkpoint 100000
    python -m skillforge.evaluate --run runs/comparison_v1/standard/seed2 --all-checkpoints
    python -m skillforge.evaluate --config configs/comparison_v1.toml --policy random
    python -m skillforge.evaluate --config configs/comparison_v1.toml --policy pathfinding

The protocol is the config's [[eval.suites]] list: each suite fixes the start condition (noop_max), whether PPO
actions are deterministic (argmax) or sampled, and the number of episodes. Every suite seeds its env with eval.seed
and runs under its own seeded RNG state, so results are reproducible and evaluation during training does not
change the training run. Normalization statistics are always frozen and rewards unnormalized.

Run results go to <run>/evals_posthoc/<label>.json (and history.csv for --all-checkpoints); existing files are
never overwritten. --protocol CONFIG.toml evaluates a run with another config's [eval] section (for runs created
before evaluation suites existed). Reference results go to runs/references/<eval_hash>/<policy>.json."""
import argparse, contextlib, copy, csv, glob, json, os, random, re, sys
import numpy as np
from stable_baselines3.common.vec_env import VecEnvWrapper

from skillforge import config as config_mod
from skillforge.envs import base_env, load_normalize, make_vec_env, normalize
from skillforge.metrics import EpisodeTracker, summarize

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HISTORY_METRICS = ["score", "score_std", "score_median", "score_max", "levels_cleared", "completion_rate",
                   "first_level_fraction", "first_level_fraction_max", "pellets_per_level", "pellets_per_level_max",
                   "deaths", "steps", "first_level_clear_ticks"]


def reset_info(venv, index=0):
    """The info returned by the latest reset of env `index`. VecEnvWrappers such as VecNormalize keep their own,
    never-filled reset_infos list, so read it from the innermost VecEnv (which also refreshes it on auto-reset)."""
    while isinstance(venv, VecEnvWrapper):
        venv = venv.venv
    return venv.reset_infos[index]


def run_episodes(venv, act, episodes, seed):
    """Play `episodes` episodes on a 1-env VecEnv. act(obs) -> np.ndarray of shape (1,)."""
    venv.seed(seed)
    obs = venv.reset()
    tracker = EpisodeTracker(reset_info(venv))
    results = []
    while len(results) < episodes:
        obs, _, dones, infos = venv.step(act(obs))
        tracker.update(infos[0])
        if dones[0]:
            results.append(tracker.finish(infos[0], infos[0].get("TimeLimit.truncated", False)))
            tracker = EpisodeTracker(reset_info(venv))
    return results


@contextlib.contextmanager
def isolated_rng(seed):
    """Seed Python, NumPy and PyTorch RNGs for the block, then restore their previous states."""
    import torch
    states = random.getstate(), np.random.get_state(), torch.get_rng_state()
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    try:
        yield
    finally:
        random.setstate(states[0]); np.random.set_state(states[1]); torch.set_rng_state(states[2])


def suite_cfg(cfg, suite):
    c = copy.deepcopy(cfg)
    c["env"]["noop_max"] = suite["noop_max"]
    return c


def make_eval_envs(cfg, norm_path=None):
    """One frozen-normalization 1-env VecEnv per suite. With norm_path the saved statistics are loaded; without
    it the statistics are copied from the training env before each evaluation (see train.py)."""
    envs = {}
    for s in cfg["eval"]["suites"]:
        venv = make_vec_env(suite_cfg(cfg, s), 1)
        envs[s["name"]] = load_normalize(norm_path, venv) if norm_path else normalize(venv, cfg, training=False)
    return envs


def evaluate_suites(cfg, envs, act_for_suite):
    """Run every suite. act_for_suite(suite, venv) -> act(obs). Returns {suite: {"summary", "episodes"}}."""
    ev, out = cfg["eval"], {}
    for s in ev["suites"]:
        venv = envs[s["name"]]
        with isolated_rng(ev["seed"]):
            eps = run_episodes(venv, act_for_suite(s, venv), s["episodes"], ev["seed"])
        out[s["name"]] = {"summary": summarize(eps), "episodes": eps}
    return out


def evaluate_model(model, cfg, envs):
    return evaluate_suites(cfg, envs, lambda s, venv: (lambda o: model.predict(o, deterministic=s["deterministic"])[0]))


def reference_act(policy, venv, seed):
    if policy == "random":
        rng = np.random.default_rng(seed)
        return lambda obs: np.array([rng.integers(0, 5)])
    if policy == "pathfinding":
        env = base_env(venv)
        return lambda obs: np.array([env.baseline_action()])
    raise ValueError(policy)


def history_header(cfg):
    return ["label", "timesteps", "wall_seconds"] + [f"{s['name']}_{m}" for s in cfg["eval"]["suites"] for m in HISTORY_METRICS]


def history_row(cfg, label, timesteps, wall, results):
    """label: the timestep of a checkpoint/periodic evaluation, or "final" for the final model."""
    row = [label, timesteps, wall]
    for s in cfg["eval"]["suites"]:
        r = results[s["name"]]["summary"]
        first = r["first_level_clear_ticks"]
        row += [r["score"]["mean"], round(r["score"]["std"], 1), r["score"]["median"], r["score"]["max"],
                r["levels_cleared"]["mean"], r["completion_rate"],
                round(r["first_level_fraction"]["mean"], 4), round(r["first_level_fraction"]["max"], 4),
                round(r["pellets_per_level"]["mean"], 1), r["pellets_per_level"]["max"],
                r["deaths"]["mean"], r["steps"]["mean"], first["mean"] if first else ""]
    return row


def result_record(cfg, policy, results, run=None, checkpoint=None, timesteps=None):
    return {"policy": policy, "run": run, "checkpoint": checkpoint, "timesteps": timesteps,
            "shared_config_hash": config_mod.shared_hash(cfg), "training_hash": config_mod.training_hash(cfg),
            "eval_hash": config_mod.eval_hash(cfg), "eval_protocol": cfg["eval"], "suites": results}


def write_new(path, obj):
    if os.path.exists(path):
        raise FileExistsError(f"{path} exists; results are never overwritten")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def checkpoint_paths(run_dir, checkpoint):
    if checkpoint is None:
        return os.path.join(run_dir, "model.zip"), os.path.join(run_dir, "vecnormalize.pkl")
    d = os.path.join(run_dir, "checkpoints")
    return os.path.join(d, f"model_{checkpoint}_steps.zip"), os.path.join(d, f"model_vecnormalize_{checkpoint}_steps.pkl")


def list_checkpoints(run_dir):
    found = (re.fullmatch(r"model_(\d+)_steps\.zip", os.path.basename(p)) for p in glob.glob(os.path.join(run_dir, "checkpoints", "*.zip")))
    return sorted(int(m.group(1)) for m in found if m)


def run_config(run_dir, protocol=None):
    """The run's resolved config, optionally with the [eval] section of another config (same env timing)."""
    with open(os.path.join(run_dir, "config.json")) as f:
        cfg = json.load(f)
    if protocol:
        pcfg = config_mod.load_config(protocol, cfg.get("arm", "standard"))
        for k in ("frame_skip", "max_episode_steps"):
            if pcfg["env"][k] != cfg["env"][k]:
                raise config_mod.ConfigError(f"--protocol env.{k} differs from the run's ({pcfg['env'][k]} vs {cfg['env'][k]})")
        cfg["eval"] = pcfg["eval"]
    if "suites" not in cfg["eval"]:
        raise config_mod.ConfigError(f"{run_dir} predates evaluation suites; pass --protocol CONFIG.toml")
    config_mod.check_suites(cfg["eval"]["suites"])
    return cfg


def evaluate_checkpoint(run_dir, cfg, checkpoint=None):
    """Load model + saved VecNormalize statistics (checkpoint None = final model) and run every suite."""
    from stable_baselines3 import PPO
    model_path, norm_path = checkpoint_paths(run_dir, checkpoint)
    model = PPO.load(model_path, device="cpu")
    envs = make_eval_envs(cfg, norm_path)
    try:
        results = evaluate_model(model, cfg, envs)
    finally:
        for v in envs.values():
            v.close()
    return model.num_timesteps, results


def _print(label, results):
    for name, r in results.items():
        s = r["summary"]
        print(f"{label} {name}: episodes={s['episodes']} score={s['score']['mean']:.0f} levels={s['levels_cleared']['mean']:.2f} "
              f"completion={s['completion_rate']:.2f} steps={s['steps']['mean']:.0f}", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--run", help="run directory written by skillforge.train")
    src.add_argument("--config", help="experiment config, for --policy random|pathfinding")
    p.add_argument("--arm", default="standard")
    which = p.add_mutually_exclusive_group()
    which.add_argument("--checkpoint", type=int, help="evaluate checkpoints/model_<N>_steps.zip instead of model.zip")
    which.add_argument("--all-checkpoints", action="store_true", help="evaluate every checkpoint and the final model")
    p.add_argument("--policy", choices=["random", "pathfinding"], help="reference policy (with --config)")
    p.add_argument("--protocol", help="take the [eval] section from this config instead of the run's")
    p.add_argument("--out-dir", help="output directory for run results (default <run>/evals_posthoc)")
    a = p.parse_args(argv)

    if a.config:
        if not a.policy:
            p.error("--config requires --policy random|pathfinding")
        cfg = config_mod.load_config(a.config, a.arm)
        envs = make_eval_envs(cfg)  # references take no normalized observations; statistics are unused
        results = evaluate_suites(cfg, envs, lambda s, venv: reference_act(a.policy, venv, cfg["eval"]["seed"]))
        for v in envs.values():
            v.close()
        record = result_record(cfg, a.policy, results)
        write_new(os.path.join(ROOT, "runs", "references", config_mod.eval_hash(cfg), f"{a.policy}.json"), record)
        _print(a.policy, results)
        return record

    cfg = run_config(a.run, a.protocol)
    out_dir = a.out_dir or os.path.join(a.run, "evals_posthoc")
    targets = list_checkpoints(a.run) + [None] if a.all_checkpoints else [a.checkpoint]
    history = []
    for ck in targets:
        steps, results = evaluate_checkpoint(a.run, cfg, ck)
        label = "final" if ck is None else str(ck)
        record = result_record(cfg, "ppo", results, run=a.run, checkpoint=ck, timesteps=steps)
        write_new(os.path.join(out_dir, f"{label}.json"), record)
        history.append(history_row(cfg, label, steps, "", results))
        _print(label, results)
    if a.all_checkpoints:
        path = os.path.join(out_dir, "history.csv")
        if os.path.exists(path):
            raise FileExistsError(path)
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(history_header(cfg))
            w.writerows(history)
    return record


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
