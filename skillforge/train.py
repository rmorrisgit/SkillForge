"""Train one arm and seed of an experiment config with Stable-Baselines3 PPO (MultiInputPolicy, CPU).

    python -m skillforge.train --config configs/comparison_v1.toml --arm standard --seed 1
    python -m skillforge.train --config configs/comparison_v1.toml --seed 1 --timesteps 100000   # smoke test

Writes runs/<name>/<arm>/seed<N>/ (suffix _t<steps> when --timesteps overrides the budget):
    config.json         resolved config (evaluation reloads from this, not from the TOML)
    meta.json           git commit, package versions, native library hash, config hashes
    model.zip           final PPO model          vecnormalize.pkl   its normalization statistics
    checkpoints/        model_<N>_steps.zip + model_vecnormalize_<N>_steps.pkl every train.checkpoint_freq steps
    progress.csv        SB3 training log         monitor/           per-env episode logs (score, level, ...)
    evals/<N>.json      every evaluation suite at timestep N (every eval.freq steps and at the end)
    eval_history.csv    one row per evaluation, columns <suite>_<metric>
    train_summary.json  wall time, throughput, final evaluation per suite, first timestep with a level cleared"""
import argparse, csv, hashlib, json, os, platform, subprocess, sys, time

from skillforge import config as config_mod
from skillforge.envs import make_vec_env, normalize
from skillforge.metrics import RELIABLE_COMPLETION, RELIABLE_MIN_EPISODES, reliable
from skillforge.evaluate import evaluate_model, history_header, history_row, make_eval_envs, result_record, write_new

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _git(*args):
    r = subprocess.run(["git", "-C", ROOT, *args], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


def _sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def run_metadata(cfg):
    import gymnasium, numpy, stable_baselines3, torch
    from pacman_gym.build import LIB
    return {
        "git_commit": _git("rev-parse", "HEAD"), "git_dirty": bool(_git("status", "--porcelain")),
        "python": sys.version.split()[0], "platform": platform.platform(),
        "torch": torch.__version__, "torch_threads": torch.get_num_threads(), "stable_baselines3": stable_baselines3.__version__,
        "gymnasium": gymnasium.__version__, "numpy": numpy.__version__,
        "native_library_sha256": _sha256(LIB),
        "config_hash": config_mod.config_hash(cfg), "shared_config_hash": config_mod.shared_hash(cfg),
        "training_hash": config_mod.training_hash(cfg), "eval_hash": config_mod.eval_hash(cfg),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


def make_callbacks(cfg, run_dir):
    from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
    from stable_baselines3.common.vec_env import sync_envs_normalization

    class PeriodicEval(BaseCallback):
        """Run every evaluation suite every eval.freq steps and at the end of training. Each evaluation copies
        the current normalization statistics into frozen eval envs and runs under an isolated RNG state, so it
        matches a later evaluation of the saved checkpoint and does not change training."""

        def __init__(self):
            super().__init__()
            self.freq = cfg["eval"]["freq"]
            self.next_eval = self.freq
            self.path = os.path.join(run_dir, "eval_history.csv")
            self.eval_seconds = 0.0
            self.last_timesteps = None
            self.last_results = None
            self.first_completion = {s["name"]: None for s in cfg["eval"]["suites"]}   # any episode cleared a level
            self.first_reliable = {s["name"]: None for s in cfg["eval"]["suites"]}     # metrics.reliable()

        def _init_callback(self):
            self.envs = make_eval_envs(cfg)
            self.t0 = time.perf_counter()
            with open(self.path, "w", newline="") as f:
                csv.writer(f).writerow(history_header(cfg))

        def _on_step(self):
            if self.num_timesteps >= self.next_eval:
                while self.next_eval <= self.num_timesteps:
                    self.next_eval += self.freq
                self._evaluate()
            return True

        def _on_training_end(self):
            # Periodic evaluations (and checkpoints) happen during rollout collection, before that rollout's
            # gradient update, so the final model always gets its own evaluation.
            self._evaluate(label="final")
            for v in self.envs.values():
                v.close()

        def _evaluate(self, label=None):
            t = time.perf_counter()
            for v in self.envs.values():
                sync_envs_normalization(self.training_env, v)
            results = evaluate_model(self.model, cfg, self.envs)
            self.eval_seconds += time.perf_counter() - t
            label = label or str(self.num_timesteps)
            write_new(os.path.join(run_dir, "evals", f"{label}.json"),
                      result_record(cfg, "ppo", results, run=run_dir, timesteps=self.num_timesteps))
            with open(self.path, "a", newline="") as f:
                csv.writer(f).writerow(history_row(cfg, label, self.num_timesteps, round(time.perf_counter() - self.t0, 1), results))
            for name, r in results.items():
                s = r["summary"]
                self.logger.record(f"eval/{name}_score", s["score"]["mean"])
                self.logger.record(f"eval/{name}_levels_cleared", s["levels_cleared"]["mean"])
                self.logger.record(f"eval/{name}_first_level_fraction", s["first_level_fraction"]["mean"])
                if self.first_completion[name] is None and s["completion_rate"] > 0:
                    self.first_completion[name] = self.num_timesteps
                if self.first_reliable[name] is None and reliable(s):
                    self.first_reliable[name] = self.num_timesteps
            self.last_timesteps, self.last_results = self.num_timesteps, results

    n_envs = cfg["train"]["n_envs"]
    checkpoints = CheckpointCallback(save_freq=max(cfg["train"]["checkpoint_freq"] // n_envs, 1),
                                     save_path=os.path.join(run_dir, "checkpoints"), name_prefix="model",
                                     save_vecnormalize=True)
    return checkpoints, PeriodicEval()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--arm", default="standard")
    p.add_argument("--seed", type=int, required=True, help="must be listed in train.seeds")
    p.add_argument("--timesteps", type=int, help="override train.total_timesteps (smoke tests); recorded in the run")
    p.add_argument("--run-dir", help="output directory (default runs/<name>/<arm>/seed<N>)")
    a = p.parse_args(argv)

    cfg = config_mod.load_config(a.config, a.arm)
    if a.seed not in cfg["train"]["seeds"]:
        p.error(f"seed {a.seed} is not in train.seeds {cfg['train']['seeds']}; every arm must use the same seeds")
    suffix = ""
    if a.timesteps:
        cfg["train"]["total_timesteps"] = a.timesteps
        cfg["overrides"] = {"total_timesteps": a.timesteps}
        suffix = f"_t{a.timesteps}"
    run_dir = a.run_dir or os.path.join(ROOT, "runs", cfg["name"], a.arm, f"seed{a.seed}{suffix}")
    if os.path.isdir(run_dir) and os.listdir(run_dir):
        p.error(f"{run_dir} already exists; remove it or pass --run-dir")
    os.makedirs(run_dir, exist_ok=True)
    cfg["seed"] = a.seed

    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import CallbackList
    from stable_baselines3.common.logger import configure

    meta = run_metadata(cfg)
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    with open(os.path.join(run_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    venv = normalize(make_vec_env(cfg, cfg["train"]["n_envs"], monitor_dir=os.path.join(run_dir, "monitor")), cfg)
    model = PPO("MultiInputPolicy", venv, seed=a.seed, device="cpu", verbose=0,
                policy_kwargs=dict(net_arch=cfg["policy"]["net_arch"]), **cfg["ppo"])
    model.set_logger(configure(run_dir, ["stdout", "csv"]))
    checkpoints, evaluator = make_callbacks(cfg, run_dir)

    t0 = time.perf_counter()
    model.learn(total_timesteps=cfg["train"]["total_timesteps"], callback=CallbackList([checkpoints, evaluator]))
    wall = time.perf_counter() - t0

    model.save(os.path.join(run_dir, "model.zip"))
    model.get_vec_normalize_env().save(os.path.join(run_dir, "vecnormalize.pkl"))
    venv.close()

    steps = int(model.num_timesteps)
    summary = {
        "total_timesteps": steps, "wall_seconds": round(wall, 1),
        "steps_per_second": round(steps / wall, 1),
        "steps_per_second_excluding_eval": round(steps / max(wall - evaluator.eval_seconds, 1e-9), 1),
        "eval_seconds": round(evaluator.eval_seconds, 1),
        "first_completion_timesteps": evaluator.first_completion,
        "first_reliable_completion_timesteps": evaluator.first_reliable,
        "reliable_completion_definition": {"completion_rate_at_least": RELIABLE_COMPLETION, "min_episodes": RELIABLE_MIN_EPISODES},
        "final_eval": {name: r["summary"] for name, r in evaluator.last_results.items()},
    }
    with open(os.path.join(run_dir, "train_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"done: {steps} steps in {wall:.0f}s ({summary['steps_per_second']} steps/s) -> {run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
