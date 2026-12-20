"""Train PPO (Stable-Baselines3, MultiInputPolicy, CPU) on features_v2 with a configurable reward objective.

    python -m skillforge.train                                     # configs/default.toml: score objective, 1M steps, seed 1
    python -m skillforge.train --objective speedrun --timesteps 3000000 --seed 2 --noop-max 30
    python -m skillforge.train --set ppo.ent_coef=0.02 --set reward.presets.speedrun.pellet=5 --name my_run
    python -m skillforge.train --mask stationary        # MaskablePPO with the stationary-only action mask
    python -m skillforge.train --live                   # also write live.json for the Lab's Runs page (skillforge.live)

Writes runs/<name>/ (default name <objective>_<budget>_seed<N>, never overwritten):
    config.json         resolved config, including the effective reward weights
    meta.json           git commit, package versions, native library hash, training_hash, eval_hash, seed
    model.zip           final model                 checkpoints/   model_<N>_steps.zip every train.checkpoint_freq steps
    progress.csv        SB3 training log            monitor/       per-env training episodes (reward, score, level, ...)
    evals.jsonl         one evaluation record per line (every eval.freq steps and the final model)
    eval_history.csv    one row per evaluation, columns <suite>_<metric>
    train_summary.json  wall time, throughput, final evaluation, first level clears in evaluation and in training
    live.json           with --live only: a snapshot of every training env, replaced a few times per second"""
import argparse, csv, glob, hashlib, json, os, sys, time

from skillforge import config as config_mod, curriculum, experiment_meta, lifecycle as lifecycle_mod, lineage as lineage_mod, normalization
from skillforge import cli_util
from skillforge.envs import make_training_env
from skillforge.evaluate import (algorithm, checkpoint_provenance, close_all, evaluate_model, history_header, history_row, make_eval_envs,
                                 print_results, record)
from skillforge.metrics import reliable

ROOT = config_mod.ROOT


def _version(package):
    from importlib.metadata import version
    return version(package)


def run_metadata(cfg):
    import gymnasium, numpy, stable_baselines3, torch
    from pacman_gym.env import lib_path_for
    cm = config_mod.collision_mode(cfg)
    with open(lib_path_for(cm), "rb") as f:
        lib_hash = hashlib.sha256(f.read()).hexdigest()
    # general fields (experiment_type, author, started, git_commit, git_dirty, python, platform, cpu_count) are shared with discovery
    # run.json (skillforge.experiment_meta.general, docs/lab-interface.md, Metadata contract); experiment_type, author and cpu_count are absent in older runs
    return {
        **experiment_meta.general(experiment_meta.experiment_type(cfg)),
        "torch": torch.__version__, "torch_threads": torch.get_num_threads(),
        "stable_baselines3": stable_baselines3.__version__, "gymnasium": gymnasium.__version__, "numpy": numpy.__version__,
        "native_library_sha256": lib_hash,
        **({"collision_mode": cm} if cm != "legacy" else {}),
        "seed": cfg["train"]["seed"], "objective": cfg["reward"]["objective"],
        "action_mask": config_mod.mask_mode(cfg), "algorithm": algorithm(cfg).__name__,
        "sb3_contrib": _version("sb3_contrib") if config_mod.mask_mode(cfg) != "none" else None,
        "training_hash": config_mod.training_hash(cfg), "eval_hash": config_mod.eval_hash(cfg),
        # the reward this run optimised: preset, customised terms, optional terms and their definitions (skillforge/rewards.py); not hashed
        "reward_configuration": config_mod.reward_record(cfg),
        **({"init_model": {"path": cfg["train"]["init_model"], "sha256": config_mod.file_sha256(cfg["train"]["init_model"])}}
           if cfg["train"].get("init_model") else {}),
        # curriculum runs only (skillforge/curriculum.py): the training start states' composition; evaluation is unaffected
        **({"curriculum": curriculum.summary(cfg["curriculum"], cfg["env"]["frame_skip"], collision_mode=cm)} if cfg.get("curriculum") else {}),
    }


def training_level_clears(run_dir, n_envs):
    """Training episodes from the Monitor logs. Vector envs step in lockstep, so an episode that ends after an
    env's k-th step ends at training timestep k * n_envs."""
    episodes, clears, by_start = 0, [], {}
    for path in sorted(glob.glob(os.path.join(run_dir, "monitor", "*.monitor.csv"))):
        with open(path) as f:
            next(f)                                     # '#{"t_start": ..., "env_id": ...}'
            steps = 0
            for row in csv.DictReader(f):
                steps += int(row["l"])
                episodes += 1
                start = int(float(row.get("start_level") or 0))          # curriculum runs: the level the episode started on
                cleared = int(float(row["level"])) - start
                if "curriculum_start" in row:
                    b = by_start.setdefault(row["curriculum_start"], {"episodes": 0, "episodes_clearing_a_level": 0, "levels_cleared": 0})
                    b["episodes"] += 1
                    b["episodes_clearing_a_level"] += cleared > 0
                    b["levels_cleared"] += cleared
                if cleared > 0:
                    clears.append({"timesteps": steps * n_envs, "levels_cleared": cleared, "score": int(float(row["score"]))})
    out = {"episodes": episodes, "episodes_clearing_a_level": len(clears), "level_clears": sorted(clears, key=lambda c: c["timesteps"])}
    if by_start:                                       # curriculum runs only: training episodes reported per start stage
        out["by_curriculum_start"] = by_start
    return out


def make_evaluator(cfg, run_dir, *, defer_final=False):
    from stable_baselines3.common.callbacks import BaseCallback

    class PeriodicEval(BaseCallback):
        """Evaluate every eval.freq steps and the final model. Evaluation envs are separate and every suite runs
        under an isolated RNG state, so evaluating does not change training and matches a later evaluation of the
        saved checkpoint."""

        def __init__(self):
            super().__init__()
            self.next_eval = cfg["eval"]["freq"]
            self.eval_seconds = 0.0
            self.first_completion = {s["name"]: None for s in cfg["eval"]["suites"]}
            self.first_reliable = {s["name"]: None for s in cfg["eval"]["suites"]}
            self.final = None
            self._finalized = False

        def _init_callback(self):
            self.envs = make_eval_envs(cfg)
            self.t0 = time.perf_counter()
            with open(os.path.join(run_dir, "eval_history.csv"), "w", newline="") as f:
                csv.writer(f).writerow(history_header(cfg))

        def _on_step(self):
            if self.num_timesteps >= self.next_eval:
                while self.next_eval <= self.num_timesteps:
                    self.next_eval += cfg["eval"]["freq"]
                self.evaluate(str(self.num_timesteps))
            return True

        def _on_training_end(self):
            if not defer_final:
                self.finalize()

        def finalize(self):
            """Evaluate the final model (after model.zip and normalization have been saved when defer_final=True)
            and close the evaluation environments."""
            if self._finalized:
                return self.final
            self._finalized = True
            try:
                # periodic evaluations happen during rollout collection, before that rollout's gradient update,
                # so the final model always gets its own evaluation
                self.final = self.evaluate("final")
            finally:
                close_all(self.envs)
            return self.final

        def evaluate(self, label):
            from skillforge.skills.hybrid_env import collect_telemetry, reset_telemetry
            for venv in self.envs.values():
                reset_telemetry(venv)                     # evaluation telemetry covers this evaluation only
            t = time.perf_counter()
            results = evaluate_model(self.model, cfg, self.envs)
            self.eval_seconds += time.perf_counter() - t
            tele = {name: collect_telemetry(venv) for name, venv in self.envs.items()}
            if any(v is not None for v in tele.values()):         # hybrid run: what the policy selected, what was available, how long it kept a skill
                with open(os.path.join(run_dir, "hybrid_eval.jsonl"), "a") as f:
                    f.write(json.dumps({"label": label, "timesteps": self.num_timesteps, "suites": tele}) + "\n")
            ckpt = None if label == "final" else int(self.num_timesteps)
            mp = checkpoint_provenance(run_dir, checkpoint=ckpt, in_memory=False)
            eval_lin = lineage_mod.for_run(run_dir, checkpoint=ckpt, current_steps=int(self.num_timesteps))
            with open(os.path.join(run_dir, "evals.jsonl"), "a") as f:
                f.write(json.dumps(record(cfg, "ppo", results, label=label, timesteps=self.num_timesteps,
                                          lineage=eval_lin, model_provenance=mp)) + "\n")
            with open(os.path.join(run_dir, "eval_history.csv"), "a", newline="") as f:
                csv.writer(f).writerow(history_row(cfg, label, self.num_timesteps, round(time.perf_counter() - self.t0, 1), results))
            for name, r in results.items():
                s = r["summary"]
                self.logger.record(f"eval/{name}_score", s["score"]["mean"])
                self.logger.record(f"eval/{name}_first_level_fraction", s["first_level_fraction"]["mean"])
                if self.first_completion[name] is None and s["completion_rate"] > 0:
                    self.first_completion[name] = self.num_timesteps
                if self.first_reliable[name] is None and reliable(s):
                    self.first_reliable[name] = self.num_timesteps
            print_results(f"[{self.num_timesteps}]" if label != "final" else f"[final {self.num_timesteps}]", results)
            return results

    return PeriodicEval()


EXPERIMENTS_DIR = os.path.join(ROOT, "configs", "experiments")
EXPERIMENT_FORMAT = "skillforge-run-config/1"          # the Lab's saved-configuration format (lab/server.py SAVED_FORMAT)


def load_experiment(name, directory=None):
    """A saved configuration (configs/experiments/<name>.json): {objective, timesteps, seed, sets}. Raises ValueError when missing or malformed."""
    import re
    if not re.match(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$", name or ""):
        raise ValueError(f"bad experiment name {name!r}")
    path = os.path.join(directory or EXPERIMENTS_DIR, f"{name}.json")
    if not os.path.exists(path):
        raise ValueError(f"no saved configuration {path}")
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    if d.get("format") != EXPERIMENT_FORMAT or d.get("objective") not in config_mod.OBJECTIVES:
        raise ValueError(f"{path} is not a {EXPERIMENT_FORMAT} file with a known objective")
    return {"objective": d["objective"], "timesteps": int(d["timesteps"]), "seed": int(d["seed"]), "sets": [str(s) for s in d.get("sets") or []]}


def _skill_obs_meta(space, cfg):
    """What the skill-aware observation key holds, so a checkpoint is tied to its layout (skills/hybrid_env.py SKILL_OBS_*)."""
    from skillforge.skills import hybrid_env as he
    outcomes = bool(cfg["hybrid"].get("skill_obs_outcomes"))
    per = ["available"] + [f"action_{i}" for i in range(5)] + ([f"{f}/{s:g}" for f, s in he.SKILL_OBS_OUTCOME_FIELDS] if outcomes else [])
    return {"key": he.SKILL_OBS_KEY, "size": he.skill_obs_size(space, outcomes), "per_skill": per, "outcomes": outcomes,
            "skills": [space.action_name(space.n_primitive + k) for k in range(space.n_skills)],
            "note": "observation only: the policy selects skills itself; no reward or rule favours them"}


def StepCheckpoint(freq, path):
    """checkpoints/model_<N>_steps.zip each time the run passes a multiple of `freq` ENVIRONMENT steps (multi-step hybrid PPO, where one callback
    call is one decision of up to K steps; N is the environment step count at the save)."""
    from stable_baselines3.common.callbacks import BaseCallback

    class _StepCheckpoint(BaseCallback):
        def __init__(self):
            super().__init__()
            self.next = freq

        def _on_step(self):
            if self.num_timesteps >= self.next:
                while self.next <= self.num_timesteps:
                    self.next += freq
                os.makedirs(path, exist_ok=True)
                checkpoint = os.path.join(path, f"model_{self.num_timesteps}_steps.zip")
                self.model.save(checkpoint)
                normalization.save(self.model, checkpoint)
            return True

    return _StepCheckpoint()


def default_name(cfg):
    n = cfg["train"]["total_timesteps"]
    budget = f"{n / 1e6:g}M" if n >= 1_000_000 else f"{n / 1e3:g}k"
    noop = f"_noop{cfg['env']['noop_max']}" if cfg["env"]["noop_max"] else ""
    mask = "" if config_mod.mask_mode(cfg) == "none" else f"_mask{config_mod.mask_mode(cfg)}"
    return f"{cfg['reward']['objective']}_{budget}{noop}{mask}_seed{cfg['train']['seed']}"


def train(cfg, run_dir, live_hz=None):
    """Train one run of a resolved config into run_dir (must be new or empty). Returns the training summary.
    live_hz: write runs/<name>/live.json this many times per second (skillforge.live); None = no live view.
    The live view does not change training, so it is not part of the config or its hashes."""
    from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback
    from stable_baselines3.common.logger import configure

    if os.path.isdir(run_dir) and os.listdir(run_dir):
        raise FileExistsError(f"{run_dir} already exists; choose another --name")
    os.makedirs(run_dir, exist_ok=True)
    lifecycle_mod.write_state(run_dir, kind="ppo", status="running", stage="setup")
    venv = None
    model = None
    evaluator = None
    logger_closed = False
    venv_closed = False
    try:
        with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)
        with open(os.path.join(run_dir, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(run_metadata(cfg), f, indent=2)

        t = cfg["train"]
        venv = make_training_env(cfg, monitor_dir=os.path.join(run_dir, "monitor"))
        norm_init = normalization.restore(venv, t["init_model"], cfg) if t.get("init_model") else {"status": "fresh" if venv.norm_reward else "disabled"}
        model = algorithm(cfg)("MultiInputPolicy", venv, seed=t["seed"], device="cpu", verbose=0,
                               policy_kwargs=dict(net_arch=cfg["policy"]["net_arch"]), **cfg["ppo"])
        model.set_logger(configure(run_dir, ["csv"]))
        if t.get("init_model"):                       # warm start (e.g. a planner-cloned policy, diagnostics/planner_bc.py): policy and value weights only
            src = algorithm(cfg).load(t["init_model"], device="cpu")
            model.policy.load_state_dict(src.policy.state_dict())
            del src
        from skillforge.skills.hybrid_env import collect_telemetry, hybrid_wrappers
        hybrids = hybrid_wrappers(venv)
        meta_path = os.path.join(run_dir, "meta.json")
        if hybrids:                                   # hybrid run: tie the checkpoint to the exact skills and action mapping it trains with
            with open(meta_path, encoding="utf-8") as f:
                meta = json.load(f)
            meta["hybrid"] = hybrids[0].space.training_metadata()
            if config_mod.option_steps(cfg) > 1:                       # multi-step hybrid PPO: how a selection executes (absent for single-step runs)
                from skillforge.skills.option_ppo import OPTION_PPO_VERSION
                from skillforge.skills.options import VERSION as OPTION_VERSION
                meta["hybrid"]["steps_per_selection"] = "variable"
                meta["hybrid"]["options"] = {"max_option_steps": config_mod.option_steps(cfg), "semantics": OPTION_VERSION, "trainer": OPTION_PPO_VERSION,
                                             "timesteps": "primitive environment steps", "gamma": cfg["ppo"]["gamma"]}
            meta["timer_features"] = bool(cfg.get("features", {}).get("timers"))
            if cfg["hybrid"].get("skill_obs"):                            # only runs that use the option carry the key
                meta["skill_obs"] = _skill_obs_meta(hybrids[0].space, cfg)
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2)
        elif cfg.get("hybrid", {}).get("availability_only"):          # information control: skills observed, not selectable
            with open(meta_path, encoding="utf-8") as f:
                meta = json.load(f)
            meta["skill_availability_features"] = {"manifest": cfg["hybrid"]["manifest"], "allow_experimental": bool(cfg["hybrid"].get("allow_experimental"))}
            if cfg["hybrid"].get("skill_obs"):
                from skillforge.skills.hybrid_env import build_space
                meta["skill_obs"] = _skill_obs_meta(build_space(cfg), cfg)
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2)
        with open(meta_path, encoding="utf-8") as f:
            meta_cur = json.load(f)
        meta_cur["lineage"] = lineage_mod.for_training_cfg(cfg, run_dir, current_steps=None, meta=meta_cur)
        meta_cur["reward_normalization"] = {"enabled": venv.norm_reward, "gamma": venv.gamma, "clip_reward": venv.clip_reward,
                                            "epsilon": venv.epsilon, "initialization": norm_init}
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta_cur, f, indent=2)
        if config_mod.option_steps(cfg) > 1:          # decisions are not environment steps: checkpoint by environment steps
            checkpoints = StepCheckpoint(t["checkpoint_freq"], os.path.join(run_dir, "checkpoints"))
        else:
            checkpoints = CheckpointCallback(save_freq=max(t["checkpoint_freq"] // t["n_envs"], 1),
                                             save_path=os.path.join(run_dir, "checkpoints"), name_prefix="model", save_vecnormalize=venv.norm_reward)
        evaluator = make_evaluator(cfg, run_dir, defer_final=True)
        callbacks = [checkpoints, evaluator]
        if live_hz:
            from skillforge.live import LiveView
            callbacks.append(LiveView(run_dir, live_hz, total_timesteps=t["total_timesteps"]))

        lifecycle_mod.write_state(run_dir, kind="ppo", status="running", stage="setup", stage_status="completed")
        lifecycle_mod.write_state(run_dir, kind="ppo", status="running", stage="training")
        t0 = time.perf_counter()
        model.learn(total_timesteps=t["total_timesteps"], callback=CallbackList(callbacks))
        final_model_path = os.path.join(run_dir, "model.zip")
        model.save(final_model_path)
        normalization.save(model, final_model_path)
        lifecycle_mod.write_state(run_dir, kind="ppo", status="running", stage="training", stage_status="completed")
        lifecycle_mod.write_state(run_dir, kind="ppo", status="running", stage="evaluation")
        evaluator.finalize()
        lifecycle_mod.write_state(run_dir, kind="ppo", status="running", stage="evaluation", stage_status="completed")
        wall = time.perf_counter() - t0
        model.logger.close()                          # releases progress.csv (an open handle blocks moving or removing the run on Windows)
        logger_closed = True
        hybrid_training = collect_telemetry(venv)
        venv.close()
        venv_closed = True

        steps = int(model.num_timesteps)
        if hybrid_training is not None:
            with open(os.path.join(run_dir, "hybrid_telemetry.json"), "w", encoding="utf-8") as f:
                json.dump(hybrid_training, f, indent=2)
        with open(meta_path, encoding="utf-8") as f:
            meta_final = json.load(f)
        final_lineage = lineage_mod.for_training_cfg(cfg, run_dir, current_steps=steps, meta=meta_final)
        meta_final["lineage"] = final_lineage
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta_final, f, indent=2)
        summary = {
            "total_timesteps": steps, "wall_seconds": round(wall, 1), "steps_per_second": round(steps / wall, 1),
            "steps_per_second_excluding_eval": round(steps / max(wall - evaluator.eval_seconds, 1e-9), 1),
            "eval_seconds": round(evaluator.eval_seconds, 1),
            "first_eval_completion_timesteps": evaluator.first_completion,
            "first_eval_reliable_completion_timesteps": evaluator.first_reliable,
            "training_episodes": training_level_clears(run_dir, t["n_envs"]),
            "final_eval": {name: r["summary"] for name, r in evaluator.final.items()},
            "hybrid_training": hybrid_training,        # None for a standard run
            "lineage": final_lineage,
        }
        with open(os.path.join(run_dir, "train_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        lifecycle_mod.write_state(run_dir, kind="ppo", status="completed", stage="completed")
        print(f"done: {steps} steps in {wall:.0f}s ({summary['steps_per_second']} steps/s) -> {run_dir}")
        return summary
    except KeyboardInterrupt:
        lifecycle_mod.mark_terminal_if_running(run_dir, "cancelled", error="interrupted by user (KeyboardInterrupt)")
        raise
    except BaseException as exc:
        lifecycle_mod.mark_terminal_if_running(run_dir, "failed", error=str(exc))
        raise
    finally:
        if evaluator is not None and not evaluator._finalized and hasattr(evaluator, "envs"):
            try:
                close_all(evaluator.envs)
            except Exception:
                pass
        if model is not None and not logger_closed:
            logger = getattr(model, "logger", None)
            if logger is not None:
                try:
                    logger.close()
                except Exception:
                    pass
        if venv is not None and not venv_closed:
            try:
                venv.close()
            except Exception:
                pass


def main(argv=None):
    p = arg_parser()
    a = p.parse_args(argv)
    if a.experiment:
        try:
            exp = load_experiment(a.experiment)
        except ValueError as e:
            p.error(str(e))
        # the saved configuration first, then anything given on the command line (explicit flags win, as with --set)
        a.sets = list(exp["sets"]) + list(a.sets)
        a.objective = a.objective or exp["objective"]
        a.timesteps = a.timesteps if a.timesteps is not None else exp["timesteps"]
        seed_changed = a.seed is not None and a.seed != exp["seed"]
        a.seed = a.seed if a.seed is not None else exp["seed"]
        a.name = a.name or (f"{a.experiment}_seed{a.seed}" if seed_changed else a.experiment)
    sets = config_mod.cli_sets(a.sets, a.objective, a.timesteps, a.seed, a.noop_max, a.mask)
    cfg = config_mod.load_config(a.config, sets)
    run_dir = a.run_dir or os.path.join(ROOT, "runs", a.name or default_name(cfg))
    if a.live and not a.live_hz > 0:
        p.error("--live-hz must be > 0")
    if a.torch_threads is not None:
        import torch
        torch.set_num_threads(int(a.torch_threads))
    train(cfg, run_dir, live_hz=a.live_hz if a.live else None)
    return 0


def arg_parser():
    """The command line of `python -m skillforge.train` (also read by tests that check saved Lab configurations against it)."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", help="TOML config (default configs/default.toml)")
    p.add_argument("--objective", choices=config_mod.OBJECTIVES, help="reward objective (reward.objective)")
    p.add_argument("--timesteps", type=cli_util.positive_int, help="training budget (train.total_timesteps)")
    p.add_argument("--seed", type=cli_util.nonneg_int, help="train.seed")
    p.add_argument("--noop-max", type=cli_util.nonneg_int, help="random no-op starts during training (env.noop_max)")
    p.add_argument("--mask", choices=config_mod.MASK_MODES, help="action mask (mask.mode): none = PPO, stationary = MaskablePPO")
    p.add_argument("--set", dest="sets", action="append", default=[], metavar="KEY=VALUE",
                   help="override any config value, e.g. ppo.ent_coef=0.02 (repeatable)")
    p.add_argument("--experiment", metavar="NAME",
                   help="start from a saved configuration configs/experiments/NAME.json (the Lab's 'Start from' list); other flags override it")
    p.add_argument("--name", help="run name (directory under runs/)")
    p.add_argument("--run-dir", help="explicit output directory (overrides --name)")
    p.add_argument("--live", action="store_true", help="write runs/<name>/live.json for the Lab's Runs page")
    p.add_argument("--live-hz", type=cli_util.positive_float, default=10.0, help="live.json updates per second with --live (default 10)")
    p.add_argument("--torch-threads", type=cli_util.positive_int, default=None, help="override PyTorch CPU thread count (recorded in meta.json; e.g. 1 speeds up hybrid rollouts)")
    return p


if __name__ == "__main__":
    sys.exit(cli_util.run(main, "python -m skillforge.train"))
