"""Evaluate a trained run (final model or a checkpoint) or a reference policy on the evaluation suites.

    python -m skillforge.evaluate runs/<run>                          # final model
    python -m skillforge.evaluate runs/<run> --checkpoint 500000
    python -m skillforge.evaluate --reference pathfinding             # or random; uses configs/default.toml

Each suite fixes the start (noop_max), whether PPO actions are argmax (deterministic) or sampled, and the number of
episodes. Every suite seeds its env with eval.seed and runs under its own seeded RNG state, so results are
reproducible and evaluating during training does not change the training run. Metrics come from the game itself
(skillforge.metrics), never from the training reward.

Results are saved as runs/<run>/eval_<label>.json or runs/references/<eval_hash>/<policy>.json and never
overwritten. Each record carries the training_hash and eval_hash (skillforge.config)."""
import argparse, contextlib, glob, json, os, random, re, sys, time, uuid, zipfile
import numpy as np
from stable_baselines3.common.vec_env import VecEnvWrapper

from skillforge import config as config_mod
from skillforge import cli_util
from skillforge.config import mask_mode
from skillforge.envs import base_env, make_vec_env, raw_observation, vec_action_masks
from skillforge.masking import stood_still
from skillforge.metrics import EpisodeTracker, summarize

ROOT = config_mod.ROOT
HISTORY_METRICS = ["score", "score_std", "score_max", "levels_cleared", "completion_rate", "first_level_fraction",
                   "first_level_fraction_max", "pellets_per_level", "deaths", "steps", "first_level_clear_ticks",
                   "stationary_pct", "longest_stop", "stall_deaths"]


def reset_info(venv, index=0):
    """The info returned by the latest reset of env `index`. VecEnvWrappers keep their own, never-filled
    reset_infos list, so read it from the innermost VecEnv (which also refreshes it on auto-reset)."""
    while isinstance(venv, VecEnvWrapper):
        venv = venv.venv
    return venv.reset_infos[index]


def run_episodes(venv, act, episodes, seed, progress=None):
    """Play `episodes` episodes on a 1-env VecEnv. act(obs) -> np.ndarray of shape (1,)."""
    venv.seed(seed)
    obs = venv.reset()
    tracker = EpisodeTracker(reset_info(venv))
    inner = venv
    while isinstance(inner, VecEnvWrapper):
        inner = inner.venv
    env = inner.envs[0]
    raw = raw_observation(env)
    results = []
    while len(results) < episodes:
        obs, _, dones, infos = venv.step(act(obs))
        # on the last step of an episode the env has already been reset, so its stop state is not read
        new = raw_observation(env)
        tracker.update(infos[0], stopped=not dones[0] and stood_still(raw, new))
        raw = new
        if dones[0]:
            m = tracker.finish(infos[0], infos[0].get("TimeLimit.truncated", False))
            results.append(m)
            if progress is not None:
                print(progress.update(1, detail=f"score={m['score']} levels={m['levels_cleared']} steps={m['steps']}"), flush=True)
            tracker = EpisodeTracker(reset_info(venv))
    return results


def run_episodes_with_recording(venv, model, cfg, episodes, seed, deterministic, progress=None):
    """Play `episodes` episodes with single-pass policy+telemetry recording so a verified replay can be saved
    without re-evaluating the suite. Returns (metrics_list, recorded_episodes_list)."""
    from skillforge import replay as replay_mod
    from skillforge.skills.hybrid_env import find_hybrid
    mode = mask_mode(cfg)
    model.policy.set_training_mode(False)
    inner = venv
    while isinstance(inner, VecEnvWrapper):
        inner = inner.venv
    env = inner.envs[0]
    hybrid_env = find_hybrid(env)
    hybrid = hybrid_env is not None
    multi = hybrid and config_mod.option_steps(cfg) > 1
    venv.seed(seed)
    obs = venv.reset()
    results, recorded = [], []
    while len(results) < episodes:
        info0 = reset_info(venv)
        tracker = EpisodeTracker(info0)
        ep = {"noop_start": int(info0["noop_start"]), "actions": [], "telemetry": {"action_probs": [], "value": []}}
        if mode != "none":
            ep["telemetry"]["action_mask"] = []
        if hybrid:
            ep["telemetry"]["decisions"] = []
        if multi:
            ep["telemetry"]["option_step"] = []
            ep["telemetry"]["option_end"] = []
        raw = raw_observation(env)
        while True:
            action, probs, value, mask = replay_mod.policy_step_with_telemetry(model, obs, mode, venv, deterministic)
            ep["telemetry"]["action_probs"].append([round(float(p), 4) for p in probs])
            ep["telemetry"]["value"].append(round(float(value), 4))
            if mask is not None:
                ep["telemetry"]["action_mask"].append(replay_mod.mask_bits(mask[0]))
            executed = int(action[0])
            if hybrid:
                ep["telemetry"]["decisions"].append(executed)
                executed = int(hybrid_env._resolution.resolve(executed).primitive_action)
            obs, _, dones, infos = venv.step(action)
            new = raw_observation(env)
            tracker.update(infos[0], stopped=not dones[0] and stood_still(raw, new))
            if hybrid and int(infos[0]["primitive_action"]) != executed:
                raise RuntimeError(f"hybrid step {len(ep['actions'])}: resolved primitive {executed}, environment executed {infos[0]['primitive_action']}")
            ep["actions"].append(executed)
            if multi:
                steps = [int(a) for a in infos[0]["option_actions"]]
                tel = ep["telemetry"]
                for j, a in enumerate(steps):
                    if j:
                        ep["actions"].append(a)
                        for name in ("action_probs", "value", "action_mask", "decisions"):
                            if name in tel:
                                tel[name].append(tel[name][-1])
                    tel["option_step"].append(j)
                    last_of_skill = j == len(steps) - 1 and infos[0].get("hybrid_kind") == "skill"
                    tel["option_end"].append((infos[0].get("option_reason") or "") if last_of_skill else "")
            raw = new
            if dones[0]:
                m = tracker.finish(infos[0], infos[0].get("TimeLimit.truncated", False))
                ep["metrics"] = m
                results.append(m)
                recorded.append(ep)
                if progress is not None:
                    print(progress.update(1, detail=f"score={m['score']} levels={m['levels_cleared']} steps={m['steps']}"), flush=True)
                break
    return results, recorded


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


def make_eval_envs(cfg):
    """One 1-env VecEnv per suite, with the suite's no-op starts."""
    return {s["name"]: make_vec_env(cfg, 1, noop_max=s["noop_max"]) for s in cfg["eval"]["suites"]}


def close_all(envs):
    for venv in envs.values():
        venv.close()


def evaluate_suites(cfg, envs, act_for_suite):
    """Run every suite. act_for_suite(suite, venv) -> act(obs). Returns {suite: {"summary", "episodes"}}."""
    ev, out = cfg["eval"], {}
    for s in ev["suites"]:
        venv = envs[s["name"]]
        with isolated_rng(ev["seed"]):
            eps = run_episodes(venv, act_for_suite(s, venv), s["episodes"], ev["seed"])
        out[s["name"]] = {"summary": summarize(eps), "episodes": eps}
    return out


def policy_act(model, cfg, venv, deterministic):
    """act(obs) for a trained model; masked runs (MaskablePPO) get the masks of venv's current observations."""
    mode = mask_mode(cfg)
    if mode == "none":
        return lambda obs: model.predict(obs, deterministic=deterministic)[0]
    return lambda obs: model.predict(obs, deterministic=deterministic, action_masks=vec_action_masks(venv, mode))[0]


def evaluate_model(model, cfg, envs):
    return evaluate_suites(cfg, envs, lambda s, venv: policy_act(model, cfg, venv, s["deterministic"]))


def reference_act(policy, venv, seed):
    if policy == "random":
        rng = np.random.default_rng(seed)
        return lambda obs: np.array([rng.integers(0, 5)])
    if policy == "pathfinding":
        env = base_env(venv)
        return lambda obs: np.array([env.baseline_action()])
    raise ValueError(policy)


def checkpoint_provenance(run_dir, checkpoint=None, *, in_memory=False, root=None):
    """Exact artifact identity of an evaluated policy: distinguishes a saved checkpoint on disk
    from an unsaved in-memory policy, and associates checkpoint-specific normalization statistics."""
    from skillforge import lineage as lineage_mod
    from skillforge import normalization as norm_mod

    path = model_path(run_dir, checkpoint)
    saved = (not in_memory) and os.path.isfile(path)
    return {
        "policy_source": "saved_checkpoint" if saved else "in_memory_policy",
        "checkpoint": "final" if checkpoint is None else int(checkpoint),
        "model_file": lineage_mod._rel(path, root=root) if saved else None,
        "model_sha256": lineage_mod._sha256(path) if saved else None,
        "model_bytes": os.path.getsize(path) if saved else None,
        "normalization": norm_mod.artifact_ref(path, root=root) if saved else None,
    }


EVAL_FILE_RE = re.compile(r"^eval_([A-Za-z0-9._-]+?)(?:__([A-Za-z0-9_-]+))?\.json$")


def new_evaluation_id():
    """Unique, time-sortable identifier for one evaluation record."""
    return f"{time.strftime('%Y%m%d-%H%M%S')}_{uuid.uuid4().hex[:8]}"


def standalone_eval_path(directory, stem, evaluation_id=None):
    """Non-overwriting path for a standalone evaluation JSON file.
    Uses `<stem>.json` when unused (preserving legacy naming), else `<stem>__<evaluation_id>.json`."""
    base = os.path.join(directory, f"{stem}.json")
    if not os.path.exists(base):
        return base
    eid = evaluation_id or new_evaluation_id()
    cand = os.path.join(directory, f"{stem}__{eid}.json")
    while os.path.exists(cand):
        cand = os.path.join(directory, f"{stem}__{new_evaluation_id()}.json")
    return cand


def list_standalone_evaluations(run_dir):
    """List all standalone eval_*.json files in `run_dir`, newest first, with provenance and suite summaries."""
    if not run_dir or not os.path.isdir(run_dir):
        return []
    out = []
    for fname in sorted(os.listdir(run_dir)):
        m = EVAL_FILE_RE.match(fname)
        if not m:
            continue
        fpath = os.path.join(run_dir, fname)
        if not os.path.isfile(fpath):
            continue
        try:
            with open(fpath, encoding="utf-8") as f:
                rec = json.load(f)
        except (OSError, ValueError):
            continue
        if not isinstance(rec, dict) or not isinstance(rec.get("suites"), dict):
            continue
        suites = {}
        for sname, sdata in rec["suites"].items():
            if isinstance(sdata, dict) and isinstance(sdata.get("summary"), dict):
                suites[sname] = sdata["summary"]
        mp = rec.get("model_provenance") if isinstance(rec.get("model_provenance"), dict) else None
        out.append({
            "file": fname,
            "evaluation_id": rec.get("evaluation_id") or m.group(2) or fname[:-5],
            "label": rec.get("label") or m.group(1),
            "timesteps": rec.get("timesteps"),
            "created": rec.get("created"),
            "policy": rec.get("policy"),
            "eval_hash": rec.get("eval_hash"),
            "training_hash": rec.get("training_hash"),
            "eval_protocol": rec.get("eval_protocol"),
            "model_provenance": mp,
            "suites": suites,
            "bytes": os.path.getsize(fpath),
        })
    out.sort(key=lambda r: (r.get("created") or "", r["file"]), reverse=True)
    return out


def record(cfg, policy, results, label=None, timesteps=None, lineage=None, model_provenance=None, evaluation_id=None):
    return {"evaluation_id": evaluation_id or new_evaluation_id(), "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "policy": policy, "label": label, "timesteps": timesteps, "action_mask": mask_mode(cfg) if policy == "ppo" else None,
            "training_hash": config_mod.training_hash(cfg), "eval_hash": config_mod.eval_hash(cfg),
            "eval_protocol": {k: v for k, v in cfg["eval"].items() if k != "freq"},
            **({"model_provenance": model_provenance} if model_provenance is not None else {}),
            **({"lineage": lineage} if lineage is not None else {}),
            "suites": results}


def history_header(cfg):
    return ["label", "timesteps", "wall_seconds"] + [f"{s['name']}_{m}" for s in cfg["eval"]["suites"] for m in HISTORY_METRICS]


def history_row(cfg, label, timesteps, wall, results):
    row = [label, timesteps, wall]
    for s in cfg["eval"]["suites"]:
        r = results[s["name"]]["summary"]
        first = r["first_level_clear_ticks"]
        row += [r["score"]["mean"], round(r["score"]["std"], 1), r["score"]["max"], r["levels_cleared"]["mean"],
                r["completion_rate"], round(r["first_level_fraction"]["mean"], 4), round(r["first_level_fraction"]["max"], 4),
                round(r["pellets_per_level"]["mean"], 1), r["deaths"]["mean"], r["steps"]["mean"], first["mean"] if first else "",
                round(r["stationary_pct"]["mean"], 2), r["longest_stop"]["max"], r["stall_deaths"]["mean"]]
    return row


def print_results(label, results):
    for name, r in results.items():
        s, t = r["summary"], r["summary"]["first_level_clear_ticks"]
        clear = f"{t['mean']:.0f}" if t else "-"
        print(f"{label} {name}: episodes={s['episodes']} score={s['score']['mean']:.0f} "
              f"pellet_fraction={s['first_level_fraction']['mean']:.3f} completion={s['completion_rate']:.2f} "
              f"clear_ticks={clear} deaths={s['deaths']['mean']:.2f} steps={s['steps']['mean']:.0f} "
              f"stationary={s['stationary_pct']['mean']:.1f}% longest_stop={s['longest_stop']['max']} "
              f"stall_deaths={s['stall_deaths']['mean']:.2f}", flush=True)


def write_new(path, obj):
    if os.path.exists(path):
        raise FileExistsError(f"{path} exists; results are never overwritten")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)


# ---- runs and checkpoints ---------------------------------------------------------------------------------------

def run_config(run_dir):
    with open(os.path.join(run_dir, "config.json")) as f:
        return json.load(f)


def model_path(run_dir, checkpoint=None):
    """checkpoint: None for the final model (model.zip), or the timestep of checkpoints/model_<N>_steps.zip."""
    if checkpoint is None:
        return os.path.join(run_dir, "model.zip")
    return os.path.join(run_dir, "checkpoints", f"model_{checkpoint}_steps.zip")


def list_checkpoints(run_dir):
    found = (re.fullmatch(r"model_(\d+)_steps\.zip", os.path.basename(p)) for p in glob.glob(os.path.join(run_dir, "checkpoints", "*.zip")))
    return sorted(int(m.group(1)) for m in found if m)


def algorithm(cfg):
    """PPO for unmasked runs, sb3_contrib's MaskablePPO for masked ones."""
    if mask_mode(cfg) == "none":
        from stable_baselines3 import PPO
        return PPO
    from skillforge.config import option_steps
    if option_steps(cfg) > 1:                       # multi-step hybrid PPO: duration-aware MaskablePPO (identical policy, SMDP targets)
        from skillforge.skills.option_ppo import OptionMaskablePPO
        return OptionMaskablePPO
    from sb3_contrib import MaskablePPO
    return MaskablePPO


def load_model(run_dir, checkpoint=None, training_env=None):
    path = model_path(run_dir, checkpoint)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found; checkpoints: {list_checkpoints(run_dir)}")
    cfg_path = os.path.join(run_dir, "config.json")
    cfg = run_config(run_dir) if os.path.exists(cfg_path) else {}
    if training_env is not None:
        from skillforge import normalization
        import warnings
        status = normalization.restore(training_env, path, cfg)
        if status["status"] == "unavailable":
            warnings.warn(status["reason"], RuntimeWarning, stacklevel=2)
    try:
        if training_env is not None:
            return algorithm(cfg).load(path, env=training_env, device="cpu")
        return algorithm(cfg).load(path, device="cpu")
    except (ValueError, EOFError, zipfile.BadZipFile) as e:          # Stable-Baselines3 reports a damaged zip as ValueError
        raise ModelLoadError(f"could not load the model {path}: the file is damaged or was not saved by SkillForge ({e})") from e


class ModelLoadError(OSError):
    """A model file exists but cannot be read (damaged, truncated, or not a Stable-Baselines3 model)."""


class ManifestMismatch(ValueError):
    pass


def verify_run_manifest(run_dir, cfg=None):
    """A hybrid run must be evaluated and replayed with exactly the manifest it was trained with: the manifest its config names must carry the
    manifest_hash that training recorded in meta.json (hybrid.manifest_hash). Returns that hash (None for a standard run). Raises ManifestMismatch
    on a different manifest; a run whose meta.json records no hash (none written before hybrid metadata existed) is allowed with a warning."""
    cfg = cfg if cfg is not None else run_config(run_dir)
    path = (cfg.get("hybrid") or {}).get("manifest")
    if not path:
        return None
    from skillforge.skills.library import load_manifest
    if not os.path.isabs(path) and not os.path.exists(path):
        path = os.path.join(ROOT, path)
    loaded = load_manifest(path)["manifest_hash"]
    meta_path = os.path.join(run_dir, "meta.json")
    recorded = None
    if os.path.exists(meta_path):
        with open(meta_path, encoding="utf-8") as f:
            recorded = ((json.load(f).get("hybrid") or {}).get("manifest_hash"))
    if recorded is None:
        print(f"warning: {run_dir}/meta.json records no hybrid.manifest_hash; the manifest {loaded[:16]} cannot be checked against training", file=sys.stderr)
        return loaded
    if recorded != loaded:
        raise ManifestMismatch(f"{run_dir} was trained with manifest {recorded[:16]}..., but its config now loads {loaded[:16]}... ({path}); "
                               "evaluation and replay need the exact manifest recorded at training")
    return loaded


def evaluate_run(run_dir, checkpoint=None, progress=False, record_replay=None, replay_select="auto"):
    """Evaluate a run's final model or checkpoint with the run's own evaluation protocol. Returns the record.
    When `record_replay` is a directory path, records one verified replay per suite inline during evaluation
    without re-evaluating the suite."""
    from skillforge.progress import ProgressReporter
    cfg = run_config(run_dir)
    verify_run_manifest(run_dir, cfg)
    model = load_model(run_dir, checkpoint)
    envs = make_eval_envs(cfg)
    recorded_paths = {}
    try:
        ev = cfg["eval"]
        total_eps = sum(int(s["episodes"]) for s in ev["suites"])
        reporter = ProgressReporter(total_eps, label="evaluate", unit="episodes") if progress else None
        results = {}
        for s in ev["suites"]:
            venv = envs[s["name"]]
            with isolated_rng(ev["seed"]):
                if record_replay:
                    eps, rec_eps = run_episodes_with_recording(venv, model, cfg, s["episodes"], ev["seed"], bool(s["deterministic"]), progress=reporter)
                else:
                    eps = run_episodes(venv, policy_act(model, cfg, venv, s["deterministic"]), s["episodes"], ev["seed"], progress=reporter)
                    rec_eps = None
            results[s["name"]] = {"summary": summarize(eps), "episodes": eps}
            if record_replay and rec_eps:
                from skillforge import replay as replay_mod
                idx = replay_mod.select(eps, replay_select)
                how_label = replay_mod.selection_label(replay_select, eps, idx)
                rep = replay_mod.replay_from_episode(
                    run_dir, cfg, rec_eps[idx], idx, int(model.num_timesteps), s["name"], how_label, checkpoint=checkpoint, title=""
                )
                rep["title"] = replay_mod.auto_title(rep)
                src = rep["source"]
                out_file = replay_mod.unique_path(os.path.join(record_replay, f"{src['run']}_{src['checkpoint']}_{s['name']}_{idx}.json"))
                replay_mod.write_verified_replay(rep, out_file, index_if_web=True)
                recorded_paths[s["name"]] = out_file
    finally:
        close_all(envs)
    from skillforge import lineage as lineage_mod
    lin = lineage_mod.for_run(run_dir, checkpoint=checkpoint, current_steps=int(model.num_timesteps))
    mp = checkpoint_provenance(run_dir, checkpoint, in_memory=False)
    rec = record(cfg, "ppo", results, label="final" if checkpoint is None else str(checkpoint),
                 timesteps=int(model.num_timesteps), lineage=lin, model_provenance=mp)
    if recorded_paths:
        rec["recorded_replays"] = recorded_paths
    return rec


def evaluate_reference(policy, cfg):
    envs = make_eval_envs(cfg)
    try:
        results = evaluate_suites(cfg, envs, lambda s, venv: reference_act(policy, venv, cfg["eval"]["seed"]))
    finally:
        close_all(envs)
    return record(cfg, policy, results)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", nargs="?", type=cli_util.run_dir, help="run directory written by skillforge.train")
    p.add_argument("--checkpoint", type=cli_util.positive_int, help="timestep of checkpoints/model_<N>_steps.zip (default: final model)")
    p.add_argument("--reference", choices=["random", "pathfinding"], help="evaluate a reference policy instead of a run")
    p.add_argument("--config", help="config for --reference (default configs/default.toml)")
    p.add_argument("--set", dest="sets", action="append", default=[], metavar="KEY=VALUE", help="config override for --reference")
    p.add_argument("--no-save", action="store_true", help="print results without writing them")
    p.add_argument("--torch-threads", type=cli_util.positive_int, default=None, help="override PyTorch CPU thread count (e.g. 1 for faster eval)")
    p.add_argument("--progress", action="store_true", help="print per-episode progress with elapsed time and ETA")
    p.add_argument("--record-replay", metavar="DIR", default=None, help="record verified replays inline during evaluation (no re-evaluation)")
    p.add_argument("--replay-select", default="auto", help="episode selection when --record-replay is set (auto | cleared | max_pellets | max_score | index:<i>)")
    a = p.parse_args(argv)
    if bool(a.run) == bool(a.reference):
        p.error("give a run directory or --reference")
    if a.torch_threads is not None:
        import torch
        torch.set_num_threads(int(a.torch_threads))
    if a.reference:
        cfg = config_mod.load_config(a.config, a.sets)
        rec = evaluate_reference(a.reference, cfg)
        ref_dir = os.path.join(ROOT, "runs", "references", rec["eval_hash"])
        path = standalone_eval_path(ref_dir, a.reference, rec["evaluation_id"])
        label = a.reference
    else:
        rec = evaluate_run(a.run, a.checkpoint, progress=a.progress, record_replay=a.record_replay, replay_select=a.replay_select)
        path = standalone_eval_path(a.run, f"eval_{rec['label']}", rec["evaluation_id"])
        label = rec["label"]
        for sname, rpath in (rec.get("recorded_replays") or {}).items():
            print(f"recorded replay ({sname}): {rpath}", flush=True)
    print_results(label, rec["suites"])
    if not a.no_save:
        write_new(path, rec)
        print(f"saved {path}")
    return rec


if __name__ == "__main__":
    sys.exit(cli_util.run(main, "python -m skillforge.evaluate"))
