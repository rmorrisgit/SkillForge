"""Replays: exact re-play of evaluation episodes, and the versioned replay file format (docs/replay-format.md).

    python -m skillforge.replay record --run RUN --checkpoint 800000|final --suite sto_fixed --select max_pellets \\
        [--telemetry] --out results/replays/name.json
    python -m skillforge.replay verify results/replays/*.json

The game is deterministic, so an episode is fully described by its no-op start count and its primitive actions.
`record` re-plays an evaluation suite exactly as skillforge.evaluate does (same envs, frozen normalization, eval
seed, isolated RNG), checks that the selected episode equals the stored evaluation record, then re-simulates the
actions on a bare PacmanEnv and stores the outcome and the final observation digest. `verify` re-simulates a
replay file and checks that outcome; pacman_gym/web/replay.mjs does the same in the WASM engine.

--select: index:<i> | max_pellets | max_score | cleared (first episode that cleared a level)
Telemetry (optional): per step, the policy's action probabilities and value estimate (no sampling, so recording
telemetry does not change the episode)."""
import argparse, hashlib, json, os, sys

from skillforge.evaluate import checkpoint_paths, isolated_rng, make_eval_envs, reset_info, run_config
from skillforge.metrics import EpisodeTracker

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FORMAT = "skillforge-replay/1"
INDEX_FORMAT = "skillforge-replay-index/1"       # results/replays/index.json: the replays listed in the browser demo
OBS_DATA_BYTES = 942                       # pm_obs_t without trailing padding (as in pacman_gym/parity.py)
ENGINE_SOURCES = ["pacman.c/pacman.c", "pacman_gym/pacman_core.c", "pacman_gym/pacman_headless.h"]
OUTCOME_KEYS = ["score", "levels_cleared", "level_clear_ticks", "pellets_per_level", "deaths", "steps", "game_ticks",
                "terminated", "truncated", "noop_start"]


def obs_digest(pacman_env):
    """SHA-1 (16 hex chars) of the raw observation struct; identical to pacman_gym/parity.py and replay.mjs."""
    return hashlib.sha1(bytes(pacman_env.unwrapped._obs)[:OBS_DATA_BYTES]).hexdigest()[:16]


def engine_source_sha256():
    h = hashlib.sha256()
    for rel in ENGINE_SOURCES:
        with open(os.path.join(ROOT, rel), "rb") as f:
            h.update(f.read().replace(b"\r\n", b"\n"))      # line endings differ between checkouts (autocrlf)
    return h.hexdigest()


def eval_record_path(run_dir, checkpoint):
    """The stored evaluation of a checkpoint (in-training evals/, else evals_posthoc/)."""
    label = "final" if checkpoint is None else str(checkpoint)
    for sub in ("evals", "evals_posthoc"):
        p = os.path.join(run_dir, sub, f"{label}.json")
        if os.path.exists(p):
            return p
    return None


def play(run_dir, checkpoint, suite_name, episodes=None, telemetry=False, hook=None, protocol=None):
    """Re-play an evaluation suite exactly. checkpoint: int, or None for the final model. Returns a list of
    episodes {noop_start, actions, metrics, telemetry}. hook(index, raw_before, action, info, raw_after) is called
    at every step (raw_after is None on the last step of an episode)."""
    import torch
    from stable_baselines3 import PPO
    cfg = run_config(run_dir, protocol)
    suite = next(s for s in cfg["eval"]["suites"] if s["name"] == suite_name)
    n = suite["episodes"] if episodes is None else min(episodes, suite["episodes"])
    model_path, norm_path = checkpoint_paths(run_dir, checkpoint)
    model = PPO.load(model_path, device="cpu")
    envs = make_eval_envs(cfg, norm_path)
    venv, seed = envs[suite_name], cfg["eval"]["seed"]
    base = venv.venv.envs[0].unwrapped                  # the PacmanEnv inside the frozen-normalization eval env
    out = []
    try:
        with isolated_rng(seed):
            venv.seed(seed)
            obs = venv.reset()
            while len(out) < n:
                info0 = reset_info(venv)
                tracker = EpisodeTracker(info0)
                ep = {"noop_start": int(info0["noop_start"]), "actions": [], "telemetry": {"action_probs": [], "value": []}}
                raw = base._get_obs()
                while True:
                    if telemetry:
                        with torch.no_grad():
                            t, _ = model.policy.obs_to_tensor(obs)
                            probs = model.policy.get_distribution(t).distribution.probs[0]
                            value = model.policy.predict_values(t)[0, 0]
                        ep["telemetry"]["action_probs"].append([round(float(p), 4) for p in probs])
                        ep["telemetry"]["value"].append(round(float(value), 4))
                    action = model.predict(obs, deterministic=suite["deterministic"])[0]
                    obs, _, dones, infos = venv.step(action)
                    tracker.update(infos[0])
                    ep["actions"].append(int(action[0]))
                    after = None if dones[0] else base._get_obs()
                    if hook:
                        hook(len(out), raw, int(action[0]), infos[0], after)
                    raw = after
                    if dones[0]:
                        ep["metrics"] = tracker.finish(infos[0], infos[0].get("TimeLimit.truncated", False))
                        if not telemetry:
                            ep["telemetry"] = None
                        out.append(ep)
                        break
    finally:
        for v in envs.values():
            v.close()
    return out, cfg


def simulate(noop_start, actions, frame_skip=4):
    """Re-simulate on a bare PacmanEnv: noop_start no-op steps, then the actions. Returns (metrics, final digest)."""
    from pacman_gym import PacmanEnv
    env = PacmanEnv(frame_skip=frame_skip)
    try:
        _, info = env.reset()
        for _ in range(noop_start):
            _, _, term, _, info = env.step(0)
            if term:
                raise ValueError("episode ended during the no-op start")
        info["noop_start"] = noop_start
        tracker, term = EpisodeTracker(info), False
        for i, a in enumerate(actions):
            if term:
                raise ValueError(f"game over before action {i} of {len(actions)}")
            _, _, term, _, info = env.step(int(a))
            info["noop_start"] = noop_start
            tracker.update(info)
        return tracker.finish(info, truncated=not term), obs_digest(env)
    finally:
        env.close()


def select(record_episodes, how):
    if how.startswith("index:"):
        return int(how.split(":", 1)[1])
    key = {"max_pellets": lambda e: (e["levels_cleared"] * 244 + e["dots_eaten_final_level"]),
           "max_score": lambda e: e["score"]}.get(how)
    if key:
        return max(range(len(record_episodes)), key=lambda i: key(record_episodes[i]))
    if how == "cleared":
        hits = [i for i, e in enumerate(record_episodes) if e["levels_cleared"] >= 1]
        if not hits:
            raise ValueError("no episode in this suite cleared a level")
        return hits[0]
    raise ValueError(f"unknown selection {how!r}")


def record(run_dir, checkpoint, suite_name, how, telemetry=False, note=""):
    rec_path = eval_record_path(run_dir, checkpoint)
    if rec_path is None:
        raise FileNotFoundError(f"no stored evaluation for checkpoint {checkpoint} in {run_dir}")
    rec = json.load(open(rec_path))
    stored = rec["suites"][suite_name]["episodes"]
    index = select(stored, how)
    eps, cfg = play(run_dir, checkpoint, suite_name, episodes=index + 1, telemetry=telemetry)
    ep = eps[index]
    common = [k for k in ep["metrics"] if k in stored[index]]
    if any(ep["metrics"][k] != stored[index][k] for k in common):
        raise RuntimeError(f"re-played episode {index} differs from the stored evaluation record {rec_path}")
    metrics, digest = simulate(ep["noop_start"], ep["actions"], cfg["env"]["frame_skip"])
    if any(metrics[k] != ep["metrics"][k] for k in OUTCOME_KEYS):
        raise RuntimeError("bare-engine re-simulation differs from the evaluation episode")
    meta = json.load(open(os.path.join(run_dir, "meta.json")))
    suite = next(s for s in cfg["eval"]["suites"] if s["name"] == suite_name)
    replay = {
        "format": FORMAT,
        "engine": {"engine_source_sha256": engine_source_sha256(), "native_library_sha256": meta.get("native_library_sha256"),
                   "frame_skip": cfg["env"]["frame_skip"], "max_episode_steps": cfg["env"]["max_episode_steps"]},
        "source": {"run": os.path.relpath(run_dir, ROOT).replace(os.sep, "/"), "config_name": cfg["name"], "arm": cfg.get("arm"),
                   "seed": cfg.get("seed"), "checkpoint": checkpoint if checkpoint is not None else "final",
                   "timesteps": rec.get("timesteps"), "policy_obs": cfg["env"].get("policy_obs", "raw_v1"),
                   "action_mode": cfg.get("action_mode", "primitive"), "training_hash": rec.get("training_hash"),
                   "eval_hash": rec.get("eval_hash"), "suite": suite_name, "deterministic": suite["deterministic"],
                   "eval_seed": cfg["eval"]["seed"], "episode": index, "selected_by": how},
        "note": note,
        "noop_start": ep["noop_start"],
        "actions": ep["actions"],
        "decisions": None,          # hybrid policies: [[first_step, n_steps, action_id, "skill name or primitive"], ...]
        "telemetry": ep["telemetry"],
        "outcome": {**{k: metrics[k] for k in OUTCOME_KEYS}, "final_obs_digest": digest},
    }
    return replay


def verify(replay):
    """Re-simulate a replay; returns a list of problems (empty = verified)."""
    problems = []
    if replay.get("format") != FORMAT:
        return [f"unsupported format {replay.get('format')!r} (expected {FORMAT})"]
    if replay["engine"].get("engine_source_sha256") != engine_source_sha256():
        problems.append("engine sources differ from the recording (outcome checked anyway)")
    try:
        metrics, digest = simulate(replay["noop_start"], replay["actions"], replay["engine"]["frame_skip"])
    except ValueError as e:
        return problems + [str(e)]
    for k in OUTCOME_KEYS:
        if metrics[k] != replay["outcome"][k]:
            problems.append(f"{k}: replay says {replay['outcome'][k]}, re-simulation gives {metrics[k]}")
    if digest != replay["outcome"]["final_obs_digest"]:
        problems.append("final observation digest differs")
    n = len(replay["actions"])
    for name, series in (replay.get("telemetry") or {}).items():
        if series is not None and len(series) != n:
            problems.append(f"telemetry {name} has {len(series)} entries for {n} actions")
    return problems


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("--run", required=True)
    r.add_argument("--checkpoint", default="final", help="timestep of a checkpoint, or 'final'")
    r.add_argument("--suite", required=True)
    r.add_argument("--select", default="index:0")
    r.add_argument("--telemetry", action="store_true")
    r.add_argument("--note", default="")
    r.add_argument("--out", required=True)
    v = sub.add_parser("verify")
    v.add_argument("files", nargs="+")
    a = p.parse_args(argv)
    if a.cmd == "record":
        ck = None if a.checkpoint == "final" else int(a.checkpoint)
        replay = record(a.run, ck, a.suite, a.select, a.telemetry, a.note)
        if os.path.exists(a.out):
            raise FileExistsError(f"{a.out} exists; replays are never overwritten")
        os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
        with open(a.out, "w") as f:
            json.dump(replay, f, separators=(",", ":"))
        o = replay["outcome"]
        print(f"recorded {a.out}: episode {replay['source']['episode']}, {len(replay['actions'])} actions, score {o['score']}, "
              f"pellets {o['pellets_per_level']}, levels cleared {o['levels_cleared']}, digest {o['final_obs_digest']}")
        return 0
    bad = 0
    for path in a.files:
        data = json.load(open(path))
        if data.get("format") == INDEX_FORMAT:
            print(f"skip  {path}  (replay index)")
            continue
        problems = verify(data)
        hard = [x for x in problems if not x.startswith("engine sources differ")]
        bad += bool(hard)
        print(f"{'OK  ' if not hard else 'FAIL'}  {path}" + (f"  ({'; '.join(problems)})" if problems else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
