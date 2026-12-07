"""Replays (format skillforge-replay/1): record evaluation episodes of a trained run, and verify replay files.

    python -m skillforge.replay record runs/<run> --suite sto_fixed --select cleared [--checkpoint 500000] [--title "..."]
    python -m skillforge.replay verify pacman_gym/web/replays/*.json

The game is deterministic, so an episode is fully described by its no-op start count and its primitive actions.
`record` plays the suite exactly as skillforge.evaluate does (with the run's action mask, if any), picks one episode (--select index:<i> | cleared |
max_pellets | max_score), re-simulates its actions on a bare PacmanEnv, and writes the replay with the policy's
action probabilities and value estimate per step (computed without sampling, so they do not change the episode).
It adds the replay to pacman_gym/web/replays/index.json, which the browser demo's Replays tab lists.
`verify` re-simulates replay files and checks their outcome and final state digest; pacman_gym/web/replay.mjs
does the same in the WASM engine.

File fields: format, engine (source hash, native library hash, frame_skip, max_episode_steps), source (run,
checkpoint, objective, hashes, suite, episode, ...; optional source.training: objective, reward weights incl.
life_loss, ent_coef, gamma, learning_rate, action mask, seed, checkpoint and timesteps, read from the run's config),
title, noop_start, actions (0 noop, 1 up, 2 down, 3 left,
4 right), telemetry {action_probs, value} or null, outcome (episode metrics + final_obs_digest: the first 16 hex
chars of the SHA-1 of the final 942-byte pm_obs_t, as in pacman_gym/parity.py)."""
import argparse, hashlib, json, os, sys

from skillforge import config as config_mod
from skillforge.envs import raw_observation, vec_action_masks
from skillforge.evaluate import close_all, isolated_rng, load_model, make_eval_envs, policy_act, reset_info, run_config
from skillforge.masking import stood_still
from skillforge.metrics import EpisodeTracker

ROOT = config_mod.ROOT
FORMAT = "skillforge-replay/1"
INDEX_FORMAT = "skillforge-replay-index/1"
REPLAY_DIR = os.path.join(ROOT, "pacman_gym", "web", "replays")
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


def play(run_dir, checkpoint, suite_name):
    """Play a suite of a run exactly as evaluation does, with telemetry. Returns (episodes, model, cfg); each
    episode is {noop_start, actions, metrics, telemetry}."""
    import torch
    cfg = run_config(run_dir)
    suite = next((s for s in cfg["eval"]["suites"] if s["name"] == suite_name), None)
    if suite is None:
        raise ValueError(f"no suite {suite_name!r}; suites: {[s['name'] for s in cfg['eval']['suites']]}")
    model = load_model(run_dir, checkpoint)
    mode = config_mod.mask_mode(cfg)
    envs = make_eval_envs(cfg)
    venv, seed = envs[suite_name], cfg["eval"]["seed"]
    out = []
    try:
        with isolated_rng(seed):
            venv.seed(seed)
            obs = venv.reset()
            while len(out) < suite["episodes"]:
                info0 = reset_info(venv)
                tracker = EpisodeTracker(info0)
                ep = {"noop_start": int(info0["noop_start"]), "actions": [], "telemetry": {"action_probs": [], "value": []}}
                act = policy_act(model, cfg, venv, suite["deterministic"])
                while True:
                    with torch.no_grad():
                        t, _ = model.policy.obs_to_tensor(obs)
                        if mode == "none":
                            dist = model.policy.get_distribution(t)
                        else:                           # the masked distribution the action is drawn from
                            dist = model.policy.get_distribution(t, vec_action_masks(venv, mode))
                        probs = dist.distribution.probs[0]
                        value = model.policy.predict_values(t)[0, 0]
                    ep["telemetry"]["action_probs"].append([round(float(p), 4) for p in probs])
                    ep["telemetry"]["value"].append(round(float(value), 4))
                    action = act(obs)
                    raw = raw_observation(venv.envs[0])
                    obs, _, dones, infos = venv.step(action)
                    tracker.update(infos[0], stopped=not dones[0] and stood_still(raw, raw_observation(venv.envs[0])))
                    ep["actions"].append(int(action[0]))
                    if dones[0]:
                        ep["metrics"] = tracker.finish(infos[0], infos[0].get("TimeLimit.truncated", False))
                        out.append(ep)
                        break
    finally:
        close_all(envs)
    return out, model, cfg


def simulate(noop_start, actions, frame_skip=4):
    """Re-simulate on a bare PacmanEnv: noop_start no-op steps, then the actions. Returns (metrics, final digest)."""
    from pacman_gym import PacmanEnv
    env = PacmanEnv(frame_skip=frame_skip)
    try:
        obs, info = env.reset()
        for _ in range(noop_start):
            obs, _, term, _, info = env.step(0)
            if term:
                raise ValueError("episode ended during the no-op start")
        info["noop_start"] = noop_start
        tracker, term = EpisodeTracker(info), False
        for i, a in enumerate(actions):
            if term:
                raise ValueError(f"game over before action {i} of {len(actions)}")
            new, _, term, _, info = env.step(int(a))
            info["noop_start"] = noop_start
            tracker.update(info, stopped=i < len(actions) - 1 and stood_still(obs, new))
            obs = new
        return tracker.finish(info, truncated=not term), obs_digest(env)
    finally:
        env.close()


def select(episodes, how):
    """Index of the episode chosen by --select (episodes: metrics dicts)."""
    if how.startswith("index:"):
        i = int(how.split(":", 1)[1])
        if not 0 <= i < len(episodes):
            raise ValueError(f"index {i} out of range (suite has {len(episodes)} episodes)")
        return i
    keys = {"max_pellets": lambda e: e["levels_cleared"] * 244 + e["dots_eaten_final_level"], "max_score": lambda e: e["score"]}
    if how in keys:
        return max(range(len(episodes)), key=lambda i: keys[how](episodes[i]))
    if how == "cleared":
        hits = [i for i, e in enumerate(episodes) if e["levels_cleared"] >= 1]
        if not hits:
            raise ValueError("no episode in this suite cleared a level")
        return hits[0]
    raise ValueError(f"unknown selection {how!r} (index:<i> | cleared | max_pellets | max_score)")


def training_params(run_dir, checkpoint=None, timesteps=None):
    """The training settings of the recorded model, read from the run's own config.json and meta.json (optional
    source.training field; files without it remain valid)."""
    cfg = run_config(run_dir)
    meta_path = os.path.join(run_dir, "meta.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    w = cfg["reward"]["weights"]
    return {"from": os.path.relpath(os.path.join(run_dir, "config.json"), ROOT).replace(os.sep, "/"),
            "objective": cfg["reward"]["objective"], "reward_weights": w, "life_loss": w["life_loss"],
            "ent_coef": cfg["ppo"]["ent_coef"], "gamma": cfg["ppo"]["gamma"], "learning_rate": cfg["ppo"]["learning_rate"],
            "action_mask": config_mod.mask_mode(cfg), "seed": cfg["train"]["seed"],
            "checkpoint": checkpoint if checkpoint is not None else "final", "timesteps": timesteps,
            "training_hash": meta.get("training_hash")}


def record(run_dir, suite_name, how="index:0", checkpoint=None, title=""):
    """Build a verified replay dict for one evaluation episode of a run."""
    eps, model, cfg = play(run_dir, checkpoint, suite_name)
    index = select([e["metrics"] for e in eps], how)
    ep = eps[index]
    meta = json.load(open(os.path.join(run_dir, "meta.json")))
    suite = next(s for s in cfg["eval"]["suites"] if s["name"] == suite_name)
    source = {"run": os.path.basename(os.path.normpath(run_dir)), "checkpoint": checkpoint if checkpoint is not None else "final",
              "timesteps": int(model.num_timesteps), "objective": cfg["reward"]["objective"], "seed": cfg["train"]["seed"],
              "policy_obs": "features_v2", "action_mask": config_mod.mask_mode(cfg), "training_hash": meta.get("training_hash"),
              "eval_hash": meta.get("eval_hash"), "suite": suite_name, "deterministic": suite["deterministic"],
              "eval_seed": cfg["eval"]["seed"], "episode": index, "selected_by": how,
              "training": training_params(run_dir, checkpoint, int(model.num_timesteps))}
    return build(ep["noop_start"], ep["actions"], source, title=title, telemetry=ep["telemetry"], frame_skip=cfg["env"]["frame_skip"],
                 max_episode_steps=cfg["env"]["max_episode_steps"], native_library_sha256=meta.get("native_library_sha256"),
                 expect=ep["metrics"])


def build(noop_start, actions, source, title="", telemetry=None, frame_skip=4, max_episode_steps=10000,
          native_library_sha256=None, expect=None):
    """A replay dict for an episode given by its no-op start and actions, with the outcome from a bare-engine
    re-simulation. expect: episode metrics the re-simulation must reproduce (RuntimeError otherwise)."""
    metrics, digest = simulate(noop_start, actions, frame_skip)
    if expect is not None and any(metrics[k] != expect[k] for k in OUTCOME_KEYS):
        raise RuntimeError("bare-engine re-simulation differs from the evaluation episode")
    return {
        "format": FORMAT,
        "engine": {"engine_source_sha256": engine_source_sha256(), "native_library_sha256": native_library_sha256,
                   "frame_skip": frame_skip, "max_episode_steps": max_episode_steps},
        "source": source,
        "title": title,
        "noop_start": noop_start,
        "actions": [int(a) for a in actions],
        "telemetry": telemetry,
        "outcome": {**{k: metrics[k] for k in OUTCOME_KEYS}, "final_obs_digest": digest},
    }


def verify(replay):
    """Re-simulate a replay; returns a list of problems (empty = verified)."""
    if replay.get("format") != FORMAT:
        return [f"unsupported format {replay.get('format')!r} (expected {FORMAT})"]
    problems = []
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


def hard_problems(problems):
    return [p for p in problems if not p.startswith("engine sources differ")]


def add_to_index(replay_dir, file, title):
    path = os.path.join(replay_dir, "index.json")
    index = json.load(open(path)) if os.path.exists(path) else {"format": INDEX_FORMAT, "replays": []}
    index["replays"].append({"file": file, "title": title or file})
    with open(path, "w") as f:
        json.dump(index, f, indent=2)
        f.write("\n")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record", help="record an evaluation episode of a run")
    r.add_argument("run")
    r.add_argument("--suite", default="sto_fixed")
    r.add_argument("--select", default="index:0", help="index:<i> | cleared | max_pellets | max_score")
    r.add_argument("--checkpoint", type=int, help="timestep of a checkpoint (default: final model)")
    r.add_argument("--title", default="", help="label shown in the browser demo")
    r.add_argument("--out", help=f"output file (default {os.path.relpath(REPLAY_DIR, ROOT)}/<run>_<suite>_<episode>.json)")
    v = sub.add_parser("verify", help="re-simulate replay files")
    v.add_argument("files", nargs="+")
    a = p.parse_args(argv)
    if a.cmd == "record":
        replay = record(a.run, a.suite, a.select, a.checkpoint, a.title)
        s, o = replay["source"], replay["outcome"]
        out = a.out or os.path.join(REPLAY_DIR, f"{s['run']}_{s['checkpoint']}_{a.suite}_{s['episode']}.json")
        if os.path.exists(out):
            raise FileExistsError(f"{out} exists; replays are never overwritten")
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        with open(out, "w") as f:
            json.dump(replay, f, separators=(",", ":"))
        if os.path.abspath(os.path.dirname(out)) == os.path.abspath(REPLAY_DIR):
            add_to_index(REPLAY_DIR, os.path.basename(out), a.title)
        print(f"recorded {out}: episode {s['episode']}, {len(replay['actions'])} actions, score {o['score']}, "
              f"pellets {o['pellets_per_level']}, levels cleared {o['levels_cleared']}, digest {o['final_obs_digest']}")
        return 0
    bad = 0
    for path in a.files:
        data = json.load(open(path))
        if data.get("format") == INDEX_FORMAT:
            print(f"skip  {path}  (replay index)")
            continue
        problems = verify(data)
        bad += bool(hard_problems(problems))
        print(f"{'OK  ' if not hard_problems(problems) else 'FAIL'}  {path}" + (f"  ({'; '.join(problems)})" if problems else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
