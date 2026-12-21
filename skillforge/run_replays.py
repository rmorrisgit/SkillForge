"""Replays of a trained run for the Lab's Runs page (Games tab): plays one evaluation suite once and writes N of its
games as replay files to runs/<run>/replays/, one file per game.

    python -m skillforge.run_replays runs/<run>                       # final model, sto_fixed, 8 games spread best to worst
    python -m skillforge.run_replays runs/<run> --checkpoint 200000   # a checkpoint
    python -m skillforge.run_replays runs/<run> --pick first --games 8 --suite det_noop30

--pick spread (default) ranks the suite's episodes by score (then Level 1 progress, then episode order) and takes N at
evenly spaced ranks, from the best to the worst game: with 30 games and N = 8, ranks 1, 5, 9, 13, 18, 22, 26 and 30.
So the games show the whole range of how the model plays, not only its good or its typical games; each file records
its rank (source.rank of source.of). --pick first takes the first N episodes in order.

The games are played exactly as skillforge.evaluate plays them, so they are the same games the run's evaluation and
heatmap of that suite use. Each file is a normal skillforge-replay/1 replay (see skillforge/replay.py, whose play() and
build() this module uses): the outcome is re-simulated on a bare engine and must match the evaluation episode, and the
browser's WASM engine plays it back exactly. File names: <policy>__<suite>__<pick>__ep<i>.json (policy final or
ckpt<N>; i is the episode's index in the suite). Existing files are never overwritten: a set that already exists is an
error."""
import argparse, json, os, sys

from skillforge import config as config_mod
from skillforge import replay as replay_mod
from skillforge import cli_util, experiment_meta, replay_meta

REPLAYS_DIR = "replays"                  # under runs/<run>/
DEFAULT_GAMES = 8
PICKS = ("spread", "first")


def policy_name(checkpoint):
    return "final" if checkpoint is None else f"ckpt{checkpoint}"


def hybrid_unsupported(cfg):
    """Why the games of this run cannot be recorded here, or None. A hybrid run (skillforge.config.is_hybrid) needs its capability manifest and
    library on this machine (the policy's actions are the 5 moves plus the capabilities); a standard run's empty hybrid section is not hybrid."""
    if not config_mod.is_hybrid(cfg):
        return None
    hy = cfg.get("hybrid") or {}
    root = config_mod.ROOT
    from skillforge.skills.library import resolve_path
    path = lambda p: p if os.path.isabs(p) else (resolve_path(p, root) or os.path.join(root, p))     # a bundled capability copy counts as on this machine
    if not hy.get("manifest") or not os.path.exists(path(hy["manifest"])) or not os.path.isdir(path(hy.get("library") or "")):
        return ("a hybrid run (PPO picks moves and capabilities) whose capability manifest or library is not on this machine "
                f"({hy.get('manifest')!r}); its games cannot be replayed here")
    return None


def file_name(checkpoint, suite, pick, episode):
    return f"{policy_name(checkpoint)}__{suite}__{pick}__ep{episode}.json"


def ranked(eps):
    """Episode indices from the best game to the worst: by score, then Level 1 progress, then episode order."""
    return sorted(range(len(eps)), key=lambda i: (-eps[i]["metrics"]["score"],
                                                  -eps[i]["metrics"]["first_level_fraction"], i))


def pick_episodes(eps, games, pick="spread"):
    """[(episode index, rank)] of the games to record, rank 1 = best game of the suite. spread: evenly spaced ranks
    from the best to the worst game (best first); first: the first `games` episodes in order."""
    order = ranked(eps)
    rank = {ep: r + 1 for r, ep in enumerate(order)}
    n = len(eps)
    if pick == "first":
        return [(i, rank[i]) for i in range(min(games, n))]
    if games >= n:
        return [(i, rank[i]) for i in order]
    positions = sorted({round(k * (n - 1) / (games - 1)) for k in range(games)}) if games > 1 else [0]
    return [(order[p], p + 1) for p in positions]


def record_games(run_dir, suite_name="sto_fixed", games=DEFAULT_GAMES, checkpoint=None, pick="spread"):
    """Play the suite once and build verified replays of the picked episodes. Returns a list of replay dicts, in the
    order picked (best first for spread)."""
    eps, model, cfg = replay_mod.play(run_dir, checkpoint, suite_name)
    meta = json.load(open(os.path.join(run_dir, "meta.json")))
    suite = next(s for s in cfg["eval"]["suites"] if s["name"] == suite_name)
    cm = config_mod.collision_mode(cfg)
    engine = {"frame_skip": cfg["env"]["frame_skip"], "max_episode_steps": cfg["env"]["max_episode_steps"],
              "engine_source_sha256": replay_mod.engine_source_sha256(cm), "native_library_sha256": meta.get("native_library_sha256"),
              **({"collision_mode": cm} if cm != "legacy" else {})}
    experiment = experiment_meta.build_experiment(run_dir, cfg, checkpoint=checkpoint, checkpoint_timesteps=int(model.num_timesteps),
                                                  suite_name=suite_name, engine=engine)
    run = os.path.basename(os.path.normpath(run_dir))
    out = []
    for i, rank in pick_episodes(eps, games, pick):
        ep = eps[i]
        # the same source fields as skillforge.replay.record, for episode i of the suite, plus its rank in the suite
        source = {"run": run, "checkpoint": checkpoint if checkpoint is not None else "final",
                  "timesteps": int(model.num_timesteps), "objective": cfg["reward"]["objective"], "seed": cfg["train"]["seed"],
                  "policy_obs": "features_v2", "action_mask": config_mod.mask_mode(cfg), "training_hash": meta.get("training_hash"),
                  "eval_hash": meta.get("eval_hash"), "suite": suite_name, "deterministic": suite["deterministic"],
                  "eval_seed": cfg["eval"]["seed"], "episode": i, "selected_by": pick, "rank": rank, "of": len(eps),
                  "training": replay_mod.training_params(run_dir, checkpoint, int(model.num_timesteps))}
        telemetry = dict(ep["telemetry"])
        if telemetry.get("decisions") is not None:           # hybrid run: the action order and the capabilities (telemetry.hybrid)
            info = replay_mod.hybrid_info(cfg)
            if info is not None:
                telemetry["hybrid"] = info
        recording = replay_mod.build(ep["noop_start"], ep["actions"], source,
                                    title=f"{run} · game {i + 1} of {len(eps)} (rank {rank} by score)",
                                    telemetry=telemetry, frame_skip=cfg["env"]["frame_skip"],
                                    max_episode_steps=cfg["env"]["max_episode_steps"],
                                    native_library_sha256=meta.get("native_library_sha256"), expect=ep["metrics"], experiment=experiment,
                                    # the run's own engine, as replay_from_episode passes it: a strict run's games are re-simulated (and
                                    # verified, and recorded with engine.collision_mode) on the strict engine; legacy runs are unchanged
                                    collision_mode=cm, hybrid=ep.get("hybrid"))
        errors, _ = experiment_meta.validate_experiment(recording)
        if errors:
            raise ValueError("the replay's experiment metadata is inconsistent: " + "; ".join(errors))
        out.append(recording)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", type=cli_util.run_dir, help="run directory written by skillforge.train")
    p.add_argument("--suite", default="sto_fixed")
    p.add_argument("--games", type=cli_util.positive_int, default=DEFAULT_GAMES, help=f"how many games (default {DEFAULT_GAMES})")
    p.add_argument("--checkpoint", type=cli_util.positive_int, help="timestep of a checkpoint (default: final model)")
    p.add_argument("--pick", choices=PICKS, default="spread",
                   help="spread: best to worst game at evenly spaced ranks (default); first: the first N games")
    a = p.parse_args(argv)
    if a.games < 1:
        p.error("--games must be at least 1")
    try:
        cfg = json.load(open(os.path.join(a.run, "config.json")))
    except OSError:
        cfg = None                           # a missing run fails below with the usual message
    # hybrid runs (single- and multi-step) are played by their own capability action space, which needs the run's frozen manifest on this machine
    why = hybrid_unsupported(cfg) if cfg is not None else None
    if why:
        p.error(f"{a.run}: {why}")
    out_dir = os.path.join(a.run, REPLAYS_DIR)
    prefix = f"{policy_name(a.checkpoint)}__{a.suite}__{a.pick}__"
    if os.path.isdir(out_dir) and any(f.startswith(prefix) for f in os.listdir(out_dir)):
        raise FileExistsError(f"{os.path.join(out_dir, prefix)}*.json exist; replays are never overwritten")
    replays = record_games(a.run, a.suite, a.games, a.checkpoint, a.pick)
    os.makedirs(out_dir, exist_ok=True)
    for r in replays:
        path = os.path.join(out_dir, file_name(a.checkpoint, a.suite, a.pick, r["source"]["episode"]))
        if os.path.exists(path):
            raise FileExistsError(f"{path} exists; replays are never overwritten")
        with open(path, "w") as f:
            json.dump(r, f, separators=(",", ":"))
        try:
            replay_meta.write_sidecar(path, r)
        except OSError:
            pass
        o, s = r["outcome"], r["source"]
        print(f"recorded {path}: rank {s['rank']} of {s['of']}, {len(r['actions'])} actions, score {o['score']}, "
              f"pellets {o['pellets_per_level']}, levels cleared {o['levels_cleared']}, deaths {o['deaths']}")
    print(f"replays written {out_dir}: {len(replays)} games of {a.suite} ({policy_name(a.checkpoint)}, {a.pick})")
    return 0


if __name__ == "__main__":
    sys.exit(cli_util.run(main, "python -m skillforge.run_replays"))
