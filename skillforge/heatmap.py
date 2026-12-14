"""Gameplay heatmaps: where a policy goes, dies, leaves pellets, meets ghosts, turns back and stands still.

    python -m skillforge.heatmap runs/<run>                                  # final model, suite sto_fixed
    python -m skillforge.heatmap runs/<run> --checkpoint 500000 --suite det_noop30
    python -m skillforge.heatmap runs/<run> --reference pathfinding          # the controller, same starts and seeds
    python -m skillforge.heatmap runs/<run> --episodes 100                   # more episodes than the suite's
    python -m skillforge.heatmap summary runs/<run>/heatmaps/<file>.json     # where it fails, in words (skillforge.heatmap_brief)

Plays one evaluation suite of a run exactly as evaluation does (skillforge.evaluate: the suite's starts, seed, RNG
and deterministic/sampled actions), with the run's model, one of its checkpoints, or a reference policy, and counts
per maze tile (31 rows x 28 columns):

    visits        steps Pac-Man started on the tile
    deaths        lives lost there (the tile he was on in the step he died)
    pellets_left  episodes that ended with a pellet (dot or power pill) still on the tile, in the level he ended in
    close_calls   steps with a dangerous ghost (chasing or scattering, not frightened) within CLOSE_TILES tiles
    reversals     steps in which he turned back the way he came (back-and-forth movement)
    stops         stationary steps (skillforge.masking.stood_still: not moving, stopped against a wall)

A reference policy uses the run's own evaluation settings, so its heatmap is directly comparable with the run's.
The result is written to runs/<run>/heatmaps/<policy>__<suite>__<N>ep.json (policy: final, ckpt<steps>,
pathfinding or random) and shown on the Lab's Runs page. Playing is deterministic for a given run, policy,
suite and episode count, so a file is simply rewritten when made again."""
import argparse, json, os, sys, time
import numpy as np

from skillforge.config import mask_mode
from skillforge.envs import raw_observation
from skillforge.evaluate import (close_all, isolated_rng, load_model, make_eval_envs, policy_act, reference_act,
                                 reset_info, run_config)
from skillforge.masking import stood_still
from skillforge import cli_util
from skillforge.metrics import EpisodeTracker, summarize

VERSION = 1
ROWS, COLS, TILE, ROW0 = 31, 28, 8, 3        # maze size; pixels per tile; the maze starts at screen tile row 3
LAYERS = ("visits", "deaths", "pellets_left", "close_calls", "reversals", "stops")
CLOSE_TILES = 2                              # a "close call": a dangerous ghost within this many tiles (Manhattan)
CHASE, SCATTER = 1, 2                        # ghost states that can kill (pacman_core.c); frightened ghosts cannot
DOT, PILL = 2, 3


def tile_of(x, y):
    """Maze (row, col) of a pixel position, clamped to the maze (the tunnel runs past its edges)."""
    return min(max(int(y) // TILE - ROW0, 0), ROWS - 1), min(max(int(x) // TILE, 0), COLS - 1)


def dangerous_ghost_near(raw, r, c):
    for gx, gy, _, state, frightened in raw["ghosts"]:
        if state in (CHASE, SCATTER) and not frightened:
            gr, gc = tile_of(gx, gy)
            if abs(gr - r) + abs(gc - c) <= CLOSE_TILES:
                return True
    return False


def maze_rows(tiles):
    return ["".join(str(int(v)) for v in row) for row in tiles]


def policy_label(checkpoint=None, reference=None):
    return reference or ("final" if checkpoint is None else f"ckpt{checkpoint}")


def record(run_dir, suite_name="sto_fixed", checkpoint=None, reference=None, episodes=None, log=print):
    """Play the suite and count the layers. Returns the heatmap record (see the module docstring)."""
    cfg = run_config(run_dir)
    suite = next((s for s in cfg["eval"]["suites"] if s["name"] == suite_name), None)
    if suite is None:
        raise ValueError(f"no suite {suite_name!r}; suites: {[s['name'] for s in cfg['eval']['suites']]}")
    n_episodes = int(episodes or suite["episodes"])
    model = None if reference else load_model(run_dir, checkpoint)
    envs = make_eval_envs(cfg)
    venv, seed = envs[suite_name], cfg["eval"]["seed"]
    from skillforge.skills.hybrid_env import find_hybrid
    for e in venv.envs:                                    # multi-step hybrid runs: count every primitive step a capability executed
        h = find_hybrid(e)
        if h is not None:
            h.trace = True
    layers = {k: np.zeros((ROWS, COLS), np.int64) for k in LAYERS}
    results, maze = [], None
    t0 = time.perf_counter()
    try:
        with isolated_rng(seed):
            venv.seed(seed)
            obs = venv.reset()
            act = reference_act(reference, venv, seed) if reference else policy_act(model, cfg, venv, suite["deterministic"])
            env = venv.envs[0]
            while len(results) < n_episodes:
                info0 = reset_info(venv)
                tracker, lives = EpisodeTracker(info0), info0.get("lives", 3)
                raw = raw_observation(env)
                if maze is None:
                    maze = maze_rows(raw["tiles"])
                while True:
                    obs, _, dones, infos = venv.step(act(obs))
                    info, done = infos[0], bool(dones[0])
                    new = raw_observation(env)                 # after a done this is already the next episode
                    died = info["lives"] < lives
                    lives = info["lives"]
                    # every primitive step the decision executed (a multi-step hybrid decision executes several: option_trace holds the raw
                    # observation before each of them); single-step runs: one step from `raw` to `new`
                    befores = info.get("option_trace") or [raw]
                    for j, before in enumerate(befores):
                        last = j == len(befores) - 1
                        after = new if last else befores[j + 1]
                        px, py, pdir = (int(v) for v in before["pacman"])
                        r, c = tile_of(px, py)
                        layers["visits"][r, c] += 1
                        layers["close_calls"][r, c] += dangerous_ghost_near(before, r, c)
                        stopped = not (last and done) and stood_still(before, after)
                        if died and last:
                            layers["deaths"][r, c] += 1
                        elif not (last and done):
                            layers["stops"][r, c] += stopped
                            layers["reversals"][r, c] += int(after["pacman"][2]) == (pdir + 2) % 4
                    stopped = not done and stood_still(raw, new)
                    tracker.update(info, stopped=stopped)
                    if done:
                        layers["pellets_left"] += np.isin(raw["tiles"], (DOT, PILL))   # the level he ended in
                        results.append(tracker.finish(info, info.get("TimeLimit.truncated", False)))
                        if len(results) % 10 == 0 or len(results) == n_episodes:
                            log(f"  {len(results)}/{n_episodes} episodes")
                        break
                    raw = new
    finally:
        close_all(envs)
    return {
        "version": VERSION, "run": os.path.basename(os.path.normpath(run_dir)), "policy": policy_label(checkpoint, reference),
        "kind": "reference" if reference else "ppo", "checkpoint": checkpoint,
        "timesteps": int(model.num_timesteps) if model is not None else None,
        "suite": suite_name, "deterministic": bool(suite["deterministic"]), "noop_max": suite["noop_max"],
        "seed": seed, "episodes": n_episodes, "mask": mask_mode(cfg), "close_tiles": CLOSE_TILES,
        "maze": maze, "layers": {k: v.astype(int).ravel().tolist() for k, v in layers.items()},
        "totals": {k: int(v.sum()) for k, v in layers.items()}, "summary": summarize(results),
        "seconds": round(time.perf_counter() - t0, 1), "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def output_path(run_dir, rec):
    return os.path.join(run_dir, "heatmaps", f"{rec['policy']}__{rec['suite']}__{rec['episodes']}ep.json")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["summary"]:                 # a run directory is a path (runs/<name>), so it never reads "summary"
        from skillforge import heatmap_brief
        return heatmap_brief.main(argv[1:])
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", type=cli_util.run_dir, help="run directory written by skillforge.train")
    p.add_argument("--suite", default="sto_fixed", help="evaluation suite to play (default sto_fixed)")
    p.add_argument("--checkpoint", type=cli_util.positive_int, help="timestep of checkpoints/model_<N>_steps.zip (default: final model)")
    p.add_argument("--reference", choices=["random", "pathfinding"], help="play a reference policy instead of the run's model")
    p.add_argument("--episodes", type=cli_util.positive_int, help="episodes to play (default: the suite's)")
    a = p.parse_args(argv)
    if a.reference and a.checkpoint is not None:
        p.error("--checkpoint is for the run's model, not a --reference policy")
    if a.episodes is not None and a.episodes < 1:
        p.error("--episodes must be at least 1")
    label = policy_label(a.checkpoint, a.reference)
    print(f"heatmap: {label} on {a.suite} of {a.run}")
    rec = record(a.run, a.suite, a.checkpoint, a.reference, a.episodes)
    path = output_path(a.run, rec)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(rec, f, separators=(",", ":"))
    s = rec["summary"]
    print(f"score {s['score']['mean']:.0f} · deaths {s['deaths']['mean']:.2f}/episode · totals {rec['totals']}")
    print(f"heatmap written {path}")
    return rec


if __name__ == "__main__":
    sys.exit(cli_util.run(main, "python -m skillforge.heatmap"))
