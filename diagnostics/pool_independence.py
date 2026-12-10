"""Audit of the independence of the PPO-relative pools (evaluation integrity, issue 1).

    python -m diagnostics.pool_independence [--seeds 9021 9031 9032] [--n-states 1500]

The reference policy plays deterministic argmax actions and the only source of variation between games is the number of initial no-op steps, drawn from 0..noop_max
(31 values in the frozen protocol). So at most noop_max + 1 distinct games exist, whatever the seed. This script measures, for the PRIMARY reference only:
  * how many distinct games (distinct no-op counts) a pool of `n_states` points contains and how many of the games drawn were repeats that added no point,
  * how many points of one development pool are literally the same observation (state key) or the same game prefix as a point of another pool,
  * for the confirmatory seeds only the sequence of no-op counts that seed would draw (a pure function of the seed: no game is played and no outcome is seen).
Development pools only are played; nothing here evaluates a candidate."""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from diagnostics import feasibility as fz                     # noqa: E402
from skillforge.discovery.scenarios import state_key          # noqa: E402


def noop_sequence(seed, noop_max, n):
    rng = np.random.default_rng(seed)
    return [int(rng.integers(0, noop_max + 1)) for _ in range(n)]


def game_of(point):
    """Identity of the game a point belongs to: the leading no-op count and the first 40 actions are enough to separate the games of a deterministic policy."""
    p = point["prefix"]
    return bytes(p[:40].tobytes())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[9021, 9031, 9032])
    ap.add_argument("--n-states", type=int, default=None)
    ap.add_argument("--start-random-steps", type=int, default=0, help="protocol-3 option: random legal actions after the no-op prefix (0 = the frozen protocols)")
    ap.add_argument("--out", default="runs/diagnostics/pool_independence.json")
    a = ap.parse_args(argv)
    cfg, ev, _ = fz.build_evaluator(None)
    p = cfg["evaluation"]["ppo_relative"]
    p["start_random_steps"] = a.start_random_steps
    n_states = a.n_states or p["pool_states"]
    runner = ev._reference_runners()[0]
    out = {"start_random_steps": a.start_random_steps, "reference": runner.name, "noop_max": p["noop_max"], "possible_games": p["noop_max"] + 1, "pool_states": n_states, "pools": {}, "confirm_noop_draws": {}}
    pools = {}
    for s in a.seeds:
        pts = runner.collect_points(s, n_states)
        pools[s] = pts
        games = {game_of(q) for q in pts}
        out["pools"][str(s)] = {"points": len(pts), "episodes": len({q["episode"] for q in pts}), "distinct_games": len(games),
                                "max_episode_index": max(q["episode"] for q in pts), "first_noop_draws": noop_sequence(s, p["noop_max"], 30)}
        print(f"pool {s}: {len(pts)} points, {len({q['episode'] for q in pts})} games with points, {len(games)} distinct game prefixes, last game index {max(q['episode'] for q in pts)}", flush=True)
    keys = {s: {state_key(q["raw"]) for q in pts} for s, pts in pools.items()}
    games = {s: {game_of(q) for q in pts} for s, pts in pools.items()}
    out["overlap"] = {}
    for i, s in enumerate(a.seeds):
        for t in a.seeds[i + 1:]:
            shared_states = len(keys[s] & keys[t])
            shared_games = len(games[s] & games[t])
            out["overlap"][f"{s}-{t}"] = {"shared_state_keys": shared_states, "share_of_smaller_pool_states": round(shared_states / min(len(keys[s]), len(keys[t])), 3),
                                          "shared_game_prefixes": shared_games, "share_of_smaller_pool_games": round(shared_games / min(len(games[s]), len(games[t])), 3)}
            print(f"overlap {s} vs {t}: {shared_states} identical observations ({out['overlap'][f'{s}-{t}']['share_of_smaller_pool_states']:.0%}), {shared_games} shared game prefixes", flush=True)
    for s in p["confirm_seeds"]:
        seq = noop_sequence(s + 0, p["noop_max"], 60)
        out["confirm_noop_draws"][str(s)] = {"distinct_in_first_30_draws": len(set(seq[:30])), "distinct_in_first_60_draws": len(set(seq)),
                                             "values_also_in_dev_pools_first_60": len(set(seq) & set(noop_sequence(a.seeds[0], p["noop_max"], 60)))}
    print("confirmatory seeds (no-op draws only, nothing played):", json.dumps(out["confirm_noop_draws"]))
    os.makedirs(os.path.dirname(os.path.join(ROOT, a.out)), exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, a.out), "w", encoding="utf-8"), indent=1)
    ev.close()


if __name__ == "__main__":
    main()
