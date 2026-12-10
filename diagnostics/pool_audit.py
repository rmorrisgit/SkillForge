"""Trajectory-independence audit of development pools (the practice of docs/CAPABILITY_V2.md section 4, as a reusable command).

    python -m diagnostics.pool_audit --earlier 9021 9031 9032 9061 9071 --fresh 9081 9091 9101 [--native-library PATH] [--out runs/diagnostics/predictive_pool_audit.json]

Different seeds do not guarantee different trajectories: the reference policy plays deterministically, so games differ only by their random start. This plays each pool (1500 branch
points, protocol-3 options, primary reference), then for every fresh pool against every earlier pool and every other fresh pool measures the share of identical observations and
of identical game prefixes (first 40 actions). The limits are those frozen in capability_v2 (skillforge/discovery/capability_v2.py): at most 10% shared states, no shared game
prefix. Only development pools are played; no candidate is evaluated and no confirmatory seed may be named."""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from diagnostics import feasibility as fz                                  # noqa: E402
from skillforge.discovery import capability_v2 as cap2                     # noqa: E402
from skillforge.discovery.scenarios import state_key                       # noqa: E402


def game_of(point):
    return bytes(point["prefix"][:40].tobytes())


def share(a, b):
    return 0.0 if not a or not b else len(a & b) / min(len(a), len(b))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--earlier", type=int, nargs="+", required=True)
    ap.add_argument("--fresh", type=int, nargs="+", required=True)
    ap.add_argument("--points", type=int, default=1500)
    ap.add_argument("--native-library")
    ap.add_argument("--out", default="runs/diagnostics/predictive_pool_audit.json")
    a = ap.parse_args(argv)
    if a.native_library:
        import pacman_gym.env as pgenv
        pgenv.LIB = os.path.abspath(a.native_library)
    cfg, ev, _ = fz.build_evaluator(None, integrity=True)
    p = cfg["evaluation"]["ppo_relative"]
    bad = [s for s in a.fresh if s in p["confirm_seeds"] or s in cfg["evaluation"]["inspected_seeds"] or s == cfg["evaluation"]["heldout_seed"]]
    if bad:
        raise SystemExit(f"seeds {bad} are confirmatory or inspected seeds")
    runner = ev._reference_runners()[0]
    keys, games, info = {}, {}, {}
    for s in list(a.earlier) + list(a.fresh):
        pts = runner.collect_points(s, a.points)
        keys[s], games[s] = {state_key(q["raw"]) for q in pts}, {game_of(q) for q in pts}
        info[str(s)] = {"points": len(pts), "games_with_points": len({q["episode"] for q in pts}), "distinct_game_prefixes": len(games[s])}
        print(f"pool {s}: {info[str(s)]}", flush=True)
    ind = cap2.SPEC["independent_pools"]["independence"]
    stats, seen = [], set()
    for s in a.fresh:
        for t in list(a.earlier) + list(a.fresh):
            if t == s or (min(s, t), max(s, t)) in seen:
                continue
            seen.add((min(s, t), max(s, t)))
            stats.append({"kind": "reference_points", "a": s, "b": t, "shared_states": len(keys[s] & keys[t]), "shared_state_share": share(keys[s], keys[t]),
                          "shared_game_prefix_share": share(games[s], games[t]), "shared_game_prefixes": len(games[s] & games[t])})
    verdict = cap2.check_independence(stats)
    per_pool = {}
    for s in a.fresh:                                          # which fresh pools are individually clean (the failing pair names the pool to replace)
        mine = [x for x in stats if s in (x["a"], x["b"])]
        per_pool[str(s)] = cap2.check_independence(mine)
    out = {"limits": {"max_shared_state_share": ind["max_shared_state_share"], "max_shared_game_prefix_share": ind["max_shared_game_prefix_share"]}, "pools": info, "pairs": stats,
           "result": verdict, "per_fresh_pool": per_pool}
    for x in stats:
        print(f"{x['a']} vs {x['b']}: shared states {x['shared_states']} ({x['shared_state_share']:.1%}), shared game prefixes {x['shared_game_prefixes']} ({x['shared_game_prefix_share']:.1%})")
    print("independence:", "PASSED" if verdict["passed"] else f"FAILED {verdict['violations']}")
    os.makedirs(os.path.dirname(os.path.join(ROOT, a.out)), exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, a.out), "w"), indent=1, sort_keys=True)
    return 0 if verdict["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
