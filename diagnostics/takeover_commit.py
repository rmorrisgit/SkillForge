"""D7: how long must the controller act for PPO to benefit, and can the benefit be located?

    python -m diagnostics.takeover_commit --ppo score_ppo [--games 40] [--points 300]

From PPO states, the controller takes over for 20, 60 or 240 steps (240 = the whole horizon) and PPO plays on. Outcomes are split by what
PPO would have done anyway (died within 240 steps or not), and by whether PPO's own next action already equals the controller's. Shows
(a) whether short skill runs can help at all given PPO's continuation, (b) how much of the potential is in states where PPO is about to die,
which is the information a curriculum could use to ground objectives. Diagnostics only."""
import argparse

import numpy as np

from diagnostics.common import PPO_RUNS, load_ppo, write_json
from diagnostics.counterfactual_ppo import HORIZON, PpoRunner, collect_points, controller_intervention
from skillforge.discovery.scenarios import StateFacts


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ppo", default="score_ppo", choices=list(PPO_RUNS))
    ap.add_argument("--games", type=int, default=40)
    ap.add_argument("--points", type=int, default=300)
    ap.add_argument("--seed", type=int, default=9200)
    a = ap.parse_args(argv)
    cfg, model = load_ppo(PPO_RUNS[a.ppo])
    runner = PpoRunner(cfg, model)
    points = collect_points(runner, np.random.default_rng(a.seed), a.games, 15)
    order = np.random.default_rng(a.seed + 1).permutation(len(points))[:a.points]
    commits = (20, 60, HORIZON)
    rows = []
    for i in order:
        p = points[i]
        ref = runner.play(p)
        f = StateFacts(p["raw"])
        row = {"game": p["game"], "ref_died": ref["checkpoints"][HORIZON]["died"], "ref_score": ref["checkpoints"][HORIZON]["score"],
               "same_action": p["policy_action"] == p["controller_action"], "danger_near": f.situation("danger_near"), "takeover": {}}
        for c in commits:
            t = runner.play(p, controller_intervention, commit=c)
            row["takeover"][c] = {"died": t["checkpoints"][HORIZON]["died"], "score": t["checkpoints"][HORIZON]["score"]}
        rows.append(row)
    out = {"ppo": a.ppo, "points": len(rows), "reference_death_rate": float(np.mean([r["ref_died"] for r in rows])), "by_commit": {}}
    print(f"{len(rows)} PPO states; PPO dies within {HORIZON} steps in {out['reference_death_rate']:.0%}")
    for c in commits:
        d = lambda sel: (lambda rs: {"n": len(rs), "ppo_death_rate": float(np.mean([r["ref_died"] for r in rs])) if rs else None,
                                     "takeover_death_rate": float(np.mean([r["takeover"][c]["died"] for r in rs])) if rs else None,
                                     "mean_score_change": float(np.mean([r["takeover"][c]["score"] - r["ref_score"] for r in rs])) if rs else None})([r for r in rows if sel(r)])
        out["by_commit"][c] = {"all": d(lambda r: True), "ppo_dies_anyway": d(lambda r: r["ref_died"]), "ppo_survives_anyway": d(lambda r: not r["ref_died"]),
                               "ppo_action_already_equals_controller": d(lambda r: r["same_action"]), "ppo_action_differs": d(lambda r: not r["same_action"]),
                               "danger_near": d(lambda r: r["danger_near"])}
        print(f"controller takeover for {c:3d} steps:")
        for k, v in out["by_commit"][c].items():
            if v["n"]:
                print(f"   {k:38s} n={v['n']:3d} PPO death {v['ppo_death_rate']:.2f} -> {v['takeover_death_rate']:.2f}   score change {v['mean_score_change']:+.0f}")
    write_json(f"takeover_commit_{a.ppo}.json", out)
    runner.close()


if __name__ == "__main__":
    main()
