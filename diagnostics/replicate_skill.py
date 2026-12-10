"""D9: replicate one skill's specialist counterfactual on many independent fresh pools (frozen thresholds, only the pool seed varies).

    python -m diagnostics.replicate_skill SKILL.py --situation frightened_present --metric frightened_distance_gain [--seeds 7101 7102 ...]

The frozen protocol uses one development pool and one confirmatory pool. If the pool-to-pool spread of the net benefit is larger than the
bootstrap interval suggests, one confirmatory pass is weak evidence. This reports, per pool, the compared states, net benefit with its bound,
extra deaths with its bound, and whether every counterfactual requirement would pass. Diagnostics only."""
import argparse
import json

import numpy as np

from diagnostics.common import write_json
from skillforge.discovery import specialist as spec_mod
from skillforge.discovery.config import resolve
from skillforge.discovery.evaluator import SkillEvaluator
from skillforge.skills.runtime import compile_skill


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("skill")
    ap.add_argument("--situation", required=True)
    ap.add_argument("--metric", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(7101, 7111)))
    ap.add_argument("--tag", default="skill")
    a = ap.parse_args(argv)
    src = open(a.skill, encoding="utf-8").read()
    obj = {"name": a.tag, "description": "", "weakness": "", "situation": a.situation, "metric": a.metric, "min_effect": 0.5, "min_coverage": 0.1,
           "rationale": "", "adjustments": []}
    rows = []
    for seed in a.seeds:
        cfg = resolve({"acceptance": {"mode": "specialist"}, "evaluation": {"specialist": {"dev_seed": seed, "confirm_seed": seed + 100000}}})
        ev = SkillEvaluator(cfg)
        spec = cfg["evaluation"]["specialist"]
        cf = ev._counterfactual(compile_skill(src), obj, "dev")["summary"]
        reqs = spec_mod.requirements(cf, spec, cfg["acceptance"], "dev_cf:")
        g = cf["gate"]
        c = cf["cells"][str(g["commit"])]["controller"][str(g["checkpoint"])]
        rows.append({"seed": seed, "states": cf["branched"], "games": cf["episodes"], "net": c["net_benefit"]["mean"], "net_lb": c["net_benefit"]["lo"],
                     "deaths": c["death_delta"]["mean"], "deaths_ub": c["death_delta"]["hi"], "score": c["score_delta"]["mean"],
                     "passes": all(r["passed"] for r in reqs), "failed": [r["name"].split(":")[1] for r in reqs if not r["passed"]]})
        ev.close()
        print(rows[-1], flush=True)
    nets = [r["net"] for r in rows if r["net"] is not None]
    print(f"\n{a.tag}: pools passing every counterfactual requirement: {sum(r['passes'] for r in rows)}/{len(rows)}; net benefit across pools "
          f"mean {np.mean(nets):+.3f}, sd {np.std(nets, ddof=1):+.3f}, min {min(nets):+.3f}, max {max(nets):+.3f}; "
          f"mean bootstrap half-width (net - lb) {np.mean([r['net'] - r['net_lb'] for r in rows if r['net_lb'] is not None]):.3f}")
    write_json(f"replicate_{a.tag}.json", rows)


if __name__ == "__main__":
    main()
