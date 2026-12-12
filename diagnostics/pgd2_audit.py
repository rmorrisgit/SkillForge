"""PGD-3 audit of a capability_screen directory: what the capabilities actually did (durations, terminations) and whether the objective's own signal
(distance from danger) agrees with the outcomes that matter.

    python -m diagnostics.pgd2_audit runs/pgd2/screen_9921_main [OUT.json]

Per candidate (escape stratum, 20-step option, and the matched hold):
    usable rate, mean executed steps, share ended by each termination reason (capability_none, masked, error, life_lost, level_clear, episode_end, max_steps)
    mean change vs PPO alone in each recorded reward term (danger_margin, escape_routes, pellet_progress, pellet, life_loss, ...) and in first deaths
Then the rank correlation, across candidates, between the change in a proxy term and the change in the gameplay outcomes (Goodhart check)."""
import json
import os
import sys

import numpy as np

TERMS = ("danger_margin", "escape_routes", "pellet_progress", "pellet", "life_loss", "region_clear", "exploration", "reversal", "stagnation", "repetition")


def main(d, out=None):
    states = {r["id"]: r for r in map(json.loads, open(os.path.join(d, "states.jsonl")))}
    man = json.load(open(os.path.join(d, "manifest.json")))
    arm = {c["label"]: c["arm"] for c in man["arms"]}
    by = {}
    for b in map(json.loads, open(os.path.join(d, "branches.jsonl"))):
        if b["name"].startswith("usable:"):
            continue
        by.setdefault(b["state"], {})[b["name"]] = b
    res = {}
    for lab in arm:
        nm = f"{lab}_k20"
        rows = [(states[i], bs) for i, bs in by.items() if nm in bs and "ppo" in bs and states[i]["stratum"] == "escape"]
        if not rows:
            continue
        opt = [bs[nm].get("option") or {} for _, bs in rows]
        reasons = {}
        for o in opt:
            reasons[o.get("reason")] = reasons.get(o.get("reason"), 0) + 1
        steps = [o.get("steps", 0) for o in opt]
        hold = [bs[f"{lab}_hold"] for _, bs in rows if f"{lab}_hold" in bs]
        dterm = {t: float(np.mean([bs[nm]["sum"].get(t, 0.0) - bs["ppo"]["sum"].get(t, 0.0) for _, bs in rows])) for t in TERMS}
        died = lambda b: float(b["died_step"] is not None)
        res[lab] = {"arm": arm[lab], "states": len(rows), "executed_steps_mean": round(float(np.mean(steps)), 2), "executed_steps_median": float(np.median(steps)),
                    "share_ge_10_steps": round(float(np.mean([s >= 10 for s in steps])), 3), "share_hit_max_20": round(float(np.mean([s >= 20 for s in steps])), 3),
                    "terminations": {k: round(v / len(rows), 3) for k, v in reasons.items()},
                    "d_first_death": round(float(np.mean([died(bs[nm]) - died(bs["ppo"]) for _, bs in rows])), 3),
                    "d_terms": {k: round(v, 3) for k, v in dterm.items()},
                    "matched_hold_mean_steps": round(float(np.mean([h.get("intervention_steps", 0) for h in hold])), 2) if hold else None}
    # Goodhart check: across candidates, does the change in the distance-type terms track the change in survival/pellets?
    labs = [l for l in res if res[l]["states"] >= 20]
    def rank(v):
        return np.argsort(np.argsort(v)).astype(float)
    def rho(a, b):
        if len(a) < 4:
            return None
        ra, rb = rank(a), rank(b)
        return round(float(np.corrcoef(ra, rb)[0, 1]), 3)
    check = {}
    for t in ("danger_margin", "escape_routes", "pellet_progress"):
        x = [res[l]["d_terms"][t] for l in labs]
        check[t] = {"rank_corr_with_d_first_death_reduction": rho(x, [-res[l]["d_first_death"] for l in labs]),
                    "rank_corr_with_d_pellet": rho(x, [res[l]["d_terms"]["pellet"] for l in labs])}
    res["_goodhart_check"] = {"candidates": labs, "by_term": check}
    if out:
        json.dump(res, open(out, "w"), indent=1)
    for lab, r in res.items():
        if lab.startswith("_"):
            continue
        print(f"{lab:26s} {r['arm']:10s} n={r['states']:3d} steps mean {r['executed_steps_mean']:5.1f} med {r['executed_steps_median']:4.0f} >=10:{r['share_ge_10_steps']:.2f} max20:{r['share_hit_max_20']:.2f} "
              f"end {r['terminations']} dDeath {r['d_first_death']:+.2f} dMargin {r['d_terms']['danger_margin']:+.1f} dEscRoutes {r['d_terms']['escape_routes']:+.1f} "
              f"dPelProg {r['d_terms']['pellet_progress']:+.1f} dPellet {r['d_terms']['pellet']:+.1f} holdSteps {r['matched_hold_mean_steps']}")
    print(json.dumps(res["_goodhart_check"], indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
