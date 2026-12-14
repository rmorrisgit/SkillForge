"""PGD-3: which reward formulation separates genuine escape (survival AND continued progress, future escape room) from simply increasing ghost distance?

    python -m diagnostics.escape_rewards runs/pgd2/screen_9923_ref

Uses the per-term discounted sums every branch of a capability_screen run already recorded (no new simulation). For each formulation and each arm (escape stratum,
20-step execution and the matched directional hold): mean gain over PPO alone with one-sided 95% bounds over games. Gameplay ground truth per arm: change in
first-death rate and in pellets (separate columns, never mixed into a reward). A formulation is FAITHFUL on this data when its ranking of the arms agrees with the
gameplay ranking (Kendall tau against a lexicographic gameplay score: fewer first deaths, then more pellets) and it does not reward an arm whose gameplay is worse
than PPO alone on both outcomes. Exploratory formulations are defined here only (never presets, never used to train)."""
import itertools
import json
import os
import sys

import numpy as np

from diagnostics import planner_contrast as pc


def formulations():
    F = pc.formulations()
    keep = {k: F[k] for k in ("speedrun", "safe_speedrun", "profile_combined", "profile_survival")}
    base = {"pellet": 10.0, "level_clear": 1000.0, "step": -0.5}
    keep["distance_only"] = {"danger_margin": 10.0}                                  # what the failed objective measured, as a reward
    keep["escape_routes_only"] = {"escape_routes": 10.0}
    keep["pgd3:survive_progress"] = dict(base, life_loss=-250.0, pellet_progress=0.5)   # survival plus progress, no distance term at all
    keep["pgd3:survive_progress_room"] = dict(base, life_loss=-250.0, pellet_progress=0.5, escape_routes=10.0)   # plus future escape room
    keep["pgd3:room_gated"] = dict(base, life_loss=-500.0, pellet_progress=1.0, escape_routes=5.0, stagnation=-1.0, reversal=-0.5)
    return keep


def kendall(a, b):
    n, s = len(a), 0
    for i, j in itertools.combinations(range(n), 2):
        s += np.sign(a[i] - a[j]) * np.sign(b[i] - b[j])
    return s / max(n * (n - 1) / 2, 1)


def main(d):
    states = {r["id"]: r for r in map(json.loads, open(os.path.join(d, "states.jsonl")))}
    by = {}
    for b in map(json.loads, open(os.path.join(d, "branches.jsonl"))):
        if not b["name"].startswith("usable:"):
            by.setdefault(b["state"], {})[b["name"]] = b
    man = json.load(open(os.path.join(d, "manifest.json")))
    names = [f"{c['label']}_k20" for c in man["arms"]] + [f"{c['label']}_hold" for c in man["arms"]]
    F = formulations()
    died = lambda b: float(b["died_step"] is not None)
    rows = {}
    for nm in names:
        sub = [(states[i], bs) for i, bs in by.items() if nm in bs and "ppo" in bs and states[i]["stratum"] == "escape"]
        if len(sub) < 8:
            continue
        g = [r["game"] for r, _ in sub]
        rows[nm] = {"n": len(sub), "d_first_death": pc.boot([died(bs[nm]) - died(bs["ppo"]) for _, bs in sub], g),
                    "d_pellets": pc.boot([bs[nm]["pellets"] - bs["ppo"]["pellets"] for _, bs in sub], g),
                    "gain": {f: pc.boot([pc.ret(bs[nm], w) - pc.ret(bs["ppo"], w) for _, bs in sub], g) for f, w in F.items()}}
    arms = list(rows)
    truth = [-rows[a]["d_first_death"]["mean"] * 100 + rows[a]["d_pellets"]["mean"] for a in arms]   # lexicographic-ish: a first death outweighs any pellet change here
    worse = [a for a in arms if rows[a]["d_first_death"]["mean"] >= 0 and rows[a]["d_pellets"]["mean"] < 0]
    summary = {}
    for f in F:
        vals = [rows[a]["gain"][f]["mean"] for a in arms]
        summary[f] = {"weights": F[f], "tau_vs_gameplay": round(float(kendall(vals, truth)), 3),
                      "rewards_gameplay_worse_arms": [a for a in worse if rows[a]["gain"][f]["mean"] > 0],
                      "positive_lb_arms": [a for a in arms if rows[a]["gain"][f]["lo"] > 0]}
    out = {"dir": d, "arms": rows, "formulations": summary, "gameplay_worse_than_ppo": worse}
    json.dump(out, open(os.path.join(d, "reward_faithfulness.json"), "w"), indent=1)

    def m(x): return f"{x['mean']:+.1f}[{x['lo']:+.0f},{x['hi']:+.0f}]"
    print("arm".ljust(30), "n", "dDeath".rjust(16), "dPellets".rjust(16), *[f[:14].rjust(16) for f in F])
    for a in arms:
        r = rows[a]
        print(a[:30].ljust(30), r["n"], m(r["d_first_death"]).rjust(16), m(r["d_pellets"]).rjust(16), *[m(r["gain"][f]).rjust(16) for f in F])
    for f, s in summary.items():
        print(f"{f:28s} tau_vs_gameplay {s['tau_vs_gameplay']:+.2f}  rewards_worse {s['rewards_gameplay_worse_arms']}  lb>0 {s['positive_lb_arms']}")


if __name__ == "__main__":
    main(sys.argv[1])
