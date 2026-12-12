"""Pool several planner_replicate directories (independent held-out samples) and re-estimate each cell on the union.

    python -m diagnostics.replicate_pool OUT.json DIR [DIR ...]

State ids are namespaced per directory; games stay separate clusters for the bootstrap. Output: per stratum (escape, later) x privilege (all, clean, exposed),
the gain of planner_k{1,5,10,20,40} and hold_k{5,10,20,40} over the policy alone under speedrun / safe_speedrun / profile_combined, first-death change, and the
planner-minus-hold difference. Same one-sided 95% bounds as planner_replicate."""
import json
import os
import sys

import numpy as np

from diagnostics import planner_contrast as pc
from diagnostics.planner_replicate import DURATIONS, FORMS


def load_all(dirs):
    states, by = {}, {}
    for di, d in enumerate(dirs):
        for r in map(json.loads, open(os.path.join(d, "states.jsonl"))):
            r["id"], r["game"] = (di, r["id"]), f"{di}:{r['game']}"
            states[r["id"]] = r
        for b in map(json.loads, open(os.path.join(d, "branches.jsonl"))):
            by.setdefault((di, b["state"]), {})[b["name"]] = b
    for sid, bs in by.items():
        states[sid]["exposed"] = bool("frightened_present" in states[sid]["situations"] or any(b.get("frightened_seen") for b in bs.values()))
    return states, by


def main(out, dirs):
    states, by = load_all(dirs)
    F = pc.formulations()
    res = {"dirs": dirs, "cells": {}}
    names = [f"planner_k{k}" for k in DURATIONS] + [f"hold_k{k}" for k in DURATIONS if k > 1] + ["short_k20", "controller_k20", "cap:ra_safe_pellet_k20", "cap:danger_avoid_k20"]
    died = lambda b: float(b["died_step"] is not None)
    for st in ("escape", "later"):
        for grp in ("all", "clean", "exposed"):
            items = [(states[i], bs) for i, bs in by.items() if "ppo" in bs and not bs["ppo"]["control"] and states[i]["stratum"] == st
                     and (grp == "all" or states[i]["exposed"] == (grp == "exposed"))]
            cell = {"states": len(items), "branches": {}}
            for nm in names:
                sub = [(r, bs) for r, bs in items if nm in bs]
                if not sub:
                    continue
                g = [r["game"] for r, _ in sub]
                c = {"n": len(sub), **{f"gain_{f}": pc.boot([pc.ret(bs[nm], F[f]) - pc.ret(bs["ppo"], F[f]) for _, bs in sub], g) for f in FORMS if f != "context"},
                     "d_first_death": pc.boot([died(bs[nm]) - died(bs["ppo"]) for _, bs in sub], g),
                     "d_pellets": pc.boot([bs[nm]["pellets"] - bs["ppo"]["pellets"] for _, bs in sub], g)}
                if nm.startswith("planner_k") and nm != "planner_k1":
                    hn = nm.replace("planner", "hold")
                    s2 = [(r, bs) for r, bs in sub if hn in bs]
                    if s2:
                        g2 = [r["game"] for r, _ in s2]
                        c["minus_hold"] = {f: pc.boot([pc.ret(bs[nm], F[f]) - pc.ret(bs[hn], F[f]) for _, bs in s2], g2) for f in ("speedrun", "safe_speedrun", "profile_combined")}
                cell["branches"][nm] = c
            res["cells"][f"{st}|{grp}"] = cell
    json.dump(res, open(out, "w"), indent=1)

    def m(x): return "n/a" if x["mean"] is None else f"{x['mean']:+.1f}[{x['lo']:+.0f},{x['hi']:+.0f}]"
    for k, cell in res["cells"].items():
        print(f"== {k}: {cell['states']} states")
        for nm, c in cell["branches"].items():
            mh = f" | -hold spd {m(c['minus_hold']['speedrun'])} safe {m(c['minus_hold']['safe_speedrun'])}" if "minus_hold" in c else ""
            print(f"  {nm:24s} n={c['n']:3d} spd {m(c['gain_speedrun'])} safe {m(c['gain_safe_speedrun'])} comb {m(c['gain_profile_combined'])} dDeath {m(c['d_first_death'])} dPel {m(c['d_pellets'])}{mh}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
