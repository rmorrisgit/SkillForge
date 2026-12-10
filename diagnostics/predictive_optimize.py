"""Deterministic search over STRATEGIC parameters (not activation radii) of the human-reference capabilities and of predictive scoring functions, with development evidence only.

    python -m diagnostics.predictive_optimize --select-on 9081 --confirm 9101 9111 --native-library PATH [--out runs/diagnostics/predictive_headroom/optimization.json]

Uses skillforge/discovery/params.py UNCHANGED (coordinate search over declared PARAM_* constants; strict improvement under a caller-supplied rank key; deterministic; bounded number
of evaluations). What changes is the fitness: the strategic outcome of the capability's one-step advice, read from the outcome tables of diagnostics/predictive_headroom.py (life loss
within 240 steps under the deterministic PPO future, relative to PPO's own action; pellets as the tie-break), not the activation gate used by the discovery evaluator. The search sees
ONLY the selection pool; the chosen values are then scored on pools the search never saw, and under other futures, so over-fitting shows. A capability that is unavailable or
errs returns the PPO action (no change)."""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def load(a):
    import pacman_gym.env as pgenv
    if a.native_library:
        pgenv.LIB = os.path.abspath(a.native_library)
    from diagnostics import feasibility as fz
    cfg, ev, _ = fz.build_evaluator(None, integrity=True)
    runner = ev._reference_runners()[0]
    pools = {}
    for seed in [a.select_on] + list(a.confirm):
        pool = json.load(open(os.path.join(ROOT, a.dir, f"pool_{seed}.json")))
        alt = os.path.join(ROOT, a.dir, f"pool_{seed}_alt.json")
        if os.path.exists(alt):
            extra = json.load(open(alt))["states"]
            for s in pool["states"]:
                s["tables"].update(extra[str(s["index"])])
        pts = runner.collect_points(seed, 1500)
        pool["raw"] = [(pts[s["index"]]["raw"], pts[s["index"]]["ticks"], pts[s["index"]]["timers"]) for s in pool["states"]]
        pools[seed] = pool
    return pools


def outcome(s, cont, act, T):
    return s["tables"][cont][str(act)][str(T)]


def score_choice(pools, seeds, choose, cont="ppo", T=240):
    """Pooled life-loss reduction and pellet gain versus the PPO action, availability and deviation, for a function choose(seed, i) -> action or None."""
    dd, dp, avail, dev, n = [], [], 0, 0, 0
    for seed in seeds:
        for i, s in enumerate(pools[seed]["states"]):
            n += 1
            act = choose(seed, i)
            if act is not None and str(act) in s["tables"][cont]:
                avail += 1
                dev += act != s["ppo_action"]
            else:
                act = s["ppo_action"]
            b, m = outcome(s, cont, s["ppo_action"], T), outcome(s, cont, act, T)
            dd.append(b["died"] - m["died"])
            dp.append(m["pellets_eaten"] - b["pellets_eaten"])
    return {"reduction": float(np.mean(dd)), "pellet_gain": float(np.mean(dp)), "availability": avail / n, "deviates": dev / max(avail, 1), "n": n}


def futures_of(pools, seeds):
    names = ["ppo|240", "ppo_eps|240", "controller|240"]
    first = pools[seeds[0]]["states"][0]["tables"]
    names += [f"{k}|240" for k in first if k.startswith("alt_")]
    return names


def cap_chooser(pools, source):
    from skillforge.skills.api import build_state
    from skillforge.skills.runtime import compile_skill
    sk = compile_skill(source)
    cache = {}

    def choose(seed, i):
        k = (seed, i)
        if k not in cache:
            raw, ticks, timers = pools[seed]["raw"][i]
            r = sk.run(build_state(raw, ticks, "stationary", timers=timers), 20000)
            cache[k] = int(r.action) if r.usable else None
        return cache[k]
    return choose


def score_chooser(pools, source, plan, h):
    from diagnostics.score_runtime import compile_score
    f = compile_score(source)
    cache = {}

    def choose(seed, i):
        k = (seed, i)
        if k not in cache:
            s = pools[seed]["states"][i]
            best = None
            for act in s["legal"]:
                v = f(outcome(s, plan, act, h))
                if best is None or v > best[0]:
                    best = (v, act)
            cache[k] = best[1]
        return cache[k]
    return choose


def run_one(label, source, make_chooser, pools, sel, conf, budget, grid):
    from skillforge.discovery import params
    rank = lambda fit: (round(fit["reduction"], 4), round(fit["pellet_gain"], 3))
    res = params.optimize(source, lambda variant: score_choice(pools, [sel], make_chooser(variant)), rank, budget, grid_points=grid)
    chosen = res["chosen_source"]
    row = {"label": label, "declared": res["declared"], "base_values": res["base_values"], "chosen_values": res["chosen_values"], "changed": res["changed"], "evaluations": res["evaluations"],
           "reason": res["reason"], "trace": [{k: v for k, v in t.items() if k in ("label", "fitness", "skipped")} for t in res["trace"]], "futures": {}}
    for tag, src in (("defaults", source), ("chosen", chosen)):
        ch = make_chooser(src)
        row[tag] = {"selection_pool": score_choice(pools, [sel], ch), "confirmation_pools": score_choice(pools, conf, ch),
                    "by_pool": {str(s): score_choice(pools, [s], ch)["reduction"] for s in [sel] + list(conf)}}
        row["futures"][tag] = {}
        for fut in futures_of(pools, conf):
            cont, T = fut.split("|")
            row["futures"][tag][fut] = score_choice(pools, conf, ch, cont, int(T))["reduction"]
    return row


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--select-on", type=int, required=True)
    ap.add_argument("--confirm", type=int, nargs="+", required=True)
    ap.add_argument("--native-library")
    ap.add_argument("--dir", default="runs/diagnostics/predictive_headroom")
    ap.add_argument("--out", default="runs/diagnostics/predictive_headroom/optimization.json")
    ap.add_argument("--budget", type=int, default=40)
    ap.add_argument("--grid", type=int, default=5)
    a = ap.parse_args(argv)
    from diagnostics import reference_capabilities as rc
    pools = load(a)
    out = {"select_on": a.select_on, "confirm": a.confirm, "fitness": "life-loss reduction vs the PPO action, deterministic-PPO future, 240 steps (pellets tie-break)", "capabilities": [], "scores": []}
    for name, src in rc.PARAMETERIZED.items():
        row = run_one(f"cap:{name}", src, lambda variant: cap_chooser(pools, variant), pools, a.select_on, a.confirm, a.budget, a.grid)
        out["capabilities"].append(row)
        d, c = row["defaults"], row["chosen"]
        print(f"cap:{name:14s} chosen {row['chosen_values']}  select {d['selection_pool']['reduction']:+.3f} -> {c['selection_pool']['reduction']:+.3f}   confirm {d['confirmation_pools']['reduction']:+.3f} -> {c['confirmation_pools']['reduction']:+.3f}", flush=True)
    for name, src in rc.SCORE_SOURCES_P.items():
        for plan, h in (("controller", 20), ("controller", 60), ("ppo", 40), ("ppo", 60)):
            row = run_one(f"score:{name}|{plan}|h{h}", src, lambda variant, plan=plan, h=h: score_chooser(pools, variant, plan, h), pools, a.select_on, a.confirm, a.budget, a.grid)
            out["scores"].append(row)
            d, c = row["defaults"], row["chosen"]
            print(f"score:{name:9s} {plan}|h{h:<3d} chosen {row['chosen_values']}  select {d['selection_pool']['reduction']:+.3f} -> {c['selection_pool']['reduction']:+.3f}   confirm {d['confirmation_pools']['reduction']:+.3f} -> {c['confirmation_pools']['reduction']:+.3f}", flush=True)
    os.makedirs(os.path.dirname(os.path.join(ROOT, a.out)), exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, a.out), "w"), indent=1, sort_keys=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
