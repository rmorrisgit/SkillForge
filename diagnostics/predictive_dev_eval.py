"""Bounded DEVELOPMENT evaluation of the human-reference predictive capabilities against primitive and scripted baselines. Not an experiment of record:
development seeds only (scenarios 101, gameplay 303; both already inspected), no confirmatory seed, no protocol, nothing registered.

    python -m diagnostics.predictive_dev_eval [--out DIR] [--names ...] [--episodes 8] [--max-steps 3000] [--branch-states 150]

A  Paired branches. On development states (seed 101, with native snapshots) where the capability is available, its action and each baseline action
   are branched from the same snapshot, then the pathfinding controller plays 60 steps. Baselines: the controller's own action (scripted), a uniformly
   random legal action (primitive, seeded), NOOP (keep going, primitive). Reported: life-lost rate and pellets eaten per option.
B  Forced-use gameplay (matched starts, seed 303). The capability acts wherever it is available, the controller elsewhere; compared with the
   controller alone, with the hand-written reactive flee-within-3 control (diagnostics.feasibility.FLEE_WITHIN3) and with a GATED-RANDOM control
   for each capability (random legal action exactly where the capability is available), which separates the capability's choice from its gate.
Writes DIR/results.json and DIR/results.md."""
import argparse
import datetime
import json
import os
import random
import sys
import time

import numpy as np

from skillforge.discovery import config as dcfg
from skillforge.skills.runtime import SkillResult, compile_skill

ROOT = dcfg.ROOT


class GatedRandom:
    """A random legal action exactly where `inner` is usable (deterministic per state); unavailable elsewhere."""
    kind = "control"

    def __init__(self, inner):
        self.inner = inner

    def run(self, state, step_budget=20000):
        r = self.inner.run(state, step_budget)
        if not r.usable:
            return r
        legal = state.get("legal_actions")
        x, y = state.get("player").get("tile")
        a = random.Random(state.get("time").get("ticks") * 4099 + x * 97 + y).choice(legal)
        return SkillResult(int(a), r.steps)


def branches(ev, skill, max_states, horizon, seed=7):
    rng = np.random.default_rng(seed)
    rows = {k: {"life_lost": 0, "pellets": 0} for k in ("capability", "controller", "random_legal", "noop")}
    n = differs = 0
    for s in ev.dev():
        if n >= max_states:
            break
        r = skill.run(ev._state(s), 20000)
        if not r.usable:
            continue
        legal = list(ev._state(s).get("legal_actions"))
        choices = {"capability": r.action, "controller": s.baseline_action if s.baseline_action in legal else legal[0],
                   "random_legal": int(rng.choice(legal)), "noop": 0 if 0 in legal else legal[0]}
        from skillforge.predictive.evaluator import same_move
        differs += not same_move(r.action, s.baseline_action, s.raw)
        for k, a in choices.items():
            o = ev.sim.branch(s.snapshot, a, horizon, "controller")
            rows[k]["life_lost"] += int(o["life_lost"])
            rows[k]["pellets"] += o["pellets_eaten"]
        n += 1
    return {"states": n, "differs_from_controller": differs, "horizon": horizon,
            "options": {k: {"life_lost_rate": round(v["life_lost"] / n, 3) if n else None, "pellets_mean": round(v["pellets"] / n, 2) if n else None}
                        for k, v in rows.items()}}


def cost(ev, skill, states=200):
    t, steps = [], []
    for s in ev.dev()[:states]:
        st = ev._state(s)
        t0 = time.perf_counter()
        r = skill.run(st, 20000)
        t.append(time.perf_counter() - t0)
        steps.append(r.steps)
    return {"ms_mean": round(1e3 * float(np.mean(t)), 3), "ms_p99": round(1e3 * float(np.percentile(t, 99)), 3),
            "interpreter_steps_mean": round(float(np.mean(steps)), 1), "interpreter_steps_max": int(max(steps))}


def agreement(ev, skills):
    """Pairwise: on development states where both capabilities are available, the share where they choose the same move (NOOP = heading)."""
    from skillforge.predictive.evaluator import same_move
    acts = {n: [] for n in skills}
    for s in ev.dev():
        st = ev._state(s)
        for n, sk in skills.items():
            r = sk.run(st, 20000)
            acts[n].append(r.action if r.usable else None)
    names, out = list(skills), {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            both = [(x, y, s.raw) for x, y, s in zip(acts[a], acts[b], ev.dev()) if x is not None and y is not None]
            out[f"{a}|{b}"] = {"states_both_available": len(both),
                               "same_move": round(sum(same_move(x, y, raw) for x, y, raw in both) / len(both), 3) if both else None}
    out["availability"] = {n: round(sum(x is not None for x in v) / len(v), 3) for n, v in acts.items()}
    return out


def game_row(g, key):
    s = g[key]
    return {k: round(float(s[k]), 3) for k in ("steps_mean", "deaths_per_1000_steps", "score_mean", "pellets_mean", "completion_rate", "game_over_rate", "skill_usage")}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out")
    p.add_argument("--names", nargs="+", default=["margin_escape", "route_planner", "pellet_lure"])
    p.add_argument("--episodes", type=int, default=8)
    p.add_argument("--max-steps", type=int, default=3000)
    p.add_argument("--branch-states", type=int, default=150)
    p.add_argument("--horizon", type=int, default=60)
    p.add_argument("--gameplay-seed", type=int, default=303, help="development gameplay seed (303; 404 is the other already-inspected gameplay seed)")
    a = p.parse_args(argv)
    out = os.path.abspath(a.out or os.path.join(ROOT, "runs", "predictive_dev_eval", datetime.datetime.now().strftime("%Y%m%d-%H%M%S")))
    os.makedirs(out, exist_ok=False)
    from diagnostics.feasibility import FLEE_WITHIN3
    from skillforge.predictive.evaluator import PredictiveEvaluator
    from skillforge.predictive.reference import composed
    cfg = dcfg.load(None, [f"predictive.gameplay.episodes={a.episodes}", f"predictive.gameplay.max_steps={a.max_steps}", f"predictive.gameplay.seed={a.gameplay_seed}"])
    ev = PredictiveEvaluator(cfg)
    seed = ev.p["gameplay"]["seed"]
    res = {"protocol": {"scenario_seed": ev.ev["dev_seed"], "gameplay_seed": seed, "episodes": a.episodes, "max_steps": a.max_steps, "branch_horizon": a.horizon,
                        "branch_states": a.branch_states, "evidence": "development only; human-reference capabilities"}, "capabilities": {}, "controls": {}}
    t0 = time.perf_counter()
    try:
        base = ev._gameplay(compile_skill(FLEE_WITHIN3), "flee", seed)
        res["controls"]["controller"] = game_row(base, "baseline")
        res["controls"]["flee_within_3"] = game_row(base, "with_skill")
        for name in a.names:
            sk = compile_skill(composed(name))
            row = {"origin_class": "human_reference", "cost": cost(ev, sk), "branches": branches(ev, sk, a.branch_states, a.horizon)}
            row["gameplay"] = game_row(ev._gameplay(sk, name, seed), "with_skill")
            row["gameplay_gated_random"] = game_row(ev._gameplay(GatedRandom(sk), name + "_rand", seed), "with_skill")
            res["capabilities"][name] = row
            print(name, json.dumps(row), flush=True)
        res["agreement"] = agreement(ev, {n: compile_skill(composed(n)) for n in a.names})
    finally:
        ev.close()
    res["seconds"] = round(time.perf_counter() - t0, 1)
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump(res, f, indent=1)
    md = render(res)
    with open(os.path.join(out, "results.md"), "w") as f:
        f.write(md)
    print(md)
    return 0


def render(res):
    L = ["### A. Paired branches (development states where the capability is available; then controller for %d steps)\n" % res["protocol"]["branch_horizon"],
         "| capability | states | differs from controller | capability | controller | random legal | NOOP |", "|---|---|---|---|---|---|---|"]
    fmt = lambda o: f"{o['life_lost_rate']:.3f} / {o['pellets_mean']:.1f}" if o["life_lost_rate"] is not None else "n/a"
    for n, r in res["capabilities"].items():
        b = r["branches"]
        L.append(f"| `{n}` | {b['states']} | {b['differs_from_controller']} | " + " | ".join(fmt(b["options"][k]) for k in ("capability", "controller", "random_legal", "noop")) + " |")
    L.append("\nCells: life-lost rate / mean pellets eaten in the branch.\n")
    L += ["### B. Forced-use gameplay (matched starts, %d episodes, %d-step limit)\n" % (res["protocol"]["episodes"], res["protocol"]["max_steps"]),
          "| policy | steps | deaths / 1000 steps | score | pellets | level 1 cleared | game over | acted on |", "|---|---|---|---|---|---|---|---|"]
    row = lambda name, g: f"| {name} | {g['steps_mean']:.0f} | {g['deaths_per_1000_steps']:.2f} | {g['score_mean']:.0f} | {g['pellets_mean']:.0f} | {g['completion_rate']:.2f} | {g['game_over_rate']:.2f} | {g['skill_usage']:.2f} |"
    L.append(row("controller alone", res["controls"]["controller"]))
    L.append(row("controller + flee-within-3 (reactive control)", res["controls"]["flee_within_3"]))
    for n, r in res["capabilities"].items():
        L.append(row(f"controller + `{n}`", r["gameplay"]))
        L.append(row(f"controller + gated random ({n}'s availability)", r["gameplay_gated_random"]))
    ag = res.get("agreement") or {}
    if ag:
        L.append("\n### Distinctness (development states where both are available)\n")
        L += ["| pair | states | same move |", "|---|---|---|"]
        L += [f"| {k.replace('|', ' / ')} | {v['states_both_available']} | {v['same_move']} |" for k, v in ag.items() if k != "availability"]
        L.append("\nAvailability on development states: " + ", ".join(f"`{n}` {v:.2f}" for n, v in ag["availability"].items()) + "\n")
    L.append("\n### Cost per call (development states)\n")
    L += ["| capability | ms mean | ms p99 | interpreter steps mean | max |", "|---|---|---|---|---|"]
    for n, r in res["capabilities"].items():
        c = r["cost"]
        L.append(f"| `{n}` | {c['ms_mean']} | {c['ms_p99']} | {c['interpreter_steps_mean']} | {c['interpreter_steps_max']} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    sys.exit(main())
