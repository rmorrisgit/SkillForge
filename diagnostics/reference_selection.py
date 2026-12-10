"""Reference-checkpoint selection evidence (diagnostic; reads recorded evaluations, optionally plays fresh matched games).

    python -m diagnostics.reference_selection --recorded
    python -m diagnostics.reference_selection --fresh --games 100 --seed 9600

--recorded: per speedrun/score/balanced run, completion rate, pellet fraction of the first level and deaths of EVERY recorded checkpoint evaluation
(det_noop30 and sto_fixed suites), reported as mean and spread over checkpoints, so that one lucky evaluation does not stand for a run.
--fresh: the final model of every run plays the same seeded starts (not used by any earlier evaluation), reporting completion, first-level pellet
fraction, steps, deaths and the 95% Wilson interval of the completion rate. Selection rule (documented before it was applied, docs/EXPERIMENTS_SPEEDRUN.md):
references are chosen by configuration and by being close to the MEDIAN of their configuration's seeds on fresh games, never by the best number."""
import argparse
import glob
import json
import math
import os

import numpy as np

from diagnostics.common import ROOT, write_json
from skillforge.discovery import reference as ref_mod

SUITES = ("det_noop30", "sto_fixed")


def wilson(k, n, z=1.96):
    if n == 0:
        return (None, None)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(c - h, 3), round(c + h, 3))


def runs():
    out = []
    for cfgp in sorted(glob.glob(os.path.join(ROOT, "runs", "*", "config.json"))):
        d = os.path.dirname(cfgp)
        name = os.path.basename(d)
        if not name.startswith(("speedrun_1M", "score_1M", "balanced_1M")) or not os.path.exists(os.path.join(d, "model.zip")):
            continue
        cfg = json.load(open(cfgp))
        out.append((name, d, cfg))
    return out


def recorded():
    rows = []
    for name, d, cfg in runs():
        ev = os.path.join(d, "evals.jsonl")
        recs = [json.loads(l) for l in open(ev)] if os.path.exists(ev) else []
        row = {"run": name, "ent_coef": cfg["ppo"]["ent_coef"], "seed": cfg["train"]["seed"], "gamma": cfg["ppo"]["gamma"], "life_loss": cfg["reward"]["weights"]["life_loss"],
               "checkpoints": [r["timesteps"] for r in recs]}
        for s in SUITES:
            comp = [r["suites"][s]["summary"]["completion_rate"] for r in recs if s in r["suites"]]
            frac = [r["suites"][s]["summary"]["first_level_fraction"]["mean"] for r in recs if s in r["suites"]]
            steps = [r["suites"][s]["summary"]["steps"]["mean"] for r in recs if s in r["suites"]]
            late = lambda x: x[len(x) // 2:] if x else x                        # second half of training: the policy that would be used
            row[s] = {"completion_mean_late": round(float(np.mean(late(comp))), 3) if comp else None, "completion_max": max(comp) if comp else None,
                      "completion_final": comp[-1] if comp else None, "pellet_fraction_mean_late": round(float(np.mean(late(frac))), 3) if frac else None,
                      "pellet_fraction_sd_late": round(float(np.std(late(frac))), 3) if frac else None, "steps_mean_late": round(float(np.mean(late(steps)))) if steps else None,
                      "evaluations": len(comp)}
        rows.append(row)
    return rows


def fresh(games, seed):
    from skillforge.discovery import weakness
    spec = {"noop_max": 30}
    rows = []
    for name, d, cfg in runs():
        rel = os.path.relpath(d, ROOT)
        runner = ref_mod.ReferenceRunner({"name": name, "run": rel}, {"checkpoints": [20], "horizon": 20, "noop_max": 30, "reference_seed": 31,
                                                                      "max_games": 1, "max_steps_per_game": 1, "stride": 1})
        try:
            rng = np.random.default_rng(seed)
            gs = [runner.play_game(lambda obs, raw, pe, r=runner: r.act(obs, raw), rng, max_steps=10000) for _ in range(games)]
        finally:
            runner.close()
        done = [g for g in gs if any(r[1] >= 1 for r in g["trace"])]                          # reached level index 1 = cleared the first level
        comp = len(done)
        frac = [1 - (g["trace"][-1][8] / 244.0) if not any(r[1] >= 1 for r in g["trace"]) else 1.0 for g in gs]
        steps = [len(g["trace"]) for g in gs]
        deaths = sum(1 for g in gs for j in range(1, len(g["trace"])) if g["trace"][j][0] < g["trace"][j - 1][0]) + sum(g["terminated"] for g in gs)
        clear = [next(i for i, r in enumerate(g["trace"]) if r[1] >= 1) for g in done]
        rows.append({"run": name, "ent_coef": cfg["ppo"]["ent_coef"], "seed": cfg["train"]["seed"], "games": games, "completed": comp,
                     "completion_rate": comp / games, "completion_ci95": wilson(comp, games), "pellet_fraction_mean": round(float(np.mean(frac)), 3),
                     "steps_mean": round(float(np.mean(steps))), "deaths_per_1000_steps": round(1000 * deaths / max(sum(steps), 1), 2),
                     "clear_steps_median": float(np.median(clear)) if clear else None})
        print(rows[-1], flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recorded", action="store_true")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--seed", type=int, default=9600)
    a = ap.parse_args()
    out = {}
    if a.recorded:
        out["recorded"] = recorded()
        for r in out["recorded"]:
            d = r["det_noop30"]
            s = r["sto_fixed"]
            print(f"{r['run']:46s} ent {r['ent_coef']:<5} seed {r['seed']} | det_noop30 completion late-mean {d['completion_mean_late']} max {d['completion_max']} pellets {d['pellet_fraction_mean_late']}+-{d['pellet_fraction_sd_late']} "
                  f"({d['evaluations']} evals) | sto_fixed completion late-mean {s['completion_mean_late']} max {s['completion_max']} pellets {s['pellet_fraction_mean_late']}")
    if a.fresh:
        out["fresh"] = fresh(a.games, a.seed)
    write_json("reference_selection.json", out)


if __name__ == "__main__":
    main()
