"""Compare discovery experiment arms from their run records (no model call, no evaluation).

    python -m diagnostics.compare_runs runs/exp_speedrun [--out runs/diagnostics/compare_exp_speedrun.json]

Layout expected (made by scripts/run_speedrun_matrix.ps1): <root>/<arm>/s<seed>/discovery/<run id>/{result.json, candidates/*/{candidate,evaluation}.json}.
Per arm: runs, screened or accepted, how far candidates got, how many behaviourally distinct candidates were evaluated, the objectives the curriculum
chose, the best primary-reference net-benefit lower bound reached in the development stage, programmer calls, and wall time (generation + evaluation).
These are the comparison metrics of docs/research/EXPERIMENTS_SPEEDRUN.md. Three seeds per arm cannot separate small differences; the table is descriptive."""
import argparse
import collections
import glob
import json
import os
import statistics

STAGES = ["structural", "dev", "dev_pcf", "heldout", "heldout_pcf"]


def load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def primary_cell(report):
    stage = report["stages"].get("dev_pcf") or {}
    s = stage.get("summary") or {}
    g = s.get("gate") or {}
    cell = ((s.get("cells") or {}).get(str(g.get("commit")), {}).get(g.get("reference"), {})).get(str(g.get("checkpoint")))
    return (s, cell) if cell else (s, None)


def run_row(run_dir):
    res = load(os.path.join(run_dir, "result.json"))
    m = res["metrics"]
    best, furthest, objs, behaviours, evaluated = None, -1, [], set(), 0
    pcf = []
    for cp in glob.glob(os.path.join(run_dir, "candidates", "*", "evaluation.json")):
        rep = load(cp)
        evaluated += 1
        behaviours.add(rep.get("behaviour_fingerprint"))
        furthest = max(furthest, STAGES.index(rep["last_stage"]) if rep["last_stage"] in STAGES else -1)
        s, cell = primary_cell(rep)
        if cell:
            pcf.append({"net_lb": cell["net_benefit"]["lo"], "net": cell["net_benefit"]["mean"], "death_ub": cell["death_delta"]["hi"], "branched": s["branched"],
                        "pellets": (cell.get("pellet_delta_ci") or {}).get("mean")})
        o = rep["objective"]
        objs.append(f"{o['situation']}/{o['metric']}")
    top = max((p for p in pcf if p["net_lb"] is not None), key=lambda p: p["net_lb"], default=None)
    return {"run": run_dir, "status": res["status"], "accepted": any(o["status"] == "accepted" for o in res["objectives"]),
            "screened": m.get("skills_screened", 0) > 0, "objectives": sorted(set(objs)), "candidates_evaluated": evaluated,
            "distinct_behaviours": len(behaviours - {None}), "behaviour_duplicates": m.get("behaviour_duplicates"), "code_duplicates": m.get("duplicate_proposals"),
            "furthest_stage": STAGES[furthest] if furthest >= 0 else None, "reached_dev_pcf": len(pcf), "best_net_lb": top["net_lb"] if top else None,
            "best_net": top["net"] if top else None, "best_death_ub": top["death_ub"] if top else None, "best_pellet_delta": top["pellets"] if top else None,
            "programmer_calls": (m["per_role"].get("programmer") or {}).get("calls"), "critic_calls": (m["per_role"].get("critic") or {}).get("calls", 0),
            "seconds": round((m.get("generation_seconds") or 0) + (m.get("evaluation_seconds") or 0))}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    arms = collections.defaultdict(list)
    for res in sorted(glob.glob(os.path.join(a.root, "*", "*", "discovery", "*", "result.json"))):
        run_dir = os.path.dirname(res)
        arms[os.path.relpath(run_dir, a.root).split(os.sep)[0]].append(run_row(run_dir))
    table = {}
    print(f"{'arm':34s} runs screened/accepted  furthest-stage reached  distinct-behaviours/evaluated  best net lb (mean)  critic calls  minutes/run   objectives")
    for arm, rows in sorted(arms.items()):
        lbs = [r["best_net_lb"] for r in rows if r["best_net_lb"] is not None]
        stage = collections.Counter(r["furthest_stage"] for r in rows)
        objs = collections.Counter(o for r in rows for o in r["objectives"])
        table[arm] = {"runs": len(rows), "screened": sum(r["screened"] for r in rows), "accepted": sum(r["accepted"] for r in rows), "furthest_stage": dict(stage),
                      "reached_dev_pcf": sum(1 for r in rows if r["reached_dev_pcf"]), "evaluated": sum(r["candidates_evaluated"] for r in rows),
                      "distinct_behaviours": sum(r["distinct_behaviours"] for r in rows), "best_net_lb_mean": round(statistics.fmean(lbs), 3) if lbs else None,
                      "best_net_lb_values": [round(v, 3) for v in lbs], "critic_calls": sum(r["critic_calls"] for r in rows),
                      "minutes_per_run": round(statistics.fmean(r["seconds"] for r in rows) / 60, 1), "objectives": dict(objs), "rows": rows}
        t = table[arm]
        print(f"{arm:34s} {t['runs']:4d} {t['screened']}/{t['accepted']:<18} {dict(stage)!s:28s} {t['distinct_behaviours']:3d}/{t['evaluated']:<24d} "
              f"{t['best_net_lb_mean'] if t['best_net_lb_mean'] is not None else 'n/a'!s:19s} {t['critic_calls']:<13d} {t['minutes_per_run']:<12} {dict(objs)}")
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w", encoding="utf-8", newline="\n") as f:
            json.dump(table, f, indent=1, default=str)


if __name__ == "__main__":
    main()
