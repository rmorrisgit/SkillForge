"""D8: pilot comparison of refinement strategies with the real local model, under the FROZEN specialist protocol (no requirement changed).

    python -m diagnostics.refinement_ablation [--seeds 1 2 3] [--arms critic evaluator_only best_of_n]

Arms (same objective, same evaluator and pools, same programmer budget of 4 candidates, same temperature):
  critic          the current workflow: evaluator report + critic advice feed the next revision
  evaluator_only  the critic call is disabled; the next revision sees the evaluator's report only
  best_of_n       no revision: four independent proposals from the same first prompt with different seeds (FunSearch-style sampling, no islands)
Reported per run: candidates evaluated, behaviourally distinct candidates, best development counterfactual net benefit (lower bound) and
extra-death bound reached, furthest stage, accepted or not. A pilot: 3 seeds of a 7B model cannot separate small effects."""
import argparse
import json
import os
import tempfile
import time

from diagnostics.common import write_json
from skillforge.discovery import config as dcfg
from skillforge.discovery.cli import build_workflow
from skillforge.discovery.evaluator import SkillEvaluator
from skillforge.discovery.llm import OllamaProvider
from skillforge.discovery.schemas import parse_objective
from skillforge.skills.library import Library
from tests.gameplay_controls import FLEE_OBJECTIVE

CHASE_OBJECTIVE = {"name": "chase_edible", "description": "step toward the nearest frightened ghost", "weakness": "pilot objective",
                   "situation": "frightened_present", "metric": "frightened_distance_gain", "min_effect": 0.5, "min_coverage": 0.1}
ARMS = {"critic": {}, "evaluator_only": {}, "best_of_n": {"discovery.max_revisions": 0, "discovery.proposals_per_revision": 4}}


def cf_numbers(report):
    cf = (report["stages"].get("dev_cf") or {}).get("summary") or {}
    g = cf.get("gate") or {}
    cell = ((cf.get("cells") or {}).get(str(g.get("commit")), {}).get("controller", {})).get(str(g.get("checkpoint")))
    if not cell:
        return None
    return {"net_lb": cell["net_benefit"]["lo"], "net": cell["net_benefit"]["mean"], "death_ub": cell["death_delta"]["hi"], "n": cf["branched"]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    ap.add_argument("--config", default="configs/discovery_specialist.toml")
    ap.add_argument("--objective", choices=["chase", "flee"], default="chase")
    ap.add_argument("--temperature", type=float, default=None, help="programmer sampling temperature (default: the config's 0.2)")
    a = ap.parse_args(argv)
    base = dcfg.load(a.config)
    ev = SkillEvaluator(base)
    chosen = FLEE_OBJECTIVE if a.objective == "flee" else CHASE_OBJECTIVE
    obj = parse_objective(json.dumps(chosen), base["acceptance"])
    rows = []
    for seed in a.seeds:
        for arm in a.arms:
            sets = [f"llm.model=qwen2.5-coder:7b", f"llm.seed={seed}", "discovery.backend=direct", "discovery.max_revisions=3"]
            sets += [f"{k}={v}" for k, v in ARMS[arm].items()]
            if a.temperature is not None:
                sets.append(f"llm.agents.programmer.temperature={a.temperature}")
            cfg = dcfg.load(a.config, sets)
            tmp = os.path.join(os.path.dirname(__file__), "..", "runs", "diagnostics", "ablation", f"{arm}_seed{seed}" + (f"_t{a.temperature}" if a.temperature is not None else ""))
            if True:
                wf = build_workflow(cfg, Library(tmp), OllamaProvider(), evaluator=ev)
                if arm == "evaluator_only":
                    wf._critique = lambda *x, **k: None
                    wf._advisory_critique = lambda *x, **k: None
                t = time.time()
                summary = wf.run(obj.to_dict())
                reports = []
                for c in wf.candidates:
                    p = os.path.join(wf.run_dir, "candidates", c["candidate_id"], "evaluation.json")
                    if os.path.exists(p):
                        reports.append((c, json.load(open(p))))
                numbers = [(cf_numbers(r), r) for _, r in reports]
                numbers = [(n, r) for n, r in numbers if n]
                best = max(numbers, key=lambda x: x[0]["net_lb"]) if numbers else None
                row = {"arm": arm, "seed": seed, "candidates_evaluated": len(reports), "distinct_behaviours": len({r.get("behaviour_fingerprint") for _, r in reports}),
                       "reached_dev_cf": len(numbers), "best_net_lb": best[0]["net_lb"] if best else None, "best_net": best[0]["net"] if best else None,
                       "best_death_ub": best[0]["death_ub"] if best else None, "furthest": max((r["last_stage"] for _, r in reports), key=lambda s: ["structural", "dev", "dev_cf", "dev_gameplay"].index(s) if s in ["structural", "dev", "dev_cf", "dev_gameplay"] else 9, default=None),
                       "accepted": summary["status"] == "accepted", "seconds": round(time.time() - t), "status": summary["status"],
                       "critic_calls": summary["metrics"]["per_role"].get("critic", {}).get("calls", 0),
                       "candidate_outcomes": [(c["candidate_id"], c.get("outcome"), c.get("last_stage"), (c.get("failed_requirements") or [])[:3]) for c in wf.candidates]}
                rows.append(row)
                print(row, flush=True)
    write_json(f"refinement_ablation_{a.objective}" + (f"_t{a.temperature}" if a.temperature is not None else "") + ".json", rows)
    ev.close()


if __name__ == "__main__":
    main()
