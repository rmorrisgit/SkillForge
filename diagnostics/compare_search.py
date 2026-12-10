"""Compare the arms of diagnostics.discovery_matrix from run records alone (no model call, no evaluation, no game).

    python -m diagnostics.compare_search runs/exp_search [--out runs/diagnostics/compare_exp_search.json]

Per arm (all seeds pooled, per-run rows kept):
  calls and runtime      programmer and critic calls; generation, screening, parameter-search, full-evaluation seconds; their sum is the total computational cost
  structural validity    share of generated candidates that passed the structural stage
  runtime reliability    share of structurally valid, distinct candidates that ran without runtime errors or masked actions on the development states
  distinct behaviours    different development action fingerprints
  development fitness    the best share of development behaviour requirements met by any candidate, and how many candidates passed them all
  counterfactual         the best primary-reference net-benefit lower bound and mean reached in the development counterfactual stage, and how many candidates got that far
  parameter search       declared / changed / evaluations / seconds (independent_opt and curriculum_opt)
  confirmation           candidates with a confirmation.json, and how many were accepted (a separate, deliberate step: diagnostics.discovery_matrix --confirm)
  skill class            pure_llm or llm_parameter_optimized for every candidate that reached the full evaluation
Three seeds per arm cannot separate small differences; read the table as descriptive."""
import argparse
import collections
import glob
import json
import os
import statistics

from diagnostics.compare_runs import load, primary_cell


def candidate_rows(run_dir):
    rows = []
    for cdir in sorted(glob.glob(os.path.join(run_dir, "candidates", "*"))):
        cj = os.path.join(cdir, "candidate.json")
        if not os.path.exists(cj):
            continue
        c = load(cj)
        row = {"id": c["candidate_id"], "outcome": c.get("outcome"), "skill_class": c.get("skill_class", "pure_llm"), "last_stage": c.get("last_stage"),
               "fingerprint": c.get("behaviour_fingerprint"), "generation_s": c.get("generation_s", 0) or 0, "evaluation_s": c.get("evaluation_s", 0) or 0,
               "screen_s": c.get("screen_s", 0) or 0}
        ev = os.path.join(cdir, "evaluation.json")
        if os.path.exists(ev):
            rep = load(ev)
            dev = rep["stages"].get("dev") or {}
            reqs = [r for r in rep["requirements"] if r["name"].startswith("dev:")]
            row.update(evaluated=True, structural_ok=rep["last_stage"] != "structural", errors=dev.get("errors"), masked=dev.get("masked_actions"),
                       dev_met=sum(r["passed"] for r in reqs), dev_total=len(reqs), accepted=rep["accepted"], screened=bool(rep.get("screened")))
            s, cell = primary_cell(rep)
            if cell:
                row.update(net=cell["net_benefit"]["mean"], net_lb=cell["net_benefit"]["lo"])
        else:
            row.update(evaluated=False, structural_ok=c.get("last_stage") not in ("structural",) and c.get("outcome") not in ("malformed_response", "aborted", None),
                       dev_met=c.get("dev_requirements_met"), dev_total=c.get("dev_requirements_total"))
        conf = os.path.join(cdir, "confirmation.json")
        if os.path.exists(conf):
            row["confirmation"] = {"accepted": bool(load(conf).get("accepted")), "status": load(conf).get("status")}
        rows.append(row)
    return rows


DECL_KEYS = ("declaring_candidates", "declaration_rejections", "declaration_failed_samples", "valid_unused_parameters", "eligible_for_optimization", "optimization_attempts",
             "candidates_with_changed_parameters", "parameter_values_changed", "calls_used")


def declaration_stats(search):
    """Declaration and optimisation counters of one run (summed over its objectives): who declared, who was eligible, who was optimised, and why the rest was skipped."""
    out = {k: sum(s.get(k) or 0 for s in search) for k in DECL_KEYS}
    for name in ("declaration_status", "optimization_skipped"):
        c = collections.Counter()
        for s in search:
            c.update(s.get(name) or {})
        out[name] = dict(c)
    out["mode"] = sorted({s.get("declaration_mode") for s in search if s.get("declaration_mode")})
    return out


def run_row(run_dir):
    res = load(os.path.join(run_dir, "result.json"))
    m = res["metrics"]
    rows = candidate_rows(run_dir)
    search = m.get("search") or []
    seconds = {"generation": m.get("generation_seconds") or 0, "screening": sum((s.get("seconds") or {}).get("screen_s", 0) for s in search),
               "parameter_search": sum((s.get("seconds") or {}).get("optimizer_s", 0) for s in search),
               "full_evaluation": sum((s.get("seconds") or {}).get("full_evaluation_s", 0) for s in search) or (m.get("evaluation_seconds") or 0)}
    gen = [r for r in rows if r["outcome"] != "malformed_response"]
    valid = [r for r in gen if r.get("structural_ok") and r["outcome"] not in ("duplicate", "behaviour_duplicate")]
    reliable = [r for r in valid if r["outcome"] != "unreliable" and not (r.get("errors") or r.get("masked"))]
    scored = [r for r in rows if r.get("dev_total")]
    cf = [r for r in rows if r.get("net_lb") is not None]
    return {"run": run_dir, "status": res["status"], "objectives": [(o.get("objective") or {}).get("name") for o in res["objectives"]],
            "programmer_calls": (m["per_role"].get("programmer") or {}).get("calls", 0), "critic_calls": (m["per_role"].get("critic") or {}).get("calls", 0),
            "candidates": len(rows), "generated": len(gen), "structural_valid": sum(1 for r in gen if r.get("structural_ok")), "valid_distinct": len(valid), "reliable": len(reliable),
            "distinct_behaviours": m.get("distinct_behaviours"), "duplicates": m.get("duplicate_proposals"), "seconds": {k: round(v, 1) for k, v in seconds.items()},
            "total_seconds": round(sum(seconds.values()), 1), "best_dev_met_share": max((r["dev_met"] / r["dev_total"] for r in scored), default=None),
            "dev_all_passed": sum(1 for r in scored if r["dev_met"] == r["dev_total"]), "reached_counterfactual": len(cf),
            "best_net_lb": max((r["net_lb"] for r in cf), default=None), "best_net": max((r["net"] for r in cf), default=None),
            "param": {"declared_and_searched": sum(s.get("parameterised", 0) for s in search), "evaluations": sum(s.get("optimizer_evaluations", 0) for s in search),
                      "equivalent_skipped": sum(s.get("optimizer_equivalent_skipped", 0) for s in search),
                      "changed": sum(1 for r in rows if r["skill_class"] == "llm_parameter_optimized")},
            "declaration": declaration_stats(search),
            "screened": sum(1 for r in rows if r.get("screened")), "accepted": sum(1 for r in rows if r.get("accepted")),
            "confirmations": [dict(id=r["id"], **r["confirmation"]) for r in rows if r.get("confirmation")],
            "skill_classes": dict(collections.Counter(r["skill_class"] for r in rows if r.get("evaluated")))}


def declaration_table(rows):
    out = {k: sum(r["declaration"][k] for r in rows) for k in DECL_KEYS}
    for name in ("declaration_status", "optimization_skipped"):
        c = collections.Counter()
        for r in rows:
            c.update(r["declaration"][name])
        out[name] = dict(c)
    return out


def arm_table(rows):
    def share(num, den):
        n, d = sum(r[num] for r in rows), sum(r[den] for r in rows)
        return round(n / d, 3) if d else None
    lbs = [r["best_net_lb"] for r in rows if r["best_net_lb"] is not None]
    return {"runs": len(rows), "programmer_calls": sum(r["programmer_calls"] for r in rows), "critic_calls": sum(r["critic_calls"] for r in rows),
            "structural_validity": share("structural_valid", "generated"), "runtime_reliability": share("reliable", "valid_distinct"),
            "distinct_behaviours": sum(r["distinct_behaviours"] or 0 for r in rows), "dev_all_passed": sum(r["dev_all_passed"] for r in rows),
            "reached_counterfactual": sum(r["reached_counterfactual"] for r in rows), "best_net_lb_per_run": [round(v, 3) for v in lbs],
            "mean_best_net_lb": round(statistics.fmean(lbs), 3) if lbs else None, "screened_runs": sum(1 for r in rows if r["screened"]),
            "declaration": declaration_table(rows),
            "parameter_search": {k: sum(r["param"][k] for r in rows) for k in ("declared_and_searched", "evaluations", "equivalent_skipped", "changed")},
            "seconds": {k: round(sum(r["seconds"][k] for r in rows), 1) for k in ("generation", "screening", "parameter_search", "full_evaluation")},
            "total_seconds": round(sum(r["total_seconds"] for r in rows), 1),
            "confirmations": [c for r in rows for c in r["confirmations"]], "rows": rows}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("root")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    arms = collections.defaultdict(list)
    for res in sorted(glob.glob(os.path.join(a.root, "*", "*", "discovery", "*", "result.json"))):
        run_dir = os.path.dirname(res)
        arms[os.path.relpath(run_dir, a.root).split(os.sep)[0]].append(run_row(run_dir))
    table = {arm: arm_table(rows) for arm, rows in sorted(arms.items())}
    print(f"{'arm':18s} runs calls(p/c) struct reliab distinct devAll cfReached bestLB(mean) screened param(evals/changed) confirm(acc/n) seconds(total)")
    for arm, t in table.items():
        conf = t["confirmations"]
        print(f"{arm:18s} {t['runs']:4d} {t['programmer_calls']:4d}/{t['critic_calls']:<3d} {t['structural_validity']!s:6s} {t['runtime_reliability']!s:6s} {t['distinct_behaviours']:8d} "
              f"{t['dev_all_passed']:6d} {t['reached_counterfactual']:9d} {t['mean_best_net_lb']!s:13s} {t['screened_runs']:8d} "
              f"{t['parameter_search']['evaluations']:>6d}/{t['parameter_search']['changed']:<6d} {sum(c['accepted'] for c in conf):>6d}/{len(conf):<7d} {t['total_seconds']}")
    print("\ndeclarations and optimisation: arm, calls used, declaring, status(valid/invalid/missing), eligible, attempts, candidates changed, values changed, skipped")
    for arm, t in table.items():
        d = t["declaration"]
        st = d["declaration_status"]
        print(f"{arm:26s} {d['calls_used']:4d} {d['declaring_candidates']:4d} {st.get('valid', 0)}/{st.get('invalid', 0)}/{st.get('missing', 0)} {d['eligible_for_optimization']:4d} "
              f"{d['optimization_attempts']:4d} {d['candidates_with_changed_parameters']:4d} {d['parameter_values_changed']:4d} {d['optimization_skipped']}")
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w", encoding="utf-8", newline="\n") as f:
            json.dump(table, f, indent=1, default=str)
    return table


if __name__ == "__main__":
    main()
