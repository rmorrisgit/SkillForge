"""Isolate the effect of parameter optimisation from generation variability (docs/SEARCH.md).

    python -m diagnostics.parameter_ablation --runs runs/exp_search_p3/independent_opt_required/s1/discovery/<id> [...] --out runs/diagnostics/parameter_ablation.json
                                             [--check-seed 9031] [--max-evaluations 8] [--grid 5]

The SAME frozen candidates (the programs an earlier run generated, source unchanged, valid parameter declarations only) are evaluated twice on development evidence:
  default    the declared default values, exactly as the LLM wrote them
  optimised  the values chosen by the bounded parameter search (the search code the workflow uses: sampling.optimize_candidate)
so any difference is due to the optimiser and not to a new sample. The protocol is the configured one (protocol 3 with --integrity, the default here); only development pools are
used; no confirmatory seed, no ledger entry, no held-out set. With --check-seed the default and the chosen values are ALSO measured on a second, independent development pool
that the search never saw: a difference that exists on the search pool but not on the check pool is selection noise, not a real improvement."""
import argparse
import glob
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from skillforge.discovery import params as params_mod                          # noqa: E402
from skillforge.discovery.sampling import fitness_key, optimize_candidate      # noqa: E402


def frozen_candidates(run_dirs):
    """[(run_dir, candidate_id, source)] for every generated candidate with a VALID declaration (not the tuned `_p` variants), in a stable order."""
    out = []
    for rd in run_dirs:
        for cdir in sorted(glob.glob(os.path.join(rd, "candidates", "*"))):
            cj = os.path.join(cdir, "candidate.json")
            if not os.path.exists(cj) or cdir.endswith("_p"):
                continue
            cand = json.load(open(cj, encoding="utf-8"))
            src_path = os.path.join(cdir, "skill.py")
            if cand.get("skill_class") == "llm_parameter_optimized" or not os.path.exists(src_path):
                continue
            source = open(src_path, encoding="utf-8").read()
            if params_mod.validate(source)["status"] == "valid":
                out.append((rd, cand["candidate_id"], source))
    return out


def brief(fit):
    keep = ("requirements_met", "requirements_total", "all_passed", "net", "net_lb", "branched", "failed")
    return {k: fit.get(k) for k in keep}


def compare(default, chosen):
    """'better', 'worse' or 'same' by the optimiser's own rank key (all requirements, requirements met, lower bound, mean)."""
    a, b = fitness_key(default), fitness_key(chosen)
    return "better" if b > a else "worse" if b < a else "same"


def summarize(rows):
    out = {"candidates": len(rows), "optimised_changed": sum(r["changed"] for r in rows), "search_pool": {"better": 0, "same": 0, "worse": 0}, "check_pool": {"better": 0, "same": 0, "worse": 0}}
    for r in rows:
        out["search_pool"][r["search_pool_comparison"]] += 1
        if r.get("check_pool_comparison"):
            out["check_pool"][r["check_pool_comparison"]] += 1
    out["evaluations"] = sum(r["evaluations"] for r in rows)
    out["seconds"] = round(sum(r["seconds"] for r in rows), 1)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", nargs="+", required=True, help="discovery run directories (runs/.../discovery/<id>)")
    ap.add_argument("--objective-file", default="configs/objectives/avoid_ghost_flee.json")
    ap.add_argument("--out", default="runs/diagnostics/parameter_ablation.json")
    ap.add_argument("--max-evaluations", type=int, default=8)
    ap.add_argument("--grid", type=int, default=5)
    ap.add_argument("--dev-seed", type=int, default=None, help="development pool the search uses (default: the configured one)")
    ap.add_argument("--check-seed", type=int, default=None, help="a second development pool, never searched, for the selection-noise check")
    ap.add_argument("--frozen-protocol-2", action="store_true", help="use the frozen protocol 2 instead of the protocol-3 options")
    a = ap.parse_args(argv)
    from diagnostics import feasibility as fz
    from skillforge.discovery.schemas import parse_objective
    cands = frozen_candidates([os.path.join(ROOT, r) if not os.path.isabs(r) else r for r in a.runs])
    if not cands:
        raise SystemExit("no candidate with a valid parameter declaration in these runs")
    cfg, ev, proto = fz.build_evaluator(a.dev_seed, integrity=not a.frozen_protocol_2)
    obj = parse_objective(open(os.path.join(ROOT, a.objective_file), encoding="utf-8").read(), cfg["acceptance"]).to_dict()
    check = fz.build_evaluator(a.check_seed, integrity=not a.frozen_protocol_2)[1] if a.check_seed else None
    rows = []
    for rd, cid, source in cands:
        t0 = time.time()
        default = ev.development_fitness(source, obj)
        res = optimize_candidate(ev, obj, source, a.max_evaluations, a.grid)
        chosen = ev.development_fitness(res["chosen_source"], obj)
        row = {"run": os.path.relpath(rd, ROOT), "candidate": cid, "declared": res["declared"], "base_values": res["base_values"], "chosen_values": res["chosen_values"], "changed": res["changed"],
               "evaluations": res["evaluations"], "equivalent_skipped": res["equivalent_skipped"], "default": brief(default), "optimised": brief(chosen),
               "search_pool_comparison": compare(default, chosen), "trace": [{k: t.get(k) for k in ("label", "skipped")} | ({"fitness": brief(t["fitness"])} if "fitness" in t else {}) for t in res["trace"]]}
        if check is not None:
            cd, cc = check.development_fitness(source, obj), check.development_fitness(res["chosen_source"], obj)
            row.update(check_default=brief(cd), check_optimised=brief(cc), check_pool_comparison=compare(cd, cc))
        row["seconds"] = round(time.time() - t0, 1)
        rows.append(row)
        print(f"{cid}: changed={row['changed']} {row['base_values']} -> {row['chosen_values']} | search pool: {row['search_pool_comparison']} "
              f"(net_lb {default['net_lb']} -> {chosen['net_lb']})" + (f" | check pool: {row['check_pool_comparison']}" if check else ""), flush=True)
    out = {"protocol_hash": proto, "protocol": "2 (frozen)" if a.frozen_protocol_2 else "3 options", "dev_pool_seed": cfg["evaluation"]["ppo_relative"]["dev_seed"],
           "check_pool_seed": a.check_seed, "budget": {"max_evaluations": a.max_evaluations, "grid": a.grid}, "summary": summarize(rows), "candidates": rows,
           "note": "development evidence only; frozen sources; the optimiser is the workflow's own"}
    os.makedirs(os.path.dirname(os.path.join(ROOT, a.out)), exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, a.out), "w", encoding="utf-8"), indent=1, default=str)
    print(json.dumps(out["summary"]))
    ev.close()
    if check is not None:
        check.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
