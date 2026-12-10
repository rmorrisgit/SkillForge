"""Deployment check (evaluation integrity, issue 2): what does a skill do OUTSIDE the situation its objective declares?

    python -m diagnostics.deployment_check [--names diag_greedy_flee_all diag_greedy_flee_within3 ...] [--branches 40] [--dev-seed 9021]

The counterfactual gate branches only from states inside the objective's declared situation, but a hybrid policy can select a skill in ANY state where it returns an action.
For each skill this branches (primary reference only, development pool only, exploratory) up to --branches states OUTSIDE the declared situation where the skill is usable and
differs from the policy, and reports availability and net benefit next to the inside-situation numbers. No requirement is evaluated and nothing is written to a ledger."""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from diagnostics import feasibility as fz                                   # noqa: E402
from skillforge.discovery import ppo_relative as ppo_mod, specialist         # noqa: E402
from skillforge.skills.runtime import compile_skill                          # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--names", nargs="+", default=["diag_greedy_flee_all", "diag_greedy_flee_within3", "llm_qwen_K2_flee_v1", "control_random_legal"])
    ap.add_argument("--branches", type=int, default=40)
    ap.add_argument("--dev-seed", type=int, default=None)
    ap.add_argument("--out", default="runs/diagnostics/deployment_check.json")
    a = ap.parse_args(argv)
    cfg, ev, _ = fz.build_evaluator(a.dev_seed)
    p = cfg["evaluation"]["ppo_relative"]
    p["commits"], p["outside_branches"] = [20], a.branches
    runner = ev._reference_runners()[0]
    points = ev._pcf_pool(0, "dev")
    entries = {e["name"]: e for e in fz.catalogue(cfg["acceptance"])}
    out = {}
    for name in a.names:
        e = entries[name]
        skill = compile_skill(e["source"])
        summary, _ = ppo_mod.evaluate_pool(skill, e["objective"], runner, points, ev._pcf_facts[(0, "dev")], ev._pcf_cache[(0, "dev")], p, ev.ev["mask_mode"])
        o = summary["outside"]
        cell = lambda s: ((s or {}).get("cells", {}).get("20", {}).get("policy", {})).get("240")
        inside, outside = cell(summary), cell(o.get("summary"))
        out[name] = {"kind": e["kind"], "objective": f"{e['objective']['situation']}/{e['objective']['metric']}", "inside_branched": summary["branched"],
                     "inside_net": inside and inside["net_benefit"], "outside_states": o["states"], "outside_usable_rate": o["usable_rate"], "outside_differs_rate": o["differs_rate"],
                     "outside_branched": (o.get("summary") or {}).get("branched", 0), "outside_net": outside and outside["net_benefit"]}
        r = out[name]
        f = lambda d: "n/a" if not d else f"{d['mean']:+.2f} (lb {'n/a' if d['lo'] is None else format(d['lo'], '+.2f')}, n={d['n']})"
        print(f"{name:30s} [{e['kind']:10s}] outside states {r['outside_states']:4d}  usable {r['outside_usable_rate']:.0%}  differs from policy {r['outside_differs_rate']:.0%}  | "
              f"net inside {f(r['inside_net'])}  outside {f(r['outside_net'])}", flush=True)
    os.makedirs(os.path.dirname(os.path.join(ROOT, a.out)), exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, a.out), "w", encoding="utf-8"), indent=1, default=str)
    ev.close()


if __name__ == "__main__":
    main()

