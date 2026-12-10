"""Compare the knowledge bundles of the pilot (diagnostics/knowledge_pilot.py) from run records alone: no model call, no evaluation, no game.

    python -m diagnostics.compare_knowledge runs/exp_knowledge [--out runs/diagnostics/compare_knowledge.json]

Layout: <root>/<bundle>_<mode>/s<seed>/discovery/<run id>/{result.json, run.json, llm_calls.json, candidates/*/{evaluation.json, skill.py, critique.json}}.
Per arm (bundle x mode), over all its candidates:
  structural validity    share of evaluated candidates that passed the structural stage
  runtime reliability    share of candidates that reached the behaviour stage whose `execution_reliable` requirement passed
  distinct behaviours    different behaviour fingerprints among the evaluated candidates
  helper usage           share of candidates calling each API helper (AST), share calling `first_action`, helpers per candidate
  timing awareness       share of candidates reading a timing field (frightened_ticks_left, ticks_per_tile, phase, phase_ticks_left, round_ticks, level.frightened_ticks)
  objective selection    objectives the curriculum agent chose, and how many of its choices were rejected or repeated (curriculum mode)
  critic accuracy        over the critic's `issues` and `instructions`: issues that name a requirement which PASSED in the report they reviewed, decimal numbers
                         that do not occur in that report, calls to names the API does not have, and the share of issues carrying the Measured:/Interpretation: prefix
  development result     best primary-reference net-benefit lower bound reached (dev_pcf), and how many candidates reached dev_pcf
  prompt size            largest estimated prompt per agent
Three seeds per arm cannot separate small differences; the table is descriptive."""
import argparse
import ast
import collections
import glob
import json
import os
import re
import statistics

from diagnostics.compare_runs import load, primary_cell
from skillforge.skills.helpers import BUILTINS, HELPERS

TIMING_ATTRS = ("frightened_ticks_left", "ticks_per_tile", "phase_ticks_left", "round_ticks", "frightened_ticks", "phase")
API_NAMES = set(BUILTINS) | {"state"}
ATTR_NAMES = {"tile", "pixel", "offset", "direction", "blocked", "name", "index", "mode", "mode_name", "frightened", "dangerous", "ghosts", "player", "stats", "level",
              "time", "maze", "tiles", "rows", "cols", "legal_actions", "pellets_remaining", "power_pellets", "score", "lives", "number", "ticks", "frame_skip",
              "dots_eaten", "fruit_active", "ghosts_eaten_this_pellet", "tunnel_rows", *TIMING_ATTRS}
PROSE_CALLS = {"append", "pop", "extend", "index", "add", "discard", "get", "keys", "values", "items", "skill", "def", "if", "for", "while", "return"}


def helper_calls(source):
    """Names of the API helpers called in a skill source, and the set of attribute names it reads. Unparsable source gives empty sets."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return set(), set()
    calls = {n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in HELPERS}
    attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    return calls, attrs


def numbers(text):
    return set(re.findall(r"(?<![\w.])\d+\.\d+(?![\w.])", text))


def critic_scores(critique, report):
    """Counts for one critique against the report its candidate got. `report` is the candidate's evaluation.json."""
    issues = [str(i) for i in critique.get("issues") or []]
    instr = [str(i) for i in critique.get("instructions") or []]
    text = " ".join(issues + instr + [str(critique.get("summary") or "")])
    passed = [r["name"] for r in report["requirements"] if r["passed"] and not r["name"].startswith("heldout")]
    shorts = {n: n.split(":", 1)[-1] for n in passed}
    cites = sum(any(n in i or (len(s) > 8 and s in i) for n, s in shorts.items()) for i in issues)
    fb = report.get("feedback") or ""
    unseen = sorted(numbers(text) - numbers(fb))
    called = set(re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\(", text))
    unknown = sorted(c for c in called if c not in API_NAMES and c not in PROSE_CALLS and c not in ATTR_NAMES and "_" in c)
    prefixed = sum(i.lstrip().lower().startswith(("measured:", "interpretation:")) for i in issues)
    return {"issues": len(issues), "issues_citing_passed_requirement": cites, "numbers": len(numbers(text)), "numbers_not_in_report": len(unseen),
            "unknown_calls": len(unknown), "unknown_call_names": unknown, "prefixed_issues": prefixed}


def run_metrics(run_dir):
    res, calls_path = load(os.path.join(run_dir, "result.json")), os.path.join(run_dir, "llm_calls.json")
    run = load(os.path.join(run_dir, "run.json")) if os.path.exists(os.path.join(run_dir, "run.json")) else {}
    out = {"run": run_dir, "knowledge": (run.get("knowledge") or {}).get("name"), "status": res["status"], "candidates": [], "critic": [],
           "objectives": [], "prompt_max": {}}
    for role, r in (res["metrics"].get("per_role") or {}).items():
        out["prompt_max"][role] = r.get("max_est_prompt_tokens")
    for o in res["objectives"]:
        ob = o.get("objective") or {}
        if ob:
            out["objectives"].append(f"{ob.get('situation')}/{ob.get('metric')}")
    out["no_valid_objective"] = res["status"] == "no_valid_objective"
    for cdir in sorted(glob.glob(os.path.join(run_dir, "candidates", "*"))):
        ev_path, src_path = os.path.join(cdir, "evaluation.json"), os.path.join(cdir, "skill.py")
        if not os.path.exists(ev_path):
            continue
        rep = load(ev_path)
        src = open(src_path, encoding="utf-8").read() if os.path.exists(src_path) else ""
        calls, attrs = helper_calls(src)
        reached = rep["last_stage"] != "structural"
        reliable = [r for r in rep["requirements"] if r["name"].endswith("execution_reliable")]
        s, cell = primary_cell(rep)
        out["candidates"].append({
            "structural_ok": reached, "reached_behaviour": bool(reliable), "reliable": bool(reliable) and all(r["passed"] for r in reliable),
            "fingerprint": rep.get("behaviour_fingerprint"), "helpers": sorted(calls), "uses_first_action": "first_action" in calls,
            "timing": bool(attrs & set(TIMING_ATTRS)), "last_stage": rep["last_stage"],
            "net_lb": cell["net_benefit"]["lo"] if cell else None, "reached_dev_pcf": cell is not None})
        cp = os.path.join(cdir, "critique.json")
        if os.path.exists(cp):
            out["critic"].append(critic_scores(load(cp), rep))
    return out


def arm_table(rows):
    cands = [c for r in rows for c in r["candidates"]]
    n = len(cands) or 1
    behaviour = [c for c in cands if c["reached_behaviour"]]
    helpers = collections.Counter(h for c in cands for h in c["helpers"])
    critic = [c for r in rows for c in r["critic"]]
    sums = lambda k: sum(c[k] for c in critic)
    lbs = [c["net_lb"] for c in cands if c["net_lb"] is not None]
    objs = collections.Counter(o for r in rows for o in r["objectives"])
    prompt = {}
    for r in rows:
        for role, v in r["prompt_max"].items():
            prompt[role] = max(prompt.get(role, 0), v or 0)
    return {
        "runs": len(rows), "candidates": len(cands), "no_valid_objective_runs": sum(r["no_valid_objective"] for r in rows),
        "structural_validity": round(sum(c["structural_ok"] for c in cands) / n, 3),
        "runtime_reliability": round(sum(c["reliable"] for c in behaviour) / len(behaviour), 3) if behaviour else None,
        "distinct_behaviours": len({c["fingerprint"] for c in cands if c["fingerprint"]}),
        "uses_first_action": round(sum(c["uses_first_action"] for c in cands) / n, 3),
        "distinct_helpers_per_candidate": round(statistics.fmean(len(c["helpers"]) for c in cands), 2) if cands else None,
        "helper_share": {h: round(k / n, 3) for h, k in sorted(helpers.items(), key=lambda kv: -kv[1])},
        "timing_awareness": round(sum(c["timing"] for c in cands) / n, 3),
        "objectives": dict(objs),
        "critic": {"reviews": len(critic), "issues": sums("issues"), "issues_citing_passed_requirement": sums("issues_citing_passed_requirement"),
                   "numbers": sums("numbers"), "numbers_not_in_report": sums("numbers_not_in_report"), "unknown_calls": sums("unknown_calls"),
                   "prefixed_issues": sums("prefixed_issues")},
        "reached_dev_pcf": sum(c["reached_dev_pcf"] for c in cands), "best_net_lb": round(max(lbs), 3) if lbs else None,
        "max_prompt_est_tokens": prompt,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("root")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    arms = collections.defaultdict(list)
    for res in sorted(glob.glob(os.path.join(a.root, "*", "*", "discovery", "*", "result.json"))):
        run_dir = os.path.dirname(res)
        arms[os.path.relpath(run_dir, a.root).split(os.sep)[0]].append(run_metrics(run_dir))
    table = {arm: arm_table(rows) for arm, rows in sorted(arms.items())}
    for arm, t in table.items():
        c = t["critic"]
        print(f"{arm:18s} runs {t['runs']} cands {t['candidates']:3d} | structural {t['structural_validity']} reliable {t['runtime_reliability']} distinct {t['distinct_behaviours']} | "
              f"first_action {t['uses_first_action']} helpers/cand {t['distinct_helpers_per_candidate']} timing {t['timing_awareness']} | "
              f"critic: {c['issues_citing_passed_requirement']}/{c['issues']} issues cite passed reqs, {c['numbers_not_in_report']}/{c['numbers']} numbers not in report, "
              f"{c['unknown_calls']} unknown calls, {c['prefixed_issues']}/{c['issues']} prefixed | dev_pcf {t['reached_dev_pcf']} best net lb {t['best_net_lb']} | objectives {t['objectives']}")
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w", encoding="utf-8", newline="\n") as f:
            json.dump(table, f, indent=1, default=str)
    return table


if __name__ == "__main__":
    main()
