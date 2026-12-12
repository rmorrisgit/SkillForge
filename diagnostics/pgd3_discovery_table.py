"""Tabulate discovery runs per condition: calls, readable candidates, what the code does, how far each candidate got.

    python -m diagnostics.pgd3_discovery_table runs/pgd2/discovery_reactive runs/pgd2/discovery_predictive runs/pgd3/disc_*

Per run: generated samples, unreadable samples, shortlisted, last stage reached and failed requirements per evaluated candidate, plus a crude code signature of
every readable candidate (which observable quantities / outcome fields it uses), so 'greedy distance' can be told from 'consequence-based' code."""
import glob
import json
import os
import re
import sys

SIGNALS = {
    "ghost_distance": r"danger_distance|maze_distance\([^)]*ghost|end_danger_distance|min_ghost_distance",
    "life_lost": r"life_lost|death_step|game_over",
    "pellets": r"pellets_eaten|end_pellet_distance|find_tiles\(state, (DOT|POWER_PELLET)\)|pellet",
    "escape_room": r"end_safe_tiles|distance_map",
    "keeps_heading": r"player\.direction",
    "returns_none_when_safe": r"return None",
}


def signature(src):
    return [k for k, p in SIGNALS.items() if re.search(p, src)]


def main(roots):
    rows = []
    for root in roots:
        for run in sorted(glob.glob(os.path.join(root, "discovery", "*"))):
            ev = [json.loads(l) for l in open(os.path.join(run, "events.jsonl"))]
            obj = next((e for e in ev if e.get("kind") == "objective"), {})
            unreadable = sum(1 for e in ev if e.get("kind") == "unreadable_sample")
            evaluated = [e for e in ev if e.get("kind") == "evaluated"]
            fin = next((e.get("status") for e in ev if e.get("kind") == "finished"), "running")
            cands = []
            for c in sorted(glob.glob(os.path.join(run, "candidates", "*"))):
                sk = os.path.join(c, "skill.py")
                if os.path.exists(sk):
                    e = next((x for x in evaluated if x.get("candidate") == os.path.basename(c)), None)
                    cands.append({"candidate": os.path.basename(c), "signature": signature(open(sk, encoding="utf-8").read()),
                                  "last_stage": e.get("last_stage") if e else None, "status": e.get("status") if e else None,
                                  "failed": (e or {}).get("failed", [])[:6]})
            run_json = json.load(open(os.path.join(run, "run.json"))) if os.path.exists(os.path.join(run, "run.json")) else {}
            rows.append({"root": root, "run": os.path.basename(run), "objective": obj.get("name"), "metric": obj.get("metric"),
                         "input_class": run_json.get("input_class"), "research_read_by": (run_json.get("research_delivery") or {}).get("findings_file_read_by"),
                         "finished": fin, "unreadable_samples": unreadable, "readable_candidates": len(cands), "candidates": cands})
    for r in rows:
        print(f"{r['root']:42s} {r['run']} obj={r['objective']}/{r['metric']} class={r['input_class']} research->{r['research_read_by']} {r['finished']} "
              f"unreadable={r['unreadable_samples']} readable={r['readable_candidates']}")
        for c in r["candidates"]:
            print(f"     {c['candidate']:6s} uses={c['signature']} stage={c['last_stage']} {c['status']} failed={c['failed']}")
    json.dump(rows, open("runs/pgd3/discovery_table.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
