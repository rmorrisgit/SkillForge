"""Break the escape traces down by what the planner decided at the first step (its own measured choice kind), to see WHEN a flee capability helps and when it only costs pellets.

    python -m diagnostics.trace_strata runs/pgd2/trace_9921

Kinds: controller (keep collecting: the planner saw no need to deviate), compound (two held segments: a committed multi-segment route), hold (one held direction).
Also: the planner's temporary-approach rate (steps in control where the distance to the nearest dangerous ghost fell) vs each arm, and the share of states where the
arm's first action matches the planner's within each kind."""
import json
import os
import sys

import numpy as np


def kind(ch):
    return "controller" if ch == "controller" else "compound" if ">" in (ch or "") else "hold"


def main(d):
    recs = [json.loads(l) for l in open(os.path.join(d, "traces.jsonl"))]
    arms = sorted({k for r in recs for k in r["arms"]}, key=lambda k: (k not in ("ppo", "planner", "controller", "hold"), k))
    out = {}
    for kd in ("controller", "compound", "hold"):
        sub = [r for r in recs if kind(r.get("planner_first_choice")) == kd]
        if not sub:
            continue
        out[kd] = {"states": len(sub), "arms": {}}
        for a in arms:
            rows = [r["arms"][a] for r in sub if a in r["arms"]]
            if not rows:
                continue
            first20 = [tr["rows"][min(19, len(tr["rows"]) - 1)]["pellets"] for tr in rows]
            ctl = [[x for x in tr["rows"] if x["ctl"]] for tr in rows]
            appr = [np.mean([b["dd"] < c["dd"] for c, b in zip(cc[:-1], cc[1:])]) for cc in ctl if len(cc) > 1]
            same = [r["arms"][a]["rows"][0]["a"] == r["planner_action"] for r in sub if a in r["arms"]]
            out[kd]["arms"][a] = {"n": len(rows), "died40": round(float(np.mean([tr["died"] is not None and tr["died"] < 40 for tr in rows])), 2),
                                  "pellets20": round(float(np.mean(first20)), 1), "approach_share_in_control": round(float(np.mean(appr)), 2) if appr else None,
                                  "first_action_matches_planner": round(float(np.mean(same)), 2)}
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(d, "strata.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
