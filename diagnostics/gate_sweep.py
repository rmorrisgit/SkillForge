"""Exploratory: does a deterministic sweep of ONE parameter (an activation radius) turn near-miss LLM candidates into protocol passers?

    python -m diagnostics.gate_sweep --samples runs/exp_sampling/qwen_s1_t02 --index 4 6 35 --radii 2 3 4 --out runs/diagnostics/gate_sweep.json [--dev-seed 9031]

Each chosen sample (source text unchanged) is wrapped: its `skill` is renamed `base_skill` and a new `skill` returns None unless a dangerous ghost is within `radius` maze steps
(`danger_distance`), otherwise it calls `base_skill`. The wrapper is the only change; the radius is the only parameter. Evaluated with diagnostics.feasibility (frozen protocol,
exploratory commits 1, 5, 20, development pools only). DIAGNOSTIC: the wrapped programs are not discovered skills and are never registered."""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from diagnostics import feasibility as fz                                   # noqa: E402
from skillforge.discovery.schemas import parse_objective                    # noqa: E402

WRAP = ("\n\ndef skill(state):\n    d = danger_distance(state, state.player.tile)\n    if d is None or d > RADIUS:\n        return None\n    return base_skill(state)\n")


def wrap(source, radius):
    assert "def skill(state):" in source
    return source.replace("def skill(state):", "def base_skill(state):", 1).rstrip("\n") + "\n" + WRAP.replace("RADIUS", str(radius))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--samples", required=True)
    ap.add_argument("--index", type=int, nargs="+", required=True)
    ap.add_argument("--radii", type=int, nargs="+", default=[2, 3, 4])
    ap.add_argument("--out", required=True)
    ap.add_argument("--dev-seed", type=int, default=None)
    a = ap.parse_args(argv)
    cfg, ev, proto = fz.build_evaluator(a.dev_seed)
    cfg_ppo = cfg["evaluation"]["ppo_relative"]
    flee = parse_objective(open(os.path.join(ROOT, "configs", "objectives", "avoid_ghost_flee.json"), encoding="utf-8").read(), cfg["acceptance"]).to_dict()
    samples = {}
    with open(os.path.join(ROOT, a.samples, "samples.jsonl"), encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            samples[r["index"]] = r
    out_path = os.path.join(ROOT, a.out)
    done = json.load(open(out_path, encoding="utf-8")) if os.path.exists(out_path) else {"protocol_hash": proto, "exploratory_commits": fz.COMMITS, "dev_seed": cfg_ppo["dev_seed"], "skills": {}}
    for i in a.index:
        for radius in a.radii:
            name = f"gate_{os.path.basename(a.samples.rstrip('/'))}_s{i}_r{radius}"
            if name in done["skills"]:
                continue
            entry = {"name": name, "kind": "llm+gate", "source": wrap(samples[i]["source"], radius), "objective": flee,
                     "note": f"sample {i} of {a.samples} wrapped with an activation radius of {radius} (diagnostic)"}
            done["skills"][name] = fz.evaluate_one(ev, entry, cfg_ppo, lambda m: print(m, flush=True))
            with open(out_path, "w", encoding="utf-8", newline="\n") as f:
                json.dump(done, f, indent=1, default=str)
    ev.close()


if __name__ == "__main__":
    main()
