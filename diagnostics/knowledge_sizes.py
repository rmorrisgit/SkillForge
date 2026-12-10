"""Prompt sizes of the K0 / K1 / K2 knowledge bundles for the three agents, built from realistic inputs (a recorded evaluator report, the speedrun evidence file,
a previous candidate, critic advice) and compared with the model's context window. Reads files under runs/ that the experiments created; no model, no game.

    python -m diagnostics.knowledge_sizes [--config configs/discovery_ppo_speedrun.toml] [--evidence runs/evidence_speedrun_v1.json]
                                          [--report runs/diagnostics/pilot_on_speedrun_v2.json] [--objective configs/objectives/avoid_ghost_flee.json]
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from skillforge.discovery import agents, config as dcfg, knowledge as kn, weakness      # noqa: E402
from skillforge.discovery.evaluator import feedback_text, feedback_text_compact          # noqa: E402
from skillforge.discovery.schemas import parse_objective                                 # noqa: E402

SRC = ("def skill(state):\n    here = state.player.tile\n    danger = danger_tiles(state)\n    best = None\n    for action, tile in moves(state, here):\n"
       "        if tile in danger:\n            continue\n        d = danger_distance(state, tile)\n        if best is None or (d or 99) > best[0]:\n"
       "            best = (d or 99, action)\n    return best[1] if best else None\n")


def tok(text):
    return kn.est_tokens(text)


BUNDLES = ("K0", "K1", "K2", "K3", "K3R", "KP", "KP3", "KP3R")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="configs/discovery_ppo_speedrun.toml")
    ap.add_argument("--evidence", default="runs/evidence_speedrun_v1.json")
    ap.add_argument("--report", default="runs/diagnostics/pilot_on_speedrun_v2.json")
    ap.add_argument("--objective", default="configs/objectives/avoid_ghost_flee.json")
    ap.add_argument("--json", default="", help="also write the numbers to this file")
    a = ap.parse_args(argv)
    cfg = dcfg.load(a.config)
    acc = cfg["acceptance"]
    ev = json.load(open(a.evidence, encoding="utf-8"))
    report = json.load(open(a.report, encoding="utf-8"))
    obj = parse_objective(open(a.objective, encoding="utf-8").read(), acc)
    allowed = weakness.rank_objectives(ev, top_k=cfg["discovery"]["explore_top_k"])
    baseline = {"baseline_effects": [{"situation": "any", "metric": "pellet_distance_gain", "states": 120, "baseline_mean_effect": 0.5, "random_legal_mean_effect": 0.0}]}
    ctx = {"baseline": baseline, "library": {"accepted_skills": [], "recent_attempts": []}, "research_inputs": {},
           "trajectory_evidence": weakness.compact(ev, allowed)}
    examples = weakness.render_examples(ev, cfg["discovery"]["evidence_examples"], np.random.default_rng(1))
    comparison = "\n".join(f"- v{i} (revision {i - 1}): reached stage dev_pcf; 6/10 development requirements met; FAIL: dev_pcf:net_benefit, dev_pcf:pellet_advantage; "
                           "coverage 0.256, effect 1.000" for i in (1, 2, 3))
    critic_note = "Critic feedback (on v2):\nThe skill acts too rarely.\n- Use danger_distance to decide where to act."
    window, max_tokens = cfg["llm"]["num_ctx"], cfg["llm"]["max_tokens"]
    rows, out = [], {}
    for name in BUNDLES:
        kb = kn.load(dict(cfg, discovery=dict(cfg["discovery"], knowledge=name)), ev)
        compact = not kb.legacy
        fb = (feedback_text_compact if compact else feedback_text)(report)
        feedback = "Evaluator report for the best version v2:\n" + fb + "\n\n" + critic_note
        if kb.legacy:
            api = kb.legacy_api()
            prompts = {"curriculum": agents.curriculum_prompt(ctx, acc),
                       "programmer": agents.programmer_prompt(obj, api, [], SRC, feedback, None, structured=True, previous_label="Best version so far (v2)",
                                                              comparison=comparison, evidence=examples),
                       "critic": agents.critic_prompt(obj, SRC, fb, None, None, api_doc=api, comparison=comparison)}
            system = {r: agents.ROLE_SPECS[r] for r in kn.ROLES}
        else:
            prompts = {"curriculum": agents.curriculum_prompt_kb(kb, ctx, acc),
                       "programmer": agents.programmer_prompt_kb(kb, obj, [], SRC, feedback, None, structured=True, previous_label="Best version so far (v2)",
                                                                 comparison=comparison, evidence=examples),
                       "critic": agents.critic_prompt_kb(kb, obj, SRC, fb, None, None, comparison)}
            system = kb.role_specs()
        for role in kn.ROLES:
            s = system[role]
            chars = len(prompts[role]) + len(s.title) + len(s.goal) + len(s.backstory)
            t = int(round(chars / kn.CHARS_PER_TOKEN))
            rows.append((name, role, chars, t, t + max_tokens, (t + max_tokens) / window))
            out.setdefault(name, {})[role] = {"chars": chars, "est_tokens": t, "with_reply": t + max_tokens, "share_of_window": round((t + max_tokens) / window, 3)}
        out[name]["feedback_chars"] = len(fb)
    print(f"context window {window}, reply budget {max_tokens}; estimates use {kn.CHARS_PER_TOKEN} chars per token (Qwen2.5-Coder, measured)\n")
    print(f"{'bundle':6s} {'role':11s} {'chars':>7s} {'~tokens':>8s} {'+reply':>7s} {'of window':>10s}")
    for name, role, chars, t, total, share in rows:
        print(f"{name:6s} {role:11s} {chars:7d} {t:8d} {total:7d} {share:10.0%}")
    for name in BUNDLES:
        print(f"{name} evaluator feedback: {out[name]['feedback_chars']} chars")
    if a.json:
        json.dump(out, open(a.json, "w", encoding="utf-8"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
