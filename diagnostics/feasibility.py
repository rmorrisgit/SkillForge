"""Phase 1 and 2 of the architecture review: is a useful skill measurable under the frozen speedrun PPO-relative v2 protocol, and does the 20-step evaluation agree with
the single-step hybrid wrapper?

    python -m diagnostics.feasibility --out runs/diagnostics/feasibility_phase1.json [--only NAME ...] [--dev-seed 9021]

EXPLORATORY. Nothing here changes the protocol: thresholds, references, horizon, checkpoints, branch caps and the seeds are those of configs/discovery_ppo_speedrun.toml
(the frozen protocol hash is checked). The one difference is the exploratory configuration `commits = [1, 5, 20]` (the frozen protocol has [20]), so every candidate is
branched with 1, 5 and 20 consecutive skill steps from IDENTICAL start states, and the requirement set is evaluated once per commit as if that commit were the gate.
Only development pools are used (evaluation.ppo_relative.dev_seed); the confirmatory seeds are never touched and no ledger entry is written.

Every entry of the catalogue is labelled:
  control     a null or neutral intervention (no intervention, random legal action, keep going)
  diagnostic  a hand-written policy used to probe the protocol; NOT an autonomously discovered skill and never registered
  llm         a candidate an LLM wrote in an earlier run (screened or rejected); NOT a production skill
"""
import argparse
import copy
import glob
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from skillforge.discovery import config as dcfg                                          # noqa: E402
from skillforge.discovery import mock, ppo_relative as ppo_mod, selective as sel, specialist     # noqa: E402
from skillforge.discovery.evaluator import EVALUATOR_VERSION, SkillEvaluator             # noqa: E402
from skillforge.discovery.scenarios import StateFacts                                    # noqa: E402
from skillforge.discovery.schemas import parse_objective                                 # noqa: E402
from skillforge.skills.api import build_state                                            # noqa: E402
from skillforge.skills.lang import SkillValidationError                                  # noqa: E402
from skillforge.skills.runtime import compile_skill                                      # noqa: E402

CONFIG = "configs/discovery_ppo_speedrun.toml"
PROTOCOL = "runs/protocol_ppo_speedrun_v1.json"
COMMITS = [1, 5, 20]

NONE_SKILL = "def skill(state):\n    return None\n"
KEEP_GOING = "def skill(state):\n    return NOOP\n"
RANDOM_LEGAL = ("def skill(state):\n    opts = state.legal_actions\n    if not opts:\n        return None\n"
                "    h = (state.time.ticks * 31 + state.player.tile[0] * 7 + state.player.tile[1] * 13) % len(opts)\n    return opts[h]\n")
FLEE_ALL = ("def skill(state):\n    here = state.player.tile\n    ghosts = tuple(g.tile for g in state.ghosts if g.dangerous)\n    if not ghosts:\n        return None\n"
            "    grid = distance_map(state, ghosts)\n    best = None\n    for action, tile in moves(state, here):\n        d = grid[tile[1]][tile[0]]\n"
            "        if d >= 0 and (best is None or d > best[0]):\n            best = (d, action)\n    return best[1] if best else None\n")
FLEE_WITHIN = FLEE_ALL.replace("    best = None\n", "    if grid[here[1]][here[0]] < 0 or grid[here[1]][here[0]] > RADIUS:\n        return None\n    best = None\n", 1)
FLEE_WITHIN3 = FLEE_WITHIN.replace("RADIUS", "3")
TIMER_AWARE = ("def skill(state):\n    here = state.player.tile\n    best = None\n    for g in state.ghosts:\n        if g.frightened and g.frightened_ticks_left > 0:\n"
               "            d = maze_distance(state, here, g.tile)\n            if d is None:\n                continue\n"
               "            if d * state.player.ticks_per_tile * MARGIN <= g.frightened_ticks_left:\n                if best is None or d < best[0]:\n                    best = (d, g.tile)\n"
               "    if best is None:\n        return None\n    return first_action(state, here, best[1], danger_tiles(state))\n")
TIMER_BLIND = ("def skill(state):\n    here = state.player.tile\n    best = None\n    for g in state.ghosts:\n        if g.frightened:\n            d = maze_distance(state, here, g.tile)\n"
               "            if d is not None and (best is None or d < best[0]):\n                best = (d, g.tile)\n    if best is None:\n        return None\n"
               "    return first_action(state, here, best[1], danger_tiles(state))\n")


def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def first(pattern):
    hits = sorted(glob.glob(os.path.join(ROOT, pattern)))
    return read(hits[0]) if hits else None


def objective(situation, metric, name, min_effect=0.5, min_coverage=0.1):
    return {"name": name, "description": name, "weakness": "diagnostic", "situation": situation, "metric": metric, "min_effect": min_effect, "min_coverage": min_coverage,
            "rationale": "diagnostic", "adjustments": []}


def catalogue(acc):
    flee_json = read(os.path.join(ROOT, "configs", "objectives", "avoid_ghost_flee.json"))
    flee = parse_objective(flee_json, acc).to_dict()
    FR = ("frightened_present", "frightened_distance_gain")
    out = [
        # controls
        ("control_no_intervention", "control", NONE_SKILL, flee, "returns None everywhere: the evaluator sees no branch"),
        ("control_random_legal", "control", RANDOM_LEGAL, flee, "deterministic pseudo-random legal action in danger-near states"),
        ("control_keep_going", "control", KEEP_GOING, flee, "NOOP: keep the current direction in danger-near states"),
        # diagnostics (hand-written)
        ("diag_controller_takeover_any", "diagnostic", mock.V4_AVOIDS_GHOSTS, objective("any", "pellet_distance_gain", "controller_any", 0.3), "pathfinding-controller clone, every state"),
        ("diag_controller_takeover_danger", "diagnostic", mock.V4_AVOIDS_GHOSTS, objective("danger_near", "pellet_distance_gain", "controller_danger", 0.3),
         "pathfinding-controller clone, danger-near states only"),
        ("diag_greedy_flee_fixture", "diagnostic", None, flee,
         "greedy ghost avoidance (the repository test fixture)"),
        ("diag_greedy_flee_all", "diagnostic", FLEE_ALL, flee, "greedy: step to the neighbour farthest from the nearest dangerous ghost"),
        ("diag_greedy_flee_within3", "diagnostic", FLEE_WITHIN3, flee, "greedy flee only when a dangerous ghost is within 3 steps"),
        *[(f"diag_greedy_flee_within{r}", "diagnostic", FLEE_WITHIN.replace("RADIUS", str(r)), flee, f"greedy flee only when a dangerous ghost is within {r} steps (radius sweep)")
          for r in (1, 2, 4, 5)],
        ("diag_timer_blind_chase", "diagnostic", TIMER_BLIND, objective(*FR, "timer_blind"), "chase the nearest frightened ghost, ignoring the timer"),
        ("diag_timer_aware_1.0", "diagnostic", TIMER_AWARE.replace("MARGIN", "1.0"), objective(*FR, "timer_aware_1.0"), "chase only when reachable before the frightened timer ends"),
        ("diag_timer_aware_1.5", "diagnostic", TIMER_AWARE.replace("MARGIN", "1.5"), objective(*FR, "timer_aware_1.5"), "same with a 1.5 safety margin"),
        # LLM-generated (earlier runs)
        ("llm_qwen_K0_flee_v1", "llm", first("runs/exp_knowledge/K0_flee/s1/discovery/*/candidates/0_v1/skill.py"), flee, "Qwen, K0: flee from the nearest danger tile"),
        ("llm_qwen_K1_flee_v1", "llm", first("runs/exp_knowledge/K1_flee/s1/discovery/*/candidates/0_v1/skill.py"), flee, "Qwen, K1: flee within 2, otherwise keep direction"),
        ("llm_qwen_K2_flee_v1", "llm", first("runs/exp_knowledge/K2_flee/s1/discovery/*/candidates/0_v1/skill.py"), flee, "Qwen, K2: UP inside the danger zone"),
        ("llm_llama_K0_flee_v1", "llm", first("runs/exp_knowledge_llama31_8b/K0_flee/s1/discovery/*/candidates/0_v1/skill.py"), flee, "Llama, K0: opposite of the ghost's direction"),
        ("llm_llama_K1_flee_v2", "llm", first("runs/exp_knowledge_llama31_8b/K1_flee/s1/discovery/*/candidates/0_v2/skill.py"), flee, "Llama, K1: constant RIGHT"),
        ("llm_qwen_pilot_chase", "llm", first("runs/diagnostics/accepted_pilot_candidate.py"), objective(*FR, "pilot_chase"),
         "Qwen pilot ghost chaser (accepted under specialist v1, replicated 1 of 10)"),
    ]
    rows = []
    for name, kind, src, obj, note in out:
        if name == "diag_greedy_flee_fixture":
            from tests.gameplay_controls import FLEE_FIXTURE
            src = FLEE_FIXTURE
        if src:
            rows.append({"name": name, "kind": kind, "source": src, "objective": obj, "note": note})
    return rows


def _cached(cache, key, make):
    if key not in cache:
        cache[key] = make()
    return cache[key]


def branch_rows(skill, obj, runner, points, facts_cache, ref_cache, cfg_ppo, mask_mode):
    """evaluate_pool of skillforge.discovery.ppo_relative, but returning the per-state rows so that they can be re-summarised (gate commit, halves)."""
    spec = ppo_mod.spec_view(cfg_ppo)
    commits = list(spec["commits"])
    rows = []
    for p in points:
        f = facts_cache.setdefault(p["index"], StateFacts(p["raw"]))
        if not f.situation(obj["situation"]):
            continue
        if sum(1 for r in rows if r["kind"] == "branched") >= spec["max_branches"]:
            break
        r = skill.run(build_state(p["raw"], p["ticks"], mask_mode, timers=p["timers"]), runner.step_budget)
        if not r.usable:
            rows.append({"kind": "not_available", "point": p["index"]})
            continue
        if r.action == p["policy_action"]:
            rows.append({"kind": "same_action", "point": p["index"]})
            continue
        danger = f.dist("danger")[f.player]
        danger = None if danger < 0 else danger
        by_commit = {}
        for c in commits:
            refs = {"policy": _cached(ref_cache, ("policy", p["index"]), lambda: runner.play(p)),
                    "random_legal": _cached(ref_cache, ("random", c, p["index"]), lambda: runner.play(p, mode="random_legal", commit=c))}
            by_commit[c] = {"skill": runner.play(p, skill, commit=c), "refs": refs}
        rows.append({"kind": "branched", "point": p["index"], "episode": p["episode"], "action": r.action, "controller_action": p["policy_action"], "by_commit": by_commit,
                     "context": {"danger_bucket": sel._bucket(danger), "fright_bucket": specialist.fright_bucket(p["timers"]), "description": f.describe()}})
    return rows


def cell(summary, commit, ref="policy", cp=240):
    c = (summary.get("cells", {}).get(str(commit), {}).get(ref, {})).get(str(cp))
    if not c:
        return None
    pc = c.get("pellet_delta_ci") or {}
    return {"net": c["net_benefit"]["mean"], "net_lb": c["net_benefit"]["lo"], "net_hi": c["net_benefit"]["hi"], "benefit": c["benefit"], "harm": c["harm"], "neutral": c["neutral"],
            "death_mean": c["death_delta"]["mean"], "death_ub": c["death_delta"]["hi"], "skill_only_death": c["skill_only_death_rate"], "ref_only_death": c["reference_only_death_rate"],
            "pellet_mean": pc.get("mean"), "pellet_lb": pc.get("lo")}


def trim(summary):
    """What is stored per reference: counts and, per commit, reference and checkpoint, the net-benefit and death cells."""
    out = {k: summary[k] for k in ("situation_states", "not_available", "same_as_controller", "branched", "episodes", "applicability_rate", "distinct_rate", "replay_mismatches")}
    out["cells"] = {str(c): {ref: {str(cp): cell(summary, c, ref, cp) for cp in (20, 60, 120, 240)} for ref in ("policy", "random_legal")} for c in COMMITS if summary["cells"].get(str(c))}
    out["strata"] = summary.get("strata")
    return out


def requirements_at(summaries, cfg_ppo, acc, gate):
    sums = []
    for name, s in summaries:
        s2 = dict(s)
        s2["gate"] = dict(s["gate"], commit=gate)
        sums.append((name, s2))
    return [{"name": r["name"].split(":", 1)[1], "passed": bool(r["passed"]), "value": r["value"], "threshold": r["threshold"]}
            for r in ppo_mod.requirements(sums, cfg_ppo, acc, "dev_pcf:")]


def evaluate_one(ev, entry, cfg_ppo, log):
    t0 = time.time()
    name, obj = entry["name"], entry["objective"]
    rec = {"name": name, "kind": entry["kind"], "note": entry["note"], "objective": {"situation": obj["situation"], "metric": obj["metric"]},
           "source_sha256": None}
    try:
        skill = compile_skill(entry["source"])
    except SkillValidationError as e:
        rec["structural_ok"], rec["structural_issues"] = False, e.issues[:3]
        return rec
    rec["structural_ok"] = True
    dev = ev._measure(skill, obj, ev.dev(), "dev", collect_examples=False)
    dev.pop("outputs")
    reqs = ev._behaviour_requirements(dev, obj, "dev")
    rec["dev"] = {k: dev[k] for k in ("states", "situation_states", "usable_in_situation", "mean_effect", "mean_effect_random_legal", "mean_effect_baseline", "errors", "masked_actions",
                                      "fingerprint") if k in dev}
    rec["dev"]["requirements"] = [{"name": r["name"].split(":", 1)[1], "passed": bool(r["passed"]), "value": r["value"], "threshold": r["threshold"]} for r in reqs]
    rec["dev"]["passed"] = all(r["passed"] for r in reqs)
    rec["dev_seconds"] = round(time.time() - t0, 2)
    if dev["errors"] and dev["usable_in_situation"] == 0:
        rec["pcf_skipped"] = "the skill never ran cleanly in the declared situation"
        return rec
    t1 = time.time()
    spec = ppo_mod.spec_view(cfg_ppo)
    per_ref, rows_by_ref, summaries = {}, {}, []
    for i, runner in enumerate(ev._reference_runners()):
        pts = ev._pcf_pool(i, "dev")
        rows = branch_rows(skill, obj, runner, pts, ev._pcf_facts[(i, "dev")], ev._pcf_cache[(i, "dev")], cfg_ppo, ev.ev["mask_mode"])
        key = ppo_mod.progress_key(cfg_ppo, obj)
        spec_i = ppo_mod.spec_view(cfg_ppo)
        s = specialist.summarize(rows, obj, key, spec_i)
        summaries.append((runner.name, s))
        rows_by_ref[runner.name] = rows
        per_ref[runner.name] = trim(s)
        halves = {}
        episodes = sorted({r["episode"] for r in rows if r["kind"] == "branched"})
        for h in (0, 1):
            keep = set(episodes[h::2])
            sub = [r for r in rows if r["kind"] != "branched" or r["episode"] in keep]
            sh = specialist.summarize(sub, obj, key, spec_i)
            halves[str(h)] = {"branched": sh["branched"], "episodes": sh["episodes"], **{str(c): cell(sh, c) for c in COMMITS}}
        per_ref[runner.name]["halves"] = halves
    rec["pcf"] = {"references": per_ref, "seconds": round(time.time() - t1, 1)}
    rec["gate_requirements"] = {str(c): requirements_at(summaries, cfg_ppo, ev.acc, c) for c in COMMITS}
    rec["gate_pass"] = {str(c): all(r["passed"] for r in v) for c, v in rec["gate_requirements"].items()}
    rec["seconds"] = round(time.time() - t0, 1)
    log(f"{name}: dev {'PASS' if rec['dev']['passed'] else 'fail'} effect {rec['dev'].get('mean_effect')} | pcf seconds {rec['pcf']['seconds']} | "
        + " ".join(f"c{c}: net {per_ref['speedrun_ppo']['cells'].get(str(c), {}).get('policy', {}).get('240', {}).get('net')}" for c in COMMITS))
    return rec


def build_evaluator(dev_seed=None, integrity=False):
    cfg = dcfg.load(CONFIG)
    frozen = json.load(open(os.path.join(ROOT, PROTOCOL), encoding="utf-8"))
    now = dcfg.protocol_hash(cfg, EVALUATOR_VERSION)
    if frozen["protocol_hash"] != now:
        raise SystemExit(f"protocol hash {now} differs from the frozen {frozen['protocol_hash']}: refusing to run")
    p = cfg["evaluation"]["ppo_relative"]
    if integrity:                       # protocol 3 options (docs/EVALUATION_INTEGRITY.md): its own hash, never mixed with protocol-2 results
        p.update(start_random_steps=20, pellet_accounting="reward_wrapper", outside_branches=30)
        proto_hash = dcfg.protocol_hash(cfg, EVALUATOR_VERSION)
    else:
        proto_hash = frozen["protocol_hash"]
    if dev_seed is not None:
        if dev_seed in p["confirm_seeds"] or dev_seed in cfg["evaluation"]["inspected_seeds"]:
            raise SystemExit(f"seed {dev_seed} is a confirmatory or inspected seed")
        p["dev_seed"] = dev_seed
    p["commits"] = list(COMMITS)                                    # the exploratory configuration (gate_commit stays 20)
    cfg["evaluation"]["seed_ledger"] = ""                           # no ledger entries: no confirmatory seed is used
    return cfg, SkillEvaluator(cfg), proto_hash


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="runs/diagnostics/feasibility_phase1.json")
    ap.add_argument("--only", nargs="*", default=[])
    ap.add_argument("--dev-seed", type=int, default=None, help="another development pool seed (never a confirmatory or inspected seed)")
    ap.add_argument("--integrity", action="store_true", help="protocol-3 options: seed-dependent starts (20 random actions), the reward wrapper's pellet accounting, outside-situation branches")
    a = ap.parse_args(argv)
    cfg, ev, proto_hash = build_evaluator(a.dev_seed, a.integrity)
    cfg_ppo = cfg["evaluation"]["ppo_relative"]
    out_path = os.path.join(ROOT, a.out)
    done = json.load(open(out_path, encoding="utf-8")) if os.path.exists(out_path) else {"protocol_hash": proto_hash, "exploratory_commits": COMMITS,
                                                                                         "dev_seed": cfg_ppo["dev_seed"], "skills": {}}
    log = lambda m: print(m, flush=True)
    for entry in catalogue(cfg["acceptance"]):
        if a.only and entry["name"] not in a.only:
            continue
        if entry["name"] in done["skills"]:
            log(f"{entry['name']}: done, skipped")
            continue
        done["skills"][entry["name"]] = evaluate_one(ev, entry, cfg_ppo, log)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8", newline="\n") as f:
            json.dump(done, f, indent=1, default=str)
    ev.close()


if __name__ == "__main__":
    main()
