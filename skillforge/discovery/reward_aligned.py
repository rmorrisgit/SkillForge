"""Reward-aligned capability evaluation (protocol "reward-aligned-v1"). Separately versioned; it changes no frozen protocol and no existing threshold.

Why: the PPO-relative gates (protocols 1-4) count branch states where acting is better or worse at 240 steps (net-benefit share >= 0.10). Hybrid PPO
optimises the discounted return of its training reward. The two disagree: route_planner, which improved hybrid PPO in Stage 1, has a positive
return gain and a negative net-benefit share (docs/research/STAGE2_STAGE3_OVERNIGHT.md). This protocol measures the training objective directly and keeps
survival and safety as separate checks.

Measurement (per capability; development pool only, never a confirmatory seed):
  * branch points: states the frozen reference PPO reaches (ReferenceRunner.collect_points, dev_seed), the same pool for every capability.
  * game-stratified sampling (game-stratified-v1): the states where the capability is usable are grouped by game; within a game they are ordered to
    spread over the game (radical-inverse order of their position), and branches are taken round-robin across games up to max_branches. The frozen
    tails take states in pool order and so exhaust the budget on the first games.
  * per branch and duration K: the capability executed as an OPTION of at most K steps (skillforge/skills/options.py, as in hybrid training), then the
    reference policy, over the same horizon as the policy alone; branches run on after a lost life (matched horizons). A duration-matched random
    option is the trivial-behaviour reference.
  * primary quantity: discounted training-objective return (reference run's reward and gamma), option minus policy, one-sided 95% cluster bootstrap
    over games (the Stage 0 H1 quantity, pre-registered there; not tuned here).

Requirements (all at the gate duration; other durations reported):
  reliable        no runtime error and no masked action on the pool, deterministic, mean interpreter steps bounded, usable in >= 1% of states
  sample          >= 60 branches from >= 12 games
  return_gain     lower bound of (option - policy) discounted return > 0
  beats_random    lower bound of (option - duration-matched random) discounted return > 0
  safety          upper bound of extra lives lost per branch <= 0.10
  distinct        share of branches whose first action differs from the policy's >= 0.10
Evidence levels (docs/CAPABILITY_EVIDENCE.md):
  training_ready_experimental   `reliable` passes: may be used in EXPLORATORY hybrid PPO training, never presented as accepted
  development_screened          every requirement passes on the development pool
  production_accepted           only the existing confirmatory protocols, unchanged
"""
import hashlib
import json
import time

import numpy as np

from skillforge.discovery.ppo_relative import _probe
from skillforge.discovery.stats import ci_dict

VERSION = "reward-aligned-v1"
SAMPLING = "game-stratified-v1"
SETTINGS = {"pool_states": 1500, "stride": 15, "horizon": 240, "durations": [1, 20], "gate": 20, "max_branches": 150, "pellet_accounting": "reward_wrapper",
            "continue_after_life_loss": True, "confidence": 0.95, "bootstrap": 2000, "ci_seed": 1, "determinism_states": 100}
THRESHOLDS = {"min_branches": 60, "min_games": 12, "return_gain_lb": 0.0, "beats_random_lb": 0.0, "max_death_increase_ub": 0.10, "min_distinct_rate": 0.10,
              "min_usable_rate": 0.01, "max_mean_steps": 8000}
LEVELS = ("not_ready", "training_ready_experimental", "development_screened")
# v1 (unchanged): safety = upper bound of EXTRA LIVES LOST over the whole horizon (branches run on after a death).
V1 = {"version": VERSION, "settings": SETTINGS, "thresholds": THRESHOLDS, "safety": "lives_lost"}
# reward-aligned-v2: the only change in what is decided is the safety measure, which becomes the one the frozen PPO-relative protocols use: the
# extra probability that the FIRST life is lost within the horizon (outcome "died"). Total lives lost stays as a reported diagnostic. The threshold
# (0.10) is v1's and the frozen protocols'. Larger pool and branch budget for power. Fixed before any capability was evaluated under it.
VERSION_V2 = "reward-aligned-v2"
V2 = {"version": VERSION_V2, "settings": dict(SETTINGS, pool_states=3000, max_branches=300), "thresholds": THRESHOLDS, "safety": "first_life"}
PROFILES = {VERSION: V1, VERSION_V2: V2}


def spec_hash(profile=V1):
    """Hash of what decides the evidence level (reference-independent): version, sampling, settings, thresholds (and, from v2, the safety measure)."""
    body = {"version": profile["version"], "sampling": SAMPLING, "settings": profile["settings"], "thresholds": profile["thresholds"]}
    if profile is not V1:                                  # v1's body (and so its hash) is exactly what it was
        body["safety"] = profile["safety"]
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:16]


def readiness_qualification(report):
    """The record ExperimentalLibrary.register_experimental takes: training-ready iff the reliability requirement passed. Carries the
    development-screen outcome for information only; it never upgrades the evidence level beyond what the report says."""
    rel = report["reliability"]
    return {"spec": VERSION, "spec_hash": spec_hash(), "qualified": bool(rel["passed"]), "failures": [] if rel["passed"] else ["reliable"],
            "source_sha256": report["sha256"], "evidence_level": "training_ready_experimental" if rel["passed"] else "not_ready",
            "development_screen": {"evidence_level": report["evidence_level"], "failed": report["failed"]}, "reliability": rel}


def protocol_record(reference, dev_seed, profile=V1):
    body = {"version": profile["version"], "sampling": SAMPLING, "settings": profile["settings"], "thresholds": profile["thresholds"], "dev_seed": dev_seed,
            "reference": {k: reference.get(k) for k in ("name", "run", "sha256")}, "quantity": "discounted training-objective return, option - policy"}
    if profile is not V1:
        body["safety"] = profile["safety"]
    return dict(body, protocol_hash=hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:16])


def custom_reward_runner(reference, spec, overrides):
    """A ReferenceRunner for `reference` whose branches are SCORED with the reference run's reward plus `overrides` (weights by term, optional terms
    included). The policy, its observations and the game are unchanged; only the reward that branches accumulate differs. This is an EVALUATION
    reward: the reference model was trained on its own reward (runner.trained_reward), not on this one. Built outside reference.py, which is frozen."""
    import copy
    from skillforge import rewards
    from skillforge.discovery.reference import ReferenceRunner
    from skillforge.envs import make_env
    runner = ReferenceRunner(reference, spec)
    runner.trained_reward = copy.deepcopy(runner.cfg["reward"])
    if overrides:
        cfg = copy.deepcopy(runner.cfg)
        cfg["reward"]["weights"] = rewards.resolved_weights(dict(cfg["reward"]["weights"], **{k: float(v) for k, v in overrides.items()}))
        runner.env.close()
        runner.cfg, runner.env = cfg, make_env(cfg, noop_max=0)
        runner.pe = runner.env.unwrapped
    runner.evaluation_reward = {"objective": runner.cfg["reward"]["objective"], "weights": dict(runner.cfg["reward"]["weights"]),
                                "overrides": {k: float(v) for k, v in (overrides or {}).items()},
                                "note": "evaluation reward used to score branches; the reference policy was trained on trained_reward"}
    return runner


def _radical_inverse(i):
    v, f = 0.0, 0.5
    while i:
        v += f * (i & 1)
        i >>= 1
        f /= 2
    return v


def stratified(usable, max_branches):
    """usable: [(point, first_action)] in pool order. Round-robin across games, spread within each game."""
    games = {}
    for item in usable:
        games.setdefault(item[0]["episode"], []).append(item)
    queues = [[g[j] for j in sorted(range(len(g)), key=_radical_inverse)] for _, g in sorted(games.items())]
    out, r = [], 0
    while len(out) < max_branches and any(r < len(q) for q in queues):
        for q in queues:
            if r < len(q) and len(out) < max_branches:
                out.append(q[r])
        r += 1
    return out


def reliability(skill, runner, points, mask_mode):
    """Run the capability on every pool state: errors, masked actions, cost, usable rate, action histogram, determinism (reverse-order rerun)."""
    errors, masked, steps, usable, hist, kinds = 0, 0, [], [], [0] * 5, {}
    for p in points:
        r = skill.run(_probe(runner, skill, p, mask_mode), runner.step_budget)
        steps.append(r.steps)
        if r.error_kind is not None:
            errors += 1
            kinds[str(r.error_kind)] = kinds.get(str(r.error_kind), 0) + 1
        elif r.masked:
            masked += 1
        elif r.usable:
            usable.append((p, r.action))
            hist[int(r.action)] += 1
    probe = list(reversed(usable[:: max(len(usable) // SETTINGS["determinism_states"], 1)]))[: SETTINGS["determinism_states"]]
    mismatch = sum(1 for p, a in probe if skill.run(_probe(runner, skill, p, mask_mode), runner.step_budget).action != a)
    n = max(len(points), 1)
    rel = {"states": len(points), "errors": errors, "error_kinds": kinds, "masked": masked, "usable": len(usable), "usable_rate": round(len(usable) / n, 4),
           "mean_steps": round(float(np.mean(steps)), 1) if steps else 0.0, "max_steps": int(max(steps)) if steps else 0, "action_hist": hist,
           "largest_action_share": round(max(hist) / max(sum(hist), 1), 3), "determinism_checked": len(probe), "determinism_mismatches": mismatch}
    rel["passed"] = (errors == 0 and masked == 0 and mismatch == 0 and rel["mean_steps"] <= THRESHOLDS["max_mean_steps"]
                     and rel["usable_rate"] >= THRESHOLDS["min_usable_rate"])
    return rel, usable


def _outcome(b):
    return {"return": b["discounted_return"], "reward": b["reward"], "pellets": b["pellets_eaten"], "death": int(b["died"]), "lives_lost": b["lives_lost"],
            "levels": b["levels_cleared"], "ghosts": b["ghosts_eaten"], "replay_ok": b["replay_ok"]}


def _ci(vals, eps):
    return ci_dict(vals, seed=SETTINGS["ci_seed"], n_boot=SETTINGS["bootstrap"], confidence=SETTINGS["confidence"], clusters=eps) if vals else None


def branch_rows(skill, runner, chosen, policy_cache, random_cache):
    rows = []
    for p, first in chosen:
        if p["index"] not in policy_cache:
            policy_cache[p["index"]] = _outcome(runner.play(p, stop_at_death=False))
        row = {"point": p["index"], "episode": p["episode"], "first_action": int(first), "policy_action": int(p["policy_action"]),
               "first_differs": int(first) != int(p["policy_action"]), "policy": policy_cache[p["index"]], "by_k": {}}
        for k in SETTINGS["durations"]:
            b = runner.play(p, skill, commit=k, execution="option", stop_at_death=False)
            tau = max(int(b["option"]["steps"]), 1)
            if (tau, p["index"]) not in random_cache:
                random_cache[(tau, p["index"])] = _outcome(runner.play(p, mode="random_legal", commit=tau, stop_at_death=False))
            row["by_k"][str(k)] = {"option": {kk: b["option"][kk] for kk in ("steps", "reason") if kk in b["option"]}, "outcome": _outcome(b),
                                   "random": random_cache[(tau, p["index"])]}
        rows.append(row)
    return rows


def summarize(rows):
    eps = [r["episode"] for r in rows]
    out = {}
    for k in map(str, SETTINGS["durations"]):
        d = lambda m, ref: [r["by_k"][k]["outcome"][m] - (r["policy"][m] if ref == "policy" else r["by_k"][k]["random"][m]) for r in rows]
        taus = [r["by_k"][k]["option"]["steps"] for r in rows]
        reasons = {}
        for r in rows:
            reasons[r["by_k"][k]["option"].get("reason")] = reasons.get(r["by_k"][k]["option"].get("reason"), 0) + 1
        out[k] = {"return_vs_policy": _ci(d("return", "policy"), eps), "return_vs_random": _ci(d("return", "random"), eps),
                  "death_vs_policy": _ci(d("death", "policy"), eps), "lives_lost_vs_policy": _ci(d("lives_lost", "policy"), eps),
                  "pellets_vs_policy": _ci(d("pellets", "policy"), eps), "levels_vs_policy": _ci(d("levels", "policy"), eps),
                  "duration_mean": round(float(np.mean(taus)), 2) if taus else None, "termination": reasons}
    return out


def requirements(rel, rows, summary, profile=V1):
    g = summary.get(str(profile["settings"]["gate"])) or {}
    safety_key = "lives_lost_vs_policy" if profile["safety"] == "lives_lost" else "death_vs_policy"
    games = len({r["episode"] for r in rows})
    distinct = (sum(r["first_differs"] for r in rows) / len(rows)) if rows else 0.0
    lb = lambda x: (x or {}).get("lo")
    ub = lambda x: (x or {}).get("hi")
    T = THRESHOLDS
    req = [("reliable", rel["passed"], {k: rel[k] for k in ("errors", "masked", "determinism_mismatches", "mean_steps", "usable_rate")}),
           ("sample", len(rows) >= T["min_branches"] and games >= T["min_games"], {"branches": len(rows), "games": games}),
           ("return_gain", lb(g.get("return_vs_policy")) is not None and lb(g["return_vs_policy"]) > T["return_gain_lb"], g.get("return_vs_policy")),
           ("beats_random", lb(g.get("return_vs_random")) is not None and lb(g["return_vs_random"]) > T["beats_random_lb"], g.get("return_vs_random")),
           ("safety", ub(g.get(safety_key)) is not None and ub(g[safety_key]) <= T["max_death_increase_ub"],
            dict(g.get(safety_key) or {}, measure=profile["safety"], total_lives_lost_diagnostic=g.get("lives_lost_vs_policy"))
            if profile is not V1 else g.get(safety_key)),
           ("distinct", distinct >= T["min_distinct_rate"], round(distinct, 3))]
    return [{"name": n, "passed": bool(ok), "value": v} for n, ok, v in req]


def evaluate(skill, runner, points, mask_mode, policy_cache, random_cache, profile=V1):
    """profile: V1 (default, unchanged) or V2. Durations, horizon, bootstrap and the reliability rule are the same in both."""
    t0 = time.perf_counter()
    rel, usable = reliability(skill, runner, points, mask_mode)
    chosen = stratified(usable, profile["settings"]["max_branches"]) if rel["passed"] else []
    rows = branch_rows(skill, runner, chosen, policy_cache, random_cache)
    summary = summarize(rows) if rows else {}
    reqs = requirements(rel, rows, summary, profile)
    level = "development_screened" if all(r["passed"] for r in reqs) else "training_ready_experimental" if rel["passed"] else "not_ready"
    return {"version": profile["version"], "sha256": skill.sha256, "kind": getattr(skill, "kind", "reactive"), "reliability": rel, "branches": len(rows),
            "games": len({r["episode"] for r in rows}), "summary": summary, "requirements": reqs,
            "failed": [r["name"] for r in reqs if not r["passed"]], "evidence_level": level, "seconds": round(time.perf_counter() - t0, 1)}, rows
