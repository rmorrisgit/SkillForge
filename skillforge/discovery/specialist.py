"""Specialist acceptance: paired counterfactual evaluation of a skill in the states where it chooses to act.

Why this exists (evidence in docs/METHODOLOGY.md): the original gameplay gates play a skill in every state where it returns an
action and require the game to be no worse than the pathfinding controller playing alone. That judges a skill as a complete
replacement policy. A hybrid PPO agent does not do that: it picks a skill in some states and a primitive action in others. A
specialist that wins in some situations and loses in others fails the replacement test although a selective policy could profit
from it, and a skill that happens to preserve overall play can still add nothing. So the question asked here is different:

    In the states where the skill acts, is the outcome better or worse than what the reference policy would have done
    from the very same state, how much, how reliably, and what is the worst case?

Protocol (every number below is fixed by config before a confirmatory run, see configs/discovery_specialist.toml):
  * Branch points: replayable states from seeded exploration episodes (selective.collect_branch_points). The game is
    deterministic, so a branch is replayed from reset and checked against the stored state (replay_integrity).
  * Intervention: the skill acts in the branch state, then keeps acting while it stays applicable for up to `commit` steps, then
    the controller plays. `commit` is an EVALUATION device that stands in for a policy that keeps choosing the skill; it is not an
    action semantics: in the hybrid action space a skill still stands for one primitive step (skills/hybrid.py).
    Several commitments are evaluated (commit 1 shows what one selection does, the gate commit what a short run of selections does).
  * References: the controller (primary), a seeded random legal action sequence of the same length, and "keep direction"
    (NOOP) of the same length. A skill must not look good only because the controller is a weak opponent.
  * Outcome per branch at several checkpoints (short-term versus long-term): died, score gained, pellets, ghosts eaten,
    objective progress. Paired differences per state go into seeded bootstrap intervals (stats.py).
  * Verdicts use lower or upper confidence bounds, a minimum sample, a catastrophic-downside bound on deaths caused by the
    skill and the absence of a short-term trap (a gain at the final checkpoint that hides a loss at an earlier one).
The pool whose numbers agents see (development) and the pool that decides (confirmatory) use different seeds; the
confirmatory seed must be one that was never inspected (config evaluation.inspected_seeds)."""
from skillforge.discovery import selective as sel
from skillforge.discovery.stats import ci_dict
from skillforge.skills.api import build_state

PROTOCOL_VERSION = "1"
REFERENCES = ("controller", "random_legal", "keep_direction")
FRIGHT_BUCKETS = (("no frightened ghost", None, None), ("frightened time left <= 60 ticks", 1, 60),
                  ("frightened time left 61-180 ticks", 61, 180), ("frightened time left > 180 ticks", 181, None))
LABEL_VALUE = {"benefit": 1.0, "neutral": 0.0, "harm": -1.0}


def _req(name, passed, value, threshold, detail="", op=None):
    return {"name": name, "passed": bool(passed), "value": value, "threshold": threshold, "detail": detail, "op": op}


def fright_bucket(timers):
    """Descriptive stratum from the engine's exact frightened time left (largest over the frightened ghosts)."""
    left = max((int(v) for v in (timers or (0, 0, 0, 0))[:4]), default=0)
    for name, lo, hi in FRIGHT_BUCKETS:
        if lo is None:
            if left <= 0:
                return name
        elif left >= lo and (hi is None or left <= hi):
            return name
    return FRIGHT_BUCKETS[-1][0]


def make_runner(spec, step_budget, mask_mode):
    return sel.BranchRunner(spec["horizon"], max(spec["commits"]), step_budget, mask_mode, checkpoints=spec["checkpoints"],
                            reference_seed=spec["reference_seed"])


def pool(spec, label, exclude=frozenset()):
    """Branch points of the development or confirmatory pool (a different seed each; confirmatory excludes every state of the others)."""
    seed = spec["dev_seed" if label == "dev" else "confirm_seed"]
    return sel.collect_branch_points(seed, spec["pool_states"], spec["stride"], spec["noop_max"], exclude=exclude)


def _branch_pair(point, skill, action, commit, ref, runner, cache):
    key = (ref, 0 if ref == "controller" else commit, point.index)
    if key not in cache:
        cache[key] = runner.play(point) if ref == "controller" else runner.play(point, reference=ref, commit=commit)
    return cache[key]


def evaluate_counterfactual(skill, objective, points, runner, facts_of, cache, spec, step_budget, mask_mode, collect_examples=False):
    """Play the skill's branches and every reference's branch from each usable branch point. `cache` (dict) keeps the reference
    branches, which do not depend on the candidate. Returns (summary, examples)."""
    key = sel.OBJECTIVE_PROGRESS[objective["metric"]][0]
    commits, refs = list(spec["commits"]), list(spec["references"])
    rows = []
    for p in points:
        f = facts_of(p)
        if not f.situation(objective["situation"]):
            continue
        if sum(1 for r in rows if r["kind"] == "branched") >= spec["max_branches"]:
            break
        r = skill.run(build_state(p.raw, p.ticks, mask_mode, timers=p.timers), step_budget)
        if not r.usable:
            rows.append({"kind": "not_available", "point": p.index})
            continue
        if r.action == p.baseline_action:
            rows.append({"kind": "same_action", "point": p.index})
            continue
        danger = f.dist("danger")[f.player]
        danger = None if danger < 0 else danger
        by_commit = {}
        for c in commits:
            by_commit[c] = {"skill": runner.play(p, skill, r.action, commit=c),
                            "refs": {ref: _branch_pair(p, skill, r.action, c, ref, runner, cache) for ref in refs}}
        rows.append({"kind": "branched", "point": p.index, "episode": p.episode, "action": r.action, "controller_action": p.baseline_action,
                     "by_commit": by_commit,
                     "context": {"danger_bucket": sel._bucket(danger), "fright_bucket": fright_bucket(p.timers), "description": f.describe()}})
    summary = summarize(rows, objective, key, spec)
    examples = []
    if collect_examples:
        gc, last = spec["gate_commit"], max(spec["checkpoints"])
        for label in ("harm", "benefit"):
            hits = [r for r in rows if r["kind"] == "branched" and _label(r, gc, "controller", last, key, spec) == label][:sel.MAX_EXAMPLES]
            for r in hits:
                sk, ref = r["by_commit"][gc]["skill"]["checkpoints"][last], r["by_commit"][gc]["refs"]["controller"]["checkpoints"][last]
                examples.append({"outcome": label, "point": r["point"], "situation": r["context"]["description"], "skill_action": r["action"],
                                 "controller_action": r["controller_action"], "skill_died": sk["died"], "controller_died": ref["died"],
                                 "score_delta": sk["score"] - ref["score"], "progress_delta": sel._progress(sk, key) - sel._progress(ref, key)})
    return summary, examples


def _label(row, commit, ref, checkpoint, key, spec):
    b = row["by_commit"][commit]
    return sel.classify(b["skill"]["checkpoints"][checkpoint], b["refs"][ref]["checkpoints"][checkpoint], key,
                        spec["neutral_score_band"], spec["neutral_pellet_band"])


def _stats(rows, commit, ref, checkpoint, key, spec):
    """Paired statistics of one (commit, reference, checkpoint) cell."""
    labels, d_score, d_death, d_pellets, d_progress, skill_only, ref_only = [], [], [], [], [], 0, 0
    episodes = [r["episode"] for r in rows]
    for r in rows:
        b = r["by_commit"][commit]
        s, x = b["skill"]["checkpoints"][checkpoint], b["refs"][ref]["checkpoints"][checkpoint]
        labels.append(sel.classify(s, x, key, spec["neutral_score_band"], spec["neutral_pellet_band"]))
        d_score.append(s["score"] - x["score"])
        d_death.append(float(s["died"]) - float(x["died"]))
        d_pellets.append(s["pellets_eaten"] - x["pellets_eaten"])
        d_progress.append(sel._progress(s, key) - sel._progress(x, key))
        skill_only += bool(s["died"] and not x["died"])
        ref_only += bool(x["died"] and not s["died"])
    n = len(rows)
    ci = lambda v, tag: ci_dict(v, spec["ci_seed"], spec["bootstrap"], spec["confidence"], clusters=episodes)
    return {"states": n, "benefit": labels.count("benefit"), "harm": labels.count("harm"), "neutral": labels.count("neutral"),
            "net_benefit": ci([LABEL_VALUE[l] for l in labels], "nb"), "score_delta": ci(d_score, "score"),
            "death_delta": ci(d_death, "death"), "skill_only_death_rate": (skill_only / n) if n else None,
            "reference_only_death_rate": (ref_only / n) if n else None,
            "pellet_delta": ci(d_pellets, "pel")["mean"], "progress_delta": ci(d_progress, "prog")["mean"],
            # reported only, never gating: over a fixed horizon the speedrun reward's step term cancels in a paired difference, so the speedrun return change
            # per state is 10 x the pellet change (plus 1000 per extra level, which a 240-step branch cannot observe)
            "pellet_delta_ci": ci(d_pellets, "pel")}


def _group(rows, commit, ref, checkpoint, key, spec):
    if not rows:
        return None
    s = _stats(rows, commit, ref, checkpoint, key, spec)
    return {"states": s["states"], "benefit_rate": s["benefit"] / s["states"], "harm_rate": s["harm"] / s["states"],
            "net_benefit": s["net_benefit"]["mean"], "mean_score_delta": s["score_delta"]["mean"], "mean_death_delta": s["death_delta"]["mean"]}


def summarize(rows, objective, key, spec):
    branched = [r for r in rows if r["kind"] == "branched"]
    gc, last = spec["gate_commit"], max(spec["checkpoints"])
    primary = spec.get("primary_reference", "controller")        # the reference the gates compare with (PPO-relative protocol: "policy")
    out = {"metric": objective["metric"], "progress": key, "progress_description": sel.OBJECTIVE_PROGRESS[objective["metric"]][1],
           "protocol_version": PROTOCOL_VERSION, "situation_states": len(rows),
           "not_available": sum(r["kind"] == "not_available" for r in rows), "same_as_controller": sum(r["kind"] == "same_action" for r in rows),
           "branched": len(branched), "episodes": len({r["episode"] for r in branched}),
           "replay_mismatches": sum(1 for r in branched for b in r["by_commit"].values()
                                    if not (b["skill"]["replay_ok"] and all(x["replay_ok"] for x in b["refs"].values()))),
           "gate": {"commit": gc, "checkpoint": last, "reference": primary}, "cells": {}}
    usable = out["branched"] + out["same_as_controller"]
    out["applicability_rate"] = (usable / out["situation_states"]) if out["situation_states"] else None
    out["distinct_rate"] = (out["branched"] / usable) if usable else None
    for c in spec["commits"]:
        out["cells"][str(c)] = {ref: {str(h): _stats(branched, c, ref, h, key, spec) for h in spec["checkpoints"]} for ref in spec["references"]} if branched else {}
    if branched:
        buckets = {}
        for name, field in (("danger", "danger_bucket"), ("frightened_time", "fright_bucket")):
            names = sorted({r["context"][field] for r in branched})
            buckets[name] = {n: _group([r for r in branched if r["context"][field] == n], gc, primary, last, key, spec) for n in names}
        out["strata"] = {"note": "descriptive only; small groups, not a requirement, to be confirmed on a fresh pool before use", **buckets}
        window = spec["direct_death_window"]
        causes = {"skill_only_deaths": 0, "direct": 0, "delayed": 0}
        for r in branched:
            s, x = r["by_commit"][gc]["skill"], r["by_commit"][gc]["refs"][primary]
            if s["checkpoints"][last]["died"] and not x["checkpoints"][last]["died"]:
                causes["skill_only_deaths"] += 1
                gap = s["died_step"] - (s["last_skill_step"] if s["last_skill_step"] is not None else 0)
                causes["direct" if gap <= window else "delayed"] += 1
        causes["definition"] = (f"direct = the life was lost within {window} steps of the skill's last action; delayed = later, "
                                "after the controller had resumed (an indirect consequence of earlier skill actions)")
        out["death_causes"] = causes
    return out


def requirements(summary, spec, acc, prefix):
    """The predefined specialist requirements for one pool. `prefix` ('dev_cf:' or 'heldout_cf:') names the stage. The primary reference
    is the one recorded in the summary (the controller for the specialist protocol, the frozen policy for the PPO-relative one)."""
    p, gc, last = prefix, str(summary["gate"]["commit"]), str(summary["gate"]["checkpoint"])
    ref = summary["gate"]["reference"]
    cell = summary["cells"].get(gc, {})
    who = "the controller" if ref == "controller" else "the reference policy"
    ctl = cell.get(ref, {}).get(last)
    rnd = cell.get("random_legal", {}).get(last)
    n = summary["branched"]
    none = lambda v: v is None
    nb = ctl["net_benefit"] if ctl else {"mean": None, "lo": None}
    sc = ctl["score_delta"] if ctl else {"mean": None, "lo": None, "hi": None}
    dd = ctl["death_delta"] if ctl else {"hi": None}
    ge = lambda v, t: (not none(v)) and v >= t
    le = lambda v, t: (not none(v)) and v <= t
    # a gain at the final checkpoint must not hide a loss earlier on
    worst_short = None
    if cell.get(ref):
        worst_short = min(cs["net_benefit"]["mean"] for cs in cell[ref].values() if cs["net_benefit"]["mean"] is not None)
    skill_only = ctl["skill_only_death_rate"] if ctl else None
    reqs = [
        _req(p + "replay_integrity", summary["replay_mismatches"] == 0, summary["replay_mismatches"], 0, "a replayed branch point did not reproduce its stored state", "=="),
        _req(p + "sample_size", n >= acc["spec_min_branched"] and summary["episodes"] >= acc["spec_min_episodes"],
             {"states": n, "episodes": summary["episodes"]}, {"states": acc["spec_min_branched"], "episodes": acc["spec_min_episodes"]},
             f"states where the skill acted differently from the controller ({summary['situation_states']} in the declared situation), and the number of "
             "separate games they come from (states of one game are correlated, so the intervals resample games)", ">="),
        _req(p + "net_benefit", ge(nb["lo"], acc["spec_min_net_benefit_lb"]) and ge(nb["mean"], acc["spec_min_net_benefit"]),
             {"mean": nb["mean"], "lower_bound": nb["lo"]}, {"mean": acc["spec_min_net_benefit"], "lower_bound": acc["spec_min_net_benefit_lb"]},
             f"share of states where acting beats {who} minus the share where it loses, after {last} steps (commitment {gc}); lower bound is the one-sided "
             f"{spec['confidence']:.0%} bootstrap bound", ">="),
        _req(p + "score_advantage", ge(sc["lo"], acc["spec_min_score_advantage_lb"]), {"mean": sc["mean"], "lower_bound": sc["lo"]},
             acc["spec_min_score_advantage_lb"], f"mean game points gained over {who} from the same state (lower bound)", ">="),
        _req(p + "no_catastrophic_downside", le(dd["hi"], acc["spec_max_death_increase_ub"]) and le(skill_only, acc["spec_max_skill_only_death_rate"]),
             {"death_increase_upper_bound": dd["hi"], "skill_only_death_rate": skill_only},
             {"death_increase_upper_bound": acc["spec_max_death_increase_ub"], "skill_only_death_rate": acc["spec_max_skill_only_death_rate"]},
             f"extra lives lost against {who} (upper bound) and the share of states where only the skill branch lost a life", "<="),
        _req(p + "no_short_term_trap", ge(worst_short, -acc["spec_horizon_tolerance"]), worst_short, -acc["spec_horizon_tolerance"],
             "the worst net benefit over the checkpoints (a final gain must not hide an earlier loss)", ">="),
        _req(p + "beats_random_reference", bool(rnd) and ge(rnd["net_benefit"]["mean"], acc["spec_min_net_benefit_vs_random"]),
             None if not rnd else rnd["net_benefit"]["mean"], acc["spec_min_net_benefit_vs_random"],
             "net benefit against a seeded random legal action sequence of the same length", ">="),
        _req(p + "distinct_from_controller", ge(summary["distinct_rate"], acc["spec_min_distinct_rate"]), summary["distinct_rate"],
             acc["spec_min_distinct_rate"], f"share of the skill's applications whose first action differs from the {'controller' if ref == 'controller' else 'reference policy'}'s", ">="),
    ]
    return reqs


def profile_of(report):
    """Deterministic classification of a candidate from the stages that ran (never a verdict by itself). One of:
    invalid, misses_objective, general_strategy, specialist, locally_effective_globally_harmful, no_added_capability, inconclusive."""
    reqs = {r["name"]: r for r in report["requirements"]}
    stages = report["stages"]
    if not stages.get("structural", {}).get("passed", False):
        return {"kind": "invalid", "basis": "structural validation failed"}
    dev_beh = [r for n, r in reqs.items() if n.startswith("dev:")]
    if any(not r["passed"] for r in dev_beh):
        return {"kind": "misses_objective", "basis": "the development behaviour requirements failed: " + ", ".join(r["name"] for r in dev_beh if not r["passed"])}
    cf = [r for n, r in reqs.items() if n.startswith(("dev_cf:", "dev_pcf:"))]
    orig = report.get("original_gameplay", {})
    if not cf:
        return {"kind": "inconclusive", "basis": "no counterfactual stage (acceptance.mode = global)"}
    failed = {r["name"].split(":", 1)[1] for r in cf if not r["passed"]}
    failed = {"no_harm" if n.startswith("no_harm_") else n for n in failed}
    cf_ok = not failed
    general = bool(orig) and all(orig.get(k, False) for k in orig)
    if cf_ok and general:
        return {"kind": "general_strategy", "basis": "paired counterfactual gates and the original forced-activation gameplay gates all pass"}
    if cf_ok:
        return {"kind": "specialist", "basis": "paired counterfactual gates pass where the skill acts; it does not pass the original forced-activation gameplay gates"}
    if {"distinct_from_controller", "novel_vs_library"} & failed:
        return {"kind": "no_added_capability", "basis": "it mostly repeats the controller's action or an accepted skill: failed " + ", ".join(sorted(failed))}
    if "sample_size" in failed:
        return {"kind": "inconclusive", "basis": "too few compared states to judge (failed " + ", ".join(sorted(failed)) + ")"}
    if {"net_benefit", "score_advantage", "no_catastrophic_downside", "no_short_term_trap"} & failed:
        return {"kind": "locally_effective_globally_harmful", "basis": "meets its own objective but the counterfactual outcome is not better than the controller: failed " + ", ".join(sorted(failed))}
    if "beats_random_reference" in failed:
        return {"kind": "no_added_capability", "basis": "not better than a random action sequence of the same length"}
    return {"kind": "inconclusive", "basis": "failed " + ", ".join(sorted(failed))}
