"""PPO-relative acceptance protocol, version 1 (acceptance.mode = "ppo_relative"). An independent research baseline next to the global and
specialist protocols, which stay unchanged.

Question: from the states a frozen learned policy actually reaches, does letting a skill act for a short run of steps leave that policy better
off than letting the policy act, after which the policy plays on? This is the situation of a hybrid agent (a learned policy that sometimes
selects a skill), not of a skill replacing a handcrafted controller.

Design (all fixed before any confirmatory run; thresholds are the same numbers as specialist protocol v1, deliberately not tuned on PPO data):
  * References: one or more pinned checkpoints (reference.py). The FIRST is primary; the others are secondary. Provenance (model, config and
    training hashes) is written into every report. A pinned `sha256` that no longer matches stops the evaluation.
  * Pools: branch points from games the reference plays itself (seeded no-op starts, deterministic argmax), one development pool per reference,
    and `confirm_seeds` confirmatory pools per reference. The confirmatory seeds must be fresh (never inspected, never used by another candidate:
    ledger.py) and no state occurs in two pools.
  * Branch: skill acts for `commit` steps while applicable (the policy acts when it is not), then the policy plays on to `horizon`, versus the policy
    alone from the identical replayed state. Comparison also against a seeded random legal action sequence of the same length.
  * Statistics: paired per-state outcomes, one-sided bootstrap bounds that resample whole games (stats.py, specialist.summarize).

Requirements per pool (prefix dev_pcf: for the development pools, heldout_pcf:<k>: for confirmatory pool k):
  Primary reference: the specialist requirement set (replay_integrity, sample_size, net_benefit, score_advantage, no_catastrophic_downside,
  no_short_term_trap, beats_random_reference, distinct_from_controller [= from the policy's own action]), with the thresholds of
  acceptance.ppo_relative.
  Every secondary reference: no_harm_<name>: the net benefit is at least secondary_min_net_benefit and the extra-death upper bound at most
  secondary_max_death_increase_ub (a skill must not help one checkpoint at the expense of another).
Replication is built in: EVERY confirmatory pool must pass every requirement."""
from skillforge.discovery import selective as sel
from skillforge.discovery import specialist
from skillforge.discovery.scenarios import StateFacts
from skillforge.skills.api import build_state

PROTOCOL_VERSION = "1"            # evaluation.ppo_relative.outcome = "objective": better/worse by game score and the objective's own progress
PROTOCOL_VERSION_REWARD = "2"     # outcome = "reward": better/worse by what the reference's reward values (survival, then pellets); score and ghosts do not count
PROGRESS = {m: v[0] for m, v in sel.OBJECTIVE_PROGRESS.items()}
NO_SCORE_BAND = 1e12              # a score band this wide makes every score difference "no difference" (selective.classify)


PROTOCOL_VERSION_INTEGRITY = "3"  # protocol 2 plus at least one evaluation-integrity option (start_random_steps, pellet_accounting, outside_branches); see EVALUATION_INTEGRITY.md


def integrity_options(cfg_ppo):
    """The evaluation-integrity options that differ from protocols 1 and 2 (empty = a frozen v1/v2 protocol)."""
    from skillforge.discovery.config import ADDITIVE_PPO_DEFAULTS
    return {k: cfg_ppo.get(k, d) for k, d in ADDITIVE_PPO_DEFAULTS.items() if cfg_ppo.get(k, d) != d}


PROTOCOL_VERSION_OPTION = "4"     # execution = "option": the skill runs as an option of at most `commit` steps (skillforge.skills.options), see branches()


def is_option(cfg_ppo):
    return cfg_ppo.get("execution", "commit") == "option"


def branches(runner, p, skill, c, cfg_ppo, ref_cache):
    """The skill branch and its references at point p for one commit length c. Original window (execution = commit): the skill acts while applicable for
    c steps and the random reference acts for c steps. Option execution: the skill runs as an option of at most c steps, and the random reference acts for
    exactly as many steps as the option actually ran (matched duration), so the comparison isolates what the capability chose, not how long it acted."""
    policy = _cached(ref_cache, ("policy", p["index"]), lambda: runner.play(p))
    if not is_option(cfg_ppo):
        return {"skill": runner.play(p, skill, commit=c),
                "refs": {"policy": policy, "random_legal": _cached(ref_cache, ("random", c, p["index"]), lambda: runner.play(p, mode="random_legal", commit=c))}}
    sk = runner.play(p, skill, commit=c, execution="option")
    tau = max(int(sk["option"]["steps"]), 1)
    return {"skill": sk, "refs": {"policy": policy, "random_legal": _cached(ref_cache, ("random", tau, p["index"]),
                                                                              lambda: runner.play(p, mode="random_legal", commit=tau))}}


def version(cfg_ppo):
    if is_option(cfg_ppo):
        return PROTOCOL_VERSION_OPTION
    if integrity_options(cfg_ppo):
        return PROTOCOL_VERSION_INTEGRITY
    return PROTOCOL_VERSION_REWARD if cfg_ppo.get("outcome") == "reward" else PROTOCOL_VERSION


def progress_key(cfg_ppo, objective):
    return "pellets_eaten" if cfg_ppo.get("outcome") == "reward" else PROGRESS[objective["metric"]]


def spec_view(cfg_ppo, primary="policy"):
    """The settings specialist.summarize needs, from evaluation.ppo_relative."""
    s = dict(cfg_ppo)
    s["references"] = ["policy", "random_legal"]
    s["primary_reference"] = primary
    if cfg_ppo.get("outcome") == "reward":
        s["neutral_score_band"] = NO_SCORE_BAND
    return s


def acceptance_view(acc):
    """acceptance.ppo_relative under the key names specialist.requirements reads."""
    p = acc["ppo_relative"]
    return {"spec_" + k: v for k, v in p.items() if k in (
        "min_branched", "min_episodes", "min_net_benefit", "min_net_benefit_lb", "min_score_advantage_lb", "min_pellet_advantage_lb", "max_death_increase_ub",
        "max_skill_only_death_rate", "horizon_tolerance", "min_net_benefit_vs_random", "min_distinct_rate")}


def _probe(runner, skill, p, mask_mode):
    """The skill state at branch point p. A predictive capability gets the simulator view of the point's native snapshot, as in hybrid training;
    a reactive skill's state is built exactly as before."""
    sim = runner.sim_context(p) if getattr(skill, "kind", "reactive") == "predictive" else None
    return build_state(p["raw"], p["ticks"], mask_mode, timers=p["timers"], sim=sim)


def _cached(cache, key, make):
    if key not in cache:
        cache[key] = make()
    return cache[key]


def _outside(skill, objective, runner, points, facts_cache, ref_cache, cfg_ppo, mask_mode, spec, key):
    """Deployment check. A hybrid policy may select a skill in ANY state where it returns an action, not only in the declared situation the branches start from.
    Always reported: over the pool states outside the declared situation, how many the skill is usable in and how many of those differ from the policy's own action.
    With evaluation.ppo_relative.outside_branches = N > 0 the first N such states are also branched (same commits, same references) and summarised like the gate."""
    stats = {"states": 0, "usable": 0, "differs": 0}
    chosen = []
    for p in points:
        f = facts_cache.setdefault(p["index"], StateFacts(p["raw"]))
        if f.situation(objective["situation"]):
            continue
        stats["states"] += 1
        r = skill.run(_probe(runner, skill, p, mask_mode), runner.step_budget)
        if not r.usable:
            continue
        stats["usable"] += 1
        if r.action != p["policy_action"]:
            stats["differs"] += 1
            chosen.append((p, r.action))
    stats["usable_rate"] = (stats["usable"] / stats["states"]) if stats["states"] else None
    stats["differs_rate"] = (stats["differs"] / stats["states"]) if stats["states"] else None
    n = int(cfg_ppo.get("outside_branches", 0) or 0)
    if n and chosen:
        rows = []
        step = max(len(chosen) // n, 1)                       # evenly spaced over the pool (not the first n, which would all come from the first game)
        for p, action in chosen[::step][:n]:
            by_commit = {c: branches(runner, p, skill, c, cfg_ppo, ref_cache) for c in spec["commits"]}
            rows.append({"kind": "branched", "point": p["index"], "episode": p["episode"], "action": action, "controller_action": p["policy_action"], "by_commit": by_commit,
                         "context": {"danger_bucket": "outside", "fright_bucket": specialist.fright_bucket(p["timers"]), "description": ""}})
        stats["summary"] = specialist.summarize(rows, objective, key, spec)
    return stats


def evaluate_pool(skill, objective, runner, points, facts_cache, ref_cache, cfg_ppo, mask_mode, collect_examples=False):
    """Paired branches for one candidate on one pool of one reference. ref_cache holds the reference branches (independent of the candidate)."""
    spec = spec_view(cfg_ppo)
    key = progress_key(cfg_ppo, objective)
    commits = list(spec["commits"])
    rows = []
    for p in points:
        f = facts_cache.setdefault(p["index"], StateFacts(p["raw"]))
        if not f.situation(objective["situation"]):
            continue
        if sum(1 for r in rows if r["kind"] == "branched") >= spec["max_branches"]:
            break
        r = skill.run(_probe(runner, skill, p, mask_mode), runner.step_budget)
        if not r.usable:
            rows.append({"kind": "not_available", "point": p["index"]})
            continue
        if r.action == p["policy_action"]:
            rows.append({"kind": "same_action", "point": p["index"]})
            continue
        danger = f.dist("danger")[f.player]
        danger = None if danger < 0 else danger
        by_commit = {c: branches(runner, p, skill, c, cfg_ppo, ref_cache) for c in commits}
        rows.append({"kind": "branched", "point": p["index"], "episode": p["episode"], "action": r.action, "controller_action": p["policy_action"], "by_commit": by_commit,
                     "context": {"danger_bucket": sel._bucket(danger), "fright_bucket": specialist.fright_bucket(p["timers"]), "description": f.describe()}})
    summary = specialist.summarize(rows, objective, key, spec)
    summary["outside"] = _outside(skill, objective, runner, points, facts_cache, ref_cache, cfg_ppo, mask_mode, spec, key)
    examples = []
    if collect_examples:
        gc, last = spec["gate_commit"], max(spec["checkpoints"])
        for label in ("harm", "benefit"):
            for r in [x for x in rows if x["kind"] == "branched" and sel.classify(x["by_commit"][gc]["skill"]["checkpoints"][last],
                                                                                 x["by_commit"][gc]["refs"]["policy"]["checkpoints"][last], key,
                                                                                 spec["neutral_score_band"], spec["neutral_pellet_band"]) == label][:sel.MAX_EXAMPLES]:
                sk, ref = r["by_commit"][gc]["skill"]["checkpoints"][last], r["by_commit"][gc]["refs"]["policy"]["checkpoints"][last]
                examples.append({"outcome": label, "point": r["point"], "situation": r["context"]["description"], "skill_action": r["action"],
                                 "controller_action": r["controller_action"], "skill_died": sk["died"], "controller_died": ref["died"],
                                 "score_delta": sk["score"] - ref["score"], "progress_delta": sel._progress(sk, key) - sel._progress(ref, key)})
    return summary, examples


def requirements(summaries, cfg_ppo, acc, prefix):
    """Requirements for one pool index. `summaries`: [(reference name, summary)] in configured order (first = primary)."""
    view, a = acceptance_view(acc), acc["ppo_relative"]
    reqs = list(specialist.requirements(summaries[0][1], spec_view(cfg_ppo), view, prefix))
    if cfg_ppo.get("outcome") == "reward":
        # protocol v2: the speedrun reward ignores game score, so the score requirement is replaced by the pellet requirement (10 reward points per pellet)
        s0 = summaries[0][1]
        c = (s0["cells"].get(str(s0["gate"]["commit"]), {}).get("policy", {})).get(str(s0["gate"]["checkpoint"]))
        pc = (c or {}).get("pellet_delta_ci") or {"mean": None, "lo": None}
        ok = pc["lo"] is not None and pc["lo"] >= a["min_pellet_advantage_lb"]
        reqs = [r for r in reqs if not r["name"].endswith("score_advantage")]
        reqs.insert(4, specialist._req(prefix + "pellet_advantage", ok, {"mean": pc["mean"], "lower_bound": pc["lo"]}, a["min_pellet_advantage_lb"],
                                       "mean pellets eaten more than the reference policy from the same state (lower bound); the speedrun reward is 10 per pellet", ">="))
    floor = cfg_ppo.get("outside_min_net_benefit_lb")
    if floor is not None:                       # protocol 3: the skill must not harm the policy where it applies outside the declared situation
        s0 = summaries[0][1]
        out = (s0.get("outside") or {}).get("summary")
        c = ((out or {}).get("cells", {}).get(str(s0["gate"]["commit"]), {}).get("policy", {})).get(str(s0["gate"]["checkpoint"]))
        lb = c["net_benefit"]["lo"] if c else None
        ok = c is None or (lb is not None and lb >= floor)             # no branched state outside the situation: nothing to harm
        reqs.append(specialist._req(prefix + "no_harm_outside_situation", ok, {"lower_bound": lb, "outside_states_branched": (out or {}).get("branched", 0)}, floor,
                                    "net benefit (lower bound) over states OUTSIDE the declared situation where the skill is usable and differs from the policy "
                                    "(a hybrid policy can select the skill there)", ">="))
    for name, s in summaries[1:]:
        gc, last = str(s["gate"]["commit"]), str(s["gate"]["checkpoint"])
        c = (s["cells"].get(gc, {}).get("policy", {})).get(last)
        net, ub = (c["net_benefit"]["mean"], c["death_delta"]["hi"]) if c else (None, None)
        ok = c is not None and net is not None and ub is not None and net >= a["secondary_min_net_benefit"] and ub <= a["secondary_max_death_increase_ub"]
        reqs.append(specialist._req(f"{prefix}no_harm_{name}", ok, {"net_benefit": net, "extra_death_upper_bound": ub},
                                    {"net_benefit": a["secondary_min_net_benefit"], "extra_death_upper_bound": a["secondary_max_death_increase_ub"]},
                                    f"against the secondary reference {name!r}: the skill must not leave it worse off", ">="))
    return reqs
