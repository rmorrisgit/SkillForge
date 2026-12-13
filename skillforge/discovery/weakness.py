"""Trajectory evidence: where does a frozen learned policy actually fail, and which alternative decisions help afterwards?

build_evidence() plays matched games (the same seeded no-op starts) with every configured reference policy and with the pathfinding controller,
and from the primary reference's own states measures what a controller takeover for a short run changes in the policy's later play. The result is
one JSON file (python -m skillforge.discovery evidence) that feeds three things and nothing else:
  * the curriculum agent: per-policy gameplay statistics, matched controller outcomes, a situation table, and a ranked, scheduled list of objectives;
  * the programmer agent: a few contrastive examples taken from matched states (render_examples). They are measurements, not strategies;
  * the person reading it: death circumstances, dangerous-action frequency, pellet and ghost-eating efficiency.
Evidence never changes an acceptance requirement and is never an input to the evaluator.

Ranking (deterministic, documented, heuristic): for an objective pair (metric, situation) from the fixed menu,
    score = exposure(situation) * (relevance(metric) * outcome_gap(metric) + headroom(situation))
  exposure      the larger of the share of the primary reference's sampled states in the situation and the share of its deaths that happened in it
  relevance     whether the outcome the metric stands for matters for the reference's own reward: survival (danger) and pellets always; ghost eating and
                power pellets only when the reward gives points (the speedrun preset gives none, so chasing ghosts earns no gap there)
  outcome_gap   how far the reference is behind the controller on the outcome the metric stands for, in 0..1:
                  danger_distance_gain  1 - controller deaths / reference deaths (per 1000 steps)
                  pellet_distance_gain  1 - reference pellets / controller pellets (per 1000 steps)
                  frightened_distance_gain  1 - reference ghosts eaten / controller ghosts eaten
                  power_pellet_distance_gain  1 - reference power pellets / controller power pellets
  headroom      in the situation, the fall in the reference's death rate under a controller takeover plus its net benefit (both floored at 0)
The schedule divides by 1 + earlier attempts of the same pair and drops pairs that already have an accepted skill, so a pair that keeps failing
sinks and the next one is tried (discovery.objective_policy = "evidence", discovery.explore_top_k)."""
import statistics

import numpy as np

from skillforge.discovery import evaluator as E
from skillforge.discovery import reference as ref_mod
from skillforge.discovery import selective as sel
from skillforge.discovery.scenarios import StateFacts
from skillforge.discovery.schemas import COMPATIBLE, SITUATIONS
from skillforge.discovery.stats import ci_dict
from skillforge.skills.maze import blocked_bytes, graph_for

SCHEMA = 1


SPEEDRUN_WEIGHTS = {"pellet": 10.0, "level_clear": 1000.0, "step": -0.5}      # the speedrun reward preset (configs/default.toml), for a return that needs no training run


def analyse(name, games, graph):
    """Gameplay statistics, dangerous-action frequency and death circumstances of one policy over `games` (play_game results). Speedrun measures:
    first-level completion, pellets still on the map when the game ended, steps to clear the first level, and the speedrun reward preset's return."""
    steps = sum(len(g["trace"]) for g in games)
    per_k = lambda x: 1000 * x / max(steps, 1)
    pills = ghosts_eaten = pellets = near = n_steps = reversals = agree = 0
    deaths, safety = [], {"skill": [0, 0], "controller": [0, 0]}
    first_death, completed, left_at_end, clear_steps, returns = [], 0, [], [], []
    opp = {1: 2, 2: 1, 3: 4, 4: 3}
    for i, g in enumerate(games):
        tr = g["trace"]
        seg = [r[:9] for r in tr]
        prev, died_first = None, None
        for j, r in enumerate(tr):
            lives, level, score, pac, gh, _, a, base, pel, pil = r
            if prev is not None:
                pills += max(prev[9] - pil, 0)
                if prev[1] == level:
                    pellets += max(prev[8] - pel, 0)
                ghosts_eaten += sum(1 for x, y in zip(prev[4], gh) if x[3] == 3 and y[3] == 4)
                reversals += opp.get(prev[6]) == a
                if died_first is None and lives < prev[0]:
                    died_first = j
            pt, ghs = E._tiles_of(pac, gh)
            d = E._danger_distance(graph, pt, ghs)
            n_steps += 1
            near += d is not None and d <= 3
            agree += a == base
            prev = r
        first_death.append(died_first if died_first is not None else len(tr))
        cleared = next((k for k, r in enumerate(tr) if r[1] >= 1), None)
        completed += cleared is not None
        if cleared is not None:
            clear_steps.append(cleared)
        else:
            left_at_end.append(tr[-1][8] if tr else 244)
        eaten = sum(max(tr[k - 1][8] - tr[k][8], 0) for k in range(1, len(tr)) if tr[k][1] == tr[k - 1][1]) + 244 * (tr[-1][1] if tr else 0)
        returns.append(SPEEDRUN_WEIGHTS["pellet"] * eaten + SPEEDRUN_WEIGHTS["level_clear"] * (tr[-1][1] if tr else 0) + SPEEDRUN_WEIGHTS["step"] * len(tr))
        E._action_safety(graph, seg, safety)
        ctx = E._death_contexts(graph, seg, i, {"terminated": g["terminated"], "noop_start": g["noop_start"]}, 8)
        for d in ctx:
            j = d["step"]
            win = tr[max(0, j - 7):j + 1]
            d["pills_left"] = tr[j][9]
            d["distance_trail"] = [E._danger_distance(graph, *E._tiles_of(w[3], w[4])) for w in win]
            d["policy_actions"], d["controller_actions"] = [w[6] for w in win], [w[7] for w in win]
        deaths += ctx
    nd = max(len(deaths), 1)
    has = lambda f: sum(1 for d in deaths if f(d)) / nd
    unsafe = safety["controller"]
    return {
        "policy": name, "games": len(games), "steps_per_game": steps / max(len(games), 1), "first_death_step_median": statistics.median(first_death),
        "deaths_per_1000_steps": per_k(len(deaths)), "pellets_per_1000_steps": per_k(pellets), "power_pellets_per_1000_steps": per_k(pills),
        "ghosts_eaten_per_1000_steps": per_k(ghosts_eaten), "share_steps_dangerous_ghost_within_3": near / max(n_steps, 1),
        "share_actions_onto_controller_danger_tile": unsafe[0] / max(unsafe[1], 1), "reversal_rate": reversals / max(n_steps, 1),
        "agreement_with_controller": agree / max(n_steps, 1),
        "level_completion_rate": completed / max(len(games), 1), "pellets_left_at_end_median": statistics.median(left_at_end) if left_at_end else 0,
        "clear_steps_median": statistics.median(clear_steps) if clear_steps else None, "speedrun_return_per_game": float(np.mean(returns)) if returns else 0.0,
        "_deaths": deaths,
        "death_contexts": {"deaths": len(deaths), "share_with_frightened_ghost_present": has(lambda d: d["frightened_ghosts"] > 0),
                           "share_with_power_pellet_still_on_the_map": has(lambda d: d.get("pills_left", 0) > 0),
                           "share_where_action_differs_from_controller": has(lambda d: d["action_differs"]),
                           "share_dangerous_ghost_within_2_manhattan": has(lambda d: d["dangerous_within_2_manhattan"] > 0),
                           "median_pellets_left": statistics.median([d["pellets_left"] for d in deaths] or [None])},
    }


def _outcome(branch, last):
    c = branch["checkpoints"][last]
    return {"died": bool(c["died"]), "score": c["score"], "pellets": c["pellets_eaten"], "ghosts_eaten": c["ghosts_eaten"]}


def pick_failures(deaths, n=12):
    """A deterministic, evenly spread subset of the primary policy's deaths (by game and step), the failure trajectories shown to the programmer."""
    deaths = sorted(deaths, key=lambda d: (d["episode"], d["step"]))
    idx = sorted({int(round(i * (len(deaths) - 1) / max(n - 1, 1))) for i in range(min(n, len(deaths)))}) if deaths else []
    keys = ("episode", "step", "level", "pellets_left", "pills_left", "danger_distance", "distance_trail", "policy_actions", "controller_actions", "ghost_modes",
            "frightened_ghosts", "dangerous_within_2_manhattan", "action_differs")
    return [{k: deaths[i][k] for k in keys} for i in idx]


def takeover_evidence(runner, spec, seed, n_points):
    """From the reference's own states: does a controller takeover for `gate_commit` steps leave the reference better off? By situation."""
    last, commit = max(spec["checkpoints"]), spec["gate_commit"]
    points = runner.collect_points(seed, spec["pool_states"])
    order = np.random.default_rng(seed + 1).permutation(len(points))

    def branch(p):
        f = StateFacts(p["raw"])
        ref = runner.play(p)
        take = runner.play(p, mode="controller", commit=commit) if p["policy_action"] != p["controller_action"] else ref
        return {"p": p, "facts": f, "ref": ref, "take": take, "sits": [s for s in SITUATIONS if f.situation(s)]}

    rows, considered = [], 0
    for i in order:
        if considered >= n_points:
            break
        considered += 1
        rows.append(branch(points[i]))
    table = _situation_table(rows, spec, last)
    level_rows = None
    if runner.hybrid is not None:
        # Hybrid references: the pooled tables above stay an unbiased sample of the reference's states; deeper levels are rare in it, so each level seen is topped
        # up to `level_points` branched states (reference spec key, default 0) that feed ONLY the per-level tables.
        want, used = int(runner.ref_spec.get("level_points", 0) or 0), {id(r["p"]) for r in rows}
        level_rows = list(rows)
        for lv in sorted({p["level"] for p in points}):
            have = sum(1 for r in rows if r["p"]["level"] == lv)
            for i in order:
                if have >= want:
                    break
                if points[i]["level"] == lv and id(points[i]) not in used:
                    level_rows.append(branch(points[i]))
                    used.add(id(points[i]))
                    have += 1
    ex = []
    for r in rows:
        if r["p"]["policy_action"] == r["p"]["controller_action"]:
            continue
        a, b = _outcome(r["ref"], last), _outcome(r["take"], last)
        kind = "helped" if (a["died"] and not b["died"]) else "hurt" if (b["died"] and not a["died"]) else None
        if kind:
            fr = [int(v) for v in r["p"]["timers"][:4] if v > 0]
            ex.append({"kind": kind, "situation": r["facts"].describe(), "frightened_ticks_left": max(fr) if fr else 0,
                       "policy_action": r["p"]["policy_action"], "controller_action": r["p"]["controller_action"], "policy": a, "controller_takeover": b})
            if runner.hybrid is not None:
                ex[-1].update(policy_selected=r["p"]["policy_selected"], policy_capability=r["p"]["policy_capability"], level=r["p"]["level"])
    ex.sort(key=lambda e: (e["kind"], e["situation"]))
    out = {"considered": considered, "commit": commit, "horizon": last, "situations": table, "examples": ex}
    if level_rows is not None:
        out["by_level"] = takeover_by_level(level_rows, spec, last)
        out["masked_intervention_substitutions"] = runner.masked_substitutions
    return out


def _stats(rs, total, spec, last):
    g = [r["p"]["episode"] for r in rs]
    lab = {"benefit": 1.0, "neutral": 0.0, "harm": -1.0}
    net = [lab[sel.classify(r["take"]["checkpoints"][last], r["ref"]["checkpoints"][last], "pellets_eaten", spec["neutral_score_band"], spec["neutral_pellet_band"])]
           for r in rs]
    dd = [float(r["take"]["checkpoints"][last]["died"]) - float(r["ref"]["checkpoints"][last]["died"]) for r in rs]
    return {"states": len(rs), "games": len(set(g)), "share_of_states": len(rs) / max(total, 1),
            "policy_death_rate": float(np.mean([r["ref"]["checkpoints"][last]["died"] for r in rs])),
            "takeover_net_benefit": ci_dict(net, spec["ci_seed"], 500, spec["confidence"], clusters=g),
            "takeover_death_delta": ci_dict(dd, spec["ci_seed"], 500, spec["confidence"], clusters=g)}


def _situation_table(rows, spec, last):
    """Per declared situation: states, games, the reference death rate and what the controller takeover changed (clustered CIs)."""
    return {s: _stats([r for r in rows if s in r["sits"]], len(rows), spec, last) for s in SITUATIONS if any(s in r["sits"] for r in rows)}


def takeover_by_level(rows, spec, last):
    """Hybrid evidence: the takeover benefit separately per game level (key = game level number, 1 = the first level; level_index is the engine's 0-based value).
    Each level has its own overall row (all its states) and its per-situation table."""
    out = {}
    for lv in sorted({r["p"]["level"] for r in rows}):
        rs = [r for r in rows if r["p"]["level"] == lv]
        out[str(lv + 1)] = {"game_level": lv + 1, "level_index": lv, "states": len(rs), "games": len({r["p"]["episode"] for r in rs}),
                            "policy_selected_capability_share": float(np.mean([r["p"]["policy_capability"] for r in rs])),
                            "branched_states": sum(1 for r in rs if r["p"]["policy_action"] != r["p"]["controller_action"]),
                            "overall": _stats(rs, len(rs), spec, last), "situations": _situation_table(rs, spec, last)}
    return out


def level_profile(games, deaths):
    """Hybrid evidence: per game level, the play statistics of one policy over `games` (play_game results) and its deaths (analyse death contexts):
    steps, deaths, deaths per 1000 steps, agreement with the controller, and for a hybrid policy how often it selected a capability."""
    acc = {}
    for i, g in enumerate(games):
        sel_ = g.get("selected")
        for j, r in enumerate(g["trace"]):
            a = acc.setdefault(r[1], {"steps": 0, "games": set(), "agree": 0, "capability_selections": 0, "capability_agree": 0})
            a["steps"] += 1
            a["games"].add(i)
            a["agree"] += r[6] == r[7]
            if sel_ is not None and sel_[j] >= 5:
                a["capability_selections"] += 1
                a["capability_agree"] += r[6] == r[7]
    out = {}
    for lv, a in sorted(acc.items()):
        ds = [d for d in deaths if d["level"] == lv]
        out[str(lv + 1)] = {"game_level": lv + 1, "level_index": lv, "games_reaching": len(a["games"]), "steps": a["steps"], "deaths": len(ds),
                            "deaths_per_1000_steps": 1000 * len(ds) / max(a["steps"], 1), "agreement_with_controller": a["agree"] / max(a["steps"], 1),
                            "capability_selection_share": a["capability_selections"] / max(a["steps"], 1),
                            "capability_agreement_with_controller": a["capability_agree"] / a["capability_selections"] if a["capability_selections"] else None,
                            "death_contexts": {"deaths": len(ds), "share_with_frightened_ghost_present": sum(d["frightened_ghosts"] > 0 for d in ds) / max(len(ds), 1),
                                               "share_where_action_differs_from_controller": sum(d["action_differs"] for d in ds) / max(len(ds), 1)},
                            "failures": pick_failures(ds, 6)}
    return out


def death_shares(deaths):
    """Share of the policy's deaths that happened in each declared situation (from the death contexts)."""
    n = max(len(deaths), 1)
    near = sum(1 for d in deaths if d["danger_distance"] is not None and d["danger_distance"] <= 6)
    return {"any": 1.0, "danger_near": near / n, "frightened_present": sum(1 for d in deaths if d["frightened_ghosts"] > 0) / n,
            "power_pellet_present": sum(1 for d in deaths if d.get("pills_left", 0) > 0) / n}


def rank_objectives(evidence, attempts=(), accepted=(), top_k=None):
    """Scheduled objective list from an evidence file (see the module docstring): [{situation, metric, score, adjusted, attempts, why}]."""
    pol = evidence["policies"][evidence["primary"]]
    ctl = evidence["policies"]["controller"]
    gap = {"danger_distance_gain": 1 - ctl["deaths_per_1000_steps"] / pol["deaths_per_1000_steps"] if pol["deaths_per_1000_steps"] else 0.0,
           "pellet_distance_gain": 1 - pol["pellets_per_1000_steps"] / ctl["pellets_per_1000_steps"] if ctl["pellets_per_1000_steps"] else 0.0,
           "frightened_distance_gain": 1 - pol["ghosts_eaten_per_1000_steps"] / ctl["ghosts_eaten_per_1000_steps"] if ctl["ghosts_eaten_per_1000_steps"] else 0.0,
           "power_pellet_distance_gain": 1 - pol["power_pellets_per_1000_steps"] / ctl["power_pellets_per_1000_steps"] if ctl["power_pellets_per_1000_steps"] else 0.0}
    gap = {k: max(0.0, v) for k, v in gap.items()}
    w = evidence.get("reward_weights") or {}
    scoring = w.get("score", 1.0) > 0                                    # old evidence files have no weights: treat the reward as score-based
    relevance = {"danger_distance_gain": 1.0, "pellet_distance_gain": 1.0, "frightened_distance_gain": 1.0 if scoring else 0.0,
                 "power_pellet_distance_gain": 1.0 if scoring else 0.0}
    tried = {}
    for a in attempts:
        tried[a.get("signature")] = tried.get(a.get("signature"), 0) + 1
    out = []
    for metric, sits in COMPATIBLE.items():
        for s in sits:
            row = evidence["situations"].get(s)
            if not row or f"{s}/{metric}" in set(accepted):
                continue
            head = max(0.0, -(row["takeover_death_delta"]["mean"] or 0.0)) + max(0.0, row["takeover_net_benefit"]["mean"] or 0.0)
            exposure = max(row["share_of_states"], row.get("share_of_deaths", 0.0))
            score = exposure * (relevance[metric] * gap[metric] + head)
            n = tried.get(f"{s}/{metric}", 0)
            out.append({"situation": s, "metric": metric, "score": round(score, 4), "adjusted": round(score / (1 + n), 4), "attempts": n,
                        "why": f"the reference is {gap[metric]:.0%} behind the controller on this outcome"
                               + ("" if relevance[metric] else " (which its reward does not value)")
                               + f"; this situation holds {row['share_of_states']:.0%} of its states and {row.get('share_of_deaths', 0):.0%} of its deaths "
                               f"(death rate {row['policy_death_rate']:.0%} within {evidence['takeover']['horizon']} steps); a controller takeover changes deaths by "
                               f"{row['takeover_death_delta']['mean']:+.2f} and the net benefit by {row['takeover_net_benefit']['mean']:+.2f}"})
    out.sort(key=lambda r: (-r["adjusted"], r["situation"], r["metric"]))
    return out[:top_k] if top_k else out


def build_evidence(cfg, games=40, seed=9400, takeover_points=300, log=print):
    """Play matched games and takeover branches; returns the evidence dict (JSON-ready). Uses evaluation.ppo_relative of `cfg`."""
    spec = cfg["evaluation"]["ppo_relative"]
    refs = spec["references"]
    provs = ref_mod.describe_all(refs)
    out = {"schema": SCHEMA, "references": provs, "primary": refs[0]["name"], "games": games, "seed": seed, "policies": {},
           "note": "measurements from matched games; no acceptance requirement uses this file"}
    runners = [ref_mod.ReferenceRunner(r, spec, cfg["evaluation"]["step_budget"], cfg["evaluation"]["mask_mode"]) for r in refs]
    try:
        for r in runners:
            rng = np.random.default_rng(seed)                       # identical no-op starts for every policy
            gs = [r.play_game(lambda obs, raw, pe, r=r: r.act(obs, raw), rng) for _ in range(games)]
            graph = graph_for(blocked_bytes(raw_tiles(r)))
            out["policies"][r.name] = analyse(r.name, gs, graph)
            deaths = out["policies"][r.name].pop("_deaths")
            if r.hybrid is not None:                                # hybrid evidence only: per game level, and what the policy selected
                out.setdefault("by_level", {}).setdefault("policies", {})[r.name] = level_profile(gs, deaths)
                out.setdefault("hybrid", {})[r.name] = {"identity": r.prov["hybrid"], "model_sha256": r.prov["model_sha256"],
                                                          "capability_selection_share": sum(x >= 5 for g in gs for x in g["selected"]) / max(sum(len(g["selected"]) for g in gs), 1),
                                                          "note": "the trace records the primitive action the engine executed; `selected` holds the policy's own action index (5+ = capability)"}
            if r is runners[0]:
                out["failures"] = pick_failures(deaths)
                out["death_shares"] = death_shares(deaths)
                out["reward_weights"] = r.cfg["reward"]["weights"]
            log(f"{r.name}: {out['policies'][r.name]['deaths_per_1000_steps']:.2f} deaths per 1000 steps over {games} games")
        primary = runners[0]
        rng = np.random.default_rng(seed)
        gs = [primary.play_game(lambda obs, raw, pe: pe.baseline_action(), rng) for _ in range(games)]
        out["policies"]["controller"] = analyse("controller", gs, graph_for(blocked_bytes(raw_tiles(primary))))
        cdeaths = out["policies"]["controller"].pop("_deaths")
        if primary.hybrid is not None:
            out["by_level"]["policies"]["controller"] = level_profile(gs, cdeaths)
        log(f"controller: {out['policies']['controller']['deaths_per_1000_steps']:.2f} deaths per 1000 steps")
        t = takeover_evidence(primary, spec, seed + 7, takeover_points)
        out["situations"], out["takeover"], out["examples"] = t["situations"], {k: t[k] for k in ("considered", "commit", "horizon")}, t["examples"]
        if primary.hybrid is not None:
            out["by_level"]["takeover"] = t["by_level"]
            out["by_level"]["note"] = ("keyed by game level number (1 = first level; level_index is the engine's 0-based value). Pooled tables are unchanged; per-level takeover "
                                       "tables may add up to the reference's `level_points` extra branched states per level. Failure circumstances and intervention benefits are separate per level.")
            out["hybrid"][primary.name]["masked_intervention_substitutions"] = t["masked_intervention_substitutions"]
        for s, row in out["situations"].items():
            row["share_of_deaths"] = out["death_shares"].get(s, 0.0)
    finally:
        for r in runners:
            r.close()
    out["objective_candidates"] = rank_objectives(out)
    return out


def raw_tiles(runner):
    from skillforge.envs import raw_observation
    runner.env.reset()
    return raw_observation(runner.env)["tiles"]


# ---------------------------------------------------------------------------------------------------------------- prompts
ACTION_WORD = {0: "keep going", 1: "up", 2: "down", 3: "left", 4: "right"}


def compact(evidence, allowed=None):
    """What the curriculum agent reads: small, numeric, with the matched controller outcomes. `allowed` = the scheduled pairs."""
    keep = ("steps_per_game", "first_death_step_median", "deaths_per_1000_steps", "pellets_per_1000_steps", "ghosts_eaten_per_1000_steps",
            "power_pellets_per_1000_steps", "share_actions_onto_controller_danger_tile", "agreement_with_controller", "level_completion_rate",
            "pellets_left_at_end_median", "clear_steps_median", "speedrun_return_per_game")
    r3 = lambda v: round(v, 3) if isinstance(v, float) else v
    out = {"how_to_read": "Matched games (same starts) of the learned reference policy and the pathfinding controller, and what a short controller takeover "
                          "changes for the reference. The research goal is to complete the first level (all 244 pellets) quickly: completion needs survival "
                          "(three lives) and pellet collection; clear_steps_median is the steps to clear the level among games that cleared it. Objectives should address measured weaknesses of the REFERENCE policy; a metric is only a way to measure that "
                          "a skill does what it says.",
           "policies": {n: {k: r3(p[k]) for k in keep if k in p} for n, p in evidence["policies"].items()},         # older evidence files lack the speedrun fields
           "reference_death_circumstances": {k: r3(v) for k, v in evidence["policies"][evidence["primary"]]["death_contexts"].items()},
           "controller_death_circumstances": {k: r3(v) for k, v in evidence["policies"]["controller"]["death_contexts"].items()},
           "situations": {s: {"share_of_states": r3(v["share_of_states"]), "share_of_reference_deaths": r3(v.get("share_of_deaths", 0.0)),
                              "reference_death_rate": r3(v["policy_death_rate"]),
                              "takeover_death_change": r3(v["takeover_death_delta"]["mean"]), "takeover_net_benefit": r3(v["takeover_net_benefit"]["mean"])}
                          for s, v in evidence["situations"].items()}}
    if allowed is not None:
        out["allowed_objectives_this_round"] = [{"situation": a["situation"], "metric": a["metric"], "why": a["why"], "earlier_attempts": a["attempts"]} for a in allowed]
    return out


def render_examples(evidence, k, rng):
    """k contrastive examples (half where a controller takeover helped the reference, half where it hurt), as short lines. A different seeded subset
    per proposal gives different proposals different evidence."""
    if k <= 0:
        return ""
    fails = evidence.get("failures") or []
    helped = [e for e in evidence.get("examples", []) if e["kind"] == "helped"]
    hurt = [e for e in evidence.get("examples", []) if e["kind"] == "hurt"]
    pick = lambda xs, n: [xs[i] for i in sorted(rng.choice(len(xs), size=min(n, len(xs)), replace=False))] if xs else []
    lines = []
    for e in pick(helped, (k + 1) // 2) + pick(hurt, k // 2):
        po, to = e["policy"], e["controller_takeover"]
        lines.append(f"- {e['situation']}; frightened ticks left {e['frightened_ticks_left']}; the learned policy chose {ACTION_WORD[e['policy_action']]}, the controller "
                     f"would choose {ACTION_WORD[e['controller_action']]}. Later play ({evidence['takeover']['horizon']} steps): policy {'lost a life' if po['died'] else 'survived'}, "
                     f"score {po['score']:+d}; with the controller's decisions for {evidence['takeover']['commit']} steps first: "
                     f"{'lost a life' if to['died'] else 'survived'}, score {to['score']:+d}. ({'the alternative decision helped' if e['kind'] == 'helped' else 'the alternative decision hurt'})")
    for f in [fails[i] for i in sorted(rng.choice(len(fails), size=min(2, len(fails)), replace=False))] if fails else []:
        trail = ",".join("-" if d is None else str(d) for d in f["distance_trail"])
        pol = " ".join(ACTION_WORD[a] for a in f["policy_actions"])
        ctl = " ".join(ACTION_WORD[a] for a in f["controller_actions"])
        lines.append(f"- FAILURE (a life lost, level {f['level']}, {f['pellets_left']} pellets still on the map, {f['pills_left']} power pellets left): maze distance to the nearest "
                     f"dangerous ghost over the last {len(f['distance_trail'])} steps: {trail}; the learned policy's actions: {pol}; the controller would have chosen: {ctl}.")
    return "\n".join(lines)
