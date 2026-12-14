"""Matched-state offline counterfactual screening & zero-shot full-game test for Capability 3 candidates.

Tests human-reference prototypes (`diagnostics/cap3_prototypes.py`, explicitly `origin="human_reference"`) and a
handcrafted planner upper-bound (`origin="instrument"`, never a capability) directly against the current strongest
2-capability hybrid PPO agent (`runs/bcft_exp001_safe_looping_h60_600k_200k_s1`), keeping BOTH existing capabilities
(`exp_001` and `safe_looping_h60`) active during state collection AND continuation after every candidate intervention.

Fresh disjoint seeds:
  9951 (fresh games for matched-state collection)
  9952 (curriculum later-level / close-call starts reached by the 2-cap hybrid agent)
  9953 (zero-shot full-game roll-in sanity check)
Disjoint from eval seeds (10000/20000/30000), PGD seeds (9711/9811/9911/9921..9925), and reserved/confirmatory seeds
(9471/9472/9571/9572/9931/9932).

Usage:
    python -m diagnostics.screen_cap3 screen   --out runs/cap3_screen/s9951
    python -m diagnostics.screen_cap3 fullgame --arms m2_d1_escape_commit12,m3_safe_endgame_commit12,m5_d1_unified_commit12 --out runs/cap3_screen/fullgame_9953.json
"""
import argparse
import copy
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from diagnostics.cap3_prototypes import (
    PlanExecutor,
    _danger_and_pellet,
    build_prototype_suite,
)
from skillforge import curriculum, rewards, snapshots as snaps
from skillforge.envs import make_env, raw_observation
from skillforge.evaluate import isolated_rng, load_model, run_config
from skillforge.planner import Planner
from skillforge.predictive.simulator import SimContext, Simulator
from skillforge.skills.api import build_state
from skillforge.skills.hybrid_env import find_hybrid

DEFAULT_RUN = "runs/bcft_exp001_safe_looping_h60_600k_200k_s1"
TINY = 1e-9
GAMMA = 0.99
PLANNER_D1_H60 = {"aggregation": "fixed", "depth": 1, "hold": 6, "horizon": 60, "replan": "events"}

SAFE_SPEEDRUN_W = {"score": 0.0, "pellet": 10.0, "level_clear": 1000.0, "step": -0.5, "life_loss": -250.0}
PROFILE_COMBINED_W = {
    "pellet": 10.0, "level_clear": 1000.0, "step": -0.5, "life_loss": -50.0,
    "pellet_progress": 0.3, "stagnation": -1.0, "repetition": -0.5,
    "danger_margin": 10.0, "escape_routes": 10.0, "region_clear": 15.0,
    "isolation": 10.0, "pill_timing": 15.0,
}


def log(*args):
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def all_terms_cfg(cfg):
    c = copy.deepcopy(cfg)
    c.pop("curriculum", None)
    w = dict(c["reward"]["weights"])
    for t in rewards.OPTIONAL_TERMS:
        if float(w.get(t, 0.0)) == 0.0:
            w[t] = TINY
    c["reward"]["weights"] = w
    return c


def curriculum_env_cfg(cfg, seed, stage_weights):
    c = all_terms_cfg(cfg)
    base = {
        "enabled": True, "probability": 1.0, "seed": int(seed), "pool_games": 32,
        "interval": 20, "start_noops": 60, "max_level": 4,
        "weight_early": 0.0, "weight_mid": 0.0, "weight_late": 0.0, "weight_later": 0.0,
    }
    base.update(stage_weights)
    c["curriculum"] = curriculum.resolve(base)
    return c


def policy_select(model, obs, env, deterministic=True):
    mask = env.action_masks()
    a, _ = model.predict(obs, deterministic=deterministic, action_masks=mask)
    return int(a)


def _skill_state(env, sim, info):
    pe = env.unwrapped
    ctx = SimContext(sim, live=pe)
    return build_state(raw_observation(env), int(info["ticks"]), "stationary", timers=pe.timers(), sim=ctx)


def _linear_return(disc_terms, weights):
    return float(sum(float(weights.get(k, 0.0)) * float(v) for k, v in disc_terms.items()))


def _step_stats_update(terms_disc, info, gamma_pow):
    rt = info.get("reward_terms") or {}
    for k, v in rt.items():
        terms_disc[k] = terms_disc.get(k, 0.0) + gamma_pow * float(v)


def _eaten_ghosts(pe, prev_eaten):
    cur = int(pe.timers()[6])
    diff = max(cur - prev_eaten, 0)
    return cur, diff


def rollout_branch(env, model, snap, arm, horizon, sim, planner=None, deterministic=True):
    """Run one matched counterfactual branch of length `horizon` from `snap`.

    Returns dict of gameplay outcomes + discounted rewards + intervention telemetry.
    The 2-capability hybrid policy (with BOTH `exp_001` and `safe_looping_h60` active) always plays after
    the candidate finishes its execution.
    """
    obs, info = snaps.restore(env, snap)
    pe = env.unwrapped
    lives0, level0 = int(info["lives"]), int(info["level"])
    cur_lives, cur_level = lives0, level0
    dots_prev = int(info["dots_eaten"])
    ghosts_prev = int(pe.timers()[6])

    pellets = 0
    ghosts = 0
    lives_lost = 0
    levels_cleared = 0
    first_death_step = -1
    since_pellet = 0
    stagnant_steps = 0
    terms_disc = {}
    inter_steps = 0
    inter_reason = None
    first_action = None
    sim_steps_used = 0
    decide_ms = 0.0
    t = 0
    done = False

    def _do_step(action):
        nonlocal obs, info, cur_lives, cur_level, dots_prev, ghosts_prev
        nonlocal pellets, ghosts, lives_lost, levels_cleared, first_death_step
        nonlocal since_pellet, stagnant_steps, t, done
        gp = GAMMA ** t
        obs, _, terminated, truncated, info = env.step(int(action))
        done = bool(terminated or truncated)
        _step_stats_update(terms_disc, info, gp)
        lv = int(info["lives"])
        lvl = int(info["level"])
        dots = int(info["dots_eaten"])
        ate = 0
        if lvl > cur_level:
            ate = max(244 - dots_prev, 0) + dots + 244 * (lvl - cur_level - 1)
            levels_cleared += (lvl - cur_level)
            cur_level = lvl
            since_pellet = 0
        else:
            ate = max(dots - dots_prev, 0)
            since_pellet = 0 if ate > 0 else since_pellet + 1
        pellets += ate
        dots_prev = dots
        if since_pellet >= 30:
            stagnant_steps += 1
        ghosts_prev, gd = _eaten_ghosts(pe, ghosts_prev)
        ghosts += gd
        life_lost_now = lv < cur_lives
        if life_lost_now:
            lives_lost += (cur_lives - lv)
            if first_death_step < 0:
                first_death_step = t
            cur_lives = lv
            since_pellet = 0
        t += 1
        return life_lost_now, (lvl > cur_level), done

    # ---- Phase 1: Candidate intervention ----
    if arm is not None:
        fam = arm["family"]
        if fam in ("existing_api", "existing_api_option"):
            sk = arm["skill"]
            max_k = 1 if arm["exec"] == "k1" else 12
            for _ in range(max_k):
                if t >= horizon or done:
                    break
                t0 = time.perf_counter()
                s0 = sim.stats["sim_steps"]
                res = sk.run(_skill_state(env, sim, info), 20000)
                if inter_steps == 0:
                    decide_ms = (time.perf_counter() - t0) * 1000.0
                    sim_steps_used = sim.stats["sim_steps"] - s0
                if not res.usable or res.action is None or res.masked:
                    inter_reason = "capability_none" if res.action is None else ("masked" if res.masked else "error")
                    break
                a = int(res.action)
                if first_action is None:
                    first_action = a
                prev_lvl = cur_level
                ll, _, d_now = _do_step(a)
                inter_steps += 1
                if ll or cur_level != prev_lvl or d_now:
                    inter_reason = "life_lost" if ll else ("level_clear" if cur_level != prev_lvl else "episode_end")
                    break
            else:
                inter_reason = "max_steps"

        elif fam in ("committed_plan", "mismatch_control"):
            raw0 = raw_observation(env)
            t0 = time.perf_counter()
            plan, sim_steps_used = arm["proto"].decide(sim, snap.native, raw0, mask_mode="stationary")
            decide_ms = (time.perf_counter() - t0) * 1000.0
            if plan is None:
                return {"usable": False, "decide_ms": decide_ms, "sim_steps": sim_steps_used}
            first_action = int(plan.first_action)
            ex = PlanExecutor(plan, raw0["tiles"], mask_mode="stationary")
            while t < horizon and not done:
                a = ex.next_action(raw_observation(env), pe)
                if a is None:
                    inter_reason = "plan_done"
                    break
                prev_lvl = cur_level
                ll, _, d_now = _do_step(a)
                inter_steps += 1
                if ll or cur_level != prev_lvl or d_now:
                    inter_reason = "life_lost" if ll else ("level_clear" if cur_level != prev_lvl else "episode_end")
                    break

        elif fam == "instrument":
            planner.plan, planner.left, planner.prev, planner.pos = None, 0, None, 0
            s0 = planner.stats["sim_steps"]
            for step_i in range(12):
                if t >= horizon or done:
                    break
                t0 = time.perf_counter()
                a = int(planner.decide())
                if step_i == 0:
                    decide_ms = (time.perf_counter() - t0) * 1000.0
                    sim_steps_used = planner.stats["sim_steps"] - s0
                mask = env.action_masks()[:5]
                if not mask[a]:
                    a = int(np.flatnonzero(mask)[0])
                if first_action is None:
                    first_action = a
                prev_lvl = cur_level
                ll, _, d_now = _do_step(a)
                inter_steps += 1
                if ll or cur_level != prev_lvl or d_now:
                    inter_reason = "life_lost" if ll else ("level_clear" if cur_level != prev_lvl else "episode_end")
                    break
            else:
                inter_reason = "max_steps"

        if inter_steps == 0:
            return {"usable": False, "decide_ms": decide_ms, "sim_steps": sim_steps_used}

    # ---- Phase 2: 2-capability hybrid policy continuation ----
    while t < horizon and not done:
        a = policy_select(model, obs, env, deterministic=deterministic)
        _do_step(a)

    return {
        "usable": True,
        "first_action": first_action,
        "inter_steps": inter_steps,
        "inter_reason": inter_reason,
        "decide_ms": round(decide_ms, 3),
        "sim_steps": int(sim_steps_used),
        "steps_run": t,
        "death_40": int(0 <= first_death_step < 40),
        "death_h": int(first_death_step >= 0),
        "time_to_death": int(first_death_step if first_death_step >= 0 else horizon),
        "lives_lost": int(lives_lost),
        "levels_cleared": int(levels_cleared),
        "pellets": int(pellets),
        "ghosts": int(ghosts),
        "stagnant_steps": int(stagnant_steps),
        "safe_speedrun": round(_linear_return(terms_disc, SAFE_SPEEDRUN_W), 3),
        "profile_combined": round(_linear_return(terms_disc, PROFILE_COMBINED_W), 3),
    }


def collect_states(model, cfg, seed_fresh, seed_curr, n_fresh_games, n_curr_episodes):
    """Collect diverse states actually reached by the 2-capability hybrid agent across fresh games + later/danger starts."""
    states = []
    gid = 0

    # 1. Fresh games (mix of deterministic & stochastic rollouts so we get rich distinct L1-L4 trajectories)
    env_fresh = make_env(all_terms_cfg(cfg), noop_max=30)
    hyb = find_hybrid(env_fresh)
    try:
        for i in range(n_fresh_games):
            det = (i % 2 == 0)
            gseed = int(seed_fresh) * 1000 + i
            with isolated_rng(gseed):
                obs, info = env_fresh.reset(seed=gseed)
                since, cur_lvl, cur_lives, dots_prev = 0, int(info["level"]), int(info["lives"]), int(info["dots_eaten"])
                step = 0
                while step < 5000:
                    raw = raw_observation(env_fresh)
                    res = hyb._resolution
                    st = _danger_and_pellet(raw)
                    # Sample periodically, and more densely in danger/endgame/stagnant/later-level moments
                    in_danger = st["danger_distance"] <= 8
                    in_endgame = st["pellets_left"] <= 50 or st["d_pellet"] >= 7 or since >= 30
                    take = (
                        (in_danger and step % 12 == 0)
                        or (in_endgame and step % 18 == 0)
                        or (cur_lvl >= 1 and step % 25 == 0)
                        or (step % 45 == 0)
                    )
                    pol_a = policy_select(model, obs, env_fresh, deterministic=det)
                    pol_prim = int(pol_a) if pol_a < 5 else int(res.results[pol_a - 5].action)
                    if take:
                        snap = snaps.capture(env_fresh)
                        stratum = "danger" if in_danger else ("endgame_stag" if in_endgame else "other")
                        states.append({
                            "id": len(states), "game": f"fresh_{gid}", "source": "fresh_det" if det else "fresh_sto",
                            "step": step, "stratum": stratum,
                            "level": cur_lvl + 1, "lives": cur_lives, "since_pellet": since,
                            **st,
                            "cap5_avail": bool(res.mask[5]),
                            "cap6_avail": bool(res.mask[6]),
                            "cap5_action": None if not res.mask[5] else int(res.results[0].action),
                            "cap6_action": None if not res.mask[6] else int(res.results[1].action),
                            "policy_action": int(pol_a), "policy_primitive": pol_prim,
                            "snap": snap,
                        })
                    obs, _, terminated, truncated, info = env_fresh.step(pol_a)
                    step += 1
                    lvl, lv, dots = int(info["level"]), int(info["lives"]), int(info["dots_eaten"])
                    if lvl > cur_lvl:
                        cur_lvl, dots_prev, since = lvl, dots, 0
                    else:
                        since = 0 if dots > dots_prev else since + 1
                        dots_prev = dots
                    if lv < cur_lives:
                        cur_lives, since = lv, 0
                    if terminated or truncated:
                        break
                gid += 1
    finally:
        env_fresh.close()

    # 2. Curriculum starts (close_calls + later_levels) where the 2-cap hybrid policy plays 2..10 steps first
    for tag, sw in (("close_calls", {"weight_danger": 1.0}), ("later_levels", {"weight_later": 1.0})):
        cseed = int(seed_curr) + (100 if tag == "later_levels" else 0)
        env_c = make_env(curriculum_env_cfg(cfg, cseed, sw), curriculum=True)
        hyb_c = find_hybrid(env_c)
        rng = np.random.default_rng(cseed)
        try:
            for i in range(n_curr_episodes):
                obs, info = env_c.reset(seed=cseed * 100 + i)
                warmup = int(rng.integers(2, 11))
                alive = True
                for _ in range(warmup):
                    pol_a = policy_select(model, obs, env_c, deterministic=True)
                    obs, _, term, trunc, info = env_c.step(pol_a)
                    if term or trunc:
                        alive = False
                        break
                if not alive:
                    continue
                raw = raw_observation(env_c)
                res = hyb_c._resolution
                st = _danger_and_pellet(raw)
                pol_a = policy_select(model, obs, env_c, deterministic=True)
                pol_prim = int(pol_a) if pol_a < 5 else int(res.results[pol_a - 5].action)
                in_danger = st["danger_distance"] <= 8
                in_endgame = st["pellets_left"] <= 50 or st["d_pellet"] >= 7
                stratum = "danger" if in_danger else ("endgame_stag" if in_endgame else "other")
                states.append({
                    "id": len(states), "game": f"{tag}_{gid}", "source": tag,
                    "step": warmup, "stratum": stratum,
                    "level": int(info["level"]) + 1, "lives": int(info["lives"]), "since_pellet": 0,
                    **st,
                    "cap5_avail": bool(res.mask[5]),
                    "cap6_avail": bool(res.mask[6]),
                    "cap5_action": None if not res.mask[5] else int(res.results[0].action),
                    "cap6_action": None if not res.mask[6] else int(res.results[1].action),
                    "policy_action": int(pol_a), "policy_primitive": pol_prim,
                    "snap": snaps.capture(env_c),
                })
                gid += 1
        finally:
            env_c.close()

    return states


def select_panel(states, n_danger, n_endgame, n_other, seed):
    """Balanced, game-diverse stratified selection."""
    rng = np.random.default_rng(seed)
    picked = []
    for stratum, target in (("danger", n_danger), ("endgame_stag", n_endgame), ("other", n_other)):
        pool = [s for s in states if s["stratum"] == stratum]
        # Prefer spreading across distinct games first
        by_game = {}
        for s in pool:
            by_game.setdefault(s["game"], []).append(s)
        games = list(by_game.keys())
        rng.shuffle(games)
        for g in games:
            rng.shuffle(by_game[g])
        chosen = []
        round_idx = 0
        while len(chosen) < min(target, len(pool)):
            added = False
            for g in games:
                if round_idx < len(by_game[g]) and len(chosen) < target:
                    chosen.append(by_game[g][round_idx])
                    added = True
            if not added:
                break
            round_idx += 1
        picked.extend(chosen)
    return picked


def cluster_bootstrap_ci(deltas, games, n_boot=1000, seed=12345):
    """Game-clustered bootstrap mean and 95% CI."""
    if not deltas:
        return {"n": 0, "games": 0, "mean": None, "lo": None, "hi": None}
    by_g = {}
    for d, g in zip(deltas, games):
        by_g.setdefault(g, []).append(float(d))
    g_keys = list(by_g.keys())
    arr = np.array(deltas, dtype=np.float64)
    mean = float(arr.mean())
    if len(g_keys) < 2:
        return {"n": len(deltas), "games": len(g_keys), "mean": round(mean, 4), "lo": round(mean, 4), "hi": round(mean, 4)}
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=np.float64)
    g_vals = [by_g[g] for g in g_keys]
    ng = len(g_vals)
    for b in range(n_boot):
        idx = rng.integers(0, ng, size=ng)
        sample = [v for i in idx for v in g_vals[i]]
        means[b] = float(np.mean(sample))
    return {
        "n": len(deltas), "games": ng,
        "mean": round(mean, 4),
        "lo": round(float(np.percentile(means, 2.5)), 4),
        "hi": round(float(np.percentile(means, 97.5)), 4),
    }


def summarize_screen(picked, baseline_by_id, cand_by_label, arms):
    """Aggregate matched deltas overall and per slice (danger, danger_with_pill, endgame_stag, later_level, other)."""
    slices = {
        "all": lambda s: True,
        "danger": lambda s: s["stratum"] == "danger",
        "danger_pill": lambda s: s["stratum"] == "danger" and s["pills_left"] > 0 and s["frightened"] == 0,
        "endgame_stag": lambda s: s["stratum"] == "endgame_stag",
        "later_level": lambda s: s["level"] >= 2,
        "other": lambda s: s["stratum"] == "other",
    }
    metrics = ("death_40", "death_h", "lives_lost", "levels_cleared", "pellets", "ghosts", "stagnant_steps", "safe_speedrun", "profile_combined")
    out = {"panel_counts": {k: sum(1 for s in picked if fn(s)) for k, fn in slices.items()}, "candidates": {}}
    for arm in arms:
        lab = arm["label"]
        res_map = cand_by_label[lab]
        entry = {"family": arm["family"], "origin": arm["origin"], "exec": arm["exec"], "slices": {}}
        for sl_name, pred in slices.items():
            sl_states = [s for s in picked if pred(s)]
            if not sl_states:
                continue
            usable_states = [s for s in sl_states if res_map[s["id"]].get("usable")]
            n_tot = len(sl_states)
            n_use = len(usable_states)
            dec_ms = [res_map[s["id"]].get("decide_ms", 0.0) for s in sl_states]
            sim_st = [res_map[s["id"]].get("sim_steps", 0) for s in sl_states]
            rec = {
                "n_slice": n_tot,
                "n_usable": n_use,
                "usable_rate": round(n_use / max(n_tot, 1), 3),
                "mean_decide_ms_all": round(float(np.mean(dec_ms)), 3),
                "mean_sim_steps_all": round(float(np.mean(sim_st)), 1),
            }
            if n_use > 0:
                games = [s["game"] for s in usable_states]
                rec["pct_cap5_unavail"] = round(sum(not s["cap5_avail"] for s in usable_states) / n_use, 3)
                rec["pct_both_unavail"] = round(sum((not s["cap5_avail"]) and (not s["cap6_avail"]) for s in usable_states) / n_use, 3)
                rec["pct_diff_policy"] = round(sum(res_map[s["id"]]["first_action"] != s["policy_primitive"] for s in usable_states) / n_use, 3)
                rec["mean_inter_steps"] = round(float(np.mean([res_map[s["id"]]["inter_steps"] for s in usable_states])), 2)
                rec["base_death_40"] = round(float(np.mean([baseline_by_id[s["id"]]["death_40"] for s in usable_states])), 3)
                rec["base_death_h"] = round(float(np.mean([baseline_by_id[s["id"]]["death_h"] for s in usable_states])), 3)
                rec["base_levels"] = round(float(np.mean([baseline_by_id[s["id"]]["levels_cleared"] for s in usable_states])), 3)
                rec["deltas"] = {}
                for m in metrics:
                    ds = [res_map[s["id"]][m] - baseline_by_id[s["id"]][m] for s in usable_states]
                    rec["deltas"][m] = cluster_bootstrap_ci(ds, games)
                # Overall slice-weighted impact (= usable_rate * mean_delta, i.e. per-state expected gain across the whole slice)
                rec["slice_expected"] = {
                    m: round(rec["usable_rate"] * rec["deltas"][m]["mean"], 4) for m in ("death_40", "death_h", "lives_lost", "levels_cleared", "pellets", "stagnant_steps")
                }
            entry["slices"][sl_name] = rec
        out["candidates"][lab] = entry
    return out


def print_summary_table(summary):
    print("\nPanel counts:", summary["panel_counts"])
    for sl in ("all", "danger", "danger_pill", "endgame_stag", "later_level", "other"):
        print(f"\n=== SLICE: {sl} (n={summary['panel_counts'].get(sl, 0)}) ===")
        hdr = f"{'Candidate':28s} {'use':>5s} {'c5=0':>5s} {'diff':>5s} {'int':>4s} {'ms':>5s} | {'dD40':>7s} {'dDh':>7s} {'dLL':>7s} {'dLvl':>7s} {'dPel':>7s} {'dStag':>7s} | {'dSafeSR':>8s}"
        print(hdr)
        print("-" * len(hdr))
        for lab, info in summary["candidates"].items():
            r = info["slices"].get(sl)
            if not r or r["n_usable"] == 0:
                print(f"{lab:28s} {0.0:5.2f}     -     -    - {r['mean_decide_ms_all'] if r else 0:5.2f} |")
                continue
            d = r["deltas"]
            print(
                f"{lab:28s} {r['usable_rate']:5.2f} {r['pct_cap5_unavail']:5.2f} {r['pct_diff_policy']:5.2f} "
                f"{r['mean_inter_steps']:4.1f} {r['mean_decide_ms_all']:5.2f} | "
                f"{d['death_40']['mean']:+7.3f} {d['death_h']['mean']:+7.3f} {d['lives_lost']['mean']:+7.3f} "
                f"{d['levels_cleared']['mean']:+7.3f} {d['pellets']['mean']:+7.2f} {d['stagnant_steps']['mean']:+7.1f} | "
                f"{d['safe_speedrun']['mean']:+8.1f}"
            )


def cmd_screen(args):
    t0 = time.time()
    os.makedirs(args.out, exist_ok=True)
    cfg = run_config(args.run)
    model = load_model(args.run)
    arms = build_prototype_suite()
    if args.arms:
        want = set(args.arms.split(","))
        arms = [a for a in arms if a["label"] in want]

    log(f"Collecting states from {args.run} (fresh_seed={args.seed_fresh}, curr_seed={args.seed_curr})...")
    all_states = collect_states(model, cfg, args.seed_fresh, args.seed_curr, args.fresh_games, args.curr_episodes)
    picked = select_panel(all_states, args.n_danger, args.n_endgame, args.n_other, seed=args.seed_fresh)
    log(f"Collected {len(all_states)} raw states -> selected {len(picked)} stratified states in {time.time() - t0:.1f}s")

    # One wrapped hybrid env (matching fresh stack) for matched counterfactual rollouts.
    # Note: curriculum states also have NoopStart/CurriculumStart difference -> restore matches wrapper stack!
    # So we keep one env per source wrapper type (fresh vs curriculum).
    env_fresh = make_env(all_terms_cfg(cfg), noop_max=30)
    env_curr = make_env(curriculum_env_cfg(cfg, args.seed_curr, {"weight_danger": 1.0}), curriculum=True)
    sim = Simulator(mask_mode="stationary")
    planner_fresh = Planner(env_fresh.unwrapped, PLANNER_D1_H60)
    planner_curr = Planner(env_curr.unwrapped, PLANNER_D1_H60)

    baseline_by_id = {}
    cand_by_label = {a["label"]: {} for a in arms}
    try:
        for idx, s in enumerate(picked):
            is_fresh = s["source"].startswith("fresh")
            env = env_fresh if is_fresh else env_curr
            planner = planner_fresh if is_fresh else planner_curr
            baseline_by_id[s["id"]] = rollout_branch(env, model, s["snap"], None, args.horizon, sim, deterministic=True)
            for arm in arms:
                cand_by_label[arm["label"]][s["id"]] = rollout_branch(
                    env, model, s["snap"], arm, args.horizon, sim, planner=planner, deterministic=True
                )
            if (idx + 1) % 15 == 0 or (idx + 1) == len(picked):
                log(f"  Evaluated {idx + 1}/{len(picked)} matched states ({time.time() - t0:.1f}s)")
    finally:
        planner_fresh.close(); planner_curr.close(); sim.close(); env_fresh.close(); env_curr.close()

    summary = summarize_screen(picked, baseline_by_id, cand_by_label, arms)
    summary["meta"] = {
        "run": args.run,
        "seed_fresh": args.seed_fresh,
        "seed_curr": args.seed_curr,
        "horizon": args.horizon,
        "wall_seconds": round(time.time() - t0, 1),
        "n_states_picked": len(picked),
    }
    out_path = os.path.join(args.out, "summary.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    print_summary_table(summary)
    log(f"Saved summary to {out_path} in {time.time() - t0:.1f}s")


def cmd_fullgame(args):
    """Zero-shot full-game roll-in sanity check on fresh seed 9953: 2-cap hybrid agent alone vs +candidate3."""
    t0 = time.time()
    cfg = run_config(args.run)
    model = load_model(args.run)
    arms_all = {a["label"]: a for a in build_prototype_suite()}
    arm_labels = [x.strip() for x in args.arms.split(",") if x.strip()]
    selected = [None] + [arms_all[x] for x in arm_labels]

    results = {}
    env = make_env(all_terms_cfg(cfg), noop_max=30)
    pe = env.unwrapped
    sim = Simulator(mask_mode="stationary")
    planner = Planner(pe, PLANNER_D1_H60)
    try:
        for arm in selected:
            label = "baseline_2cap" if arm is None else f"2cap+{arm['label']}"
            games_out = []
            t_arm = time.perf_counter()
            for mode_name, det, n_g, seed_base in (("det", True, args.games, args.seed), ("sto", False, args.games, args.seed + 500)):
                if n_g <= 0:
                    continue
                with isolated_rng(seed_base):
                    for gi in range(n_g):
                        obs, info = env.reset(seed=seed_base + gi)
                        planner.plan, planner.left, planner.prev, planner.pos = None, 0, None, 0
                        cur_lives, cur_level, dots_prev = int(info["lives"]), int(info["level"]), int(info["dots_eaten"])
                        since, stag_steps, total_steps, cap3_steps, cap3_starts = 0, 0, 0, 0, 0
                        first_death = None
                        active_exec = None
                        done = False
                        while not done and total_steps < 12000:
                            action = None
                            if arm is not None:
                                if active_exec is not None:
                                    action = active_exec.next_action(raw_observation(env), pe)
                                    if action is None:
                                        active_exec = None
                                if action is None:
                                    fam = arm["family"]
                                    if fam in ("committed_plan", "mismatch_control"):
                                        raw_now = raw_observation(env)
                                        plan, _ = arm["proto"].decide(sim, pe.save_state(), raw_now, mask_mode="stationary")
                                        if plan is not None:
                                            active_exec = PlanExecutor(plan, raw_now["tiles"], mask_mode="stationary")
                                            action = active_exec.next_action(raw_now, pe)
                                            if action is not None:
                                                cap3_starts += 1
                                    elif fam in ("existing_api", "existing_api_option"):
                                        res = arm["skill"].run(_skill_state(env, sim, info), 20000)
                                        if res.usable and res.action is not None and not res.masked:
                                            action = int(res.action)
                                            cap3_starts += 1
                                    elif fam == "instrument":
                                        a_p = int(planner.decide())
                                        m = env.action_masks()[:5]
                                        action = a_p if m[a_p] else int(np.flatnonzero(m)[0])
                                        cap3_starts += 1
                            if action is not None:
                                cap3_steps += 1
                            else:
                                action = policy_select(model, obs, env, deterministic=det)
                            obs, _, term, trunc, info = env.step(action)
                            done = bool(term or trunc)
                            total_steps += 1
                            lv, lvl, dots = int(info["lives"]), int(info["level"]), int(info["dots_eaten"])
                            if lvl > cur_level:
                                cur_level, dots_prev, since, active_exec = lvl, dots, 0, None
                            else:
                                since = 0 if dots > dots_prev else since + 1
                                dots_prev = dots
                            if since >= 50:
                                stag_steps += 1
                            if lv < cur_lives:
                                if first_death is None:
                                    first_death = total_steps
                                cur_lives, since, active_exec = lv, 0, None
                        games_out.append({
                            "mode": mode_name, "game": gi, "levels_cleared": int(info["level"]),
                            "score": int(info["score"]), "steps": total_steps,
                            "first_death": first_death if first_death is not None else total_steps,
                            "stagnant_frac": round(stag_steps / max(total_steps, 1), 4),
                            "cap3_step_share": round(cap3_steps / max(total_steps, 1), 4),
                            "cap3_starts": cap3_starts,
                        })
            elapsed = time.perf_counter() - t_arm
            agg = {}
            for m in ("det", "sto"):
                sub = [g for g in games_out if g["mode"] == m]
                if not sub:
                    continue
                agg[m] = {
                    "n": len(sub),
                    "levels_mean": round(float(np.mean([g["levels_cleared"] for g in sub])), 2),
                    "levels_max": int(max(g["levels_cleared"] for g in sub)),
                    "L1": round(float(np.mean([g["levels_cleared"] >= 1 for g in sub])), 2),
                    "L2": round(float(np.mean([g["levels_cleared"] >= 2 for g in sub])), 2),
                    "L3": round(float(np.mean([g["levels_cleared"] >= 3 for g in sub])), 2),
                    "L4": round(float(np.mean([g["levels_cleared"] >= 4 for g in sub])), 2),
                    "L5": round(float(np.mean([g["levels_cleared"] >= 5 for g in sub])), 2),
                    "score_mean": round(float(np.mean([g["score"] for g in sub])), 1),
                    "first_death_mean": round(float(np.mean([g["first_death"] for g in sub])), 1),
                    "stagnant_frac": round(float(np.mean([g["stagnant_frac"] for g in sub])), 3),
                    "cap3_step_share": round(float(np.mean([g["cap3_step_share"] for g in sub])), 3),
                }
            results[label] = {"origin": "baseline" if arm is None else arm["origin"], "wall_s": round(elapsed, 1), "summary": agg, "games": games_out}
            log(f"{label:32s} | DET lvl={agg.get('det', {}).get('levels_mean')} (L3={agg.get('det', {}).get('L3')} L4={agg.get('det', {}).get('L4')}) stag={agg.get('det', {}).get('stagnant_frac')} | STO lvl={agg.get('sto', {}).get('levels_mean')} (L3={agg.get('sto', {}).get('L3')} L4={agg.get('sto', {}).get('L4')}) ({elapsed:.1f}s)")
    finally:
        planner.close(); sim.close(); env.close()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"run": args.run, "seed": args.seed, "games_per_mode": args.games, "results": results}, f, indent=1)
    log(f"Saved full-game check to {args.out} in {time.time() - t0:.1f}s")


def main():
    p = argparse.ArgumentParser(description="Offline matched-state screening for Capability 3 prototypes.")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("screen")
    s.add_argument("--run", default=DEFAULT_RUN)
    s.add_argument("--out", default="runs/cap3_screen/s9951")
    s.add_argument("--arms", default=None, help="Optional comma-separated subset of arm labels")
    s.add_argument("--seed-fresh", type=int, default=9951)
    s.add_argument("--seed-curr", type=int, default=9952)
    s.add_argument("--fresh-games", type=int, default=8)
    s.add_argument("--curr-episodes", type=int, default=20)
    s.add_argument("--n-danger", type=int, default=36)
    s.add_argument("--n-endgame", type=int, default=36)
    s.add_argument("--n-other", type=int, default=18)
    s.add_argument("--horizon", type=int, default=180)
    s.set_defaults(func=cmd_screen)

    fg = sub.add_parser("fullgame")
    fg.add_argument("--run", default=DEFAULT_RUN)
    fg.add_argument("--arms", required=True, help="Comma-separated prototype labels to test zero-shot with 2-cap agent")
    fg.add_argument("--seed", type=int, default=9953)
    fg.add_argument("--games", type=int, default=6)
    fg.add_argument("--out", default="runs/cap3_screen/fullgame_9953.json")
    fg.set_defaults(func=cmd_fullgame)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
