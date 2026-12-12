"""PGD-3 trajectory comparison from IDENTICAL escape states: PPO alone, the planner (teacher/instrument), the controller, a held direction, and capability sources.

    python -m diagnostics.escape_trace run ARMS.json --out runs/pgd2/trace_9921 [--states 40] [--policy speedrun_ppo] [--k 20] [--steps 120]
    python -m diagnostics.escape_trace analyze runs/pgd2/trace_9921

ARMS.json entries: {"label", "path"} (a skill.py source; run as an option of at most k steps, ended by its own None / a mask / a lost life / a cleared level).
Built-in arms: ppo, planner (depth 2, horizon 64; in control for k steps), controller, hold (the planner's first action held while legal).
States: the escape stratum (primary situation close_call or danger_near) of the policy's own games, seed 9921 pools (the SCREENING seeds: trace evidence is
diagnostic and is not used to select anything that is screened or confirmed later). Every arm starts from the same snapshot and the policy plays on after the arm
(or for the whole trace when the arm is ppo).

Logged per step (steps 0..steps-1): tile, action, whether the arm was in control, maze distance to the nearest dangerous ghost, number of dangerous ghosts within 8,
`escape share` (the planner's own measure: share of tiles within 6 steps that Pac-Man reaches before every dangerous ghost), junction flag, distance to the nearest
pellet, cumulative pellets, lives. These are measurements of play, not planner internals; a capability could compute each of them from the observable state."""
import argparse
import hashlib
import json
import os
import time

import numpy as np

from diagnostics import planner_contrast as pc

SEEDS = {"fresh_game_base": 9921000, "curriculum_pool_seed": 9921, "random_option_seed": 99210}
SOURCES = [("fresh", 0.20, None), ("close_calls", 0.30, {"weight_danger": 1.0}), ("level1_late", 0.10, {"weight_late": 1.0}),
           ("later_levels", 0.40, {"weight_later": 1.0})]


def step_features(e, raw):
    from skillforge.rewards import nearest_pellet_distance
    D, pac, dang = e.planner._geo(raw)
    ds = sorted(int(D[pac, g]) for g in dang if D[pac, g] >= 0)
    near = nearest_pellet_distance(raw)
    return {"dd": ds[0] if ds else 99, "n8": sum(1 for d in ds if d <= 8), "esc": round(e.planner._escape(raw), 3), "junction": bool(e.planner._junction(raw)),
            "pel_d": -1 if near is None else int(near)}


def trace_branch(e, pol, snap, kind, k, steps, first=None, cap=None):
    from skillforge import snapshots as snaps
    from skillforge.masking import action_mask
    from skillforge.skills.api import player_tile
    from skillforge.skills.options import OptionExecution
    obs, info = snaps.restore(e.env, snap)
    planner = e.planner if kind == "planner" else None
    if planner is not None:
        planner.plan, planner.left, planner.prev, planner.pos = None, 0, None, 0
    option = OptionExecution(k, pc.GAMMA) if kind == "cap" else None
    active = kind != "ppo"
    lives_prev, level_prev = int(info["lives"]), int(info["level"])
    rows, died, pellets, ended = [], None, 0, None
    for t in range(steps):
        raw = e.raw()
        f = step_features(e, raw)
        a, by = None, False
        if active and t < k:
            mask = action_mask(raw, "stationary")
            if kind == "planner":
                a = planner.decide()
                a = a if mask[a] else None
            elif kind == "hold":
                a = first if mask[first] else None
            elif kind == "controller":
                a = int(e.pe.baseline_action())
            elif kind == "cap":
                a = option.decide(cap.run(e.skill_state(cap, info), 20000)) if option.active else None
            if a is None:
                active, ended = False, ended or (option.reason if option is not None else "none")
            else:
                by = True
        if a is None:
            a = pol.act(obs, raw)
        tile = player_tile(raw)
        obs, reward, term, trunc, info = e.env.step(int(a))
        lost = int(info["lives"]) < lives_prev
        cleared = int(info["level"]) > level_prev
        pellets += int(round(float(info["reward_terms"].get("pellet", 0) or 0)))
        if option is not None and by:
            option.record(reward, life_lost=lost, level_cleared=cleared, done=term or trunc)
            if not option.active:
                active, ended = False, ended or option.reason
        elif by and (lost or cleared):
            active, ended = False, ended or ("life_lost" if lost else "level_clear")
        lives_prev, level_prev = int(info["lives"]), int(info["level"])
        rows.append({"t": t, "tile": [int(tile[0]), int(tile[1])], "a": int(a), "ctl": bool(by), **f, "pellets": pellets, "lives": int(info["lives"])})
        if lost and died is None:
            died = t
        if term or trunc:
            break
    return {"died": died, "pellets": pellets, "ended": ended, "rows": rows}


def run(a):
    from skillforge import snapshots as snaps
    from skillforge.skills.runtime import compile_skill
    from skillforge.skills.api import DIR_TO_ACTION
    pc.FRESH_SEED0, pc.CURRICULUM_SEED, pc.RANDOM_SEED, pc.SOURCES = SEEDS["fresh_game_base"], SEEDS["curriculum_pool_seed"], SEEDS["random_option_seed"], SOURCES
    os.makedirs(a.out, exist_ok=True)
    if os.path.exists(os.path.join(a.out, "traces.jsonl")):
        raise SystemExit(f"{a.out} already holds traces")
    arms = json.load(open(a.arms))
    caps = []
    for r in arms:
        src = open(r["path"], encoding="utf-8").read()
        sk = compile_skill(src)
        caps.append({**r, "skill": sk, "sha256": hashlib.sha256(src.encode()).hexdigest()})
    pi, spec = next((i, s) for i, s in enumerate(pc.POLICIES) if s["name"] == a.policy)
    pol = pc.Policy(spec)
    envs = {src: pc.Env(pol.cfg, src, w) for src, _, w in SOURCES}
    fout = open(os.path.join(a.out, "traces.jsonl"), "w")
    json.dump({"arms": [{k: c[k] for k in ("label", "path", "sha256")} for c in caps], "policy": a.policy, "k": a.k, "steps": a.steps, "seeds": SEEDS,
               "data_role": "diagnostic traces on screening-seed states; not used for selection"}, open(os.path.join(a.out, "manifest.json"), "w"), indent=1)
    try:
        states = pc.collect_states(pol, envs, a.pool, SEEDS["fresh_game_base"] + 100000 * pi)
        n, t0 = 0, time.time()
        for sid, s in enumerate(states):
            if n >= a.states:
                break
            e = envs[s["source"]]
            snaps.restore(e.env, s["snap"])
            lab = pc.labels(e, s["raw"], s["info"])
            primary = pc.primary_situation({"situations": lab["situations"]})
            if primary not in ("close_call", "danger_near"):
                continue
            snaps.restore(e.env, s["snap"])
            pa = pc.fresh_query(e.planner)
            first_dec = e.planner.last_decision
            rec = {"state": sid, "source": s["source"], "primary": primary, "policy_action": s["policy_action"], "planner_action": int(pa), **lab,
                   "planner_first_choice": first_dec["chosen"] if first_dec else None,
                   "planner_scores": {c["label"]: c["score"] for c in (first_dec or {}).get("candidates", [])},
                   "planner_components": {c["label"]: c["components"] for c in (first_dec or {}).get("candidates", []) if c["label"] in ("controller", (first_dec or {}).get("chosen"))},
                   "arms": {}}
            rec["arms"]["ppo"] = trace_branch(e, pol, s["snap"], "ppo", 0, a.steps)
            rec["arms"]["planner"] = trace_branch(e, pol, s["snap"], "planner", a.k, a.steps)
            rec["arms"]["controller"] = trace_branch(e, pol, s["snap"], "controller", a.k, a.steps)
            rec["arms"]["hold"] = trace_branch(e, pol, s["snap"], "hold", a.k, a.steps, first=int(pa))
            for c in caps:
                snaps.restore(e.env, s["snap"])
                r = c["skill"].run(e.skill_state(c["skill"], s["info"]), 20000)
                if r.usable and r.action is not None and not r.masked:
                    rec["arms"][c["label"]] = trace_branch(e, pol, s["snap"], "cap", a.k, a.steps, cap=c["skill"])
            fout.write(json.dumps(rec) + "\n")
            fout.flush()
            n += 1
            if n % 10 == 0:
                pc.log(f"{n} escape states traced ({time.time() - t0:.0f}s)")
    finally:
        for e in envs.values():
            e.close()
    fout.close()


def analyze(a):
    recs = [json.loads(l) for l in open(os.path.join(a.dir, "traces.jsonl"))]
    labels = sorted({k for r in recs for k in r["arms"]}, key=lambda k: (k not in ("ppo", "planner", "controller", "hold"), k))
    out = {"states": len(recs), "arms": {}}
    H1 = 20
    for lab in labels:
        rows = [(r, r["arms"][lab]) for r in recs if lab in r["arms"]]
        if not rows:
            continue

        def at(tr, t, key):
            rr = tr["rows"]
            return rr[min(t, len(rr) - 1)][key] if rr else None
        died120 = np.mean([tr["died"] is not None for _, tr in rows])
        died40 = np.mean([tr["died"] is not None and tr["died"] < 40 for _, tr in rows])
        ctl = [[x for x in tr["rows"] if x["ctl"]] for _, tr in rows]
        away = [np.mean([b["dd"] > a_["dd"] for a_, b in zip(c[:-1], c[1:])]) if len(c) > 1 else np.nan for c in ctl]
        tiles20 = [len({tuple(x["tile"]) for x in tr["rows"][:H1]}) for _, tr in rows]
        out["arms"][lab] = {
            "n": len(rows), "died_within_steps": round(float(died120), 3), "died_within_40": round(float(died40), 3),
            "pellets_mean": round(float(np.mean([tr["pellets"] for _, tr in rows])), 2),
            "pellets_first20_mean": round(float(np.mean([at(tr, H1 - 1, "pellets") for _, tr in rows])), 2),
            "control_steps_mean": round(float(np.mean([len(c) for c in ctl])), 1),
            "share_steps_dd_increases_in_control": round(float(np.nanmean(away)), 3) if np.isfinite(away).any() else None,
            "min_dd_first20_mean": round(float(np.mean([min(x["dd"] for x in tr["rows"][:H1]) for _, tr in rows])), 2),
            "dd_at_20_mean": round(float(np.mean([at(tr, H1, "dd") for _, tr in rows])), 2),
            "esc_at_20_mean": round(float(np.mean([at(tr, H1, "esc") for _, tr in rows])), 3),
            "n8_at_20_mean": round(float(np.mean([at(tr, H1, "n8") for _, tr in rows])), 2),
            "pel_d_at_20_mean": round(float(np.mean([at(tr, H1, "pel_d") for _, tr in rows])), 2),
            "distinct_tiles_first20": round(float(np.mean(tiles20)), 1),
            "ended": {str(k): sum(1 for _, tr in rows if tr["ended"] == k) for k in {tr["ended"] for _, tr in rows}}}
    # strategic contrasts: states where the planner survives and the arm dies, and where it keeps pellets vs not
    contrasts = {}
    for lab in labels:
        if lab in ("ppo", "planner"):
            continue
        both = [(r, r["arms"]["planner"], r["arms"][lab]) for r in recs if lab in r["arms"]]
        contrasts[lab] = {"states": len(both),
                          "planner_survives_arm_dies": sum(1 for _, p, c in both if p["died"] is None and c["died"] is not None),
                          "arm_survives_planner_dies": sum(1 for _, p, c in both if p["died"] is not None and c["died"] is None),
                          "mean_pellets_planner_minus_arm_first120": round(float(np.mean([p["pellets"] - c["pellets"] for _, p, c in both])), 2),
                          "first_action_same_as_planner": round(float(np.mean([c["rows"][0]["a"] == p["rows"][0]["a"] for _, p, c in both])), 3)}
    out["contrasts_vs_planner"] = contrasts
    # planner first decisions: which kind of candidate and what the components say
    kinds = {}
    for r in recs:
        ch = r.get("planner_first_choice") or "none"
        kind = "controller" if ch == "controller" else "compound" if ">" in ch else "hold"
        kinds[kind] = kinds.get(kind, 0) + 1
    out["planner_first_choice_kinds"] = kinds
    out["planner_vs_policy_first_action_agree"] = round(float(np.mean([r["planner_action"] == r["policy_action"] for r in recs])), 3)
    json.dump(out, open(os.path.join(a.dir, "analysis.json"), "w"), indent=1)
    # a few worked examples: planner survives (or keeps pellets) where the first capability arm fails
    ex_lab = next((l for l in labels if l not in ("ppo", "planner", "controller", "hold")), None)
    lines = []
    for lab, v in out["arms"].items():
        lines.append(f"{lab:26s} n={v['n']:3d} died120 {v['died_within_steps']:.2f} died40 {v['died_within_40']:.2f} pellets {v['pellets_mean']:5.1f} (first20 {v['pellets_first20_mean']:4.1f}) "
                     f"ctl {v['control_steps_mean']:4.1f} ddUp {v['share_steps_dd_increases_in_control']} minDD20 {v['min_dd_first20_mean']} dd@20 {v['dd_at_20_mean']} esc@20 {v['esc_at_20_mean']} "
                     f"n8@20 {v['n8_at_20_mean']} pelDist@20 {v['pel_d_at_20_mean']} tiles20 {v['distinct_tiles_first20']} ended {v['ended']}")
    lines.append(json.dumps(out["contrasts_vs_planner"], indent=1))
    lines.append("planner first choice kinds " + json.dumps(kinds) + f"; planner==policy first action {out['planner_vs_policy_first_action_agree']}")
    if ex_lab:
        lines.append(f"-- worked examples (planner vs {ex_lab}): states where the planner lives and the arm dies, or the planner eats >= 6 more pellets --")
        shown = 0
        for r in recs:
            if ex_lab in r["arms"] and shown < 6:
                p, c = r["arms"]["planner"], r["arms"][ex_lab]
                if (p["died"] is None and c["died"] is not None) or p["pellets"] - c["pellets"] >= 6:
                    shown += 1
                    lines.append(f"state {r['state']} {r['primary']} dd={r['danger_distance']} planner choice {r['planner_first_choice']} died {p['died']} pel {p['pellets']} | {ex_lab} died {c['died']} pel {c['pellets']} ended {c['ended']}")
                    for lab, tr in (("planner", p), (ex_lab, c)):
                        seq = " ".join(f"({x['tile'][0]},{x['tile'][1]})d{x['dd']}e{x['esc']:+.1f}{'J' if x['junction'] else ''}" for x in tr["rows"][:14])
                        lines.append(f"   {lab[:8]:8s} {seq}")
    open(os.path.join(a.dir, "analysis.txt"), "w").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("arms")
    p.add_argument("--out", default="runs/pgd2/trace_9921")
    p.add_argument("--states", type=int, default=40)
    p.add_argument("--pool", type=int, default=260)
    p.add_argument("--policy", default="speedrun_ppo")
    p.add_argument("--k", type=int, default=20)
    p.add_argument("--steps", type=int, default=120)
    r = sub.add_parser("analyze")
    r.add_argument("dir")
    a = ap.parse_args()
    run(a) if a.cmd == "run" else analyze(a)
