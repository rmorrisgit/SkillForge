"""PGD-2 candidate screening: matched counterfactual evaluation of capability sources as OPTIONS, reward-guided but gameplay-gated.

    python -m diagnostics.capability_screen run     ARMS.json --out runs/pgd2/screen_9921
    python -m diagnostics.capability_screen analyze runs/pgd2/screen_9921

ARMS.json: [{"label": "...", "arm": "reactive|predictive|existing|reference", "path": "<skill.py>"}]. The handcrafted planner is NOT an arm and is never
a capability; the only planner-derived item is none. Controls: `ppo` (the policy alone) and, for every capability and every state where it is usable, a
MATCHED directional hold: the capability's FIRST action held while legal for exactly as many steps as the capability ran (an unsequenced baseline of the
same direction and duration).

Data role: SCREENING only. Fresh seeds 9921000 (fresh games), 9921 (curriculum pools), 99210 (random). Disjoint from discovery/development seeds
(dev_seed 9911 used by the discovery run), PGD-1 evidence (9711), held-out replication (9811) and every reserved/confirmatory seed. States are NOT selected
by any planner decision: every state of the situation strata the policy reaches is eligible (escape: close_call/danger_near; later: later_level;
other: outside the situations, a no-harm check).

Per branch the env records every reward term (planner_contrast.all_terms_cfg); a candidate's discounted return under ANY linear reward is then computed offline.
Evaluated rewards (exact weights stored in analysis.json): speedrun, safe_speedrun, profile_combined, the context-dependent rule (planner_contrast.CONTEXT_RULE:
escape states judged by pgd1:escape_aware, other situations by their own exploratory profile) and pgd1:RA-1. Gameplay outcomes are separate columns:
first-death rate, lives lost, time to first death, pellets, levels cleared, ghosts eaten.

Pre-registered decision rule per (candidate, duration, stratum), one-sided 95% bounds over games:
    USEFUL        usable on >= 10% of the stratum's states AND speedrun, safe_speedrun and profile_combined gains all have lower bound > 0
                  AND gameplay is not degraded: first-death-rate change upper bound <= +0.05, pellets change lower bound >= -1, mean levels-cleared change >= 0
    SHAPED-ONLY   some reward gain mean > 0 but the gameplay condition fails (rejected: improves shaped reward while degrading meaningful gameplay)
    SEQUENCED     USEFUL and the matched directional hold has a lower mean on speedrun and safe_speedrun
    otherwise     not useful
"""
import argparse
import json
import os
import time

import numpy as np

from diagnostics import planner_contrast as pc

SEEDS = {"fresh_game_base": 9921000, "curriculum_pool_seed": 9921, "random_option_seed": 99210}
SOURCES = [("fresh", 0.20, None), ("close_calls", 0.30, {"weight_danger": 1.0}), ("level1_late", 0.10, {"weight_late": 1.0}),
           ("later_levels", 0.40, {"weight_later": 1.0})]
STRATUM = {"close_call": "escape", "danger_near": "escape", "later_level": "later"}
DURATIONS = (5, 20)
FORMS = ("speedrun", "safe_speedrun", "profile_combined", "context", "pgd1:RA-1")
BRANCH_POLICIES = ("speedrun_ppo", "scratch_ctl_200k", "bc_d1h64", "bcft_200k")


def run(a):
    from skillforge import snapshots as snaps
    from skillforge.skills.runtime import compile_skill
    global SEEDS
    if a.seed != 9921:                                   # another fresh pool (e.g. 9923 for the human-reference feasibility screen, designed after the 9921 traces)
        SEEDS = {"fresh_game_base": a.seed * 1000, "curriculum_pool_seed": a.seed, "random_option_seed": a.seed * 10}
    pc.FRESH_SEED0, pc.CURRICULUM_SEED, pc.RANDOM_SEED, pc.SOURCES = SEEDS["fresh_game_base"], SEEDS["curriculum_pool_seed"], SEEDS["random_option_seed"], SOURCES
    os.makedirs(a.out, exist_ok=True)
    if os.path.exists(os.path.join(a.out, "branches.jsonl")):
        raise SystemExit(f"{a.out} already holds a screening run; choose a new --out")
    arms = json.load(open(a.arms))
    import hashlib
    caps = []
    for r in arms:
        if r["path"] == "@planner":              # the handcrafted planner as an INSTRUMENT row (never a capability): always available, in control for k steps
            caps.append({**r, "skill": None, "sha256": "planner", "kind": "instrument"})
            continue
        src = open(r["path"], encoding="utf-8").read()
        sk = compile_skill(src)
        caps.append({**r, "skill": sk, "sha256": hashlib.sha256(src.encode()).hexdigest(), "kind": getattr(sk, "kind", "reactive")})
    manifest = {"version": "pgd2-screen-v1", "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "data_role": "candidate screening only", "seeds": SEEDS,
                "durations": list(DURATIONS), "horizon": pc.H, "gamma": pc.GAMMA, "args": vars(a),
                "arms": [{k: c[k] for k in ("label", "arm", "path", "sha256", "kind")} for c in caps], "policies": []}
    manifest["note"] = "arm 'instrument' = the handcrafted planner as a reference row, not a capability; arm 'human_reference' = feasibility control written by a human (diagnostics/references)"
    fs, fb = open(os.path.join(a.out, "states.jsonl"), "w"), open(os.path.join(a.out, "branches.jsonl"), "w")
    t0, sid = time.time(), 0
    for pi, spec in enumerate(pc.POLICIES):
        if spec["name"] not in (a.policies.split(",") if a.policies else BRANCH_POLICIES):
            continue
        pol = pc.Policy(spec)
        manifest["policies"].append({"name": spec["name"], "run": spec["run"], "provenance": pol.prov})
        envs = {src: pc.Env(pol.cfg, src, w) for src, _, w in SOURCES}
        try:
            states = pc.collect_states(pol, envs, a.states_per_policy, SEEDS["fresh_game_base"] + 100000 * pi)
            keep = {"escape": [], "later": [], "other": []}
            for s in states:
                e = envs[s["source"]]
                snaps.restore(e.env, s["snap"])
                lab = pc.labels(e, s["raw"], s["info"])
                primary = pc.primary_situation({"situations": lab["situations"]})
                s["rec"] = {"id": sid, "policy": spec["name"], "source": s["source"], "game": s["game"], "step": s["step"], "primary": primary,
                            "stratum": STRATUM.get(primary, "other"), **lab, "policy_action": s["policy_action"]}
                sid += 1
                keep[s["rec"]["stratum"]].append(s)
                fs.write(json.dumps(s["rec"]) + "\n")
            fs.flush()
            rng = np.random.default_rng([SEEDS["fresh_game_base"], pi])
            pick = []
            for st, cap_n in (("escape", a.per_stratum), ("later", a.per_later), ("other", a.per_other)):
                pool = keep[st]
                pick += [pool[i] for i in sorted(rng.permutation(len(pool))[:cap_n])]
            pc.log(f"{spec['name']}: {len(states)} states (escape {len(keep['escape'])}, later {len(keep['later'])}, other {len(keep['other'])}); evaluating {len(pick)}")
            for j, s in enumerate(pick):
                e, rec = envs[s["source"]], s["rec"]
                base = pc.branch(e, pol, s["snap"], "ppo", 0, rng_seed=rec["id"])
                base.update(state=rec["id"], policy=spec["name"], stratum=rec["stratum"], name="ppo", usable=True)
                fb.write(json.dumps(base) + "\n")
                for c in caps:
                    snaps.restore(e.env, s["snap"])
                    if c["skill"] is None:                          # planner instrument row
                        pa = int(pc.fresh_query(e.planner))
                        fb.write(json.dumps({"state": rec["id"], "name": f"usable:{c['label']}", "usable": True, "stratum": rec["stratum"], "policy": spec["name"], "first_action": pa}) + "\n")
                        for k in DURATIONS:
                            out = pc.branch(e, pol, s["snap"], "planner", k, rng_seed=rec["id"])
                            out.update(state=rec["id"], policy=spec["name"], stratum=rec["stratum"], name=f"{c['label']}_k{k}", usable=True)
                            fb.write(json.dumps(out) + "\n")
                            if k == DURATIONS[-1]:
                                h = pc.branch(e, pol, s["snap"], "hold", k, first=pa, rng_seed=rec["id"])
                                h.update(state=rec["id"], policy=spec["name"], stratum=rec["stratum"], name=f"{c['label']}_hold", usable=True, matched_steps=k)
                                fb.write(json.dumps(h) + "\n")
                        continue
                    r = c["skill"].run(e.skill_state(c["skill"], s["info"]), 20000)
                    usable = bool(r.usable) and r.action is not None and not r.masked
                    fb.write(json.dumps({"state": rec["id"], "name": f"usable:{c['label']}", "usable": usable, "stratum": rec["stratum"], "policy": spec["name"],
                                         "first_action": None if not usable else int(r.action)}) + "\n")
                    if not usable:
                        continue
                    for k in DURATIONS:
                        out = pc.branch(e, pol, s["snap"], "cap", k, cap=c["skill"], rng_seed=rec["id"])
                        out.update(state=rec["id"], policy=spec["name"], stratum=rec["stratum"], name=f"{c['label']}_k{k}", usable=True)
                        fb.write(json.dumps(out) + "\n")
                        if k == DURATIONS[-1]:
                            steps = max(1, int((out.get("option") or {}).get("steps") or 1))
                            h = pc.branch(e, pol, s["snap"], "hold", steps, first=int(r.action), rng_seed=rec["id"])
                            h.update(state=rec["id"], policy=spec["name"], stratum=rec["stratum"], name=f"{c['label']}_hold", usable=True, matched_steps=steps)
                            fb.write(json.dumps(h) + "\n")
                fb.flush()
                if (j + 1) % 20 == 0:
                    pc.log(f"  {spec['name']}: {j + 1}/{len(pick)} states ({time.time() - t0:.0f}s)")
        finally:
            for e in envs.values():
                e.close()
    manifest["wall_seconds"] = round(time.time() - t0, 1)
    json.dump(manifest, open(os.path.join(a.out, "manifest.json"), "w"), indent=1, default=str)
    fs.close(); fb.close()
    pc.log(f"done in {time.time() - t0:.0f}s")


def analyze(a):
    states = {r["id"]: r for r in map(json.loads, open(os.path.join(a.dir, "states.jsonl")))}
    man = json.load(open(os.path.join(a.dir, "manifest.json")))
    by, usable, total = {}, {}, {}
    for b in map(json.loads, open(os.path.join(a.dir, "branches.jsonl"))):
        if b["name"].startswith("usable:"):
            lab = b["name"][7:]
            total[(lab, b["stratum"])] = total.get((lab, b["stratum"]), 0) + 1
            usable[(lab, b["stratum"])] = usable.get((lab, b["stratum"]), 0) + int(b["usable"])
            continue
        by.setdefault(b["state"], {})[b["name"]] = b
    F = pc.formulations()
    F_ = {k: F[k] for k in FORMS if k != "context"}
    labels = [c["label"] for c in man["arms"]]
    arm_of = {c["label"]: c["arm"] for c in man["arms"]}
    out = {"dir": a.dir, "reward_weights": {k: F[k] for k in FORMS if k != "context"}, "context_rule": pc.CONTEXT_RULE, "candidates": {}}

    def gain(bs, nm, st_rec, f):
        w = F[pc.context_profile(st_rec)] if f == "context" else F[f]
        return pc.ret(bs[nm], w) - pc.ret(bs["ppo"], w)

    for lab in labels:
        out["candidates"][lab] = {"arm": arm_of[lab], "strata": {}}
        for st in ("escape", "later", "other"):
            for k in DURATIONS + ("hold",):
                nm = f"{lab}_hold" if k == "hold" else f"{lab}_k{k}"
                sub = [(states[i], bs) for i, bs in by.items() if nm in bs and "ppo" in bs and states[i]["stratum"] == st]
                if not sub:
                    continue
                g = [r["game"] for r, _ in sub]
                died = lambda b: float(b["died_step"] is not None)
                cell = {"usable_states": len(sub), "strat_states": total.get((lab, st), 0),
                        "usable_rate": round(usable.get((lab, st), 0) / max(total.get((lab, st), 1), 1), 3),
                        **{f"gain_{f}": pc.boot([gain(bs, nm, r, f) for r, bs in sub], g) for f in FORMS},
                        "d_first_death": pc.boot([died(bs[nm]) - died(bs["ppo"]) for _, bs in sub], g),
                        "d_lives_lost": pc.boot([bs[nm]["lives_lost"] - bs["ppo"]["lives_lost"] for _, bs in sub], g),
                        "d_pellets": pc.boot([bs[nm]["pellets"] - bs["ppo"]["pellets"] for _, bs in sub], g),
                        "d_levels_cleared": pc.boot([bs[nm]["levels_cleared"] - bs["ppo"]["levels_cleared"] for _, bs in sub], g),
                        "d_ghosts_eaten": pc.boot([bs[nm]["ghosts_eaten"] - bs["ppo"]["ghosts_eaten"] for _, bs in sub], g),
                        "mean_intervention_steps": round(float(np.mean([bs[nm]["intervention_steps"] for _, bs in sub])), 2)}
                out["candidates"][lab]["strata"].setdefault(st, {})[f"k{k}" if k != "hold" else "hold"] = cell
    for lab, c in out["candidates"].items():
        for st, cells in c["strata"].items():
            hold = cells.get("hold")
            for kk, cell in cells.items():
                if kk == "hold":
                    continue
                lbs = [cell[f"gain_{f}"]["lo"] for f in ("speedrun", "safe_speedrun", "profile_combined")]
                means = [cell[f"gain_{f}"]["mean"] for f in ("speedrun", "safe_speedrun", "profile_combined", "context", "pgd1:RA-1")]
                ok_cov = cell["usable_rate"] >= 0.10
                ok_game = cell["d_first_death"]["hi"] <= 0.05 and cell["d_pellets"]["lo"] >= -1 and cell["d_levels_cleared"]["mean"] >= 0
                useful = bool(ok_cov and all(v is not None and v > 0 for v in lbs) and ok_game)
                shaped = bool(any(m is not None and m > 0 for m in means) and not ok_game)
                seq = bool(useful and hold and kk == f"k{DURATIONS[-1]}" and hold["gain_speedrun"]["mean"] < cell["gain_speedrun"]["mean"]
                           and hold["gain_safe_speedrun"]["mean"] < cell["gain_safe_speedrun"]["mean"])
                cell["decision"] = {"useful": useful, "shaped_only_rejected": shaped, "sequenced": seq, "coverage_ok": ok_cov, "gameplay_ok": ok_game}
    json.dump(out, open(os.path.join(a.dir, "analysis.json"), "w"), indent=1)
    lines = []

    def m(x): return "n/a" if x["mean"] is None else f"{x['mean']:+.1f}[{x['lo']:+.0f},{x['hi']:+.0f}]"
    for lab, c in out["candidates"].items():
        for st, cells in c["strata"].items():
            for kk, cell in cells.items():
                d = cell.get("decision", {})
                flag = "USEFUL" if d.get("useful") else "SHAPED-ONLY" if d.get("shaped_only_rejected") else "-"
                if d.get("sequenced"):
                    flag += "+SEQ"
                lines.append(f"{lab:28s} {c['arm']:10s} {st:6s} {kk:5s} use={cell['usable_rate']:.2f} n={cell['usable_states']:3d} spd {m(cell['gain_speedrun'])} safe {m(cell['gain_safe_speedrun'])} "
                             f"comb {m(cell['gain_profile_combined'])} ctx {m(cell['gain_context'])} | dDeath {m(cell['d_first_death'])} dPel {m(cell['d_pellets'])} "
                             f"dLvl {m(cell['d_levels_cleared'])} {flag}")
    open(os.path.join(a.dir, "analysis.txt"), "w").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("arms")
    p.add_argument("--states-per-policy", type=int, default=260)
    p.add_argument("--per-stratum", type=int, default=45, help="escape states per policy")
    p.add_argument("--per-later", type=int, default=15, help="later-level states per policy (no-harm check: this stratum did not replicate)")
    p.add_argument("--per-other", type=int, default=12, help="states outside the situations per policy (no-harm check)")
    p.add_argument("--seed", type=int, default=9921, help="pool seed family: fresh games base seed*1000, curriculum pools seed, random seed*10")
    p.add_argument("--policies", default="", help="comma list of branch policies (default: speedrun_ppo, scratch_ctl_200k, bc_d1h64, bcft_200k)")
    p.add_argument("--out", default="runs/pgd2/screen_9921")
    r = sub.add_parser("analyze")
    r.add_argument("dir")
    a = ap.parse_args()
    run(a) if a.cmd == "run" else analyze(a)
