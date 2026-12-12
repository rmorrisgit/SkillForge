"""PGD-2 held-out replication: do the PGD-1 findings on safe escape and later-level collection replicate, and how long must control persist?

    python -m diagnostics.planner_replicate run      --out runs/planner_contrast/replicate_9811
    python -m diagnostics.planner_replicate analyze  runs/planner_contrast/replicate_9811

Data role. HELD-OUT REPLICATION only. Seeds (fresh game base 9811000, curriculum pool 9811, random 98110) are disjoint from the PGD-1 evidence seeds
(9711), the screening dev seed (9071), the confirmatory seeds (9471/9472/9571/9572) and the discovery/screening seeds chosen later (9911/9921).

Strata (the PGD-1 primary situation of the state): escape = close_call or danger_near; later = later_level (no nearer-term situation applies).
Only states where the planner disagrees with the policy are branched (as in PGD-1), plus a few agreement controls.

Branches (matched, same snapshot, H=240, policy plays on after the intervention; skillforge/snapshots.py):
    ppo                  the policy alone
    planner_k{1,5,10,20,40}   the planner (depth 2, horizon 64) in control for at most k steps (closed loop: it replans every decision)
    hold_k{5,10,20,40}   the planner's FIRST action held while legal (the matched directional-hold control; hold_k1 == planner_k1 by construction)
    short_k20, controller_k20   shallow references;  cap:ra_safe_pellet_k20 (exp_001), cap:danger_avoid_k20 (exp_002)  existing capabilities as options
Privileged information. A state is `exposed` when a frightened ghost is present at the state or in the first 64 steps of ANY of its branches (the ghost RNG
only drives frightened turns); otherwise `clean`: the future is then a deterministic function of the observable state and timers, so the planner's
rollouts cannot exploit unobservable randomness.

Pre-registered replication criteria (evaluated by `analyze`, one-sided 95% bootstrap bounds over games):
    E1  escape/clean: planner_k20 lowers the first-death rate (upper bound < 0)
    E2  escape/clean: planner_k20 gain under safe_speedrun and profile_combined has lower bound > 0
    L1  later/clean: planner_k20 gain under speedrun has lower bound > 0 and pellets gain lower bound > 0
    D1  duration: gain(k=20) > gain(k=1) in both strata (point estimates), and a persistence knee is reported
    H1  planner_k20 - hold_k20 reported per stratum (a gain that hold matches is a directional capability, otherwise a sequencing one)
"""
import argparse
import json
import os
import time

import numpy as np

from diagnostics import planner_contrast as pc

SEEDS = {"fresh_game_base": 9811000, "curriculum_pool_seed": 9811, "random_option_seed": 98110}
DURATIONS = (1, 5, 10, 20, 40)
SOURCES = [("fresh", 0.15, None), ("close_calls", 0.35, {"weight_danger": 1.0}), ("level1_late", 0.10, {"weight_late": 1.0}),
           ("later_levels", 0.40, {"weight_later": 1.0})]
STRATUM = {"close_call": "escape", "danger_near": "escape", "later_level": "later"}
FORMS = ("speedrun", "safe_speedrun", "profile_combined")
BRANCH_POLICIES = ("speedrun_ppo", "scratch_ctl_200k", "bc_d1h64", "bcft_200k")


def run(a):
    from skillforge import snapshots as snaps
    from skillforge.predictive.evaluator import same_move
    from skillforge.skills.api import DIR_TO_ACTION
    global SOURCES
    seeds = dict(SEEDS)
    if a.focus == "later":                 # supplement: later-level collection states only; its own fresh seeds (still disjoint from every other pool)
        seeds = {"fresh_game_base": 9812000, "curriculum_pool_seed": 9812, "random_option_seed": 98120}
        SOURCES = [("fresh", 0.10, None), ("level1_late", 0.10, {"weight_late": 1.0}), ("later_levels", 0.80, {"weight_later": 1.0})]
    pc.FRESH_SEED0, pc.CURRICULUM_SEED, pc.RANDOM_SEED, pc.SOURCES = seeds["fresh_game_base"], seeds["curriculum_pool_seed"], seeds["random_option_seed"], SOURCES
    os.makedirs(a.out, exist_ok=True)
    if os.path.exists(os.path.join(a.out, "states.jsonl")):
        raise SystemExit(f"{a.out} already holds a replication; choose a new --out")
    caps = [c for c in pc.load_capabilities() if c["name"] in ("ra_safe_pellet", "danger_avoid")]
    manifest = {"version": "pgd2-replicate-v1", "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "data_role": "held-out replication only (never discovery, screening or final evaluation)",
                "seeds": seeds, "durations": list(DURATIONS), "horizon": pc.H, "gamma": pc.GAMMA, "planner": pc.PLANNER, "policies": [], "args": vars(a),
                "capabilities": [{k: c[k] for k in ("id", "name", "sha256", "kind")} for c in caps]}
    fs, fb = open(os.path.join(a.out, "states.jsonl"), "w"), open(os.path.join(a.out, "branches.jsonl"), "w")
    t0, sid = time.time(), 0
    for pi, spec in enumerate(pc.POLICIES):
        if spec["name"] not in BRANCH_POLICIES:
            continue
        pol = pc.Policy(spec)
        manifest["policies"].append({"name": spec["name"], "run": spec["run"], "provenance": pol.prov})
        envs = {src: pc.Env(pol.cfg, src, w) for src, _, w in SOURCES}
        try:
            states = pc.collect_states(pol, envs, a.states_per_policy, seeds["fresh_game_base"] + 100000 * pi)
            keep = {"escape": [], "later": []}
            ctl = []
            for s in states:
                e = envs[s["source"]]
                snaps.restore(e.env, s["snap"])
                raw = s["raw"]
                pa = pc.fresh_query(e.planner)
                lab = pc.labels(e, raw, s["info"])
                primary = pc.primary_situation({"situations": lab["situations"]})
                st = STRATUM.get(primary)
                if st is None:
                    continue
                cap_ok = {}
                for c in caps:
                    snaps.restore(e.env, s["snap"])
                    r = c["skill"].run(e.skill_state(c["skill"], s["info"]), 20000)
                    cap_ok[c["name"]] = bool(r.usable)
                rec = {"id": sid, "policy": spec["name"], "source": s["source"], "game": s["game"], "step": s["step"], "stratum": st, "primary": primary, **lab,
                       "policy_action": s["policy_action"], "planner_action": pa, "agree": bool(same_move(pa, s["policy_action"], raw)), "cap_usable": cap_ok}
                s["rec"] = rec
                sid += 1
                (ctl if rec["agree"] else keep[st]).append(s)
                fs.write(json.dumps(rec) + "\n")
            fs.flush()
            rng = np.random.default_rng([seeds["fresh_game_base"], pi])
            pick = []
            for st in ("escape", "later"):
                pool = keep[st]
                pick += [pool[i] for i in sorted(rng.permutation(len(pool))[: a.cap_per_stratum])]
            ctl = [ctl[i] for i in sorted(rng.permutation(len(ctl))[: a.controls])]
            pc.log(f"{spec['name']}: {len(states)} states; disagreement escape {len(keep['escape'])} later {len(keep['later'])}; branching {len(pick)} + {len(ctl)} controls")
            for j, s in enumerate(pick + ctl):
                e, rec = envs[s["source"]], s["rec"]
                isctl = s in ctl
                plan = [("ppo", 0, {})]
                if isctl:
                    plan += [("planner", 20, {}), ("hold", 20, {"first": rec["planner_action"]})]
                else:
                    plan += [("planner", k, {}) for k in DURATIONS] + [("hold", k, {"first": rec["planner_action"]}) for k in DURATIONS if k > 1]
                    plan += [("short", 20, {}), ("controller", 20, {})]
                    plan += [("cap", 20, {"cap": c}) for c in caps if rec["cap_usable"].get(c["name"])]
                for kind, k, kw in plan:
                    c = kw.get("cap")
                    out = pc.branch(e, pol, s["snap"], kind, k, first=kw.get("first"), cap=c["skill"] if c else None, rng_seed=rec["id"])
                    nm = "ppo" if kind == "ppo" else (f"cap:{c['name']}" if c else kind) + f"_k{k}"
                    out.update(state=rec["id"], policy=spec["name"], stratum=rec["stratum"], control=isctl, name=nm)
                    fb.write(json.dumps(out) + "\n")
                fb.flush()
                if (j + 1) % 10 == 0:
                    pc.log(f"  {spec['name']}: {j + 1}/{len(pick) + len(ctl)} branched ({time.time() - t0:.0f}s)")
        finally:
            for e in envs.values():
                e.close()
    manifest["wall_seconds"] = round(time.time() - t0, 1)
    json.dump(manifest, open(os.path.join(a.out, "manifest.json"), "w"), indent=1, default=str)
    fs.close(); fb.close()
    pc.log(f"done in {time.time() - t0:.0f}s")


def load(d):
    states = {r["id"]: r for r in map(json.loads, open(os.path.join(d, "states.jsonl")))}
    by = {}
    for b in map(json.loads, open(os.path.join(d, "branches.jsonl"))):
        by.setdefault(b["state"], {})[b["name"]] = b
    for sid, bs in by.items():                       # exposed: frightened ghost at the state or in the first 64 steps of any branch
        states[sid]["exposed"] = bool("frightened_present" in states[sid]["situations"] or any(b.get("frightened_seen") for b in bs.values()))
    return states, by


def analyze(a):
    states, by = load(a.dir)
    F = pc.formulations()
    out = {"dir": a.dir, "strata": {}}
    names = ["planner_k%d" % k for k in DURATIONS] + ["hold_k%d" % k for k in DURATIONS if k > 1] + ["short_k20", "controller_k20", "cap:ra_safe_pellet_k20", "cap:danger_avoid_k20"]
    for st in ("escape", "later"):
        for grp in ("all", "clean", "exposed"):
            items = [(states[i], bs) for i, bs in by.items() if "ppo" in bs and not bs["ppo"]["control"] and states[i]["stratum"] == st
                     and (grp == "all" or (states[i]["exposed"] == (grp == "exposed")))]
            cell = {"states": len(items), "games": len({r["game"] for r, _ in items}), "policies": sorted({r["policy"] for r, _ in items}), "branches": {}}
            for nm in names:
                sub = [(r, bs) for r, bs in items if nm in bs]
                if not sub:
                    continue
                g = [r["game"] for r, _ in sub]
                d = lambda f: [f(bs[nm]) - f(bs["ppo"]) for _, bs in sub]
                died = lambda b: float(b["died_step"] is not None)
                cell["branches"][nm] = {
                    "usable_states": len(sub),
                    **{f"gain_{f}": pc.boot([pc.ret(bs[nm], F[f]) - pc.ret(bs["ppo"], F[f]) for _, bs in sub], g) for f in FORMS},
                    "d_first_death": pc.boot(d(died), g), "d_lives_lost": pc.boot(d(lambda b: b["lives_lost"]), g),
                    "d_pellets": pc.boot(d(lambda b: b["pellets"]), g), "d_levels_cleared": pc.boot(d(lambda b: b["levels_cleared"]), g),
                    "mean_intervention_steps": round(float(np.mean([bs[nm]["intervention_steps"] for _, bs in sub])), 2)}
                if nm.startswith("planner_k") and nm.replace("planner", "hold") in {n for _, bs in sub for n in bs}:
                    hn = nm.replace("planner", "hold")
                    s2 = [(r, bs) for r, bs in sub if hn in bs]
                    cell["branches"][nm]["minus_hold"] = {f: pc.boot([pc.ret(bs[nm], F[f]) - pc.ret(bs[hn], F[f]) for _, bs in s2], [r["game"] for r, _ in s2]) for f in FORMS}
                    cell["branches"][nm]["minus_hold"]["first_death"] = pc.boot([float(bs[nm]["died_step"] is not None) - float(bs[hn]["died_step"] is not None) for _, bs in s2],
                                                                                 [r["game"] for r, _ in s2])
            out["strata"][f"{st}|{grp}"] = cell
    ctl = [(states[i], bs) for i, bs in by.items() if "ppo" in bs and bs["ppo"]["control"]]
    out["agreement_controls"] = {"states": len(ctl), **{f: pc.boot([pc.ret(bs["planner_k20"], F[f]) - pc.ret(bs["ppo"], F[f]) for _, bs in ctl], [r["game"] for r, _ in ctl]) for f in FORMS}}

    def cell(s, n): return out["strata"][s]["branches"].get(n, {})
    crit = {}
    e = cell("escape|clean", "planner_k20")
    crit["E1"] = bool(e and e["d_first_death"]["hi"] is not None and e["d_first_death"]["hi"] < 0)
    crit["E2"] = bool(e and all(e[f"gain_{f}"]["lo"] > 0 for f in ("safe_speedrun", "profile_combined")))
    l = cell("later|clean", "planner_k20")
    crit["L1"] = bool(l and l["gain_speedrun"]["lo"] > 0 and l["d_pellets"]["lo"] > 0)
    dur = {}
    for st in ("escape|clean", "later|clean"):
        dur[st] = {f: [cell(st, f"planner_k{k}").get(f"gain_{f}", {}).get("mean") for k in DURATIONS] for f in FORMS}
    crit["D1"] = all(v["speedrun"][3] is not None and v["speedrun"][0] is not None and v["speedrun"][3] > v["speedrun"][0] for v in dur.values())
    out["durations"], out["criteria"] = dur, crit
    out["criteria_text"] = "E1 escape/clean first-death reduction; E2 escape/clean safe+combined gain; L1 later/clean speedrun gain and pellets; D1 k20 > k1"
    json.dump(out, open(os.path.join(a.dir, "analysis.json"), "w"), indent=1)
    # compact table
    lines = []
    for sname, c in out["strata"].items():
        lines.append(f"== {sname}: {c['states']} states, {c['games']} games")
        for nm, b in c["branches"].items():
            def m(x): return "n/a" if x["mean"] is None else f"{x['mean']:+.1f} [{x['lo']:+.1f},{x['hi']:+.1f}]"
            lines.append(f"  {nm:26s} n={b['usable_states']:3d} spd {m(b['gain_speedrun'])} | safe {m(b['gain_safe_speedrun'])} | comb {m(b['gain_profile_combined'])} | "
                         f"d_death {m(b['d_first_death'])} | d_pellets {m(b['d_pellets'])} | d_lvl {m(b['d_levels_cleared'])}")
    lines.append(f"criteria {crit}")
    open(os.path.join(a.dir, "analysis.txt"), "w").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--states-per-policy", type=int, default=220)
    p.add_argument("--cap-per-stratum", type=int, default=35)
    p.add_argument("--controls", type=int, default=6)
    p.add_argument("--focus", choices=["", "later"], default="")
    p.add_argument("--out", default="runs/planner_contrast/replicate_9811")
    r = sub.add_parser("analyze")
    r.add_argument("dir")
    a = ap.parse_args()
    run(a) if a.cmd == "run" else analyze(a)
