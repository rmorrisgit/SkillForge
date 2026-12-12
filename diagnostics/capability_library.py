"""The complementary EXPERIMENTAL capability library for multi-level Hybrid PPO (runs/complementary_library). Training-ready only: nothing here is
development-screened or accepted unless its record says so, and the production library and its acceptance thresholds are untouched.

    python -m diagnostics.capability_library build                 # register the existing training-ready LLM capabilities, write the manifests
    python -m diagnostics.capability_library screen [--register 4] [--profile profile_combined] [--max 60]
        # no LLM calls: screen the distinct clean Stage 2 LLM candidates (runs/stage2/review.json) with reward-aligned-v2 under the profile's
        # weights as the evaluation reward, record every result in screen.json and register the best reliable, behaviour-distinct ones
    python -m diagnostics.capability_library manifest exp_001 exp_003 ...   # an extra manifest of chosen capabilities

Origins are kept apart: every record carries provenance.input_class from its discovery run ("autonomous", "human_objective", "human_objective_
research_guided", ...). Hand-written controls never enter this library (ExperimentalLibrary refuses provider != ollama); they stay in their
diagnostic libraries (runs/stage1_option_library). PPO learns when to select a capability; nothing rewards selecting one."""
import argparse, json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
LIB = "runs/complementary_library"
# (library, skill id, name, what it targets): the training-ready LLM capabilities that already exist
EXISTING = [("runs/ra_experimental_library", "exp_001", "ra_safe_pellet_0_s1", "pellet pursuit with life safety (the 83% level-1 capability)"),
            ("runs/stage3_experimental_library", "exp_002", "qwen_danger_avoid", "emergency ghost avoidance (reactive)"),
            ("runs/stage3_experimental_library", "exp_003", "chase_edible", "frightened-window utilisation (reactive)"),
            ("runs/stage3_experimental_library", "exp_001", "qwen_nav_endgame", "endgame cleanup (predictive)")]


def library():
    from skillforge.skills.experimental import ExperimentalLibrary
    return ExperimentalLibrary(LIB)


def write_manifest(lib, ids, label):
    m = lib.snapshot(enabled=ids)
    path = f"{LIB}/manifests/experimental_{m['manifest_hash']}.json"
    names = {e["skill_id"]: e["name"] for e in lib.skills()}
    index_path = f"{LIB}/manifest_index.json"
    index = json.load(open(index_path)) if os.path.exists(index_path) else {}
    index[label] = {"manifest": path, "skills": [f"{i} {names[i]}" for i in ids]}
    json.dump(index, open(index_path, "w"), indent=1)
    print(f"manifest {label}: {path}  ({', '.join(index[label]['skills'])})")
    return path


def build():
    from skillforge.skills.experimental import ExperimentalLibrary
    lib = library()
    have = {e["name"] for e in lib.skills()}
    for src_lib, sid, name, target in EXISTING:
        if name in have:
            continue
        rec, source = ExperimentalLibrary(src_lib).get(sid)
        prov = dict(rec["provenance"], copied_from=f"{src_lib}/skills/{sid}/v1", target=target)
        r = lib.register_experimental(source, name, rec["description"], rec["objective"], rec["qualification"], prov)
        print("registered", r["skill_id"], name, "|", prov.get("input_class"), "|", r["acceptance"]["evidence_level"])
    ids = {e["name"]: e["skill_id"] for e in lib.skills()}
    write_manifest(lib, [ids["ra_safe_pellet_0_s1"]], "exp001_only")
    write_manifest(lib, [ids["ra_safe_pellet_0_s1"], ids["qwen_danger_avoid"]], "exp001_danger")
    write_manifest(lib, [ids[n] for _, _, n, _ in EXISTING], "complementary_4")


def screen(profile, register, limit):
    """Reward-aligned screening of existing Stage 2 LLM candidates (no LLM call). Evaluation reward = the profile's weights over the reference
    run's speedrun reward (an EVALUATION reward: the reference PPO was trained on speedrun)."""
    import tomllib
    from skillforge.config import DEFAULT
    from skillforge.discovery import config as dcfg
    from skillforge.discovery import reward_aligned as RA
    from skillforge.skills.runtime import compile_skill, source_hash
    review = json.load(open("runs/stage2/review.json"))["distinct"]
    cands = [c for c in review if c.get("clean") and not c.get("degenerate")][:limit]
    weights = tomllib.load(open(DEFAULT, "rb"))["reward"]["presets"][profile]
    p = dcfg.load("configs/discovery_predictive_ppo_option.toml", [])["evaluation"]["ppo_relative"]
    S = RA.SETTINGS
    spec = dict(p, horizon=S["horizon"], pellet_accounting=S["pellet_accounting"], stride=S["stride"])
    r1 = RA.custom_reward_runner(p["references"][0], spec, {})                 # readiness: the frozen reward-aligned-v1 record (speedrun reward)
    pts1 = r1.collect_points(p["dev_seed"], S["pool_states"], capture_native=True)
    r2 = RA.custom_reward_runner(p["references"][0], spec, weights)            # development screen: reward-aligned-v2 under the profile
    pts2 = r2.collect_points(p["dev_seed"], RA.V2["settings"]["pool_states"], capture_native=True)
    out, caches = [], ({}, {}, {}, {})
    for c in cands:
        path = os.path.join(c["dir"], "skill.py")
        if not os.path.exists(path):
            continue
        src = open(path, encoding="utf-8").read()
        skill = compile_skill(src)
        rep1, _ = RA.evaluate(skill, r1, pts1, r1.eval_mask_mode, caches[0], caches[1], RA.V1)
        q = RA.readiness_qualification(rep1)
        rep2, _ = RA.evaluate(skill, r2, pts2, r2.eval_mask_mode, caches[2], caches[3], RA.V2) if q["qualified"] else (None, None)
        g = ((rep2 or {}).get("summary") or {}).get("20") or {}
        run = json.load(open(os.path.join(os.path.dirname(os.path.dirname(c["dir"])), "run.json")))
        row = {"dir": c["dir"], "run": c["run"], "kind": c["kind"], "model": c["model"], "fingerprint": c["fingerprint"], "sha256": source_hash(src),
               "input_class": run.get("input_class") or (run.get("config", {}).get("discovery") or {}).get("input_class"),
               "training_ready": q["qualified"], "usable_rate": rep1["reliability"]["usable_rate"],
               "v2": None if rep2 is None else {"evidence_level": rep2["evidence_level"], "failed": rep2["failed"], "return_vs_policy": g.get("return_vs_policy"),
                                                 "death_vs_policy": g.get("death_vs_policy"), "pellets_vs_policy": g.get("pellets_vs_policy"),
                                                 "levels_vs_policy": g.get("levels_vs_policy")},
               "qualification": q, "objective": (json.load(open(os.path.join(c["dir"], "proposal.json"))) if os.path.exists(os.path.join(c["dir"], "proposal.json")) else {}).get("name")}
        out.append(row)
        print(f"{c['run'][:44]:<44} {c['kind']:<8} ready={q['qualified']!s:<5} usable={row['usable_rate']:.3f} "
              f"v2={None if rep2 is None else rep2['failed']}", flush=True)
    r1.close(); r2.close()
    json.dump({"profile": profile, "evaluation_reward": weights, "note": "development pool only; exploratory", "candidates": out},
              open(f"{LIB}/screen_{profile}.json", "w"), indent=1, default=str)
    if register:
        lib, seen = library(), {e["name"] for e in lib.skills()}
        lb = lambda r: ((r["v2"] or {}).get("return_vs_policy") or {}).get("lo") or -1e9
        ub = lambda r: ((r["v2"] or {}).get("death_vs_policy") or {}).get("hi") or 1e9
        ok = sorted([r for r in out if r["training_ready"] and r["v2"] and lb(r) > 0 and ub(r) <= RA.THRESHOLDS["max_death_increase_ub"]], key=lb, reverse=True)
        fps, new = set(), []
        for r in ok:
            name = f"{r['objective'] or r['kind']}_{r['fingerprint'][:6]}"
            if r["fingerprint"] in fps or name in seen or len(new) >= register:
                continue
            fps.add(r["fingerprint"])
            src = open(os.path.join(r["dir"], "skill.py"), encoding="utf-8").read()
            prov = {"provider": "ollama", "model": r["model"], "discovery_run": os.path.dirname(os.path.dirname(r["dir"])), "candidate": os.path.basename(r["dir"]),
                    "input_class": r["input_class"], "screen": {"profile": profile, "v2": r["v2"]}, "prior_acceptance": "none (development-only candidate)"}
            rec = lib.register_experimental(src, name, f"Stage 2 {r['kind']} candidate, screened under {profile} (exploratory)", {"name": r["objective"]},
                                            r["qualification"], prov)
            new.append(rec["skill_id"])
            print("registered", rec["skill_id"], name, r["input_class"])
        if new:
            ids = {e["name"]: e["skill_id"] for e in lib.skills()}
            write_manifest(lib, [ids["ra_safe_pellet_0_s1"]] + new, f"exp001_plus_screened_{profile}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["build", "screen", "manifest"])
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--profile", default="profile_combined")
    ap.add_argument("--register", type=int, default=0)
    ap.add_argument("--max", type=int, default=60)
    a = ap.parse_args()
    if a.action == "build":
        build()
    elif a.action == "screen":
        screen(a.profile, a.register, a.max)
    else:
        write_manifest(library(), a.ids, "custom_" + "_".join(a.ids))
