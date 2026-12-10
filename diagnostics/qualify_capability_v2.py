"""capability_v2: audit pool independence, freeze the methodology, evaluate candidates and controls on FRESH pools, qualify, register. See docs/CAPABILITY_V2.md.

    python -m diagnostics.qualify_capability_v2 audit    [--native-library PATH]   # pools only; no candidate is evaluated
    python -m diagnostics.qualify_capability_v2 freeze
    python -m diagnostics.qualify_capability_v2 evaluate [--native-library PATH]
    python -m diagnostics.qualify_capability_v2 qualify                             # re-derive verdicts from stored evidence (no game)
    python -m diagnostics.qualify_capability_v2 register                            # qualified candidates only -> runs/experimental_library

capability_v2 was designed after inspecting capability_v1 results (docs/CAPABILITY_V2.md section 1). capability_v1 files, evidence and the production protocol are not touched. Nothing here
trains PPO, calls an LLM, or uses a confirmatory seed. Candidate sources are used exactly as written."""
import argparse
import hashlib
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from diagnostics import feasibility, qualify_capability as q1                      # noqa: E402
from skillforge import adapters                                                    # noqa: E402
from skillforge.discovery import capability_v2 as cap                              # noqa: E402
from skillforge.discovery.scenarios import collect_scenarios, state_key            # noqa: E402
from skillforge.skills.runtime import compile_skill, source_hash                   # noqa: E402

FROZEN = "runs/protocol_capability_v2.json"
EVIDENCE = "runs/diagnostics/capability_v2.json"
AUDIT = "runs/diagnostics/capability_v2_pool_audit.json"
ROLES = {"random": "control_random_legal", "constant": "control_keep_going", "positive": "diag_greedy_flee_within3"}
CONTROLS = ["control_random_legal", "control_keep_going", "diag_greedy_flee_within3", "diag_greedy_flee_all"]


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def use_native(a):
    if getattr(a, "native_library", None):
        import pacman_gym.env as pgenv
        pgenv.LIB = os.path.abspath(a.native_library)


def game_of(point):
    return bytes(point["prefix"][:40].tobytes())


def share(a, b):
    return 0.0 if not a or not b else len(a & b) / min(len(a), len(b))


def cmd_audit(a):
    """Independence of the fresh pools, MEASURED: reference-game points (state keys and game prefixes) and the single-step scenario sets (state keys), each fresh pool against every
    earlier pool and against the other fresh pool. Only pools are played; no candidate is evaluated."""
    use_native(a)
    spec = cap.SPEC
    ind = spec["independent_pools"]["independence"]
    cfg, ev, _ = feasibility.build_evaluator(None, integrity=True)
    p = cfg["evaluation"]["ppo_relative"]
    runner = ev._reference_runners()[0]
    n_states = p["pool_states"]
    seeds = list(ind["against_pools"]) + list(spec["independent_pools"]["seeds"])
    pts, scen = {}, {}
    for s in seeds:
        if s in spec["independent_pools"]["seeds"] and (s in p["confirm_seeds"] or s in cfg["evaluation"]["inspected_seeds"]):
            raise SystemExit(f"seed {s} is a confirmatory or inspected seed")
        pts[s] = runner.collect_points(s, n_states)
        print(f"reference pool {s}: {len(pts[s])} points, {len({game_of(q) for q in pts[s]})} distinct game prefixes", flush=True)
    for s in list(ind["against_scenario_seeds"]) + list(spec["independent_pools"]["seeds"]):
        scen[s] = collect_scenarios(s, ev.ev["states_per_set"], ev.ev["stride"], ev.ev["noop_max"])
        print(f"scenario set {s}: {len(scen[s])} states", flush=True)
    fresh = list(spec["independent_pools"]["seeds"])
    stats = []
    for s in fresh:
        others = [t for t in seeds if t != s and (t not in fresh or t > s)]
        for t in others:
            ka, kb = {state_key(q["raw"]) for q in pts[s]}, {state_key(q["raw"]) for q in pts[t]}
            ga, gb = {game_of(q) for q in pts[s]}, {game_of(q) for q in pts[t]}
            stats.append({"kind": "reference_points", "a": s, "b": t, "shared_state_share": share(ka, kb), "shared_game_prefix_share": share(ga, gb), "shared_states": len(ka & kb)})
        for t in [x for x in scen if x != s and (x not in fresh or x > s)]:
            ka, kb = {state_key(q.raw) for q in scen[s]}, {state_key(q.raw) for q in scen[t]}
            stats.append({"kind": "single_step_scenarios", "a": s, "b": t, "shared_state_share": share(ka, kb), "shared_game_prefix_share": None, "shared_states": len(ka & kb)})
    verdict = cap.check_independence(stats, spec)
    out = {"spec_hash": cap.spec_hash(), "native_library_sha256": sha(__import__("pacman_gym.env", fromlist=["LIB"]).LIB), "pool_states": n_states,
           "scenario_states": ev.ev["states_per_set"], "stats": stats, "result": verdict}
    for s in stats:
        print(f"{s['kind']:22s} {s['a']} vs {s['b']}: shared states {s['shared_states']} ({s['shared_state_share']:.1%}), game prefixes {s['shared_game_prefix_share']}")
    print("independence:", "PASSED" if verdict["passed"] else f"FAILED {verdict['violations']}")
    os.makedirs(os.path.dirname(q1.path(AUDIT)), exist_ok=True)
    json.dump(out, open(q1.path(AUDIT), "w", encoding="utf-8"), indent=1, sort_keys=True)


def load_audit():
    p = q1.path(AUDIT)
    if not os.path.exists(p):
        raise SystemExit(f"{AUDIT} does not exist: run `audit` first (pool independence is verified before any candidate is evaluated)")
    d = json.load(open(p, encoding="utf-8"))
    if d["spec_hash"] != cap.spec_hash():
        raise SystemExit("the pool audit was made for a different specification")
    return d


def cmd_freeze(a):
    audit = load_audit()
    if not audit["result"]["passed"]:
        raise SystemExit(f"pool independence failed: {audit['result']['violations']}; choose other seeds under a new specification")
    cfg, ev, proto_hash = feasibility.build_evaluator(cap.SPEC["independent_pools"]["seeds"][0], integrity=True)
    v1 = json.load(open(q1.path(q1.FROZEN), encoding="utf-8"))
    body = cap.freeze(q1.path(FROZEN), {"evaluation_protocol_hash_with_protocol3_options": proto_hash, "capability_v1_spec_hash": v1["spec_hash"],
                                        "pool_audit_sha256": sha(q1.path(AUDIT)), "note": "designed after inspecting capability_v1 results; frozen BEFORE any candidate was evaluated under capability_v2"})
    print(f"capability_v2 spec_hash {body['spec_hash']} frozen in {FROZEN}; pool audit {body['context']['pool_audit_sha256'][:12]}")


def load_evidence():
    p = q1.path(EVIDENCE)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {"spec_hash": cap.spec_hash(), "pools": {}}


def save_evidence(d):
    p = q1.path(EVIDENCE)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(d, open(p, "w", encoding="utf-8", newline="\n"), indent=1, sort_keys=True)


def build_pool_evaluator(seed):
    """Evaluator of one fresh pool: the reference points AND the single-step scenario set are seeded with the pool's own seed (v1 reused scenario seed 505 for every pool)."""
    cfg, ev, proto_hash = feasibility.build_evaluator(seed, integrity=True)
    if seed in cfg["evaluation"]["inspected_seeds"] or seed == cfg["evaluation"]["heldout_seed"]:
        raise SystemExit(f"seed {seed} was inspected before")
    cfg["evaluation"]["dev_seed"] = seed
    return cfg, ev, proto_hash


def cmd_evaluate(a):
    frozen = cap.verify(q1.path(FROZEN))
    audit = load_audit()
    if not audit["result"]["passed"] or frozen["context"]["pool_audit_sha256"] != sha(q1.path(AUDIT)):
        raise SystemExit("the pool audit changed or failed after freezing")
    use_native(a)
    adapter = adapters.get(q1.ADAPTER)
    evidence = load_evidence()
    evidence["spec_hash"] = frozen["spec_hash"]
    log = lambda m: print(m, flush=True)
    for seed in cap.SPEC["independent_pools"]["seeds"]:
        cfg, ev, proto_hash = build_pool_evaluator(seed)
        cfg_ppo = cfg["evaluation"]["ppo_relative"]
        pool = evidence["pools"].setdefault(str(seed), {"evaluation_protocol_hash": proto_hash, "scenario_seed": seed, "candidates": {}})
        if pool["evaluation_protocol_hash"] != proto_hash:
            raise SystemExit(f"pool {seed}: protocol hash changed; not mixing evidence")
        cat = {r["name"]: r for r in feasibility.catalogue(cfg["acceptance"])}
        flee = cat["control_no_intervention"]["objective"]
        todo = [(n, {"name": n, "kind": "llm", "source": q1.read_source(d), "objective": flee, "note": f"LLM candidate {n}, unmodified"}, False) for n, d in q1.CANDIDATES.items()]
        todo += [(n, cat[n], True) for n in CONTROLS]
        for name, entry, is_control in todo:
            if name in pool["candidates"]:
                log(f"pool {seed} {name}: done, skipped")
                continue
            t0 = time.time()
            rec = feasibility.evaluate_one(ev, entry, cfg_ppo, log)
            hist = prof = None
            if rec.get("structural_ok"):
                skill = compile_skill(entry["source"])
                hist = ev._measure(skill, entry["objective"], ev.dev(), "dev", collect_examples=False)["action_hist"]
                prof = q1.profile_of(ev, skill, adapter)
            pool["candidates"][name] = {"control": is_control, "source_sha256": source_hash(entry["source"]), "record": rec, "action_hist": hist, "profile": prof,
                                        "seconds": round(time.time() - t0, 1)}
            pool["scenario_fingerprint"] = hashlib.sha256(b"".join(state_key(s.raw) for s in ev.dev())).hexdigest()[:16]
            save_evidence(evidence)
    cmd_qualify(a)


def pools_of(evidence):
    return {int(s): {n: {"record": c["record"], "action_hist": c["action_hist"]} for n, c in p["candidates"].items()} for s, p in evidence["pools"].items()}


def cmd_qualify(a):
    cap.verify(q1.path(FROZEN))
    evidence = load_evidence()
    audit = load_audit()
    out = cap.qualify(pools_of(evidence), ROLES, audit["result"])
    for n, v in out["verdicts"].items():
        first = next(iter(evidence["pools"].values()))["candidates"][n]
        v["source_sha256"], v["control"], v["objective"] = first["source_sha256"], first["control"], first["record"]["objective"]
    evidence["qualification"] = out
    save_evidence(evidence)
    print("protocol valid:", out["protocol"]["valid"], out["protocol"]["failures"])
    for n, v in out["verdicts"].items():
        print(f"{n:28s} {'QUALIFIED' if v['qualified'] else 'not qualified':14s} {'(control)' if v['control'] else ''}")
        for f in v["failures"]:
            print(f"    fails {f}")


def cmd_report(a):
    """Tables for docs/CAPABILITY_V2.md from the stored evidence (no game): gating failures, dev effects against the controls, diagnostic evidence at commits 1, 5, 20, availability profile."""
    evidence = load_evidence()
    q = evidence["qualification"]
    print(f"protocol valid: {q['protocol']['valid']}  {q['protocol']['failures']}")
    print(f"independence: {q['independence']['passed']}")
    for seed, pool in evidence["pools"].items():
        print(f"\n== pool {seed} (scenario fingerprint {pool.get('scenario_fingerprint')})")
        eff = {n: c["record"].get("dev", {}).get("mean_effect") for n, c in pool["candidates"].items()}
        print("dev mean effect:", {n: None if v is None else round(v, 3) for n, v in eff.items()})
        for n, c in pool["candidates"].items():
            v = q["verdicts"][n]["pools"][seed]
            r = v["reported"]
            nets = {k: (round(x["policy"]["net"], 3) if x["policy"] else None, round(x["random_legal"]["net"], 3) if x["random_legal"] else None,
                        round(x["policy"]["death_ub"], 3) if x["policy"] else None) for k, x in r["commits"].items()}
            pr = c["profile"] or {}
            bins = [(b["bin"], b["available"], b["states"]) for b in pr.get("bins", [])]
            print(f"{n:26s} gating fails {[x['name'] for x in v['checks'] if not x['passed']]}")
            print(f"{'':26s} (net vs policy, net vs random, death ub) by commit {nets}")
            print(f"{'':26s} availability {None if not pr else round(pr['availability_rate'], 3)} blind spot {pr.get('blind_spot_availability')} bins {bins}  v1-persistence-rule {r['persistence_v1_rule_would_pass']}")


def cmd_register(a):
    from skillforge.skills.experimental import ExperimentalLibrary
    cap.verify(q1.path(FROZEN))
    evidence = load_evidence()
    lib = ExperimentalLibrary(q1.path(q1.LIBRARY))
    done = []
    for n, v in evidence.get("qualification", {}).get("verdicts", {}).items():
        if v["control"] or not v["qualified"] or n not in q1.CANDIDATES:
            continue
        run = q1.run_json(q1.CANDIDATES[n])
        prov = {"provider": run.get("provider"), "origin_of_run": run.get("origin"), "run_id": run.get("run_id"), "config_hash": run.get("config_hash"), "candidate": n,
                "candidate_dir": q1.CANDIDATES[n], "agents": run.get("agents")}
        done.append(lib.register_experimental(q1.read_source(q1.CANDIDATES[n]), f"capability_v2_{n}", f"capability_v2 candidate {n}", v["objective"], v, prov)["skill_id"])
    if not done:
        print("no candidate qualified under capability_v2: nothing registered")
        return
    m = lib.snapshot()
    print(f"registered {done}; experimental manifest {m['manifest_hash']} in {q1.LIBRARY}/manifests/experimental_{m['manifest_hash']}.json")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn, native in (("audit", cmd_audit, True), ("freeze", cmd_freeze, False), ("evaluate", cmd_evaluate, True), ("qualify", cmd_qualify, False), ("report", cmd_report, False), ("register", cmd_register, False)):
        s = sub.add_parser(name)
        if native:
            s.add_argument("--native-library")
        s.set_defaults(fn=fn)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
