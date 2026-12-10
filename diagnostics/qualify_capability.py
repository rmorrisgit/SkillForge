"""capability_v1: freeze the methodology, evaluate candidate skills on two independent development pools, qualify them, and register the qualified ones in the
EXPERIMENTAL library. Nothing here trains PPO, calls an LLM, touches a confirmatory seed, a frozen protocol file or the production library.

    python -m diagnostics.qualify_capability freeze
    python -m diagnostics.qualify_capability evaluate [--candidates NAME=DIR ...] [--no-controls] [--native-library PATH]
    python -m diagnostics.qualify_capability qualify          (re-derive verdicts from stored evidence; no game)
    python -m diagnostics.qualify_capability register         (qualified candidates only; runs/experimental_library; prints the manifest)

Order matters: `evaluate` refuses to run unless the specification was frozen (`freeze`) and still equals the code. Candidate sources are used exactly as the LLM wrote them
(never edited). Hand-written controls are evaluated through the same criteria to show that they reject what they should; they are never registered."""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from diagnostics import feasibility                                              # noqa: E402
from skillforge import adapters                                                  # noqa: E402
from skillforge.discovery import capability                                      # noqa: E402
from skillforge.skills.runtime import compile_skill, source_hash                 # noqa: E402

FROZEN = "runs/protocol_capability_v1.json"
EVIDENCE = "runs/diagnostics/capability_v1.json"
LIBRARY = "runs/experimental_library"
ADAPTER = "pacman"
CANDIDATES = {
    "0_s16": "runs/exp_search_p3/independent/s1/discovery/20261208-153919-96b43b/candidates/0_s16",
    "0_s7": "runs/exp_search_p3/independent_opt/s1/discovery/20261208-154354-a7eace/candidates/0_s7",
    "0_s4": "runs/exp_search_p3_decl/independent_opt_required/s1/discovery/20261208-204320-4fb95d/candidates/0_s4",
}
CONTROLS = ["control_random_legal", "control_keep_going", "diag_greedy_flee_within3", "diag_greedy_flee_all"]


def path(p):
    return p if os.path.isabs(p) else os.path.join(ROOT, p)


def read_source(candidate_dir):
    with open(os.path.join(path(candidate_dir), "skill.py"), encoding="utf-8", newline="") as f:
        return f.read()


def run_json(candidate_dir):
    return json.load(open(os.path.join(path(candidate_dir), "..", "..", "run.json"), encoding="utf-8"))


def load_evidence():
    p = path(EVIDENCE)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {"spec_hash": capability.spec_hash(), "pools": {}}


def save_evidence(ev):
    p = path(EVIDENCE)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        json.dump(ev, f, indent=1, sort_keys=True)


def profile_of(ev, skill, adapter):
    """Where does the skill apply? Availability by the intensity of the declared situation (adapter), plus the exact-value table. Development states only."""
    cap = adapter.capability_profile()
    samples, by_value = [], {}
    for s in ev.dev():
        r = skill.run(ev._state(s), ev.ev["step_budget"])
        v = adapter.situation_intensity(ev.facts(s))
        samples.append((v, bool(r.usable)))
        if v is not None:
            n, u = by_value.get(str(v), [0, 0])
            by_value[str(v)] = [n + 1, u + bool(r.usable)]
    prof = capability.applicability_profile(samples, cap["bins"])
    prof["by_value"] = dict(sorted(by_value.items(), key=lambda kv: int(kv[0])))
    prof["intensity"], prof["severe"] = cap["intensity"], cap["severe"]
    prof["blind_spot_availability"] = capability.blind_spot(prof, cap["severe_bins"])
    prof["availability_rate"] = sum(u for _, u in samples) / len(samples)
    return prof


def cmd_freeze(a):
    cfg, ev, proto_hash = feasibility.build_evaluator(capability.SPEC["independent_pools"]["seeds"][0], integrity=True)
    frozen = json.load(open(path(feasibility.PROTOCOL), encoding="utf-8"))
    body = capability.freeze(path(FROZEN), {"evaluation_protocol_hash_with_protocol3_options": proto_hash, "frozen_ppo_relative_protocol_hash": frozen["protocol_hash"],
                                            "note": "frozen BEFORE any candidate was evaluated under capability_v1"})
    print(f"capability_v1 spec_hash {body['spec_hash']} frozen in {FROZEN}; evaluation protocol (protocol-3 options) {body['context']['evaluation_protocol_hash_with_protocol3_options']}")


def cmd_evaluate(a):
    frozen = capability.verify(path(FROZEN))
    if a.native_library:
        import pacman_gym.env as pgenv
        pgenv.LIB = os.path.abspath(a.native_library)
    adapter = adapters.get(ADAPTER)
    cands = dict(CANDIDATES)
    for item in a.candidates or []:
        k, v = item.split("=", 1)
        cands[k] = v
    evidence = load_evidence()
    evidence["spec_hash"] = frozen["spec_hash"]
    log = lambda m: print(m, flush=True)
    for seed in capability.SPEC["independent_pools"]["seeds"]:
        cfg, ev, proto_hash = feasibility.build_evaluator(seed, integrity=True)
        cfg_ppo = cfg["evaluation"]["ppo_relative"]
        pool = evidence["pools"].setdefault(str(seed), {"evaluation_protocol_hash": proto_hash, "candidates": {}})
        if pool["evaluation_protocol_hash"] != proto_hash:
            raise SystemExit(f"pool {seed}: protocol hash changed ({pool['evaluation_protocol_hash']} -> {proto_hash}); not mixing evidence")
        cat = {r["name"]: r for r in feasibility.catalogue(cfg["acceptance"])}
        flee = cat["control_no_intervention"]["objective"]
        todo = [(n, {"name": n, "kind": "llm", "source": read_source(d), "objective": flee, "note": f"LLM candidate {n}, unmodified"}, False) for n, d in cands.items()]
        if not a.no_controls:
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
                prof = profile_of(ev, skill, adapter)
            pool["candidates"][name] = {"control": is_control, "source_sha256": source_hash(entry["source"]), "record": rec, "action_hist": hist, "profile": prof,
                                        "seconds": round(time.time() - t0, 1)}
            save_evidence(evidence)
    cmd_qualify(a)


def verdicts(evidence):
    names = sorted({n for p in evidence["pools"].values() for n in p["candidates"]})
    out = {}
    for n in names:
        pools = {int(s): p["candidates"][n] for s, p in evidence["pools"].items() if n in p["candidates"]}
        q = capability.qualify({s: {"record": c["record"], "action_hist": c["action_hist"]} for s, c in pools.items()})
        first = next(iter(pools.values()))
        q["source_sha256"], q["control"], q["objective"] = first["source_sha256"], first["control"], first["record"]["objective"]
        out[n] = q
    return out


def cmd_qualify(a):
    capability.verify(path(FROZEN))
    evidence = load_evidence()
    evidence["qualification"] = verdicts(evidence)
    save_evidence(evidence)
    for n, q in evidence["qualification"].items():
        print(f"{n:28s} {'QUALIFIED' if q['qualified'] else 'not qualified':14s} {'(control)' if q['control'] else ''}")
        for f in q["failures"]:
            print(f"    fails {f}")


def cmd_register(a):
    from skillforge.skills.experimental import ExperimentalLibrary
    capability.verify(path(FROZEN))
    evidence = load_evidence()
    lib = ExperimentalLibrary(path(LIBRARY))
    done = []
    for n, q in evidence.get("qualification", {}).items():
        if q["control"] or not q["qualified"] or n not in CANDIDATES:
            continue
        run = run_json(CANDIDATES[n])
        provenance = {"provider": run.get("provider"), "origin_of_run": run.get("origin"), "run_id": run.get("run_id"), "config_hash": run.get("config_hash"),
                      "candidate": n, "candidate_dir": CANDIDATES[n], "agents": run.get("agents")}
        done.append(lib.register_experimental(read_source(CANDIDATES[n]), f"capability_{n}", f"capability_v1 candidate {n}", q["objective"], q, provenance)["skill_id"])
    if not done:
        print("no candidate qualified under capability_v1: nothing registered, no experimental library written")
        return
    m = lib.snapshot()
    print(f"registered {done}; experimental manifest {m['manifest_hash']} (tier {m['tier']}, production {m['production']}) in {LIBRARY}/manifests/experimental_{m['manifest_hash']}.json")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("freeze").set_defaults(fn=cmd_freeze)
    e = sub.add_parser("evaluate")
    e.add_argument("--candidates", nargs="*", help="extra NAME=DIR candidates (a directory with skill.py inside discovery/<run>/candidates/)")
    e.add_argument("--no-controls", action="store_true")
    e.add_argument("--native-library")
    e.set_defaults(fn=cmd_evaluate)
    sub.add_parser("qualify").set_defaults(fn=cmd_qualify)
    sub.add_parser("register").set_defaults(fn=cmd_register)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
