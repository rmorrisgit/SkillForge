"""Build and VERIFY the decoy of capability skills (arm C_decoy of docs/CAPABILITY_V1.md). Nothing is trained.

    python -m diagnostics.make_decoy --experimental-library runs/experimental_library [--candidates NAME=DIR ...] [--pcf] [--native-library PATH]

A decoy keeps a skill's control flow, so it is available in exactly the same states, but every action it returns is replaced by the environment's neutral action (the adapter's
capability_profile()["neutral_action"]; Pac-Man: NOOP, keep going). It controls for "the availability pattern (gating) of the skill" versus "what the skill DOES": a C_decoy run
that matches C would mean that the policy used the gating, not the capability.

The decoy is NOT assumed to be neutral. Before the decoy library is written this script measures, on the first frozen development pool:
  availability   Jaccard of the usable-state sets of the original and the decoy (required >= 0.99)
  capability     the decoy must FAIL the single-step capability requirements objective_effect and margin_over_random (the capability is gone)
  action         share of available states where the decoy's action equals the original's (reported), and the decoy's action histogram
  behaviour      (--pcf) net benefit and death increase of the decoy at commits 1 and 20, from the same replay machinery as qualification (reported; a decoy that helps or harms is not neutral)
The decoy library is written once (diagnostic origin, production = false) only if availability and capability checks pass."""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from diagnostics import feasibility, qualify_capability as qc                 # noqa: E402
from skillforge import adapters                                               # noqa: E402
from skillforge.discovery import capability                                   # noqa: E402
from skillforge.skills.runtime import compile_skill                           # noqa: E402

OUT = "runs/exp_capability"
DECOY_LIB = f"{OUT}/decoy_library"
MIN_JACCARD = 0.99


def usable_set(ev, skill):
    out, actions = set(), {}
    for s in ev.dev():
        r = skill.run(ev._state(s), ev.ev["step_budget"])
        if r.usable:
            out.add(s.index)
            actions[s.index] = r.action
    return out, actions


def verify_decoy(ev, adapter, name, source, objective, pcf=False, cfg_ppo=None):
    neutral = adapter.capability_profile()["neutral_action"]
    dsrc, changed = capability.decoy_source(source, neutral)
    orig, decoy = compile_skill(source), compile_skill(dsrc)
    a_set, a_act = usable_set(ev, orig)
    d_set, d_act = usable_set(ev, decoy)
    both = a_set & d_set
    m = ev._measure(decoy, objective, ev.dev(), "dev", collect_examples=False)
    reqs = {r["name"].split(":", 1)[1]: r for r in ev._behaviour_requirements(m, objective, "dev")}
    out = {"name": name, "returns_replaced": changed, "neutral_action": neutral,
           "availability_original": len(a_set), "availability_decoy": len(d_set), "availability_jaccard": capability.jaccard(a_set, d_set),
           "action_agreement": (sum(a_act[i] == d_act[i] for i in both) / len(both)) if both else None, "decoy_action_hist": m["action_hist"],
           "decoy_mean_effect": m["mean_effect"], "decoy_margin_over_random": None if m["mean_effect"] is None else m["mean_effect"] - m["mean_effect_random_legal"],
           "capability_requirements_failed": [n for n in ("objective_effect", "margin_over_random") if not reqs[n]["passed"]]}
    out["availability_ok"] = out["availability_jaccard"] >= MIN_JACCARD and changed > 0
    out["capability_removed"] = out["capability_requirements_failed"] == ["objective_effect", "margin_over_random"]
    out["ok"] = out["availability_ok"] and out["capability_removed"]
    if pcf:
        rec = feasibility.evaluate_one(ev, {"name": f"decoy_{name}", "kind": "control", "source": dsrc, "objective": objective, "note": "decoy"}, cfg_ppo, lambda m: None)
        cells = {str(c): (((rec.get("pcf") or {}).get("references") or {}).get("speedrun_ppo", {}).get("cells", {}).get(str(c), {}).get("policy", {}) or {}).get("240")
                 for c in (1, 20)}
        out["decoy_behaviour"] = cells
    return out, dsrc


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--experimental-library", default=qc.LIBRARY)
    ap.add_argument("--candidates", nargs="*", default=[], help="NAME=DIR: build and verify decoys of these (unregistered) candidates; the decoy library is NOT written for them")
    ap.add_argument("--pcf", action="store_true")
    ap.add_argument("--native-library")
    a = ap.parse_args(argv)
    if a.native_library:
        import pacman_gym.env as pgenv
        pgenv.LIB = os.path.abspath(a.native_library)
    capability.verify(qc.path(qc.FROZEN))
    adapter = adapters.get(qc.ADAPTER)
    seed = capability.SPEC["independent_pools"]["seeds"][0]
    cfg, ev, _ = feasibility.build_evaluator(seed, integrity=True)
    flee = {r["name"]: r for r in feasibility.catalogue(cfg["acceptance"])}["control_no_intervention"]["objective"]
    items, registered = [], []
    from skillforge.skills.experimental import ExperimentalLibrary
    lib = ExperimentalLibrary(qc.path(a.experimental_library))
    for e in lib.skills():
        rec, src = lib.get(e["skill_id"])
        items.append((e["name"], src, rec.get("objective") or flee))
        registered.append(e["name"])
    for item in a.candidates:
        k, v = item.split("=", 1)
        items.append((k, qc.read_source(v), flee))
    if not items:
        raise SystemExit("no skills: the experimental library is empty (no candidate qualified); pass --candidates NAME=DIR to verify the transform on unregistered candidates")
    report, decoys = {"pool": seed, "min_jaccard": MIN_JACCARD, "skills": {}}, []
    for name, src, obj in items:
        out, dsrc = verify_decoy(ev, adapter, name, src, obj, a.pcf, cfg["evaluation"]["ppo_relative"])
        report["skills"][name] = out
        print(json.dumps({k: v for k, v in out.items() if k != "decoy_behaviour"}), flush=True)
        if name in registered:
            decoys.append((f"decoy_{name}", f"DECOY of {name}: same availability, neutral action (capability_v1 control)", dsrc, out["ok"]))
    report["written"] = False
    if decoys and all(d[3] for d in decoys):
        from skillforge.skills.diagnostic import build_diagnostic_library
        _, m = build_diagnostic_library(qc.path(DECOY_LIB), [d[:3] for d in decoys], note="decoy of experimental capability skills (diagnostics/make_decoy.py); not discovered, not accepted")
        report["written"], report["manifest_hash"] = True, m["manifest_hash"]
        print(f"decoy library written: {DECOY_LIB}/manifests/nonproduction_{m['manifest_hash']}.json")
    elif decoys:
        print("a decoy failed verification: the decoy library was NOT written")
    os.makedirs(qc.path(OUT), exist_ok=True)
    json.dump(report, open(qc.path(f"{OUT}/decoy_verification.json"), "w", encoding="utf-8"), indent=1, sort_keys=True)


if __name__ == "__main__":
    main()
