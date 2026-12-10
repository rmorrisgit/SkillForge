"""Build and VERIFY decoys for capability_v2 (arm C_decoy). Nothing is trained. See docs/CAPABILITY_V2.md section 6.

    python -m diagnostics.make_decoy_v2 [--candidates NAME=DIR ...] [--experimental-library runs/experimental_library] [--no-pcf] [--native-library PATH]

capability_v1's decoy replaced every returned action by keep-going and was verified only for availability and for losing the single-step capability. For `0_s4` that decoy still beat
random-legal by 0.27 in its 21 gated states: keep-going is not strategically neutral in the states a gate selects. capability_v2 therefore
  * matches availability EXACTLY: the action is replaced only where the original's action is legal; where it is illegal the original expression is kept, so the decoy is masked in
    exactly the states where the original is masked (usable set equality, and applicable set equality, are required, not a 0.99 overlap). The number of skills, hence the action-space
    dimension (5 + N) and the mask length, is unchanged.
  * tries each neutral action of the adapter (`neutral_actions()`: keep-going, a hashed legal action) in order and accepts the first that passes EVERY check on EVERY fresh pool:
      availability_exact         usable and applicable state sets identical to the original's
      capability_removed         the decoy fails objective_effect and margin_over_random of the single-step evaluation
      strategic_neutral          at commit 1 (one selection, what PPO does) the net benefit versus the reference policy has a confidence interval that contains 0 and the death-increase upper
                                 bound is <= the frozen safety bound; i.e. no detectable benefit and no detectable harm
    Commits 5 and 20 are reported only.
  * a decoy library is written (diagnostic origin, production = false) only for REGISTERED experimental skills and only when every one has a verified decoy."""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from diagnostics import feasibility, qualify_capability as q1, qualify_capability_v2 as q2     # noqa: E402
from skillforge import adapters                                                                 # noqa: E402
from skillforge.discovery import capability_v2 as cap                                           # noqa: E402
from skillforge.skills.runtime import compile_skill                                             # noqa: E402

OUT = "runs/exp_capability_v2"
DECOY_LIB = f"{OUT}/decoy_library"


def run_sets(ev, skill):
    usable, applicable, actions = set(), set(), {}
    for s in ev.dev():
        r = skill.run(ev._state(s), ev.ev["step_budget"])
        if r.applicable:
            applicable.add(s.index)
        if r.usable:
            usable.add(s.index)
            actions[s.index] = r.action
    return usable, applicable, actions


def verify_one(ev, cfg, name, source, dsrc, objective, neutral, pcf):
    orig, decoy = compile_skill(source), compile_skill(dsrc)
    u0, a0, act0 = run_sets(ev, orig)
    u1, a1, act1 = run_sets(ev, decoy)
    m = ev._measure(decoy, objective, ev.dev(), "dev", collect_examples=False)
    reqs = {r["name"].split(":", 1)[1]: r for r in ev._behaviour_requirements(m, objective, "dev")}
    both = u0 & u1
    out = {"neutral": neutral, "usable_original": len(u0), "usable_decoy": len(u1), "applicable_original": len(a0), "applicable_decoy": len(a1),
           "availability_exact": u0 == u1 and a0 == a1, "action_agreement": (sum(act0[i] == act1[i] for i in both) / len(both)) if both else None, "decoy_action_hist": m["action_hist"],
           "decoy_mean_effect": m["mean_effect"], "decoy_margin_over_random": None if m["mean_effect"] is None else m["mean_effect"] - m["mean_effect_random_legal"],
           "capability_removed": not reqs["objective_effect"]["passed"] and not reqs["margin_over_random"]["passed"]}
    out["strategic_neutral"] = None
    if pcf:
        rec = feasibility.evaluate_one(ev, {"name": f"decoy_{name}_{neutral}", "kind": "control", "source": dsrc, "objective": objective, "note": "decoy"}, cfg["evaluation"]["ppo_relative"],
                                       lambda m: None)
        refs = ((rec.get("pcf") or {}).get("references") or {}).get(cap.SPEC["primary_reference"]) or {}
        cells = {c: ((refs.get("cells") or {}).get(str(c), {}).get("policy", {}) or {}).get("240") for c in (1, 5, 20)}
        out["behaviour"] = {str(c): v for c, v in cells.items()}
        c1 = cells[1]
        ub = cap.SPEC["safety"]["max_death_increase_upper_bound"]
        out["strategic_neutral"] = bool(c1 and c1["net_lb"] <= 0 <= c1["net_hi"] and c1["death_ub"] <= ub)
    out["ok"] = bool(out["availability_exact"] and out["capability_removed"] and out["strategic_neutral"])         # without --pcf neutrality is unverified, so never ok
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--experimental-library", default=q1.LIBRARY)
    ap.add_argument("--candidates", nargs="*", default=[], help="NAME=DIR: verify decoys of these unregistered candidates (no decoy library is written for them)")
    ap.add_argument("--no-pcf", action="store_true", help="skip the strategic-neutrality check (a decoy is then never accepted for writing)")
    ap.add_argument("--native-library")
    a = ap.parse_args(argv)
    q2.use_native(a)
    cap.verify(q1.path(q2.FROZEN))
    adapter = adapters.get(q1.ADAPTER)
    neutrals = adapter.neutral_actions()
    evs = {}
    for seed in cap.SPEC["independent_pools"]["seeds"]:
        cfg, ev, _ = q2.build_pool_evaluator(seed)
        evs[seed] = (cfg, ev)
    flee = {r["name"]: r for r in feasibility.catalogue(next(iter(evs.values()))[0]["acceptance"])}["control_no_intervention"]["objective"]
    from skillforge.skills.experimental import ExperimentalLibrary
    lib = ExperimentalLibrary(q1.path(a.experimental_library))
    items, registered = [], set()
    for e in lib.skills():
        rec, src = lib.get(e["skill_id"])
        items.append((e["name"], src, rec.get("objective") or flee))
        registered.add(e["name"])
    for item in a.candidates:
        k, v = item.split("=", 1)
        items.append((k, q1.read_source(v), flee))
    if not items:
        raise SystemExit("no skills: the experimental library is empty; pass --candidates NAME=DIR to verify decoys of unregistered candidates")
    report = {"pools": list(evs), "skills": {}, "written": False}
    chosen = {}
    for name, src, obj in items:
        tried = []
        for neutral, template in neutrals.items():
            dsrc, n = cap.decoy_source(src, template)
            per_pool = {str(seed): verify_one(ev, cfg, name, src, dsrc, obj, neutral, not a.no_pcf) for seed, (cfg, ev) in evs.items()}
            ok = n > 0 and all(v["ok"] for v in per_pool.values())
            tried.append({"neutral": neutral, "returns_replaced": n, "ok": ok, "pools": per_pool})
            print(json.dumps({"skill": name, "neutral": neutral, "ok": ok, "pools": {s: {k: v[k] for k in ("availability_exact", "capability_removed", "strategic_neutral", "decoy_margin_over_random")} for s, v in per_pool.items()}}), flush=True)
            if ok:
                chosen[name] = (neutral, dsrc)
                break
        report["skills"][name] = {"verified": name in chosen, "chosen_neutral": chosen.get(name, (None,))[0], "tried": tried}
    registered_items = [n for n, _, _ in items if n in registered]
    if registered_items and all(n in chosen for n in registered_items):
        from skillforge.skills.diagnostic import build_diagnostic_library
        _, m = build_diagnostic_library(q1.path(DECOY_LIB), [(f"decoy_{n}", f"DECOY of {n} ({chosen[n][0]}): exact availability, verified neutral action (capability_v2 control)", chosen[n][1])
                                                              for n in registered_items], note="decoy of experimental capability skills (diagnostics/make_decoy_v2.py); not discovered, not accepted")
        report["written"], report["manifest_hash"] = True, m["manifest_hash"]
        print(f"decoy library written: {DECOY_LIB}/manifests/nonproduction_{m['manifest_hash']}.json")
    elif registered_items:
        print("a registered skill has no verified decoy: the decoy library was NOT written")
    os.makedirs(q1.path(OUT), exist_ok=True)
    json.dump(report, open(q1.path(f"{OUT}/decoy_verification.json"), "w", encoding="utf-8"), indent=1, sort_keys=True)


if __name__ == "__main__":
    main()
