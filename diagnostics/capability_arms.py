"""Prepare the capability_v1 experiment arms and print their training and fresh-evaluation commands. NOTHING is trained or evaluated here.

    python -m diagnostics.capability_arms --prepare-b1                                      # B1 manifest (flee-only positive control); adds one manifest file only
    python -m diagnostics.capability_arms --experimental-manifest runs/experimental_library/manifests/experimental_<hash>.json \\
                                          --decoy-manifest runs/exp_capability/decoy_library/manifests/nonproduction_<hash>.json

Arms (the letters are this experiment's; they are NOT the timer arms C/D of diagnostics/hybrid_pilot.py):
    A        standard MaskablePPO, 5 primitive actions                    EXISTING runs/speedrun_1M_maskstationary_seed{1,2,3} (reused; hashes checked below)
    B1       hybrid, hand-written flee-only skill (positive control)       5 + 1 actions; production = false, diagnostic origin
    C        hybrid, the qualified experimental capability skills          5 + N actions; tier experimental; needs allow_experimental AND allow_non_production
    C_info   standard actions + one availability bit per C skill           5 actions; INFORMATION control: what the C policy could infer from availability, as features
    C_decoy  hybrid, decoy of the C skills (same availability, neutral action)  5 + N actions; ACTION-CONTENT control (see diagnostics/make_decoy.py)
Every arm has the same reward (speedrun), network, PPO hyperparameters (the reference run's own config), seeds, primitive-step budget and evaluation suites. The skill-controller clone
is excluded from every arm. Arms differ only in hybrid.* keys (asserted). Differences that remain are listed in docs/CAPABILITY_V1.md section 6."""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from diagnostics import hybrid_pilot as hp                                   # noqa: E402
from skillforge import config as C                                           # noqa: E402

A_RUNS = "runs/speedrun_1M_maskstationary_seed{seed}"
DIAG_LIB = hp.LIB_DIR
EXP_LIB = "runs/experimental_library"
DECOY_LIB = "runs/exp_capability/decoy_library"
PREFIX = "capv1"
ARMS = {
    "B1": {"lib": DIAG_LIB, "kind": "b1", "experimental": False, "availability_only": False},
    "C": {"lib": EXP_LIB, "kind": "experimental", "experimental": True, "availability_only": False},
    "C_info": {"lib": EXP_LIB, "kind": "experimental", "experimental": True, "availability_only": True},
    "C_decoy": {"lib": DECOY_LIB, "kind": "decoy", "experimental": False, "availability_only": False},
}


def prepare_b1():
    """Manifest of the diagnostic library with ONLY the flee-within-3 skill. Adds a manifest file; the library and the existing manifests are untouched."""
    from skillforge.skills.library import Library
    lib = Library(os.path.join(ROOT, DIAG_LIB))
    rec, _ = lib.get("diag_001")
    if rec["name"] != "diagnostic_flee_within_3":
        raise SystemExit(f"diag_001 is {rec['name']!r}, expected the flee-within-3 diagnostic")
    return lib.snapshot(enabled=["diag_001"], allow_non_llm=True)


def b1_manifest_path():
    m = prepare_b1()
    return m, f"{DIAG_LIB}/manifests/nonproduction_{m['manifest_hash']}.json"


def arm_sets(arm, manifest_path, timesteps, seed, base):
    spec = ARMS[arm]
    sets = dict(base, **{"reward.objective": "speedrun", "mask.mode": "stationary", "train.total_timesteps": timesteps, "train.seed": seed,
                         "hybrid.manifest": manifest_path, "hybrid.library": spec["lib"], "hybrid.allow_non_production": True})
    if spec["experimental"]:
        sets["hybrid.allow_experimental"] = True
    if spec["availability_only"]:
        sets["hybrid.availability_only"] = True
    return sets


def resolve(arm, manifest_path, timesteps, seed, base):
    sets = [f"{k}={hp.toml_value(v)}" for k, v in arm_sets(arm, manifest_path, timesteps, seed, base).items()]
    return C.load_config(None, sets), sets


def standard_config(timesteps, seed, base):
    sets = [f"{k}={hp.toml_value(v)}" for k, v in dict(base, **{"reward.objective": "speedrun", "mask.mode": "stationary", "train.total_timesteps": timesteps, "train.seed": seed}).items()]
    return C.load_config(None, sets)


def verify_arms(cfgs):
    """Arms differ only in hybrid.* keys (manifest, library, allow flags, availability_only); reward, network, PPO, eval and seeds are identical."""
    flats = {a: hp.flatten(c) for a, c in cfgs.items()}
    keys = set().union(*flats.values())
    diffs = {k for k in keys if len({json.dumps(f.get(k)) for f in flats.values()}) > 1}
    bad = {k for k in diffs if not k.startswith("hybrid.")}
    if bad:
        raise SystemExit(f"arms are not matched: unexpected differences {sorted(bad)}")
    return sorted(diffs)


def main(argv=None):
    global PREFIX
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--prepare-b1", action="store_true")
    ap.add_argument("--experimental-manifest")
    ap.add_argument("--decoy-manifest")
    ap.add_argument("--decoy-library", default=DECOY_LIB, help="library directory of the decoy manifest (capability_v2: runs/exp_capability_v2/decoy_library)")
    ap.add_argument("--prefix", default=PREFIX, help="run-name prefix (capv1 or capv2)")
    ap.add_argument("--timesteps", type=int, default=1000000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    a = ap.parse_args(argv)
    PREFIX = a.prefix
    ARMS["C_decoy"] = dict(ARMS["C_decoy"], lib=a.decoy_library)
    base = hp.reference_overrides()
    manifests = {}
    if a.prepare_b1 or os.path.exists(os.path.join(ROOT, DIAG_LIB, "library.json")):
        m, p = b1_manifest_path()
        manifests["B1"] = p
        print(f"B1 manifest {m['manifest_hash'][:12]}: {[r['name'] for r in m['skills']]} (production = {m['production']}, action space {m['action_space_size']})")
    if a.experimental_manifest:
        manifests["C"] = manifests["C_info"] = a.experimental_manifest
    if a.decoy_manifest:
        manifests["C_decoy"] = a.decoy_manifest
    # the existing A runs are the standard arm: the config built here must reproduce their training hash
    cfg_a = standard_config(a.timesteps, 1, base)
    a_meta = json.load(open(os.path.join(ROOT, A_RUNS.format(seed=1), "meta.json"), encoding="utf-8"))
    same = C.training_hash(cfg_a) == a_meta["training_hash"]
    print(f"arm A: reuse {A_RUNS.format(seed='{1,2,3}')}; config reproduces training hash {a_meta['training_hash']}: {same}")
    if not same:
        raise SystemExit("the standard config no longer reproduces the existing A runs; do not reuse them")
    cfgs = {"A": cfg_a}
    for arm, p in manifests.items():
        cfgs[arm] = resolve(arm, p, a.timesteps, 1, base)[0]
    print(f"arms matched: they differ only in {verify_arms(cfgs)}\n")
    py = r".\.venv\Scripts\python.exe"
    for arm in ARMS:
        if arm not in manifests:
            need = {"C": "--experimental-manifest (needs a qualified skill, capability_v1 or capability_v2)", "C_info": "--experimental-manifest", "C_decoy": "--decoy-manifest (diagnostics/make_decoy.py or make_decoy_v2.py)"}[arm]
            print(f"# arm {arm}: NOT READY, needs {need}")
            continue
        for seed in a.seeds:
            _, sets = resolve(arm, manifests[arm], a.timesteps, seed, base)
            args = " ".join(f"--set '{s}'" for s in sets)
            print(f"{py} -m skillforge.train --name {PREFIX}_{arm}_s{seed} {args}")
    print("\n# fresh evaluation (protocol hybrid_eval_v1; seeds 11101/11102; add --native-library PATH to avoid the shared DLL):")
    for arm in manifests:
        runs = " ".join(f"runs/{PREFIX}_{arm}_s{s}" for s in a.seeds)
        print(f"{py} -m diagnostics.fresh_eval evaluate {' '.join(A_RUNS.format(seed=s) for s in a.seeds)} {runs} --reference controller --out runs/fresh_eval/{PREFIX}_{arm}")
    print(f"# then: {py} -m diagnostics.fresh_eval compare runs/fresh_eval/{PREFIX}_<arm> --a speedrun_1M_maskstationary --b {PREFIX}_<arm>_s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
