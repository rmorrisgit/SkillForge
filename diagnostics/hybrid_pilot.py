"""Prepare the controlled hybrid-PPO positive-control pilot (docs/HYBRID_PILOT.md). Nothing is trained here.

    python -m diagnostics.hybrid_pilot --prepare                        # writes the diagnostic skill library + manifest, checks the four arms are matched, prints commands
    python -m diagnostics.hybrid_pilot --prepare --timesteps 1000000 --seeds 1 2 3

Four arms, identical in everything except what is listed:
    A standard           MaskablePPO, primitive actions only
    B hybrid             MaskablePPO over 5 primitives + the diagnostic skills (one skill selection = one primitive step)
    C standard + timers  A, with the engine timing facts the skill API exposes added to the observation (features.timers = true)
    D hybrid + timers    B with the same added observation
All four use the SPEEDRUN reward objective explicitly, the same network, PPO hyperparameters (taken from the reference speedrun run's own config.json), seeds, primitive-step
budget (STEPS_PER_SELECTION = 1) and the same evaluation suites. The skills are HAND-WRITTEN DIAGNOSTICS (origin "diagnostic", manifest production = false). They are positive
controls for the pipeline, never discovered production skills; a discovered skill replaces them by pointing hybrid.manifest at a production manifest.

Limits that remain (documented, not removed): the hybrid policy's output layer is larger, so the networks are not identical; a skill's availability mask is information the
standard policy does not have (B - A mixes skill actions with that information; D - C holds the timing information fixed; C - A is the effect of timing alone); the skill
availability can also reveal privileged state (maze distances, ghost modes) that features_v2 does not encode, which is why the timer arms are a control and not a cure."""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from skillforge import config as C                                          # noqa: E402

REFERENCE_RUN = "runs/speedrun_1M_maskstationary_seed2"
ARMS = {"A_standard": {"hybrid": False, "timers": False}, "B_hybrid": {"hybrid": True, "timers": False},
        "C_standard_timers": {"hybrid": False, "timers": True}, "D_hybrid_timers": {"hybrid": True, "timers": True}}
LIB_DIR = "runs/exp_hybrid/diagnostic_library"
FLEE_REACH = ("def skill(state):\n    here = state.player.tile\n    ghosts = tuple(g.tile for g in state.ghosts if g.dangerous)\n    if not ghosts:\n        return None\n"
              "    grid = distance_map(state, ghosts)\n    d = grid[here[1]][here[0]]\n    if d < 0 or d > 3:\n        return None\n    best = None\n"
              "    for action, tile in moves(state, here):\n        v = grid[tile[1]][tile[0]]\n        if v >= 0 and (best is None or v > best[0]):\n            best = (v, action)\n"
              "    return best[1] if best else None\n")


def diagnostic_entries(names):
    from skillforge.discovery import mock
    table = {"flee3": ("diagnostic_flee_within_3", "HAND-WRITTEN DIAGNOSTIC: step away from a dangerous ghost within 3 maze steps", FLEE_REACH),
             "controller": ("diagnostic_controller_clone", "HAND-WRITTEN DIAGNOSTIC: the pathfinding controller as a skill", mock.V4_AVOIDS_GHOSTS)}
    return [table[n] for n in names]


def flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        out.update(flatten(v, f"{prefix}{k}.") if isinstance(v, dict) else {f"{prefix}{k}": v})
    return out


def reference_overrides(run_dir=REFERENCE_RUN):
    """`--set` overrides that make configs/default.toml match the reference run's own resolved config (ppo, policy, env, reward, normalize, mask, eval)."""
    ref = flatten(json.load(open(os.path.join(ROOT, run_dir, "config.json"), encoding="utf-8")))
    base = flatten(C.load_config(None, []))
    skip = ("train.seed", "train.total_timesteps", "hybrid.", "features.", "reward.weights", "reward.objective")
    return {k: v for k, v in ref.items() if k in base and base[k] != v and not k.startswith(skip) and isinstance(v, (int, float, bool, str)) and not isinstance(v, list)}


def toml_value(v):
    return json.dumps(v) if isinstance(v, str) else ("true" if v is True else "false" if v is False else repr(v))


def arm_sets(arm, manifest_path, library, timesteps, seed, base):
    spec = ARMS[arm]
    sets = dict(base, **{"reward.objective": "speedrun", "mask.mode": "stationary", "train.total_timesteps": timesteps, "train.seed": seed})
    if spec["timers"]:
        sets["features.timers"] = True
    if spec["hybrid"]:
        sets.update({"hybrid.manifest": manifest_path, "hybrid.library": library, "hybrid.allow_non_production": True})
    return sets


def resolve(arm, manifest_path, library, timesteps, seed, base):
    sets = [f"{k}={toml_value(v)}" for k, v in arm_sets(arm, manifest_path, library, timesteps, seed, base).items()]
    return C.load_config(None, sets), sets


def verify_matched(cfgs):
    """Assert that the four resolved configs differ only in hybrid.* and features.timers (and, for the speedrun reward, that the weights are the preset's)."""
    flats = {a: flatten(c) for a, c in cfgs.items()}
    keys = set().union(*flats.values())
    diffs = {k for k in keys if len({json.dumps(f.get(k)) for f in flats.values()}) > 1}
    allowed = {k for k in diffs if k.startswith("hybrid.") or k == "features.timers"}
    if diffs - allowed:
        raise SystemExit(f"arms are not matched: unexpected differences {sorted(diffs - allowed)}")
    for a, c in cfgs.items():
        if c["reward"]["objective"] != "speedrun":
            raise SystemExit(f"{a}: the reward objective is {c['reward']['objective']!r}, not speedrun")
    weights = {json.dumps(c["reward"]["weights"], sort_keys=True) for c in cfgs.values()}
    if len(weights) != 1:
        raise SystemExit("reward weights differ between arms")
    return sorted(allowed)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--prepare", action="store_true", help="write the diagnostic library and manifest (once)")
    ap.add_argument("--timesteps", type=int, default=1000000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--skills", nargs="+", default=["flee3", "controller"], choices=["flee3", "controller"])
    ap.add_argument("--root", default="runs/exp_hybrid")
    a = ap.parse_args(argv)
    from skillforge.skills.diagnostic import build_diagnostic_library
    lib_dir = os.path.join(ROOT, LIB_DIR)
    if os.path.exists(os.path.join(lib_dir, "library.json")):
        from skillforge.skills.library import Library
        lib = Library(lib_dir)
        manifest = lib.snapshot(allow_non_llm=True)
    elif a.prepare:
        lib, manifest = build_diagnostic_library(lib_dir, diagnostic_entries(a.skills))
    else:
        raise SystemExit("the diagnostic library does not exist yet: run with --prepare")
    manifest_path = f"{LIB_DIR}/manifests/nonproduction_{manifest['manifest_hash']}.json"
    base = reference_overrides()
    cfgs = {arm: resolve(arm, manifest_path, LIB_DIR, a.timesteps, 1, base)[0] for arm in ARMS}
    differing = verify_matched(cfgs)
    print(f"arms matched: they differ only in {differing}; reward objective speedrun; steps per selection 1; reference hyperparameters from {REFERENCE_RUN}")
    print(f"diagnostic manifest {manifest['manifest_hash'][:12]}: {[r['name'] for r in manifest['skills']]} (production = {manifest['production']})\n")
    py = r".\.venv\Scripts\python.exe"
    for seed in a.seeds:
        for arm in ARMS:
            _, sets = resolve(arm, manifest_path, LIB_DIR, a.timesteps, seed, base)
            name = f"{a.root.split('/')[-1]}_{arm}_s{seed}"
            args = " ".join(f"--set '{s}'" for s in sets)
            print(f"{py} -m skillforge.train --name {name} {args}")
    print("\nafter training, per run: runs/<name>/train_summary.json (hybrid_training), hybrid_telemetry.json, hybrid_eval.jsonl, evals.jsonl")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

