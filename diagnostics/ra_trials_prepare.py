"""Prepare the reward-aligned trials (2026-12-12). No training.
1. Preserve candidate 0_s1 of run 20261211-195244-403a04 as an EXPERIMENTAL capability (training-ready only) in a new library
   runs/ra_experimental_library: reward-aligned-v1 readiness record (the spec register_experimental accepts), speedrun reward, dev seed 9071.
   The v2 sweep result (runs/ra_reward_sweep_20261211) is attached to the provenance as exploratory development evidence.
2. Resolve every planned training command's configuration and check it against its baseline: identical training hash once the arm's
   intended difference (hybrid section / reward weights) is removed, identical eval hash.   python -m diagnostics.ra_trials_prepare [--dry]"""
import copy, json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from skillforge import config as C

LIB = "runs/ra_experimental_library"
RUN = "runs/stage2/lib/ra_safe_pellet_kp5_s21/discovery/20261211-195244-403a04"
dry = "--dry" in sys.argv


def register():
    from skillforge.discovery import config as dcfg
    from skillforge.discovery import reward_aligned as RA
    from skillforge.skills.experimental import ExperimentalLibrary
    from skillforge.skills.runtime import compile_skill
    lib = ExperimentalLibrary(LIB)
    if lib.skills():
        print("library already populated:", [e["skill_id"] for e in lib.skills()])
        return lib.snapshot()
    src = open(f"{RUN}/candidates/0_s1/skill.py", encoding="utf-8").read()
    skill = compile_skill(src)
    p = dcfg.load("configs/discovery_predictive_ppo_option.toml", [])["evaluation"]["ppo_relative"]
    S = RA.SETTINGS
    runner = RA.custom_reward_runner(p["references"][0], dict(p, horizon=S["horizon"], pellet_accounting=S["pellet_accounting"], stride=S["stride"]), {})
    points = runner.collect_points(p["dev_seed"], S["pool_states"], capture_native=True)
    rep, _ = RA.evaluate(skill, runner, points, runner.eval_mask_mode, {}, {}, RA.V1)
    runner.close()
    q = RA.readiness_qualification(rep)
    print("v1 readiness:", q["evidence_level"], "| v1 dev screen:", rep["evidence_level"], rep["failed"], "| usable", rep["reliability"]["usable_rate"])
    if dry or not q["qualified"]:
        sys.exit("dry run or not qualified: nothing registered")
    run = json.load(open(f"{RUN}/run.json", encoding="utf-8"))
    sweep = {}
    for n in ("speedrun", "safe_nav", "strong_survival", "efficient_nav", "power_pellet"):
        r = json.load(open(f"runs/ra_reward_sweep_20261211/{n}.json", encoding="utf-8"))["candidates"]["0_s1"]
        sweep[n] = {"evidence_level": r["evidence_level"], "failed": r["failed"], "return_vs_policy_k20": r["summary"]["20"]["return_vs_policy"]}
    prov = {"provider": "ollama", "model": run["agents"]["programmer"]["model"], "discovery_run": RUN, "candidate": "0_s1",
            "input_class": "human_objective_reward_guided", "knowledge": "KP5 compact predictive bundle", "tie_policy": "tie-abstain-v1",
            "discovery_outcome": "rejected (dev:coverage 0.073 < 0.3, nav-v1)", "prior_acceptance": "none (development-only candidate)",
            "reward_aligned_v2_sweep_exploratory": sweep,
            "note": "v2 sweep: development pool only, one dev seed; evaluation rewards, the reference PPO was trained on speedrun"}
    rec = lib.register_experimental(src, "ra_safe_pellet_0_s1", "KP5 reward-guided safe pellet collection, candidate 0_s1 (development-screened under "
                                    "reward-aligned-v2 exploratory sweep; training-ready only)", {"name": "safe_pellet_collection"}, q, prov)
    print("registered", rec["skill_id"], rec["sha256"][:12], rec["acceptance"]["evidence_level"])
    return lib.snapshot()


def resolved(sets):
    return C.load_config(None, C.cli_sets(sets, "speedrun", None, 1, None, None))


def base_cfg(run):
    return json.load(open(f"runs/{run}/config.json", encoding="utf-8"))


manifest = register() if not dry or "--register" in sys.argv else None
mpath = None
if manifest is None:
    import glob
    found = glob.glob(f"{LIB}/manifests/experimental_*.json")
    mpath = found[0].replace("\\", "/") if found else None
else:
    mpath = f"{LIB}/manifests/experimental_{manifest['manifest_hash']}.json"
print("manifest:", mpath)

STD200 = ['mask.mode="stationary"', "train.total_timesteps=200000", "train.checkpoint_freq=50000", "eval.freq=50000"]
ARMS = {
    "ra_hybrid_single_s1": (['mask.mode="stationary"', "train.total_timesteps=1000000", "train.checkpoint_freq=200000", "eval.freq=200000",
                             f'hybrid.manifest="{mpath}"', f'hybrid.library="{LIB}"', "hybrid.allow_non_production=true", "hybrid.allow_experimental=true"],
                            "stage1_standard_s1"),
    "ra_safe_nav_s1": (STD200 + ["reward.presets.speedrun.life_loss=-10", "reward.presets.speedrun.pellet_progress=0.2"], "reward_baseline_s1"),
    "ra_efficient_nav_s1": (STD200 + ["reward.presets.speedrun.life_loss=-10", "reward.presets.speedrun.pellet_progress=0.5",
                                      "reward.presets.speedrun.step=-1"], "reward_baseline_s1"),
    "ra_power_pellet_s1": (STD200 + ["reward.presets.speedrun.life_loss=-10", "reward.presets.speedrun.pellet_progress=0.2",
                                     "reward.presets.speedrun.power_pellet=20"], "reward_baseline_s1"),
}
for name, (sets, base) in ARMS.items():
    if "hybrid" in name and not mpath:
        print(name, ": skipped (no manifest yet)")
        continue
    cfg, b = resolved(sets), C.with_optional_sections(base_cfg(base))
    stripped = copy.deepcopy(cfg)
    stripped["hybrid"] = {"manifest": "", "library": "", "allow_non_production": False}
    stripped["reward"] = copy.deepcopy(b["reward"])
    same = C.training_hash(stripped) == json.load(open(f"runs/{base}/meta.json"))["training_hash"] and C.eval_hash(cfg) == json.load(open(f"runs/{base}/meta.json"))["eval_hash"]
    print(f"{name}: training_hash {C.training_hash(cfg)} | weights {cfg['reward']['weights']} | matches {base} apart from the arm's change: {same}")
    print("   --set " + " --set ".join(f"'{s}'" for s in sets))

