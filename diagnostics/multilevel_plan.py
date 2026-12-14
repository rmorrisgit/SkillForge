"""Multi-level experiment plan: named training arms and discovery runs, run sequentially on this machine. Nothing starts unless asked.

    python -m diagnostics.multilevel_plan list                       # every arm and discovery run, its command and whether it is done
    python -m diagnostics.multilevel_plan train ARM [ARM ...]        # train arms one after another (finished runs are skipped)
    python -m diagnostics.multilevel_plan discover NAME [NAME ...]   # local-Ollama discovery runs (KP5, tie-abstain, reward-aligned-v2 tail)
    python -m diagnostics.multilevel_plan show ARM                   # print one arm's command

Every training arm: seed 1 (unless named _s2/_s3), 1,000,000 primitive steps, stationary mask, checkpoints and evaluations every 200k, the same
evaluation suites and seed as stage1_standard_s1 and ra_hybrid_single_s1. PPO's learning rate and clip range are constant, so an arm's 600k
evaluation is the same policy a 600k run would have trained: compare arms at 600k and stop the ones that show nothing there.
Existing runs reused as arms: stage1_standard_s1 (Standard, speedrun), ra_hybrid_single_s1 (Hybrid, exp_001, speedrun),
speedrun_1M_maskstationary_seed2/3 (Standard, seeds 2/3). Benchmarks: the strongest Standard PPO references and the pathfinding controller
(python -m diagnostics.gameplay_eval ... --pathfinding). Logs: runs/multilevel/logs/<name>.log"""
import json, os, subprocess, sys, time, tomllib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIB = "runs/complementary_library"
LOGS = os.path.join(ROOT, "runs", "multilevel", "logs")


def manifest(label):
    path = os.path.join(ROOT, LIB, "manifest_index.json")
    if not os.path.exists(path):
        return None
    return (json.load(open(path)).get(label) or {}).get("manifest")


COMMON = ["--timesteps", "1000000", "--mask", "stationary", "--set", "train.checkpoint_freq=200000", "--set", "eval.freq=200000"]


def hybrid(label, k=1):
    m = manifest(label)
    return None if m is None else ["--set", f"hybrid.manifest={m}", "--set", f"hybrid.library={LIB}", "--set", "hybrid.allow_non_production=true",
                                   "--set", "hybrid.allow_experimental=true"] + (["--set", f"hybrid.max_option_steps={k}"] if k > 1 else [])


CURRICULUM = ["--set", "curriculum.enabled=true", "--set", "curriculum.probability=0.25", "--set", "curriculum.weight_later=2",
              "--set", "curriculum.weight_danger=1"]
PROFILES = ("profile_speedrun", "profile_survival", "profile_progress", "profile_strategic", "profile_combined")
EXISTING = {"std_speedrun_s1": "stage1_standard_s1", "hyb_exp001_speedrun_s1": "ra_hybrid_single_s1",
            "std_speedrun_s2": "speedrun_1M_maskstationary_seed2", "std_speedrun_s3": "speedrun_1M_maskstationary_seed3"}


def arms():
    a = {}
    for p in PROFILES:                                                                 # phase 1: rewards alone
        a[f"std_{p}_s1"] = ("1", ["--objective", p])
    for lab, cap in (("comp4", "complementary_4"), ("exp001danger", "exp001_danger")):  # phase 1: capabilities alone, then with rewards
        a[f"hyb_{lab}_speedrun_s1"] = ("1", ["--objective", "speedrun"] + (hybrid(cap) or ["<build the library first>"]))
        a[f"hyb_{lab}_combined_s1"] = ("1", ["--objective", "profile_combined"] + (hybrid(cap) or ["<build the library first>"]))
    a["hyb_exp001_combined_s1"] = ("1", ["--objective", "profile_combined"] + (hybrid("exp001_only") or ["<build the library first>"]))
    # phase 2: curriculum on the strongest configurations (edit the objective/manifest to the phase-1 winner before running)
    a["hyb_comp4_combined_curr_s1"] = ("2", ["--objective", "profile_combined"] + (hybrid("complementary_4") or []) + CURRICULUM)
    a["hyb_exp001_speedrun_curr_s1"] = ("2", ["--objective", "speedrun"] + (hybrid("exp001_only") or []) + CURRICULUM)
    a["std_combined_curr_s1"] = ("2", ["--objective", "profile_combined"] + CURRICULUM)
    a["hyb_comp4_combined_k10_s1"] = ("2", ["--objective", "profile_combined"] + (hybrid("complementary_4", 10) or []))   # multi-step variant
    # phase 3: replication of the phase-2 winner (seeds 2 and 3 have matched Standard baselines already)
    for s in (2, 3):
        a[f"hyb_comp4_combined_curr_s{s}"] = ("3", ["--objective", "profile_combined", "--seed", str(s)] + (hybrid("complementary_4") or []) + CURRICULUM)
    return a


def train_cmd(name, extra):
    seed = [] if "--seed" in extra else ["--seed", "1"]
    return [sys.executable, "-W", "ignore", "-m", "skillforge.train", "--name", name] + COMMON + seed + extra


# discovery: (config, objective file or None = the curriculum agent chooses (autonomous), profile used as the evaluation reward)
NAV = "configs/discovery_predictive_option_nav.toml"
DISCOVERY = {
    "disc_autonomous_combined": (NAV, None, "profile_combined"),
    "disc_long_navigation": (NAV, "configs/objectives/catalogue_navigation/01_distant_pellet_navigation.json", "profile_speedrun"),
    "disc_region_clearance": (NAV, "configs/objectives/catalogue_navigation/06_pellet_cluster_clearing.json", "profile_strategic"),
    "disc_corridor_clearance": (NAV, "configs/objectives/catalogue_navigation/03_corridor_traversal.json", "profile_progress"),
    "disc_endgame_levels": (NAV, "configs/objectives/catalogue_navigation/05_endgame_cleanup.json", "profile_combined"),
    "disc_safe_pellet_survival": (NAV, "configs/objectives/reward_aligned/safe_pellet_collection.json", "profile_survival"),
}


def discover_cmd(name):
    cfg, obj, profile = DISCOVERY[name]
    w = tomllib.load(open(os.path.join(ROOT, "configs", "default.toml"), "rb"))["reward"]["presets"][profile]
    table = "{" + ", ".join(f"{k}={float(v)}" for k, v in w.items()) + "}"
    lib = f"runs/multilevel/discovery/{name}"
    cmd = [sys.executable, "-W", "ignore", "-m", "skillforge.discovery", "run", "--config", cfg, "--library", lib, "--provider", "ollama",
           "--set", 'discovery.knowledge="KP5"', "--set", 'discovery.tie_policy="abstain"', "--set", 'evaluation.ppo_relative.tail="reward_aligned_v2"',
           "--set", f"evaluation.ppo_relative.evaluation_reward={table}", "--set", "discovery.sampling_budget=3", "--set", "llm.num_ctx=20480",
           "--set", "llm.timeout_s=900", "--set", "llm.seed=31", "--set", f'discovery.library="{lib}"', "--set", f'predictive.library="{lib}"']
    return cmd + (["--objective-file", obj] if obj else [])


def done(name):
    return os.path.exists(os.path.join(ROOT, "runs", name, "train_summary.json"))


def run(name, cmd):
    os.makedirs(LOGS, exist_ok=True)
    t0 = time.time()
    with open(os.path.join(LOGS, f"{name}.log"), "w", encoding="utf-8") as out:
        rc = subprocess.call(cmd, cwd=ROOT, env=dict(os.environ, PYTHONPATH=ROOT), stdout=out, stderr=subprocess.STDOUT)
    print(f"{time.strftime('%H:%M:%S')} {name}: exit {rc} after {(time.time() - t0) / 60:.1f} min", flush=True)
    return rc


def main():
    action, names = (sys.argv[1] if len(sys.argv) > 1 else "list"), sys.argv[2:]
    A = arms()
    if action == "list":
        for n, run_dir in EXISTING.items():
            print(f"[existing] {n:<30} = runs/{run_dir}")
        for n, (phase, extra) in A.items():
            print(f"[phase {phase}] {n:<30} {'done' if done(n) else ''}")
        for n in DISCOVERY:
            print(f"[discover] {n}")
    elif action == "show":
        for n in names:
            print(" ".join(train_cmd(n, A[n][1]) if n in A else discover_cmd(n)))
    elif action == "train":
        for n in names:
            if done(n):
                print(f"{n}: done, skipped")
                continue
            if any(x.startswith("<") for x in A[n][1]):
                sys.exit(f"{n}: run `python -m diagnostics.capability_library build` first")
            if run(n, train_cmd(n, A[n][1])):
                break
    elif action == "discover":
        for n in names:
            if run(n, discover_cmd(n)):
                break


if __name__ == "__main__":
    main()
