"""The minimal controlled discovery matrix (docs/SEARCH.md). Nothing starts unless you run it without --dry-run.

    python -m diagnostics.discovery_matrix --dry-run                          # print the commands in run order
    python -m diagnostics.discovery_matrix --arms refine independent --seeds 1 2 3
    python -m diagnostics.discovery_matrix --confirm RUN_DIR --candidate 0_s3_p --seeds-pair 9411 9412      # confirmation of ONE screened candidate (prints the command)
    python -m diagnostics.compare_search runs/exp_search

Four arms, one model (Qwen2.5-Coder 7B for every role), one fixed objective, the frozen speedrun protocol (screen_only: the runs stop after the development stages and
touch no confirmatory seed), the same evidence file, references, reward configuration and generation settings:

    refine               the original critic/refinement loop, programmer calls capped at the same number of calls as the sampling budget      (K1P)
    independent          independent batch sampling, no optimisation                                                                          (K1P)
    independent_opt      independent batch sampling + bounded parameter optimisation on development evidence                                  (K1P everywhere: K1 plus the generic parameter section, so the optimisation is the only difference between arms 2 and 3)
    independent_opt_required  as independent_opt, but K1R (the parameter requirement is the last thing the programmer reads) and discovery.parameter_declarations=required:
                         a candidate without a valid, used declaration is repaired within the call budget or counted as declaration_invalid (independent_opt = the optional instructions)
    curriculum_opt       as independent_opt, but the curriculum agent chooses the objectives from the trajectory evidence (objective_policy = evidence)

Order: interleaved with a fixed shuffle per seed, so drift of the machine does not favour one arm. Finished runs (a result.json exists) are skipped.
--integrity adds the protocol-3 evaluation-integrity options (seed-dependent starts, the reward wrapper's pellet accounting, outside-situation branches reported without a
requirement) and writes to a different root: results under protocol 3 must not be mixed with results under the frozen protocol 2."""
import argparse
import glob
import os
import random
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
QWEN = "qwen2.5-coder:7b"
CONFIG = "configs/discovery_ppo_speedrun.toml"
PROTOCOL = "runs/protocol_ppo_speedrun_v1.json"
PROTOCOL3 = "runs/protocol_ppo_speedrun_v3.json"             # written once by `skillforge.discovery protocol` with the INTEGRITY options (docs/EVALUATION_INTEGRITY.md)
EVIDENCE = "runs/evidence_speedrun_v1.json"
FLEE = "configs/objectives/avoid_ghost_flee.json"
SHUFFLE_SEED = 20261209
ARMS = {
    "refine": {"search": "refine", "knowledge": "K1P", "optimize": False, "curriculum": False},
    "independent": {"search": "independent", "knowledge": "K1P", "optimize": False, "curriculum": False},
    "independent_opt": {"search": "independent", "knowledge": "K1P", "optimize": True, "curriculum": False},
    "curriculum_opt": {"search": "independent", "knowledge": "K1P", "optimize": True, "curriculum": True},
    "independent_opt_required": {"search": "independent", "knowledge": "K1R", "optimize": True, "curriculum": False, "declarations": "required"},
}
DEFAULT_ARMS = ["refine", "independent", "independent_opt", "curriculum_opt"]
INTEGRITY = ['evaluation.ppo_relative.start_random_steps=20', 'evaluation.ppo_relative.pellet_accounting="reward_wrapper"', "evaluation.ppo_relative.outside_branches=30"]


def command(arm, seed, root="runs/exp_search", budget=16, shortlist=3, python=sys.executable, integrity=False):
    a = ARMS[arm]
    lib = f"{root}/{arm}/s{seed}"
    sets = ["evaluation.ppo_relative.screen_only=true", f"llm.seed={seed}", "llm.num_ctx=12288", "llm.max_tokens=2048", f"discovery.knowledge={a['knowledge']}",
            f"discovery.evidence={EVIDENCE}", f"discovery.search={a['search']}", "discovery.critic_mode=llm" if arm == "refine" else "discovery.critic_mode=none"]
    if a["search"] == "refine":
        sets += [f"discovery.max_revisions={budget - 1}", "discovery.duplicate_retries=1", "discovery.proposals_per_revision=1", f"discovery.max_programmer_calls={budget}"]
    else:
        if a.get("declarations"):
            sets += [f"discovery.parameter_declarations={a['declarations']}"]
        sets += [f"discovery.sampling_budget={budget}", f"discovery.shortlist={shortlist}", f"discovery.optimize_parameters={'true' if a['optimize'] else 'false'}",
                 "discovery.optimizer_max_evaluations=8", "discovery.optimizer_total_evaluations=24", "discovery.optimizer_grid=5"]
    sets += ["discovery.max_objectives=3" if a["curriculum"] else "discovery.max_objectives=1"]
    if a["curriculum"]:
        sets += ["discovery.objective_policy=evidence"]
    for role in ("curriculum", "programmer", "critic"):
        sets += [f"llm.agents.{role}.model={QWEN}"]
    if integrity:
        sets += INTEGRITY
    cmd = [python, "-m", "skillforge.discovery", "run", "--config", CONFIG, "--backend", "direct", "--library", lib]
    cmd += ["--protocol", PROTOCOL3 if integrity else PROTOCOL]     # frozen protocol 2 (hash b34037ac5e9680fa) or frozen protocol 3 (its own hash)
    for s in sets:
        cmd += ["--set", s]
    if not a["curriculum"]:
        cmd += ["--objective-file", FLEE]
    return lib, cmd


def plan(arms, seeds):
    rng = random.Random(SHUFFLE_SEED)
    out = []
    for seed in seeds:
        order = list(arms)
        rng.shuffle(order)
        out += [(arm, seed) for arm in order]
    return out


def confirm_command(run_dir, candidate, pair, python=sys.executable, integrity=False):
    """Confirmation of ONE screened candidate on its OWN fresh confirmatory seed pair: a separate, deliberate step that spends the pair."""
    cdir = f"{run_dir}/candidates/{candidate}"
    cmd = [python, "-m", "skillforge.discovery", "evaluate", f"{cdir}/skill.py", "--config", CONFIG, "--objective-file", FLEE, "--out", f"{cdir}/confirmation.json",
           "--set", "evaluation.ppo_relative.screen_only=false", "--set", f"evaluation.ppo_relative.confirm_seeds=[{pair[0]}, {pair[1]}]"]
    for s in (INTEGRITY if integrity else []):
        cmd += ["--set", s]
    cmd += ["--protocol", PROTOCOL3 if integrity else PROTOCOL]
    return cmd


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arms", nargs="+", default=DEFAULT_ARMS, choices=list(ARMS), help="default: the four original arms; independent_opt_required is opt-in")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--budget", type=int, default=16, help="programmer calls per objective: the sampling budget, and the cap of the refinement arm")
    ap.add_argument("--shortlist", type=int, default=3)
    ap.add_argument("--root", default=None)
    ap.add_argument("--integrity", action="store_true", help="protocol 3 options (separate root, separate protocol hash)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--confirm", metavar="RUN_DIR")
    ap.add_argument("--candidate")
    ap.add_argument("--seeds-pair", type=int, nargs=2)
    a = ap.parse_args(argv)
    if a.confirm:
        if not (a.candidate and a.seeds_pair):
            raise SystemExit("--confirm needs --candidate and --seeds-pair (two seeds nobody has inspected or used)")
        print(" ".join(confirm_command(a.confirm, a.candidate, a.seeds_pair, integrity=a.integrity)))
        return 0
    root = a.root or ("runs/exp_search_p3" if a.integrity else "runs/exp_search")
    runs = plan(a.arms, a.seeds)
    print(f"{len(runs)} runs -> {root}")
    for n, (arm, seed) in enumerate(runs, 1):
        lib, cmd = command(arm, seed, root, a.budget, a.shortlist, integrity=a.integrity)
        if glob.glob(os.path.join(ROOT, lib, "discovery", "*", "result.json")):
            print(f"[{n}/{len(runs)}] {arm} seed {seed}: done, skipped")
            continue
        print(f"[{n}/{len(runs)}] {arm} seed {seed}\n    {' '.join(cmd)}", flush=True)
        if a.dry_run:
            continue
        os.makedirs(os.path.join(ROOT, lib), exist_ok=True)
        env = dict(os.environ, PYTHONPATH=ROOT)
        with open(os.path.join(ROOT, lib, "console.log"), "w", encoding="utf-8") as log:
            p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            for line in p.stdout:
                sys.stdout.write(line)
                log.write(line)
            p.wait()
        print(f"    exit code {p.returncode}")
    print(f"compare: python -m diagnostics.compare_search {root} --out runs/diagnostics/compare_{os.path.basename(root)}.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

