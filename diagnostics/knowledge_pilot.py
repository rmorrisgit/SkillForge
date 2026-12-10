"""Knowledge pilot: K0 / K1 / K2 on the speedrun protocol with Qwen2.5-Coder 7B for all three agents (docs/KNOWLEDGE.md). It is NOT started automatically.

    python -m diagnostics.knowledge_pilot --dry-run                        # print the commands, in the order they would run
    python -m diagnostics.knowledge_pilot                                  # run all (3 bundles x 2 modes x 3 seeds = 18 runs)
    python -m diagnostics.knowledge_pilot --modes flee --seeds 1           # a subset
    python -m diagnostics.knowledge_pilot --model llama3.1:8b --modes flee --seeds 1 2 3   # the same fixed-objective arms with Llama 3.1 8B
    python -m diagnostics.compare_knowledge runs/exp_knowledge --out runs/diagnostics/compare_knowledge.json

Modes: `curriculum` (the curriculum agent chooses among the objectives scheduled from the trajectory evidence) and `flee` (the fixed ghost-avoidance objective
configs/objectives/avoid_ghost_flee.json). Everything else is identical across bundles: the frozen protocol, the same references and reward configuration, the evidence
file (curriculum input and programmer examples), the budgets, the generation settings (temperature, seed, 12,288-token context, 2,048-token replies), the critic (on),
screen_only = true (the runs stop after the development stages and spend no confirmatory seed). The run order is interleaved with a fixed shuffle so that slow drift of
the machine does not favour one bundle. Finished runs (a result.json exists) are skipped."""
import argparse
import glob
import os
import random
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
QWEN = "qwen2.5-coder:7b"
BUNDLES = ("K0", "K1", "K2")
# --design levels: the knowledge-level comparison (docs/KNOWLEDGE.md, "Comparing knowledge levels"). API only, complete mechanics, mechanics + research,
# all at the same larger context so that the window is not a confound; every arm states its expected input class and is refused if it differs.
LEVEL_BUNDLES = ("K1", "K3", "K3R")
LEVEL_NUM_CTX = 20480
RESEARCH_BUNDLES = ("K3R", "KP3R")
ALL_BUNDLES = ("K0", "K1", "K2", "K3", "K3R")
MODES = {"curriculum": None, "flee": "configs/objectives/avoid_ghost_flee.json"}
CONFIG = "configs/discovery_ppo_speedrun.toml"
PROTOCOL = "runs/protocol_ppo_speedrun_v1.json"
EVIDENCE = "runs/evidence_speedrun_v1.json"
SHUFFLE_SEED = 20240611


LLAMA = "llama3.1:8b"


def default_root(model):
    """runs/exp_knowledge for the Qwen pilot; one directory per other model, so results never mix."""
    return "runs/exp_knowledge" if model == QWEN else "runs/exp_knowledge_" + model.replace(":", "_").replace(".", "").replace("/", "_")


def expected_input_class(bundle, mode):
    """The input class an arm must have (skillforge.discovery.workflow.input_class): a fixed objective is human, research bundles are research-guided."""
    human, research = MODES[mode] is not None, bundle in RESEARCH_BUNDLES
    return {(False, False): "autonomous", (True, False): "human_objective", (False, True): "research_guided",
            (True, True): "human_objective_research_guided"}[(human, research)]


def command(bundle, mode, seed, root="runs/exp_knowledge", python=sys.executable, model=QWEN, num_ctx=12288, firewall=False):
    lib = f"{root}/{bundle}_{mode}/s{seed}"
    cmd = [python, "-m", "skillforge.discovery", "run", "--config", CONFIG, "--protocol", PROTOCOL, "--backend", "direct", "--library", lib,
           "--set", "evaluation.ppo_relative.screen_only=true", "--set", "discovery.critic_mode=llm", "--set", f"llm.seed={seed}",
           "--set", "discovery.max_objectives=1", "--set", f"discovery.knowledge={bundle}", "--set", f"discovery.evidence={EVIDENCE}",
           "--set", f"llm.num_ctx={num_ctx}", "--set", "llm.max_tokens=2048"]
    if firewall:
        cmd += ["--set", f"discovery.require_input_class={expected_input_class(bundle, mode)}"]
    if mode == "curriculum":
        cmd += ["--set", "discovery.objective_policy=evidence"]
    for role in ("curriculum", "programmer", "critic"):
        cmd += ["--set", f"llm.agents.{role}.model={model}"]
    if MODES[mode]:
        cmd += ["--objective-file", MODES[mode]]
    return lib, cmd


def plan(bundles, modes, seeds):
    """(bundle, mode, seed) in an interleaved order: seeds outermost, then a fixed shuffle of the arms inside each seed."""
    rng = random.Random(SHUFFLE_SEED)
    out = []
    for seed in seeds:
        arms = [(b, m) for m in modes for b in bundles]
        rng.shuffle(arms)
        out += [(b, m, seed) for b, m in arms]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--design", choices=("pilot", "levels"), default="pilot",
                    help="pilot: the original K0/K1/K2 pilot (unchanged); levels: K1/K3/K3R at a 20,480-token context with the input-class firewall")
    ap.add_argument("--bundles", nargs="+", default=None, choices=ALL_BUNDLES)
    ap.add_argument("--modes", nargs="+", default=list(MODES), choices=list(MODES))
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--model", default=QWEN, help=f"Ollama model for all three agents (default {QWEN}; the Llama arm is {LLAMA})")
    ap.add_argument("--root", default=None, help="library root (default: runs/exp_knowledge for Qwen, runs/exp_knowledge_<model> otherwise; "
                                                 "the levels design adds _levels)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    levels = a.design == "levels"
    a.bundles = a.bundles or list(LEVEL_BUNDLES if levels else BUNDLES)
    a.root = a.root or (default_root(a.model) + ("_levels" if levels else ""))
    num_ctx = LEVEL_NUM_CTX if levels else 12288
    runs = plan(a.bundles, a.modes, a.seeds)
    print(f"{len(runs)} runs, model {a.model}, context {num_ctx} -> {a.root}")
    for n, (bundle, mode, seed) in enumerate(runs, 1):
        lib, cmd = command(bundle, mode, seed, a.root, model=a.model, num_ctx=num_ctx, firewall=levels)
        if glob.glob(os.path.join(ROOT, lib, "discovery", "*", "result.json")):
            print(f"[{n}/{len(runs)}] {bundle} {mode} seed {seed}: done, skipped")
            continue
        print(f"[{n}/{len(runs)}] {bundle} {mode} seed {seed}\n    {' '.join(cmd)}", flush=True)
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
    print(f"compare: python -m diagnostics.compare_knowledge {a.root} --out runs/diagnostics/compare_{os.path.basename(a.root)}.json")


if __name__ == "__main__":
    main()
