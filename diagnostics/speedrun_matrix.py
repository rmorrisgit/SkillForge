"""Screening matrix of the speedrun discovery experiments (docs/research/EXPERIMENTS_SPEEDRUN.md).

    python -m diagnostics.speedrun_matrix --stage 1 --dry-run            # print the commands
    python -m diagnostics.speedrun_matrix --stage 1                      # Qwen2.5-Coder 7B arms, seeds 1-3
    python -m diagnostics.speedrun_matrix --stage 2                      # Llama 3.1 8B arms (needs `ollama pull llama3.1:8b`)
    python -m diagnostics.speedrun_matrix --stage 3                      # mixed-model arms
    python -m diagnostics.speedrun_matrix --stage 1 --arms qwen_curriculum_critic --seeds 1

One run = one discovery run under the frozen PPO-relative protocol (v2, `configs/discovery_ppo_speedrun.toml`) with screen_only = true: it stops after the
development stages and spends NO confirmatory seed. Finished runs (a result.json exists) are skipped, so an interrupted matrix can be restarted."""
import argparse
import glob
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
QWEN, LLAMA = "qwen2.5-coder:7b", "llama3.1:8b"
FLEE, PROGRESS = "configs/objectives/avoid_ghost_flee.json", "configs/objectives/avoid_ghost_progress.json"


def models(curriculum, programmer, critic):
    return {"curriculum": curriculum, "programmer": programmer, "critic": critic}


# arm -> (stage, models per role, critic mode, fixed objective file or None = the curriculum chooses from the trajectory evidence)
ARMS = {
    "qwen_curriculum_critic": (1, models(QWEN, QWEN, QWEN), "llm", None),
    "qwen_curriculum_evalonly": (1, models(QWEN, QWEN, QWEN), "none", None),
    "qwen_flee_critic": (1, models(QWEN, QWEN, QWEN), "llm", FLEE),
    "qwen_flee_evalonly": (1, models(QWEN, QWEN, QWEN), "none", FLEE),
    "qwen_progress_critic": (1, models(QWEN, QWEN, QWEN), "llm", PROGRESS),
    "qwen_progress_evalonly": (1, models(QWEN, QWEN, QWEN), "none", PROGRESS),
    "llama_curriculum_critic": (2, models(LLAMA, LLAMA, LLAMA), "llm", None),
    "llama_curriculum_evalonly": (2, models(LLAMA, LLAMA, LLAMA), "none", None),
    "llama_flee_critic": (2, models(LLAMA, LLAMA, LLAMA), "llm", FLEE),
    "llama_flee_evalonly": (2, models(LLAMA, LLAMA, LLAMA), "none", FLEE),
    # mixed: the code model writes the code, a general model chooses objectives and reviews. Critic arms only: that is what the mix tests.
    "mixed_curriculum_critic": (3, models(LLAMA, QWEN, LLAMA), "llm", None),
    "mixed_flee_critic": (3, models(QWEN, QWEN, LLAMA), "llm", FLEE),
}


def command(arm, seed, root="runs/exp_speedrun", config="configs/discovery_ppo_speedrun.toml", protocol="runs/protocol_ppo_speedrun_v1.json", python=sys.executable):
    stage, m, critic, objective = ARMS[arm]
    lib = f"{root}/{arm}/s{seed}"
    cmd = [python, "-m", "skillforge.discovery", "run", "--config", config, "--protocol", protocol, "--backend", "direct", "--library", lib,
           "--set", "evaluation.ppo_relative.screen_only=true", "--set", f"discovery.critic_mode={critic}", "--set", f"llm.seed={seed}",
           "--set", "discovery.max_objectives=1"]
    for role, model in m.items():
        cmd += ["--set", f"llm.agents.{role}.model={model}"]
    if objective:
        cmd += ["--objective-file", objective]
    return lib, cmd


def selected(stage, arms):
    return [a for a, v in ARMS.items() if v[0] == stage and (not arms or a in arms)]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, required=True, choices=(1, 2, 3))
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--arms", nargs="*", default=[])
    ap.add_argument("--root", default="runs/exp_speedrun")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    arms = selected(a.stage, a.arms)
    total, n = len(arms) * len(a.seeds), 0
    print(f"stage {a.stage}: {len(arms)} arms x {len(a.seeds)} seeds = {total} runs -> {a.root}")
    for arm in arms:
        for seed in a.seeds:
            n += 1
            lib, cmd = command(arm, seed, a.root)
            if glob.glob(os.path.join(ROOT, lib, "discovery", "*", "result.json")):
                print(f"[{n}/{total}] {arm} seed {seed}: done, skipped")
                continue
            print(f"[{n}/{total}] {arm} seed {seed}\n    {' '.join(cmd)}", flush=True)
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
    print(f"compare: python -m diagnostics.compare_runs {a.root} --out runs/diagnostics/compare_exp_speedrun.json")


if __name__ == "__main__":
    main()
