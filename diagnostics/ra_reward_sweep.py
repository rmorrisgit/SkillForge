"""Exploratory reward-aligned-v2 sweep (2026-12-11): the two distinct, reliable candidates of run 20261211-195244-403a04 (0_s1, 0_s2; 0_s3 duplicates
0_s1) scored under 5 EVALUATION rewards. Same reference policy (speedrun PPO, trained on its own reward), same dev seed 9071, so the same states;
only the reward branches accumulate differs. Development-only diagnostic: nothing registered, production acceptance unchanged.
Usage: python -m diagnostics.ra_reward_sweep <config>   Output: runs/ra_reward_sweep_20261211/<config>.json"""
import glob, json, os, sys, time
import torch
torch.set_num_threads(2)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from skillforge.discovery import config as dcfg
from skillforge.discovery import reward_aligned as RA
from skillforge.skills.runtime import compile_skill

CONFIGS = {"speedrun": {}, "safe_nav": {"life_loss": -10, "pellet_progress": 0.2}, "strong_survival": {"life_loss": -50, "pellet_progress": 0.2},
           "efficient_nav": {"life_loss": -10, "pellet_progress": 0.5, "step": -1}, "power_pellet": {"life_loss": -10, "pellet_progress": 0.2, "power_pellet": 20}}
name = sys.argv[1]
OUT = os.path.join(ROOT, "runs", "ra_reward_sweep_20261211")
os.makedirs(OUT, exist_ok=True)
RUN = "runs/stage2/lib/ra_safe_pellet_kp5_s21/discovery/20261211-195244-403a04/candidates"
cands = {c: compile_skill(open(f"{RUN}/{c}/skill.py", encoding="utf-8").read()) for c in ("0_s1", "0_s2")}
cfg = dcfg.load("configs/discovery_predictive_ppo_option.toml", [])
p = cfg["evaluation"]["ppo_relative"]
S = RA.V2["settings"]
spec = dict(p, horizon=S["horizon"], pellet_accounting=S["pellet_accounting"], stride=S["stride"])
t0 = time.time()
runner = RA.custom_reward_runner(p["references"][0], spec, CONFIGS[name])
points = runner.collect_points(p["dev_seed"], S["pool_states"], capture_native=True)
print(f"[{name}] pool {len(points)} states / {len({q['episode'] for q in points})} games, {time.time() - t0:.0f}s", flush=True)
pc, rc, res = {}, {}, {"config": name, "overrides": CONFIGS[name], "evaluation_reward": runner.evaluation_reward,
                        "reference_trained_reward": runner.trained_reward, "pool_states": len(points),
                        "pool_games": len({q["episode"] for q in points}), "candidates": {}}
for c, sk in cands.items():
    rep, rows = RA.evaluate(sk, runner, points, runner.eval_mask_mode, pc, rc, RA.V2)
    rep["policy_clear_rate"] = round(sum(r["policy"]["levels"] > 0 for r in rows) / max(len(rows), 1), 3)
    rep["option_clear_rate_k20"] = round(sum(r["by_k"]["20"]["outcome"]["levels"] > 0 for r in rows) / max(len(rows), 1), 3)
    res["candidates"][c] = rep
    print(f"[{name}] {c}: {rep['branches']} branches / {rep['games']} games, failed {rep['failed']}, {rep['seconds']}s", flush=True)
runner.close()
json.dump(res, open(os.path.join(OUT, f"{name}.json"), "w"), indent=1, default=str)
print(f"[{name}] done {time.time() - t0:.0f}s", flush=True)
