"""Whole-game alignment check: does a skill help a frozen speedrun policy where it matters (level completion, survival, speed)?

    python -m diagnostics.whole_game SKILL.py --config configs/discovery_ppo_speedrun.toml [--ref speedrun_ppo] [--games 60] [--seed 9650]

Plays matched games (the same seeded starts) with (a) the reference policy alone and (b) the reference policy with the skill's action played
wherever the skill applies. Forced use is NOT what a hybrid policy does, so this is a stress test of the skill, not a prediction of the hybrid
result: a skill that cannot be used wherever it applies without hurting completion has to be selected very precisely, and a skill that improves
completion under forced use is very likely to help under selection. Reports completion with Wilson intervals, paired differences with bootstrap
intervals over games, steps to clear, deaths, pellets, score and the speedrun return (10 per pellet, 1000 per level, -0.5 per step).
Diagnostic only: it is not an acceptance requirement of any protocol and never changes a library."""
import argparse
import json
import math
import os

import numpy as np

from skillforge.discovery import config as dcfg
from skillforge.discovery import reference as ref_mod
from skillforge.discovery.stats import mean_ci
from skillforge.skills.api import build_state
from skillforge.skills.runtime import compile_skill

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "runs", "diagnostics")


def write_json(name, obj):
    """Write a result to runs/diagnostics/<name> (git-ignored)."""
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=1, default=str)


def wilson(k, n, z=1.96):
    """95% Wilson score interval of k successes in n trials, rounded to 3 places; (None, None) when n is 0."""
    if n == 0:
        return (None, None)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(c - h, 3), round(c + h, 3))

W = {"pellet": 10.0, "level_clear": 1000.0, "step": -0.5}


def summarize(trace):
    tr = trace
    cleared = next((k for k, r in enumerate(tr) if r[1] >= 1), None)
    levels = tr[-1][1] if tr else 0
    eaten = sum(max(tr[k - 1][8] - tr[k][8], 0) for k in range(1, len(tr)) if tr[k][1] == tr[k - 1][1]) + 244 * levels
    deaths = sum(1 for k in range(1, len(tr)) if tr[k][0] < tr[k - 1][0])
    # steps until the first level is cleared, or the whole game when it was not (a lower bound on the time a clear would have needed)
    return {"completed": cleared is not None, "clear_steps": cleared, "steps": len(tr), "deaths": deaths, "pellets": eaten, "score": tr[-1][2] if tr else 0,
            "return": W["pellet"] * eaten + W["level_clear"] * levels + W["step"] * len(tr)}


def play(runner, skill, games, seed, mask_mode):
    rng = np.random.default_rng(seed)
    out, used, total = [], 0, 0
    for _ in range(games):
        count = [0, 0]

        def policy(obs, raw, pe):
            a = runner.act(obs, raw)
            count[1] += 1
            if skill is not None:
                r = skill.run(build_state(raw, int(pe._obs.ticks), mask_mode, timers=pe.timers()), 20000)
                if r.usable:
                    count[0] += 1
                    return r.action
            return a
        g = runner.play_game(policy, rng, max_steps=10000)
        s = summarize(g["trace"])
        s["skill_steps"], s["decisions"] = count
        out.append(s)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("skill")
    ap.add_argument("--config", default="configs/discovery_ppo_speedrun.toml")
    ap.add_argument("--ref", default=None, help="reference name (default: all configured references)")
    ap.add_argument("--ref-run", default=None, help="run directory of ANY other checkpoint (transfer check on a policy that was never used for gating)")
    ap.add_argument("--games", type=int, default=60)
    ap.add_argument("--seed", type=int, default=9650)
    ap.add_argument("--tag", default="skill")
    a = ap.parse_args(argv)
    cfg = dcfg.load(a.config)
    spec = cfg["evaluation"]["ppo_relative"]
    refs = [r for r in spec["references"] if a.ref in (None, r["name"])]
    if a.ref_run:
        refs = [{"name": os.path.basename(a.ref_run.rstrip("/\\")), "run": a.ref_run}]
    skill = compile_skill(open(a.skill, encoding="utf-8").read())
    result = {"skill": a.skill, "games": a.games, "seed": a.seed, "references": {}}
    for r in refs:
        runner = ref_mod.ReferenceRunner(r, spec, cfg["evaluation"]["step_budget"], cfg["evaluation"]["mask_mode"])
        try:
            base, with_skill = play(runner, None, a.games, a.seed, runner.eval_mask_mode), play(runner, skill, a.games, a.seed, runner.eval_mask_mode)
        finally:
            runner.close()
        row = {}
        for name, rows in (("policy_alone", base), ("policy_with_skill", with_skill)):
            k = sum(x["completed"] for x in rows)
            clear = [x["clear_steps"] for x in rows if x["completed"]]
            row[name] = {"completed": k, "completion_rate": k / a.games, "completion_ci95": wilson(k, a.games), "clear_steps_median": float(np.median(clear)) if clear else None,
                         "deaths_per_game": float(np.mean([x["deaths"] for x in rows])), "pellets_per_game": float(np.mean([x["pellets"] for x in rows])),
                         "score_per_game": float(np.mean([x["score"] for x in rows])), "return_per_game": float(np.mean([x["return"] for x in rows])),
                         "steps_per_game": float(np.mean([x["steps"] for x in rows])),
                         "skill_share_of_decisions": sum(x["skill_steps"] for x in rows) / max(sum(x["decisions"] for x in rows), 1)}
        diff = lambda key: mean_ci([w[key] - b[key] for w, b in zip(with_skill, base)], seed=1, n_boot=2000)
        row["paired_difference"] = {k: {"mean": round(diff(k)[0], 3), "lo": None if diff(k)[1] is None else round(diff(k)[1], 3), "hi": None if diff(k)[2] is None else round(diff(k)[2], 3)}
                                    for k in ("deaths", "pellets", "score", "return", "steps")}
        row["paired_difference"]["completion"] = {"mean": round(float(np.mean([float(w["completed"]) - float(b["completed"]) for w, b in zip(with_skill, base)])), 3)}
        result["references"][r["name"]] = row
        al, ws, pd = row["policy_alone"], row["policy_with_skill"], row["paired_difference"]
        print(f"{r['name']}: completion {al['completed']}/{a.games} -> {ws['completed']}/{a.games}; deaths/game {al['deaths_per_game']:.2f} -> {ws['deaths_per_game']:.2f} "
              f"(paired {pd['deaths']['mean']:+.2f} [{pd['deaths']['lo']}, {pd['deaths']['hi']}]); pellets {al['pellets_per_game']:.0f} -> {ws['pellets_per_game']:.0f}; "
              f"return {al['return_per_game']:.0f} -> {ws['return_per_game']:.0f}; skill acted on {ws['skill_share_of_decisions']:.1%} of decisions", flush=True)
    write_json(f"whole_game_{a.tag}.json", result)


if __name__ == "__main__":
    main()
