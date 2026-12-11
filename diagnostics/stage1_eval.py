"""Stage 1 evaluation: every measure of one trained run at the final model and every checkpoint, plus the CAPABILITY-REMOVED evaluation of hybrid runs.

    python -m diagnostics.stage1_eval runs/stage1_route_multi_k20_s1                  # final + checkpoints, capabilities available
    python -m diagnostics.stage1_eval runs/stage1_route_multi_k20_s1 --removed final  # also the final model with every capability masked out
    python -m diagnostics.stage1_eval --report runs/stage1_*_s1                       # the comparison table of evaluated runs

Games: the run's own evaluation suites (sto_fixed: 30 sampled games, det_noop30: 30 argmax games from seeded no-op starts, det_fixed: 1), played
exactly as skillforge.evaluate plays them (same environments, seeds and action selection), so the "available" numbers of the final model reproduce
evals.jsonl (checked and reported). Per game: score, pellets, levels cleared, highest level reached, level clear time, lives lost, training-objective
return (undiscounted, and discounted with the run's gamma per ENVIRONMENT step; a multi-step decision contributes its option-discounted reward),
and for hybrid runs: decisions, capability selections, environment steps controlled by capabilities, option durations and termination reasons.
Capability-removed: the trained policy's mask has every capability off (HybridActions.removed), so it must play primitive actions only; the
difference from the available evaluation shows whether the trained policy depends on the capability. Writes runs/<run>/stage1_eval.json."""
import argparse
import collections
import glob
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def play_suite(model, cfg, venv, suite, removed=False):
    from skillforge.evaluate import isolated_rng, policy_act, reset_info
    from skillforge.envs import raw_observation
    from skillforge.masking import stood_still
    from skillforge.metrics import EpisodeTracker
    from skillforge.skills.hybrid_env import find_hybrid
    env = venv.envs[0]
    h = find_hybrid(env)
    if h is not None:
        h.removed = bool(removed)
    gamma, seed = cfg["ppo"]["gamma"], cfg["eval"]["seed"]
    games = []
    with isolated_rng(seed):
        venv.seed(seed)
        obs = venv.reset()
        act = policy_act(model, cfg, venv, suite["deterministic"])
        while len(games) < suite["episodes"]:
            tracker = EpisodeTracker(reset_info(venv))
            g = {"return": 0.0, "discounted_return": 0.0, "decisions": 0, "capability_selections": 0, "capability_steps": 0,
                 "durations": collections.Counter(), "reasons": collections.Counter()}
            t = 0
            raw = raw_observation(env)
            while True:
                obs, rewards, dones, infos = venv.step(act(obs))
                info, done = infos[0], bool(dones[0])
                new = raw_observation(env)
                tracker.update(info, stopped=not done and stood_still(raw, new))
                raw = new
                k = int(info.get("option_steps", 1))
                step_reward = float(info.get("option_discounted_reward", rewards[0]))
                g["return"] += float(rewards[0])
                g["discounted_return"] += gamma ** t * step_reward
                t += k
                g["decisions"] += 1
                if info.get("hybrid_kind") == "skill":
                    g["capability_selections"] += 1
                    g["capability_steps"] += k
                    g["durations"][k] += 1
                    g["reasons"][info.get("option_reason") or "single_step"] += 1
                if done:
                    m = tracker.finish(info, info.get("TimeLimit.truncated", False))
                    g.update(m)
                    g["highest_level"] = int(m["levels_cleared"]) + 1
                    g["durations"], g["reasons"] = dict(g["durations"]), dict(g["reasons"])
                    games.append(g)
                    break
    if h is not None:
        h.removed = False
    return games


def summarize(games):
    s = lambda k: [float(g[k]) for g in games]
    steps = sum(g["steps"] for g in games)
    durations, reasons = collections.Counter(), collections.Counter()
    for g in games:
        durations.update({int(k): v for k, v in g["durations"].items()})
        reasons.update(g["reasons"])
    clear_ticks = [t for g in games for t in g["level_clear_ticks"]]
    sel, dec, cap_steps = sum(g["capability_selections"] for g in games), sum(g["decisions"] for g in games), sum(g["capability_steps"] for g in games)
    return {"games": len(games), "score_mean": float(np.mean(s("score"))), "score_max": float(np.max(s("score"))),
            "first_level_pellet_fraction": float(np.mean(s("first_level_fraction"))),
            "pellets_total_mean": float(np.mean([sum(g["pellets_per_level"]) for g in games])),
            "completion_rate": float(np.mean([g["levels_cleared"] > 0 for g in games])), "levels_cleared_mean": float(np.mean(s("levels_cleared"))),
            "highest_level": int(max(g["highest_level"] for g in games)),
            "level_clear_ticks_mean": float(np.mean(clear_ticks)) if clear_ticks else None, "level_clears": len(clear_ticks),
            "lives_lost_mean": float(np.mean(s("deaths"))), "steps_mean": float(np.mean(s("steps"))),
            "return_mean": float(np.mean(s("return"))), "discounted_return_mean": float(np.mean(s("discounted_return"))),
            "decisions": dec, "capability_selection_rate": sel / dec if dec else 0.0,
            "capability_step_share": cap_steps / steps if steps else 0.0, "capability_selections": sel,
            "mean_option_duration": (cap_steps / sel) if sel else None,
            "duration_histogram": {str(k): v for k, v in sorted(durations.items())}, "termination_reasons": dict(reasons)}


def evaluate_point(run_dir, checkpoint, removed, suites):
    from skillforge.evaluate import close_all, load_model, make_eval_envs, run_config
    cfg = run_config(run_dir)
    model = load_model(run_dir, checkpoint)
    envs = make_eval_envs(cfg)
    out = {}
    try:
        for s in cfg["eval"]["suites"]:
            if s["name"] in suites:
                out[s["name"]] = summarize(play_suite(model, cfg, envs[s["name"]], s, removed))
    finally:
        close_all(envs)
    return int(model.num_timesteps), out


def check_against_evals(run_dir, result):
    """The available final evaluation must reproduce the training run's own final evaluation (same games)."""
    final = [json.loads(l) for l in open(os.path.join(run_dir, "evals.jsonl")) if json.loads(l)["label"] == "final"]
    if not final:
        return None
    rec = final[-1]["suites"]
    out = {}
    for name, r in result.items():
        if name in rec:
            out[name] = abs(rec[name]["summary"]["score"]["mean"] - r["score_mean"]) < 1e-6
    return out


def run(run_dir, removed_points, suites, final_only=False):
    from skillforge import config as C
    from skillforge.evaluate import list_checkpoints, run_config
    cfg = run_config(run_dir)
    hybrid = C.is_hybrid(cfg)
    points = ([] if final_only else [(c, f"ckpt{c}") for c in list_checkpoints(run_dir)]) + [(None, "final")]
    report = {"run": os.path.basename(os.path.normpath(run_dir)), "training_hash": json.load(open(os.path.join(run_dir, "meta.json")))["training_hash"],
              "hybrid": hybrid, "max_option_steps": C.option_steps(cfg), "reward": cfg["reward"], "gamma": cfg["ppo"]["gamma"], "points": []}
    for c, label in points:
        t0 = time.perf_counter()
        ts, res = evaluate_point(run_dir, c, False, suites)
        row = {"label": label, "timesteps": ts, "available": res, "seconds": round(time.perf_counter() - t0, 1)}
        if hybrid and (label in removed_points or "all" in removed_points):
            _, row["removed"] = evaluate_point(run_dir, c, True, suites)
        if label == "final":
            row["reproduces_evals_jsonl"] = check_against_evals(run_dir, res)
        report["points"].append(row)
        print(f"{label:12s} {ts:>8d}  " + "  ".join(f"{n}: score {r['score_mean']:.0f} pellets {r['first_level_pellet_fraction']:.3f} "
                                                   f"clear {r['completion_rate']:.2f} cap {r['capability_step_share']:.2f}" for n, r in res.items()), flush=True)
    path = os.path.join(run_dir, "stage1_eval.json")
    json.dump(report, open(path, "w"), indent=1)
    print(f"written {path}")
    return report


def table(paths):
    rows = []
    for p in paths:
        f = os.path.join(p, "stage1_eval.json")
        if not os.path.exists(f):
            continue
        r = json.load(open(f))
        for point in r["points"]:
            for mode in ("available", "removed"):
                for suite, s in (point.get(mode) or {}).items():
                    rows.append((r["run"], point["label"], point["timesteps"], mode, suite, s))
    print(f"{'run':30s} {'point':10s} {'steps':>8s} {'mode':9s} {'suite':10s} {'score':>6s} {'max':>6s} {'pel':>5s} {'clear':>5s} {'lvl':>3s} "
          f"{'lives':>5s} {'return':>7s} {'disc':>7s} {'sel':>5s} {'capst':>5s} {'dur':>5s}")
    for run_, label, ts, mode, suite, s in rows:
        dur = s["mean_option_duration"]
        print(f"{run_:30s} {label:10s} {ts:>8d} {mode:9s} {suite:10s} {s['score_mean']:6.0f} {s['score_max']:6.0f} {s['first_level_pellet_fraction']:5.3f} "
              f"{s['completion_rate']:5.2f} {s['highest_level']:3d} {s['lives_lost_mean']:5.2f} {s['return_mean']:7.1f} {s['discounted_return_mean']:7.1f} "
              f"{s['capability_selection_rate']:5.3f} {s['capability_step_share']:5.3f} {'' if dur is None else f'{dur:5.1f}'}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--removed", nargs="*", default=["final"], help="points evaluated with capabilities removed: final, ckpt<N> or all")
    ap.add_argument("--suites", nargs="+", default=["sto_fixed", "det_noop30", "det_fixed"])
    ap.add_argument("--report", action="store_true", help="only print the table of already evaluated runs")
    ap.add_argument("--final-only", action="store_true", help="evaluate the final model only (the training evaluations give the learning curve)")
    a = ap.parse_args(argv)
    paths = [p for x in a.runs for p in (glob.glob(x) or [x])]
    if not a.report:
        for p in paths:
            run(p, set(a.removed or []), set(a.suites), final_only=a.final_only)
    table(paths)
    return 0


if __name__ == "__main__":
    sys.exit(main())
