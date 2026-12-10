"""Integration smoke test: predictive capabilities selectable by hybrid MaskablePPO (experimental configuration). Short by design; not an experiment.

    python -m diagnostics.predictive_smoke [--out DIR] [--timesteps 4096] [--names margin_escape route_planner pellet_lure]

1. writes the human-reference predictive capabilities into a predictive library under DIR and freezes a manifest (production false);
2. drives the hybrid env stack with a seeded random policy over the AVAILABLE hybrid actions and checks every step: the mask has 5 + N entries,
   its primitive part is the run's primitive mask, every available capability recommends a legal primitive action, the executed action is
   the one the resolution stored, and resolving (which simulates) leaves the live game byte-identical (native state hash);
3. trains hybrid MaskablePPO for a few thousand steps (2 envs) and runs the final evaluation, then checks the checkpoint metadata and the
   selection telemetry;
4. records one evaluation episode as a replay (kept in DIR, not added to the browser index) and verifies it, including the hybrid selections;
5. builds a STANDARD (non-hybrid) env from the same config and checks that it has no hybrid wrapper and no simulator.
Writes DIR/smoke.json and exits 1 when a check fails."""
import argparse
import datetime
import json
import os
import sys
import time

import numpy as np

from skillforge import config as config_mod

ROOT = config_mod.ROOT


def hybrid_sets(manifest_path, library, timesteps):
    return ['mask.mode="stationary"', 'reward.objective="speedrun"', f"train.total_timesteps={timesteps}", "train.n_envs=2", "train.seed=1",
            "train.checkpoint_freq=100000000", "eval.freq=100000000",
            'eval.suites=[{name="det_fixed", deterministic=true, noop_max=0, episodes=1}]',
            f'hybrid.manifest="{manifest_path.replace(os.sep, "/")}"', f'hybrid.library="{library.replace(os.sep, "/")}"', "hybrid.allow_non_production=true"]


def check_env(cfg, steps, seed=0):
    from skillforge.envs import make_env, raw_observation
    from skillforge.masking import action_mask
    from skillforge.skills.hybrid_env import find_hybrid
    env = make_env(cfg)
    h = find_hybrid(env)
    base = env.unwrapped
    rng = np.random.default_rng(seed)
    out = {"steps": 0, "skill_selected": 0, "available": [0] * h.space.size, "illegal_recommendations": 0, "mask_mismatch": 0,
           "live_state_changed_by_resolve": 0, "executed_mismatch": 0, "episodes": 0, "resolve_ms": []}
    obs, info = env.reset(seed=seed)
    for _ in range(steps):
        raw = raw_observation(h.env)
        before = base.state_hash(full=True)
        t0 = time.perf_counter()
        h._resolve(info)                                 # a second, independent resolution of the same state: it simulates every predictive capability
        out["resolve_ms"].append((time.perf_counter() - t0) * 1e3)
        out["live_state_changed_by_resolve"] += base.state_hash(full=True) != before
        res = h._resolution
        prim = action_mask(raw, cfg["mask"]["mode"])
        out["mask_mismatch"] += not np.array_equal(res.mask[:5], prim) or len(res.mask) != h.space.size
        for i, r in enumerate(res.results):
            if r.usable:
                out["available"][5 + i] += 1
                out["illegal_recommendations"] += not prim[r.action]
        for i in range(5):
            out["available"][i] += bool(res.mask[i])
        choice = int(rng.choice(np.flatnonzero(env.action_masks())))
        expected = res.resolve(choice).primitive_action
        obs, _, term, trunc, info = env.step(choice)
        out["executed_mismatch"] += info["primitive_action"] != expected
        out["skill_selected"] += choice >= 5
        out["steps"] += 1
        if term or trunc:
            out["episodes"] += 1
            obs, info = env.reset()
    out["resolve_ms"] = {"mean": round(float(np.mean(out["resolve_ms"])), 3), "p99": round(float(np.percentile(out["resolve_ms"], 99)), 3)}
    out["action_map"] = [h.space.action_name(i) for i in range(h.space.size)]
    out["simulator"] = dict(h.simulator.stats) if h.simulator else None
    env.close()
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", help="output directory (default runs/predictive_smoke/<timestamp>)")
    p.add_argument("--timesteps", type=int, default=4096)
    p.add_argument("--env-steps", type=int, default=600)
    p.add_argument("--names", nargs="+", default=None)
    a = p.parse_args(argv)
    out = os.path.abspath(a.out or os.path.join(ROOT, "runs", "predictive_smoke", datetime.datetime.now().strftime("%Y%m%d-%H%M%S")))
    if os.path.exists(out) and os.listdir(out):
        raise SystemExit(f"{out} exists and is not empty")
    os.makedirs(out, exist_ok=True)
    from skillforge.predictive.library import build_reference_library
    lib, manifest, mpath = build_reference_library(os.path.join(out, "library"), a.names)
    cfg = config_mod.load_config(None, hybrid_sets(mpath, lib.root, a.timesteps))
    report = {"manifest": mpath, "manifest_hash": manifest["manifest_hash"], "capabilities": [r["name"] for r in manifest["skills"]], "checks": {}}
    t0 = time.perf_counter()
    report["env_check"] = check_env(cfg, a.env_steps)
    e = report["env_check"]
    report["checks"]["mask_is_5_plus_n_and_primitive_part_unchanged"] = e["mask_mismatch"] == 0
    report["checks"]["recommendations_legal"] = e["illegal_recommendations"] == 0
    report["checks"]["live_env_unchanged_by_simulation"] = e["live_state_changed_by_resolve"] == 0
    report["checks"]["executed_action_matches_resolution"] = e["executed_mismatch"] == 0
    report["checks"]["every_capability_available_somewhere"] = all(v > 0 for v in e["available"][5:])
    report["env_check_seconds"] = round(time.perf_counter() - t0, 1)

    from skillforge.train import train
    run_dir = os.path.join(out, "hybrid_run")
    t0 = time.perf_counter()
    summary = train(cfg, run_dir)
    report["train_seconds"] = round(time.perf_counter() - t0, 1)
    meta = json.load(open(os.path.join(run_dir, "meta.json")))
    tele = summary["hybrid_training"]
    report["training"] = {"timesteps": summary["total_timesteps"], "steps_per_second": summary["steps_per_second"], "final_eval": summary["final_eval"],
                          "skill_selection_rate": tele["skill_selection_rate"],
                          "actions": [{k: x[k] for k in ("name", "chosen", "available_rate")} for x in tele["actions"]],
                          "mean_interpreter_steps": tele["mean_interpreter_steps"]}
    report["checks"]["training_completed"] = summary["total_timesteps"] >= a.timesteps
    report["checks"]["metadata_records_predictive_skills"] = len((meta.get("hybrid") or {}).get("predictive", {}).get("skills", [])) == len(manifest["skills"])
    report["checks"]["policy_selected_capabilities"] = sum(x["chosen"] for x in tele["actions"][5:]) > 0

    from skillforge import replay as rp
    t0 = time.perf_counter()
    rec = rp.record(run_dir, "det_fixed")
    problems = rp.hard_problems(rp.verify(rec))
    with open(os.path.join(out, "replay_det_fixed.json"), "w") as f:
        json.dump(rec, f)
    hyb = rec.get("hybrid") or {}
    report["replay"] = {"steps": len(rec["actions"]), "problems": problems, "skill_selections": sum(1 for s in hyb.get("selected", []) if s >= 5),
                        "action_map": hyb.get("action_map"), "seconds": round(time.perf_counter() - t0, 1)}
    report["checks"]["replay_verifies_with_hybrid_selections"] = not problems and bool(hyb)

    from skillforge.envs import make_env
    from skillforge.skills.hybrid_env import find_hybrid
    std_cfg = config_mod.load_config(None, [s for s in hybrid_sets(mpath, lib.root, a.timesteps) if not s.startswith("hybrid.")])
    std = make_env(std_cfg)
    report["checks"]["standard_env_has_no_hybrid_or_simulator"] = find_hybrid(std) is None and std.action_space.n == 5
    std.close()
    report["passed"] = all(report["checks"].values())
    with open(os.path.join(out, "smoke.json"), "w") as f:
        json.dump(report, f, indent=1, default=str)
    for k, v in report["checks"].items():
        print(f"{'PASS' if v else 'FAIL'} {k}")
    print(f"resolve {e['resolve_ms']} ms per decision; training {report['training']['steps_per_second']} steps/s; skill selection rate "
          f"{report['training']['skill_selection_rate']:.3f}; report {os.path.join(out, 'smoke.json')}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
