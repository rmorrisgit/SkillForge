"""Does restoring branch points from native snapshots give EXACTLY the same counterfactual outcomes as the replay-based restore, and what does it save in a real evaluation?

    python -m diagnostics.snapshot_equivalence --pool-seed 9061 --points 80 --native-library PATH [--out runs/diagnostics/snapshot_equivalence_9061.json]

Uses the PPO-relative evaluator's own ReferenceRunner (primary reference, protocol-3 options as in capability evaluation) on a DEVELOPMENT pool seed. The same branch points are
played twice, once with restore_mode "replay" (reset + action prefix: the frozen protocols' method) and once with "snapshot" (opt-in), for every intervention: the reference alone,
random legal actions, the controller and a skill, at commits 1, 5 and 20. Every outcome dictionary must be identical. Wall time is reported for each phase SEPARATELY, because
restoring faster is not the same as evaluating faster: the branch itself (240 steps of PPO inference) is unchanged and dominates. The evaluator, its thresholds and its
protocol hash are not touched; no evidence is written to any protocol file."""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from diagnostics import feasibility as fz                  # noqa: E402
from skillforge.skills.runtime import compile_skill        # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pool-seed", type=int, default=9061)
    ap.add_argument("--points", type=int, default=80)
    ap.add_argument("--native-library")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    if a.native_library:
        import pacman_gym.env as pgenv
        pgenv.LIB = os.path.abspath(a.native_library)
    cfg, ev, proto_hash = fz.build_evaluator(a.pool_seed, integrity=True)
    runner = ev._reference_runners()[0]
    t0 = time.time()
    points = runner.collect_points(a.pool_seed, a.points, capture_snapshots=True)
    t_collect = time.time() - t0
    skill = compile_skill(fz.FLEE_WITHIN.replace("RADIUS", "3"))
    conds = [("reference", dict())]
    for c in (1, 5, 20):
        conds += [(f"random_legal c{c}", dict(mode="random_legal", commit=c)), (f"controller c{c}", dict(mode="controller", commit=c)), (f"skill c{c}", dict(skill=skill, commit=c))]
    results, timing, mismatches = {}, {}, []
    for restore in ("replay", "snapshot"):
        runner.use_snapshot_restore(restore == "snapshot")
        t0 = time.time()
        results[restore] = [[runner.play(p, **kw) for _, kw in conds] for p in points]
        timing[restore] = time.time() - t0
    # restore cost alone (no branch played)
    for restore in ("replay", "snapshot"):
        runner.use_snapshot_restore(restore == "snapshot")
        t0 = time.time()
        ok = sum(bool(runner.replay(p)[2]) for p in points)
        timing[f"restore_only_{restore}"] = time.time() - t0
        timing[f"restore_only_{restore}_ok"] = ok
    runner.use_snapshot_restore(False)
    for pi, (r, s) in enumerate(zip(results["replay"], results["snapshot"])):
        for ci, (x, y) in enumerate(zip(r, s)):
            if x != y:
                mismatches.append({"point": pi, "condition": conds[ci][0], "replay": x, "snapshot": y})
    n_branches = len(points) * len(conds)
    prefix = [len(p["prefix"]) for p in points]
    steps_replayed = sum(prefix)
    rep = {"pool_seed": a.pool_seed, "evaluation_protocol_hash": proto_hash, "points": len(points), "conditions": [c for c, _ in conds], "branches_compared": n_branches,
           "identical": not mismatches, "mismatches": len(mismatches), "first_mismatches": mismatches[:3],
           "prefix_steps": {"mean": steps_replayed / len(points), "max": max(prefix)},
           "seconds": {"collect_points_with_snapshots": round(t_collect, 2), "branches_replay_restore": round(timing["replay"], 2), "branches_snapshot_restore": round(timing["snapshot"], 2),
                       "restore_only_replay": round(timing["restore_only_replay"], 4), "restore_only_snapshot": round(timing["restore_only_snapshot"], 4)},
           "per_branch_ms": {"replay": round(1000 * timing["replay"] / n_branches, 2), "snapshot": round(1000 * timing["snapshot"] / n_branches, 2)},
           "per_restore_ms": {"replay": round(1000 * timing["restore_only_replay"] / len(points), 3), "snapshot": round(1000 * timing["restore_only_snapshot"] / len(points), 3)},
           "restore_speedup": round(timing["restore_only_replay"] / max(timing["restore_only_snapshot"], 1e-9), 1),
           "evaluation_speedup": round(timing["replay"] / max(timing["snapshot"], 1e-9), 3),
           "restore_state_matches": {"replay": timing["restore_only_replay_ok"], "snapshot": timing["restore_only_snapshot_ok"]}}
    print(json.dumps(rep, indent=1))
    if a.out:
        os.makedirs(os.path.dirname(os.path.join(ROOT, a.out)), exist_ok=True)
        json.dump(rep, open(os.path.join(ROOT, a.out), "w"), indent=1)
    ev.close() if hasattr(ev, "close") else None
    return 0 if not mismatches else 1


if __name__ == "__main__":
    raise SystemExit(main())
