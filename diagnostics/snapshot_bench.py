"""Reproducible benchmarks of native snapshots and counterfactual simulation. Development scratch measurements only: nothing here changes a protocol or evaluates a skill.

    python -m diagnostics.snapshot_bench [--native-library PATH] --out runs/diagnostics/snapshot_bench.json [--quick]

Sections (all medians of repeated timings, one process, single thread; the machine is shared, so absolute numbers are upper bounds):
  micro      snapshot/restore cost at the native-call, ctypes-method and wrapped-environment levels; snapshot size
  throughput simulation steps per second at each layer, to separate native cost from Python binding cost; controller versus fixed-action continuation
  restore    cost of reaching a branch point: replay from reset by prefix length, native snapshot restore, wrapped restore
  branch     complete evaluation of K candidate actions for H decisions: replay-restore, snapshot-restore (wrapped env) and the private forward model, under heading, controller and
             frozen-PPO continuations (PPO inference is measured, since it is what the real evaluator pays)
  training   estimated added cost of a predictive capability in a 1M-step, 8-environment training run, evaluated every decision or only when selected
The restore speedup is NOT the evaluation speedup: both are reported."""
import argparse
import json
import os
import statistics
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def med(fn, n, warm=2):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


def per_call(fn, calls, reps=5):
    """Median seconds per call of fn, timed in batches of `calls` to amortise the timer."""
    def batch():
        for _ in range(calls):
            fn()
    return med(batch, reps) / calls


def game(env, n, seed, eps):
    rng = np.random.default_rng(seed)
    env.reset()
    acts = []
    for _ in range(n):
        a = env.baseline_action() if rng.random() > eps else int(rng.integers(0, 5))
        _, _, term, _, _ = env.step(a)
        acts.append(a)
        if term:
            break
    return acts


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--native-library", help="another build of the game core (default: pacman_gym/ of this checkout)")
    ap.add_argument("--out", default="runs/diagnostics/snapshot_bench.json")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)
    import pacman_gym.env as pgenv
    if a.native_library:
        pgenv.LIB = os.path.abspath(a.native_library)
    from pacman_gym import PacmanEnv
    from skillforge import config as C
    from skillforge import forward as fw
    from skillforge import snapshots as snaps
    from skillforge.adapters.pacman_forward import PacmanForward
    from skillforge.envs import make_env, raw_observation
    from skillforge.features import features_v2
    from skillforge.masking import action_mask
    import ctypes
    import hashlib
    res = {"native_library_sha256": hashlib.sha256(open(pgenv.LIB, "rb").read()).hexdigest(), "quick": a.quick, "python": sys.version.split()[0]}
    reps = 3 if a.quick else 7

    # ---- micro
    e = PacmanEnv(frame_skip=4)
    acts = game(e, 700, 1, 0.02)
    e.reset()
    for x in acts[:250]:                               # a state in the MIDDLE of a game: a snapshot from the end of a game would make every timed step return at once
        e.step(x)
    assert len(acts) >= 500, "the benchmark game ended too early to time steps"
    snap = e.save_state()
    blob = snap.data                                   # the native bytes (pacman_gym.Snapshot.data)
    buf = ctypes.create_string_buffer(len(blob))
    lib = e._lib
    noop_call = per_call(lib.pm_snapshot_size, 20000, reps)                                    # a trivial native call: the ctypes floor
    res["micro"] = {
        "snapshot_bytes": len(blob), "full_state_struct_bytes": int(lib.pm_full_state_size()), "ctypes_call_floor_us": round(noop_call * 1e6, 3),
        "native_save_us": round(per_call(lambda: lib.pm_save(buf), 20000, reps) * 1e6, 3),
        "native_restore_us": round(per_call(lambda: lib.pm_restore(blob, e._pobs), 20000, reps) * 1e6, 3),
        "env_snapshot_us": round(per_call(e.save_state, 5000, reps) * 1e6, 3),
        "env_restore_with_observation_us": round(per_call(lambda: e.restore_state(snap), 5000, reps) * 1e6, 3),
        "state_digest_us": round(per_call(e.state_hash, 5000, reps) * 1e6, 3),
    }
    w = make_env(C.load_config(None, ["mask.mode=\"stationary\"", "reward.objective=\"speedrun\""]), noop_max=0)
    w.reset()
    for x in acts[:300]:
        w.step(x)
    ws = snaps.capture(w)
    res["micro"]["wrapped_capture_us"] = round(per_call(lambda: snaps.capture(w), 3000, reps) * 1e6, 3)
    res["micro"]["wrapped_restore_us"] = round(per_call(lambda: snaps.restore(w, ws), 3000, reps) * 1e6, 3)
    res["micro"]["pool_of_1500_points_snapshot_MB"] = round(1500 * len(blob) / 1e6, 2)

    # ---- throughput (steps per second)
    e.restore_state(snap)
    seq = np.array(acts[250:450], np.int8)                  # the 200 recorded actions that follow the snapshot: the game stays alive throughout

    def rate(fn, steps, reps=reps):
        t = med(fn, reps)
        return round(steps / t)
    pobs = e._pobs

    def many_fixed():
        lib.pm_restore(blob, pobs)
        e.step_many(seq)

    def many_ctrl():
        lib.pm_restore(blob, pobs)
        e.step_many(np.full(200, -1, np.int8))

    def ctypes_loop():
        lib.pm_restore(blob, pobs)
        for x in acts[250:450]:
            lib.pm_step(x, 4, pobs)

    def ctypes_ctrl():
        lib.pm_restore(blob, pobs)
        for _ in range(200):
            lib.pm_step(lib.pm_bfs_action(), 4, pobs)

    def env_step():
        lib.pm_restore(blob, pobs)
        for x in acts[250:450]:
            e.step(x)

    def wrapped_step():
        snaps.restore(w, ws)
        for x in acts[300:500]:
            w.step(x)
    res["throughput_steps_per_s"] = {
        "native_fixed_actions_one_call": rate(many_fixed, 200), "native_controller_one_call": rate(many_ctrl, 200),
        "ctypes_loop_fixed_actions": rate(ctypes_loop, 200), "ctypes_loop_controller": rate(ctypes_ctrl, 200),
        "PacmanEnv.step_numpy_obs": rate(env_step, 200), "wrapped_env_step_training_stack": rate(wrapped_step, 200)}
    t = res["throughput_steps_per_s"]
    res["throughput_note"] = ("native_fixed_actions_one_call is the engine's own speed; the gap to ctypes_loop is binding overhead per step, the gap to PacmanEnv.step is observation "
                              "conversion, the gap to wrapped_env_step is the wrapper stack; controller steps cost the pathfinding search on top")
    res["binding_overhead_us_per_step"] = {"ctypes_vs_native": round(1e6 / t["ctypes_loop_fixed_actions"] - 1e6 / t["native_fixed_actions_one_call"], 2),
                                           "numpy_obs_vs_ctypes": round(1e6 / t["PacmanEnv.step_numpy_obs"] - 1e6 / t["ctypes_loop_fixed_actions"], 2),
                                           "wrapper_stack_vs_env": round(1e6 / t["wrapped_env_step_training_stack"] - 1e6 / t["PacmanEnv.step_numpy_obs"], 2)}

    # ---- restore cost by prefix length
    longgame = game(PacmanEnv(frame_skip=4), 2600, 2, 0.02)
    prefixes = [n for n in (100, 300, 1000, 2000) if n <= len(longgame)]
    rst = {}
    for n in prefixes:
        pre = longgame[:n]

        def replay_wrapped(pre=pre):
            w.reset()
            for x in pre:
                w.step(int(x))

        def replay_env(pre=pre):
            e.reset()
            for x in pre:
                e.step(int(x))

        def replay_native(pre=pre):
            e.reset()
            e.step_many(np.asarray(pre, np.int8))
        rst[str(n)] = {"replay_wrapped_env_ms": round(1000 * med(replay_wrapped, max(reps // 2, 2)), 3), "replay_PacmanEnv_ms": round(1000 * med(replay_env, max(reps // 2, 2)), 3),
                       "replay_native_one_call_ms": round(1000 * med(replay_native, reps), 4)}
    w.reset()
    for x in longgame[:1000]:
        w.step(int(x))
    ws1000 = snaps.capture(w)
    res["restore_by_prefix"] = {"prefix_steps": rst, "wrapped_snapshot_restore_ms": round(1000 * per_call(lambda: snaps.restore(w, ws1000), 2000, reps), 4),
                                "native_snapshot_restore_ms": res["micro"]["native_restore_us"] / 1000}

    # ---- branch evaluation
    from diagnostics import feasibility as fz
    cfg, ev, _ = fz.build_evaluator(9061, integrity=True)
    runner = ev._reference_runners()[0]
    model = runner.model

    def ppo_action(raw):
        return int(model.predict(features_v2(raw), deterministic=True, action_masks=action_mask(raw, "stationary"))[0])
    t_ppo = per_call(lambda: ppo_action(raw_observation(w)), 300, reps)
    res["ppo_inference_ms_per_decision"] = round(t_ppo * 1000, 3)

    fm = PacmanForward()
    n_state = 500 if len(longgame) >= 500 else len(longgame) // 2
    pre = [int(x) for x in longgame[:n_state]]
    w.reset()
    for x in pre:
        w.step(x)
    wsnap = snaps.capture(w)
    live_native = w.unwrapped.save_state()
    ppo_cont = fw.External(ppo_action, "ppo")
    conts = {"heading": fw.Heading(), "controller": fw.Controller(), "ppo": ppo_cont}
    branch = {}
    horizons = (10, 20, 40) if a.quick else (10, 20, 40, 80, 160)
    Ks = (1, 3, 5)

    def branch_wrapped(K, H, cont, restore):
        for act in (1, 2, 3, 4, 0)[:K]:
            if restore == "replay":
                w.reset()
                for x in pre:
                    w.step(x)
            else:
                snaps.restore(w, wsnap)
            w.step(act)
            for _ in range(H - 1):
                if cont == "heading":
                    w.step(0)
                elif cont == "controller":
                    w.step(w.unwrapped.baseline_action())
                else:
                    w.step(ppo_action(raw_observation(w)))

    def branch_forward(K, H, cont):
        fm.load(live_native)
        cands = fm.candidates()[:K]
        fw.lookahead(fm, live_native, conts[cont], fw.Budget(horizon=H, max_steps=10 ** 6), candidates=cands)
    for cont in ("heading", "controller", "ppo"):
        for K in Ks:
            for H in horizons:
                if cont == "ppo" and K * H > 400:
                    nrep = 1
                else:
                    nrep = max(reps // 3, 1)
                row = {"replay_restore_wrapped_ms": round(1000 * med(lambda: branch_wrapped(K, H, cont, "replay"), nrep, 1), 2),
                       "snapshot_restore_wrapped_ms": round(1000 * med(lambda: branch_wrapped(K, H, cont, "snapshot"), nrep, 1), 2),
                       "private_forward_model_ms": round(1000 * med(lambda: branch_forward(K, H, cont), nrep, 1), 2)}
                row["snapshot_vs_replay_speedup"] = round(row["replay_restore_wrapped_ms"] / row["snapshot_restore_wrapped_ms"], 2)
                row["forward_vs_replay_speedup"] = round(row["replay_restore_wrapped_ms"] / row["private_forward_model_ms"], 2)
                branch[f"{cont}|K={K}|H={H}"] = row
                print(f"{cont:10s} K={K} H={H:3d}  replay {row['replay_restore_wrapped_ms']:9.2f} ms  snapshot {row['snapshot_restore_wrapped_ms']:9.2f} ms  forward {row['private_forward_model_ms']:9.2f} ms", flush=True)
    res["branch_eval"] = {"prefix_steps": n_state, "rows": branch,
                          "note": "replay/snapshot columns step the full training wrapper stack (what ReferenceRunner does); the forward column is the private native model with fact extraction (what a predictive capability would use)"}

    # ---- training estimate
    base_ms = {"A_standard_per_decision_ms": 0.622, "B_two_skills_per_decision_ms": 1.677}                      # measured: 622 s and 1677 s for 1M steps (docs/ADVANCED_CAPABILITY_FEASIBILITY.md)
    est = {}
    for cont, key in (("heading", "heading"), ("controller", "controller")):
        for K, H in ((5, 10), (5, 20), (5, 40)):
            ms = branch[f"{key}|K={K}|H={H}"]["private_forward_model_ms"] if f"{key}|K={K}|H={H}" in branch else None
            if ms is None:
                continue
            for rate_name, rate_v in (("every_decision", 1.0), ("selected_0.23pct", 0.0023), ("selected_5pct", 0.05), ("selected_20pct", 0.20)):
                est[f"{cont}|K={K}|H={H}|{rate_name}"] = {"ms_per_decision": round(ms * rate_v, 4), "added_hours_per_1M_steps": round(ms * rate_v * 1e6 / 3.6e6, 2)}
    res["training_estimate"] = {"measured_baselines": base_ms, "assumption": "8 environments in one process (DummyVecEnv): capability cost is serial, so 1M decisions cost 1M evaluations; "
                                "PPO continuation is excluded (a deployed capability cannot query the policy being trained); numbers are added to the 10-minute standard run", "rows": est}
    os.makedirs(os.path.dirname(os.path.join(ROOT, a.out)), exist_ok=True)
    json.dump(res, open(os.path.join(ROOT, a.out), "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("micro", "throughput_steps_per_s", "binding_overhead_us_per_step", "restore_by_prefix", "ppo_inference_ms_per_decision")}, indent=1))
    fm.close()
    w.close()
    e.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
