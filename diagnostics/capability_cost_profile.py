"""Where does a capability's time go, and how much of it is neutral computation that several capabilities repeat on the same state?

    python -m diagnostics.capability_cost_profile [--native-library PATH] [--states 150] [--out runs/diagnostics/capability_cost_profile.json]

Runs the human-reference capabilities (diagnostics/reference_capabilities.py, ORIGINAL sources, unmodified) and the existing diagnostic specialists in the real skill interpreter on
states from a live game, with every helper builtin wrapped to record its name, arguments (the state excluded) and wall time. From that:
  per capability   wall time per call, interpreter steps, share of the time spent inside helper builtins (BFS maps, paths, tile searches) versus interpreting the skill's own code
  across them      per state, the helper calls that several capabilities make with IDENTICAL arguments: the time that a shared per-state cache would save, and the time that is
                   strategy-specific and cannot be shared
Nothing here changes the interpreter or the helpers; the wrappers only observe."""
import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--native-library", help="another build of the game core (default: pacman_gym/ of this checkout)")
    ap.add_argument("--states", type=int, default=150)
    ap.add_argument("--out", default="runs/diagnostics/capability_cost_profile.json")
    a = ap.parse_args(argv)
    import pacman_gym.env as pgenv
    if a.native_library:
        pgenv.LIB = os.path.abspath(a.native_library)
    from pacman_gym import PacmanEnv
    from diagnostics import feasibility as fz
    from diagnostics import reference_capabilities as rc
    from skillforge.skills.api import build_state
    from skillforge.skills.helpers import BUILTINS, KNOWN_NAMES
    from skillforge.skills.lang import ENTRY_POINT, compile_program, run_program
    log = []                                                         # (name, key, seconds) of the current call

    def wrap(name, f):
        def g(it, state, *args, **kw):
            t0 = time.perf_counter()
            r = f(it, state, *args, **kw)
            log.append((name, repr(args) + repr(sorted(kw.items())), time.perf_counter() - t0))
            return r
        g._skill_builtin = True                                      # the interpreter only calls functions carrying this marker (skillforge/skills/lang.py: builtin)
        return g
    wrapped = {k: (wrap(k, v) if k in ("action_between", "danger_distance", "danger_tiles", "distance_map", "find_tiles", "first_action", "is_danger_tile", "is_walkable", "manhattan", "maze_distance",
                                       "moves", "nearest", "neighbors", "opposite", "shortest_path", "step") else v) for k, v in BUILTINS.items()}
    sources = dict(rc.ORIGINAL)
    sources["diag_flee_within_3"] = fz.FLEE_WITHIN.replace("RADIUS", "3")
    programs = {n: compile_program(s, wrapped, KNOWN_NAMES) for n, s in sources.items()}
    plain = {n: compile_program(s, BUILTINS, KNOWN_NAMES) for n, s in sources.items()}
    env = PacmanEnv(frame_skip=4)
    env.reset()
    rng = np.random.default_rng(5)
    states = []
    for t in range(4000):
        if t % 20 == 0:
            states.append((env._get_obs(), int(env._obs.ticks), env.timers()))
            if len(states) >= a.states:
                break
        _, _, term, _, _ = env.step(env.baseline_action() if rng.random() > 0.1 else int(rng.integers(0, 5)))
        if term:
            env.reset()
    env.close()
    errors = {}
    per = {n: {"wall_ms": [], "wall_plain_ms": [], "steps": [], "helper_ms": [], "by_helper": {}, "calls": 0} for n in sources}
    shared = {"states": len(states), "calls_total": 0, "calls_duplicated": 0, "helper_ms_total": 0.0, "helper_ms_saved_by_sharing": 0.0, "by_helper": {}}
    for raw, ticks, timers in states:
        seen = {}
        for n, prog in programs.items():
            st = build_state(raw, ticks, "stationary", timers=timers)
            del log[:]
            t0 = time.perf_counter()
            try:
                _, steps = run_program(prog, wrapped, ENTRY_POINT, (st,), 50000)
            except Exception as e:                                   # a skill that errors on a state is not hidden: it is counted
                steps = 0
                errors[n] = errors.get(n, 0) + 1
            wall = time.perf_counter() - t0
            t1 = time.perf_counter()
            try:
                run_program(plain[n], BUILTINS, ENTRY_POINT, (build_state(raw, ticks, "stationary", timers=timers),), 50000)
            except Exception:
                pass
            plain_wall = time.perf_counter() - t1
            P = per[n]
            P["wall_ms"].append(1000 * wall)
            P["wall_plain_ms"].append(1000 * plain_wall)
            P["steps"].append(steps)
            P["helper_ms"].append(1000 * sum(x[2] for x in log))
            for name, key, dt in log:
                P["calls"] += 1
                b = P["by_helper"].setdefault(name, {"calls": 0, "ms": 0.0})
                b["calls"] += 1
                b["ms"] += 1000 * dt
                shared["calls_total"] += 1
                shared["helper_ms_total"] += 1000 * dt
                h = shared["by_helper"].setdefault(name, {"calls": 0, "duplicated": 0, "ms": 0.0, "ms_saved": 0.0})
                h["calls"] += 1
                h["ms"] += 1000 * dt
                k = (name, key)
                if k in seen:
                    shared["calls_duplicated"] += 1
                    shared["helper_ms_saved_by_sharing"] += 1000 * dt
                    h["duplicated"] += 1
                    h["ms_saved"] += 1000 * dt
                else:
                    seen[k] = True
    out = {"states": len(states), "errors_per_capability": errors, "per_capability": {}, "shared": shared}
    for n, P in per.items():
        w, wp = np.array(P["wall_ms"]), np.array(P["wall_plain_ms"])
        out["per_capability"][n] = {"mean_wall_ms_unwrapped": float(wp.mean()), "p99_wall_ms_unwrapped": float(np.percentile(wp, 99)), "mean_interpreter_steps": float(np.mean(P["steps"])),
                                    "p99_interpreter_steps": float(np.percentile(P["steps"], 99)), "helper_share_of_wall": float(np.sum(P["helper_ms"]) / max(w.sum(), 1e-9)),
                                    "helper_calls_per_state": P["calls"] / len(states), "top_helpers_ms_per_state": {k: round(v["ms"] / len(states), 4) for k, v in sorted(P["by_helper"].items(), key=lambda kv: -kv[1]["ms"])[:4]}}
    s = shared
    out["shared"]["duplicate_call_share"] = s["calls_duplicated"] / max(s["calls_total"], 1)
    out["shared"]["helper_time_saved_share"] = s["helper_ms_saved_by_sharing"] / max(s["helper_ms_total"], 1e-9)
    total_unwrapped = sum(v["mean_wall_ms_unwrapped"] for v in out["per_capability"].values())
    out["shared"]["sum_of_capabilities_ms_per_state"] = total_unwrapped
    out["shared"]["note"] = ("helper time is measured with the observing wrappers on, so the shares are of the wrapped time; unwrapped means are reported separately. 'saved by sharing' counts only "
                             "calls whose helper name AND arguments (state excluded) match an earlier call on the same state by a different capability or the same one")
    os.makedirs(os.path.dirname(os.path.join(ROOT, a.out)), exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, a.out), "w"), indent=1, sort_keys=True)
    for n, v in out["per_capability"].items():
        print(f"{n:20s} {v['mean_wall_ms_unwrapped']:6.2f} ms mean, p99 {v['p99_wall_ms_unwrapped']:6.2f}; steps {v['mean_interpreter_steps']:7.0f} (p99 {v['p99_interpreter_steps']:7.0f}); helper share {v['helper_share_of_wall']:.2f}; top {v['top_helpers_ms_per_state']}")
    print(f"sum {total_unwrapped:.2f} ms/state; duplicated helper calls {s['calls_duplicated']}/{s['calls_total']} ({out['shared']['duplicate_call_share']:.1%}); helper time saved by sharing {out['shared']['helper_time_saved_share']:.1%}")
    for k, v in sorted(s["by_helper"].items(), key=lambda kv: -kv[1]["ms"]):
        print(f"  {k:16s} calls {v['calls']:6d} duplicated {v['duplicated']:6d} ms {v['ms']:8.1f} saved {v['ms_saved']:7.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
