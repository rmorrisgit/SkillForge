"""Native snapshot and predictive simulation benchmark (seconds, single process).

    python bench/snapshot_bench.py [--states 300] [--repeat 2000]

Measures: PacmanEnv.step; save_state; restore_state; fork; restore-by-replay from reset (the alternative a snapshot replaces); one SimContext
rollout set (every legal action, 20 steps, controller continuation); and each human-reference predictive capability per call. States come from
controller play with 20% random actions (seeded)."""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def per_call(fn, n):
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - t0) / n


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--states", type=int, default=300)
    p.add_argument("--repeat", type=int, default=2000)
    a = p.parse_args(argv)
    from pacman_gym import PacmanEnv
    from skillforge.predictive.reference import all_composed
    from skillforge.predictive.simulator import SimContext, Simulator
    from skillforge.skills.api import build_state
    from skillforge.skills.runtime import compile_skill

    env, other = PacmanEnv(), PacmanEnv()
    env.reset()
    rng = np.random.default_rng(0)
    actions = []
    for _ in range(400):
        x = env.baseline_action() if rng.random() > 0.2 else int(rng.integers(0, 5))
        actions.append(x)
        if env.step(x)[2]:
            env.reset()
            actions = []
    snap = env.save_state()
    rows = [("env.step (4 ticks, with observation copy)", per_call(lambda: (other.restore_state(snap), other.step(1)), a.repeat) - per_call(lambda: other.restore_state(snap), a.repeat)),
            ("save_state", per_call(env.save_state, a.repeat)),
            ("restore_state (with observation copy)", per_call(lambda: other.restore_state(snap), a.repeat)),
            ("snapshot size (bytes)", len(snap))]

    def replay():
        other.reset()
        for x in actions:
            other.step(x)
    rows.append((f"restore by replay from reset ({len(actions)} steps)", per_call(replay, 50)))
    t0 = time.perf_counter()
    f = env.fork()
    rows.append(("fork (new env with its own library copy + restore)", time.perf_counter() - t0))
    f.close()

    sim = Simulator()
    skills = {n: compile_skill(s) for n, s in all_composed().items()}
    states, game = [], PacmanEnv()
    obs, info = game.reset()
    for _ in range(a.states):
        states.append((game.save_state(), obs, info["ticks"], game.timers()))
        x = game.baseline_action() if rng.random() > 0.2 else int(rng.integers(0, 5))
        obs, _, done, _, info = game.step(x)
        if done:
            obs, info = game.reset()
    t = []
    for s, *_ in states:
        t0 = time.perf_counter()
        SimContext(sim, snapshot=s).outcomes(20, "controller")
        t.append(time.perf_counter() - t0)
    rows.append(("rollouts: all legal actions x 20 steps, controller (mean)", float(np.mean(t))))
    rows.append(("rollouts: same, p99", float(np.percentile(t, 99))))
    per_skill = {n: [] for n in skills}
    shared = []
    for s, raw, ticks, timers in states:
        ctx = SimContext(sim, snapshot=s)
        st = build_state(raw, ticks, "stationary", timers=timers, sim=ctx)
        t1 = time.perf_counter()
        for n, sk in skills.items():
            t0 = time.perf_counter()
            sk.run(st, 20000)
            per_skill[n].append(time.perf_counter() - t0)
        shared.append(time.perf_counter() - t1)
    for n, v in per_skill.items():
        rows.append((f"capability {n} per call (mean / p99)", (float(np.mean(v)), float(np.percentile(v, 99)))))
    rows.append(("all three capabilities on one decision, shared context (mean / p99)", (float(np.mean(shared)), float(np.percentile(shared, 99)))))
    for e in (env, other, game):
        e.close()
    sim.close()
    for name, v in rows:
        if isinstance(v, tuple):
            print(f"{name:72s} {v[0] * 1e3:9.3f} ms / {v[1] * 1e3:.3f} ms")
        elif isinstance(v, int):
            print(f"{name:72s} {v:9d}")
        else:
            print(f"{name:72s} {v * 1e6:9.1f} us")
    return 0


if __name__ == "__main__":
    sys.exit(main())
