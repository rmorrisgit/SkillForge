"""Validate the env: python -m pacman_gym.check  (run from c:/Users/ryanm/SkillForge).
Exit code: 0 if every check passed, non-zero if any failed."""
import sys, time
import numpy as np
import gymnasium as gym
from gymnasium.utils.env_checker import check_env

from pacman_gym.build import build
build()
import pacman_gym  # noqa: E402  (registers PacmanC-v0)
from pacman_gym import PacmanEnv  # noqa: E402


def pellets(obs):
    return int(np.isin(obs["tiles"], (2, 3)).sum())


def episode(env, policy, max_steps=200_000):
    obs, info = env.reset()
    errors, steps, total = 0, 0, 0.0
    prev = info
    while True:
        a = policy(env)
        obs, r, term, trunc, info = env.step(a)
        steps += 1; total += r
        errors += not env.observation_space.contains(obs)
        errors += r < 0
        errors += info["lives"] > prev["lives"] or info["level"] < prev["level"]
        errors += pellets(obs) != 244 - info["dots_eaten"]
        errors += total != info["score"]
        prev = info
        if term or trunc or steps >= max_steps:
            break
    errors += info["lives"] != 0 if term else 0
    return dict(steps=steps, score=info["score"], level=info["level"], lives=info["lives"],
                terminated=term, errors=errors)


def run(name, env, policy, n):
    t = time.perf_counter()
    eps = [episode(env, policy) for _ in range(n)]
    dt = time.perf_counter() - t
    steps = sum(e["steps"] for e in eps)
    print(f"{name:8s} episodes={n} steps={steps} ({steps/dt:,.0f} steps/s) "
          f"mean_score={np.mean([e['score'] for e in eps]):,.0f} max_score={max(e['score'] for e in eps):,} "
          f"max_level={max(e['level'] for e in eps)} all_terminated={all(e['terminated'] for e in eps)} "
          f"errors={sum(e['errors'] for e in eps)}")
    return sum(e["errors"] for e in eps) == 0 and all(e["terminated"] for e in eps)


if __name__ == "__main__":
    env = PacmanEnv()
    check_env(env, skip_render_check=True)
    print("check_env: passed")
    check_env(gym.make("PacmanC-v0").unwrapped, skip_render_check=True)
    print("check_env (gym.make): passed")

    # determinism: same actions -> same observations
    rng = np.random.default_rng(0)
    acts = rng.integers(0, 5, 3000)
    def trace(e):
        o, _ = e.reset(); out = [o["pacman"].copy()]
        for a in acts:
            o, _, term, _, _ = e.step(a); out.append(o["pacman"].copy())
            if term: break
        return np.array(out)
    failures = []  # check_env failures raise and exit non-zero on their own
    deterministic = np.array_equal(trace(env), trace(env))
    print("deterministic:", deterministic)
    if not deterministic:
        failures.append("not deterministic")

    # independent instances (each loads its own copy of the native library)
    other = PacmanEnv()
    o1, _ = env.reset(); o2, _ = other.reset()
    for _ in range(200):
        env.step(3)
    o2b = other._get_obs()
    independent = all(np.array_equal(o2[k], o2b[k]) for k in o2)
    print("instances independent:", independent)
    if not independent:
        failures.append("instances not independent")

    rng = np.random.default_rng(1)
    if not run("random", env, lambda e: int(rng.integers(0, 5)), 50):
        failures.append("random agent reported errors or unfinished episodes")
    if not run("baseline", env, lambda e: e.baseline_action(), 20):
        failures.append("baseline agent reported errors or unfinished episodes")
    r = PacmanEnv(render_mode="ansi"); r.reset(); print("ansi render after reset:\n" + r.render())

    if failures:
        print("check failed: " + "; ".join(failures), file=sys.stderr)
        sys.exit(1)
