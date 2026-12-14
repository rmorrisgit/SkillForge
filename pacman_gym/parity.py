"""Native vs WASM parity: python -m pacman_gym.parity [--strict]  (run from the repository root).
Records a native trace through the Gymnasium env's ctypes core (random actions with varied frame_skip,
plus full pathfinding-baseline games), then replays it in pacman_core[_strict].wasm under Node."""
import hashlib, json, os, subprocess, sys
import numpy as np
from pacman_gym import PacmanEnv

WEB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")

OBS_DATA_BYTES = 942


def digest(env):
    return hashlib.sha1(bytes(env._obs)[:OBS_DATA_BYTES]).hexdigest()[:16]


def record(env, policy, num_steps=None, num_games=None):
    entries, games, steps = [], 0, 0
    env.reset(); entries.append([0, 0, 0, 0, 0, digest(env)])
    while True:
        action, frame_skip = policy()
        baseline = env.baseline_action()
        env.frame_skip = frame_skip
        _, _, term, _, info = env.step(action)
        steps += 1
        entries.append([1, int(action), frame_skip, baseline, int(term), digest(env)])
        if term:
            games += 1
            if num_games and games >= num_games:
                return entries, info
            env.reset(); entries.append([0, 0, 0, 0, 0, digest(env)])
        if num_steps and steps >= num_steps:
            return entries, info


if __name__ == "__main__":
    strict = "--strict" in sys.argv
    cm = "strict" if strict else "legacy"
    env = PacmanEnv(collision_mode=cm)
    rng = np.random.default_rng(0)
    rand, _ = record(env, lambda: (int(rng.integers(0, 5)), int(rng.integers(1, 9))), num_steps=30000)
    base, info = record(env, lambda: (env.baseline_action(), 4), num_games=3)
    path = os.path.join(WEB, "trace.json")
    with open(path, "w") as f:
        json.dump({"collision_mode": cm, "entries": rand + base}, f)
    print(f"native trace ({cm}): {len(rand)} random-action entries, {len(base)} baseline entries "
          f"(3 games, last score {info['score']}, level {info['level'] + 1})")
    r = subprocess.run(["node", os.path.join(WEB, "parity.mjs"), path], capture_output=True, text=True)
    print(r.stdout.strip(), r.stderr.strip()[-2000:])
    print("PARITY:", "identical" if r.returncode == 0 else "MISMATCH")
    sys.exit(r.returncode)
