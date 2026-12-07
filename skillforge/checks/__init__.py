"""Shared helpers for the training-infrastructure checks (run them with: python -m skillforge.check).

Each module in this package covers one area and exposes run(ctx); ctx is a dict shared between areas (the resolved
comparison_v1 config, and the pathfinding reference episode once the env area has run)."""
import copy, os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CONFIG = os.path.join(ROOT, "configs", "comparison_v1.toml")
failures = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""), flush=True)
    if not ok:
        failures.append(name)


def trace(env, actions, seed=None):
    obs, info = env.reset(seed=seed)
    out = [obs["pacman"].tobytes() + obs["ghosts"].tobytes()]
    for a in actions:
        obs, _, term, trunc, info = env.step(int(a))
        out.append(obs["pacman"].tobytes() + obs["ghosts"].tobytes() + np.int64(info["score"]).tobytes())
        if term or trunc:
            break
    return out, info


def with_env(cfg, **env):
    c = copy.deepcopy(cfg)
    c["env"].update(env)
    return c


def flat(d, prefix=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flat(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def wrapper_types(env):
    out = []
    while hasattr(env, "env"):
        out.append(type(env).__name__)
        env = env.env
    return out


def raises(fn, exc):
    try:
        fn()
    except exc:
        return True
    return False


def pathfinding_episode(ctx):
    """The pathfinding reference game's metrics (computed once by the env area)."""
    if "raw_episode" not in ctx:
        from skillforge.envs import make_vec_env
        from skillforge.evaluate import reference_act, run_episodes
        venv = make_vec_env(ctx["cfg"], 1)
        ctx["raw_episode"] = run_episodes(venv, reference_act("pathfinding", venv, 0), 1, 0)[0]
        venv.close()
    return ctx["raw_episode"]
