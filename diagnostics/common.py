"""Shared helpers for the reference-policy diagnostics (diagnostics/*.py). Diagnostics only: nothing here changes the frozen specialist
protocol, the evaluator, the library or any acceptance requirement. Results are written under runs/diagnostics/."""
import json
import os

import numpy as np

from skillforge.discovery import evaluator as ev_mod
from skillforge.envs import make_env, raw_observation
from skillforge.evaluate import load_model, run_config
from skillforge.masking import action_mask
from skillforge.config import mask_mode

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "runs", "diagnostics")
PPO_RUNS = {"score_ppo": "runs/score_1M_maskstationary_seed1", "speedrun_ppo": "runs/speedrun_1M_maskstationary_ent001_seed1"}


def out_path(name):
    os.makedirs(OUT, exist_ok=True)
    return os.path.join(OUT, name)


def load_ppo(run):
    d = os.path.join(ROOT, run)
    cfg = run_config(d)
    return cfg, load_model(d)


def ppo_policy(cfg, model, deterministic=True):
    mode = mask_mode(cfg)

    def act(obs, raw, pe):
        if mode == "none":
            return int(model.predict(obs, deterministic=deterministic)[0])
        mask = action_mask(raw, mode)
        return int(model.predict(obs, deterministic=deterministic, action_masks=mask)[0])
    return act


def controller_policy():
    return lambda obs, raw, pe: int(pe.baseline_action())


def play_episode(env, policy, rng, noop_max=30, max_steps=6000, sample_every=None):
    """One game on a wrapped env made with noop_max=0. The no-op start is explicit (recorded in `actions`), so the episode can be replayed
    from reset by its action list. Returns trace rows (see evaluator._death_contexts), the actions and optional branch samples."""
    obs, info = env.reset()
    pe = env.unwrapped
    actions = []
    term = trunc = False
    for _ in range(int(rng.integers(0, noop_max + 1))):
        obs, _, term, trunc, info = env.step(0)
        actions.append(0)
    noops = len(actions)
    trace, samples = [], []
    while not (term or trunc) and len(trace) < max_steps:
        raw = raw_observation(env)
        base = int(pe.baseline_action())
        a = policy(obs, raw, pe)
        t = raw["tiles"]
        trace.append((int(raw["stats"][1]), int(raw["stats"][2]), int(raw["stats"][0]), tuple(int(v) for v in raw["pacman"]),
                      tuple(tuple(int(v) for v in g) for g in raw["ghosts"]), 0, int(a), base, int(((t == 2) | (t == 3)).sum()), int((t == 3).sum())))
        if sample_every and len(trace) % sample_every == 0:
            samples.append({"n": len(actions), "raw": {k: np.array(v, copy=True) for k, v in raw.items()}, "ticks": int(info["ticks"]),
                            "timers": pe.timers(), "policy_action": int(a), "controller_action": base})
        obs, _, term, trunc, info = env.step(a)
        actions.append(a)
    return {"trace": trace, "actions": actions, "noop_start": noops, "terminated": bool(term), "samples": samples}


def graph_of(env):
    from skillforge.skills.maze import blocked_bytes, graph_for
    return graph_for(blocked_bytes(raw_observation(env)["tiles"]))


def write_json(name, obj):
    with open(out_path(name), "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=1, default=str)
