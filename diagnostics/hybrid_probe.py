"""Replay the SAVED final models of the hybrid positive-control pilot on their own recorded evaluation suites and record, per step, what the policy chose and in which circumstance.

    python -m diagnostics.hybrid_probe --out runs/diagnostics/hybrid_probe
    python -m diagnostics.hybrid_probe --variants recorded no_controller --suites det_noop30

NOT an experiment and not training: no weights change, no new seed is used. The suites, the evaluation seed (10000), the start draws and the action rule are those of
`skillforge.evaluate` (`run_episodes`, `policy_act`, `isolated_rng`), so the `recorded` variant must reproduce `evals.jsonl` exactly; the script checks that (episode by episode:
score, steps, ticks, levels) and says so in its output. If the replay differs from the record, nothing derived from it should be trusted.

Variants (all on the frozen final hybrid model B unless noted; the mask edit happens at inference only, the policy was never trained that way, so an edited variant is a probe of
reliance, not an ablation experiment):
  recorded        the policy exactly as evaluated during training
  no_controller   the controller-clone skill's action is masked out
  no_flee         the flee skill's action is masked out
  no_skills       both skill actions masked out (primitive actions only)
Standard model A is replayed as `standard` (recorded policy) so that its actions can be compared with the same skills' actions.

Per step: selected index, executed primitive action, the 7-bit availability mask, the action each skill would take, the controller's own action (`baseline_action`), the policy's
probabilities, and the circumstance (maze distance to the nearest dangerous ghost, frightened ghosts, pellets left, level, lives, scatter/chase phase). Written to NPZ files
plus a JSON of the per-episode results and the replay check. Diagnostic only; production code and the diagnostic skills are untouched."""
import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from stable_baselines3.common.vec_env import VecEnvWrapper                     # noqa: E402

from skillforge import evaluate as ev                                          # noqa: E402
from skillforge.config import mask_mode                                        # noqa: E402
from skillforge.envs import base_env, make_vec_env, raw_observation, vec_action_masks   # noqa: E402
from skillforge.skills.api import build_state                                  # noqa: E402
from skillforge.skills.hybrid_env import build_space, find_hybrid              # noqa: E402
from skillforge.skills.maze import to_index                                    # noqa: E402

RUN_A, RUN_B = "runs/exp_hybrid_A_standard_s1", "runs/exp_hybrid_B_hybrid_s1"
VARIANTS = {"recorded": (), "no_controller": (6,), "no_flee": (5,), "no_skills": (5, 6)}
FIELDS = ("ep", "t", "selected", "executed", "mask", "flee", "clone", "controller", "danger", "n_danger", "frightened", "pellets", "level", "lives", "phase")


def inner_env(venv):
    while isinstance(venv, VecEnvWrapper):
        venv = venv.venv
    return venv.envs[0]


def context(env, space):
    """(state, skill results) of the env's current state, using the same builder and timers as the hybrid wrapper."""
    pe = env.unwrapped
    state = build_state(raw_observation(env), int(pe._obs.ticks), space.mask_mode, timers=pe.timers())
    return state, tuple(s.run(state, space.step_budget) for s in space.skills)


def danger_distance(state):
    ghosts = [g.get("tile") for g in state.get("ghosts") if g.get("dangerous")]
    if not ghosts:
        return -1, 0
    dist, _ = state._host.graph.bfs([to_index(t) for t in ghosts])
    d = dist[to_index(state.get("player").get("tile"))]
    return int(d), len(ghosts)


def probabilities(model, obs, mask):
    import torch
    with torch.no_grad():
        t, _ = model.policy.obs_to_tensor(obs)
        return model.policy.get_distribution(t, action_masks=mask).distribution.probs.cpu().numpy()[0]


def play(cfg, model, suite, space, hybrid, masked_off=()):
    """Run one suite exactly as skillforge.evaluate does; return (episodes, per-step arrays)."""
    venv = make_vec_env(cfg, 1, noop_max=suite["noop_max"])
    env, mode, det = inner_env(venv), mask_mode(cfg), suite["deterministic"]
    rows = []
    prev = {"ticks": 10 ** 9, "ep": -1}

    def act(obs):
        mask = vec_action_masks(venv, mode)
        edited = mask.copy()
        for i in masked_off:
            edited[0, i] = False
        a = int(model.predict(obs, deterministic=det, action_masks=edited)[0][0]) if masked_off else int(model.predict(obs, deterministic=det, action_masks=mask)[0][0])
        state, results = context(env, space)
        ticks = int(env.unwrapped._obs.ticks)
        if ticks < prev["ticks"]:
            prev["ep"] += 1
        prev["ticks"] = ticks
        d, nd = danger_distance(state)
        legal = np.zeros(5, dtype=bool)
        legal[list(state.get("legal_actions"))] = True
        if hybrid:
            res = find_hybrid(env)._resolution
            executed = res.resolve(a).primitive_action
        else:
            executed = a
        full = np.zeros(space.size, dtype=bool)
        full[:5] = legal
        for i, r in enumerate(results):
            full[5 + i] = r.usable
        probs = probabilities(model, obs, edited if masked_off else mask)
        rows.append((prev["ep"], int(state.get("time").get("ticks")), a, int(executed), int("".join("1" if m else "0" for m in full[::-1]), 2),
                     results[0].action if results[0].action is not None else -1, results[1].action if results[1].action is not None else -1,
                     base_env(venv).baseline_action(), d, nd, int(any(g.get("frightened") for g in state.get("ghosts"))), int(state.get("pellets_remaining")),
                     int(state.get("level").get("number")), int(state.get("stats").get("lives")), int(state.get("time").get("phase"))) + tuple(float(p) for p in probs))
        return np.array([a])

    with ev.isolated_rng(cfg["eval"]["seed"]):
        eps = ev.run_episodes(venv, act, suite["episodes"], cfg["eval"]["seed"])
    venv.close()
    cols = list(FIELDS) + [f"p{i}" for i in range(space.size if hybrid else 5)]
    arr = {c: np.array([r[i] for r in rows]) for i, c in enumerate(cols)}
    return eps, arr


def play_rule(cfg, suite, space, rule):
    """A model-free policy on the standard (non-hybrid) environment, through the evaluation loop of skillforge.evaluate.
    controller      the engine's own pathfinding controller (`baseline_action`); must reproduce runs/references/<eval_hash>/pathfinding.json
    clone_fallback  the diagnostic controller-clone skill's action whenever it returns one, else the controller's action (the clone alone is silent in about 6% of the states)"""
    venv = make_vec_env(cfg, 1, noop_max=suite["noop_max"])
    env = inner_env(venv)
    skill_uses = [0, 0]

    def act(obs):
        base = base_env(venv).baseline_action()
        if rule == "clone_fallback":
            _, results = context(env, space)
            skill_uses[1] += 1
            if results[1].action is not None:
                skill_uses[0] += 1
                return np.array([results[1].action])
        return np.array([base])

    with ev.isolated_rng(cfg["eval"]["seed"]):
        eps = ev.run_episodes(venv, act, suite["episodes"], cfg["eval"]["seed"])
    venv.close()
    return eps, skill_uses


def same(a, b):
    keys = ("score", "steps", "game_ticks", "levels_cleared", "deaths", "noop_start")
    return len(a) == len(b) and all(all(x[k] == y[k] for k in keys) for x, y in zip(a, b))


def recorded(run, suite, label="final"):
    rec = [r for r in (json.loads(line) for line in open(os.path.join(ROOT, run, "evals.jsonl"), encoding="utf-8")) if r["label"] == label][0]
    return rec["suites"][suite]["episodes"]


def main(argv=None):
    global RUN_A, RUN_B
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="runs/diagnostics/hybrid_probe")
    ap.add_argument("--run-a", default=RUN_A, help="the standard run (default: seed 1)")
    ap.add_argument("--run-b", default=RUN_B, help="the hybrid run (default: seed 1)")
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS) + ["standard"], choices=list(VARIANTS) + ["standard", "controller", "clone_fallback"])
    ap.add_argument("--native-library", help="use this build of the game core instead of pacman_gym/pacman_core.dll (build it from the committed pacman_core.c; the shared file is not touched)")
    ap.add_argument("--checkpoints", type=int, nargs="*", default=[], help="also replay these saved checkpoints (hybrid `recorded` and `standard`) on det_noop30, to follow the training progression")
    ap.add_argument("--suites", nargs="+", default=["det_noop30", "det_fixed", "sto_fixed"])
    a = ap.parse_args(argv)
    os.chdir(ROOT)
    RUN_A, RUN_B = a.run_a, a.run_b
    out_dir = os.path.join(ROOT, a.out)
    os.makedirs(out_dir, exist_ok=True)
    report = {}
    if a.native_library:
        import hashlib
        import pacman_gym.env as pgenv
        pgenv.LIB = os.path.abspath(a.native_library)
        report["_native_library"] = {"path": pgenv.LIB, "sha256": hashlib.sha256(open(pgenv.LIB, "rb").read()).hexdigest(),
                                     "note": "rebuilt from the committed pacman_core.c; the training runs used native_library_sha256 3ffeea33... (meta.json). The replay check below shows whether the game is identical."}
    cfg_b = ev.run_config(RUN_B)
    space = build_space(cfg_b)
    for variant in a.variants:
        run = RUN_A if variant in ("standard", "controller", "clone_fallback") else RUN_B
        cfg = ev.run_config(run)
        model = None if variant in ("controller", "clone_fallback") else ev.load_model(run)
        for suite in cfg["eval"]["suites"]:
            if suite["name"] not in a.suites:
                continue
            if variant not in ("recorded", "standard") and suite["name"] == "sto_fixed":
                continue
            t0 = time.time()
            if model is None:
                eps, uses = play_rule(cfg, suite, space, variant)
                entry = {"episodes": eps, "steps": int(sum(e["steps"] for e in eps)), "seconds": round(time.time() - t0, 1), "clone_action_used": uses}
                if variant == "controller":
                    ref = json.load(open(os.path.join(ROOT, "runs/references/7d0bf23cd2c43538/pathfinding.json"), encoding="utf-8"))["suites"][suite["name"]]["episodes"]
                    entry["reproduces_recorded_final_evaluation"] = same(eps, ref)
                report[f"{variant}/{suite['name']}"] = entry
                print(f"{variant:14s} {suite['name']:10s} episodes={len(eps)} completed={sum(1 for e in eps if e['levels_cleared'] >= 1)} reproduces_reference={entry.get('reproduces_recorded_final_evaluation')} "
                      f"clone_action_used={uses}", flush=True)
                json.dump(report, open(os.path.join(out_dir, "replay.json"), "w", encoding="utf-8"), indent=1)
                continue
            eps, arr = play(cfg, model, suite, space, hybrid=variant != "standard", masked_off=VARIANTS.get(variant, ()))
            np.savez_compressed(os.path.join(out_dir, f"{variant}__{suite['name']}.npz"), **arr)
            entry = {"episodes": eps, "steps": int(len(arr["t"])), "seconds": round(time.time() - t0, 1)}
            if variant in ("recorded", "standard"):
                entry["reproduces_recorded_final_evaluation"] = same(eps, recorded(run, suite["name"]))
            report[f"{variant}/{suite['name']}"] = entry
            done = sum(1 for e in eps if e["levels_cleared"] >= 1)
            print(f"{variant:14s} {suite['name']:10s} episodes={len(eps)} completed={done} steps={entry['steps']} seconds={entry['seconds']} "
                  f"reproduces_record={entry.get('reproduces_recorded_final_evaluation')}", flush=True)
            json.dump(report, open(os.path.join(out_dir, "replay.json"), "w", encoding="utf-8"), indent=1)
    for ck in a.checkpoints:
        for variant, run in (("recorded", RUN_B), ("standard", RUN_A)):
            cfg = ev.run_config(run)
            model = ev.load_model(run, ck)
            suite = [s for s in cfg["eval"]["suites"] if s["name"] == "det_noop30"][0]
            t0 = time.time()
            eps, arr = play(cfg, model, suite, space, hybrid=variant != "standard")
            np.savez_compressed(os.path.join(out_dir, f"{variant}_{ck}__det_noop30.npz"), **arr)
            entry = {"episodes": eps, "steps": int(len(arr["ep"])), "seconds": round(time.time() - t0, 1), "reproduces_recorded_evaluation": same(eps, recorded(run, "det_noop30", str(ck)))}
            report[f"{variant}_{ck}/det_noop30"] = entry
            print(f"{variant}_{ck:<8d} det_noop30 completed={sum(1 for e in eps if e['levels_cleared'] >= 1)} reproduces_record={entry['reproduces_recorded_evaluation']} seconds={entry['seconds']}", flush=True)
            json.dump(report, open(os.path.join(out_dir, "replay.json"), "w", encoding="utf-8"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
