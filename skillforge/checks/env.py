"""Environment checks: the factory leaves PacmanEnv unchanged, seeded no-op starts are reproducible and replayable,
TimeLimit truncates, episode metrics match the known pathfinding game, and the evaluator reads real reset infos."""
import json, warnings
import numpy as np
from gymnasium.utils.env_checker import check_env

from pacman_gym import PacmanEnv
from skillforge.checks import check, pathfinding_episode, trace, with_env
from skillforge.envs import make_env, make_vec_env, normalize


def run(ctx):
    cfg = ctx["cfg"]
    acts = np.random.default_rng(0).integers(0, 5, 2000)

    raw, fac = PacmanEnv(), make_env(cfg)
    t_raw, _ = trace(raw, acts)
    t_fac, info = trace(fac, acts, seed=123)
    check("factory (noop_max=0) reproduces PacmanEnv exactly", t_raw == t_fac and info["noop_start"] == 0, f"{len(t_raw)} steps")
    fac.close()

    env = make_env(with_env(cfg, noop_max=30))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # check_env warns that the env is wrapped
        check_env(env, skip_render_check=True)
    check("gymnasium check_env passes on the factory env (noop_max=30)", True)
    starts = [env.reset(seed=s)[1]["noop_start"] for s in range(20)]
    check("noop_start varies across seeds and stays within 0..30", len(set(starts)) > 5 and 0 <= min(starts) and max(starts) <= 30, str(starts))
    a1, i1 = trace(env, acts, seed=7)
    a2, _ = trace(env, acts, seed=7)
    check("same seed -> identical episode", a1 == a2)
    k = i1["noop_start"]
    raw.reset()
    for _ in range(k):
        raw.step(0)
    replay = [None]
    for a in acts[:len(a1) - 1]:
        o, _, term, trunc, inf = raw.step(int(a))
        replay.append(o["pacman"].tobytes() + o["ghosts"].tobytes() + np.int64(inf["score"]).tobytes())
    check("episode replays from (noop_start, actions) on a bare PacmanEnv", replay[1:] == a1[1:], f"noop_start={k}")
    env.close(); raw.close()

    env = make_env(with_env(cfg, max_episode_steps=50))
    env.reset()
    for n in range(1, 51):
        _, _, term, trunc, _ = env.step(0)
        if term or trunc:
            break
    check("TimeLimit truncates at max_episode_steps", n == 50 and trunc and not term, f"step {n}")
    env.close()

    e = pathfinding_episode(ctx)
    check("metrics match the known pathfinding game", e["score"] == 10560 and e["levels_cleared"] == 3 and e["deaths"] == 3
          and e["terminated"] and len(e["level_clear_ticks"]) == 3 and e["steps"] == 2836
          and e["pellets_per_level"] == [244, 244, 244, 168] and e["first_level_fraction"] == 1.0, json.dumps(e))
    from skillforge.metrics import reliable, summarize
    s = summarize([e])
    check("pellet and reliability metrics: one successful episode is not reliable completion",
          s["completion_rate"] == 1.0 and s["episodes_completing_first_level"] == 1 and not reliable(s)
          and reliable(summarize([e] * 10)) and s["pellets_per_level"]["max"] == 244 and s["score"]["median"] == 10560)

    # regression: VecNormalize keeps its own empty reset_infos; the evaluator must read the inner VecEnv's
    from skillforge.evaluate import reference_act, reset_info, run_episodes
    for noop in (0, 30):
        vn = normalize(make_vec_env(with_env(cfg, noop_max=noop), 1), cfg, training=False)
        vn.seed(3)
        vn.reset()
        ri = reset_info(vn)
        ok = ({"lives", "level", "noop_start", "ticks"} <= set(ri) and ri["lives"] == 3
              and ri["level"] == 0 and (noop == 0) == (ri["noop_start"] == 0))
        eps = run_episodes(vn, reference_act("pathfinding", vn, 0), 2, 3)
        check(f"evaluator reads real reset infos through VecNormalize (noop_max={noop}) and pathfinding metrics are consistent",
              ok and all(x["deaths"] == 3 and x["noop_start"] == y for x, y in zip(eps, [ri["noop_start"], eps[1]["noop_start"]]))
              and (noop or eps[0] == e), f"reset info {ri}")
        vn.close()
