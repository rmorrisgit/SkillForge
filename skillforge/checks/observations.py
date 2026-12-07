"""Observation checks: features_v1 and features_v2 match the raw observation at every step of the pathfinding game
(features_v2's window against an independent cell-by-cell reference), keep the raw observation accessible and leave
the game unchanged."""
import warnings
import numpy as np
from gymnasium.utils.env_checker import check_env

from pacman_gym import PacmanEnv
from skillforge.checks import check, pathfinding_episode, with_env
from skillforge.envs import make_env, make_vec_env, raw_observation
from skillforge.evaluate import reference_act, run_episodes


def features_cfg(cfg, rep="features_v1"):
    c = with_env(cfg, policy_obs=rep)
    c["normalize"]["obs_keys"] = []
    return c


def check_features_v1(cfg, raw_episode):
    from skillforge.observations import COLS, PLAYFIELD_H, PLAYFIELD_W, ROW0, TILE, features_v1
    fcfg = features_cfg(cfg)
    env = make_env(fcfg)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        check_env(env, skip_render_check=True)
    check("gymnasium check_env passes with features_v1", True)
    raw_env = PacmanEnv()
    obs, _ = env.reset(seed=0)
    robs, _ = raw_env.reset()
    space, keys = env.observation_space, {"pellets", "power_pills", "pacman", "ghosts", "stats"}
    bad = {k: 0 for k in ("raw access", "pure function", "space", "grids", "pellet count", "pacman", "ghosts", "stats")}
    states, steps = set(), 0
    while True:
        r = raw_observation(env)
        bad["raw access"] += not all(np.array_equal(r[k], robs[k]) for k in robs)
        f = features_v1(robs)
        bad["pure function"] += not (set(obs) == keys and all(np.array_equal(obs[k], f[k]) for k in keys))
        bad["space"] += not space.contains(obs)
        t, p, g, s = robs["tiles"], robs["pacman"].astype(int), robs["ghosts"].astype(int), robs["stats"]
        bad["grids"] += not (np.array_equal(obs["pellets"], (t == 2)) and np.array_equal(obs["power_pills"], (t == 3)))
        bad["pellet count"] += int(obs["pellets"].sum() + obs["power_pills"].sum()) != 244 - int(s[3])
        q = obs["pacman"]
        x = int(round(q[0] * (COLS - 1))) * TILE + TILE // 2 + int(round(q[2] * 4))
        y = (int(round(q[1] * 30)) + ROW0) * TILE + TILE // 2 + int(round(q[3] * 4))
        bad["pacman"] += not (x == p[0] and y == p[1] and q[4:].sum() == 1 and int(q[4:].argmax()) == p[2])
        G = obs["ghosts"]
        gx = p[0] + np.rint(G[:, 0] * PLAYFIELD_W).astype(int)
        gy = p[1] + np.rint(G[:, 1] * PLAYFIELD_H).astype(int)
        bad["ghosts"] += not (np.array_equal(gx, g[:, 0]) and np.array_equal(gy, g[:, 1])
                              and (G[:, 2:6].sum(1) == 1).all() and np.array_equal(G[:, 2:6].argmax(1), g[:, 2])
                              and (G[:, 6:].sum(1) == 1).all() and np.array_equal(G[:, 6:].argmax(1), g[:, 3]))
        st = obs["stats"]
        bad["stats"] += not (round(st[0] * 3) == s[1] and round(st[1] * 20) == min(s[2], 20) and round(st[2] * 244) == s[3]
                             and st[3] == s[4])
        states |= set(g[:, 3].tolist())
        a = raw_env.baseline_action()
        obs, _, term, trunc, info = env.step(a)
        robs, _, rterm, _, _ = raw_env.step(a)
        steps += 1
        if term or trunc or rterm:
            break
    check("features_v1 matches the raw observation at every step of the pathfinding game", not any(bad.values()) and term == rterm,
          f"{steps} steps, mismatches={bad}, ghost states seen={sorted(states)}")
    check("features_v1 leaves the game unchanged (same score)", info["score"] == raw_episode["score"] == 10560, str(info["score"]))
    env.close(); raw_env.close()
    venv = make_vec_env(fcfg, 1)
    eps = run_episodes(venv, reference_act("pathfinding", venv, 0), 1, 0)
    check("pathfinding through a features_v1 vector env reproduces the raw game metrics", eps[0] == raw_episode)
    venv.close()


def reference_local(raw, radius=5):
    """Cell-by-cell reference for the features_v2 window (independent of the vectorised implementation)."""
    tiles, p, g = raw["tiles"], raw["pacman"].astype(int), raw["ghosts"].astype(int)
    px, py, n = p[0] // 8, p[1] // 8 - 3, 2 * radius + 1
    out = np.zeros((5, n, n), np.float32)
    ghost_tiles = [(gx // 8, gy // 8 - 3, s) for gx, gy, _, s, _ in g]
    for i in range(n):
        for j in range(n):
            row, col = py + i - radius, (px + j - radius) % 28
            if not 0 <= row < 31:
                out[0, i, j] = 1
                continue
            t = tiles[row, col]
            out[0, i, j], out[1, i, j], out[2, i, j] = t in (1, 4), t == 2, t == 3
            for gc, gr, s in ghost_tiles:
                if (gr, gc) == (row, col):
                    if s in (1, 2):
                        out[3, i, j] = 1
                    elif s == 3:
                        out[4, i, j] = 1
    return out


def check_features_v2(cfg, raw_episode):
    from skillforge.observations import features_v1
    env = make_env(features_cfg(cfg, "features_v2"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        check_env(env, skip_render_check=True)
    check("gymnasium check_env passes with features_v2", True)
    raw_env = PacmanEnv()
    obs, _ = env.reset(seed=0)
    robs, _ = raw_env.reset()
    bad = {"raw access": 0, "space": 0, "features_v1 part": 0, "local window": 0}
    marked = {3: 0, 4: 0}
    steps = 0
    while True:
        r = raw_observation(env)
        bad["raw access"] += not all(np.array_equal(r[k], robs[k]) for k in robs)
        bad["space"] += not env.observation_space.contains(obs)
        v1 = features_v1(robs)
        bad["features_v1 part"] += not (set(obs) == set(v1) | {"local"} and all(np.array_equal(obs[k], v1[k]) for k in v1))
        ref = reference_local(robs)
        bad["local window"] += not np.array_equal(obs["local"], ref)
        for ch in marked:
            marked[ch] += int(ref[ch].sum() > 0)
        a = raw_env.baseline_action()
        obs, _, term, trunc, info = env.step(a)
        robs, _, rterm, _, _ = raw_env.step(a)
        steps += 1
        if term or trunc or rterm:
            break
    check("features_v2 = features_v1 + local window, exact at every step of the pathfinding game",
          not any(bad.values()) and info["score"] == raw_episode["score"] and marked[3] > 0 and marked[4] > 0,
          f"{steps} steps, mismatches={bad}, steps with a dangerous/frightened ghost in the window={marked}")
    env.close(); raw_env.close()


def run(ctx):
    e = pathfinding_episode(ctx)
    check_features_v1(ctx["cfg"], e)
    check_features_v2(ctx["cfg"], e)
