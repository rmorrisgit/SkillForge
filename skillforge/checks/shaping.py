"""Reward-shaping checks: the optional life-loss penalty is off by default, applies exactly once per life lost
(including the last), and changes nothing but the training reward."""
import numpy as np

from pacman_gym import PacmanEnv
from skillforge import config as config_mod
from skillforge.checks import check, pathfinding_episode, raises, with_env, wrapper_types
from skillforge.envs import make_env, make_vec_env
from skillforge.evaluate import reference_act, run_episodes


def run(ctx):
    cfg, raw_episode = ctx["cfg"], pathfinding_episode(ctx)
    h = config_mod.shared_hash
    check("life_penalty: default 0 adds no wrapper and leaves hashes unchanged; negative values rejected",
          "LifePenalty" not in wrapper_types(make_env(cfg))
          and h(cfg) == h({**cfg, "env": {k: v for k, v in cfg["env"].items() if k != "life_penalty"}})
          and h(cfg) != h(with_env(cfg, life_penalty=250.0))
          and raises(lambda: config_mod._check(with_env(cfg, life_penalty=-1.0)), config_mod.ConfigError))
    for rep in ("raw_v1", "features_v2"):
        pcfg = with_env(cfg, life_penalty=250.0, policy_obs=rep)
        plain_cfg = with_env(cfg, policy_obs=rep)
        if rep != "raw_v1":
            pcfg["normalize"]["obs_keys"] = plain_cfg["normalize"]["obs_keys"] = []
        env, plain, raw = make_env(pcfg), make_env(plain_cfg), PacmanEnv()
        obs, info = env.reset(seed=0)
        pobs, _ = plain.reset(seed=0)
        raw.reset()
        lives, penalties, bad, shaped, unshaped, steps = info["lives"], [], 0, 0.0, 0.0, 0
        while True:
            a = raw.baseline_action()
            obs, r, term, trunc, info = env.step(a)
            pobs, pr, pterm, _, pinfo = plain.step(a)
            _, rr, rterm, _, rinfo = raw.step(a)
            lost = lives - rinfo["lives"]
            lives = rinfo["lives"]
            if lost:
                penalties.append((steps, lost, info["life_penalty"]))
            bad += not (r == rr - 250.0 * lost and pr == rr and info["life_penalty"] == -250.0 * lost
                        and info["score"] == pinfo["score"] == rinfo["score"]
                        and all(np.array_equal(obs[k], pobs[k]) for k in obs)
                        and {k: v for k, v in info.items() if k not in ("life_penalty", "episode")}
                        == {k: v for k, v in pinfo.items() if k != "episode"})
            shaped, unshaped, steps = shaped + r, unshaped + rr, steps + 1
            if term or trunc or rterm:
                break
        final_life = bool(penalties) and penalties[-1][0] == steps - 1 and info["lives"] == 0
        # Monitor's episode return is the shaped return; its other fields (length, score, level...) are unchanged
        ep, pep = info.get("episode", {}), pinfo.get("episode", {})
        bad += not (ep.get("r") == pep.get("r") - 750.0 and ep.get("l") == pep.get("l") and ep.get("score") == pep.get("score"))
        check(f"life_penalty ({rep}): exactly -250 per life lost incl. the final life; observations, score and info unchanged",
              not bad and term == pterm == rterm and [p[1] for p in penalties] == [1, 1, 1] and final_life
              and shaped == unshaped - 750.0 and info["score"] == raw_episode["score"],
              f"{steps} steps, mismatching steps={bad}, penalties (step, lives lost, penalty)={penalties}")
        env.close(); plain.close(); raw.close()
    venv = make_vec_env(with_env(cfg, life_penalty=250.0), 1)
    eps = run_episodes(venv, reference_act("pathfinding", venv, 0), 1, 0)
    check("life_penalty: evaluation episode metrics identical to the unshaped game", eps[0] == raw_episode)
    venv.close()
