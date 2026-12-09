"""Focused regression tests:  python -m skillforge.check [--quick]     (exit code 0 = all passed)

    features     features_v2 exact against the raw observation at every step of the pathfinding game; raw observation
                 accessible; no-op starts seeded and in range
    rewards      each objective's reward = its weighted terms; game score, info and observations unchanged;
                 evaluation metrics identical across objectives
    masking      the stationary action mask against the engine (stops, deaths, level clears, tunnel, early turns),
                 never empty; stall metrics
    config       validation, overrides, effective weights recorded, training_hash / eval_hash behaviour (incl. mask)
    evaluation   metrics of the known pathfinding game, reference policies, evaluator reset info
    training     tiny PPO runs (score and speedrun) and a tiny MaskablePPO run: reproducible, checkpoints saved, reload
                 and checkpoint evaluate exactly as during training, metadata written       (skipped with --quick)
    live         --live training (PPO and MaskablePPO) gives identical parameters to the same run without it; live.json
                 snapshot contents; the Lab adds --live by default and serves the snapshot     (skipped with --quick)
    replays      a fixture replay (seeded sticky-random game, no model needed): build, verify, reject tampering, WASM
                 verification (if Node is installed), index updates; recorded replays of the tiny runs (unmasked and
                 masked); pacman_gym/web/replays/index.json matches the bundled files, which are verified (may be none)"""
import copy, glob, json, os, shutil, subprocess, sys, tempfile, tomllib, warnings
import numpy as np

failures = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""), flush=True)
    if not ok:
        failures.append(name)


def raw_config():
    from skillforge.config import DEFAULT
    with open(DEFAULT, "rb") as f:
        return tomllib.load(f)


def config_for(objective="score", **changes):
    from skillforge.config import resolve
    raw = raw_config()
    raw["reward"]["objective"] = objective
    for path, value in changes.items():
        section, key = path.split("__")
        raw[section][key] = value
    return resolve(raw)


def tiny_config(objective="score", mask="none"):
    from skillforge.config import resolve
    raw = raw_config()
    raw["reward"]["objective"] = objective
    raw["mask"]["mode"] = mask
    raw["env"]["max_episode_steps"] = 500
    raw["ppo"].update(n_steps=64, batch_size=64)
    raw["train"].update(n_envs=2, total_timesteps=256, checkpoint_freq=128)
    raw["eval"]["freq"] = 128
    for s in raw["eval"]["suites"]:
        s["episodes"] = min(s["episodes"], 3)
    return resolve(raw)


PATHFINDING = {"score": 10560, "levels_cleared": 3, "level_clear_ticks": [3715, 3834, 3662], "pellets_per_level": [244, 244, 244, 168],
               "first_level_fraction": 1.0, "deaths": 3, "steps": 2836, "game_ticks": 13629, "dots_eaten_final_level": 168,
               "terminated": True, "truncated": False, "noop_start": 0,
               "stationary_steps": 4, "stationary_pct": 100 * 4 / 2836, "longest_stop": 3, "stalls": 0, "stall_deaths": 0}


# ---- features ------------------------------------------------------------------------------------------------------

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


def check_features():
    from gymnasium.utils.env_checker import check_env
    from pacman_gym import PacmanEnv
    from skillforge.envs import make_env, raw_observation
    from skillforge.features import COLS, PLAYFIELD_H, PLAYFIELD_W, ROW0, TILE, features_v2
    cfg = config_for()
    env = make_env(cfg)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        check_env(env, skip_render_check=True)
    check("gymnasium check_env passes on the training env (features_v2)", True)
    raw_env = PacmanEnv()
    obs, _ = env.reset(seed=0)
    robs, _ = raw_env.reset()
    bad = {k: 0 for k in ("raw access", "pure function", "space", "grids", "pellet count", "pacman", "ghosts", "stats", "local window")}
    marked, steps = {3: 0, 4: 0}, 0
    while True:
        bad["raw access"] += not all(np.array_equal(raw_observation(env)[k], robs[k]) for k in robs)
        f = features_v2(robs)
        bad["pure function"] += not (set(obs) == set(f) and all(np.array_equal(obs[k], f[k]) for k in f))
        bad["space"] += not env.observation_space.contains(obs)
        t, p, g, s = robs["tiles"], robs["pacman"].astype(int), robs["ghosts"].astype(int), robs["stats"]
        bad["grids"] += not (np.array_equal(obs["pellets"], (t == 2)) and np.array_equal(obs["power_pills"], (t == 3)))
        bad["pellet count"] += int(obs["pellets"].sum() + obs["power_pills"].sum()) != 244 - int(s[3])
        q = obs["pacman"]                       # decode every scaled value back to the raw one
        x = int(round(q[0] * (COLS - 1))) * TILE + TILE // 2 + int(round(q[2] * 4))
        y = (int(round(q[1] * 30)) + ROW0) * TILE + TILE // 2 + int(round(q[3] * 4))
        bad["pacman"] += not (x == p[0] and y == p[1] and q[4:].sum() == 1 and int(q[4:].argmax()) == p[2])
        G = obs["ghosts"]
        gx, gy = p[0] + np.rint(G[:, 0] * PLAYFIELD_W).astype(int), p[1] + np.rint(G[:, 1] * PLAYFIELD_H).astype(int)
        bad["ghosts"] += not (np.array_equal(gx, g[:, 0]) and np.array_equal(gy, g[:, 1])
                              and (G[:, 2:6].sum(1) == 1).all() and np.array_equal(G[:, 2:6].argmax(1), g[:, 2])
                              and (G[:, 6:].sum(1) == 1).all() and np.array_equal(G[:, 6:].argmax(1), g[:, 3]))
        st = obs["stats"]
        bad["stats"] += not (round(st[0] * 3) == s[1] and round(st[1] * 20) == min(s[2], 20) and round(st[2] * 244) == s[3] and st[3] == s[4])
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
    check("features_v2 exact at every step of the pathfinding game; raw observation accessible; game unchanged",
          not any(bad.values()) and term == rterm and info["score"] == 10560 and marked[3] > 0 and marked[4] > 0,
          f"{steps} steps, mismatches={bad}, steps with a dangerous/frightened ghost in the window={marked}")
    env.close(); raw_env.close()

    env = make_env(cfg, noop_max=30)
    starts = [env.reset(seed=s)[1]["noop_start"] for s in range(20)]
    again = [env.reset(seed=s)[1]["noop_start"] for s in range(20)]
    check("no-op starts: seeded, reproducible, within 0..30, varied", starts == again and all(0 <= k <= 30 for k in starts)
          and len(set(starts)) > 5, str(starts))
    env.close()


# ---- rewards -------------------------------------------------------------------------------------------------------

def check_rewards():
    from pacman_gym import PacmanEnv
    from skillforge.config import REWARD_TERMS
    from skillforge.envs import make_env, make_vec_env, raw_observation
    from skillforge.evaluate import reference_act, run_episodes
    expected = {"score": {"score": 1, "pellet": 0, "level_clear": 0, "step": 0, "life_loss": 0},
                "speedrun": {"score": 0, "pellet": 10, "level_clear": 1000, "step": -0.5, "life_loss": 0},
                "balanced": {"score": 1, "pellet": 0, "level_clear": 500, "step": -0.1, "life_loss": 0}}
    for objective, weights in expected.items():
        cfg = config_for(objective)
        env, raw_env = make_env(cfg), PacmanEnv()
        env.reset(seed=0)
        raw_env.reset()
        totals, bad, steps, score_reward_exact = {t: 0 for t in REWARD_TERMS}, 0, 0, True
        while True:
            a = raw_env.baseline_action()
            _, reward, term, trunc, info = env.step(a)
            robs, rreward, rterm, _, rinfo = raw_env.step(a)
            terms = info["reward_terms"]
            bad += not (all(info[k] == rinfo[k] for k in rinfo) and all(np.array_equal(raw_observation(env)[k], robs[k]) for k in robs)
                        and terms["score"] == rreward and reward == sum(weights[t] * terms[t] for t in REWARD_TERMS))
            score_reward_exact &= objective != "score" or reward == rreward
            for t in REWARD_TERMS:
                totals[t] += terms[t]
            steps += 1
            if term or trunc or rterm:
                break
        check(f"{objective} objective: weights {cfg['reward']['weights']} recorded; reward = weighted terms; "
              "game info and observations unchanged",
              cfg["reward"]["weights"] == {k: float(v) for k, v in weights.items()} and bad == 0 and score_reward_exact
              and totals == {"score": 10560, "pellet": 3 * 244 + 168, "level_clear": 3, "step": 2836, "life_loss": 3},
              f"{steps} steps, mismatching steps={bad}, totals={totals}")
        env.close(); raw_env.close()
        venv = make_vec_env(cfg, 1)
        eps = run_episodes(venv, reference_act("pathfinding", venv, 0), 1, 0)
        check(f"{objective} objective: evaluation metrics are the game's own (identical to the unshaped game)", eps[0] == PATHFINDING)
        venv.close()


# ---- action masking ------------------------------------------------------------------------------------------------

def check_masking():
    """The stationary mask against the real engine, on sticky-random games (many stops, deaths, level clears at
    random play are rare, so the pathfinding game is added for level transitions and the tunnel)."""
    from pacman_gym import PacmanEnv
    from skillforge.masking import ACTION_DIR, action_mask, can_move, is_stopped
    from skillforge.metrics import EpisodeTracker
    env, rng = PacmanEnv(), np.random.default_rng(0)
    c = dict(steps=0, stopped=0, allowed_moved=0, allowed_still=0, blocked_still=0, blocked_moved=0, bad_shape=0,
             moving_restricted=0, after_reset_restricted=0, transitions=0, tunnel=0, early_turns=0, game_over_restricted=0)
    stopped_raw = None
    for game in range(7):
        raw, _ = env.reset()
        action, hold, pathfinding = 0, 0, game == 6
        while True:
            if pathfinding:
                action = env.baseline_action()
            elif hold <= 0:
                action, hold = int(rng.integers(0, 5)), int(rng.integers(1, 25))
            hold -= 1
            mask = action_mask(raw, "stationary")
            stopped = is_stopped(raw)
            c["steps"] += 1
            c["bad_shape"] += not (mask.shape == (5,) and mask.dtype == bool and mask.any())
            c["moving_restricted"] += not stopped and not mask.all()
            x, y = int(raw["pacman"][0]), int(raw["pacman"][1])
            c["tunnel"] += y // 8 == 17 and (x // 8 <= 5 or x // 8 >= 22)
            started_blocked = action and not can_move(raw, ACTION_DIR[action]) and ACTION_DIR[action] != raw["pacman"][2]
            raw1, _, term, _, _ = env.step(action)
            eaten = any(g1[3] == 4 != g0[3] for g0, g1 in zip(raw["ghosts"], raw1["ghosts"]))   # ghost-eaten freeze
            transition = term or raw1["stats"][1] < raw["stats"][1] or raw1["stats"][2] != raw["stats"][2] or eaten
            if transition:
                c["transitions"] += 1
                if not term:
                    c["after_reset_restricted"] += not action_mask(raw1, "stationary").all()
            moved = tuple(raw1["pacman"][:2]) != tuple(raw["pacman"][:2])
            c["early_turns"] += bool(started_blocked and not stopped and not transition and raw1["pacman"][2] == ACTION_DIR[action])
            if stopped and not transition:
                c["stopped"] += 1
                stopped_raw = stopped_raw if stopped_raw is not None else raw
                key = ("allowed_" if mask[action] else "blocked_") + ("moved" if moved else "still")
                c[key] += 1
            raw = raw1
            if term:
                c["game_over_restricted"] += not action_mask(raw, "stationary").all()
                break
    env.close()
    check("stationary mask: never empty; all 5 actions while Pac-Man moves, after every death / level clear and at "
          "game over", c["bad_shape"] == 0 and c["moving_restricted"] == 0 and c["after_reset_restricted"] == 0
          and c["game_over_restricted"] == 0 and c["transitions"] >= 21, json.dumps(c))
    check("stationary mask vs the engine: when stopped, every allowed action moves Pac-Man and every masked one leaves "
          "him standing; early turns while moving still happen; the tunnel is covered",
          c["stopped"] > 100 and c["allowed_still"] == 0 and c["blocked_moved"] == 0 and c["allowed_moved"] > 0
          and c["blocked_still"] > 0 and c["early_turns"] > 0 and c["tunnel"] > 0)
    check("mask mode none allows all actions where stationary restricts them; unknown modes are rejected",
          stopped_raw is not None and action_mask(stopped_raw, "none").all() and not action_mask(stopped_raw, "stationary").all()
          and raises(lambda: action_mask(stopped_raw, "bogus"), ValueError))
    t = EpisodeTracker({"lives": 3, "level": 0})
    for stopped in [True] * 6:
        t.update({"lives": 3, "level": 0, "ticks": 0, "dots_eaten": 0}, stopped)
    t.update({"lives": 2, "level": 0, "ticks": 0, "dots_eaten": 0}, False)
    t.update({"lives": 2, "level": 0, "ticks": 0, "dots_eaten": 0}, True)
    m = t.finish({"score": 0, "ticks": 0, "dots_eaten": 0}, False)
    check("stall metrics: stationary steps, longest stop, stalls (>= 5 steps) and deaths right after a stall",
          (m["stationary_steps"], m["longest_stop"], m["stalls"], m["stall_deaths"]) == (7, 6, 1, 1) and abs(m["stationary_pct"] - 87.5) < 1e-9,
          json.dumps({k: m[k] for k in ("stationary_steps", "longest_stop", "stalls", "stall_deaths", "stationary_pct")}))


# ---- config --------------------------------------------------------------------------------------------------------

def raises(fn, exc):
    try:
        fn()
    except exc:
        return True
    return False


def check_config():
    from skillforge import config as c
    base = c.load_config()
    check("default config: score objective, 1M steps, checkpoints every 500k, best tested PPO settings",
          base["reward"]["objective"] == "score" and base["train"]["total_timesteps"] == 1_000_000
          and base["train"]["checkpoint_freq"] == 500_000 and base["ppo"]["ent_coef"] == 0.05 and base["policy"]["net_arch"] == [256, 256])
    sped = c.load_config(sets=["reward.objective=speedrun", "reward.presets.speedrun.pellet=5", "train.total_timesteps=2_000_000"])
    check("--set overrides values and the chosen preset's weights; effective weights recorded",
          sped["reward"] == {"objective": "speedrun", "weights": {"score": 0.0, "pellet": 5.0, "level_clear": 1000.0, "step": -0.5, "life_loss": 0.0}}
          and sped["train"]["total_timesteps"] == 2_000_000)
    check("invalid settings are rejected (unknown key, unknown PPO argument, unknown objective or reward term)",
          raises(lambda: c.load_config(sets=["env.frameskip=4"]), c.ConfigError)
          and raises(lambda: c.load_config(sets=["ppo.learning_rat=0.1"]), c.ConfigError)
          and raises(lambda: c.load_config(sets=["reward.objective=fastest"]), c.ConfigError)
          and raises(lambda: c.load_config(sets=["reward.presets.score.ghost=1"]), c.ConfigError))
    h, e = c.training_hash(base), c.eval_hash(base)
    same = lambda *s: c.load_config(sets=list(s))
    check("training_hash changes with objective, weights, budget, training starts and PPO settings, not with the seed",
          len({h, c.training_hash(same("reward.objective=balanced")), c.training_hash(same("reward.presets.score.step=-0.1")),
               c.training_hash(same("train.total_timesteps=2000000")), c.training_hash(same("env.noop_max=30")),
               c.training_hash(same("ppo.ent_coef=0.01"))}) == 6
          and c.training_hash(same("train.seed=7")) == h and c.training_hash(same("train.checkpoint_freq=100000")) == h)
    check("action mask: default none keeps the pre-masking training_hash (bd0dc9e70c6ed849 = the 1M score runs at "
          "commit 3784b31); stationary changes training_hash, not eval_hash; unknown modes rejected",
          base["mask"] == {"mode": "none"} and h == "bd0dc9e70c6ed849" and c.training_hash(same("mask.mode=stationary")) != h
          and c.eval_hash(same("mask.mode=stationary")) == e and raises(lambda: c.load_config(sets=["mask.mode=all"]), c.ConfigError)
          and c.mask_mode({}) == "none", h)
    check("eval_hash changes with the evaluation protocol only",
          c.eval_hash(same("eval.seed=1")) != e and c.eval_hash(same("reward.objective=speedrun")) == e
          and c.eval_hash(same("eval.freq=100000")) == e and c.eval_hash(same("train.seed=3")) == e)


# ---- evaluation ----------------------------------------------------------------------------------------------------

def check_evaluation():
    from skillforge import config as c
    from skillforge.envs import NoopStart, base_env, make_vec_env
    from skillforge.evaluate import evaluate_reference, reference_act, reset_info, run_episodes
    cfg = config_for()
    venv = make_vec_env(cfg, 1)
    eps = run_episodes(venv, reference_act("pathfinding", venv, 0), 1, 0)
    check("metrics match the known pathfinding game", eps[0] == PATHFINDING, json.dumps(eps[0]))
    venv.close()
    small = copy.deepcopy(cfg)
    for s in small["eval"]["suites"]:
        s["episodes"] = min(s["episodes"], 2)
    recs = {p: evaluate_reference(p, small) for p in ("random", "pathfinding")}
    check("reference policies: pathfinding clears levels, random does not, records carry both hashes",
          recs["pathfinding"]["suites"]["det_fixed"]["summary"]["levels_cleared"]["mean"] == 3
          and recs["random"]["suites"]["sto_fixed"]["summary"]["levels_cleared"]["max"] == 0
          and all(r["training_hash"] == c.training_hash(small) and r["eval_hash"] == c.eval_hash(small) for r in recs.values()))
    venv = make_vec_env(cfg, 1, noop_max=30)
    venv.seed(3)
    venv.reset()
    info = reset_info(venv)
    w = venv.envs[0]
    while not isinstance(w, NoopStart):
        w = w.env
    check("evaluator reads the real reset info (no-op start, lives, ticks)",
          info["noop_start"] == w.noops > 0 and info["lives"] == 3 and info["ticks"] > 0 and base_env(venv) is w.unwrapped,
          json.dumps({k: info[k] for k in ("noop_start", "lives", "ticks")}))
    venv.close()


# ---- training ------------------------------------------------------------------------------------------------------

def check_training(tmp):
    from stable_baselines3 import PPO
    from skillforge import config as c
    from skillforge.evaluate import evaluate_run, load_model
    from skillforge.train import train
    runs = {}
    for name, objective in (("a", "score"), ("b", "score"), ("s", "speedrun")):
        runs[name] = os.path.join(tmp, name)
        train(tiny_config(objective), runs[name])
    params = {k: PPO.load(os.path.join(d, "model.zip"), device="cpu").policy.state_dict() for k, d in runs.items()}
    check("same config and seed -> identical trained parameters", all((params["a"][k] == params["b"][k]).all() for k in params["a"]))
    d = runs["a"]
    files = ["config.json", "meta.json", "model.zip", "progress.csv", "evals.jsonl", "eval_history.csv", "train_summary.json"]
    ckpts = sorted(os.path.basename(f) for f in glob.glob(os.path.join(d, "checkpoints", "*")))
    check("run directory complete; checkpoints every checkpoint_freq steps",
          all(os.path.exists(os.path.join(d, f)) for f in files) and ckpts == ["model_128_steps.zip", "model_256_steps.zip"], str(ckpts))
    evals = {json.loads(l)["label"]: json.loads(l) for l in open(os.path.join(d, "evals.jsonl"))}
    summaries = lambda rec: {k: v["summary"] for k, v in rec["suites"].items()}
    final, ck = evaluate_run(d), evaluate_run(d, 128)
    check("reloaded final model and checkpoint evaluate exactly as during training",
          summaries(final) == summaries(evals["final"]) and summaries(ck) == summaries(evals["128"]) and set(evals) == {"128", "256", "final"})
    noop = [e["noop_start"] for e in ck["suites"]["det_noop30"]["episodes"]]
    check("evaluation: no-op suite uses varied seeded starts, fixed suites start at 0",
          len(set(noop)) > 1 and all(e["noop_start"] == 0 for e in ck["suites"]["sto_fixed"]["episodes"]), str(noop))
    meta, cfg = json.load(open(os.path.join(d, "meta.json"))), json.load(open(os.path.join(d, "config.json")))
    smeta, scfg = json.load(open(os.path.join(runs["s"], "meta.json"))), json.load(open(os.path.join(runs["s"], "config.json")))
    summary = json.load(open(os.path.join(d, "train_summary.json")))
    check("metadata: hashes, versions, seed, native library hash; objectives differ in training_hash, not eval_hash",
          meta["training_hash"] == c.training_hash(cfg) and meta["eval_hash"] == c.eval_hash(cfg) and meta["seed"] == 1
          and len(meta["native_library_sha256"]) == 64 and meta["stable_baselines3"] and meta["torch"]
          and smeta["training_hash"] != meta["training_hash"] and smeta["eval_hash"] == meta["eval_hash"]
          and scfg["reward"]["weights"]["pellet"] == 10.0 and evals["final"]["training_hash"] == meta["training_hash"])
    check("train summary: throughput, first level clears in evaluation and in training, final evaluation",
          summary["total_timesteps"] == 256 and summary["steps_per_second"] > 0 and summary["training_episodes"]["episodes"] >= 0
          and set(summary["final_eval"]) == {"det_fixed", "sto_fixed", "det_noop30"} and "first_eval_completion_timesteps" in summary)
    check("unmasked runs: PPO, action_mask none recorded; evaluation reports stationary % and stall statistics",
          meta["algorithm"] == "PPO" and meta["action_mask"] == "none" and evals["final"]["action_mask"] == "none"
          and all(k in s for s in summaries(final).values() for k in ("stationary_pct", "longest_stop", "stalls", "stall_deaths")))

    from sb3_contrib import MaskablePPO
    m = os.path.join(tmp, "m")
    train(tiny_config("score", mask="stationary"), m)
    mmeta, mcfg = json.load(open(os.path.join(m, "meta.json"))), json.load(open(os.path.join(m, "config.json")))
    mevals = {json.loads(l)["label"]: json.loads(l) for l in open(os.path.join(m, "evals.jsonl"))}
    mfinal, mck = evaluate_run(m), evaluate_run(m, 128)
    check("masked run: MaskablePPO; mask recorded in config, meta and evaluation records; own training_hash, same eval_hash",
          type(load_model(m)) is MaskablePPO and type(load_model(m, 128)) is MaskablePPO and type(load_model(d)) is PPO
          and mcfg["mask"] == {"mode": "stationary"} and mmeta["action_mask"] == "stationary" and mmeta["algorithm"] == "MaskablePPO"
          and mmeta["sb3_contrib"] and mmeta["training_hash"] == c.training_hash(mcfg) != meta["training_hash"]
          and mmeta["eval_hash"] == meta["eval_hash"] and mfinal["action_mask"] == "stationary")
    check("masked run: reloaded final model and checkpoint evaluate exactly as during training",
          summaries(mfinal) == summaries(mevals["final"]) and summaries(mck) == summaries(mevals["128"]))
    stops = {k: (s["longest_stop"]["max"], s["stalls"]["max"]) for k, s in summaries(mfinal).items()}
    check("masked run: Pac-Man never stands still against a wall for more than one step, so no stalls",
          all(l <= 1 and n == 0 for l, n in stops.values()), json.dumps(stops))
    return d, m


def check_live(tmp, runs):
    """The live view (skillforge.live) must not change training, and its snapshot must hold what the Live page draws."""
    from stable_baselines3 import PPO
    from sb3_contrib import MaskablePPO
    from skillforge.train import train
    d, m = runs
    live = {"a": os.path.join(tmp, "live_a"), "m": os.path.join(tmp, "live_m")}
    train(tiny_config("score"), live["a"], live_hz=1000)                       # a snapshot after nearly every step
    train(tiny_config("score", mask="stationary"), live["m"], live_hz=1000)
    same = lambda cls, x, y: all((p == q).all() for p, q in zip(cls.load(os.path.join(x, "model.zip"), device="cpu").policy.state_dict().values(),
                                                                 cls.load(os.path.join(y, "model.zip"), device="cpu").policy.state_dict().values()))
    evals = lambda r: [json.loads(l)["suites"] for l in open(os.path.join(r, "evals.jsonl"))]
    check("--live does not change training: identical parameters and evaluations (PPO and MaskablePPO)",
          same(PPO, d, live["a"]) and same(MaskablePPO, m, live["m"]) and evals(d) == evals(live["a"]) and evals(m) == evals(live["m"]))
    check("without --live no live.json is written", not os.path.exists(os.path.join(d, "live.json")))
    snaps = {k: json.load(open(os.path.join(r, "live.json"))) for k, r in live.items()}
    a, ma = snaps["a"], snaps["m"]

    def env_ok(e, masked):
        return (len(e["tiles"]) == 31 and all(len(r) == 28 and set(r) <= set("01234") for r in e["tiles"])
                and len(e["pacman"]) == 3 and len(e["ghosts"]) == 4 and all(len(g) == 5 for g in e["ghosts"])
                and abs(sum(e["probs"]) - 1) < 1e-3 and 0 <= e["action"] <= 4 and e["lives"] >= 0 and e["episode"] >= 1
                and (len(e["mask"]) == 5 and e["mask"][e["action"]] if masked else e["mask"] is None))
    check("live.json: final snapshot with every training env (tiles, actors, stats, probabilities, value, mask)",
          a["version"] == 1 and a["finished"] and a["timesteps"] == 256 and a["total_timesteps"] == 256 and len(a["envs"]) == 2
          and all(env_ok(e, False) for e in a["envs"]) and ma["mask"] and all(env_ok(e, True) for e in ma["envs"])
          and a["actions"] == ["noop", "up", "down", "left", "right"] and a["hybrid"] is None and ma["hybrid"] is None,
          json.dumps({k: v for k, v in a["envs"][0].items() if k != "tiles"}))
    def trail_ok(e):
        """Frames numbered consecutively, the last one is the snapshot's state, and undoing every tile change from
        the snapshot's tiles backwards is consistent (each change's 'new' value is what the tile holds)."""
        from skillforge.live import FRAME_FIELDS
        tr = e["trail"]
        tiles = [int(c) for row in e["tiles"] for c in row]
        for f in reversed(tr):
            for k, old, new in f[FRAME_FIELDS.index("changes")]:
                if tiles[k] != new:
                    return False
                tiles[k] = old
        return (len(tr) > 0 and all(len(f) == len(FRAME_FIELDS) for f in tr)
                and [f[0] for f in tr] == list(range(tr[0][0], tr[0][0] + len(tr)))
                and tr[-1][1:4] == e["pacman"] and tr[-1][24] == e["score"] and tr[-1][30] == e["action"]
                and all(f[FRAME_FIELDS.index("move")] == f[30] for f in tr))           # a standard run: the move is the action
    check("live.json: move-by-move trail per env (consecutive frames, matches the snapshot, consistent tile changes)",
          all(trail_ok(e) for s in (a, ma) for e in s["envs"]), str([len(e["trail"]) for e in a["envs"]]))
    episodes = sum(e["episodes_done"] for e in a["envs"])
    check("live.json: finished training episodes counted per env and listed (timesteps, score, levels, steps)",
          episodes == len(a["recent_episodes"]) and all(len(r) == 4 for r in a["recent_episodes"]), f"{episodes} episodes")

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from lab import server as lab
    spec = {"objective": "score", "timesteps": "1000", "seed": "1", "name": "check_live_name"}
    on, off = lab.build_run(spec), lab.build_run(dict(spec, live=False))
    old = lab.RUNS_DIR
    try:
        lab.RUNS_DIR = tmp
        listed = [r["name"] for r in lab.live_runs()]
        served = lab.live_snapshot("live_a")
        try:
            lab.live_snapshot(os.path.basename(d))
            no_live = False
        except lab.ApiError as e:
            no_live = e.status == 404
    finally:
        lab.RUNS_DIR = old
    check("Lab: --live added by default and omitted when unticked; /api/live lists runs with a snapshot and serves it",
          on["ok"] and on["args"][-1] == "--live" and "--live" not in off["args"] and set(listed) == {"live_a", "live_m"}
          and served["snapshot"]["timesteps"] == 256 and served["status"] == "finished" and no_live, str(listed))

    check_live_hybrid(tmp)


def check_live_hybrid(tmp):
    """A hybrid run (skills work: PPO picks among 5 moves and N skills) is recognized by duck typing. Stand-ins with the
    same attributes as its HybridActions wrapper check the bookkeeping without the skills code."""
    import gymnasium as gym
    from skillforge.live import LiveView, find_hybrid

    class Space:
        n_primitive, size, manifest_hash = 5, 7, "fake"
        action_name = staticmethod(lambda i: ["noop", "up", "down", "left", "right", "skill_001@v1", "skill_002@v1"][i])

    class Telemetry:
        def __init__(self):
            self.steps, self.chosen, self.available = 0, np.zeros(7, np.int64), np.zeros(7, np.int64)
            self.skill_primitive_actions = np.zeros(5, np.int64)

        def record(self, index, mask, move):           # what the real wrapper counts when it executes an action
            self.steps += 1
            self.chosen[index] += 1
            self.available += mask
            if index >= 5:
                self.skill_primitive_actions[move] += 1

    class Base(gym.Env):
        observation_space, action_space = gym.spaces.Discrete(1), gym.spaces.Discrete(7)

    class Hybrid(gym.Wrapper):
        def __init__(self, env):
            super().__init__(env)
            self.space, self.telemetry = Space(), Telemetry()

    run = os.path.join(tmp, "live_hybrid")
    os.makedirs(os.path.join(run, "lib"), exist_ok=True)
    manifest = os.path.join(run, "lib", "m.json")
    json.dump({"skills": [{"action_index": 5, "name": "first_neighbour"}, {"action_index": 6, "name": "always_up"}]}, open(manifest, "w"))
    json.dump({"hybrid": {"manifest": manifest}}, open(os.path.join(run, "config.json"), "w"))
    envs = [gym.wrappers.TimeLimit(Hybrid(Base()), 10) for _ in range(2)]
    lv = LiveView(run)
    lv.stats = [{"episode_skill_steps": 0} for _ in envs]
    lv.setup_hybrid(envs)
    masks = np.array([[1, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 0]])
    moves = []
    for actions, made in (([5, 2], [3, 2]), ([6, 6], [1, 1]), ([0, 5], [0, 4])):
        for i, h in enumerate(lv.hybrid):
            h.telemetry.record(actions[i], masks[i], made[i])
        lv.locals = {"action_masks": masks}
        moves.append(lv.hybrid_step(np.array(actions)))
    lv.locals = {"action_masks": masks, "infos": [{"primitive_action": 2}, {}]}    # the wrapper's own report wins when given
    for i, (a, m) in enumerate(((6, 1), (5, 3))):
        lv.hybrid[i].telemetry.record(a, masks[i], m)
    moves.append(lv.hybrid_step(np.array([6, 5])))
    summary = lv.hybrid_summary()
    check("live view, hybrid runs: skills found by duck typing, named from the manifest, the move each skill made, selection counts",
          find_hybrid(envs[0]) is envs[0].env and find_hybrid(gym.wrappers.TimeLimit(Base(), 10)) is None
          and lv.action_names[5:] == ["skill_001@v1", "skill_002@v1"] and summary["skill_names"] == ["first_neighbour", "always_up"]
          and moves == [[3, 2], [1, 1], [0, 4], [2, 3]] and [s["episode_skill_steps"] for s in lv.stats] == [3, 3]
          and summary["recent"] == {"decisions": 8, "chosen": [1, 0, 1, 0, 0, 3, 3], "available": [8, 8, 8, 8, 8, 8, 4]}
          and summary["total"] == summary["recent"],
          json.dumps({"moves": moves, "summary": summary}))


# ---- replays -------------------------------------------------------------------------------------------------------

def node_verify(paths):
    node, wasm = shutil.which("node"), os.path.join(ROOT, "pacman_gym", "web", "pacman_core.wasm")
    if not node or not os.path.exists(wasm):
        print("SKIP  WASM replay verification (node or pacman_gym/web/pacman_core.wasm not available)")
        return None
    r = subprocess.run([node, os.path.join(ROOT, "pacman_gym", "web", "replay.mjs"), *paths], capture_output=True, text=True, cwd=ROOT)
    return r.returncode == 0, (r.stdout + r.stderr).strip()


def fixture_replay(seed, title=None):
    """A verified replay of a seeded sticky-random game with synthetic telemetry: a test recording that needs no
    trained model (used here and by pacman_gym/run_web_checks.py)."""
    from pacman_gym import PacmanEnv
    from skillforge import replay as rp
    env, rng = PacmanEnv(), np.random.default_rng(seed)
    env.reset()
    actions, term, hold, a = [], False, 0, 0
    while not term:
        if hold <= 0:
            a, hold = int(rng.integers(0, 5)), int(rng.integers(1, 25))
        hold -= 1
        _, _, term, _, _ = env.step(a)
        actions.append(a)
    env.close()
    telemetry = {"action_probs": [[0.6 if b == a else 0.1 for b in range(5)] for a in actions],
                 "value": [round((len(actions) - i) / 100, 4) for i in range(len(actions))]}
    source = {"run": "test-fixture", "checkpoint": f"seed{seed}", "suite": "sticky_random", "deterministic": False,
              "episode": 0, "policy": "sticky random actions (test fixture; synthetic telemetry)"}
    return rp.build(0, actions, source, title=title or f"Test fixture, seed {seed}", telemetry=telemetry)


def tampered(replay):
    bad = copy.deepcopy(replay)
    bad["actions"] = bad["actions"][:10] + [2] * (len(bad["actions"]) - 10)
    return bad


def hybrid_fixture_replay(seed, title="Synthetic hybrid test fixture"):
    """A SYNTHETIC hybrid-shaped replay for tests of the browser Activity panel: the sticky-random fixture game with made-up skill
    selections (two fixture skills) and made-up probabilities. It is verified like any replay but is never bundled or shown as research data."""
    from skillforge import replay as rp
    fx = fixture_replay(seed, title)
    acts = fx["actions"]
    decisions = [5 + (i // 9) % 2 if a > 0 and i % 9 < 5 else a for i, a in enumerate(acts)]
    t = fx["telemetry"]
    t["decisions"] = decisions
    t["action_probs"] = [[round(p * 0.8, 4) for p in row] + [0.15 if d == 5 else 0.05, 0.15 if d == 6 else 0.05] for row, d in zip(t["action_probs"], decisions)]
    t["action_mask"] = [0b1100000 | (0b11111 if i % 11 else 0b11110 | 1 << a) for i, a in enumerate(acts)]
    t["hybrid"] = {"n_primitive": 5, "steps_per_selection": 1, "manifest_hash": "synthetic-fixture",
                   "action_map": ["noop", "up", "down", "left", "right", "fixture_alpha@v1", "fixture_beta@v2"],
                   "skills": [{"index": 5, "skill_id": "fixture_alpha", "version": 1, "name": "Fixture Alpha", "sha256": "0"},
                              {"index": 6, "skill_id": "fixture_beta", "version": 2, "name": None, "sha256": "1"}]}
    fx["source"]["synthetic_test_fixture"] = True
    assert rp.verify(fx) == [], rp.verify(fx)
    return fx


def write_web_fixtures(directory):
    """Files for the browser check: listed.json (a bundled-list entry), upload.json (opened as a file),
    tampered.json (valid JSON that must fail verification), invalid.json (not a replay), hybrid.json (a synthetic hybrid replay)
    and plain.json (a valid replay without telemetry)."""
    os.makedirs(directory, exist_ok=True)
    listed, upload = fixture_replay(1, "Listed test fixture"), fixture_replay(2, "Uploaded test fixture")
    plain = fixture_replay(3, "Fixture without telemetry")
    plain["telemetry"] = None
    for name, obj in (("listed.json", listed), ("upload.json", upload), ("tampered.json", tampered(upload)),
                      ("hybrid.json", hybrid_fixture_replay(4)), ("plain.json", plain)):
        with open(os.path.join(directory, name), "w") as f:
            json.dump(obj, f, separators=(",", ":"))
    with open(os.path.join(directory, "invalid.json"), "w") as f:
        f.write("{ this is not a replay")
    return {"listed": listed, "upload": upload}


def check_replays(tmp, runs):
    from skillforge import replay as rp
    run_dir, masked_dir = runs or (None, None)
    # a fixture replay (no trained model needed), so recording format, verification, tamper detection and the WASM
    # engine are tested in --quick mode and without bundled replays
    fx = fixture_replay(1)
    probs = fx["telemetry"]["action_probs"]
    check("fixture replay (sticky-random game) builds and verifies on PacmanEnv, with telemetry for every action",
          rp.verify(fx) == [] and len(fx["actions"]) > 50 and len(probs) == len(fx["actions"]) == len(fx["telemetry"]["value"]),
          f"{len(fx['actions'])} actions, score {fx['outcome']['score']}")
    bad2 = copy.deepcopy(fx); bad2["outcome"]["score"] += 10
    bad3 = copy.deepcopy(fx); bad3["format"] = "skillforge-replay/2"
    bad4 = copy.deepcopy(fx); bad4["noop_start"] += 1
    bad5 = copy.deepcopy(fx); bad5["telemetry"]["value"] = bad5["telemetry"]["value"][:-1]
    check("tampered actions, outcome, no-op start, telemetry length and unknown formats are rejected",
          all(rp.hard_problems(rp.verify(b)) for b in (tampered(fx), bad2, bad3, bad4, bad5)))
    paths = {n: os.path.join(tmp, f"fixture_{n}.json") for n in ("ok", "bad")}
    json.dump(fx, open(paths["ok"], "w")); json.dump(tampered(fx), open(paths["bad"], "w"))
    res_ok, res_bad = node_verify([paths["ok"]]), node_verify([paths["bad"]])
    if res_ok and res_bad:
        check("WASM engine verifies the fixture replay and rejects its tampered copy", res_ok[0] and not res_bad[0],
              res_ok[1][-150:] + " | " + res_bad[1][-150:])
    idx_dir = os.path.join(tmp, "index_test")
    os.makedirs(idx_dir)
    rp.add_to_index(idx_dir, "a.json", "A")
    rp.add_to_index(idx_dir, "b.json", "")
    idx = json.load(open(os.path.join(idx_dir, "index.json")))
    check("replay index: created on first use, entries appended in order, file name as default title",
          idx == {"format": rp.INDEX_FORMAT, "replays": [{"file": "a.json", "title": "A"}, {"file": "b.json", "title": "b.json"}]})
    # activity telemetry (action_mask, decisions, hybrid): consistency rules of rp.verify, on the fixture
    n = len(fx["actions"])
    hy = copy.deepcopy(fx)
    hy["telemetry"]["action_probs"] = [p + [0.0] for p in hy["telemetry"]["action_probs"]]
    hy["telemetry"]["decisions"] = list(hy["actions"])
    hy["telemetry"]["action_mask"] = [0b111111] * n
    hy["telemetry"]["hybrid"] = {"n_primitive": 5, "steps_per_selection": 1, "skills": [{"index": 5, "skill_id": "s", "version": 1, "name": None}]}
    check("activity telemetry: a consistent hybrid-shaped fixture verifies", rp.verify(hy) == [], str(rp.verify(hy)))

    def broken(edit):
        b = copy.deepcopy(hy)
        edit(b["telemetry"])
        return rp.hard_problems(rp.verify(b))
    check("activity telemetry: masked-out action, decision outside the action space, primitive decision differing from the executed action, "
          "decisions without hybrid, hybrid without decisions and wrong-sized probability rows are all reported",
          all([broken(lambda t: t.__setitem__("action_mask", [0b100000] + t["action_mask"][1:])),
               broken(lambda t: t["decisions"].__setitem__(3, 9)),
               broken(lambda t: t["decisions"].__setitem__(3, (t["decisions"][3] + 1) % 5)),
               broken(lambda t: t.pop("hybrid")),
               broken(lambda t: t.pop("decisions")),
               broken(lambda t: t["action_probs"].__setitem__(2, [1.0])),
               broken(lambda t: t["action_mask"].pop())]))
    check("activity telemetry: mask_bits packs availability into an integer", rp.mask_bits([True, False, True, False, False, True]) == 0b100101)

    def same_as_evaluation(directory, suite):
        """Recording telemetry must not change what is played: the recorded episodes equal a plain evaluation of the same suite."""
        from skillforge import evaluate as ev
        eps, model, cfg = rp.play(directory, None, suite)
        envs = ev.make_eval_envs(cfg)
        try:
            plain = ev.evaluate_model(model, cfg, envs)[suite]["episodes"]
        finally:
            ev.close_all(envs)
        return [e["metrics"] for e in eps] == plain
    if masked_dir:
        r = rp.record(masked_dir, "det_noop30", "index:1")
        probs = r["telemetry"]["action_probs"]
        check("masked run: recorded replay verifies; telemetry is the masked distribution; source records the mask",
              rp.verify(r) == [] and r["source"]["action_mask"] == "stationary" and len(probs) == len(r["actions"])
              and all(abs(sum(p) - 1) < 1e-2 for p in probs))
        mask = r["telemetry"].get("action_mask")
        check("masked run: the per-step action mask is recorded; the executed action was available; unavailable actions have probability 0; "
              "no hybrid fields on a standard run",
              mask is not None and len(mask) == len(r["actions"]) and all(m >> a & 1 for m, a in zip(mask, r["actions"]))
              and all(p[b] == 0 for m, p in zip(mask, probs) for b in range(5) if not m >> b & 1)
              and any(m != 0b11111 for m in mask) and "decisions" not in r["telemetry"] and "hybrid" not in r["telemetry"])
        check("masked run: telemetry recording leaves the played episodes (sampled-free suite) identical to plain evaluation",
              same_as_evaluation(masked_dir, "det_noop30"))
    if run_dir:
        r0 = rp.record(run_dir, "sto_fixed", "index:0")
        check("unmasked run: no action mask is recorded (all actions are available)", "action_mask" not in r0["telemetry"])
        check("unmasked stochastic run: telemetry recording leaves sampling and the RNG stream unchanged (episodes equal plain evaluation)",
              same_as_evaluation(run_dir, "sto_fixed"))
        r = r0
        check("recorded replay of a trained run verifies on PacmanEnv, with telemetry for every action",
              rp.verify(r) == [] and len(r["telemetry"]["action_probs"]) == len(r["actions"])
              and all(abs(sum(p) - 1) < 1e-2 for p in r["telemetry"]["action_probs"]) and rp.hard_problems(rp.verify(tampered(r))))
        path = os.path.join(tmp, "replay.json")
        json.dump(r, open(path, "w"))
        res = node_verify([path])
        if res:
            check("WASM engine verifies the recorded replay", res[0], res[1][-200:])
    index = json.load(open(os.path.join(rp.REPLAY_DIR, "index.json")))
    files = sorted(f for f in os.listdir(rp.REPLAY_DIR) if f.endswith(".json") and f != "index.json")
    check(f"pacman_gym/web/replays/index.json names exactly the bundled replay files ({len(files)})",
          index["format"] == rp.INDEX_FORMAT and sorted(e["file"] for e in index["replays"]) == files, str(files))
    if not files:
        print("INFO  no bundled replays in pacman_gym/web/replays (replay functions are tested with the fixtures above)")
        return
    problems = {f: rp.hard_problems(rp.verify(json.load(open(os.path.join(rp.REPLAY_DIR, f))))) for f in files}
    check(f"bundled replays verify on PacmanEnv ({len(files)} files)", not any(problems.values()), str(problems))
    mismatch, checked = {}, 0
    for f in files:
        src = json.load(open(os.path.join(rp.REPLAY_DIR, f)))["source"]
        run_dir = os.path.join(ROOT, "runs", str(src.get("run")))
        if src.get("training") and os.path.exists(os.path.join(run_dir, "config.json")):
            ck = None if src["checkpoint"] in (None, "final") else int(src["checkpoint"])
            want = rp.training_params(run_dir, ck, src.get("timesteps"))
            checked += 1
            if src["training"] != want:
                mismatch[f] = {k: (src["training"].get(k), v) for k, v in want.items() if src["training"].get(k) != v}
    check(f"bundled replays' training hyperparameters equal their run configs ({checked} of {len(files)} runs present locally)",
          not mismatch, str(mismatch))
    res = node_verify([os.path.join(rp.REPLAY_DIR, f) for f in files])
    if res:
        check("bundled replays verify in the WASM engine", res[0], res[1][-300:])


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    quick = "--quick" in argv
    tmp = tempfile.mkdtemp(prefix="skillforge_check_")
    try:
        for name, fn in (("features", check_features), ("rewards", check_rewards), ("masking", check_masking),
                         ("config", check_config), ("evaluation", check_evaluation)):
            print(f"== {name}", flush=True)
            fn()
        runs = None
        if quick:
            print("== training: skipped (--quick)")
        else:
            print("== training", flush=True)
            runs = check_training(tmp)
            print("== live", flush=True)
            check_live(tmp, runs)
        print("== replays", flush=True)
        check_replays(tmp, runs)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"{'FAILED' if failures else 'PASSED'}: {len(failures)} failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
