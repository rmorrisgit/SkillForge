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
    heatmap brief  the agent-readable summary of a heatmap (skillforge.heatmap_brief) on made-up heatmaps: rates per game,
                 areas and tiles, comparison with a reference, the pellets caveat, finding files, the summary command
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
    """The live view (skillforge.live) must not change training, and its snapshot must hold what the Runs page draws."""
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


def check_heatmaps(tmp, runs):
    """Heatmaps (skillforge.heatmap) play a suite exactly as evaluation does, and their tile counts add up to the
    evaluation's own totals; the Lab validates heatmap requests and lists the files."""
    from skillforge import heatmap
    d, m = runs
    evals = lambda r: {json.loads(l)["label"]: json.loads(l) for l in open(os.path.join(r, "evals.jsonl"))}
    quiet = lambda *_: None
    sto = heatmap.record(d, "sto_fixed", log=quiet)
    masked = heatmap.record(m, "det_fixed", log=quiet)
    early = heatmap.record(d, "det_fixed", checkpoint=128, log=quiet)
    same = (sto["summary"] == evals(d)["final"]["suites"]["sto_fixed"]["summary"]
            and masked["summary"] == evals(m)["final"]["suites"]["det_fixed"]["summary"]
            and early["summary"] == evals(d)["128"]["suites"]["det_fixed"]["summary"])
    check("heatmaps: a suite is played exactly as evaluation plays it (PPO, MaskablePPO, a checkpoint)", same,
          json.dumps({"heatmap": sto["summary"]["score"], "eval": evals(d)["final"]["suites"]["sto_fixed"]["summary"]["score"]}))

    def adds_up(h):
        s, n, t = h["summary"], h["episodes"], h["totals"]
        pellet_tiles = {i for i, ch in enumerate("".join(h["maze"])) if ch in "23"}
        left = [i for i, v in enumerate(h["layers"]["pellets_left"]) if v]
        stops_ok = n > 1 or t["stops"] == round(s["stationary_pct"]["mean"] / 100 * s["steps"]["mean"])   # exact for one game
        return (all(len(v) == 31 * 28 for v in h["layers"].values()) and len(h["maze"]) == 31 and stops_ok
                and t["visits"] == round(s["steps"]["mean"] * n) and t["deaths"] == round(s["deaths"]["mean"] * n)
                and set(left) <= pellet_tiles and max(h["layers"]["pellets_left"]) <= n
                and all(h["layers"]["visits"][i] == 0 for i, ch in enumerate("".join(h["maze"])) if ch == "1"))
    check("heatmaps: tile counts add up (steps, deaths, stationary steps), pellets left only on pellet tiles, no visits in walls",
          all(adds_up(h) for h in (sto, masked, early)), json.dumps(sto["totals"]))

    ref = heatmap.main([d, "--suite", "det_fixed", "--reference", "pathfinding"])
    path = os.path.join(d, "heatmaps", "pathfinding__det_fixed__1ep.json")
    check("heatmaps: reference policy on the run's own suite, written to runs/<run>/heatmaps/<policy>__<suite>__<N>ep.json",
          ref["kind"] == "reference" and ref["policy"] == "pathfinding" and json.load(open(path))["totals"] == ref["totals"]
          and raises(lambda: heatmap.main([d, "--reference", "random", "--checkpoint", "128"]), SystemExit))

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from lab import server as lab
    old = lab.RUNS_DIR
    try:
        lab.RUNS_DIR = tmp
        run = os.path.basename(d)
        ok = [lab.heatmap_plan({"run": run, "policy": p, "suite": "det_fixed"}) for p in ("final", "128", "pathfinding")]
        bad = [raises(lambda b=b: lab.heatmap_plan(dict({"run": run, "suite": "det_fixed"}, **b)), lab.ApiError)
               for b in ({"policy": "999"}, {"policy": "ppo"}, {"suite": "nope"}, {"policy": "final", "episodes": "0"},
                         {"policy": "final", "episodes": "501"})]
        files = [(f["run"], f["file"]) for f in lab.heatmap_files()]
        served = lab.heatmap_file(run, "pathfinding__det_fixed__1ep.json")
        bad_name = raises(lambda: lab.heatmap_file(run, "../config.json"), lab.ApiError)
    finally:
        lab.RUNS_DIR = old
    check("Lab: heatmap requests validated (policy, checkpoint, suite, games), files listed and served",
          ok[0]["args"][-2:] == ["--suite", "det_fixed"] and ok[1]["args"][-2:] == ["--checkpoint", "128"]
          and ok[2]["args"][-2:] == ["--reference", "pathfinding"] and all(bad) and (run, "pathfinding__det_fixed__1ep.json") in files
          and served["totals"] == ref["totals"] and bad_name, str(files))


def check_run_replays(tmp, runs):
    """Replays for the Runs page's Games tab (skillforge.run_replays) are N of the suite's evaluation games of the final
    model or a checkpoint, spread from the best to the worst by score, verified, never overwritten; the Lab lists and
    serves them, queues them once and refuses hybrid runs. The Training tab's data (training_detail) comes from the
    run's own files."""
    from skillforge import replay as rp, run_replays
    d, _ = runs
    final = [json.loads(l) for l in open(os.path.join(d, "evals.jsonl"))][-1]
    eps = final["suites"]["sto_fixed"]["episodes"]                  # 3 games in the tiny config
    best_first = sorted(range(len(eps)), key=lambda i: (-eps[i]["score"], -eps[i]["first_level_fraction"], i))
    run_replays.main([d, "--suite", "sto_fixed", "--games", "2"])  # spread: the best and the worst game
    out = os.path.join(d, "replays")
    picked = [best_first[0], best_first[-1]]
    files = [f"final__sto_fixed__spread__ep{i}.json" for i in picked]
    reps = [json.load(open(os.path.join(out, f))) for f in files]
    check("run replays: N games of the suite with the final model spread from the best to the worst, as evaluated, "
          "each verifying and carrying its rank",
          sorted(os.listdir(out)) == sorted(files)
          and [r["outcome"]["score"] for r in reps] == [eps[i]["score"] for i in picked]
          and [r["outcome"]["steps"] for r in reps] == [eps[i]["steps"] for i in picked]
          and [(r["source"]["rank"], r["source"]["of"]) for r in reps] == [(1, 3), (3, 3)]
          and all(rp.verify(r) == [] for r in reps) and [r["source"]["episode"] for r in reps] == picked, str(files))
    from skillforge.run_replays import pick_episodes
    fake = [{"metrics": {"score": 10 * (i % 7), "first_level_fraction": 0.0}} for i in range(30)]
    ranks = [r for _, r in pick_episodes(fake, 8)]
    check("run replays: 8 of 30 games at ranks 1, 5, 9, 13, 18, 22, 26, 30; ties broken by Level 1 progress, then order",
          ranks == [1, 5, 9, 13, 18, 22, 26, 30]
          and [i for i, _ in pick_episodes(fake, 30)][:2] == [6, 13] and [r for _, r in pick_episodes(fake[:3], 8)] == [1, 2, 3],
          str(pick_episodes(fake, 8)))
    hybrid = os.path.join(tmp, "hybrid_copy")
    os.makedirs(hybrid)
    json.dump(dict(json.load(open(os.path.join(d, "config.json"))), hybrid={"manifest": "x.json"}),
              open(os.path.join(hybrid, "config.json"), "w"))
    check("run replays: existing replays are never overwritten; a hybrid run whose capability manifest is not on this machine is refused",
          raises(lambda: run_replays.main([d, "--games", "2"]), FileExistsError)
          and raises(lambda: run_replays.main([hybrid]), SystemExit))
    run_replays.main([d, "--suite", "sto_fixed", "--games", "1", "--checkpoint", "128", "--pick", "first"])
    early = json.load(open(os.path.join(out, "ckpt128__sto_fixed__first__ep0.json")))
    early_eval = {json.loads(l)["label"]: json.loads(l) for l in open(os.path.join(d, "evals.jsonl"))}["128"]
    run_replays.main([d, "--suite", "sto_fixed", "--games", "1", "--checkpoint", "128"])
    check("run replays: a checkpoint's games (ckpt<N>__...), as that checkpoint's evaluation played them; --pick first",
          early["source"]["checkpoint"] == 128 and rp.verify(early) == [] and early["source"]["selected_by"] == "first"
          and early["outcome"]["score"] == early_eval["suites"]["sto_fixed"]["episodes"][0]["score"])

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from lab import server as lab
    old = lab.RUNS_DIR
    try:
        lab.RUNS_DIR = tmp
        lab.HEATMAP.set_paused(True)                               # heatmap jobs stay queued: none is started here
        run = os.path.basename(d)
        state = lab.games_state(run)
        served = lab.game_file(run, files[1])
        bad_name = raises(lambda: lab.game_file(run, "../config.json"), lab.ApiError)
        again = lab.queue_games(run)                               # replays exist: nothing is queued
        again_ckpt = lab.queue_games(run, "ckpt128")
        lab.queue_games(run, "ckpt128")                            # asked twice: still one heatmap job
        heat_jobs = sorted((str(j.info["policy"]), j.info["suite"], j.status) for j in lab.HEATMAP.jobs if j.name == run)
        heat_final, heat_ckpt = lab.point_heatmap(run, "final"), lab.point_heatmap(run, "ckpt128")
        heat_want = sorted((h, lab.GAME_SUITE, "queued") for h, f in (("final", heat_final), ("128", heat_ckpt)) if not f)
        heat_points = {p["policy"]: (p["heatmap"], (p["heatmap_job"] or {}).get("status"))
                       for p in lab.games_state(run)["points"]}
        no_point = raises(lambda: lab.queue_games(run, "ckpt999"), lab.ApiError)
        refused = raises(lambda: lab.queue_games("hybrid_copy"), lab.ApiError)
        unsupported = lab.games_state("hybrid_copy")["unsupported"]
        detail = lab.training_detail(run)
        prog = os.path.join(d, "progress.csv")
        two_ways = (isinstance(lab.cached(prog, lab.read_progress), dict)
                    and isinstance(lab.cached(prog, lab.read_progress_history), list)
                    and isinstance(lab.cached(prog, lab.read_progress), dict))
    finally:
        for j in list(lab.HEATMAP.jobs):
            if j.status == "queued":
                lab.HEATMAP.remove(j.id)
        lab.HEATMAP.set_paused(False)
        lab.RUNS_DIR = old
    start = {a["key"]: a["start"] for a in lab.bootstrap_info()["advanced"]}
    spec = {"objective": "score", "timesteps": "1000000", "seed": "1", "name": "check_ckpt_name"}
    lab_run, blank = lab.build_run(dict(spec, advanced=start)), lab.build_run(dict(spec, advanced={}))
    from skillforge import config as c
    hashes = {c.training_hash(c.load_config(None, s + ['reward.objective="score"', "train.total_timesteps=1000000",
                                                     "train.seed=1"])) for s in (lab_run["sets"], blank["sets"])}
    check("Lab: new runs start with a checkpoint every 200k steps (the evaluation schedule), passed as --set; the "
          "trained model is the same (same training_hash)",
          start["train.checkpoint_freq"] == "200000" and lab_run["ok"] and lab_run["sets"] == ["train.checkpoint_freq=200000"]
          and lab_run["resolved"]["train"]["checkpoint_freq"] == 200_000 and blank["sets"] == [] and len(hashes) == 1,
          str(lab_run["sets"]))

    points = [(p["policy"], p["recorded"]) for p in state["points"]]
    check("Lab: Games tab lists and serves a run's replays per training point (each checkpoint before the end, then "
          "the final model), queues them only when missing, refuses hybrid runs",
          [f["file"] for f in state["files"]][:2] == files and [f["rank"] for f in state["files"]][:2] == [1, 3]
          and {f["pick"] for f in state["files"] if f["policy"] == "ckpt128"} == {"first", "spread"}
          and points == [("ckpt128", 1), ("final", 2)] and state["has_model"] and served["actions"] == reps[1]["actions"]
          and bad_name and again is None and again_ckpt is None and no_point and refused and bool(unsupported)
          and state["unsupported"] is None,
          json.dumps({"points": points, "status": state["status"]}))
    check("Lab: recording a training point also queues its heatmap (once, on the run's Games suite) unless it exists; "
          "each point reports its heatmap file and heatmap job",
          bool(heat_want) and heat_jobs == heat_want
          and all(heat_points[p] == ((None, "queued") if not lab_heat else (lab_heat, None))
                  for p, lab_heat in (("final", heat_final), ("ckpt128", heat_ckpt))),
          json.dumps({"jobs": heat_jobs, "points": heat_points}))
    check("Lab: Training tab data from the run's files (evaluations, PPO statistics, settings); a file read two ways "
          "is cached per reader",
          len(detail["history"]["rows"]) == len([1 for _ in open(os.path.join(d, "evals.jsonl"))])
          and detail["progress"] and all("timesteps" in p for p in detail["progress"])
          and detail["n_envs"] == 2 and detail["eval_freq"] == 128 and detail["suite_episodes"]["sto_fixed"] == 3
          and detail["summary"] is not None and two_ways,
          json.dumps({"rows": len(detail["history"]["rows"]), "progress": detail["progress_rows"]}))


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
    local = {e["file"] for e in rp.read_index(rp.REPLAY_DIR, rp.LOCAL_INDEX)["replays"]}     # this machine's recordings, not bundled
    files = sorted(f for f in os.listdir(rp.REPLAY_DIR) if f.endswith(".json") and f not in ("index.json", rp.LOCAL_INDEX) and f not in local)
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


def check_heatmap_brief(tmp):
    """skillforge.heatmap_brief on made-up heatmaps (no game needed): what the curriculum and critic would read."""
    from skillforge import heatmap, heatmap_brief as hb
    maze = ["0" * 28] * 31

    def rec(policy, episodes, deaths_at, completion=0.0, kind="ppo"):
        layers = {k: [0] * (31 * 28) for k in heatmap.LAYERS}
        for (r, c), n in deaths_at.items():
            layers["deaths"][r * 28 + c] = n
            layers["visits"][r * 28 + c] = 10 * n
        layers["pellets_left"][5 * 28 + 5] = episodes
        return {"version": 1, "run": "fake", "policy": policy, "kind": kind, "suite": "sto_fixed", "deterministic": False,
                "noop_max": 0, "seed": 1, "episodes": episodes, "close_tiles": 2, "maze": maze, "layers": layers,
                "summary": {"score": {"mean": 100.0}, "deaths": {"mean": 3.0}, "steps": {"mean": 500.0}, "completion_rate": completion}}

    pol = rec("final", 3, {(14, 2): 6, (25, 3): 3})              # left tunnel 2 per game, bottom left 1 per game
    ref = rec("pathfinding", 3, {(25, 3): 3, (2, 14): 6}, kind="reference")
    b = hb.brief(pol, ref)
    d = b["layers"]["deaths"]
    check("heatmap brief: per-game rates, areas by share, hottest tiles, areas worse than the reference",
          d["per_game"] == 3.0 and d["reference_per_game"] == 3.0
          and [(a["area"], a["share"]) for a in d["areas"]] == [("left tunnel", 0.667), ("bottom left", 0.333)]
          and d["tiles"][0] == {"row": 14, "col": 2, "area": "left tunnel", "per_game": 2.0, "reference_per_game": 0.0}
          and [(w["area"], w["excess"]) for w in d["worse_than_reference"]] == [("left tunnel", 2.0)]
          and "worse_than_reference" not in b["layers"]["visits"] and b["reference"]["not_comparable_because"] == [],
          json.dumps(d)[:300])
    t = hb.text(b)
    cleared = hb.brief(pol, dict(ref, summary=dict(ref["summary"], completion_rate=1.0)))["layers"]["pellets_left"]
    check("heatmap brief: text names areas and the excess; pellets left are not compared when level clearing differs",
          "Worse than the reference most in: left tunnel +2.00 per game." in t and "same suite and starts" in t
          and "note" in cleared and "worse_than_reference" not in cleared
          and "worse_than_reference" in b["layers"]["pellets_left"], t[-300:])
    other = dict(ref, suite="det_noop30", noop_max=30)
    check("heatmap brief: a reference of another suite is flagged, another maze is refused, no reference works",
          hb.brief(pol, other)["reference"]["not_comparable_because"][:2] == ["suite differs ('sto_fixed' vs 'det_noop30')",
                                                                              "noop_max differs (0 vs 30)"]
          and raises(lambda: hb.brief(pol, dict(ref, maze=["1" * 28] * 31)), ValueError)
          and "reference" not in hb.brief(pol) and "reference_per_game" not in hb.brief(pol)["layers"]["deaths"]
          and "Reference:" not in hb.text(hb.brief(pol)))

    run = os.path.join(tmp, "brief_run")
    os.makedirs(os.path.join(run, "heatmaps"))
    for r, name in ((pol, "final__sto_fixed__3ep.json"), (ref, "pathfinding__sto_fixed__3ep.json"),
                    (rec("final", 1, {}), "final__sto_fixed__1ep.json")):
        with open(os.path.join(run, "heatmaps", name), "w") as f:
            json.dump(r, f)
    path = os.path.join(run, "heatmaps", "final__sto_fixed__3ep.json")
    found = hb.find_reference(path)
    by_cli = heatmap.main(["summary", path, "--json"])
    check("heatmap brief: finds the run's heatmap and its pathfinding reference; `python -m skillforge.heatmap summary`",
          found is not None and os.path.basename(found) == "pathfinding__sto_fixed__3ep.json"
          and hb.find_reference(found) is None and hb.for_run(run) == b and hb.for_run(run, "det_fixed") is None
          and by_cli == b and "reference" not in heatmap.main(["summary", path, "--vs", "none"]))


DEATH_CASES_MJS = r"""
import { analyseDeaths, deathSteps, CAUSES } from "%s";
const N = 20;
// Pac-Man moves up the column x=100 (2 px a move); a death after move N+1. ghosts: (j) => [[x, y, dir, state, blue], ...]
function game(ghosts, pacAt = (j) => [100, 150 - 2 * j, 3], telemetry = {}) {
    const far = [10, 40, 0, 5, 0], frames = [];
    for (let j = 0; j <= N; j++) {
        const gs = ghosts(j);
        while (gs.length < 4) gs.push(far);
        frames.push({ pac: pacAt(j), lives: 3, score: 10 * j, tiles: new Array(868).fill(0), ghosts: gs });
    }
    frames.push({ ...frames[N], lives: 2 });
    return analyseDeaths(frames, { actions: new Array(N + 1).fill(1),
                                   telemetry: { value: Array.from({ length: N + 1 }, (_, j) => 5 - 0.2 * j), ...telemetry } })[0];
}
const out = {
    head_on: game((j) => [[100, 60 + 2 * j, 1, 1, 0]]),
    from_behind: game((j) => [[100, 190 - 3.5 * j, 3, 1, 0]]),
    power_off: game((j) => [[100, 60 + 2 * j, 1, 1, j < 15 ? 1 : 0]]),
    trapped: game((j) => [[100, 60 + 2 * j, 1, 1, 0], [100, 200 - 4 * j, 3, 1, 0]]),
    stopped: game((j) => [[100, 200 - 4.5 * j, 3, 1, 0]], (j) => [100, 150 - 2 * Math.min(j, 10), 3]),
    cut_off: game((j) => [[148 - 2 * j, 110, 2, 1, 0]]),
};
// a hybrid run: the last 6 decisions were the skill "flee" (index 5), which moved up; the note names the skill
const probs = Array.from({ length: N + 1 }, () => [0.1, 0.1, 0.1, 0.1, 0.1, 0.4, 0.1]);
const hy = game((j) => [[100, 60 + 2 * j, 1, 1, 0]], undefined, {
    action_probs: probs, decisions: Array.from({ length: N + 1 }, (_, j) => (j > N - 6 ? 5 : 1)),
    hybrid: { n_primitive: 5, skills: [{ index: 5, skill_id: "s1", version: 1, name: "flee" }, { index: 6, skill_id: "s2", version: 1, name: null }] } });
out.hybrid = [hy.last_skill, hy.skill_moves, hy.notes.find((n) => n.startsWith("Last move")) || ""];
out.none = deathSteps([{ lives: 3 }, { lives: 3 }]).length;
out.causes = Object.keys(CAUSES);
console.log(JSON.stringify(out));
"""


def check_deaths(tmp):
    """The Runs page's death investigation (lab/static/deaths.mjs, run in Node): every life lost in a replay is found,
    and each cause is told apart on made-up games."""
    node = shutil.which("node")
    if not node or not os.path.exists(os.path.join(ROOT, "pacman_gym", "web", "pacman_core.wasm")):
        print("SKIP  death investigation (node or pacman_gym/web/pacman_core.wasm not available)")
        return
    from pathlib import Path
    mod = os.path.join(ROOT, "lab", "static", "deaths.mjs")
    cases = os.path.join(tmp, "death_cases.mjs")
    with open(cases, "w") as f:
        f.write(DEATH_CASES_MJS % Path(mod).as_uri())
    r = subprocess.run([node, cases], capture_output=True, text=True, cwd=ROOT)
    out = json.loads(r.stdout) if r.returncode == 0 else {}
    got = {k: (v["cause"], v["ghost"]) for k, v in out.items() if isinstance(v, dict)}
    check("deaths: each cause told apart (ran into, from behind, power pellet wore off, trapped, stopped, cut off), "
          "with the catching ghost, the 10 s window and notes",
          got == {k: (k, 0) for k in ("head_on", "from_behind", "power_off", "trapped", "stopped", "cut_off")}
          and out["trapped"]["trapped_by"] == 1 and out["power_off"]["blue_ago_s"] == round(6 / 15, 2)
          and out["head_on"]["headline"] == "Ran into Blinky head-on" and out["stopped"]["still"] >= 5
          and all(v["last_alive"] == 20 and v["start"] == 0 and v["step"] == 21 and v["notes"] for k, v in out.items() if isinstance(v, dict))
          and "fell" in " ".join(out["head_on"]["notes"]) and out["none"] == 0 and len(out["causes"]) == 6,
          (r.stdout or r.stderr)[-400:])
    hy = out.get("hybrid") or [None, 0, ""]
    check("deaths: in a hybrid run the last move is credited to the skill that made it, with its probability and how long it had control",
          hy[0] == "flee" and hy[1] == 6 and "made by the skill flee" in hy[2] and "40%" in hy[2] and "last 6 moves" in hy[2], str(hy))
    paths = []
    for seed in (3, 11):
        p = os.path.join(tmp, f"deaths_fixture_{seed}.json")
        with open(p, "w") as f:
            json.dump(fixture_replay(seed), f)
        paths.append(p)
    r = subprocess.run([node, mod, *paths], capture_output=True, text=True, cwd=ROOT)
    res = json.loads(r.stdout) if r.returncode == 0 else []
    ok = len(res) == 2 and all(
        g["deaths_recorded"] == len(g["deaths"]) > 0
        and all(d["cause"] in out.get("causes", []) and 0 <= d["ghost"] <= 3 and d["headline"]
                and 0 <= d["last_alive"] - d["start"] <= 150 and d["step"] == d["last_alive"] + 1 for d in g["deaths"])
        for g in res)
    check("deaths: every life lost in a replay is found (`node lab/static/deaths.mjs <replay>`), each with a cause",
          ok, json.dumps([(g["deaths_recorded"], [d["cause"] for d in g["deaths"]]) for g in res]) if res else (r.stderr or "")[-300:])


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
            print("== heatmaps", flush=True)
            check_heatmaps(tmp, runs)
            print("== run replays", flush=True)
            check_run_replays(tmp, runs)
        print("== heatmap brief", flush=True)
        check_heatmap_brief(tmp)
        print("== replays", flush=True)
        check_replays(tmp, runs)
        print("== deaths", flush=True)
        check_deaths(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"{'FAILED' if failures else 'PASSED'}: {len(failures)} failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
