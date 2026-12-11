"""Synthetic bundled examples for the tests: the Model Library's "bundled example" feature without shipping any real model, replay or result.

A bundled example is a replay listed in pacman_gym/web/replays/index.json plus its stored training configuration (configs/examples/<run>.json)
and, optionally, the original run's aggregate evaluation (configs/examples/<run>.evaluation.json). This module builds such a set in a
temporary folder with the platform's own code: the replay is a real game played by the engine's pathfinding controller (so it re-simulates and
verifies like any recording), the run folder it came from is written in the formats skillforge.train and skillforge.evaluate write
(config.json, meta.json, train_summary.json, eval_history.csv, evals.jsonl), and the sidecars come from lab.library.freeze_example and
freeze_evaluation. Nothing is trained and no model is loaded.

    from tests import example_fixtures as FX
    FX.install(self)              # in setUp: points lab.library, skillforge.replay and lab.server at the fixture set for this test
    FX.SPECS[1]["training_hash"]  # facts about each example, computed from its configuration

The five examples follow the naming the Lab uses for runs (<objective>_<budget>_mask<mode>_seed<N>) and cover the cases the Library handles:
final models and checkpoints, a checkpoint that offers a second (checkpoint) budget, three evaluation suites and a non-default PPO setting."""
import atexit, json, os, shutil, sys, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

FINAL_TIMESTEPS = 1_001_472                       # 1M requested: 8 envs x 256 steps per update
LABELS = ["200000", "400000", "600000", "800000", "1000000", "final"]
COMMON = ['mask.mode="stationary"', "train.total_timesteps=1000000", "train.checkpoint_freq=200000"]
SPECS = [
    {"run": "score_1M_maskstationary_seed1", "sets": ['reward.objective="score"', "train.seed=1"], "checkpoint": "final",
     "suite": "sto_fixed", "episode": 25, "noop": 0, "file": "score_seed1_final_sto_fixed_ep25.json", "name": "Score — seed 1, final model"},
    {"run": "speedrun_1M_maskstationary_seed3", "sets": ['reward.objective="speedrun"', "train.seed=3"], "checkpoint": 600000,
     "suite": "det_noop30", "episode": 2, "noop": 12, "file": "speedrun_seed3_600000_det_noop30_ep2.json", "name": "Speedrun — seed 3, 600K checkpoint"},
    {"run": "balanced_1M_maskstationary_seed1", "sets": ['reward.objective="balanced"', "train.seed=1"], "checkpoint": 1000000,
     "suite": "det_noop30", "episode": 17, "noop": 5, "file": "balanced_seed1_1000000_det_noop30_ep17.json", "name": "Balanced — seed 1, 1M checkpoint"},
    {"run": "speedrun_1M_maskstationary_seed2", "sets": ['reward.objective="speedrun"', "train.seed=2"], "checkpoint": "final",
     "suite": "det_noop30", "episode": 4, "noop": 3, "file": "speedrun_seed2_final_det_noop30_ep4.json", "name": "Speedrun — seed 2, final model"},
    {"run": "speedrun_1M_maskstationary_ent001_seed1", "sets": ['reward.objective="speedrun"', "train.seed=1", "ppo.ent_coef=0.01"], "checkpoint": "final",
     "suite": "det_fixed", "episode": 0, "noop": 0, "file": "speedrun_ent001_seed1_final_det_fixed_ep0.json",
     "name": "Speedrun — seed 1, entropy coefficient 0.01, final model"},
]
_BUILT = {}


def _play(noop, max_steps=3000):
    """A complete game of the engine's pathfinding controller after `noop` no-op steps: the actions until the game ends (or max_steps)."""
    from pacman_gym import PacmanEnv
    env = PacmanEnv(frame_skip=4)
    try:
        env.reset()
        for _ in range(noop):
            env.step(0)
        actions = []
        for _ in range(max_steps):
            a = int(env.baseline_action())
            actions.append(a)
            _, _, term, _, _ = env.step(a)
            if term:
                break
        return actions
    finally:
        env.close()


def _episode(score, levels, steps, pellets, noop=0, ticks=None):
    """Episode metrics in the shape skillforge.metrics.EpisodeTracker.finish returns (for the synthetic aggregate evaluations)."""
    per_level = [244] * levels + [pellets]
    return {"score": score, "levels_cleared": levels, "level_clear_ticks": [ticks or 4300] * levels, "pellets_per_level": per_level,
            "first_level_fraction": per_level[0] / 244, "deaths": 3, "steps": steps, "game_ticks": steps * 5, "dots_eaten_final_level": pellets,
            "terminated": True, "truncated": False, "noop_start": noop, "stationary_steps": 0, "stationary_pct": 0.0, "longest_stop": 0,
            "stalls": 0, "stall_deaths": 0}


def _write(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)


def build(base):
    """Write the fixture set under base: runs/ (the source runs), web/replays/ (replays and index.json) and examples/ (the sidecars)."""
    from lab import library as L
    from skillforge import config as C
    from skillforge import replay as R
    from skillforge.evaluate import history_header, history_row, record
    from skillforge.metrics import summarize
    runs, replays, examples = (os.path.join(base, p) for p in ("runs", os.path.join("web", "replays"), "examples"))
    for d in (runs, replays, examples):
        os.makedirs(d, exist_ok=True)
    index = []
    out = []
    for k, spec in enumerate(SPECS):
        cfg = C.load_config(None, COMMON + spec["sets"])
        th, eh = C.training_hash(cfg), C.eval_hash(cfg)
        d = os.path.join(runs, spec["run"])
        os.makedirs(d)
        _write(os.path.join(d, "config.json"), cfg)
        meta = {"training_hash": th, "eval_hash": eh, "git_commit": "0000000fixture", "git_dirty": False, "python": "3.13", "torch": "2.15.0",
                "stable_baselines3": "2.9.2", "sb3_contrib": "2.9.2", "gymnasium": "1.4.0", "numpy": "2.5.5", "algorithm": "MaskablePPO",
                "started": "2026-01-02T03:04:05"}
        _write(os.path.join(d, "meta.json"), meta)
        # the replay: one real game; its outcome is the best game of its suite at its checkpoint, as the Lab's "auto" selection picks
        actions = _play(spec["noop"])
        ts = FINAL_TIMESTEPS if spec["checkpoint"] == "final" else spec["checkpoint"]
        source = {"run": spec["run"], "checkpoint": spec["checkpoint"], "timesteps": ts, "objective": cfg["reward"]["objective"],
                  "seed": cfg["train"]["seed"], "policy_obs": "features_v2", "action_mask": "stationary", "training_hash": th, "eval_hash": eh,
                  "suite": spec["suite"], "deterministic": next(s for s in cfg["eval"]["suites"] if s["name"] == spec["suite"])["deterministic"],
                  "eval_seed": cfg["eval"]["seed"], "episode": spec["episode"], "selected_by": f"index:{spec['episode']}",
                  "training": R.training_params(d, None if spec["checkpoint"] == "final" else spec["checkpoint"], ts)}
        n = len(actions)
        replay = R.build(spec["noop"], actions, source, title="", telemetry={"action_probs": [[0.2] * 5] * n, "value": [0.0] * n})
        replay["title"] = R.auto_title(replay)
        _write(os.path.join(replays, spec["file"]), replay)
        o = replay["outcome"]
        # the aggregate evaluations of the run, every 200k steps and final: written with skillforge.evaluate's own record and history row
        hist = [history_header(cfg)]
        recs = []
        for j, label in enumerate(LABELS):
            t = FINAL_TIMESTEPS if label == "final" else int(label)
            results = {}
            for s in cfg["eval"]["suites"]:
                eps = [_episode(1000 + 150 * j + 20 * i + 37 * k, 0, 700 + 10 * i, 180 + i % 40, noop=i % 31) for i in range(s["episodes"])]
                if s["name"] == spec["suite"] and (label == str(spec["checkpoint"]) or (label == "final" and spec["checkpoint"] == "final")):
                    eps[min(spec["episode"], len(eps) - 1)] = {**_episode(o["score"], o["levels_cleared"], o["steps"], o["pellets_per_level"][-1],
                                                                          spec["noop"], (o["level_clear_ticks"] or [None])[0])}
                results[s["name"]] = {"summary": summarize(eps), "episodes": eps}
            recs.append(record(cfg, "ppo", results, label=label, timesteps=t))
            hist.append(history_row(cfg, label, t, round(100.0 * (j + 1), 1), results))
        with open(os.path.join(d, "evals.jsonl"), "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        with open(os.path.join(d, "eval_history.csv"), "w", encoding="utf-8", newline="") as f:
            f.write("\n".join(",".join("" if v is None else str(v) for v in row) for row in hist) + "\n")
        _write(os.path.join(d, "train_summary.json"), {
            "total_timesteps": FINAL_TIMESTEPS, "wall_seconds": 600.0, "steps_per_second": 1669.1, "steps_per_second_excluding_eval": 2500.0,
            "eval_seconds": 200.0, "first_eval_completion_timesteps": {s["name"]: None for s in cfg["eval"]["suites"]},
            "first_eval_reliable_completion_timesteps": {s["name"]: None for s in cfg["eval"]["suites"]},
            "training_episodes": {"episodes": 1300, "episodes_clearing_a_level": 1, "level_clears": [{"timesteps": 450000, "levels_cleared": 1, "score": 4000}]},
            "final_eval": {name: r["summary"] for name, r in recs[-1]["suites"].items()}, "hybrid_training": None})
        L.freeze_example(os.path.join(replays, spec["file"]), original_config=os.path.join(d, "config.json"), original_meta=os.path.join(d, "meta.json"),
                         budget=1_000_000, examples_dir=examples)
        L.freeze_evaluation(d, examples_dir=examples)
        index.append({"file": spec["file"], "title": replay["title"]})
        out.append({**spec, "config": cfg, "training_hash": th, "eval_hash": eh, "timesteps": ts, "outcome": o, "run_dir": d})
    _write(os.path.join(replays, "index.json"), {"format": "skillforge-replay-index/1", "replays": index})
    return {"base": base, "runs": runs, "replay_dir": replays, "web_dir": os.path.dirname(replays), "examples_dir": examples, "specs": out}


def fixture():
    """The fixture set, built once per test process (it takes about a second) and removed at exit."""
    if not _BUILT:
        base = tempfile.mkdtemp(prefix="sf_examples_fixture_")
        atexit.register(shutil.rmtree, base, True)
        _BUILT.update(build(base))
        for spec, built in zip(SPECS, _BUILT["specs"]):
            spec.update({k: built[k] for k in ("config", "training_hash", "eval_hash", "timesteps", "outcome", "run_dir")})
    return _BUILT


def install(test):
    """Point lab.library, skillforge.replay and lab.server at the fixture set for the duration of one test (unittest.TestCase)."""
    from unittest import mock
    from lab import library as L
    from lab import server as S
    from skillforge import replay as R
    fx = fixture()
    for target, name, value in ((L, "REPLAY_DIR", fx["replay_dir"]), (L, "EXAMPLES_DIR", fx["examples_dir"]), (R, "REPLAY_DIR", fx["replay_dir"]),
                                (S, "WEB_DIR", fx["web_dir"])):
        p = mock.patch.object(target, name, value)
        p.start()
        test.addCleanup(p.stop)
    return fx
