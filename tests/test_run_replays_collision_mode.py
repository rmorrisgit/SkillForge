"""skillforge.run_replays.record_games records a run's games on the run's own engine (env.collision_mode).

Regression: record_games used to call replay.build() without collision_mode, so a strict-engine run's games were re-simulated (and labelled)
on the legacy engine. replay.replay_from_episode already passed config_mod.collision_mode(cfg); both paths now agree.
No model is trained and no run artifact is touched: replay.play (the policy rollout) is replaced by fixed episodes in a temporary run folder.
"""
import json
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from skillforge import replay as replay_mod
from skillforge import run_replays

ACTIONS = [4] * 40 + [1] * 40 + [3] * 40 + [2] * 40        # a short fixed game: right, up, left, down


def run_cfg(collision_mode=None):
    from skillforge import config
    cfg = config.load_config(None, [])
    if collision_mode is None:
        cfg["env"].pop("collision_mode", None)
    else:
        cfg["env"]["collision_mode"] = collision_mode
    return cfg


class Model:
    num_timesteps = 1000


class RecordGamesCollisionModeTests(unittest.TestCase):
    def setUp(self):
        self.run = tempfile.mkdtemp(prefix="sf_run_replays_")
        self.addCleanup(shutil.rmtree, self.run, ignore_errors=True)
        with open(os.path.join(self.run, "meta.json"), "w", encoding="utf-8") as f:
            json.dump({"training_hash": "t", "eval_hash": "e", "native_library_sha256": None}, f)
        p = mock.patch.object(replay_mod, "training_params", return_value={})
        p.start()
        self.addCleanup(p.stop)

    def episode(self, metrics):
        return {"noop_start": 0, "actions": list(ACTIONS), "metrics": metrics, "telemetry": {}}

    def record(self, cfg, metrics):
        from skillforge import config
        with open(os.path.join(self.run, "config.json"), "w", encoding="utf-8") as f:
            json.dump(cfg, f)
        with open(os.path.join(self.run, "meta.json"), "w", encoding="utf-8") as f:
            json.dump({"training_hash": config.training_hash(cfg), "eval_hash": config.eval_hash(cfg), "native_library_sha256": None}, f)
        with mock.patch.object(replay_mod, "play", return_value=([self.episode(metrics)], Model(), cfg)):
            return run_replays.record_games(self.run, "det_fixed", games=1)

    def test_build_receives_the_configured_collision_mode(self):
        """The engine argument itself, independent of the native cores: strict when configured, legacy otherwise (older configs have no key)."""
        metrics = {"score": 0, "first_level_fraction": 0.0}
        for cfg, expected in ((run_cfg("strict"), "strict"), (run_cfg("legacy"), "legacy"), (run_cfg(), "legacy")):
            with mock.patch.object(replay_mod, "build", return_value={"format": replay_mod.FORMAT}) as build:
                self.record(cfg, metrics)
            self.assertEqual(build.call_args.kwargs.get("collision_mode"), expected, cfg["env"])
            experiment = build.call_args.kwargs["experiment"]
            self.assertEqual(experiment["training"]["checkpoint_timesteps"], 1000)
            self.assertEqual(experiment["evaluation"]["suite"], "det_fixed")

    def check_engine(self, mode):
        try:
            metrics, _ = replay_mod.simulate(0, ACTIONS, 4, collision_mode=mode)       # the evaluation episode as that engine plays it
        except (OSError, ImportError, RuntimeError) as e:
            self.skipTest(f"native {mode} core not available: {e}")
        cfg = run_cfg(mode if mode == "strict" else None)
        (rep,) = self.record(cfg, metrics)                                             # build() re-simulates and compares (expect=)
        self.assertEqual(rep["engine"].get("collision_mode", "legacy"), mode)
        self.assertEqual(rep["engine"]["engine_source_sha256"], replay_mod.engine_source_sha256(mode))
        self.assertEqual(replay_mod.hard_problems(replay_mod.verify(rep)), [])
        return rep

    def test_a_strict_run_records_verified_strict_replays(self):
        self.check_engine("strict")

    def test_a_legacy_run_is_unchanged(self):
        rep = self.check_engine("legacy")
        self.assertNotIn("collision_mode", rep["engine"])                             # legacy replays keep their old engine block

    def test_record_games_and_replay_from_episode_agree(self):
        """Both recording paths take the engine from config_mod.collision_mode(cfg)."""
        import inspect
        for fn in (run_replays.record_games, replay_mod.replay_from_episode):
            self.assertIn("collision_mode(cfg)", inspect.getsource(fn), fn.__qualname__)


if __name__ == "__main__":
    unittest.main()
