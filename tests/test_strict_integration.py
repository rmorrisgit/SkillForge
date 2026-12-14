"""Engine collision mode is carried from a run's config through inline replay recording (diagnostics/gameplay_eval.py) and the Lab Library
entry the leaderboard classifies. Each check runs for both engines. Short episodes only (random legal actions until game over)."""
import json
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from skillforge import config as C  # noqa: E402
from skillforge import replay as R  # noqa: E402


def run_cfg(mode):
    sets = ['mask.mode="stationary"', "env.noop_max=0"] + ([f'env.collision_mode="{mode}"'] if mode != "legacy" else [])
    return C.load_config(None, sets)


def episode(mode, seed, max_steps=4000):
    """A finished game on the `mode` engine: seeded random legal actions until game over."""
    from pacman_gym import PacmanEnv
    from skillforge.masking import action_mask
    env = PacmanEnv(frame_skip=4, collision_mode=mode)
    rng, actions = np.random.default_rng(seed), []
    try:
        obs, _ = env.reset()
        for _ in range(max_steps):
            legal = np.nonzero(action_mask(obs, "stationary"))[0]
            a = int(legal[rng.integers(len(legal))])
            obs, _, term, _, _ = env.step(a)
            actions.append(a)
            if term:
                break
    finally:
        env.close()
    metrics, _ = R.simulate(0, actions, 4, collision_mode=mode)
    return {"noop_start": 0, "actions": actions, "metrics": metrics, "telemetry": {}}


class InlineRecordingTests(unittest.TestCase):
    """gameplay_eval's fallback recording path (ablated or non-official suites) used to rebuild every replay on the legacy engine, so a strict
    episode failed with 'game over before action N'."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="sf_strict_int_")
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def record(self, mode, seed=3):
        from diagnostics import gameplay_eval as G
        cfg = run_cfg(mode)
        run_dir = os.path.join(self.tmp, f"{mode}_run")
        os.makedirs(run_dir)
        json.dump(cfg, open(os.path.join(run_dir, "config.json"), "w"))
        ep = episode(mode, seed)
        path = G._save_recorded_episode(os.path.join(self.tmp, "out"), run_dir, f"{mode}_run", cfg, "removed", "det", True, 0, 1,
                                        None, 1000, ep, 0, "index:0")
        return json.load(open(path, encoding="utf-8")), ep

    def test_strict_episode_is_recorded_and_verified_on_the_strict_engine(self):
        rep, ep = self.record("strict")
        self.assertEqual(rep["engine"].get("collision_mode"), "strict")
        self.assertEqual(rep["engine"]["engine_source_sha256"], R.engine_source_sha256("strict"))
        self.assertEqual(R.verify(rep), [])
        self.assertEqual(rep["outcome"]["score"], ep["metrics"]["score"])

    def test_legacy_episode_is_recorded_unchanged(self):
        rep, _ = self.record("legacy")
        self.assertNotIn("collision_mode", rep["engine"])          # legacy replays stay byte-compatible with older files
        self.assertEqual(rep["engine"]["engine_source_sha256"], R.engine_source_sha256("legacy"))
        self.assertEqual(R.verify(rep), [])

    def test_a_strict_episode_differs_on_the_legacy_engine(self):
        """Why the mode matters: some strict games cannot be re-simulated on the legacy engine (the reported failure)."""
        for seed in range(12):
            ep = episode("strict", seed)
            try:
                legacy, _ = R.simulate(0, ep["actions"], 4, collision_mode="legacy")
            except ValueError:
                return                                              # 'game over before action N' on the wrong engine
            if any(legacy[k] != ep["metrics"][k] for k in R.OUTCOME_KEYS):
                return
        self.skipTest("no seed in 0..11 produced a strict game that differs on the legacy engine")


class LibraryEngineModeTests(unittest.TestCase):
    """The leaderboard's engine badge reads the Library entry's collision_mode (and /api/compare's)."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="sf_strict_lib_")
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.runs = os.path.join(self.tmp, "runs")
        self.replays = os.path.join(self.tmp, "replays")
        os.makedirs(self.runs)
        os.makedirs(self.replays)
        json.dump({"format": "skillforge-replay-index/1", "replays": []}, open(os.path.join(self.replays, "index.json"), "w"))
        for mode in ("strict", "legacy"):
            d = os.path.join(self.runs, f"{mode}_run")
            os.makedirs(d)
            json.dump(run_cfg(mode), open(os.path.join(d, "config.json"), "w"))
            json.dump({"collision_mode": mode} if mode == "strict" else {}, open(os.path.join(d, "meta.json"), "w"))

    def test_entries_carry_the_run_engine(self):
        from lab import library as L
        lib = L.Library(runs_dir=self.runs, replay_dir=self.replays)
        modes = {e["name"]: e.get("collision_mode") for e in lib.entries()}
        self.assertEqual(modes.get("strict_run"), "strict")
        self.assertEqual(modes.get("legacy_run"), "legacy")

    def test_leaderboard_reads_the_entry_and_compare_engine(self):
        src = open(os.path.join(ROOT, "pacman_gym", "web", "leaderboard.mjs"), encoding="utf-8").read()
        self.assertIn('e?.collision_mode === "strict"', src)
        self.assertIn('c?.collision_mode === "strict"', src)                  # /api/compare's run engine is used for aggregate rows too


if __name__ == "__main__":
    unittest.main()
