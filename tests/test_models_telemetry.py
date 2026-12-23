"""Focused regressions for the public Models chart evidence readers."""
import json
import tempfile
import unittest
from pathlib import Path

from lab import library, public_catalogue


class ModelsTelemetryTests(unittest.TestCase):
    def test_episode_history_preserves_checkpoint_and_extended_protocols(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "config.json").write_text(json.dumps({"env": {"max_episode_steps": 10000},
                "eval": {"suites": [{"name": "det_fixed"}, {"name": "sto_fixed"}]}}))
            first = {"levels_cleared": 1, "pellets_per_level": [244, 12]}
            last = {"levels_cleared": 4, "pellets_per_level": [244] * 4 + [19]}
            long = {"levels_cleared": 155, "pellets_per_level": [244] * 155 + [198], "reward": {"total": 10}}
            periodic = [{"label": "100", "timesteps": 100, "suites": {"sto_fixed": {"episodes": [first]}}},
                        {"label": "final", "timesteps": 200, "suites": {"sto_fixed": {"episodes": [last]}}}]
            (root / "evals.jsonl").write_text("\n".join(map(json.dumps, periodic)) + "\n")
            (root / "eval_final_max200000_det_fixed.json").write_text(json.dumps({
                "label": "final", "timesteps": 200, "max_episode_steps": 200000, "eval_hash": "extended",
                "suites": {"det_fixed": {"summary": {"episodes": 1}, "episodes": [long]}}}))
            history = library.evaluation_episode_history(str(root), 10000, library.standalone_evaluations(str(root)))
            self.assertEqual([v["max_episode_steps"] for v in history], [10000, 10000, 200000])
            self.assertEqual([v["timesteps"] for v in history], [100, 200, 200])
            self.assertEqual([v["suites"] for v in history], [{"sto_fixed": [first]}, {"sto_fixed": [last]}, {"det_fixed": [long]}])
            self.assertEqual(len({v["id"] for v in history}), 3)
            self.assertEqual(history[-1]["eval_hash"], "extended")

    def test_recording_counts_distinguish_moves_and_option_starts(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "replay.json"
            recording = {"format": library.FORMAT_REPLAY, "actions": [1, 2, 3, 4, 0], "telemetry": {
                "hybrid": {"action_map": ["noop", "up", "down", "left", "right", "skill_001@v1"], "steps_per_selection": "variable"},
                "decisions": [5, 5, 5, 1, 1], "option_step": [0, 1, 2, 0, 0]}}
            path.write_text(json.dumps(recording))
            result = library.read_recording_action_usage(path)
            self.assertEqual(list(result["executed"].values()), [1] * 5)
            self.assertEqual(list(result["decisions"].values()), [0, 2, 0, 0, 0, 1])
            recording["telemetry"]["option_step"] = [0, 1, 3, 0, 0]
            path.write_text(json.dumps(recording))
            self.assertIsNone(library.read_recording_action_usage(path)["decisions"])
            del recording["telemetry"]
            path.write_text(json.dumps(recording))
            self.assertIsNone(library.read_recording_action_usage(path)["decisions"])

    def test_progress_csv_invalidates_public_fingerprint(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            refs = root / "refs"
            folder = refs / "model"
            folder.mkdir(parents=True)
            progress = folder / "progress.csv"
            progress.write_text("time/total_timesteps,rollout/ep_rew_mean\n1,2\n")
            old = public_catalogue.compute_fingerprint(str(refs), str(root / "replays"), str(root / "examples"))
            with progress.open("a") as f:
                f.write("2,3\n")
            new = public_catalogue.compute_fingerprint(str(refs), str(root / "replays"), str(root / "examples"))
            self.assertNotEqual(old["reference_runs"][0]["files"]["progress.csv"], new["reference_runs"][0]["files"]["progress.csv"])
            old["reference_runs"][0]["files"].pop("progress.csv")
            new["reference_runs"][0]["files"].pop("progress.csv")
            self.assertEqual(old, new)


if __name__ == "__main__":
    unittest.main()
