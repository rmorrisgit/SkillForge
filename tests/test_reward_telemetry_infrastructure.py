"""Regression coverage for portable rewards and future training artifacts."""
import copy
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

from skillforge import config, normalization, replay, reward_telemetry, rewards
from skillforge.envs import make_env, make_training_env
from tests import test_public_mode

ROOT = Path(__file__).resolve().parents[1]


class RewardTelemetryTests(unittest.TestCase):
    def test_all_profiles_and_custom_components_match_environment(self):
        for objective in (*config.OBJECTIVES, "custom_all_terms"):
            with self.subTest(objective=objective):
                cfg = config.load_config(sets=[f"reward.objective={objective if objective in config.OBJECTIVES else 'score'}",
                                               "env.max_episode_steps=120"])
                if objective == "custom_all_terms":
                    cfg["reward"]["weights"] = {t: (-0.25 if i % 2 else 0.75) for i, t in enumerate(rewards.ALL_TERMS)}
                w = cfg["reward"]["weights"]
                actions, step_returns = [], []
                env = make_env(cfg, noop_max=0, track_episode=True)
                try:
                    env.reset(seed=0)
                    for a in ([1] * 15 + [2] * 15 + [3] * 15 + [4] * 15) * 2:
                        _, reward, terminated, truncated, info = env.step(a)
                        actions.append(a)
                        step_returns.append(reward)
                        if terminated or truncated:
                            break
                    source = {"objective": objective, "training": {"reward_weights": w, "gamma": cfg["ppo"]["gamma"]}}
                    rep = replay.build(0, actions, source, frame_skip=cfg["env"]["frame_skip"], max_episode_steps=120)
                    tel = rep["telemetry"]["rewards"]
                    self.assertEqual(tel["provenance"], "reconstructed")
                    self.assertEqual(tel["terms_version"], rewards.terms_version(w))
                    self.assertEqual(set(tel["components"]), set(reward_telemetry.active_weights(w)))
                    self.assertEqual(reward_telemetry.problems(rep, tel), [])
                    for actual, reconstructed in zip(step_returns, tel["step_total"]):
                        self.assertAlmostEqual(actual, reconstructed, delta=2e-6)
                    for t, values in tel["step_components"].items():
                        self.assertAlmostEqual(sum(values), info[f"reward_{t}"], delta=0.0001)
                    self.assertAlmostEqual(sum(step_returns), info["reward_episode_raw"], places=8)
                finally:
                    env.close()

    def test_invalid_rewards_are_not_silently_displayed(self):
        cfg = config.load_config(sets=["reward.objective=profile_combined"])
        rep = replay.build(0, [1, 2, 3, 4], {"training": {"reward_weights": cfg["reward"]["weights"]}})
        for mutate in (lambda t: t["components"].pop(), lambda t: t["step_total"].pop(),
                       lambda t: t["step_total"].__setitem__(0, float("nan")),
                       lambda t: t["step_total"].__setitem__(0, 999),
                       lambda t: t["step_components"]["pellet"].__setitem__(0, float("inf")),
                       lambda t: t["weights"].__setitem__("pellet", 999)):
            broken = copy.deepcopy(rep)
            mutate(broken["telemetry"]["rewards"])
            self.assertTrue(reward_telemetry.problems(broken, broken["telemetry"]["rewards"]))
            self.assertFalse(replay.reconstruct_rewards_from_replay(broken)["available"])
        result = replay.reconstruct_rewards_from_replay(rep)
        self.assertEqual(result["source"], "reconstructed")
        self.assertIn("after gameplay", result["note"])
        rep["telemetry"]["rewards"]["provenance"] = "captured"
        self.assertEqual(replay.reconstruct_rewards_from_replay(rep)["source"], "recorded")
        self.assertIn("during gameplay", replay.reconstruct_rewards_from_replay(rep)["note"])

    def test_reconstruction_is_bound_to_owner_and_original_bytes(self):
        path = next((ROOT / "reference_runs").rglob("reward_telemetry/*.json"))
        doc = json.loads(path.read_bytes())
        recording = path.parent.parent / "replays" / path.name
        raw = recording.read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), doc["recording_sha256"])
        rep = json.loads(raw)
        self.assertTrue(reward_telemetry.read_sidecar(recording, doc["recording_id"], rep, raw)["available"])
        self.assertFalse(reward_telemetry.read_sidecar(recording, doc["recording_id"], rep, raw + b" ")["available"])
        self.assertFalse(reward_telemetry.read_sidecar(recording, "another owner", rep, raw)["available"])

    def test_standard_training_saves_checkpoint_statistics_and_episode_totals(self):
        from skillforge.train import train
        from skillforge.evaluate import load_model
        cfg = config.load_config(sets=["reward.objective=profile_combined", "train.n_envs=1", "train.total_timesteps=32",
                                      "train.checkpoint_freq=16", "ppo.n_steps=16", "ppo.batch_size=16", "ppo.n_epochs=1",
                                      "env.max_episode_steps=8", "policy.net_arch=[8]", "eval.freq=10000",
                                      'eval.suites=[{name="det_fixed", deterministic=true, noop_max=0, episodes=1}]'])
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "ppo"
            train(cfg, str(run))
            for checkpoint in (16, 32, None):
                model_path = run / (f"checkpoints/model_{checkpoint}_steps.zip" if checkpoint else "model.zip")
                self.assertTrue(normalization.path_for_model(model_path).is_file())
            venv = make_training_env(cfg)
            try:
                model = load_model(str(run), 16, training_env=venv)
                self.assertIs(model.get_vec_normalize_env(), venv)
                self.assertGreater(venv.ret_rms.count, 16)
                saved = float(venv.ret_rms.var)
                count = venv.ret_rms.count
                self.assertEqual(normalization.restore(venv, run / "checkpoints/model_16_steps.zip", cfg)["status"], "restored")
                self.assertEqual(float(venv.ret_rms.var), saved)
                self.assertEqual(normalization.restore(venv, run / "checkpoints/model_32_steps.zip", cfg)["status"], "restored")
                self.assertGreater(venv.ret_rms.count, count)
                changed = copy.deepcopy(cfg)
                changed["reward"]["weights"]["pellet"] += 1
                self.assertEqual(normalization.restore(venv, run / "model.zip", changed)["status"], "fresh")
            finally:
                venv.close()
            with (run / "monitor/env0.monitor.csv").open() as f:
                next(f)
                rows = list(csv.DictReader(f))
            self.assertTrue(rows)
            active = reward_telemetry.active_weights(cfg["reward"]["weights"])
            for row in rows:
                total = sum(float(row[f"reward_{c}"]) for c in active)
                self.assertAlmostEqual(total, float(row["reward_episode_raw"]), places=7)
                self.assertAlmostEqual(total, float(row["r"]), delta=0.00001)
            final = json.loads((run / "evals.jsonl").read_text().splitlines()[-1])
            ep_reward = final["suites"]["det_fixed"]["episodes"][0]["reward"]
            self.assertEqual(ep_reward["scale"], "raw")
            self.assertEqual(set(ep_reward["components"]), set(active))
            self.assertAlmostEqual(ep_reward["total"], sum(ep_reward["components"].values()))


class PublishedRewardTests(test_public_mode.ServerCase):
    def test_every_published_recording_loads_in_public_reward_store(self):
        # Any on-demand Python reconstruction is a test failure; Node uses the production browser store.
        from lab import server
        with mock.patch.object(server, "reference_dir", return_value=str(ROOT / "reference_runs")), \
                mock.patch.object(replay, "reconstruct_rewards_from_replay", side_effect=AssertionError("public Python reconstruction")):
            result = subprocess.run(["node", str(ROOT / "tests/public_reward_telemetry_check.mjs"), f"http://127.0.0.1:{self.port}"],
                                    capture_output=True, text=True, timeout=90)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("7 recordings, 6 published reconstructions", result.stdout)


if __name__ == "__main__":
    unittest.main()
