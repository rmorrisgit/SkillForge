"""Multi-step hybrid PPO: duration-aware GAE and rewards (skills/option_ppo.py), capability options inside HybridActions (skills/hybrid_env.py with the
shared executor skills/options.py), environment-step accounting, configuration and hashes, evaluation metrics, telemetry."""
import json
import os
import tempfile
import unittest

import numpy as np
import torch as th
from gymnasium import spaces

from skillforge import config as C
from skillforge.metrics import EpisodeTracker
from skillforge.skills.option_ppo import OptionRolloutBuffer, decision_rewards
from tests.helpers import needs_native


def _fill(buf, rewards, values, starts):
    for t in range(len(rewards)):
        buf.add(np.zeros((1, 2), np.float32), np.zeros((1, 1)), np.array([rewards[t]], np.float32), np.array([starts[t]], np.float32),
                th.tensor([values[t]]), th.tensor([0.0]), action_masks=np.ones((1, 3), np.float32))


class DurationAwareGaeTests(unittest.TestCase):
    OBS, ACT = spaces.Box(-1, 1, (2,), np.float32), spaces.Discrete(3)

    def test_with_every_duration_one_it_is_exactly_maskable_ppo(self):
        from sb3_contrib.common.maskable.buffers import MaskableRolloutBuffer
        rng = np.random.default_rng(0)
        r, v, s = rng.normal(size=8), rng.normal(size=8), [1, 0, 0, 1, 0, 0, 0, 0]
        ref = MaskableRolloutBuffer(8, self.OBS, self.ACT, "cpu", gamma=0.99, gae_lambda=0.95, n_envs=1)
        new = OptionRolloutBuffer(8, self.OBS, self.ACT, "cpu", gamma=0.99, gae_lambda=0.95, n_envs=1)
        _fill(ref, r, v, s)
        new.reset()
        for t in range(8):
            _fill(new, [r[t]], [v[t]], [s[t]])
            new.set_last_durations([1], 0.99)
        for b in (ref, new):
            b.compute_returns_and_advantage(last_values=th.tensor([0.3]), dones=np.array([0]))
        np.testing.assert_allclose(new.advantages, ref.advantages, rtol=1e-6)
        np.testing.assert_allclose(new.returns, ref.returns, rtol=1e-6)

    def test_bootstrap_and_gae_use_gamma_to_the_duration(self):
        g, lam = 0.9, 0.5
        buf = OptionRolloutBuffer(3, self.OBS, self.ACT, "cpu", gamma=g, gae_lambda=lam, n_envs=1)
        r, v, k = [1.0, 2.0, -1.0], [0.5, 1.0, 2.0], [1, 3, 2]
        for t in range(3):
            _fill(buf, [r[t]], [v[t]], [1 if t == 0 else 0])
            buf.set_last_durations([k[t]], g)
        last = 4.0
        buf.compute_returns_and_advantage(last_values=th.tensor([last]), dones=np.array([0]))
        d2 = r[2] + g ** 2 * last - v[2]
        d1 = r[1] + g ** 3 * v[2] - v[1]
        d0 = r[0] + g ** 1 * v[1] - v[0]
        a2 = d2
        a1 = d1 + g ** 3 * lam * a2
        a0 = d0 + g ** 1 * lam * a1
        np.testing.assert_allclose(buf.advantages[:, 0], [a0, a1, a2], rtol=1e-5)
        np.testing.assert_allclose(buf.returns[:, 0], np.array([a0, a1, a2]) + v, rtol=1e-5)

    def test_an_episode_boundary_stops_the_bootstrap(self):
        buf = OptionRolloutBuffer(2, self.OBS, self.ACT, "cpu", gamma=0.9, gae_lambda=1.0, n_envs=1)
        _fill(buf, [1.0], [0.0], [1]); buf.set_last_durations([5], 0.9)
        _fill(buf, [2.0], [7.0], [1]); buf.set_last_durations([1], 0.9)          # a new episode starts at step 1
        buf.compute_returns_and_advantage(last_values=th.tensor([0.0]), dones=np.array([1]))
        self.assertAlmostEqual(float(buf.returns[0, 0]), 1.0, places=5)           # no value of the next episode leaks back
        self.assertAlmostEqual(float(buf.returns[1, 0]), 2.0, places=5)


class DecisionRewardTests(unittest.TestCase):
    def test_one_step_rewards_are_untouched_and_options_use_the_discounted_sum(self):
        infos = [{}, {"option_steps": 1, "option_discounted_reward": 99.0}, {"option_steps": 3, "option_discounted_reward": 5.5}]
        r, d = decision_rewards(np.array([1.0, 2.0, 3.0]), infos, 0.99)
        np.testing.assert_allclose(r, [1.0, 2.0, 5.5])
        self.assertEqual(list(d), [1, 1, 3])

    def test_discounted_option_reward_is_scaled_like_the_step_reward(self):
        class Norm:
            norm_reward = True

            def normalize_reward(self, x):
                return x / 4.0
        r, _ = decision_rewards(np.array([0.5]), [{"option_steps": 2, "option_discounted_reward": 8.0}], 0.99, Norm())
        self.assertAlmostEqual(float(r[0]), 2.0)


class TruncationTests(unittest.TestCase):
    def test_time_limit_bootstrap_uses_gamma_to_the_duration_and_termination_does_not_bootstrap(self):
        from skillforge.skills.option_ppo import bootstrap_truncated
        r = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32)
        infos = [{"terminal_observation": "x", "TimeLimit.truncated": True}, {"terminal_observation": "x", "TimeLimit.truncated": True},
                 {"terminal_observation": "x", "TimeLimit.truncated": False}, {}]
        bootstrap_truncated(r, np.array([1, 1, 1, 0]), infos, np.array([1, 4, 3, 2]), 0.9, lambda obs: 10.0)
        np.testing.assert_allclose(r, [1 + 0.9 * 10, 1 + 0.9 ** 4 * 10, 1.0, 1.0], rtol=1e-6)


class ConfigTests(unittest.TestCase):
    BASE = ["mask.mode=\"stationary\"", "reward.objective=\"speedrun\""]

    def _cfg(self, d, *extra):
        path = os.path.join(d, "m.json")
        json.dump({"manifest_hash": "abc"}, open(path, "w"))
        return C.load_config(None, self.BASE + [f"hybrid.manifest={json.dumps(path)}", "hybrid.library=\"x\"", "hybrid.allow_non_production=true", *extra])

    def test_validation(self):
        with tempfile.TemporaryDirectory() as d:
            for bad in ("0", "true", "1.5", "201"):
                with self.assertRaises(C.ConfigError):
                    self._cfg(d, f"hybrid.max_option_steps={bad}")
            with self.assertRaises(C.ConfigError):                                # needs selectable capabilities
                C.load_config(None, self.BASE + ["hybrid.max_option_steps=5"])
            with self.assertRaises(C.ConfigError):
                self._cfg(d, "hybrid.max_option_steps=5", "hybrid.availability_only=true")
            self.assertEqual(C.option_steps(self._cfg(d, "hybrid.max_option_steps=20")), 20)
            self.assertEqual(C.option_steps(self._cfg(d)), 1)
            self.assertEqual(C.option_steps(C.load_config(None, self.BASE)), 1)

    def test_single_step_runs_keep_their_hash_and_multi_step_runs_get_their_own(self):
        with tempfile.TemporaryDirectory() as d:
            h0 = C.training_hash(self._cfg(d))
            self.assertEqual(C.training_hash(self._cfg(d, "hybrid.max_option_steps=1")), h0)
            h5, h20 = C.training_hash(self._cfg(d, "hybrid.max_option_steps=5")), C.training_hash(self._cfg(d, "hybrid.max_option_steps=20"))
            self.assertEqual(len({h0, h5, h20}), 3)

    def test_algorithm_follows_the_option_setting(self):
        from skillforge.evaluate import algorithm
        from skillforge.skills.option_ppo import OptionMaskablePPO
        from sb3_contrib import MaskablePPO
        with tempfile.TemporaryDirectory() as d:
            self.assertIs(algorithm(self._cfg(d)), MaskablePPO)
            self.assertIs(algorithm(self._cfg(d, "hybrid.max_option_steps=5")), OptionMaskablePPO)


class TrackerTests(unittest.TestCase):
    def test_a_multi_step_decision_counts_each_primitive_step(self):
        t = EpisodeTracker({"level": 0, "lives": 3})
        t.update({"lives": 3, "level": 0, "ticks": 40, "option_stopped": [False, True, True, True]})
        self.assertEqual((t.steps, t.stopped_steps, t.longest_stop), (4, 3, 3))
        t.update({"lives": 2, "level": 0, "ticks": 60, "option_stopped": [True, True]})          # a life lost on the decision's last step
        self.assertEqual((t.steps, t.deaths, t.run), (6, 1, 0))

    def test_without_option_flags_it_is_the_one_step_tracker(self):
        a, b = EpisodeTracker({"level": 0, "lives": 3}), EpisodeTracker({"level": 0, "lives": 3})
        for stopped, lives in ((True, 3), (True, 3), (False, 2), (True, 2)):
            a.update({"lives": lives, "level": 0, "ticks": 0}, stopped=stopped)
            b.update({"lives": lives, "level": 0, "ticks": 0, "option_stopped": [stopped]})
        self.assertEqual(vars(a), vars(b))


SKILLS = [("always_left", "diagnostic control", "def skill(state):\n    return LEFT\n"),
          ("left_until_tick", "diagnostic control", "def skill(state):\n    if state.time.ticks % 40 >= 32:\n        return None\n    return LEFT\n")]


@needs_native
class OptionEnvTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from skillforge.skills.diagnostic import build_diagnostic_library
        cls.tmp = tempfile.TemporaryDirectory()
        lib, manifest = build_diagnostic_library(os.path.join(cls.tmp.name, "lib"), SKILLS)
        cls.path = os.path.join(cls.tmp.name, "manifest.json")
        json.dump(manifest, open(cls.path, "w"))
        cls.lib = lib

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def cfg(self, *extra):
        return C.load_config(None, ["mask.mode=\"stationary\"", "reward.objective=\"speedrun\"", f"hybrid.manifest={json.dumps(self.path)}",
                                    f"hybrid.library={json.dumps(self.lib.root)}", "hybrid.allow_non_production=true", *extra])

    def _play(self, cfg, policy, decisions):
        from skillforge.envs import make_env
        env = make_env(cfg, noop_max=0)
        env.reset(seed=0)
        out = []
        for _ in range(decisions):
            a = policy(env.action_masks())
            _, reward, term, trunc, info = env.step(a)
            out.append((a, reward, dict(info, _truncated=trunc)))
            if term or trunc:
                break
        env.close()
        return out

    def test_an_option_runs_until_its_own_none_or_the_bound_and_reports_what_it_executed(self):
        from skillforge.envs import make_env
        from skillforge.skills.options import TERMINATIONS
        cfg = self.cfg("hybrid.max_option_steps=6")
        pick = lambda m: 6 if m[6] else (5 if m[5] else int(np.nonzero(m[:5])[0][0]))
        steps = self._play(cfg, pick, 40)
        standard = make_env(C.load_config(None, ["mask.mode=\"stationary\"", "reward.objective=\"speedrun\""]), noop_max=0)
        standard.reset(seed=0)
        seen = set()
        for a, reward, info in steps:
            k = info["option_steps"]
            self.assertEqual(len(info["option_actions"]), k)
            self.assertEqual(len(info["option_stopped"]), k)
            self.assertLessEqual(k, 6)
            rs = []
            for p in info["option_actions"]:                                      # the same primitive actions on a plain env give the same rewards
                _, r, _, _, _ = standard.step(p)
                rs.append(r)
            self.assertAlmostEqual(reward, sum(rs), places=5)
            self.assertAlmostEqual(info["option_discounted_reward"], sum(r * 0.99 ** i for i, r in enumerate(rs)), places=4)
            if a >= 5:
                self.assertIn(info["option_reason"], TERMINATIONS)
                seen.add(info["option_reason"])
                if info["option_reason"] == "max_steps":
                    self.assertEqual(k, 6)
            else:
                self.assertEqual(k, 1)
        standard.close()
        self.assertTrue(seen & {"capability_none", "masked", "max_steps"}, seen)

    def test_an_option_stops_at_the_time_limit_and_the_episode_has_exactly_the_limit_in_steps(self):
        cfg = self.cfg("hybrid.max_option_steps=20", "env.max_episode_steps=25")
        steps = self._play(cfg, lambda m: 5 if m[5] else int(np.nonzero(m[:5])[0][0]), 200)
        total = sum(info["option_steps"] for _, _, info in steps)
        last = steps[-1][2]
        self.assertEqual(total, 25)                                               # TimeLimit counts primitive steps, inside the option wrapper
        self.assertTrue(last["_truncated"])
        if steps[-1][0] >= 5:
            self.assertEqual(last["option_reason"], "episode_end")

    def test_single_step_hybrid_is_unchanged(self):
        steps = self._play(self.cfg(), lambda m: 5 if m[5] else int(np.nonzero(m[:5])[0][0]), 30)
        for a, _, info in steps:
            self.assertNotIn("option_steps", info)
            self.assertEqual(info["hybrid_action"], a)

    def test_option_training_counts_environment_steps_and_records_durations(self):
        from skillforge.envs import make_training_env
        from skillforge.skills.hybrid_env import collect_telemetry, reset_telemetry
        from skillforge.skills.option_ppo import OptionMaskablePPO
        cfg = self.cfg("hybrid.max_option_steps=8", "train.n_envs=2")
        venv = make_training_env(cfg)
        reset_telemetry(venv)
        model = OptionMaskablePPO("MultiInputPolicy", venv, seed=0, device="cpu", verbose=0, n_steps=32, batch_size=32, n_epochs=1,
                                  policy_kwargs=dict(net_arch=[16]))
        model.learn(total_timesteps=200)
        tele = collect_telemetry(venv)
        venv.close()
        opt = tele["options"]
        self.assertEqual(opt["primitive_steps"], model.num_timesteps)            # the budget is in environment steps
        self.assertGreaterEqual(model.num_timesteps, 200)
        self.assertEqual(opt["decisions"], tele["steps"])
        self.assertGreaterEqual(opt["primitive_steps"], opt["decisions"])
        self.assertEqual(tele["primitive_steps_spent"], opt["primitive_steps"])
        per = opt["per_capability"]
        self.assertEqual(len(per), 2)
        self.assertGreater(sum(p["initiations"] for p in per.values()), 0)
        for name, p in per.items():
            if p["initiations"]:
                self.assertEqual(sum(p["duration_histogram"].values()), p["initiations"])
                self.assertEqual(sum(p["termination_reasons"].values()), p["initiations"])
                self.assertLessEqual(p["mean_duration"], 8)

    def test_a_trained_multi_step_run_records_verified_replays_and_heatmaps_with_every_primitive_step(self):
        from skillforge import heatmap, replay as rp, run_replays
        from skillforge.train import train
        cfg = self.cfg("hybrid.max_option_steps=6", "train.n_envs=1", "train.total_timesteps=256", "ppo.n_steps=64", "ppo.batch_size=64",
                       "ppo.n_epochs=1", "train.checkpoint_freq=128", "eval.freq=100000", "env.max_episode_steps=400",
                       'eval.suites=[{name="det_fixed", deterministic=true, noop_max=0, episodes=1}]', "policy.net_arch=[16]")
        with tempfile.TemporaryDirectory() as d:
            run = os.path.join(d, "run")
            summary = train(cfg, run)
            self.assertGreaterEqual(summary["total_timesteps"], 256)
            from skillforge.normalization import path_for_model
            checkpoint_dir = os.path.join(run, "checkpoints")
            model_files = [f for f in os.listdir(checkpoint_dir) if f.startswith("model_") and f.endswith("_steps.zip")]
            stats = [path_for_model(os.path.join(checkpoint_dir, f)).name for f in model_files] if cfg["normalize"]["reward"] else []
            self.assertEqual(sorted(os.listdir(checkpoint_dir)), sorted(model_files + stats))
            self.assertTrue(model_files)
            r = rp.record(run, "det_fixed")
            t = r["telemetry"]
            self.assertEqual(rp.hard_problems(rp.verify(r)), [])
            self.assertEqual(len(r["actions"]), r["outcome"]["steps"])                 # every primitive step, not only decisions
            for name in ("action_probs", "value", "action_mask", "decisions", "option_step", "option_end"):
                self.assertEqual(len(t[name]), len(r["actions"]), name)
            self.assertEqual(t["hybrid"]["max_option_steps"], 6)
            self.assertEqual(len(t["rewards"]["step_total"]), len(r["actions"]))
            self.assertEqual(t["rewards"]["provenance"], "reconstructed")
            for i, s in enumerate(t["option_step"]):                                    # a continuation step repeats the decision that started it
                if s > 0:
                    self.assertEqual(t["decisions"][i], t["decisions"][i - 1])
                    self.assertGreaterEqual(t["decisions"][i], 5)
            games = run_replays.record_games(run, "det_fixed", games=1)
            self.assertEqual(rp.hard_problems(rp.verify(games[0])), [])
            self.assertIn("hybrid", games[0]["telemetry"])
            self.assertEqual(games[0]["telemetry"]["rewards"]["step_total"], t["rewards"]["step_total"])
            h = heatmap.record(run, "det_fixed", log=lambda *a: None)
            self.assertEqual(h["totals"]["visits"], h["summary"]["steps"]["mean"])     # one visit per primitive step


if __name__ == "__main__":
    unittest.main()
