"""Configurable reward terms (skillforge/rewards.py, reward-terms-v2): earlier configurations, hashes and rewards are unchanged; the optional terms
are computed per primitive step from what the engine reports, recorded only when set, restored with snapshots, and edited by the Lab form."""
import os
import unittest

import numpy as np

from skillforge import config as C
from skillforge import rewards as R

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# training hashes of the presets as resolved before the optional terms existed (computed with the earlier skillforge/config.py)
PRESET_HASHES = {"score": "bd0dc9e70c6ed849", "balanced": "7c1bdd30dd3da5a6", "safe_speedrun": "7dec0ce7fada2044", "speedrun": "fda3cf6593153f17"}
ALL_ON = ['reward.objective="speedrun"', "reward.presets.speedrun.ghost=3", "reward.presets.speedrun.fruit=4",
          "reward.presets.speedrun.power_pellet=5", "reward.presets.speedrun.pellet_progress=0.5"]


def native():
    return os.path.exists(__import__("pacman_gym.build", fromlist=["LIB"]).LIB)


class Resolution(unittest.TestCase):
    def test_presets_resolve_and_hash_exactly_as_before(self):
        for obj, h in PRESET_HASHES.items():
            cfg = C.load_config(None, [f'reward.objective="{obj}"'])
            self.assertEqual(set(cfg["reward"]["weights"]), set(C.REWARD_TERMS), obj)      # no optional key in a preset's resolved config
            self.assertEqual(C.training_hash(cfg), h, obj)
        self.assertEqual(C.training_hash(C.load_config(None, ['reward.objective="score"', 'mask.mode="stationary"'])), "607dddba02554ff8")

    def test_optional_terms_are_recorded_only_when_non_zero(self):
        zero = C.load_config(None, ['reward.objective="speedrun"', "reward.presets.speedrun.ghost=0"])
        self.assertEqual(C.training_hash(zero), PRESET_HASHES["speedrun"])
        on = C.load_config(None, ALL_ON)
        self.assertEqual(on["reward"]["weights"]["ghost"], 3.0)
        self.assertEqual(set(on["reward"]["weights"]), set(C.REWARD_TERMS) | {"ghost", "fruit", "power_pellet", "pellet_progress"})   # the v2 terms ALL_ON sets
        self.assertNotEqual(C.training_hash(on), PRESET_HASHES["speedrun"])

    def test_unknown_or_non_numeric_weights_are_refused(self):
        for bad in ("reward.presets.score.ghosts=1", 'reward.presets.score.ghost="many"', "reward.presets.score.fruit=true"):
            with self.assertRaises(C.ConfigError, msg=bad):
                C.load_config(None, [bad])

    def test_reward_record_names_the_customised_terms(self):
        plain = C.reward_record(C.load_config(None, ['reward.objective="speedrun"']))
        self.assertFalse(plain["custom"])
        self.assertEqual(plain["terms_version"], "core")
        rec = C.reward_record(C.load_config(None, ALL_ON + ["reward.presets.speedrun.step=-1"]))
        self.assertTrue(rec["custom"])
        self.assertEqual(set(rec["customized_terms"]), {"ghost", "fruit", "power_pellet", "pellet_progress", "step"})
        self.assertEqual(rec["customized_terms"]["step"], {"preset": -0.5, "value": -1.0})
        self.assertEqual(rec["terms_version"], R.VERSION)
        self.assertEqual(rec["optional_terms"], ["ghost", "fruit", "power_pellet", "pellet_progress"])


class EventAccounting(unittest.TestCase):
    def test_power_pellet_resets_the_ghost_chain(self):
        # a power pellet (50) and then the first ghost of the new chain (200): one pill, one ghost, no fruit
        self.assertEqual(R.events((4, 3), (3, 1), 250, 1, 0), (1, 0, 1))

    def test_two_ghosts_in_one_step_and_fruit(self):
        self.assertEqual(R.events((2, 1), (2, 3), 400 + 800, 0, 0), (2, 0, 0))
        self.assertEqual(R.events((2, 0), (2, 0), 10 + 300, 1, 0), (0, 1, 0))      # a dot and a 300-point fruit

    def test_level_clear_counts_the_remaining_power_pellets(self):
        # the refilled maze shows 4 power pellets again; the 1 that was left was eaten on the clearing step
        self.assertEqual(R.events((1, 0), (4, 0), 50, 1, 1), (0, 0, 1))

    def test_round_restart_resets_the_chain_without_a_ghost(self):
        self.assertEqual(R.events((2, 2), (2, 0), 0, 0, 0), (0, 0, 0))

    def test_ghost_points_follow_the_chain(self):
        self.assertEqual([R.ghost_points(k - 1, k) for k in range(1, 5)], [200, 400, 800, 1600])


@unittest.skipUnless(native(), "needs the native core (python pacman_gym/build.py)")
class LiveGame(unittest.TestCase):
    """One controller game: the core terms (and so the preset reward) are unchanged by the optional terms, every reward equals sum(weight * term),
    the score decomposes exactly into dots, power pellets, ghosts and fruit, and pellet_progress is gamma * Phi(s') - Phi(s)."""

    @classmethod
    def setUpClass(cls):
        from skillforge.envs import make_env, raw_observation
        cls.raw_observation = staticmethod(raw_observation)
        cls.cfg_on = C.load_config(None, ALL_ON)
        cls.cfg_off = C.load_config(None, ['reward.objective="speedrun"'])
        cls.env_on, cls.env_off = make_env(cls.cfg_on, noop_max=0), make_env(cls.cfg_off, noop_max=0)

    @classmethod
    def tearDownClass(cls):
        cls.env_on.close()
        cls.env_off.close()

    def play(self, steps=1500):
        self.env_on.reset()
        self.env_off.reset()
        pe = self.env_on.unwrapped
        gamma = self.cfg_on["ppo"]["gamma"]
        w = self.cfg_on["reward"]["weights"]
        phi_prev = R.potential(self.raw_observation(self.env_on), False)
        rows = []
        for _ in range(steps):
            a = int(pe.baseline_action())
            _, r_on, term, trunc, i_on = self.env_on.step(a)
            _, r_off, _, _, i_off = self.env_off.step(a)
            t = i_on["reward_terms"]
            phi = R.potential(self.raw_observation(self.env_on), term)
            rows.append((r_on, r_off, t, i_off["reward_terms"], gamma * phi - phi_prev))
            phi_prev = phi
            if term or trunc:
                break
        return rows, w

    def test_reward_is_the_weighted_sum_and_core_terms_are_unchanged(self):
        rows, w = self.play()
        self.assertGreater(len(rows), 300)
        for r_on, r_off, t, t_off, shaping in rows:
            self.assertEqual({k: t[k] for k in C.REWARD_TERMS}, t_off)
            self.assertAlmostEqual(r_off, sum(w[k] * t_off[k] for k in C.REWARD_TERMS))
            self.assertAlmostEqual(r_on, sum(w[k] * t[k] for k in t), places=6)
            self.assertAlmostEqual(t["pellet_progress"], shaping, places=6)
        self.assertGreater(sum(t["power_pellet"] for _, _, t, _, _ in rows), 0)       # the controller eats power pellets in a long game
        self.assertTrue(all(t["power_pellet"] <= t["pellet"] for _, _, t, _, _ in rows))

    def test_score_decomposes_into_the_counted_events(self):
        rows, _ = self.play()
        for _, _, t, _, _ in rows:
            pills, ghosts, fruit = t["power_pellet"], t["ghost"], t["fruit"]
            rest = t["score"] - 10 * (t["pellet"] - pills) - 50 * pills
            self.assertGreaterEqual(rest, 0, t)                                        # ghosts and fruit are the only other score sources
            if ghosts == 0:
                self.assertEqual(fruit, int(rest > 0), t)                              # any other remainder is a fruit's points
            self.assertIn(fruit, (0, 1))

    def test_snapshot_restore_reproduces_optional_terms(self):
        from skillforge import snapshots
        self.env_on.reset()
        pe = self.env_on.unwrapped
        for _ in range(120):
            self.env_on.step(int(pe.baseline_action()))
        snap = snapshots.capture(self.env_on)
        acts = []
        first = []
        for _ in range(40):
            a = int(pe.baseline_action())
            acts.append(a)
            first.append(self.env_on.step(a)[1])
        snapshots.restore(self.env_on, snap)
        again = [self.env_on.step(a)[1] for a in acts]
        np.testing.assert_allclose(again, first)


class NavigationEfficiency(unittest.TestCase):
    @unittest.skipUnless(native(), "needs the native core")
    def test_distance_uses_the_cached_matrix(self):
        from pacman_gym import PacmanEnv
        env = PacmanEnv()
        try:
            obs, _ = env.reset()
            d = R.nearest_pellet_distance(obs)
            self.assertIsInstance(d, int)
            self.assertGreaterEqual(d, 0)
            self.assertEqual(R.distance_matrix.cache_info().currsize, 1)
            import time
            t0 = time.perf_counter()
            for _ in range(500):
                R.nearest_pellet_distance(obs)
            self.assertLess((time.perf_counter() - t0) / 500, 0.002)                  # well under the cost of one environment step
        finally:
            env.close()


class LabForm(unittest.TestCase):
    def test_bootstrap_offers_the_optional_terms_at_zero(self):
        from lab import server as S
        info = S.bootstrap_info()
        self.assertEqual(info["reward_terms"], list(C.REWARD_TERMS))
        self.assertEqual(info["optional_reward_terms"], list(C.OPTIONAL_REWARD_TERMS))
        for o in C.BUILTIN_OBJECTIVES:                                  # the built-in presets leave every optional term at 0
            self.assertTrue(all(info["presets"][o][t] == 0.0 for t in C.OPTIONAL_REWARD_TERMS), o)
        self.assertEqual(info["presets"]["profile_survival"]["danger_margin"], 20.0)        # reward profiles carry their shaping terms
        self.assertEqual(set(info["objectives"]), set(C.OBJECTIVES))
        self.assertEqual(info["reward_overlaps"]["power_pellet"], "pellet")

    def test_only_changed_weights_reach_the_command(self):
        from lab import server as S
        base = {"objective": "speedrun", "timesteps": "2048", "seed": "1", "name": "", "advanced": {}, "extra_sets": "", "live": False}
        plain = S.build_run(dict(base, weights={t: "0" for t in C.OPTIONAL_REWARD_TERMS}))
        self.assertFalse(any(s.startswith("reward.") for s in plain.get("sets", [])), plain.get("errors"))
        custom = S.build_run(dict(base, weights={"ghost": "2.5", "pellet_progress": "0.5"}))
        self.assertIn("reward.presets.speedrun.ghost=2.5", custom["sets"], custom.get("errors"))
        self.assertIn("reward.presets.speedrun.pellet_progress=0.5", custom["sets"])
        self.assertNotEqual(custom["training_hash"], plain["training_hash"])
        bad = S.build_run(dict(base, weights={"fruit": "lots"}))
        self.assertTrue(bad["errors"])

    def test_saved_sets_load_back_into_the_form(self):
        from lab import server as S
        spec = S.spec_from_sets("speedrun", 2048, 1, ["reward.presets.speedrun.fruit=4.0"])
        self.assertEqual(spec["weights"]["fruit"], "4.0")
        self.assertEqual(spec["weights"]["ghost"], "0.0")

    def test_html_has_the_advanced_section(self):
        html = open(os.path.join(ROOT, "lab", "static", "experiments.html"), encoding="utf-8").read()
        for i in ('id="reward-advanced"', 'id="weights-advanced"', 'id="reward-overlaps"', "Advanced reward configuration"):
            self.assertIn(i, html)


if __name__ == "__main__":
    unittest.main()


SHAPING_ONLY = ['reward.objective="speedrun"', 'mask.mode="stationary"', "reward.presets.speedrun.pellet=0", "reward.presets.speedrun.level_clear=0",
                "reward.presets.speedrun.step=0", "reward.presets.speedrun.pellet_progress=1"]


@unittest.skipUnless(native(), "needs the native core (python pacman_gym/build.py)")
class PelletProgressSemantics(unittest.TestCase):
    """pellet_progress = gamma * Phi(s') - Phi(s) with the run's PPO gamma; Phi = 0 after game over; deaths and level changes are ordinary steps (the
    potential of the respawned Pac-Man or the refilled maze); a time-limit truncation is not a termination; reset starts from the new potential;
    a multi-step option's discounted reward is gamma^k Phi(s_k) - Phi(s_0)."""

    def shaping_env(self, *extra):
        from skillforge.envs import make_env, raw_observation
        cfg = C.load_config(None, SHAPING_ONLY + list(extra))
        return cfg, make_env(cfg, noop_max=0), raw_observation

    def test_whole_game_telescopes_with_the_ppo_discount(self):
        cfg, env, raw_obs = self.shaping_env()
        gamma = cfg["ppo"]["gamma"]
        try:
            env.reset()
            pe = env.unwrapped
            phi0 = phi = R.potential(raw_obs(env), False)
            disc, t, lives, levels, term = 0.0, 0, 0, 0, False
            while not term:
                _, r, term, trunc, info = env.step(int(pe.baseline_action()))
                phi_next = R.potential(raw_obs(env), term)
                self.assertAlmostEqual(r, gamma * phi_next - phi, places=9)     # reward = the shaping term alone (other weights 0)
                lives += info["reward_terms"]["life_loss"]
                levels += info["reward_terms"]["level_clear"]
                disc += gamma ** t * r
                phi, t = phi_next, t + 1
                self.assertFalse(trunc)
            self.assertEqual(phi, 0.0)                                          # game over: Phi = 0
            self.assertGreaterEqual(lives, 2)                                   # deaths before the last one were ordinary steps
            self.assertGreaterEqual(levels, 1)                                  # a level change was crossed
            self.assertAlmostEqual(disc, -phi0, places=6)                       # sum_t gamma^t F_t = gamma^T Phi(end) - Phi(start) = -Phi(start)
        finally:
            env.close()

    def test_a_different_ppo_gamma_is_used(self):
        cfg, env, raw_obs = self.shaping_env("ppo.gamma=0.9")
        try:
            env.reset()
            phi = R.potential(raw_obs(env), False)
            for _ in range(60):
                _, r, term, _, _ = env.step(int(env.unwrapped.baseline_action()))
                phi_next = R.potential(raw_obs(env), term)
                self.assertAlmostEqual(r, 0.9 * phi_next - phi, places=9)
                phi = phi_next
        finally:
            env.close()

    def test_truncation_is_not_termination_and_reset_restarts_the_potential(self):
        cfg, env, raw_obs = self.shaping_env("env.max_episode_steps=40")
        gamma = cfg["ppo"]["gamma"]
        try:
            for episode in range(3):
                env.reset()
                phi = R.potential(raw_obs(env), False)                         # the new episode's potential, not the last one's
                trunc = term = False
                while not (trunc or term):
                    _, r, term, trunc, _ = env.step(int(env.unwrapped.baseline_action()))
                    phi_next = R.potential(raw_obs(env), term)
                    self.assertAlmostEqual(r, gamma * phi_next - phi, places=9)
                    phi = phi_next
                self.assertTrue(trunc and not term, episode)
                self.assertNotEqual(phi, 0.0)                                   # truncated: the potential stays the state's (PPO bootstraps)
        finally:
            env.close()

    def test_multi_step_option_reward_is_the_smdp_shaping(self):
        import json
        import tempfile
        from skillforge.envs import make_env, raw_observation
        from skillforge.skills.diagnostic import build_diagnostic_library
        from tests.test_option_ppo import SKILLS
        with tempfile.TemporaryDirectory() as tmp:
            lib, manifest = build_diagnostic_library(os.path.join(tmp, "lib"), SKILLS)
            path = os.path.join(tmp, "manifest.json")
            json.dump(manifest, open(path, "w"))
            cfg = C.load_config(None, SHAPING_ONLY + [f"hybrid.manifest={json.dumps(path)}", f"hybrid.library={json.dumps(lib.root)}",
                                                      "hybrid.allow_non_production=true", "hybrid.max_option_steps=20", "env.max_episode_steps=300"])
            gamma = cfg["ppo"]["gamma"]
            env = make_env(cfg, noop_max=0)
            try:
                env.reset()
                phi = R.potential(raw_observation(env), False)
                long_options, term, trunc = 0, False, False
                while not (term or trunc):
                    m = env.action_masks()
                    a = 6 if m[6] else (5 if m[5] else int(np.nonzero(m[:5])[0][0]))
                    _, r, term, trunc, info = env.step(a)
                    k = info.get("option_steps", 1)
                    phi_next = R.potential(raw_observation(env), term)
                    self.assertAlmostEqual(info.get("option_discounted_reward", r), gamma ** k * phi_next - phi, places=6)
                    long_options += k > 1
                    phi = phi_next
                self.assertGreater(long_options, 0)
            finally:
                env.close()
