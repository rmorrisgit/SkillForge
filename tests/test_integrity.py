"""Evaluation-integrity regressions: pellet accounting across a level clear, seed-dependent starts, and the outside-the-situation deployment check."""
import copy
import os
import unittest

import numpy as np

from skillforge import config as C
from skillforge.discovery import config as dcfg
from skillforge.discovery import ppo_relative as ppo_mod
from skillforge.discovery import selective as sel
from skillforge.discovery.reference import ReferenceRunner
from skillforge.discovery.scenarios import state_key
from skillforge.envs import make_env, raw_observation
from skillforge.skills.runtime import compile_skill
from tests.helpers import needs_native
from tests.test_ppo_relative import REFS, needs_refs

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def setUpModule():                        # REFS is filled by test_ppo_relative's setUpModule only when that module runs; fill it here too
    from tests import reference_fixtures as RF
    REFS[:] = RF.references()


@needs_native
class PelletAccountingTests(unittest.TestCase):
    def test_level_clear_loses_one_pellet_in_the_legacy_count_and_none_in_the_wrapper_count(self):
        env = make_env(C.load_config(None, []), noop_max=0)
        pe = env.unwrapped
        obs, info = env.reset()
        raw = raw_observation(env)
        legacy, wrapper = sel.PelletCounter("legacy", raw, info), sel.PelletCounter("reward_wrapper", raw, info)
        reward = 0
        for _ in range(3000):
            obs, r, term, trunc, info = env.step(int(pe.baseline_action()))
            raw = raw_observation(env)
            legacy.update(raw, info)
            wrapper.update(raw, info)
            reward += info["reward_terms"]["pellet"]
            if term or trunc or info["level"] >= 1:
                break
        env.close()
        self.assertEqual(info["level"], 1, "the controller should clear the first level")
        self.assertEqual(wrapper.eaten, reward)                      # identical to what the PPO reward wrapper pays for
        self.assertEqual(wrapper.eaten, 244)
        self.assertEqual(legacy.eaten, 243)                          # the pellet eaten in the step that refills the maze is lost

    def test_modes_agree_while_no_level_is_cleared(self):
        env = make_env(C.load_config(None, []), noop_max=0)
        pe = env.unwrapped
        obs, info = env.reset()
        raw = raw_observation(env)
        a, b = sel.PelletCounter("legacy", raw, info), sel.PelletCounter("reward_wrapper", raw, info)
        for _ in range(200):
            obs, _, _, _, info = env.step(int(pe.baseline_action()))
            raw = raw_observation(env)
            a.update(raw, info)
            b.update(raw, info)
        env.close()
        self.assertGreater(a.eaten, 0)
        self.assertEqual(a.eaten, b.eaten)


@needs_native
@needs_refs
class PoolIndependenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cfg = dcfg.load(os.path.join(ROOT, "configs", "discovery_ppo_speedrun.toml"))
        cls.p = copy.deepcopy(cfg["evaluation"]["ppo_relative"])
        cls.p.update(max_games=200, pool_states=60)
        cls.ref = dict(REFS[0])
        cls.ref.pop("sha256", None)

    def runner(self, **over):
        p = dict(self.p, **over)
        return ReferenceRunner(self.ref, p, 20000, "stationary"), p

    def games(self, runner, seed):
        pts = runner.collect_points(seed, 60)
        return {bytes(q["prefix"][:40].tobytes()) for q in pts}, {state_key(q["raw"]) for q in pts}

    def test_different_seeds_replay_the_same_game_when_they_draw_the_same_noop_count(self):
        first = lambda s: int(np.random.default_rng(s).integers(0, self.p["noop_max"] + 1))
        other = next(s for s in range(9031, 9200) if first(s) == first(9021))          # a different seed with the same first no-op count
        r, _ = self.runner()
        try:
            g1, k1 = self.games(r, 9021)
            g2, k2 = self.games(r, other)
        finally:
            r.close()
        self.assertNotEqual(other, 9021)
        self.assertGreater(len(k1 & k2), 0.5 * min(len(k1), len(k2)))                 # a deterministic policy with only no-op variation replays the same game

    def test_random_start_option_decorrelates_pools_and_default_is_unchanged(self):
        r0, _ = self.runner()
        r1, _ = self.runner(start_random_steps=20)
        try:
            _, k0a = self.games(r0, 9021)
            _, k0b = self.games(r0, 9021)
            _, k1a = self.games(r1, 9021)
            _, k1b = self.games(r1, 9031)
        finally:
            r0.close()
            r1.close()
        self.assertEqual(k0a, k0b)                                                     # deterministic and independent of the new option when it is 0
        self.assertLess(len(k1a & k1b), 0.15 * min(len(k1a), len(k1b)))


@needs_native
@needs_refs
class OutsideSituationTests(unittest.TestCase):
    ALWAYS_UP = "def skill(state):\n    return UP\n"
    OBJ = {"name": "o", "description": "d", "weakness": "w", "situation": "danger_near", "metric": "danger_distance_gain", "min_effect": 0.5, "min_coverage": 0.1,
           "rationale": "r", "adjustments": []}

    @classmethod
    def setUpClass(cls):
        cfg = dcfg.load(os.path.join(ROOT, "configs", "discovery_ppo_speedrun.toml"))
        cls.p = copy.deepcopy(cfg["evaluation"]["ppo_relative"])
        cls.p.update(pool_states=80, max_branches=10, commits=[20], outside_branches=6)
        ref = dict(REFS[0])
        ref.pop("sha256", None)
        cls.runner = ReferenceRunner(ref, cls.p, 20000, "stationary")
        cls.points = cls.runner.collect_points(9021, 80)

    @classmethod
    def tearDownClass(cls):
        cls.runner.close()

    def test_availability_outside_the_situation_is_always_reported(self):
        p = dict(self.p, outside_branches=0)
        summary, _ = ppo_mod.evaluate_pool(compile_skill(self.ALWAYS_UP), self.OBJ, self.runner, self.points, {}, {}, p, "stationary")
        out = summary["outside"]
        self.assertGreater(out["states"], 0)
        self.assertGreater(out["usable"], 0)                                           # a skill that never checks the situation is usable outside it
        self.assertNotIn("summary", out)

    def test_outside_branches_are_summarised_and_can_gate_acceptance(self):
        summary, _ = ppo_mod.evaluate_pool(compile_skill(self.ALWAYS_UP), self.OBJ, self.runner, self.points, {}, {}, self.p, "stationary")
        self.assertLessEqual(summary["outside"]["summary"]["branched"], 6)
        p2 = dict(self.p, outside_min_net_benefit_lb=-0.0)
        acc = dcfg.load(os.path.join(ROOT, "configs", "discovery_ppo_speedrun.toml"))["acceptance"]
        names = [r["name"] for r in ppo_mod.requirements([("speedrun_ppo", summary)], p2, acc, "dev_pcf:")]
        self.assertIn("dev_pcf:no_harm_outside_situation", names)
        names_off = [r["name"] for r in ppo_mod.requirements([("speedrun_ppo", summary)], self.p, acc, "dev_pcf:")]
        self.assertNotIn("dev_pcf:no_harm_outside_situation", names_off)


if __name__ == "__main__":
    unittest.main()
