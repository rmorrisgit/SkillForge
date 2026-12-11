"""Stage 2 reliability fixes (docs/research/STAGE2_STAGE3_OVERNIGHT.md): the nav-v1 PPO-tail metric alias (tail-alias-v1) and the degeneracy repair trigger
(degeneracy-repair-v1). Both are additive; defaults leave earlier runs unchanged."""
import unittest

from skillforge.discovery import config as dcfg
from skillforge.discovery import sampling
from skillforge.discovery import ppo_relative
from skillforge.predictive.evaluator import PredictiveEvaluator


class TailAlias(unittest.TestCase):
    def test_nav_metric_is_aliased_only_under_reward_outcome(self):
        obj = {"name": "endgame_cleanup", "situation": "endgame", "metric": "endgame_pellet_gain"}
        rep = {"protocol": {}}
        out = PredictiveEvaluator._tail_objective(obj, {"outcome": "reward"}, rep)
        self.assertEqual((out["metric"], out["situation"]), ("pellet_distance_gain", "endgame"))
        self.assertEqual(obj["metric"], "endgame_pellet_gain")                              # the caller's objective is not modified
        self.assertEqual(rep["protocol"]["ppo_tail_metric_alias"]["metric"], "endgame_pellet_gain")
        self.assertIs(PredictiveEvaluator._tail_objective(obj, {"outcome": "objective"}, {}), obj)
        one_step = {"situation": "any", "metric": "pellet_distance_gain"}
        self.assertIs(PredictiveEvaluator._tail_objective(one_step, {"outcome": "reward"}, {}), one_step)

    def test_progress_key_is_pellets_for_every_metric_under_reward(self):
        self.assertEqual(ppo_relative.progress_key({"outcome": "reward"}, {"metric": "pellet_distance_gain"}), "pellets_eaten")
        self.assertIn("pellet_distance_gain", ppo_relative.PROGRESS)


class DegeneracyTrigger(unittest.TestCase):
    class Ev:
        p = {"min_distinct_actions": 2, "max_action_share": 0.9}

    def test_rule_matches_the_evaluator(self):
        self.assertTrue(sampling._degenerate({"action_hist": [96, 4, 0, 0, 0]}, self.Ev()))
        self.assertTrue(sampling._degenerate({"action_hist": [10, 0, 0, 0, 0]}, self.Ev()))
        self.assertFalse(sampling._degenerate({"action_hist": [50, 30, 20, 0, 0]}, self.Ev()))

    def test_no_rule_or_no_counts_never_triggers(self):
        class Reactive:
            p = None
        self.assertFalse(sampling._degenerate({"action_hist": [10, 0, 0, 0, 0]}, Reactive()))
        self.assertFalse(sampling._degenerate({}, self.Ev()))

    def test_default_is_off(self):
        cfg = dcfg.load("configs/discovery.toml", [])
        self.assertFalse(cfg["discovery"]["degeneracy_repair"])


if __name__ == "__main__":
    unittest.main()
