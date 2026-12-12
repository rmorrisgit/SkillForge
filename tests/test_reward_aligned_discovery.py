"""evaluation.ppo_relative.tail = reward_aligned_v2 with an evaluation reward: defaults leave every hash unchanged, the configuration is validated, the
custom-reward runner scores branches with the overridden weights while the policy and the trained-reward record are unchanged, and KP5 describes it."""
import os
import unittest

from skillforge.discovery import config as dcfg
from skillforge.discovery import knowledge as kn

NAV = "configs/discovery_predictive_option_nav.toml"
RA_SETS = ['evaluation.ppo_relative.tail="reward_aligned_v2"', "evaluation.ppo_relative.evaluation_reward={life_loss=-10.0, pellet_progress=0.2}",
           'discovery.knowledge="KP5"', 'discovery.tie_policy="abstain"']


class Config(unittest.TestCase):
    def test_defaults_keep_hashes(self):
        for path in (NAV, "configs/discovery_predictive_ppo_option.toml", "configs/discovery_ppo_speedrun.toml"):
            cfg = dcfg.load(path, [])
            explicit = dcfg.load(path, ['evaluation.ppo_relative.tail="ppo_relative"', "evaluation.ppo_relative.evaluation_reward={}"])
            self.assertEqual(dcfg.config_hash(cfg), dcfg.config_hash(explicit), path)
            self.assertEqual(dcfg.protocol_hash(cfg, "4"), dcfg.protocol_hash(explicit, "4"), path)

    def test_reward_aligned_changes_the_protocol_hash_and_is_validated(self):
        base, ra = dcfg.load(NAV, []), dcfg.load(NAV, RA_SETS)
        self.assertNotEqual(dcfg.protocol_hash(base, "4"), dcfg.protocol_hash(ra, "4"))
        self.assertEqual(kn.protocol_key(ra), "predictive_reward_aligned")
        for bad in (['evaluation.ppo_relative.tail="other"'], ["evaluation.ppo_relative.evaluation_reward={life_loss=-10.0}"],
                    RA_SETS[:1] + ["evaluation.ppo_relative.evaluation_reward={lives=-10.0}"], RA_SETS[:2] + ["evaluation.ppo_relative.screen_only=false"]):
            with self.assertRaises(dcfg.DiscoveryConfigError, msg=bad):
                dcfg.load(NAV, bad)

    def test_kp5_prompt_describes_the_evaluation_reward(self):
        kb = kn.load(dcfg.load(NAV, RA_SETS))
        text = "\n".join(s.text for s in kb.sections("programmer"))
        self.assertIn("evaluation.md#protocol:predictive_reward_aligned", [s.id for s in kb.sections("programmer")])
        self.assertIn("EVALUATION REWARD", text)
        self.assertIn("tie policy: abstain", text)


@unittest.skipUnless(os.path.exists("runs/speedrun_1M_maskstationary_seed2/model.zip"), "needs the pinned reference model (research workspace)")
class Runner(unittest.TestCase):
    def test_branches_are_scored_with_the_evaluation_reward(self):
        from skillforge.discovery import reward_aligned as RA
        cfg = dcfg.load(NAV, RA_SETS)
        p = cfg["evaluation"]["ppo_relative"]
        spec = dict(p, horizon=60, pellet_accounting="reward_wrapper", stride=15, max_games=2)
        plain = RA.custom_reward_runner(p["references"][0], spec, {})
        custom = RA.custom_reward_runner(p["references"][0], spec, p["evaluation_reward"])
        try:
            self.assertEqual(custom.trained_reward, plain.trained_reward)                        # what the model was trained on
            self.assertEqual(custom.evaluation_reward["weights"]["life_loss"], -10.0)
            self.assertEqual(custom.evaluation_reward["weights"]["pellet_progress"], 0.2)
            self.assertNotIn("pellet_progress", plain.evaluation_reward["weights"])
            pts_a, pts_b = plain.collect_points(9071, 8), custom.collect_points(9071, 8)
            self.assertEqual([p_["policy_action"] for p_ in pts_a], [p_["policy_action"] for p_ in pts_b])   # same policy, same games
            a, b = plain.play(pts_a[4], stop_at_death=False), custom.play(pts_b[4], stop_at_death=False)
            self.assertEqual((a["pellets_eaten"], a["lives_lost"], a["steps"]), (b["pellets_eaten"], b["lives_lost"], b["steps"]))
            self.assertNotEqual(a["reward"], b["reward"])                                        # only the scoring differs
        finally:
            plain.close()
            custom.close()


if __name__ == "__main__":
    unittest.main()
