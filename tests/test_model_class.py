import os, sys, unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from lab.model_class import classify  # noqa: E402


class Classify(unittest.TestCase):
    def test_standard(self):
        c = classify({"hybrid": {"manifest": ""}, "mask": {"mode": "none"}}, {"algorithm": "PPO"})
        self.assertEqual((c["policy"], c["execution"], c["max_option_steps"], c["label"]), ("standard", "none", None, "Standard PPO"))
        self.assertIsNone(c["capability_set"])

    def test_single_step_from_config(self):
        c = classify({"hybrid": {"manifest": "m.json", "max_option_steps": 1}}, {"algorithm": "MaskablePPO", "hybrid": {"manifest_hash": "ab"}})
        self.assertEqual((c["policy"], c["execution"], c["max_option_steps"]), ("hybrid", "single_step", 1))
        self.assertEqual(c["label"], "Single-step Hybrid PPO")
        self.assertEqual(c["capability_set"]["manifest_hash"], "ab")

    def test_multi_step_from_config_and_from_meta(self):
        a = classify({"hybrid": {"manifest": "m.json", "max_option_steps": 8}}, None)
        b = classify({}, {"algorithm": "PPO", "hybrid": {"manifest_hash": "ab", "options": {"max_option_steps": 8}, "steps_per_selection": "variable"}})
        for c in (a, b):
            self.assertEqual((c["execution"], c["max_option_steps"], c["label"]), ("multi_step", 8, "Multi-step Hybrid PPO"))

    def test_availability_only_is_skill_aware_alias(self):
        self.assertEqual(classify({"hybrid": {"manifest": "m.json", "availability_only": True}}, None)["variant"], "skill_aware")

    def test_availability_only_is_skill_aware(self):
        c = classify({"hybrid": {"manifest": "m.json", "availability_only": True}}, {"algorithm": "PPO"})
        self.assertEqual((c["policy"], c["execution"], c["skills_observed"], c["label"]), ("skill_aware", "none", True, "Skill-aware PPO"))
        self.assertIsNotNone(c["capability_set"])

    def test_other_algorithm_is_not_called_ppo(self):
        c = classify({}, {"algorithm": "SAC"})
        self.assertEqual((c["label"], c["algorithm"]["family"]), ("Standard SAC", "SAC"))

    def test_nothing_known(self):
        c = classify(None, None)
        self.assertEqual((c["policy"], c["label"]), ("standard", "Standard"))


if __name__ == "__main__":
    unittest.main()
