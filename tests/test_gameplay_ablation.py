"""Targeted tests for per-capability masking in HybridActions and 4-condition ablation in diagnostics.gameplay_eval."""
import json
import os
import tempfile
import unittest

import numpy as np

from diagnostics import gameplay_eval as ge
from skillforge import config as C
from skillforge.predictive.language import compose
from skillforge.predictive.library import PredictiveLibrary
from skillforge.skills.experimental import ExperimentalLibrary
from skillforge.skills.hybrid_env import find_hybrid
from skillforge.skills.library import snapshot_mixed
from tests.helpers import needs_native
from tests.test_capability import PROVENANCE, qualified_record

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Two distinct capabilities that are frequently available from the start of a game so tiny 1-episode tests select both cleanly.
CAP5_SRC = "def skill(state):\n    return state.legal_actions[0]\n"
CAP6_SRC = compose(
    "HORIZON = 4\n"
    'CONTINUATION = "controller"\n'
    "def score(state, outcome):\n"
    "    return outcome.pellets_eaten - (100 if outcome.life_lost else 0)\n"
)


class ConditionPlanningTests(unittest.TestCase):
    def _two_cap_cfg(self, d):
        exp_lib = ExperimentalLibrary(os.path.join(d, "exp_lib"))
        exp_lib.register_experimental(CAP5_SRC, "safe_pellets", "cap 5", {"name": "pellets"}, qualified_record(CAP5_SRC), PROVENANCE)
        exp_m = exp_lib.snapshot()
        exp_m_path = os.path.join(exp_lib.root, "manifests", f"experimental_{exp_m['manifest_hash']}.json")

        pred_lib = PredictiveLibrary(os.path.join(d, "pred_lib"))
        pred_lib.register_reference("safe_looping", "cap 6", CAP6_SRC, {"source": "test"})

        mixed_path = os.path.join(d, "mixed", "mixed_manifest.json")
        snapshot_mixed([(exp_lib.root, "exp_001@v1"), (pred_lib.root, "pred_001@v1")], out=mixed_path)

        cfg1 = C.load_config(
            None,
            [
                'mask.mode="stationary"',
                'reward.objective="speedrun"',
                "env.max_episode_steps=25",
                "policy.net_arch=[32, 32]",
                f"hybrid.manifest={json.dumps(exp_m_path)}",
                f"hybrid.library={json.dumps(exp_lib.root)}",
                "hybrid.allow_non_production=true",
                "hybrid.allow_experimental=true",
            ],
        )
        cfg2 = C.load_config(
            None,
            [
                'mask.mode="stationary"',
                'reward.objective="speedrun"',
                "env.max_episode_steps=25",
                "policy.net_arch=[32, 32]",
                f"hybrid.manifest={json.dumps(mixed_path)}",
                f"hybrid.library={json.dumps(os.path.dirname(mixed_path))}",
                "hybrid.allow_non_production=true",
                "hybrid.allow_experimental=true",
            ],
        )
        return cfg1, cfg2

    def test_ablation_conditions_preserve_defaults_and_expand_for_two_caps(self):
        std_cfg = C.load_config(None, ['mask.mode="stationary"', 'reward.objective="speedrun"'])
        self.assertEqual(ge.ablation_conditions(std_cfg, ablate_capabilities=False), [("available", False, set())])
        self.assertEqual(ge.ablation_conditions(std_cfg, ablate_capabilities=True), [("available", False, set())])

        with tempfile.TemporaryDirectory() as d:
            cfg1, cfg2 = self._two_cap_cfg(d)
            # 1-cap hybrid: always just available and removed
            self.assertEqual(ge.ablation_conditions(cfg1, ablate_capabilities=False), [("available", False, set()), ("removed", True, {5})])
            self.assertEqual(ge.ablation_conditions(cfg1, ablate_capabilities=True), [("available", False, set()), ("removed", True, {5})])

            # 2-cap hybrid without flag: preserves exact existing ['available', 'removed']
            self.assertEqual(ge.ablation_conditions(cfg2, ablate_capabilities=False), [("available", False, set()), ("removed", True, {5, 6})])

            # 2-cap hybrid with --ablate-capabilities: 4 matched conditions
            conds = ge.ablation_conditions(cfg2, ablate_capabilities=True)
            self.assertEqual(
                conds,
                [
                    ("available", False, set()),
                    ("only_5_safe_pellets", False, {6}),
                    ("only_6_safe_looping", False, {5}),
                    ("removed", True, {5, 6}),
                ],
            )

    def test_real_combined_run_config_resolves_four_conditions_without_running(self):
        cfg_path = os.path.join(ROOT, "runs", "bcft_exp001_safe_looping_h60_600k_200k_s1", "config.json")
        if not os.path.isfile(cfg_path):
            self.skipTest("combined 7-action run not present")
        with open(cfg_path, encoding="utf-8") as f:
            cfg = json.load(f)
        conds = ge.ablation_conditions(cfg, ablate_capabilities=True)
        self.assertEqual(
            conds,
            [
                ("available", False, set()),
                ("only_5_ra_safe_pellet_0_s1", False, {6}),
                ("only_6_safe_looping_h60", False, {5}),
                ("removed", True, {5, 6}),
            ],
        )


@needs_native
class HybridAblationExecutionTests(unittest.TestCase):
    def _make_mixed_cfg(self, d):
        exp_lib = ExperimentalLibrary(os.path.join(d, "exp_lib"))
        exp_lib.register_experimental(CAP5_SRC, "safe_pellets", "cap 5", {"name": "pellets"}, qualified_record(CAP5_SRC), PROVENANCE)
        pred_lib = PredictiveLibrary(os.path.join(d, "pred_lib"))
        pred_lib.register_reference("safe_looping", "cap 6", CAP6_SRC, {"source": "test"})
        mixed_path = os.path.join(d, "mixed", "mixed_manifest.json")
        snapshot_mixed([(exp_lib.root, "exp_001@v1"), (pred_lib.root, "pred_001@v1")], out=mixed_path)
        return C.load_config(
            None,
            [
                'mask.mode="stationary"',
                'reward.objective="speedrun"',
                "env.max_episode_steps=20",
                "policy.net_arch=[32, 32]",
                f"hybrid.manifest={json.dumps(mixed_path)}",
                f"hybrid.library={json.dumps(os.path.dirname(mixed_path))}",
                "hybrid.allow_non_production=true",
                "hybrid.allow_experimental=true",
            ],
        )

    def test_disabled_actions_masks_individually_while_keeping_seven_action_space(self):
        from skillforge.envs import make_env
        with tempfile.TemporaryDirectory() as d:
            cfg = self._make_mixed_cfg(d)
            env = make_env(cfg, noop_max=0)
            try:
                self.assertEqual(env.action_space.n, 7)
                env.reset(seed=1)
                h = find_hybrid(env)
                base = env.action_masks().copy()
                self.assertEqual(len(base), 7)
                self.assertTrue(base[5] and base[6])

                # only action 5 enabled (action 6 disabled)
                h.disabled_actions = {6}
                m_only5 = env.action_masks()
                self.assertEqual(len(m_only5), 7)
                self.assertTrue(m_only5[5])
                self.assertFalse(m_only5[6])
                self.assertTrue(np.array_equal(m_only5[:5], base[:5]))

                # only action 6 enabled (action 5 disabled)
                h.disabled_actions = {5}
                m_only6 = env.action_masks()
                self.assertFalse(m_only6[5])
                self.assertTrue(m_only6[6])
                self.assertTrue(np.array_equal(m_only6[:5], base[:5]))

                # primitive indices in disabled_actions are ignored (never mask primitives)
                h.disabled_actions = {0, 1, 5}
                self.assertTrue(np.array_equal(env.action_masks()[:5], base[:5]))

                # removed=True masks all capabilities
                h.disabled_actions = set()
                h.removed = True
                m_none = env.action_masks()
                self.assertFalse(m_none[5] or m_none[6])
                self.assertTrue(np.array_equal(m_none[:5], base[:5]))
            finally:
                env.close()

    def test_four_condition_matched_evaluation_reports_per_capability_usage(self):
        import torch
        from sb3_contrib import MaskablePPO
        from skillforge.envs import make_vec_env
        from skillforge.evaluate import policy_act

        with tempfile.TemporaryDirectory() as d:
            cfg = self._make_mixed_cfg(d)
            venv = make_vec_env(cfg, 1, noop_max=0)
            try:
                model = MaskablePPO("MultiInputPolicy", venv, seed=1, device="cpu", policy_kwargs=dict(net_arch=[32, 32]))
                # Bias action 5 and 6 strongly above primitives so det picks 5 (or 6 when 5 is masked) and sto picks both 5 and 6 when both are enabled
                with torch.no_grad():
                    model.policy.action_net.weight.zero_()
                    model.policy.action_net.bias[:] = torch.tensor([-5.0, -5.0, -5.0, -5.0, -5.0, 4.0, 3.8])
            finally:
                venv.close()

            caps = ge.capability_info(cfg)
            conds = ge.ablation_conditions(cfg, ablate_capabilities=True)
            self.assertEqual(len(conds), 4)

            act = lambda v, det: policy_act(model, cfg, v, det)
            results = {
                mode: ge.evaluate_policy(mode, cfg, act, games=1, seeds=[10000], curriculum=False, removed=rem, disabled_actions=dis, capabilities=caps)
                for mode, rem, dis in conds
            }

            # Every condition ran both det@10000 and sto@10000 with full gameplay fields
            for mode, r in results.items():
                for suite_key in ("det@10000", "sto@10000"):
                    s = r["fresh"][suite_key]
                    for field in ("max_level_reached", "mean_levels_cleared", "completion_by_level", "first_death_steps", "pellets_mean", "score", "steps", "capability"):
                        self.assertIn(field, s, (mode, suite_key, field))
                    self.assertIn("per_capability", s["capability"])
                    self.assertEqual(set(s["capability"]["per_capability"]), {"5", "6"})

            # 1) both available (sto@10000 selects both 5 and 6)
            both_sto = results["available"]["fresh"]["sto@10000"]["capability"]
            self.assertTrue(both_sto["per_capability"]["5"]["enabled"])
            self.assertTrue(both_sto["per_capability"]["6"]["enabled"])
            self.assertGreater(both_sto["per_capability"]["5"]["selections"], 0)
            self.assertGreater(both_sto["per_capability"]["6"]["selections"], 0)
            self.assertEqual(both_sto["per_capability"]["5"]["name"], "safe_pellets")
            self.assertEqual(both_sto["per_capability"]["6"]["name"], "safe_looping")

            # 2) safe pellets only (5 enabled, 6 disabled)
            only5 = results["only_5_safe_pellets"]["fresh"]["det@10000"]["capability"]
            self.assertTrue(only5["per_capability"]["5"]["enabled"])
            self.assertFalse(only5["per_capability"]["6"]["enabled"])
            self.assertGreater(only5["per_capability"]["5"]["selections"], 0)
            self.assertEqual(only5["per_capability"]["6"]["selections"], 0)
            self.assertEqual(only5["per_capability"]["6"]["available_share"], 0.0)
            self.assertIsNone(only5["per_capability"]["6"]["chosen_when_available"])
            self.assertEqual(only5["disabled_actions"], [6])

            # 3) safe looping only (6 enabled, 5 disabled)
            only6 = results["only_6_safe_looping"]["fresh"]["det@10000"]["capability"]
            self.assertFalse(only6["per_capability"]["5"]["enabled"])
            self.assertTrue(only6["per_capability"]["6"]["enabled"])
            self.assertEqual(only6["per_capability"]["5"]["selections"], 0)
            self.assertEqual(only6["per_capability"]["5"]["available_share"], 0.0)
            self.assertGreater(only6["per_capability"]["6"]["selections"], 0)
            self.assertEqual(only6["disabled_actions"], [5])

            # 4) neither available (5 and 6 both disabled)
            none_cap = results["removed"]["fresh"]["det@10000"]["capability"]
            self.assertFalse(none_cap["per_capability"]["5"]["enabled"])
            self.assertFalse(none_cap["per_capability"]["6"]["enabled"])
            self.assertEqual(none_cap["selection_rate"], 0.0)
            self.assertEqual(none_cap["enabled_available_share"], 0.0)
            self.assertEqual(none_cap["per_capability"]["5"]["selections"], 0)
            self.assertEqual(none_cap["per_capability"]["6"]["selections"], 0)
            self.assertEqual(none_cap["disabled_actions"], [5, 6])

    def test_backward_compatible_play_and_summarize_for_standard_env(self):
        from skillforge.envs import make_vec_env
        cfg = C.load_config(None, ['mask.mode="stationary"', 'reward.objective="speedrun"', "env.max_episode_steps=15"])
        venv = make_vec_env(cfg, 1, noop_max=0)
        try:
            games = ge.play(venv, lambda obs: np.array([venv.envs[0].unwrapped.baseline_action()]), 1, 10000)
            s = ge.summarize(games)
            self.assertIsNone(s["capability"])
            self.assertEqual(s["games"], 1)
        finally:
            venv.close()


if __name__ == "__main__":
    unittest.main()
