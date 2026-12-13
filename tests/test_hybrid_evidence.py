"""Single-step hybrid PPO references in the failure-driven evidence pipeline (opt-in `hybrid = true` on a reference). Uses the real checkpoint
runs/bcft_exp001_combined_600k_s1 (skipped when it is absent): its 5+N action mask, executed-versus-selected actions, replay and snapshot restore,
capabilities kept alive in counterfactual branches, manifest identity, and the per-level tables. Primitive references are covered by test_integrity/test_ppo_relative."""
import copy
import json
import os
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN = "runs/bcft_exp001_combined_600k_s1"
CKPT = os.path.join(ROOT, RUN, "checkpoints", "model_600000_steps.zip")
SPEC = {"name": "hybrid_600k", "run": RUN, "checkpoint": 600000, "hybrid": True}


@unittest.skipUnless(os.path.exists(CKPT), "hybrid checkpoint not present")
class HybridReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from skillforge.discovery import config as dcfg
        from skillforge.discovery import reference as R
        cls.cwd = os.getcwd()
        os.chdir(ROOT)                                    # the run config names its manifest relative to the repository
        cls.R = R
        sets = ["evaluation.ppo_relative.pool_states=30", "evaluation.ppo_relative.max_games=1", "evaluation.ppo_relative.stride=25",
                "evaluation.ppo_relative.horizon=40", "evaluation.ppo_relative.checkpoints=[20, 40]", "evaluation.ppo_relative.max_steps_per_game=400"]
        cls.spec = dcfg.load("configs/discovery_evidence_hybrid_600k.toml", sets)["evaluation"]["ppo_relative"]
        cls.runner = R.ReferenceRunner(SPEC, cls.spec)

    @classmethod
    def tearDownClass(cls):
        cls.runner.close()
        os.chdir(cls.cwd)

    def test_extended_mask_and_action_space(self):
        r = self.runner
        self.assertEqual(r.model.action_space.n, 6)
        obs, _ = r.env.reset()
        mask = r.hybrid.action_masks()
        self.assertEqual(mask.shape, (6,))
        a = r.act(obs, None)
        self.assertTrue(mask[a])

    def test_identity_records_checkpoint_hash_and_manifest(self):
        p = self.runner.prov
        with open(os.path.join(ROOT, RUN, "meta.json"), encoding="utf-8") as f:
            recorded = json.load(f)["hybrid"]["manifest_hash"]
        self.assertEqual(len(p["model_sha256"]), 64)
        self.assertEqual(p["hybrid"]["manifest_hash"], recorded)
        self.assertEqual(p["hybrid"]["steps_per_selection"], 1)
        self.assertIn("exp_001@v1", p["hybrid"]["action_map"])

    def test_hybrid_is_opt_in_and_single_step_only(self):
        R = self.R
        with self.assertRaisesRegex(R.ReferenceError, "hybrid = true"):
            R.provenance({"name": "x", "run": RUN, "checkpoint": 600000})
        cfg = copy.deepcopy(R.run_config(os.path.join(ROOT, RUN)))
        cfg["hybrid"]["max_option_steps"] = 3
        with self.assertRaisesRegex(R.ReferenceError, "single-step"):
            R.hybrid_identity(os.path.join(ROOT, RUN), cfg)

    def test_trace_holds_executed_primitives_and_selection_indices(self):
        r = self.runner
        g = r.play_game(lambda obs, raw, pe: r.act(obs, raw), np.random.default_rng(3), max_steps=150)
        self.assertEqual(len(g["selected"]), len(g["trace"]))
        executed = [row[6] for row in g["trace"]]
        self.assertTrue(all(0 <= a <= 4 for a in executed))
        self.assertTrue(all(0 <= s <= 5 for s in g["selected"]))
        self.assertTrue(all(e == s for e, s in zip(executed, g["selected"]) if s < 5))     # a primitive selection executes itself

    def test_starting_noops_use_noopstart_with_the_sampled_count(self):
        """Regression: starting no-ops used to be stepped through HybridActions, which rejects a masked no-op. They now run in NoopStart, exactly the drawn count."""
        r = self.runner
        for seed in range(6):
            want = int(np.random.default_rng(seed).integers(0, self.spec["noop_max"] + 1))
            g = r.play_game(lambda obs, raw, pe: r.act(obs, raw), np.random.default_rng(seed), max_steps=3)
            self.assertEqual(g["noop_start"], want)
            self.assertEqual(r._noop_start.noops, want)
            self.assertIsNone(r._noop_start.next_noops)                                        # one-shot
        self.assertGreater(max(int(np.random.default_rng(s).integers(0, self.spec["noop_max"] + 1)) for s in range(6)), 0)   # some start had no-ops

    def test_matched_starts_between_policies(self):
        r = self.runner
        first = lambda policy: r.play_game(policy, np.random.default_rng(7), max_steps=1)
        a = first(lambda obs, raw, pe: r.act(obs, raw))
        b = first(lambda obs, raw, pe: pe.baseline_action())
        self.assertEqual(a["noop_start"], b["noop_start"])
        self.assertEqual(a["trace"][0][:5], b["trace"][0][:5])                                 # identical first state (lives, level, score, pacman, ghosts)

    def test_points_store_noops_outside_the_prefix(self):
        r = self.runner
        rng = np.random.default_rng(11)
        want = int(rng.integers(0, self.spec["noop_max"] + 1))
        pts = r.collect_points(11, 3)
        self.assertTrue(all(p["noop_start"] == want for p in pts if p["episode"] == 0))
        _, _, same = r.replay(pts[0])
        self.assertTrue(same)
        self.assertEqual(r._noop_start.noops, want)

    def test_points_replay_and_snapshot_restore_validate(self):
        r = self.runner
        pts = r.collect_points(11, 6, capture_snapshots=True)
        again = r.collect_points(11, 6)
        self.assertGreaterEqual(len(pts), 3)
        for p, q in zip(pts, again):                                                          # deterministic
            self.assertTrue(np.array_equal(p["prefix"], q["prefix"]) and p["policy_selected"] == q["policy_selected"])
        for p in pts:
            self.assertTrue(0 <= p["policy_action"] <= 4 and 0 <= p["policy_selected"] <= 5)
            self.assertEqual(p["policy_capability"], p["policy_selected"] >= 5)
            self.assertEqual(p["hybrid_mask"].shape, (6,))
            self.assertIn("level", p)
        try:
            for mode in (False, True):
                r.use_snapshot_restore(mode)
                for p in pts:
                    _, _, same = r.replay(p)
                    self.assertTrue(same, f"restore_mode={r.restore_mode} point {p['index']}")      # state AND capability availability identical
        finally:
            r.use_snapshot_restore(False)

    def test_capabilities_survive_counterfactual_branches(self):
        r = self.runner
        p = r.collect_points(11, 4)[1]
        for kw in ({}, {"mode": "controller", "commit": 5}, {"mode": "random_legal", "commit": 5}):
            out = r.play(p, **kw)
            self.assertTrue(out["replay_ok"])
            self.assertGreater(out.get("policy_steps", 0), 0)                                # the policy kept acting with the extended mask afterwards
            self.assertEqual(r.hybrid.action_masks().shape, (6,))


class NoopStartTests(unittest.TestCase):
    def test_forced_count_is_exact_one_shot_and_draws_nothing(self):
        from skillforge import config as C
        from skillforge.envs import NoopStart, make_env
        env = make_env(C.load_config(None, []), noop_max=30)
        w = env
        while not isinstance(w, NoopStart):
            w = w.env
        env.reset(seed=5)
        state = w.np_random.bit_generator.state
        w.next_noops = 4
        _, info = env.reset()
        self.assertEqual((info["noop_start"], w.noops, w.next_noops), (4, 4, None))
        self.assertEqual(w.np_random.bit_generator.state, state)                              # the seeded draw sequence is untouched
        env.reset(seed=5)
        a = w.noops
        env.reset(seed=5)
        self.assertEqual(w.noops, a)                                                           # default behaviour: the seeded draw, as before
        env.close()

    def test_primitive_reference_start_still_steps_noops_into_the_prefix(self):
        from skillforge import config as C
        from skillforge.discovery.reference import ReferenceRunner
        from skillforge.discovery.scenarios import state_key
        from skillforge.envs import make_env, raw_observation
        r = object.__new__(ReferenceRunner)
        r.hybrid, r.env = None, make_env(C.load_config(None, ['mask.mode="stationary"']), noop_max=0)
        actions = []
        r._start(5, actions)
        self.assertEqual(actions, [0] * 5)
        k1 = state_key(raw_observation(r.env))
        r.env.reset()
        for _ in range(5):
            r.env.step(0)
        self.assertEqual(state_key(raw_observation(r.env)), k1)
        r.env.close()


class LevelTableTests(unittest.TestCase):
    def test_level_profile_separates_levels_and_capability_selection(self):
        from skillforge.discovery import weakness as W
        ghosts = ((0, 0, 0, 0),) * 4
        row = lambda lives, level, a, base: (lives, level, 0, (1, 1), ghosts, 0, a, base, 10, 1)
        game = {"trace": [row(3, 0, 1, 1), row(3, 0, 2, 1), row(3, 1, 3, 3), row(3, 1, 4, 3)], "selected": [1, 5, 3, 5], "terminated": False, "noop_start": 0}
        death = {"level": 1, "frightened_ghosts": 1, "action_differs": True, "episode": 0, "step": 3, "pellets_left": 1, "pills_left": 0, "danger_distance": 2,
                 "distance_trail": [], "policy_actions": [], "controller_actions": [], "ghost_modes": [], "dangerous_within_2_manhattan": 1}
        prof = W.level_profile([game], [death])
        self.assertEqual(sorted(prof), ["1", "2"])                                           # game level = engine level index + 1
        self.assertEqual(prof["1"]["deaths"], 0)
        self.assertEqual(prof["2"]["deaths"], 1)
        self.assertEqual(prof["1"]["capability_selection_share"], 0.5)                       # 1 of 2 steps selected a capability
        self.assertEqual(prof["2"]["capability_selection_share"], 0.5)
        self.assertEqual(prof["2"]["capability_agreement_with_controller"], 0.0)


if __name__ == "__main__":
    unittest.main()
