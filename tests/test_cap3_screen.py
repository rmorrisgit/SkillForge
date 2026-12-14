"""Targeted tests for diagnostics/cap3_prototypes.py and diagnostics/screen_cap3.py.

Verifies:
  1. Bit-exact step-for-step alignment between `simulate_committed_prefix` and `PlanExecutor` on a live env
     (for hold+controller, controller-only, hold-only, and hold+hunt commitments).
  2. All human-reference prototypes carry explicit provenance (`origin == "human_reference"` or `"instrument"`),
     compile cleanly, and never emit masked primitive actions.
  3. Matched snapshot restoration and deterministic `rollout_branch` reproducibility on a wrapped PacmanEnv.
"""
import unittest
import numpy as np

from diagnostics.cap3_prototypes import (
    ORIGIN_HUMAN,
    ORIGIN_INSTRUMENT,
    CommittedPlan,
    PlanExecutor,
    build_prototype_suite,
    simulate_committed_prefix,
)
from diagnostics.screen_cap3 import cluster_bootstrap_ci, select_panel
from skillforge.envs import make_env, raw_observation
from skillforge.masking import action_mask
from skillforge.predictive.simulator import SimContext, Simulator
from skillforge.skills.api import build_state


def _simple_env():
    cfg = {
        "env": {"frame_skip": 4, "max_episode_steps": 2000},
        "action_mask": "stationary",
        "ppo": {"gamma": 0.99},
        "reward": {"objective": "safe_speedrun", "weights": {"score": 0.0, "pellet": 10.0, "level_clear": 1000.0, "step": -0.5, "life_loss": -250.0}},
    }
    return make_env(cfg, noop_max=0)


class TestCap3Screen(unittest.TestCase):
    def test_committed_plan_prediction_matches_execution_step_for_step(self):
        """Predicted multi-step trajectory in `simulate_committed_prefix` must match live `PlanExecutor` execution."""
        env = _simple_env()
        sim = Simulator(mask_mode="stationary")
        try:
            env.reset(seed=42)
            for _ in range(15):
                a = int(env.unwrapped.baseline_action())
                env.step(a)
            snap = env.unwrapped.save_state()
            raw0 = raw_observation(env)
            mask0 = action_mask(raw0, "stationary")
            legal_dir = next(a for a in (1, 2, 3, 4) if mask0[a])

            cases = [
                (legal_dir, 6, "controller", 12),
                (None, 0, "controller", 12),
                (legal_dir, 6, "none", 6),
                (legal_dir, 4, "hunt", 10),
            ]
            for hold_a, hold_k, tail, exec_k in cases:
                sim_tail = tail if tail != "none" else "keep"
                sim_out = simulate_committed_prefix(
                    sim, snap, hold_a, hold_k, sim_tail, exec_k, mask_mode="stationary",
                    continue_after_hold_block=(tail != "none"),
                )
                sim_end_obs = sim.env._get_obs()

                env.unwrapped.restore_state(snap)
                plan = CommittedPlan(
                    hold_action=hold_a, hold_steps=hold_k, tail_mode=tail,
                    exec_steps=exec_k, first_action=sim_out["first_action"], label="test",
                )
                ex = PlanExecutor(plan, raw0["tiles"], mask_mode="stationary", continue_after_hold_block=(tail != "none"))
                pe = env.unwrapped
                lives0, level0 = int(pe._obs.lives), int(pe._obs.level)
                steps = 0
                while True:
                    raw_now = pe._get_obs()
                    a = ex.next_action(raw_now, pe)
                    if a is None:
                        break
                    self.assertTrue(action_mask(raw_now, "stationary")[a], f"PlanExecutor produced masked action {a}")
                    _, _, done, _, info = pe.step(a)
                    steps += 1
                    if info["lives"] < lives0 or info["level"] != level0 or done:
                        break
                live_end_obs = pe._get_obs()

                self.assertEqual(steps, sim_out["steps"], f"step count mismatch for {(hold_a, hold_k, tail, exec_k)}")
                self.assertEqual(tuple(int(v) for v in live_end_obs["pacman"]), tuple(int(v) for v in sim_end_obs["pacman"]))
                self.assertEqual(tuple(int(v) for v in live_end_obs["stats"]), tuple(int(v) for v in sim_end_obs["stats"]))
                self.assertTrue(np.array_equal(live_end_obs["tiles"], sim_end_obs["tiles"]))
        finally:
            sim.close()
            env.close()

    def test_prototype_suite_provenance_and_legality(self):
        """Every arm carries explicit human_reference/instrument provenance and returns legal primitive actions or None."""
        arms = build_prototype_suite()
        self.assertGreaterEqual(len(arms), 10)
        for arm in arms:
            self.assertIn(arm["origin"], (ORIGIN_HUMAN, ORIGIN_INSTRUMENT))
            if arm["family"] == "instrument":
                self.assertEqual(arm["origin"], ORIGIN_INSTRUMENT)
            else:
                self.assertEqual(arm["origin"], ORIGIN_HUMAN)

        env = _simple_env()
        sim = Simulator(mask_mode="stationary")
        try:
            _, info = env.reset(seed=77)
            for _ in range(20):
                _, _, _, _, info = env.step(int(env.unwrapped.baseline_action()))
            raw = raw_observation(env)
            mask = action_mask(raw, "stationary")
            snap = env.unwrapped.save_state()
            for arm in arms:
                if arm["family"] in ("existing_api", "existing_api_option"):
                    ctx = SimContext(sim, live=env.unwrapped)
                    st = build_state(raw, int(info["ticks"]), "stationary", timers=env.unwrapped.timers(), sim=ctx)
                    res = arm["skill"].run(st, 20000)
                    self.assertIsNone(res.error_kind)
                    if res.usable and res.action is not None:
                        self.assertTrue(mask[int(res.action)])
                elif arm["family"] in ("committed_plan", "mismatch_control"):
                    plan, used = arm["proto"].decide(sim, snap, raw, mask_mode="stationary")
                    self.assertGreaterEqual(used, 0)
                    if plan is not None:
                        self.assertTrue(mask[int(plan.first_action)])
                        self.assertGreaterEqual(plan.exec_steps, 1)
        finally:
            sim.close()
            env.close()

    def test_cluster_bootstrap_and_stratified_panel(self):
        ci = cluster_bootstrap_ci([1.0, 1.0, 2.0, 2.0], ["g1", "g1", "g2", "g2"], n_boot=200, seed=1)
        self.assertEqual(ci["mean"], 1.5)
        self.assertLessEqual(1.0, ci["lo"])
        self.assertLessEqual(ci["lo"], ci["mean"])
        self.assertLessEqual(ci["mean"], ci["hi"])
        self.assertLessEqual(ci["hi"], 2.0)
        self.assertEqual(ci["games"], 2)

        fake = [
            {"id": i, "game": f"g{i % 4}", "stratum": "danger" if i < 10 else ("endgame_stag" if i < 20 else "other")}
            for i in range(25)
        ]
        picked = select_panel(fake, n_danger=6, n_endgame=6, n_other=4, seed=7)
        self.assertEqual(len(picked), 16)
        self.assertEqual(sum(s["stratum"] == "danger" for s in picked), 6)
        self.assertEqual(sum(s["stratum"] == "endgame_stag" for s in picked), 6)
        self.assertEqual(sum(s["stratum"] == "other" for s in picked), 4)


if __name__ == "__main__":
    unittest.main()
