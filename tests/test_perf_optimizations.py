"""Regression tests for performance optimizations:
- Fused multi-horizon predictive simulation + in-flight prefix capture parity
- Fast _isolated / _end_facts / MazeGraph.bfs_visited / danger_distance parity
- Single-pass replay telemetry RNG parity with model.predict()
- Parallel vs sequential gameplay_eval bit-exact parity
- Inline replay recording during gameplay_eval and skillforge.evaluate
- ProgressReporter elapsed/ETA formatting
"""
import json
import os
import tempfile
import unittest

import numpy as np

from skillforge import config as C
from skillforge.progress import ProgressReporter, format_duration
from skillforge.skills.api import build_state
from skillforge.skills.maze import COLS, ROWS, blocked_bytes, graph_for, to_index
from skillforge.skills.runtime import compile_skill
from tests.helpers import needs_native, synthetic_raw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class ProgressTests(unittest.TestCase):
    def test_format_duration_and_eta(self):
        self.assertEqual(format_duration(None), "--:--")
        self.assertEqual(format_duration(-1), "--:--")
        self.assertEqual(format_duration(0), "00:00")
        self.assertEqual(format_duration(65), "01:05")
        self.assertEqual(format_duration(3661), "1h01m01s")

        now = [100.0]
        rep = ProgressReporter(total=4, label="test", unit="jobs", clock=lambda: now[0])
        self.assertIsNone(rep.eta())
        now[0] = 110.0
        line1 = rep.update(1, detail="job1")
        self.assertAlmostEqual(rep.elapsed(), 10.0)
        self.assertAlmostEqual(rep.eta(), 30.0)
        self.assertIn("[test] 1/4 jobs ( 25.0%) | elapsed 00:10 | ETA 00:30 | job1", line1)
        now[0] = 140.0
        line4 = rep.update(3, detail="done")
        self.assertAlmostEqual(rep.eta(), 0.0)
        self.assertIn("4/4 jobs (100.0%) | elapsed 00:40 | ETA 00:00 | done", line4)


class MazeAndIsolatedTests(unittest.TestCase):
    def test_bfs_visited_matches_bfs_exactly(self):
        raw = synthetic_raw()
        g = graph_for(blocked_bytes(raw["tiles"]))
        for sources in ([to_index((5, 7))], [to_index((1, 1)), to_index((9, 7))], [to_index((0, 0)), to_index((5, 7))], [to_index((0, 0))]):
            _, visited = g.bfs(sources)
            self.assertEqual(g.bfs_visited(sources), visited, sources)

    def test_danger_distance_fast_path_matches_bfs_value_and_step_charge(self):
        from skillforge.predictive.simulator import SimContext, Simulator
        raw = synthetic_raw(player=(5, 7), ghosts=[((9, 7), 1), ((3, 3), 2)])
        src = "def skill(state):\n    d = danger_distance(state, state.player.tile)\n    return 1 if d is not None and d <= 10 else None\n"
        sk = compile_skill(src)
        st_bfs = build_state(raw, ticks=10, mask_mode="stationary", sim=None)
        r_bfs = sk.run(st_bfs)
        sim = Simulator()
        try:
            ctx = SimContext(sim, snapshot=b"")  # never stepped; only triggers host.sim is not None path
            st_fast = build_state(raw, ticks=10, mask_mode="stationary", sim=ctx)
            r_fast = sk.run(st_fast)
        finally:
            sim.close()
        self.assertEqual((r_fast.action, r_fast.steps, r_fast.usable), (r_bfs.action, r_bfs.steps, r_bfs.usable))


@needs_native
class FusedSimulationParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from pacman_gym import PacmanEnv
        from skillforge.predictive.simulator import Simulator
        cls.env = PacmanEnv(frame_skip=4)
        cls.sim_ref = Simulator()
        cls.sim_opt = Simulator()
        cls.snapshots = []
        rng = np.random.default_rng(7)
        obs, info = cls.env.reset()
        for step in range(420):
            if step in (0, 25, 60, 110, 150, 185, 220, 260, 310, 360, 410):
                cls.snapshots.append((
                    {k: v.copy() for k, v in obs.items()},
                    int(info["ticks"]),
                    tuple(cls.env.timers()),
                    cls.env.save_state(),
                ))
            a = cls.env.baseline_action() if rng.random() > 0.25 else int(rng.integers(0, 5))
            obs, _, done, _, info = cls.env.step(a)
            if done:
                obs, info = cls.env.reset()

    @classmethod
    def tearDownClass(cls):
        cls.env.close()
        cls.sim_ref.close()
        cls.sim_opt.close()

    def test_isolated_fast_matches_reference(self):
        from skillforge.predictive.simulator import _isolated
        rng = np.random.default_rng(42)
        for _ in range(50):
            grid = rng.random((ROWS, COLS)) < rng.uniform(0.0, 0.5)
            flat = grid.ravel()
            nodes = np.flatnonzero(flat)
            self.assertEqual(self.sim_opt._isolated_fast(flat, nodes), _isolated(grid))

    def test_fused_multi_horizon_and_in_flight_prefixes_match_independent_rollouts(self):
        from skillforge.predictive.simulator import SimContext
        horizons = (20, 40, 60)
        for raw, ticks, timers, snap in self.snapshots:
            for cont in ("controller", "keep", "hunt"):
                # Independent single-horizon baseline (no plan, separate rollouts per horizon + separate future_groups replay)
                ref_outs = {}
                ref_groups = {}
                for h in horizons:
                    c_ref = SimContext(self.sim_ref, snapshot=snap)
                    ref_outs[h] = c_ref.outcomes(h, cont)
                    if h == 40:
                        ref_groups[h] = c_ref.future_groups(h, cont)
                # Fused multi-horizon pass (longest horizon requested first, capturing H=20, H=40, H=60 and prefix traces in one pass)
                c_opt = SimContext(self.sim_opt, snapshot=snap)
                c_opt.set_plan({cont: horizons}, {cont: frozenset({40})})
                out60 = c_opt.outcomes(60, cont)
                out40 = c_opt.outcomes(40, cont)
                grp40 = c_opt.future_groups(40, cont)
                out20 = c_opt.outcomes(20, cont)
                self.assertEqual(out60, ref_outs[60], (ticks, cont, 60))
                self.assertEqual(out40, ref_outs[40], (ticks, cont, 40))
                self.assertEqual(out20, ref_outs[20], (ticks, cont, 20))
                self.assertEqual(grp40, ref_groups[40], (ticks, cont, "groups"))
                # Verify it genuinely used the fused cache (H=40 and H=20 were cache hits, not extra sim steps)
                self.assertGreater(self.sim_opt.stats.get("fused_horizons", 0), 0)
                self.assertGreater(self.sim_opt.stats.get("prefix_cache_hits", 0), 0)

    def test_three_cap_hybrid_space_resolution_matches_unplanned_execution(self):
        from skillforge.predictive.simulator import SimContext
        from skillforge.skills.hybrid import HybridActionSpace
        cap_dir = os.path.join(ROOT, "capabilities", "libraries")
        files = [
            ("exp_001", 1, os.path.join(cap_dir, "ra_experimental_library", "skills", "exp_001", "v1", "skill.py")),
            ("pred_001", 1, os.path.join(cap_dir, "safe_looping_h60_library", "skills", "pred_001", "v1", "skill.py")),
            ("pred_002", 1, os.path.join(cap_dir, "abstain_escape_h40_library", "skills", "pred_002", "v1", "skill.py")),
        ]
        entries = [(sid, v, open(p, encoding="utf-8").read()) for sid, v, p in files]
        space_opt = HybridActionSpace(entries, manifest_hash="test", mask_mode="stationary")
        # Build an unplanned twin that evaluates in original manifest order without set_plan
        space_ref = HybridActionSpace(entries, manifest_hash="test", mask_mode="stationary")
        space_ref._planned_horizons = {}
        space_ref._planned_groups = {}
        space_ref._eval_order = (0, 1, 2)

        for raw, ticks, timers, snap in self.snapshots:
            res_ref = space_ref.resolve(raw, ticks, timers, sim=SimContext(self.sim_ref, snapshot=snap))
            res_opt = space_opt.resolve(raw, ticks, timers, sim=SimContext(self.sim_opt, snapshot=snap))
            self.assertTrue(np.array_equal(res_opt.mask, res_ref.mask), ticks)
            self.assertEqual(res_opt.results, res_ref.results, ticks)
            self.assertEqual(res_opt.interpreter_steps, res_ref.interpreter_steps, ticks)


@needs_native
class EvalParallelAndInlineReplayTests(unittest.TestCase):
    def _make_tiny_hybrid_run(self, d):
        from sb3_contrib import MaskablePPO
        from skillforge.envs import make_vec_env
        from skillforge.predictive.language import compose
        from skillforge.predictive.library import PredictiveLibrary
        from skillforge.skills.experimental import ExperimentalLibrary
        from skillforge.skills.library import snapshot_mixed
        from tests.test_capability import PROVENANCE, qualified_record

        cap5 = "def skill(state):\n    return state.legal_actions[0]\n"
        cap6 = compose(
            "HORIZON = 6\n"
            'CONTINUATION = "controller"\n'
            "def score(state, outcome):\n"
            "    return outcome.pellets_eaten - (100 if outcome.life_lost else 0)\n"
        )
        exp_lib = ExperimentalLibrary(os.path.join(d, "exp_lib"))
        exp_lib.register_experimental(cap5, "safe_pellets", "cap 5", {"name": "pellets"}, qualified_record(cap5), PROVENANCE)
        pred_lib = PredictiveLibrary(os.path.join(d, "pred_lib"))
        pred_lib.register_reference("safe_looping", "cap 6", cap6, {"source": "test"})
        mixed_path = os.path.join(d, "mixed", "mixed_manifest.json")
        manifest, _ = snapshot_mixed([(exp_lib.root, "exp_001@v1"), (pred_lib.root, "pred_001@v1")], out=mixed_path)

        cfg = C.load_config(
            None,
            [
                'mask.mode="stationary"',
                'reward.objective="speedrun"',
                "env.max_episode_steps=20",
                "train.total_timesteps=64",
                "policy.net_arch=[32, 32]",
                f"hybrid.manifest={json.dumps(mixed_path)}",
                f"hybrid.library={json.dumps(os.path.dirname(mixed_path))}",
                "hybrid.allow_non_production=true",
                "hybrid.allow_experimental=true",
            ],
        )
        cfg["eval"]["suites"] = [
            {"name": "det_noop30", "deterministic": True, "noop_max": 30, "episodes": 2},
            {"name": "sto_fixed", "deterministic": False, "noop_max": 0, "episodes": 2},
        ]
        run_dir = os.path.join(d, "runs", "tiny_hybrid")
        os.makedirs(run_dir, exist_ok=True)
        with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(cfg, f)
        meta = {
            "training_hash": C.training_hash(cfg),
            "eval_hash": C.eval_hash(cfg),
            "seed": cfg["train"]["seed"],
            "git_commit": "test",
            "stable_baselines3": "2.0.0",
            "hybrid": {"manifest_hash": manifest["manifest_hash"]},
        }
        with open(os.path.join(run_dir, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f)
        venv = make_vec_env(cfg, 1, noop_max=0)
        try:
            model = MaskablePPO("MultiInputPolicy", venv, seed=1, device="cpu", policy_kwargs=dict(net_arch=[32, 32]))
            model.num_timesteps = 64
            model.save(os.path.join(run_dir, "model.zip"))
        finally:
            venv.close()
        return run_dir, cfg

    def test_parallel_and_inline_replay_in_gameplay_eval_match_sequential(self):
        from diagnostics import gameplay_eval as ge
        from skillforge import replay as R
        with tempfile.TemporaryDirectory() as d:
            run_dir, _ = self._make_tiny_hybrid_run(d)
            out1 = os.path.join(d, "eval_seq.json")
            out2 = os.path.join(d, "eval_par.json")
            rep1 = os.path.join(d, "replays_seq")
            rep2 = os.path.join(d, "replays_par")

            res_seq = ge.main([
                run_dir, "--games", "2", "--seeds", "10000", "20000",
                "--ablate-capabilities", "--workers", "1", "--torch-threads", "1",
                "--record-replay", rep1, "--replay-select", "auto", "--out", out1,
            ])
            res_par = ge.main([
                run_dir, "--games", "2", "--seeds", "10000", "20000",
                "--ablate-capabilities", "--workers", "2", "--torch-threads", "1",
                "--record-replay", rep2, "--replay-select", "auto", "--out", out2,
            ])

            # Bit-exact gameplay results parity between --workers 1 and --workers 2
            self.assertEqual(res_seq["results"], res_par["results"])
            self.assertEqual(len(res_seq["replays"]), 4)  # det@10000, det@20000, sto@10000, sto@20000 for available mode
            self.assertEqual(len(res_par["replays"]), 4)

            # Every inline replay verifies cleanly with 0 hard problems and identical outcomes
            for r_seq, r_par in zip(res_seq["replays"], res_par["replays"]):
                d1 = json.load(open(r_seq["file"], encoding="utf-8"))
                d2 = json.load(open(r_par["file"], encoding="utf-8"))
                self.assertEqual(R.hard_problems(R.verify(d1)), [], r_seq["file"])
                self.assertEqual(R.hard_problems(R.verify(d2)), [], r_par["file"])
                self.assertEqual(d1["actions"], d2["actions"])
                self.assertEqual(d1["outcome"], d2["outcome"])
                self.assertIn("decisions", d1["telemetry"])
                self.assertIn("action_probs", d1["telemetry"])
                if r_seq["key"].endswith("@10000"):
                    self.assertIn("experiment", d1)
                    self.assertIn("lineage", d1["experiment"])

    def test_evaluate_run_inline_replay_matches_standard_evaluation(self):
        from skillforge import evaluate as E
        from skillforge import replay as R
        with tempfile.TemporaryDirectory() as d:
            run_dir, _ = self._make_tiny_hybrid_run(d)
            rep_dir = os.path.join(d, "eval_replays")
            rec_plain = E.evaluate_run(run_dir)
            rec_inline = E.evaluate_run(run_dir, record_replay=rep_dir, replay_select="auto")
            self.assertEqual(rec_plain["suites"], rec_inline["suites"])
            self.assertEqual(set(rec_inline["recorded_replays"]), {"det_noop30", "sto_fixed"})
            for sname, path in rec_inline["recorded_replays"].items():
                data = json.load(open(path, encoding="utf-8"))
                self.assertEqual(R.hard_problems(R.verify(data)), [], (sname, path))
                self.assertIn("experiment", data)
                self.assertIn("lineage", data["experiment"])


if __name__ == "__main__":
    unittest.main()
