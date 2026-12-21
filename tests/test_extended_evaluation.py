"""Regression tests for evaluation-only extended episode step limits.

    .\\.venv\\Scripts\\python -W ignore -m unittest tests.test_extended_evaluation -v

Covers:
- Configuration preservation (original config.json, training_hash, model weights, and historical evals untouched)
- Evaluation hashes (default unchanged, extended changes deterministically and matches equivalent configured limit)
- Truncation vs natural ending reporting (per-episode and suite summary)
- Extended replay recording, metadata validation, native verify, and WASM verification (pacman_gym/web/replay.mjs)
- Lab server evaluate_plan, Library standalone_evaluations metadata, and Compare payload
"""
import copy
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from lab import library as L  # noqa: E402
from lab import server as S  # noqa: E402
from skillforge import config as C  # noqa: E402
from skillforge import evaluate as E  # noqa: E402
from skillforge import experiment_meta as X  # noqa: E402
from skillforge import progress as P  # noqa: E402
from skillforge import replay as R  # noqa: E402
from tests.test_library import make_run  # noqa: E402


class ExtendedEvaluationHashAndConfigTests(unittest.TestCase):
    def setUp(self):
        self.cfg = C.load_config(None, ['reward.objective="score"', 'mask.mode="stationary"', "train.seed=1"])

    def test_default_eval_hash_unchanged_and_extended_hash_distinct(self):
        h_default = C.eval_hash(self.cfg)
        h_explicit_same = C.eval_hash(self.cfg, max_episode_steps=self.cfg["env"]["max_episode_steps"])
        h_25k = C.eval_hash(self.cfg, max_episode_steps=25000)
        h_50k = C.eval_hash(self.cfg, max_episode_steps=50000)

        self.assertEqual(h_default, h_explicit_same)
        self.assertNotEqual(h_default, h_25k)
        self.assertNotEqual(h_default, h_50k)
        self.assertNotEqual(h_25k, h_50k)

        # Extended hash for 25,000 steps matches a config natively configured with 25,000 steps
        cfg_25k = copy.deepcopy(self.cfg)
        cfg_25k["env"]["max_episode_steps"] = 25000
        self.assertEqual(h_25k, C.eval_hash(cfg_25k))

        # Original cfg dict was not mutated
        self.assertEqual(self.cfg["env"]["max_episode_steps"], 10000)

    def test_eval_max_episode_steps_validation(self):
        self.assertEqual(C.eval_max_episode_steps(self.cfg), 10000)
        self.assertEqual(C.eval_max_episode_steps(self.cfg, 25000), 25000)
        for bad in (0, -10, True, False, "25000", 12.5):
            with self.assertRaises(C.ConfigError):
                C.eval_max_episode_steps(self.cfg, bad)

    def test_record_preserves_training_hash_and_records_effective_limit(self):
        fake_results = {
            "det_fixed": {
                "summary": {"episodes": 1, "score": {"mean": 100, "std": 0, "max": 100}, "truncated_rate": 0.0,
                            "truncated_episodes": 0, "natural_end_episodes": 1, "natural_end_rate": 1.0},
                "episodes": [{"score": 100, "truncated": False, "terminated": True, "termination_reason": "game_over"}],
            }
        }
        rec_def = E.record(self.cfg, "ppo", fake_results, label="final", timesteps=50000)
        rec_ext = E.record(self.cfg, "ppo", fake_results, label="final", timesteps=50000, max_episode_steps=25000)

        self.assertEqual(rec_def["training_hash"], C.training_hash(self.cfg))
        self.assertEqual(rec_ext["training_hash"], C.training_hash(self.cfg))
        self.assertEqual(rec_def["eval_hash"], C.eval_hash(self.cfg))
        self.assertEqual(rec_ext["eval_hash"], C.eval_hash(self.cfg, max_episode_steps=25000))
        self.assertNotEqual(rec_def["eval_hash"], rec_ext["eval_hash"])

        self.assertFalse(rec_def["extended_evaluation"])
        self.assertEqual(rec_def["max_episode_steps"], 10000)
        self.assertEqual(rec_def["configured_max_episode_steps"], 10000)
        self.assertEqual(rec_def["eval_protocol"]["max_episode_steps"], 10000)

        self.assertTrue(rec_ext["extended_evaluation"])
        self.assertEqual(rec_ext["max_episode_steps"], 25000)
        self.assertEqual(rec_ext["configured_max_episode_steps"], 10000)
        self.assertEqual(rec_ext["eval_protocol"]["max_episode_steps"], 25000)


class TruncationAndProgressTests(unittest.TestCase):
    def _small_cfg(self, configured_limit=10):
        cfg = C.load_config(None, ['reward.objective="score"', "train.seed=1", f"env.max_episode_steps={configured_limit}"])
        cfg["eval"]["suites"] = [{"name": "det_fixed", "deterministic": True, "noop_max": 0, "episodes": 1}]
        return cfg

    def test_truncation_vs_natural_ending_reporting(self):
        # Very short step limit forces truncation while Pac-Man is still alive
        cfg = self._small_cfg(configured_limit=15)
        buf = io.StringIO()
        with redirect_stdout(buf):
            rec_trunc = E.evaluate_reference("random", cfg, max_episode_steps=15, progress=True)
        s_trunc = rec_trunc["suites"]["det_fixed"]["summary"]
        ep_trunc = rec_trunc["suites"]["det_fixed"]["episodes"][0]
        self.assertTrue(ep_trunc["truncated"])
        self.assertFalse(ep_trunc["terminated"])
        self.assertEqual(ep_trunc["termination_reason"], "time_limit")
        self.assertEqual(ep_trunc["steps"], 15)
        self.assertEqual(s_trunc["truncated_episodes"], 1)
        self.assertEqual(s_trunc["natural_end_episodes"], 0)
        self.assertEqual(s_trunc["truncated_rate"], 1.0)
        self.assertEqual(s_trunc["natural_end_rate"], 0.0)
        self.assertIn("ETA", buf.getvalue())
        self.assertIn("end=truncated", buf.getvalue())

        # Extended step limit on the same config lets random policy finish naturally (game over)
        rec_nat = E.evaluate_reference("random", cfg, max_episode_steps=2000, progress=False)
        s_nat = rec_nat["suites"]["det_fixed"]["summary"]
        ep_nat = rec_nat["suites"]["det_fixed"]["episodes"][0]
        self.assertFalse(ep_nat["truncated"])
        self.assertTrue(ep_nat["terminated"])
        self.assertEqual(ep_nat["termination_reason"], "game_over")
        self.assertGreater(ep_nat["steps"], 15)
        self.assertEqual(s_nat["truncated_episodes"], 0)
        self.assertEqual(s_nat["natural_end_episodes"], 1)
        self.assertEqual(s_nat["truncated_rate"], 0.0)
        self.assertEqual(s_nat["natural_end_rate"], 1.0)
        self.assertTrue(rec_nat["extended_evaluation"])
        self.assertEqual(rec_nat["max_episode_steps"], 2000)
        self.assertEqual(rec_nat["configured_max_episode_steps"], 15)
        self.assertNotEqual(rec_trunc["eval_hash"], rec_nat["eval_hash"])


class ExtendedReplayAndWasmTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="sf_ext_eval_")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.runs = os.path.join(self.tmp, "runs")
        os.makedirs(self.runs)
        self.cfg = C.load_config(None, ['reward.objective="score"', 'mask.mode="stationary"', "train.seed=2", "env.max_episode_steps=10"])
        self.cfg["eval"]["suites"] = [{"name": "det_fixed", "deterministic": True, "noop_max": 0, "episodes": 1}]
        self.run = make_run(self.runs, "ext_model", self.cfg, checkpoints=(500,))
        with open(os.path.join(self.run, "train_summary.json"), "w", encoding="utf-8") as f:
            json.dump({"total_timesteps": 1000, "wall_seconds": 1.0, "training_episodes": {"episodes": 1, "level_clears": []}}, f)

    def _make_episode(self, actions):
        metrics, _ = R.simulate(0, actions)
        n = len(actions)
        return {
            "noop_start": 0,
            "actions": list(actions),
            "metrics": metrics,
            "telemetry": {"action_probs": [[0.2] * 5] * n, "value": [0.0] * n},
        }

    def test_extended_replay_metadata_preservation_native_and_wasm_verify(self):
        # Original config.json has max_episode_steps = 10; record an extended episode of 25 steps (> 10!)
        cfg_before = open(os.path.join(self.run, "config.json"), "rb").read()
        meta_before = open(os.path.join(self.run, "meta.json"), "rb").read()
        actions = [0] * 25
        ep = self._make_episode(actions)
        self.assertTrue(ep["metrics"]["truncated"])
        self.assertEqual(ep["metrics"]["steps"], 25)

        rep = R.replay_from_episode(
            self.run, self.cfg, ep, 0, 1000, "det_fixed", "index:0",
            checkpoint=None, title="extended test", max_episode_steps=25,
        )

        # Original run files untouched
        self.assertEqual(open(os.path.join(self.run, "config.json"), "rb").read(), cfg_before)
        self.assertEqual(open(os.path.join(self.run, "meta.json"), "rb").read(), meta_before)

        # Embedded experiment.config preserves original training max_episode_steps = 10
        self.assertEqual(rep["experiment"]["config"]["env"]["max_episode_steps"], 10)
        self.assertEqual(rep["engine"]["max_episode_steps"], 25)
        self.assertTrue(rep["source"]["extended_evaluation"])
        self.assertEqual(rep["source"]["max_episode_steps"], 25)
        self.assertEqual(rep["source"]["configured_max_episode_steps"], 10)
        self.assertEqual(rep["source"]["eval_hash"], C.eval_hash(self.cfg, max_episode_steps=25))
        self.assertEqual(rep["experiment"]["evaluation"]["extended"], True)
        self.assertEqual(rep["experiment"]["evaluation"]["max_episode_steps"], 25)
        self.assertIsNone(rep["experiment"]["evaluation"]["aggregate"])
        self.assertEqual(rep["outcome"]["termination_reason"], "time_limit")

        # Native replay + experiment metadata verification
        self.assertEqual(R.hard_problems(R.verify(rep)), [])
        errors, _ = X.validate_experiment(rep)
        self.assertEqual(errors, [])

        # Write and verify in WASM engine via Node
        rep_path = os.path.join(self.tmp, "extended_replay.json")
        R.write_verified_replay(rep, rep_path, index_if_web=False)
        node = shutil.which("node")
        if node:
            res = subprocess.run(
                [node, os.path.join(ROOT, "pacman_gym", "web", "replay.mjs"), rep_path],
                capture_output=True, text=True, check=False, timeout=30,
            )
            self.assertEqual(res.returncode, 0, f"WASM verify failed: {res.stdout}\n{res.stderr}")
            self.assertIn("OK", res.stdout)

    def test_lab_evaluate_plan_library_and_compare_separation(self):
        old_runs = S.RUNS_DIR
        try:
            S.RUNS_DIR = self.runs
            # Default plan omits --max-episode-steps and preserves original args
            p_def = S.evaluate_plan({"run": "ext_model"})
            self.assertEqual(p_def["max_episode_steps"], 10)
            self.assertFalse(p_def["extended_evaluation"])
            self.assertNotIn("--max-episode-steps", p_def["args"])

            # Extended plan adds --max-episode-steps, --progress, and --record-replay when requested
            p_ext = S.evaluate_plan({
                "run": "ext_model", "checkpoint": "500", "max_episode_steps": 25000,
                "progress": True, "record_replay": True, "replay_select": "max_score",
            })
            self.assertTrue(p_ext["extended_evaluation"])
            self.assertEqual(p_ext["max_episode_steps"], 25000)
            self.assertEqual(p_ext["configured_max_episode_steps"], 10)
            self.assertEqual(p_ext["eval_hash"], C.eval_hash(self.cfg, max_episode_steps=25000))
            self.assertIn("--max-episode-steps", p_ext["args"])
            self.assertIn("25000", p_ext["args"])
            self.assertIn("--progress", p_ext["args"])
            self.assertIn("--record-replay", p_ext["args"])
            self.assertIn("--replay-select", p_ext["args"])

            # Invalid step limits rejected
            for bad in (0, -1, True, "abc", 999999):
                with self.assertRaises(S.ApiError):
                    S.evaluate_plan({"run": "ext_model", "max_episode_steps": bad})

            # Save both a default and an extended standalone evaluation; both preserved and distinguished
            fake_res = {
                "det_fixed": {
                    "summary": {"episodes": 1, "score": {"mean": 120, "std": 0, "max": 120},
                                "levels_cleared": {"mean": 0}, "steps": {"mean": 10, "max": 10},
                                "completion_rate": 0.0, "deaths": {"mean": 0}, "truncated_rate": 1.0,
                                "truncated_episodes": 1, "natural_end_episodes": 0, "natural_end_rate": 0.0},
                    "episodes": [{"score": 120, "steps": 10, "truncated": True, "terminated": False}],
                }
            }
            rec1 = E.record(self.cfg, "ppo", fake_res, label="final", timesteps=1000)
            rec2 = E.record(self.cfg, "ppo", fake_res, label="final", timesteps=1000, max_episode_steps=25000)
            E.write_new(E.standalone_eval_path(self.run, "eval_final", rec1["evaluation_id"]), rec1)
            E.write_new(E.standalone_eval_path(self.run, "eval_final_max25000", rec2["evaluation_id"]), rec2)

            lib = L.Library(runs_dir=self.runs, reference_dir=os.path.join(self.tmp, "ref"))
            entries = lib.local()
            self.assertEqual(len(entries), 1)
            self.assertEqual(entries[0]["max_episode_steps"], 10)
            sevs = entries[0]["standalone_evaluations"]
            self.assertEqual(len(sevs), 2)
            by_steps = {ev["max_episode_steps"]: ev for ev in sevs}
            self.assertIn(10, by_steps)
            self.assertIn(25000, by_steps)
            self.assertFalse(by_steps[10]["extended_evaluation"])
            self.assertTrue(by_steps[25000]["extended_evaluation"])
            self.assertNotEqual(by_steps[10]["eval_hash"], by_steps[25000]["eval_hash"])
        finally:
            S.RUNS_DIR = old_runs


class SuiteSelectionAndEtaTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="sf_suite_sel_")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.runs = os.path.join(self.tmp, "runs")
        os.makedirs(self.runs)
        self.cfg = C.load_config(None, ['reward.objective="score"', 'mask.mode="stationary"', "train.seed=5", "env.max_episode_steps=12"])
        self.cfg["eval"]["suites"] = [
            {"name": "det_fixed", "deterministic": True, "noop_max": 0, "episodes": 1},
            {"name": "sto_fixed", "deterministic": False, "noop_max": 0, "episodes": 2},
            {"name": "det_noop", "deterministic": True, "noop_max": 4, "episodes": 2},
        ]
        self.run = make_run(self.runs, "suite_model", self.cfg, checkpoints=(500,))

    def test_resolve_eval_suites_and_suite_hashes(self):
        all_s = C.resolve_eval_suites(self.cfg, None)
        self.assertEqual([s["name"] for s in all_s], ["det_fixed", "sto_fixed", "det_noop"])

        # Order is canonical regardless of input order; comma-separated and list both work
        sub = C.resolve_eval_suites(self.cfg, ["det_noop,det_fixed"])
        self.assertEqual([s["name"] for s in sub], ["det_fixed", "det_noop"])

        for bad in ([], [""], ["nonexistent"], ["det_fixed,bad"]):
            with self.assertRaises(C.ConfigError):
                C.resolve_eval_suites(self.cfg, bad)

        h10 = C.suite_eval_hash(self.cfg, "det_fixed")
        h50k = C.suite_eval_hash(self.cfg, "det_fixed", max_episode_steps=50000)
        self.assertNotEqual(h10, h50k)
        self.assertNotEqual(h10, C.suite_eval_hash(self.cfg, "sto_fixed"))

    def test_partial_evaluation_matches_full_suite_and_preserves_files(self):
        full = E.evaluate_reference("random", self.cfg, max_episode_steps=12, progress=False)
        partial = E.evaluate_reference("random", self.cfg, max_episode_steps=12, progress=False, suites=["det_fixed"])

        self.assertFalse(full["partial_evaluation"])
        self.assertEqual(full["selected_suites"], ["det_fixed", "sto_fixed", "det_noop"])
        self.assertTrue(partial["partial_evaluation"])
        self.assertEqual(partial["selected_suites"], ["det_fixed"])
        self.assertEqual(partial["configured_suites"], ["det_fixed", "sto_fixed", "det_noop"])
        self.assertEqual(list(partial["suites"].keys()), ["det_fixed"])
        # Per-suite comparability: same eval_hash, same suite_eval_hash, identical episode result
        self.assertEqual(partial["eval_hash"], full["eval_hash"])
        self.assertEqual(partial["suite_eval_hashes"]["det_fixed"], full["suite_eval_hashes"]["det_fixed"])
        self.assertEqual(partial["suites"]["det_fixed"]["episodes"], full["suites"]["det_fixed"]["episodes"])

        # Distinct non-overwriting file stems for full vs partial vs extended
        p_full = E.standalone_eval_path(self.run, E.eval_file_stem({**full, "label": "final"}), full["evaluation_id"])
        E.write_new(p_full, {**full, "label": "final"})
        p_part = E.standalone_eval_path(self.run, E.eval_file_stem({**partial, "label": "final"}), partial["evaluation_id"])
        E.write_new(p_part, {**partial, "label": "final"})
        self.assertNotEqual(p_full, p_part)
        self.assertEqual(os.path.basename(p_full), "eval_final.json")
        self.assertEqual(os.path.basename(p_part), "eval_final_det_fixed.json")

        # Library distinguishes partial vs full evaluations accurately
        lib = L.Library(runs_dir=self.runs, reference_dir=os.path.join(self.tmp, "ref"))
        sevs = {ev["file"]: ev for ev in lib.local()[0]["standalone_evaluations"]}
        self.assertFalse(sevs["eval_final.json"]["partial_evaluation"])
        self.assertTrue(sevs["eval_final_det_fixed.json"]["partial_evaluation"])
        self.assertEqual(sevs["eval_final_det_fixed.json"]["selected_suites"], ["det_fixed"])
        self.assertEqual(sevs["eval_final_det_fixed.json"]["configured_suites"], ["det_fixed", "sto_fixed", "det_noop"])

    def test_lab_run_info_and_evaluate_plan_suite_selection(self):
        old_runs = S.RUNS_DIR
        try:
            S.RUNS_DIR = self.runs
            info = S.run_info("suite_model")
            self.assertEqual([d["name"] for d in info["suite_details"]], ["det_fixed", "sto_fixed", "det_noop"])
            self.assertEqual([d["episodes"] for d in info["suite_details"]], [1, 2, 2])

            p_all = S.evaluate_plan({"run": "suite_model"})
            self.assertFalse(p_all["partial_evaluation"])
            self.assertEqual(p_all["total_episodes"], 5)
            self.assertNotIn("--suite", p_all["args"])

            p_one = S.evaluate_plan({"run": "suite_model", "suites": ["det_fixed"], "max_episode_steps": 50000})
            self.assertTrue(p_one["partial_evaluation"])
            self.assertEqual(p_one["suites"], ["det_fixed"])
            self.assertEqual(p_one["total_episodes"], 1)
            self.assertIn("--suite", p_one["args"])
            self.assertIn("det_fixed", p_one["args"])
            self.assertIn("--max-episode-steps", p_one["args"])
            self.assertIn("50000", p_one["args"])

            p_two = S.evaluate_plan({"run": "suite_model", "suites": ["det_noop", "det_fixed"]})
            self.assertEqual(p_two["suites"], ["det_fixed", "det_noop"])
            self.assertEqual(p_two["total_episodes"], 3)

            with self.assertRaises(S.ApiError):
                S.evaluate_plan({"run": "suite_model", "suites": ["no_such_suite"]})
            with self.assertRaises(S.ApiError):
                S.evaluate_plan({"run": "suite_model", "suites": []})
        finally:
            S.RUNS_DIR = old_runs

    def test_suite_progress_reporter_single_and_multi_suite_eta(self):
        # Fake deterministic clock
        now = [0.0]
        clock = lambda: now[0]

        # 1) Single-suite evaluation: unknown before first episode, then accurate suite-specific ETA
        single = P.SuiteProgressReporter([("det_noop", 4)], label="evaluate", clock=clock)
        single.start_suite("det_noop")
        self.assertEqual(single.eta_info()["overall_status"], "unknown")
        now[0] = 30.0
        line1 = single.update_suite("det_noop", 1, detail="score=100")
        info1 = single.eta_info()
        self.assertEqual(info1["overall_status"], "estimated")
        self.assertAlmostEqual(info1["overall_eta"], 90.0)
        self.assertIn("suite=det_noop (1/4)", line1)
        self.assertIn("ETA ~01:30", line1)

        # 2) Multi-suite: slow det_fixed (60s), fast sto_fixed (2s/ep), slow det_noop (40s/ep)
        now[0] = 0.0
        multi = P.SuiteProgressReporter([("det_fixed", 1), ("sto_fixed", 3), ("det_noop", 3)], label="evaluate", clock=clock)
        multi.start_suite("det_fixed")
        now[0] = 60.0
        l_det = multi.update_suite("det_fixed", 1)
        i_det = multi.eta_info()
        # Overall ETA must be unknown because 2 unstarted suites remain (must NOT extrapolate 60s * 6)
        self.assertEqual(i_det["overall_status"], "unknown")
        self.assertIsNone(i_det["overall_eta"])
        self.assertEqual(i_det["remaining_suites"], 2)
        self.assertIn("ETA unknown (2 suites remaining)", l_det)

        # Enter sto_fixed (fast 2s/ep): overall ETA stays unknown, suite ETA is accurately ~00:04
        multi.start_suite("sto_fixed")
        now[0] = 62.0
        l_sto1 = multi.update_suite("sto_fixed", 1)
        i_sto1 = multi.eta_info()
        self.assertEqual(i_sto1["overall_status"], "unknown")
        self.assertEqual(i_sto1["suite_status"], "estimated")
        self.assertAlmostEqual(i_sto1["suite_eta"], 4.0)
        self.assertIn("suite=sto_fixed (1/3)", l_sto1)
        self.assertIn("ETA unknown (suite ~00:04; 1 suite remaining)", l_sto1)
        now[0] = 66.0
        multi.update_suite("sto_fixed", 2)

        # Enter det_noop (final suite, slow 40s/ep): uses ONLY det_noop's 40s/ep (NOT polluted by sto_fixed!)
        multi.start_suite("det_noop")
        now[0] = 106.0
        l_noop1 = multi.update_suite("det_noop", 1)
        i_noop1 = multi.eta_info()
        self.assertEqual(i_noop1["overall_status"], "estimated")
        self.assertAlmostEqual(i_noop1["overall_eta"], 80.0)
        self.assertIn("suite=det_noop (1/3)", l_noop1)
        self.assertIn("ETA ~01:20", l_noop1)

        # Completion
        now[0] = 186.0
        l_done = multi.update_suite("det_noop", 2)
        self.assertEqual(multi.eta_info()["overall_status"], "done")
        self.assertIn("7/7 episodes (100.0%)", l_done)
        self.assertIn("ETA 00:00", l_done)

    def test_isolated_http_evaluation_endpoints_and_page(self):
        import http.server
        import threading
        import urllib.request

        old_runs = S.RUNS_DIR
        S.RUNS_DIR = self.runs
        httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), S.Handler)
        port = httpd.server_address[1]
        th = threading.Thread(target=httpd.serve_forever, daemon=True)
        th.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/evaluation.html", timeout=5) as resp:
                html = resp.read().decode("utf-8")
                self.assertEqual(resp.status, 200)
                self.assertIn('id="m-suites"', html)
                self.assertIn('data-step-preset="50000"', html)

            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/runs", timeout=5) as resp:
                runs_data = json.loads(resp.read().decode("utf-8"))
                entry = next(r for r in runs_data["runs"] if r["name"] == "suite_model")
                self.assertEqual([s["name"] for s in entry["suite_details"]], ["det_fixed", "sto_fixed", "det_noop"])
                self.assertEqual([s["episodes"] for s in entry["suite_details"]], [1, 2, 2])

            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/evaluate-plan",
                data=json.dumps({"run": "suite_model", "suites": ["det_fixed"], "max_episode_steps": 50000, "progress": True}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                plan = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(plan["partial_evaluation"])
                self.assertTrue(plan["extended_evaluation"])
                self.assertEqual(plan["suites"], ["det_fixed"])
                self.assertEqual(plan["total_episodes"], 1)
                self.assertIn("--suite det_fixed", plan["command"])
                self.assertIn("--max-episode-steps 50000", plan["command"])
        finally:
            httpd.shutdown()
            httpd.server_close()
            S.RUNS_DIR = old_runs

    def test_pipeline_canonical_run_name_prevents_collisions_and_resolves_legacy_ppo_owner(self):
        # Two distinct BC->PPO pipeline runs with nested ppo/ directories
        pipe_a = os.path.join(self.runs, "pipe_alpha")
        pipe_b = os.path.join(self.runs, "pipe_beta")
        for pdir in (pipe_a, pipe_b):
            os.makedirs(pdir, exist_ok=True)
            with open(os.path.join(pdir, "pipeline_config.json"), "w", encoding="utf-8") as f:
                json.dump({"pipeline": {"objective": "score", "bc_samples": 30000}, "ppo": {"total_timesteps": 50000}}, f)
        ppo_a = make_run(pipe_a, "ppo", self.cfg)
        ppo_b = make_run(pipe_b, "ppo", self.cfg)

        # canonical_run_name uses the owning pipeline folder, not generic "ppo"
        self.assertEqual(R.canonical_run_name(ppo_a), "pipe_alpha")
        self.assertEqual(R.canonical_run_name(ppo_b), "pipe_beta")

        # Extended replays recorded from the two pipelines have distinct source.run and distinct non-colliding filenames
        metrics, _ = R.simulate(0, [0] * 25)
        ep = {"noop_start": 0, "actions": [0] * 25, "metrics": metrics,
              "telemetry": {"action_probs": [[0.2] * 5] * 25, "value": [0.0] * 25}}
        rep_a = R.replay_from_episode(ppo_a, self.cfg, ep, 0, 50000, "det_fixed", "index:0", max_episode_steps=25)
        rep_b = R.replay_from_episode(ppo_b, self.cfg, ep, 0, 50000, "det_fixed", "index:0", max_episode_steps=25)
        self.assertEqual(rep_a["source"]["run"], "pipe_alpha")
        self.assertEqual(rep_b["source"]["run"], "pipe_beta")
        fname_a = f"{rep_a['source']['run']}_{rep_a['source']['checkpoint']}_det_fixed_0_max25.json"
        fname_b = f"{rep_b['source']['run']}_{rep_b['source']['checkpoint']}_det_fixed_0_max25.json"
        self.assertNotEqual(fname_a, fname_b)

        # Even a legacy replay whose source.run was written as "ppo" resolves to pipe_alpha via source.training.from + extended eval_hash
        legacy_rep = copy.deepcopy(rep_a)
        legacy_rep["source"]["run"] = "ppo"
        legacy_rep["source"]["training"]["from"] = "runs/pipe_alpha/ppo/config.json"
        replay_dir = os.path.join(self.tmp, "web_replays")
        os.makedirs(replay_dir, exist_ok=True)
        R.write_verified_replay(legacy_rep, os.path.join(replay_dir, "ppo_final_det_fixed_0_max25.json"), index_if_web=False)
        R.add_to_index(replay_dir, "ppo_final_det_fixed_0_max25.json", R.auto_title(legacy_rep), R.LOCAL_INDEX)

        lib = L.Library(runs_dir=self.runs, replay_dir=replay_dir, reference_dir=os.path.join(self.tmp, "ref"))
        by_name = {e["name"]: e for e in lib.entries()}
        self.assertIn("pipe_alpha", by_name)
        self.assertEqual(len(by_name["pipe_alpha"]["replays"]), 1)
        owned = by_name["pipe_alpha"]["replays"][0]
        self.assertEqual(owned["owner_id"], "local:pipe_alpha")
        self.assertEqual(owned["owner_display_name"], by_name["pipe_alpha"]["display_name"])
        self.assertTrue(owned["extended_evaluation"])
        self.assertEqual(owned["max_episode_steps"], 25)
        self.assertIn("classification", owned)
        # pipe_beta does NOT falsely claim pipe_alpha's replay
        self.assertEqual(len(by_name["pipe_beta"]["replays"]), 0)

    def test_auto_title_concise_for_many_levels(self):
        rep = {
            "source": {"run": "pipe_alpha", "seed": 1, "timesteps": 51200, "checkpoint": "final",
                       "suite": "det_fixed", "episode": 0, "extended_evaluation": True, "max_episode_steps": 200000},
            "outcome": {"score": 406940, "levels_cleared": 156, "pellets_per_level": [244] * 156 + [198], "level_clear_ticks": [4993]},
        }
        title = R.auto_title(rep)
        self.assertIn("pipe_alpha", title)
        self.assertIn("extended 200,000 max steps", title)
        self.assertIn("406,940", title)
        self.assertIn("157 levels", title)
        self.assertLess(len(title), 220)


if __name__ == "__main__":
    unittest.main()
