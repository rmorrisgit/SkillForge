"""Targeted unit tests for P1 research artifact persistence improvements:
1. Incremental LLM discovery call persistence & structured-output schema capture + crash recovery.
2. Repeated standalone evaluation persistence with unique IDs & Lab catalogue integration.
3. Repeated heatmap persistence without overwriting + provenance/generation settings.
4. Experiment & hybrid pipeline lifecycle persistence + Lab discoverability of interrupted pre-PPO pipelines.
5. P0 follow-up: legacy dataset verification status, export sanitization of local source snapshots, SeedLedger concurrency lock.
"""
import io
import json
import os
import tempfile
import threading
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from lab import discovery as lab_discovery
from lab import library as lab_library
from lab import server as lab_server
from skillforge import config as config_mod
from skillforge import evaluate as eval_mod
from skillforge import heatmap as heatmap_mod
from skillforge import hybrid_pipeline as HP
from skillforge import lifecycle as lifecycle_mod
from skillforge.discovery.ledger import SeedLedger
from skillforge.discovery.llm import Agents, CallRecorder, MockProvider, load_calls


class IncrementalLLMPersistenceTests(unittest.TestCase):
    def test_incremental_jsonl_schema_and_crash_recovery(self):
        with tempfile.TemporaryDirectory(prefix="sf_llm_p1_") as td:
            jsonl_path = os.path.join(td, "llm_calls.jsonl")
            recorder = CallRecorder(jsonl_path)
            provider = MockProvider({"programmer": ['{"source": "def skill(s): return None"}']})
            settings = {
                "programmer": {
                    "role": "programmer", "endpoint": "http://127.0.0.1:11434", "model": "mock-model",
                    "temperature": 0.2, "num_ctx": 4096, "max_tokens": 512, "seed": 7,
                    "timeout_s": 30.0, "max_retries": 0, "keep_alive": "0",
                }
            }
            agents = Agents(provider=provider, settings=settings, recorder=recorder)
            schema = {"type": "object", "properties": {"source": {"type": "string"}}, "required": ["source"]}
            reply = agents.invoke(
                "programmer",
                [{"role": "user", "content": "write a skill"}],
                meta={"candidate": "0_v1"},
                options={"seed": 42, "schema": schema},
            )
            self.assertIn("def skill", reply)
            recorder.annotate(0, ok=True, problems=[], parsed={"source": "def skill(s): return None"})

            # Simulate unexpected termination: NO llm_calls.json written, plus a truncated trailing line in llm_calls.jsonl
            self.assertFalse(os.path.exists(os.path.join(td, "llm_calls.json")))
            with open(jsonl_path, "a", encoding="utf-8") as f:
                f.write('{"call_index": 1, "truncated": ')

            recovered = load_calls(td)
            self.assertEqual(len(recovered), 1)
            c0 = recovered[0]
            self.assertEqual(c0["call_index"], 0)
            self.assertEqual(c0["schema"], schema)
            self.assertTrue(c0["schema_sha256"])
            self.assertTrue(c0["structured"])
            self.assertEqual(c0["seed"], 42)
            self.assertTrue(c0["parse"]["ok"])

            # Lab discovery summary reads recovered calls seamlessly
            summary = lab_discovery.llm_call_summary(td)
            self.assertEqual(summary["programmer"]["calls"], 1)


class EvaluationAndHeatmapPersistenceTests(unittest.TestCase):
    def test_repeated_standalone_evaluations_preserve_history_and_appear_in_lab(self):
        with tempfile.TemporaryDirectory(prefix="sf_eval_p1_") as td:
            runs_dir = os.path.join(td, "runs")
            run_dir = os.path.join(runs_dir, "demo_run")
            os.makedirs(run_dir)
            cfg = config_mod.load_config()
            with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
                json.dump(cfg, f)
            Path(run_dir, "model.zip").write_bytes(b"model-zip-content")
            with open(os.path.join(run_dir, "meta.json"), "w", encoding="utf-8") as f:
                json.dump({"training_hash": config_mod.training_hash(cfg), "eval_hash": config_mod.eval_hash(cfg)}, f)

            mp = eval_mod.checkpoint_provenance(run_dir, checkpoint=None, root=td)
            fake_results = {"det_fixed": {"summary": {"episodes": 1, "score": {"mean": 100}}, "episodes": [{"score": 100}]}}

            rec1 = eval_mod.record(cfg, "ppo", fake_results, label="final", timesteps=1000, model_provenance=mp)
            p1 = eval_mod.standalone_eval_path(run_dir, "eval_final", rec1["evaluation_id"])
            eval_mod.write_new(p1, rec1)

            rec2 = eval_mod.record(cfg, "ppo", fake_results, label="final", timesteps=1000, model_provenance=mp)
            p2 = eval_mod.standalone_eval_path(run_dir, "eval_final", rec2["evaluation_id"])
            eval_mod.write_new(p2, rec2)

            self.assertNotEqual(p1, p2)
            self.assertNotEqual(rec1["evaluation_id"], rec2["evaluation_id"])
            self.assertEqual(os.path.basename(p1), "eval_final.json")
            self.assertTrue(os.path.basename(p2).startswith("eval_final__"))

            listed = eval_mod.list_standalone_evaluations(run_dir)
            self.assertEqual(len(listed), 2)
            self.assertEqual({r["evaluation_id"] for r in listed}, {rec1["evaluation_id"], rec2["evaluation_id"]})

            # Lab Library surfaces both standalone evaluations
            lib = lab_library.Library(runs_dir=runs_dir, reference_dir=os.path.join(td, "ref"))
            entries = lib.local()
            self.assertEqual(len(entries), 1)
            self.assertEqual(entries[0]["artifacts"]["standalone_evaluations"], 2)
            self.assertEqual(len(entries[0]["standalone_evaluations"]), 2)

    def test_repeated_heatmap_output_paths_never_overwrite(self):
        with tempfile.TemporaryDirectory(prefix="sf_hm_p1_") as td:
            rec1 = {"policy": "final", "suite": "sto_fixed", "episodes": 30, "heatmap_id": heatmap_mod.new_heatmap_id()}
            p1 = heatmap_mod.output_path(td, rec1)
            os.makedirs(os.path.dirname(p1), exist_ok=True)
            Path(p1).write_text("{}", encoding="utf-8")

            rec2 = {"policy": "final", "suite": "sto_fixed", "episodes": 30, "heatmap_id": heatmap_mod.new_heatmap_id()}
            p2 = heatmap_mod.output_path(td, rec2)
            self.assertNotEqual(p1, p2)
            self.assertEqual(os.path.basename(p1), "final__sto_fixed__30ep.json")
            self.assertTrue(os.path.basename(p2).startswith("final__sto_fixed__30ep__"))
            self.assertTrue(lab_server.HEATMAP_FILE_RE.match(os.path.basename(p2)))


class LifecycleAndFollowupTests(unittest.TestCase):
    def test_interrupted_pre_ppo_hybrid_pipeline_discoverable_and_distinguished_from_running(self):
        with tempfile.TemporaryDirectory(prefix="sf_lc_p1_") as td:
            runs_dir = os.path.join(td, "runs")
            pipe_dir = os.path.join(runs_dir, "interrupted_pipe")
            os.makedirs(os.path.join(pipe_dir, "demos"), exist_ok=True)
            pcfg = HP._default_pipeline_config()
            with open(os.path.join(pipe_dir, "pipeline_config.json"), "w", encoding="utf-8") as f:
                json.dump(pcfg, f)
            Path(pipe_dir, "demos", "meta.json").write_text('{"pairs": 10}', encoding="utf-8")

            # Simulate a crashed process: lifecycle says running with a dead PID
            lifecycle_mod.write_state(pipe_dir, kind="hybrid_pipeline", status="running", stage="bc", pid=99999999)

            # Without active Lab job and with dead PID, effective_state reconciles to 'interrupted'
            eff = lifecycle_mod.effective_state(pipe_dir, is_active_job=False, has_summary=False)
            self.assertEqual(eff["status"], "interrupted")
            self.assertTrue(eff["reconciled_interrupted"])
            self.assertEqual(eff["stages"]["bc"]["status"], "interrupted")

            # Lab Library discovers the pre-PPO interrupted pipeline and exposes its artifacts & status
            lib = lab_library.Library(runs_dir=runs_dir, reference_dir=os.path.join(td, "ref"))
            entries = lib.local()
            self.assertEqual(len(entries), 1)
            self.assertEqual(entries[0]["name"], "interrupted_pipe")
            self.assertEqual(entries[0]["status"], "interrupted")
            self.assertEqual(entries[0]["lifecycle"]["stage"], "bc")
            self.assertTrue(any(f["name"] == "demos/meta.json" for f in entries[0]["artifacts"]["files"]))

            # Lab server local_run_names and run_info also discover it
            with mock.patch.object(lab_server, "RUNS_DIR", runs_dir), \
                 mock.patch.object(lab_server, "PUBLIC_MODE", False):
                self.assertIn("interrupted_pipe", lab_server.local_run_names())
                self.assertEqual(lab_server.run_status("interrupted_pipe"), "interrupted")

    def test_p0_followup_legacy_dataset_flag_export_sanitization_and_ledger_concurrency(self):
        from tests.test_hybrid_pipeline import _make_2cap_fixture
        from tests.test_reproducibility_fixes import DatasetValidationTests

        with tempfile.TemporaryDirectory(prefix="sf_p0f_") as td:
            # 1. Legacy dataset is explicitly marked NOT fully_verified
            lib_dir, manifest_path, _ = _make_2cap_fixture(td)
            pcfg = HP.load_pipeline_config()
            pcfg["hybrid"]["manifest"] = manifest_path
            pcfg["hybrid"]["library"] = lib_dir
            pcfg["hybrid"]["allow_non_production"] = True
            pcfg["hybrid"]["allow_experimental"] = "auto"
            pcfg["demos"]["teacher"]["priority"] = []
            validated = HP.validate_dependencies(pcfg, os.path.join(td, "out0"))

            helper = DatasetValidationTests()
            d_legacy, _ = helper._make_valid_dataset(os.path.join(td, "leg"), pcfg, validated, complete_meta=False)
            _, rep_leg = HP.validate_demos_dataset(d_legacy, pcfg, validated)
            self.assertFalse(rep_leg["fully_verified"])
            self.assertIn("verification_warning", rep_leg)

            # 2. Export package strips local source_provenance snapshot_dir and dirty file lists
            runs_dir = os.path.join(td, "runs")
            run_dir = os.path.join(runs_dir, "exp_export")
            os.makedirs(run_dir)
            cfg = config_mod.load_config()
            with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
                json.dump(cfg, f)
            with open(os.path.join(run_dir, "meta.json"), "w", encoding="utf-8") as f:
                json.dump({
                    "training_hash": config_mod.training_hash(cfg),
                    "eval_hash": config_mod.eval_hash(cfg),
                    "source_snapshot_sha256": "abc123",
                    "source_provenance": {
                        "snapshot_dir": "runs/_source_snapshots/abc123",
                        "modified_files": ["skillforge/secret_wip.py"],
                        "untracked_files": ["skillforge/untracked.py"],
                        "source_tree_sha256": "def456",
                    },
                }, f)
            lib = lab_library.Library(runs_dir=runs_dir, reference_dir=os.path.join(td, "ref"))
            buf = io.BytesIO()
            lib.export_package("local:exp_export", buf, include_models=False, include_evaluations=False, include_capabilities=False)
            buf.seek(0)
            with zipfile.ZipFile(buf, "r") as zf:
                exported_meta = json.loads(zf.read("meta.json").decode("utf-8"))
                self.assertNotIn("snapshot_dir", exported_meta["source_provenance"])
                self.assertNotIn("modified_files", exported_meta["source_provenance"])
                self.assertNotIn("untracked_files", exported_meta["source_provenance"])
                self.assertFalse(exported_meta["source_provenance"]["snapshot_exported"])
                self.assertEqual(exported_meta["source_snapshot_sha256"], "abc123")

            # 3. SeedLedger concurrent writes under lock do not lose entries
            ledger_path = os.path.join(td, "concurrent_ledger.json")
            ledger = SeedLedger(ledger_path)
            errors = []

            def worker(idx):
                try:
                    ledger.allocate([9900 + idx], owner=f"cand_{idx}", protocol="ppo_relative", protocol_hash="ph", stage="heldout_pcf")
                    ledger.record(9900 + idx, f"cand_{idx}", "ppo_relative", "ph", "heldout_pcf")
                except Exception as exc:
                    errors.append(exc)

            threads = [threading.Thread(target=worker, args=(i,)) for i in range(10)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            self.assertEqual(errors, [])
            self.assertEqual(len(ledger.used_seeds()), 10)


class RemediationRegressionTests(unittest.TestCase):
    def test_c1_standalone_evaluations_export_import_roundtrip_and_validation(self):
        with tempfile.TemporaryDirectory() as td:
            runs_dir = os.path.join(td, "runs")
            run_dir = os.path.join(runs_dir, "exp_eval_rt")
            os.makedirs(run_dir)
            cfg = config_mod.load_config()
            with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
                json.dump(cfg, f)
            with open(os.path.join(run_dir, "meta.json"), "w", encoding="utf-8") as f:
                json.dump({
                    "training_hash": config_mod.training_hash(cfg),
                    "eval_hash": config_mod.eval_hash(cfg),
                }, f)
            # Legacy eval_final.json plus two uniquely identified standalone evaluations
            eval_specs = [
                ("eval_final.json", "legacy_final", "final", 1200),
                ("eval_final__20261220-120001_aaaa1111.json", "20261220-120001_aaaa1111", "final", 1300),
                ("eval_50000__20261220-120500_bbbb2222.json", "20261220-120500_bbbb2222", "50000", 1100),
            ]
            for fname, eid, label, score in eval_specs:
                rec = eval_mod.record(
                    cfg, "ppo",
                    {"det_fixed": {"summary": {"episodes": 1, "score": {"mean": score, "std": 0.0, "max": score}, "completion_rate": 0.0}}},
                    label=label, timesteps=1024, evaluation_id=eid,
                )
                with open(os.path.join(run_dir, fname), "w", encoding="utf-8") as f:
                    json.dump(rec, f)

            lib = lab_library.Library(runs_dir=runs_dir, reference_dir=os.path.join(td, "ref"))
            buf = io.BytesIO()
            manifest = lib.export_package("local:exp_eval_rt", buf, include_models=False, include_evaluations=True, include_capabilities=False)
            for fname, _, _, _ in eval_specs:
                self.assertIn(fname, manifest["files"])

            # Round-trip import succeeds and preserves all three standalone evaluations
            imported = lib.import_package(buf.getvalue())
            detail = lib.get(imported["id"])
            imported_files = {ev["file"] for ev in detail["standalone_evaluations"]}
            self.assertEqual(imported_files, {fname for fname, _, _, _ in eval_specs})

            # Malformed standalone evaluation JSON (missing suites) is rejected on import
            bad_buf = io.BytesIO()
            with zipfile.ZipFile(io.BytesIO(buf.getvalue()), "r") as src_zf, zipfile.ZipFile(bad_buf, "w", zipfile.ZIP_DEFLATED) as dst_zf:
                m = json.loads(src_zf.read("manifest.json").decode("utf-8"))
                bad_bytes = json.dumps({"label": "final"}).encode("utf-8")
                import hashlib
                m["files"]["eval_final.json"] = {"sha256": hashlib.sha256(bad_bytes).hexdigest(), "size": len(bad_bytes)}
                for info in src_zf.infolist():
                    if info.filename == "manifest.json":
                        dst_zf.writestr("manifest.json", json.dumps(m, indent=2).encode("utf-8"))
                    elif info.filename == "eval_final.json":
                        dst_zf.writestr("eval_final.json", bad_bytes)
                    else:
                        dst_zf.writestr(info.filename, src_zf.read(info.filename))
            with self.assertRaises(lab_library.LibraryError):
                lib.import_package(bad_buf.getvalue())

    def test_c2_stdlib_llm_calls_loader_crash_tolerant(self):
        from skillforge.llm_calls import load_calls

        with tempfile.TemporaryDirectory() as td:
            with open(os.path.join(td, "llm_calls.jsonl"), "w", encoding="utf-8") as f:
                f.write(json.dumps({"call_index": 0, "role": "programmer", "response": "ok"}) + "\n")
                f.write(json.dumps({"_patch": True, "call_index": 0, "parse": {"ok": True}}) + "\n")
                f.write('{"call_index": 1, "truncated": ')
            calls = load_calls(td)
            self.assertEqual(len(calls), 1)
            self.assertTrue(calls[0]["parse"]["ok"])

    def test_r1_normalization_restore_portable_paths_local_and_external(self):
        from skillforge import normalization
        from skillforge.envs import make_training_env

        cfg = config_mod.load_config(None, ["train.n_envs=1", "train.total_timesteps=32"])
        # 1. External absolute path (outside repo ROOT)
        with tempfile.TemporaryDirectory() as td:
            model_path = os.path.join(td, "model.zip")
            with open(os.path.join(td, "config.json"), "w", encoding="utf-8") as f:
                json.dump(cfg, f)
            venv_src = make_training_env(cfg)
            try:
                venv_src.save(str(normalization.path_for_model(model_path)))
            finally:
                venv_src.close()

            venv_dst = make_training_env(cfg)
            try:
                res = normalization.restore(venv_dst, os.path.abspath(model_path), cfg)
            finally:
                venv_dst.close()
            self.assertEqual(res["status"], "restored")
            self.assertEqual(res["source"], "<outside the repository>/model_vecnormalize.pkl")
            self.assertEqual(res["source_model"], "<outside the repository>/model.zip")
            self.assertNotIn(":", res["source"])
            self.assertNotIn(":", res["source_model"])
            self.assertEqual(len(res["source_sha256"]), 64)

        # 2. Repository-local absolute path resolves to repo-relative POSIX path
        repo_runs = os.path.join(config_mod.ROOT, "runs")
        os.makedirs(repo_runs, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=repo_runs, prefix="_tmp_norm_r1_") as td_repo:
            ckpt_dir = os.path.join(td_repo, "checkpoints")
            os.makedirs(ckpt_dir)
            model_path = os.path.join(ckpt_dir, "model_64_steps.zip")
            with open(os.path.join(td_repo, "config.json"), "w", encoding="utf-8") as f:
                json.dump(cfg, f)
            venv_src = make_training_env(cfg)
            try:
                venv_src.save(str(normalization.path_for_model(model_path)))
            finally:
                venv_src.close()

            venv_dst = make_training_env(cfg)
            try:
                res = normalization.restore(venv_dst, os.path.abspath(model_path), cfg)
            finally:
                venv_dst.close()
            self.assertEqual(res["status"], "restored")
            self.assertTrue(res["source"].startswith("runs/_tmp_norm_r1_"))
            self.assertTrue(res["source"].endswith("/checkpoints/model_vecnormalize_64_steps.pkl"))
            self.assertTrue(res["source_model"].startswith("runs/_tmp_norm_r1_"))
            self.assertTrue(res["source_model"].endswith("/checkpoints/model_64_steps.zip"))
            self.assertNotIn("\\", res["source"])
            self.assertNotIn(":", res["source"])

    def test_r2_export_run_includes_llm_calls_for_completed_and_interrupted(self):
        from lab import skills as skills_mod

        with tempfile.TemporaryDirectory() as td:
            runs_dir = os.path.join(td, "runs")
            # Interrupted run: only llm_calls.jsonl exists
            interrupted = os.path.join(runs_dir, "disc_interrupted")
            os.makedirs(os.path.join(interrupted, "candidates"))
            with open(os.path.join(interrupted, "run.json"), "w", encoding="utf-8") as f:
                json.dump({"run_id": "disc_interrupted", "config": {}}, f)
            with open(os.path.join(interrupted, "llm_calls.jsonl"), "w", encoding="utf-8") as f:
                f.write(json.dumps({"call_index": 0, "role": "programmer", "ok": True}) + "\n")

            # Completed run: llm_calls.json exists
            completed = os.path.join(runs_dir, "disc_completed")
            os.makedirs(os.path.join(completed, "candidates"))
            with open(os.path.join(completed, "run.json"), "w", encoding="utf-8") as f:
                json.dump({"run_id": "disc_completed", "config": {}}, f)
            with open(os.path.join(completed, "llm_calls.json"), "w", encoding="utf-8") as f:
                json.dump([{"call_index": 0, "role": "programmer", "ok": True}], f)

            cat = skills_mod.Catalogue(runs_dir=runs_dir)
            for name, expected_member in (("disc_interrupted", "llm_calls.jsonl"), ("disc_completed", "llm_calls.json")):
                buf_yes = io.BytesIO()
                cat.export_run(name, buf_yes, include_llm_calls=True)
                with zipfile.ZipFile(io.BytesIO(buf_yes.getvalue()), "r") as zf:
                    self.assertIn(expected_member, zf.namelist())
                    origin = json.loads(zf.read("import_origin.json").decode("utf-8"))
                    self.assertTrue(origin["includes_llm_calls"])

                buf_no = io.BytesIO()
                cat.export_run(name, buf_no, include_llm_calls=False)
                with zipfile.ZipFile(io.BytesIO(buf_no.getvalue()), "r") as zf:
                    self.assertNotIn(expected_member, zf.namelist())
                    origin = json.loads(zf.read("import_origin.json").decode("utf-8"))
                    self.assertFalse(origin["includes_llm_calls"])

    def test_r3_train_closes_resources_without_masking_exception(self):
        from unittest import mock
        from skillforge import train as train_mod

        cfg = config_mod.load_config(None, ["train.n_envs=1", "train.total_timesteps=32", "ppo.n_steps=16", "ppo.batch_size=16"])
        for exc_cls, expected_status in ((RuntimeError, "failed"), (KeyboardInterrupt, "cancelled")):
            with tempfile.TemporaryDirectory() as td:
                run_dir = os.path.join(td, f"run_{expected_status}")
                closed = {"logger": False, "venv": False}
                orig_make_env = train_mod.make_training_env

                def tracked_env(*args, **kwargs):
                    venv = orig_make_env(*args, **kwargs)
                    orig_close = venv.close

                    def _close():
                        closed["venv"] = True
                        return orig_close()

                    venv.close = _close
                    return venv

                def boom(self, *args, **kwargs):
                    orig_log_close = self.logger.close

                    def _lclose():
                        closed["logger"] = True
                        return orig_log_close()

                    self.logger.close = _lclose
                    raise exc_cls("synthetic failure")

                algo_cls = train_mod.algorithm(cfg)
                with mock.patch.object(train_mod, "make_training_env", side_effect=tracked_env), \
                        mock.patch.object(algo_cls, "learn", new=boom):
                    with self.assertRaises(exc_cls):
                        train_mod.train(cfg, run_dir)

                self.assertTrue(closed["logger"], f"logger not closed on {expected_status}")
                self.assertTrue(closed["venv"], f"venv not closed on {expected_status}")
                lc = lifecycle_mod.effective_state(run_dir)
                self.assertEqual(lc["status"], expected_status)

    def test_concurrent_model_renaming_preserves_all_updates(self):
        with tempfile.TemporaryDirectory() as td:
            runs_dir = os.path.join(td, "runs")
            cfg = config_mod.load_config()
            names = [f"model_r_{i}" for i in range(8)]
            for n in names:
                d = os.path.join(runs_dir, n)
                os.makedirs(d)
                with open(os.path.join(d, "config.json"), "w", encoding="utf-8") as f:
                    json.dump(cfg, f)
                with open(os.path.join(d, "meta.json"), "w", encoding="utf-8") as f:
                    json.dump({"training_hash": config_mod.training_hash(cfg), "eval_hash": config_mod.eval_hash(cfg)}, f)

            lib = lab_library.Library(runs_dir=runs_dir, reference_dir=os.path.join(td, "ref"))
            errors = []

            def rename_worker(n, idx):
                try:
                    lib.set_custom_name(f"local:{n}", f"Custom Model {idx}")
                except Exception as exc:
                    errors.append(exc)

            threads = [threading.Thread(target=rename_worker, args=(n, i)) for i, n in enumerate(names)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

            self.assertEqual(errors, [])
            saved = lib.custom_names()
            for i, n in enumerate(names):
                self.assertEqual(saved.get(f"local:{n}", {}).get("name"), f"Custom Model {i}")
            lab_dir = os.path.dirname(lib.names_path())
            leftovers = [f for f in os.listdir(lab_dir) if ".tmp." in f]
            self.assertEqual(leftovers, [])


if __name__ == "__main__":
    unittest.main()
