"""Targeted unit tests for the four SkillForge-v2 reproducibility hardening fixes:
1. Software provenance snapshots (deduplication, uncommitted + untracked source capture, secret/artifact exclusions).
2. Teacher and behaviour cloning dataset validation (SHA-256, obs schema, array shapes/dtypes, capabilities, teacher/env/reward, incomplete historical metadata vs verified incompatibility).
3. Checkpoint and evaluation provenance (intermediate checkpoint identity in stored-lineage fast path, saved checkpoint vs in-memory policy evaluation provenance, normalization association).
4. Confirmatory evaluation independence (persistent seed ledger allocations/usage across restarts, freshness enforcement, reference checkpoint availability validation).
"""
import hashlib
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from skillforge import config as config_mod
from skillforge import evaluate as eval_mod
from skillforge import experiment_meta as exp_meta
from skillforge import hybrid_pipeline as HP
from skillforge import lineage as lineage_mod
from skillforge import normalization as norm_mod
from skillforge.discovery import config as dcfg
from skillforge.discovery import reference as ref_mod
from skillforge.discovery.evaluator import SkillEvaluator
from skillforge.discovery.ledger import LedgerError, SeedLedger


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class SoftwareProvenanceTests(unittest.TestCase):
    def _init_git_repo(self, td):
        subprocess.run(["git", "init"], cwd=td, check=True, capture_output=True)
        subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=td, check=True, capture_output=True)
        subprocess.run(["git", "config", "user.name", "Test User"], cwd=td, check=True, capture_output=True)
        os.makedirs(os.path.join(td, "skillforge"), exist_ok=True)
        with open(os.path.join(td, "skillforge", "mod.py"), "w", encoding="utf-8") as f:
            f.write("VALUE = 1\n")
        subprocess.run(["git", "add", "skillforge/mod.py"], cwd=td, check=True, capture_output=True)
        subprocess.run(["git", "commit", "-m", "initial"], cwd=td, check=True, capture_output=True)

    def test_dirty_untracked_deduplication_and_exclusions(self):
        with tempfile.TemporaryDirectory(prefix="sf_src_prov_") as td:
            self._init_git_repo(td)
            snap_root = os.path.join(td, "runs", "_source_snapshots")

            # Clean state
            p_clean = exp_meta.capture_source_provenance(root=td, snapshot_root=snap_root, persist=True)
            self.assertFalse(p_clean["git_dirty"])
            self.assertTrue(p_clean["persisted"])
            self.assertFalse(p_clean["deduplicated"])
            self.assertEqual(p_clean["modified_count"], 0)
            self.assertEqual(p_clean["untracked_count"], 0)

            # Second capture of identical clean state deduplicates
            p_clean2 = exp_meta.capture_source_provenance(root=td, snapshot_root=snap_root, persist=True)
            self.assertEqual(p_clean2["snapshot_sha256"], p_clean["snapshot_sha256"])
            self.assertTrue(p_clean2["deduplicated"])

            # Add modified tracked source, untracked source, AND excluded secrets/caches/weights/artifacts
            with open(os.path.join(td, "skillforge", "mod.py"), "w", encoding="utf-8") as f:
                f.write("VALUE = 2\n")
            with open(os.path.join(td, "skillforge", "new_helper.py"), "w", encoding="utf-8") as f:
                f.write("def helper():\n    return 42\n")
            with open(os.path.join(td, ".env"), "w", encoding="utf-8") as f:
                f.write("API_SECRET=supersecret\n")
            with open(os.path.join(td, "skillforge", "api_secret.py"), "w", encoding="utf-8") as f:
                f.write("KEY = 'do_not_capture'\n")
            with open(os.path.join(td, "skillforge", "weights.zip"), "wb") as f:
                f.write(b"fake-zip-model")
            os.makedirs(os.path.join(td, "runs", "exp1"), exist_ok=True)
            with open(os.path.join(td, "runs", "exp1", "artifact.json"), "w", encoding="utf-8") as f:
                f.write("{}")

            p_dirty = exp_meta.capture_source_provenance(root=td, snapshot_root=snap_root, persist=True)
            self.assertTrue(p_dirty["git_dirty"])
            self.assertNotEqual(p_dirty["snapshot_sha256"], p_clean["snapshot_sha256"])
            self.assertNotEqual(p_dirty["source_tree_sha256"], p_clean["source_tree_sha256"])
            self.assertEqual(p_dirty["modified_files"], ["skillforge/mod.py"])
            self.assertEqual(p_dirty["untracked_files"], ["skillforge/new_helper.py"])
            self.assertGreaterEqual(p_dirty["excluded_dirty_count"], 3)

            snap_dir = os.path.join(snap_root, p_dirty["snapshot_sha256"])
            self.assertTrue(os.path.isfile(os.path.join(snap_dir, "snapshot.json")))
            self.assertTrue(os.path.isfile(os.path.join(snap_dir, "working_tree.diff")))
            self.assertTrue(os.path.isfile(os.path.join(snap_dir, "files", "skillforge", "mod.py")))
            self.assertTrue(os.path.isfile(os.path.join(snap_dir, "files", "skillforge", "new_helper.py")))
            # Excluded files must NOT be copied or named in snapshot.json
            self.assertFalse(os.path.exists(os.path.join(snap_dir, "files", ".env")))
            self.assertFalse(os.path.exists(os.path.join(snap_dir, "files", "skillforge", "api_secret.py")))
            self.assertFalse(os.path.exists(os.path.join(snap_dir, "files", "skillforge", "weights.zip")))
            manifest_text = Path(snap_dir, "snapshot.json").read_text(encoding="utf-8")
            self.assertNotIn("api_secret.py", manifest_text)
            self.assertNotIn(".env", manifest_text)

            # Deduplication on dirty state
            p_dirty2 = exp_meta.capture_source_provenance(root=td, snapshot_root=snap_root, persist=True)
            self.assertEqual(p_dirty2["snapshot_sha256"], p_dirty["snapshot_sha256"])
            self.assertTrue(p_dirty2["deduplicated"])


class DatasetValidationTests(unittest.TestCase):
    def _make_valid_dataset(self, td, pcfg, validated, *, n=6, complete_meta=True, timers=False):
        demos_dir = os.path.join(td, "demos")
        os.makedirs(demos_dir, exist_ok=True)
        n_actions = validated["action_space_size"]
        n_caps = validated["n_capabilities"]
        obs_schema = HP.expected_observation_schema(pcfg)
        obs_arrays = {
            f"obs_{k}": np.zeros((n, *spec["shape"]), dtype=np.dtype(spec["dtype"]))
            for k, spec in obs_schema.items()
        }
        mask = np.ones((n, n_actions), dtype=bool)
        prim = np.zeros(n, dtype=np.int64)
        label = np.zeros(n, dtype=np.int64)
        cap_prims = np.zeros((n, n_caps), dtype=np.int8)
        reward = np.ones(n, dtype=np.float32)
        traj = np.array([0, 0, 0, 1, 1, 1][:n], dtype=np.int32)
        val = np.array([False, False, False, True, True, True][:n], dtype=bool)
        npz_path = os.path.join(demos_dir, "demos.npz")
        np.savez_compressed(
            npz_path,
            **obs_arrays,
            mask=mask,
            prim_planner=prim,
            label_priority=label,
            cap_prims=cap_prims,
            reward=reward,
            trajectory=traj,
            validation=val,
        )
        actual_sha = HP.sha256_file(npz_path)
        env_cfg = HP.build_env_config(pcfg, curriculum=False, for_ppo=False)
        if complete_meta:
            meta = {
                "schema": HP.PIPELINE_SCHEMA,
                "compatibility_schema": "skillforge-demos-compat/1",
                "collision_mode": validated["collision_mode"],
                "mask_mode": pcfg["pipeline"]["mask_mode"],
                "action_space_size": n_actions,
                "n_capabilities": n_caps,
                "pairs": n,
                "manifest_hash": validated["manifest_hash"],
                "capabilities": HP._expected_capability_entries(validated),
                "action_map": validated["space_metadata"]["action_map"],
                "features": {"timers": bool(timers), "observation_id": "features_v2"},
                "environment": {
                    "collision_mode": validated["collision_mode"],
                    "mask_mode": pcfg["pipeline"]["mask_mode"],
                    "frame_skip": int(env_cfg["env"]["frame_skip"]),
                    "max_episode_steps": int(env_cfg["env"]["max_episode_steps"]),
                    "native_library_sha256": validated["native_library_sha256"],
                },
                "objective": pcfg["pipeline"]["objective"],
                "reward": {"objective": env_cfg["reward"]["objective"], "weights": dict(env_cfg["reward"]["weights"])},
                "observation_schema": obs_schema,
                "planner": dict(pcfg["demos"]["planner"]),
                "teacher": {
                    "strategy": pcfg["demos"]["teacher"]["strategy"],
                    "priority_indices": list(validated["priority_indices"]),
                    "priority_labels": list(validated["priority_labels"]),
                },
                "demos_sha256": actual_sha,
            }
        else:
            # Older historical metadata: only manifest_hash, collision_mode, pairs
            meta = {
                "manifest_hash": validated["manifest_hash"],
                "collision_mode": validated["collision_mode"],
                "pairs": n,
            }
        with open(os.path.join(demos_dir, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        return demos_dir, meta

    def test_complete_incomplete_and_incompatible_datasets(self):
        from tests.test_hybrid_pipeline import _make_2cap_fixture

        with tempfile.TemporaryDirectory(prefix="sf_ds_val_") as td:
            lib_dir, manifest_path, _ = _make_2cap_fixture(td)
            pcfg = HP.load_pipeline_config()
            pcfg["hybrid"]["manifest"] = manifest_path
            pcfg["hybrid"]["library"] = lib_dir
            pcfg["hybrid"]["allow_non_production"] = True
            pcfg["hybrid"]["allow_experimental"] = "auto"
            pcfg["demos"]["teacher"]["priority"] = []
            validated = HP.validate_dependencies(pcfg, os.path.join(td, "out0"))

            # 1. Complete compatible dataset
            d_ok, _ = self._make_valid_dataset(os.path.join(td, "c1"), pcfg, validated, complete_meta=True)
            _, report_ok = HP.validate_demos_dataset(d_ok, pcfg, validated)
            self.assertEqual(report_ok["status"], "compatible")
            self.assertTrue(report_ok["sha256_verified"])
            self.assertEqual(report_ok["missing_metadata"], [])

            # 2. Incomplete historical metadata (arrays valid, older meta.json)
            d_hist, _ = self._make_valid_dataset(os.path.join(td, "c2"), pcfg, validated, complete_meta=False)
            _, report_hist = HP.validate_demos_dataset(d_hist, pcfg, validated)
            self.assertEqual(report_hist["status"], "compatible_incomplete_metadata")
            self.assertFalse(report_hist["sha256_verified"])
            self.assertIn("demos_sha256", report_hist["missing_metadata"])
            self.assertIn("reward.weights", report_hist["missing_metadata"])

            # 3. SHA-256 mismatch (corrupted / modified demos.npz)
            d_sha, meta_sha = self._make_valid_dataset(os.path.join(td, "c3"), pcfg, validated, complete_meta=True)
            meta_sha["demos_sha256"] = "a" * 64
            with open(os.path.join(d_sha, "meta.json"), "w", encoding="utf-8") as f:
                json.dump(meta_sha, f)
            with self.assertRaises(HP.PipelineStageError) as ctx_sha:
                HP.validate_demos_dataset(d_sha, pcfg, validated)
            self.assertIn("SHA-256 mismatch", str(ctx_sha.exception))

            # 4. Feature/observation schema mismatch (timers=True requested on non-timer dataset)
            pcfg_timers = HP._deep_merge(pcfg, {"pipeline": {"timers": True}})
            with self.assertRaises(HP.PipelineStageError) as ctx_obs:
                HP.validate_demos_dataset(d_ok, pcfg_timers, validated)
            self.assertIn("timers", str(ctx_obs.exception))

            # 5. Reward weights mismatch
            pcfg_rew = HP._deep_merge(pcfg, {"reward": {"weights": {"pellet": 99.0}}})
            with self.assertRaises(HP.PipelineStageError) as ctx_rew:
                HP.validate_demos_dataset(d_ok, pcfg_rew, validated)
            self.assertIn("reward weights", str(ctx_rew.exception))

            # 6. Teacher priority / ordering mismatch
            d_cap, meta_cap = self._make_valid_dataset(os.path.join(td, "c4"), pcfg, validated, complete_meta=True)
            meta_cap["capabilities"] = list(reversed(meta_cap["capabilities"]))
            with open(os.path.join(d_cap, "meta.json"), "w", encoding="utf-8") as f:
                json.dump(meta_cap, f)
            with self.assertRaises(HP.PipelineStageError) as ctx_cap:
                HP.validate_demos_dataset(d_cap, pcfg, validated)
            self.assertIn("capabilities", str(ctx_cap.exception))


class CheckpointAndEvalProvenanceTests(unittest.TestCase):
    def test_stored_lineage_fast_path_resolves_intermediate_checkpoint_and_normalization(self):
        with tempfile.TemporaryDirectory(prefix="sf_ckpt_prov_") as td:
            run_dir = os.path.join(td, "run_a")
            ckpt_dir = os.path.join(run_dir, "checkpoints")
            os.makedirs(ckpt_dir, exist_ok=True)
            cfg = config_mod.load_config()
            with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
                json.dump(cfg, f)

            final_bytes = b"final-model-bytes"
            ckpt_bytes = b"checkpoint-50000-bytes"
            final_norm_bytes = b"final-norm"
            ckpt_norm_bytes = b"ckpt-50000-norm"
            Path(run_dir, "model.zip").write_bytes(final_bytes)
            Path(run_dir, "model_vecnormalize.pkl").write_bytes(final_norm_bytes)
            Path(ckpt_dir, "model_50000_steps.zip").write_bytes(ckpt_bytes)
            Path(ckpt_dir, "model_vecnormalize_50000_steps.pkl").write_bytes(ckpt_norm_bytes)
            with open(os.path.join(run_dir, "train_summary.json"), "w", encoding="utf-8") as f:
                json.dump({"total_timesteps": 100000}, f)

            stored_lin = lineage_mod.for_training_cfg(cfg, run_dir, current_steps=100000, root=td)
            with open(os.path.join(run_dir, "meta.json"), "w", encoding="utf-8") as f:
                json.dump({"lineage": stored_lin, "training_hash": config_mod.training_hash(cfg), "eval_hash": config_mod.eval_hash(cfg)}, f)

            # Querying intermediate saved checkpoint 50000 via stored-lineage fast path
            lin_50k = lineage_mod.for_run(run_dir, checkpoint=50000, root=td, prefer_stored=True)
            st_50k = lin_50k["stages"][-1]
            self.assertEqual(st_50k["checkpoint"], 50000)
            self.assertEqual(st_50k["ppo_steps"], 50000)
            self.assertEqual(st_50k["model_file"], "run_a/checkpoints/model_50000_steps.zip")
            self.assertEqual(st_50k["model_sha256"], _sha256_bytes(ckpt_bytes))
            self.assertNotEqual(st_50k["model_sha256"], _sha256_bytes(final_bytes))
            self.assertEqual(st_50k["normalization"]["file"], "run_a/checkpoints/model_vecnormalize_50000_steps.pkl")
            self.assertEqual(st_50k["normalization"]["sha256"], _sha256_bytes(ckpt_norm_bytes))

            # Querying an unsaved intermediate step 25000 must NOT retain model.zip path or hash
            lin_25k = lineage_mod.for_run(run_dir, checkpoint=25000, root=td, prefer_stored=True)
            st_25k = lin_25k["stages"][-1]
            self.assertEqual(st_25k["checkpoint"], 25000)
            self.assertIsNone(st_25k["model_file"])
            self.assertIsNone(st_25k["model_sha256"])
            self.assertNotIn("normalization", st_25k)

            # Saved vs unsaved in-memory evaluation provenance
            mp_saved = eval_mod.checkpoint_provenance(run_dir, checkpoint=50000, root=td)
            self.assertEqual(mp_saved["policy_source"], "saved_checkpoint")
            self.assertEqual(mp_saved["model_sha256"], _sha256_bytes(ckpt_bytes))
            self.assertEqual(mp_saved["normalization"]["sha256"], _sha256_bytes(ckpt_norm_bytes))

            mp_inmem = eval_mod.checkpoint_provenance(run_dir, checkpoint=25000, root=td)
            self.assertEqual(mp_inmem["policy_source"], "in_memory_policy")
            self.assertIsNone(mp_inmem["model_file"])
            self.assertIsNone(mp_inmem["model_sha256"])
            self.assertIsNone(mp_inmem["normalization"])

            # aggregate_for must reject mismatched model_sha256 or in-memory policy when checking a saved checkpoint
            suite_name = cfg["eval"]["suites"][0]["name"]
            fake_evals = [
                {
                    "label": "50000",
                    "timesteps": 50000,
                    "eval_hash": config_mod.eval_hash(cfg),
                    "model_provenance": {"policy_source": "saved_checkpoint", "model_sha256": _sha256_bytes(final_bytes)},
                    "suites": {suite_name: {"summary": {"episodes": 5, "completion_rate": 0.0}}},
                },
                {
                    "label": "final",
                    "timesteps": 100000,
                    "eval_hash": config_mod.eval_hash(cfg),
                    "model_provenance": {"policy_source": "in_memory_policy", "model_sha256": None},
                    "suites": {suite_name: {"summary": {"episodes": 5, "completion_rate": 0.0}}},
                },
            ]
            with open(os.path.join(run_dir, "evals.jsonl"), "w", encoding="utf-8") as f:
                for row in fake_evals:
                    f.write(json.dumps(row) + "\n")

            agg_mismatch, reason_mismatch = exp_meta.aggregate_for(
                run_dir, 50000, suite_name, expected_model_sha256=_sha256_bytes(ckpt_bytes)
            )
            self.assertIsNone(agg_mismatch)
            self.assertIn("differs from checkpoint", reason_mismatch)

            agg_inmem, reason_inmem = exp_meta.aggregate_for(
                run_dir, "final", suite_name, expected_model_sha256=_sha256_bytes(final_bytes)
            )
            self.assertIsNone(agg_inmem)
            self.assertIn("in-memory policy", reason_inmem)


class ConfirmatoryEvaluationIndependenceTests(unittest.TestCase):
    def test_seed_ledger_allocations_and_usage_persist_across_restarts(self):
        with tempfile.TemporaryDirectory(prefix="sf_ledger_") as td:
            ledger_path = os.path.join(td, "seed_ledger.json")
            ledger1 = SeedLedger(ledger_path)
            ledger1.ensure_initialized()
            self.assertTrue(os.path.isfile(ledger_path))
            self.assertEqual(ledger1.used_seeds(), [])

            prior = ledger1.allocate([9811, 9812], owner="cand_a", protocol="ppo_relative", protocol_hash="ph1", stage="heldout_pcf")
            self.assertEqual(prior, {"9811": [], "9812": []})
            ledger1.record(9811, "cand_a", "ppo_relative", "ph1", "heldout_pcf")

            # New SeedLedger instance simulates restart / separate process
            ledger2 = SeedLedger(ledger_path)
            self.assertEqual(ledger2.used_seeds(), [9811, 9812])
            self.assertTrue(ledger2.is_fresh(9811, sha256="cand_a"))
            self.assertFalse(ledger2.is_fresh(9811, sha256="cand_b"))
            self.assertFalse(ledger2.is_fresh(9812, sha256="cand_b"))
            self.assertEqual(ledger2.others(9811, "cand_b"), ["cand_a"])

            # Corrupted ledger raises LedgerError rather than silently wiping history
            Path(ledger_path).write_text("{not valid json", encoding="utf-8")
            with self.assertRaises(LedgerError):
                SeedLedger(ledger_path).uses(9811)

    def test_evaluator_marks_reused_confirmatory_seeds_not_fresh_and_exploratory(self):
        with tempfile.TemporaryDirectory(prefix="sf_ev_ind_") as td:
            ledger_path = os.path.join(td, "seed_ledger.json")
            cfg = dcfg.resolve({
                "acceptance": {"mode": "specialist"},
                "evaluation": {"seed_ledger": ledger_path, "specialist": {"confirm_seed": 8901}},
            })
            ev1 = SkillEvaluator(cfg)
            proto1 = ev1._protocol(source_sha256="sha_cand_1")
            self.assertTrue(proto1["confirm_seed_fresh"])
            self.assertEqual(proto1["evidence_level"], "confirmatory")
            rep1 = {"protocol": proto1}
            ev1._use_seeds(rep1, [8901], "sha_cand_1", "heldout_cf")
            self.assertTrue(rep1["protocol"]["confirm_seed_fresh"])
            self.assertEqual(rep1["protocol"]["evidence_level"], "confirmatory")

            # Restarted evaluator with a second candidate must see seed 8901 as NOT fresh and exploratory
            ev2 = SkillEvaluator(cfg)
            proto2 = ev2._protocol(source_sha256="sha_cand_2")
            self.assertFalse(proto2["confirm_seed_fresh"])
            self.assertTrue(proto2["evidence_level"].startswith("exploratory"))
            rep2 = {"protocol": proto2}
            ev2._use_seeds(rep2, [8901], "sha_cand_2", "heldout_cf")
            self.assertFalse(rep2["protocol"]["confirm_seed_fresh"])
            self.assertTrue(rep2["protocol"]["evidence_level"].startswith("exploratory"))

    def test_reference_availability_validation_never_substitutes_missing_models(self):
        with tempfile.TemporaryDirectory(prefix="sf_ref_avail_") as td:
            run_dir = os.path.join(td, "ref_ok")
            os.makedirs(run_dir)
            model_bytes = b"reference-model-zip"
            Path(run_dir, "model.zip").write_bytes(model_bytes)
            with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
                json.dump(config_mod.load_config(), f)

            specs = [
                {"name": "ok_ref", "run": run_dir, "sha256": _sha256_bytes(model_bytes)},
                {"name": "missing_ref", "run": os.path.join(td, "does_not_exist"), "sha256": "b" * 64},
                {"name": "bad_sha_ref", "run": run_dir, "sha256": "c" * 64},
            ]
            res = ref_mod.validate_references(specs)
            self.assertFalse(res["all_available"])
            by_name = {r["name"]: r for r in res["references"]}
            self.assertTrue(by_name["ok_ref"]["available"])
            self.assertTrue(by_name["ok_ref"]["sha256_verified"])
            self.assertFalse(by_name["missing_ref"]["available"])
            self.assertEqual(by_name["missing_ref"]["status"], "missing_model")
            self.assertIsNone(by_name["missing_ref"]["model_sha256"])
            self.assertFalse(by_name["bad_sha_ref"]["available"])
            self.assertEqual(by_name["bad_sha_ref"]["status"], "sha256_mismatch")
            self.assertFalse(by_name["bad_sha_ref"]["sha256_verified"])


if __name__ == "__main__":
    unittest.main()
