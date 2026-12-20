"""Regression and end-to-end smoke tests for the consolidated Hybrid BC -> PPO pipeline
(`skillforge/hybrid_pipeline.py` and `configs/hybrid_bc_ppo_strict_v2.toml`).

Covers:
  - Reference configuration parity with strict_v2_a2_joint_auxprim_15k_50k (including training/eval hashes)
  - Generalization across arbitrary capability counts (1, 2, 3, 4 capabilities) and teacher priority formats
  - Upfront dependency validation and stage-specific error messages
  - Absence of legacy BC model dependencies
  - Small end-to-end smoke test (2 capabilities / Discrete(7), demos -> joint BC -> PPO -> eval -> save,
    plus --demos-dir reuse) verifying artifact hashes, capability provenance, and skillforge-lineage/1
    separation of BC samples from PPO environment steps.
"""
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from skillforge import config as config_mod
from skillforge import hybrid_pipeline as HP
from skillforge import lineage as lineage_mod
from skillforge.skills.library import Library, source_hash
from skillforge.train import load_experiment

SKILL_A_SRC = """
def skill(state):
    legal = state.get("legal_actions")
    if len(legal) > 0:
        return legal[0]
    return None
"""

SKILL_B_SRC = """
def skill(state):
    legal = state.get("legal_actions")
    if len(legal) > 1:
        return legal[-1]
    return None
"""


def _make_2cap_fixture(base_dir):
    """Create a self-contained 2-capability (Discrete(7)) library and frozen manifest in base_dir."""
    lib_dir = os.path.join(base_dir, "cap_lib")
    lib = Library(lib_dir)
    records = []
    for name, src in (("smoke_cap_a", SKILL_A_SRC), ("smoke_cap_b", SKILL_B_SRC)):
        ev = {"accepted": True, "status": "accepted", "source_sha256": source_hash(src), "failed_requirements": []}
        rec = lib.register(src, name, f"Smoke test capability {name}", {"situation": name, "metric": "test"}, "always", ev, {}, "fixture")
        records.append(rec)
    manifest = lib.snapshot([(r["skill_id"], r["version"]) for r in records], allow_non_llm=True)
    manifest_path = os.path.join(lib_dir, "manifests", f"nonproduction_{manifest['manifest_hash']}.json")
    return lib_dir, manifest_path, manifest


class ReferenceConfigParityTests(unittest.TestCase):
    def test_reference_toml_preserves_strict_v2_a2_hyperparameters(self):
        pcfg = HP.load_pipeline_config()
        self.assertEqual(pcfg["pipeline"]["collision_mode"], "strict")
        self.assertEqual(pcfg["pipeline"]["objective"], "profile_combined")
        self.assertEqual(pcfg["pipeline"]["mask_mode"], "stationary")
        self.assertFalse(pcfg["pipeline"]["timers"])

        self.assertEqual(pcfg["demos"]["pairs"], 15000)
        self.assertEqual(pcfg["demos"]["segment"], 1000)
        self.assertAlmostEqual(pcfg["demos"]["explore"], 0.10)
        self.assertAlmostEqual(pcfg["demos"]["fresh_share"], 0.40)
        self.assertEqual(pcfg["demos"]["seed"], 9980)
        self.assertEqual(pcfg["demos"]["planner"], {"depth": 1, "horizon": 64, "aggregation": "fixed"})
        self.assertEqual(pcfg["demos"]["teacher"]["strategy"], "priority")
        self.assertEqual(pcfg["demos"]["teacher"]["priority"], ["pred_002@v1", "exp_001@v1", "pred_001@v1"])

        self.assertEqual(pcfg["bc"]["epochs"], 12)
        self.assertEqual(pcfg["bc"]["batch_size"], 512)
        self.assertAlmostEqual(pcfg["bc"]["lr"], 1e-3)
        self.assertAlmostEqual(pcfg["bc"]["aux_prim_coef"], 0.5)
        self.assertAlmostEqual(pcfg["bc"]["label_smooth"], 0.08)
        self.assertAlmostEqual(pcfg["bc"]["vf_coef"], 0.5)
        self.assertAlmostEqual(pcfg["bc"]["max_grad_norm"], 0.5)
        self.assertEqual(pcfg["bc"]["seed"], 1)

        self.assertEqual(pcfg["ppo"]["total_timesteps"], 50000)
        self.assertEqual(pcfg["ppo"]["n_envs"], 8)
        self.assertAlmostEqual(pcfg["ppo"]["learning_rate"], 5e-5)
        self.assertEqual(pcfg["ppo"]["n_steps"], 256)
        self.assertEqual(pcfg["ppo"]["batch_size"], 512)
        self.assertEqual(pcfg["ppo"]["n_epochs"], 4)
        self.assertAlmostEqual(pcfg["ppo"]["clip_range"], 0.1)
        self.assertAlmostEqual(pcfg["ppo"]["ent_coef"], 0.005)
        self.assertEqual(pcfg["ppo"]["seed"], 1)

    def test_ppo_config_matches_strict_v2_a2_experiment_hashes(self):
        """Building PPO config from the reference TOML reproduces the exact config & hashes of the historical experiment."""
        exp = load_experiment("strict_v2_a2_joint_auxprim_15k_50k")
        with tempfile.TemporaryDirectory(prefix="sf_hp_hash_") as td:
            fake_init = os.path.join(td, "bc_model.zip")
            with open(fake_init, "wb") as f:
                f.write(b"dummy-bc-weights-for-hash-check")
            # Override train.init_model in both so the test doesn't depend on ignored runs/ files
            path = Path(fake_init).absolute()
            repo = Path(ROOT).absolute()
            init_ref = (path.relative_to(repo) if path.is_relative_to(repo) else path).as_posix()
            exp_sets = [s for s in exp["sets"] if not s.startswith("train.init_model=")] + [
                f"train.init_model={json.dumps(init_ref)}"
            ]
            exp_cfg = config_mod.load_config(
                None,
                config_mod.cli_sets(exp_sets, exp["objective"], exp["timesteps"], exp["seed"]),
            )
            pcfg = HP.load_pipeline_config()
            pipe_cfg = HP.build_env_config(pcfg, for_ppo=True, init_model=fake_init)

            self.assertEqual(pipe_cfg, exp_cfg)
            self.assertEqual(config_mod.training_hash(pipe_cfg), config_mod.training_hash(exp_cfg))
            self.assertEqual(config_mod.eval_hash(pipe_cfg), config_mod.eval_hash(exp_cfg))

    def test_pipeline_has_no_legacy_bc_dependency(self):
        src_path = os.path.join(ROOT, "skillforge", "hybrid_pipeline.py")
        with open(src_path, encoding="utf-8") as f:
            src = f.read()
        self.assertNotIn("bc_d1h64", src)
        self.assertNotIn("demos_d1h64", src)
        self.assertNotIn("S3_5to8", src)


class TeacherPriorityAndValidationTests(unittest.TestCase):
    def _mock_manifest(self, n_caps):
        skills = [
            {
                "action_index": 5 + i,
                "skill_id": f"cap_{i + 1:03d}",
                "version": 1,
                "name": f"skill_name_{i + 1}",
                "origin": "human_reference",
                "tier": "predictive",
                "sha256": f"{i:064x}",
            }
            for i in range(n_caps)
        ]
        return {"action_space_size": 5 + n_caps, "skills": skills, "manifest_hash": "a" * 64}

    def test_teacher_priority_generalizes_across_capability_counts(self):
        for n_caps in (1, 2, 3, 4):
            man = self._mock_manifest(n_caps)
            idx_default, _ = HP.resolve_teacher_priority(man, [], strategy="priority")
            self.assertEqual(idx_default, list(range(5, 5 + n_caps)))

            idx_rev, _ = HP.resolve_teacher_priority(man, "reverse_manifest_order", strategy="priority")
            self.assertEqual(idx_rev, list(reversed(range(5, 5 + n_caps))))

            idx_planner, _ = HP.resolve_teacher_priority(man, ["cap_001@v1"], strategy="planner")
            self.assertEqual(idx_planner, [])

        # Mixed identifier forms: name, action index, skill_id@vN, skill_id
        man4 = self._mock_manifest(4)
        idx, labels = HP.resolve_teacher_priority(
            man4, ["skill_name_4", 5, "cap_003@v1", "cap_002"], strategy="priority"
        )
        self.assertEqual(idx, [8, 5, 7, 6])
        self.assertEqual(labels, ["cap_004@v1", "cap_001@v1", "cap_003@v1", "cap_002@v1"])

        # Action selection respects priority order and falls back to planner
        mask = np.array([True, True, True, True, True, True, False, True, False], dtype=bool)
        self.assertEqual(HP.select_teacher_action(mask, planner_action=2, priority_indices=idx), 5)
        mask[5] = False
        self.assertEqual(HP.select_teacher_action(mask, planner_action=2, priority_indices=idx), 7)
        mask[7] = False
        self.assertEqual(HP.select_teacher_action(mask, planner_action=2, priority_indices=idx), 2)

    def test_invalid_teacher_priority_raises_validate_stage_error(self):
        man2 = self._mock_manifest(2)
        with self.assertRaises(HP.PipelineStageError) as ctx:
            HP.resolve_teacher_priority(man2, ["nonexistent@v1"], strategy="priority")
        self.assertEqual(ctx.exception.stage, "validate")

        with self.assertRaises(HP.PipelineStageError) as ctx2:
            HP.resolve_teacher_priority(man2, ["cap_001@v1", 5], strategy="priority")
        self.assertEqual(ctx2.exception.stage, "validate")
        self.assertIn("Duplicate", str(ctx2.exception))

    def test_dependency_validation_stage_errors(self):
        with tempfile.TemporaryDirectory(prefix="sf_hp_val_") as td:
            lib_dir, manifest_path, _ = _make_2cap_fixture(td)
            base_pcfg = HP.load_pipeline_config()
            base_pcfg["hybrid"]["manifest"] = manifest_path
            base_pcfg["hybrid"]["library"] = lib_dir
            base_pcfg["hybrid"]["allow_non_production"] = True
            base_pcfg["hybrid"]["allow_experimental"] = "auto"
            base_pcfg["demos"]["teacher"]["priority"] = []

            # 1. Existing non-empty output directory
            non_empty = os.path.join(td, "existing_run")
            os.makedirs(non_empty)
            with open(os.path.join(non_empty, "marker.txt"), "w", encoding="utf-8") as f:
                f.write("x")
            with self.assertRaises(HP.PipelineStageError) as ctx:
                HP.validate_dependencies(base_pcfg, non_empty)
            self.assertEqual(ctx.exception.stage, "validate")
            self.assertIn("non-empty", str(ctx.exception))

            # 2. Missing manifest
            bad_man = HP._deep_merge(base_pcfg, {"hybrid": {"manifest": os.path.join(td, "missing.json")}})
            with self.assertRaises(HP.PipelineStageError) as ctx2:
                HP.validate_dependencies(bad_man, os.path.join(td, "out2"))
            self.assertEqual(ctx2.exception.stage, "validate")
            self.assertIn("manifest not found", str(ctx2.exception).lower())

            # 3. Missing native library
            with mock.patch("pacman_gym.env.lib_path_for", return_value=os.path.join(td, "missing_core.dll")):
                with self.assertRaises(HP.PipelineStageError) as ctx3:
                    HP.validate_dependencies(base_pcfg, os.path.join(td, "out3"))
            self.assertEqual(ctx3.exception.stage, "validate")
            self.assertIn("build.py", str(ctx3.exception))

            # 4. Reused demos-dir with mismatched manifest_hash
            bad_demos = os.path.join(td, "bad_demos")
            os.makedirs(bad_demos)
            np.savez(os.path.join(bad_demos, "demos.npz"), mask=np.ones((4, 7), dtype=bool))
            with open(os.path.join(bad_demos, "meta.json"), "w", encoding="utf-8") as f:
                json.dump({"manifest_hash": "0" * 64, "collision_mode": "strict", "pairs": 4}, f)
            with self.assertRaises(HP.PipelineStageError) as ctx4:
                HP.validate_dependencies(base_pcfg, os.path.join(td, "out4"), demos_dir=bad_demos)
            self.assertEqual(ctx4.exception.stage, "validate")
            self.assertIn("manifest_hash", str(ctx4.exception))

    def test_cli_manifest_override_resets_priority_and_auto_experimental(self):
        parser = HP.arg_parser()
        args = parser.parse_args(["--manifest", "some/other/manifest.json", "--seed", "7", "--ppo-timesteps", "1000"])
        pcfg = HP.apply_cli_args(HP.load_pipeline_config(), args)
        self.assertEqual(pcfg["hybrid"]["manifest"], "some/other/manifest.json")
        self.assertEqual(pcfg["hybrid"]["allow_experimental"], "auto")
        self.assertEqual(pcfg["demos"]["teacher"]["priority"], [])
        self.assertEqual((pcfg["demos"]["seed"], pcfg["bc"]["seed"], pcfg["ppo"]["seed"]), (7, 7, 7))
        self.assertEqual(pcfg["ppo"]["total_timesteps"], 1000)


class EndToEndSmokeTests(unittest.TestCase):
    def test_end_to_end_2cap_strict_pipeline_and_demos_reuse(self):
        """Small end-to-end smoke test with 2 capabilities (Discrete(7)):
        validate -> collect demos -> joint BC -> PPO fine-tune & eval -> save -> verify lineage & hashes,
        then verify reusing --demos-dir on a second run."""
        from pacman_gym.env import lib_path_for

        cm = "strict" if os.path.isfile(lib_path_for("strict")) else "legacy"
        tmp = tempfile.mkdtemp(prefix="sf_hp_smoke_")
        try:
            lib_dir, manifest_path, manifest = _make_2cap_fixture(tmp)
            out_dir = os.path.join(tmp, "run_1")

            pcfg = HP.load_pipeline_config()
            pcfg["pipeline"]["collision_mode"] = cm
            pcfg["hybrid"]["manifest"] = manifest_path
            pcfg["hybrid"]["library"] = lib_dir
            pcfg["hybrid"]["allow_non_production"] = True
            pcfg["hybrid"]["allow_experimental"] = "auto"

            pcfg["demos"]["pairs"] = 24
            pcfg["demos"]["segment"] = 12
            pcfg["demos"]["fresh_share"] = 1.0
            pcfg["demos"]["curriculum"]["enabled"] = False
            pcfg["demos"]["noop_max"] = 2
            pcfg["demos"]["seed"] = 101
            pcfg["demos"]["planner"] = {"depth": 1, "horizon": 8, "aggregation": "fixed"}
            pcfg["demos"]["teacher"] = {"strategy": "priority", "priority": ["smoke_cap_b", "smoke_cap_a"]}

            pcfg["bc"]["epochs"] = 2
            pcfg["bc"]["batch_size"] = 8
            pcfg["bc"]["seed"] = 11
            pcfg["bc"]["net_arch"] = [32, 32]

            pcfg["ppo"]["total_timesteps"] = 32
            pcfg["ppo"]["n_envs"] = 1
            pcfg["ppo"]["n_steps"] = 16
            pcfg["ppo"]["batch_size"] = 16
            pcfg["ppo"]["n_epochs"] = 1
            pcfg["ppo"]["checkpoint_freq"] = 32
            pcfg["ppo"]["eval_freq"] = 1000
            pcfg["ppo"]["max_episode_steps"] = 60
            pcfg["ppo"]["net_arch"] = [32, 32]
            pcfg["ppo"]["seed"] = 11
            pcfg["ppo"]["eval_suites"] = [{"name": "det_fixed", "deterministic": True, "noop_max": 0, "episodes": 1}]

            # Dry run creates nothing
            dry = HP.run_pipeline(pcfg, out_dir, dry_run=True, verbose=False)
            self.assertTrue(dry["dry_run"])
            self.assertFalse(os.path.exists(out_dir))
            self.assertEqual(dry["validated"]["action_space_size"], 7)
            self.assertEqual(dry["validated"]["priority_indices"], [6, 5])

            # Full end-to-end smoke run
            summary = HP.run_pipeline(pcfg, out_dir, verbose=False)

            # Check all expected artifacts exist and no unrelated variants were created
            self.assertEqual(
                set(os.listdir(out_dir)),
                {"pipeline_config.json", "pipeline_summary.json", "lifecycle.json", "demos", "bc", "ppo"},
            )
            with open(os.path.join(out_dir, "lifecycle.json"), encoding="utf-8") as f:
                lc = json.load(f)
            self.assertEqual(lc["schema"], "skillforge-lifecycle/1")
            self.assertEqual(lc["kind"], "hybrid_pipeline")
            self.assertEqual(lc["status"], "completed")
            self.assertEqual(lc["stage"], "completed")
            for stage_name in ("validation", "demos", "bc", "ppo"):
                self.assertEqual(lc["stages"][stage_name]["status"], "completed")
            demos_npz = os.path.join(out_dir, "demos", "demos.npz")
            bc_model = os.path.join(out_dir, "bc", "model.zip")
            ppo_model = os.path.join(out_dir, "ppo", "model.zip")
            for p in (demos_npz, bc_model, ppo_model, os.path.join(out_dir, "ppo", "evals.jsonl")):
                self.assertTrue(os.path.isfile(p), f"missing {p}")

            # Verify 2-capability (7-action) demos and priority labels
            with np.load(demos_npz) as d:
                self.assertEqual(d["mask"].shape, (24, 7))
                self.assertEqual(d["cap_prims"].shape, (24, 2))
                self.assertNotIn("bc5_greedy", d.files)
                self.assertNotIn("lat5", d.files)
                for i in range(24):
                    expected = HP.select_teacher_action(d["mask"][i], int(d["prim_planner"][i]), [6, 5])
                    self.assertEqual(int(d["label_priority"][i]), expected)

            # Verify artifact SHA-256 hashes match files on disk
            self.assertEqual(summary["artifacts"]["demos_sha256"], HP.sha256_file(demos_npz))
            self.assertEqual(summary["artifacts"]["bc_model_sha256"], HP.sha256_file(bc_model))
            self.assertEqual(summary["artifacts"]["ppo_model_sha256"], HP.sha256_file(ppo_model))
            self.assertEqual(summary["manifest_hash"], manifest["manifest_hash"])
            self.assertEqual(summary["action_space_size"], 7)
            self.assertEqual(summary["n_capabilities"], 2)

            # Verify lineage separation: BC samples != PPO steps, status == complete, capabilities preserved
            lin = summary["lineage"]
            self.assertEqual(lin["schema"], lineage_mod.SCHEMA)
            self.assertEqual(lin["status"], "complete")
            self.assertEqual(lin["inherited_ppo_steps"], 0)
            self.assertEqual(lin["current_ppo_steps"], 32)
            self.assertEqual(lin["cumulative_ppo_steps"], 32)
            self.assertEqual(lin["behaviour_cloning"]["stages"], 1)
            self.assertEqual(lin["behaviour_cloning"]["total_samples"], 24)
            self.assertEqual(len(lin["capabilities"]), 2)
            self.assertEqual(
                [c["sha256"] for c in lin["capabilities"]],
                [s["sha256"] for s in manifest["skills"]],
            )
            self.assertEqual([s["kind"] for s in lin["stages"]], ["behaviour_cloning", "ppo"])
            self.assertEqual(lin["stages"][0]["action_space"], 7)
            self.assertEqual(lin["stages"][1]["action_space"], 7)

            # Reconstruct lineage from disk (without relying on stored lineage) and verify completeness
            reconstructed = lineage_mod.for_run(os.path.join(out_dir, "ppo"), prefer_stored=False)
            self.assertEqual(reconstructed["status"], "complete")
            self.assertEqual(reconstructed["cumulative_ppo_steps"], 32)
            self.assertEqual(reconstructed["behaviour_cloning"]["total_samples"], 24)

            # Verify --demos-dir reuse on a second run
            out_dir2 = os.path.join(tmp, "run_2")
            summary2 = HP.run_pipeline(pcfg, out_dir2, demos_dir=os.path.join(out_dir, "demos"), verbose=False)
            self.assertTrue(summary2["artifacts"]["demos_reused"])
            self.assertFalse(os.path.exists(os.path.join(out_dir2, "demos")))
            self.assertEqual(summary2["artifacts"]["demos_sha256"], summary["artifacts"]["demos_sha256"])
            self.assertEqual(summary2["lineage"]["status"], "complete")
            self.assertEqual(summary2["lineage"]["behaviour_cloning"]["total_samples"], 24)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
