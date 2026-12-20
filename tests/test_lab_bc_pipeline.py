"""Targeted backend & end-to-end Lab smoke tests for the Hybrid BC -> PPO pipeline integration.

    .\\.venv\\Scripts\\python -W ignore -m unittest tests.test_lab_bc_pipeline -v
"""
import json
import os
import shutil
import sys
import tempfile
import time
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from lab import library as LIB
from lab import server as SRV
from skillforge import hybrid_pipeline as HP
from skillforge.skills import library as SL

CAP_SRC = os.path.join(ROOT, "capabilities")
REF_SRC = os.path.join(ROOT, "reference_runs")


class TestLabBcPipelineValidation(unittest.TestCase):
    """Isolated fresh-checkout tests for BC -> PPO validation, manifests, reload, and read-only guarantees."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = os.path.realpath(tempfile.mkdtemp(prefix="sf_lab_bc_val_", dir=ROOT))
        shutil.copytree(CAP_SRC, os.path.join(cls.tmp, "capabilities"))
        shutil.copytree(REF_SRC, os.path.join(cls.tmp, "reference_runs"))
        cls.runs_dir = os.path.join(cls.tmp, "runs")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def setUp(self):
        if os.path.exists(self.runs_dir):
            shutil.rmtree(self.runs_dir, ignore_errors=True)
        cwd = os.getcwd()
        os.chdir(self.tmp)
        self.addCleanup(os.chdir, cwd)
        real_resolve = SL.resolve_path
        real_bundled = SL.bundled_location
        for p in (
            mock.patch.object(SL, "resolve_path", lambda v, root=self.tmp: real_resolve(v, root=root)),
            mock.patch.object(SL, "bundled_location", lambda v, root=self.tmp: real_bundled(v, root=root)),
            mock.patch.object(SRV, "RUNS_DIR", self.runs_dir),
            mock.patch.object(SRV, "WEB_DIR", os.path.join(self.tmp, "no_web")),
        ):
            p.start()
            self.addCleanup(p.stop)

    def _bc_spec(self, manifest_id, **overrides):
        base = {
            "name": "bc_val_test",
            "objective": "profile_combined",
            "timesteps": "50000",
            "seed": "1",
            "variant": "hybrid_single_step",
            "init_mode": "bc",
            "hybrid": {"manifest": manifest_id, "allow_non_production": True},
            "advanced": {"env.collision_mode": '"strict"', "mask.mode": '"stationary"'},
            "bc_pipeline": {
                "demos": {
                    "pairs": "100",
                    "seed": "9980",
                    "planner": {"depth": "1", "horizon": "32"},
                    "teacher": {"strategy": "priority", "priority": ""},
                },
                "bc": {"epochs": "2", "lr": "0.001", "batch_size": "32", "aux_prim_coef": "0.5", "label_smooth": "0.08"},
            },
        }
        base.update(overrides)
        return base

    def test_bootstrap_exposes_pipeline_defaults_and_init_models(self):
        info = SRV.bootstrap_info()
        self.assertIn("pipeline_defaults", info)
        self.assertEqual(info["pipeline_defaults"]["demos"]["pairs"], 15000)
        self.assertEqual(info["pipeline_defaults"]["bc"]["epochs"], 12)
        self.assertEqual(info["pipeline_defaults"]["ppo"]["total_timesteps"], 50000)
        self.assertTrue(any(m["name"] == "std_strict_combined_5m_ent010_s1" and m["source"] == "reference" for m in info["init_models"]))

    def test_validates_any_compatible_manifest_and_both_collision_modes(self):
        manifests = SRV.manifest_choices()
        m3 = next(m for m in manifests if len(m["skills"]) == 3)
        m2 = next(m for m in manifests if len(m["skills"]) == 2)
        for m, cm in ((m3, "strict"), (m2, "legacy")):
            spec = self._bc_spec(m["id"], name=f"bc_test_{len(m['skills'])}cap_{cm}",
                                 advanced={"env.collision_mode": f'"{cm}"', "mask.mode": '"stationary"'})
            plan = SRV.build_run(spec)
            self.assertTrue(plan["ok"], plan["errors"])
            self.assertEqual(plan["init_mode"], "bc")
            self.assertIn("skillforge.hybrid_pipeline", plan["command"])
            self.assertEqual(plan["pipeline_preview"]["n_capabilities"], len(m["skills"]))
            self.assertEqual(plan["pipeline_preview"]["collision_mode"], cm)

    def test_rejects_unsupported_variants_and_bad_settings(self):
        manifests = SRV.manifest_choices()
        m3 = next(m for m in manifests if len(m["skills"]) == 3)
        for bad_variant in ("standard", "skill_aware", "hybrid_multi_step"):
            plan = SRV.build_run(self._bc_spec(m3["id"], variant=bad_variant))
            self.assertFalse(plan["ok"])
            self.assertTrue(any("Single-step Hybrid PPO" in e for e in plan["errors"]))

        plan_no_man = SRV.build_run(self._bc_spec("", hybrid={}))
        self.assertFalse(plan_no_man["ok"])
        self.assertTrue(any("capability set" in e for e in plan_no_man["errors"]))

        plan_bad_existing = SRV.build_run({"name": "ex_err", "objective": "score", "timesteps": "1000", "seed": "1",
                                           "variant": "standard", "init_mode": "existing", "init_model_path": ""})
        self.assertFalse(plan_bad_existing["ok"])
        self.assertTrue(any("existing model weights" in e for e in plan_bad_existing["errors"]))

    def test_reload_pipeline_reference_run_into_training_form(self):
        fs = SRV.form_settings("reference:strict_pipeline_reference_s1")
        self.assertEqual(fs["spec"]["init_mode"], "bc")
        self.assertEqual(fs["spec"]["variant"], "hybrid_single_step")
        self.assertEqual(fs["spec"]["bc_pipeline"]["demos"]["pairs"], 15000)
        self.assertEqual(fs["spec"]["bc_pipeline"]["bc"]["epochs"], 12)
        self.assertTrue(fs["plan"]["ok"], fs["plan"]["errors"])

        lib_entry = SRV.library().get("reference:strict_pipeline_reference_s1")
        p = lib_entry["pipeline"]
        self.assertIsNotNone(p)
        self.assertEqual(p["demos_pairs"], 15000)
        self.assertEqual(p["bc_best_epoch"], 6)
        self.assertIsNotNone(p["bc_val_acc"])
        self.assertIsNotNone(p["bc_val_nll"])

    def test_custom_core_and_advanced_reward_weights_propagate_to_ppo_and_hash(self):
        from skillforge import config as CFG
        manifests = SRV.manifest_choices()
        m3 = next(m for m in manifests if len(m["skills"]) == 3)

        # Default preset (no reward overrides): no reward.weights.* flags, preset defaults preserved
        base_plan = SRV.build_run(self._bc_spec(m3["id"], name="bc_rw_base"))
        self.assertTrue(base_plan["ok"], base_plan["errors"])
        self.assertFalse(any(s.startswith("reward.weights.") for s in base_plan["sets"]))
        self.assertEqual(base_plan["pipeline_config"]["reward"]["weights"], {})
        base_cfg = HP.build_env_config(base_plan["pipeline_config"], for_ppo=True, root=self.tmp)

        # Custom core (life_loss) + advanced/optional (power_pellet, ghost) overrides
        custom_spec = self._bc_spec(
            m3["id"],
            name="bc_rw_custom",
            weights={"life_loss": "-75", "power_pellet": "25", "ghost": "40"},
        )
        custom_plan = SRV.build_run(custom_spec)
        self.assertTrue(custom_plan["ok"], custom_plan["errors"])
        self.assertIn("reward.weights.life_loss=-75.0", custom_plan["sets"])
        self.assertIn("reward.weights.power_pellet=25.0", custom_plan["sets"])
        self.assertIn("reward.weights.ghost=40.0", custom_plan["sets"])
        self.assertIn("reward.weights.life_loss=-75.0", custom_plan["command"])
        self.assertEqual(custom_plan["resolved"]["reward"]["weights"]["life_loss"], -75.0)
        self.assertEqual(custom_plan["resolved"]["reward"]["weights"]["power_pellet"], 25.0)
        self.assertEqual(custom_plan["resolved"]["reward"]["weights"]["ghost"], 40.0)
        # Untouched preset terms stay at profile_combined preset defaults
        self.assertEqual(custom_plan["resolved"]["reward"]["weights"]["pellet"], base_cfg["reward"]["weights"]["pellet"])

        # CLI --set round-trip through load_pipeline_config -> build_env_config changes training_hash
        cli_pcfg = HP.load_pipeline_config(sets=custom_plan["sets"])
        cli_ppo_cfg = HP.build_env_config(cli_pcfg, for_ppo=True, root=self.tmp)
        self.assertEqual(cli_ppo_cfg["reward"]["weights"]["life_loss"], -75.0)
        self.assertEqual(cli_ppo_cfg["reward"]["weights"]["power_pellet"], 25.0)
        self.assertEqual(cli_ppo_cfg["reward"]["weights"]["ghost"], 40.0)
        self.assertNotEqual(CFG.training_hash(cli_ppo_cfg), CFG.training_hash(base_cfg))

        # Invalid reward weight is rejected, never silently ignored
        bad_plan = SRV.build_run(self._bc_spec(m3["id"], name="bc_rw_bad", weights={"life_loss": "not_a_num"}))
        self.assertFalse(bad_plan["ok"])
        self.assertTrue(any("reward weight 'life_loss'" in e for e in bad_plan["errors"]))

    def test_saved_pipeline_config_round_trip_and_ppo_compatibility(self):
        saved_tmp = os.path.join(self.tmp, "saved_configs")
        manifests = SRV.manifest_choices()
        m3 = next(m for m in manifests if m.get("manifest_hash") == "634496e87197af70b54e8c553fa678828c559e1727f60026cd3732cbc10aad0a")
        with mock.patch.object(SRV, "SAVED_DIR", saved_tmp):
            # 1. Save a customized BC -> PPO pipeline configuration
            orig_spec = self._bc_spec(
                m3["id"],
                name="bc_saved_pipe",
                timesteps="25000",
                seed="7",
                weights={"life_loss": "-85", "power_pellet": "18"},
                advanced={"env.collision_mode": '"legacy"', "mask.mode": '"stationary"', "ppo.learning_rate": "0.0001"},
                bc_pipeline={
                    "demos": {
                        "pairs": "1200",
                        "seed": "4321",
                        "segment": "500",
                        "explore": "0.15",
                        "fresh_share": "0.5",
                        "planner": {"depth": "2", "horizon": "48", "aggregation": "fixed"},
                        "teacher": {"strategy": "priority", "priority": "pred_002@v1, exp_001@v1"},
                    },
                    "bc": {"epochs": "6", "lr": "0.0005", "batch_size": "256", "aux_prim_coef": "0.25", "label_smooth": "0.05"},
                },
            )
            saved = SRV.save_config({"name": "my_bc_pipe", "description": "custom bc pipeline", "spec": orig_spec})
            self.assertEqual(saved["config"]["init_mode"], "bc")
            listed = SRV.saved_configs()
            self.assertEqual(len(listed), 1)
            self.assertEqual(listed[0]["init_mode"], "bc")

            # Load back and verify full round-trip
            loaded = SRV.load_saved("my_bc_pipe")
            lspec = loaded["spec"]
            self.assertEqual(lspec["init_mode"], "bc")
            self.assertEqual(lspec["variant"], "hybrid_single_step")
            self.assertEqual(lspec["timesteps"], "25000")
            self.assertEqual(lspec["seed"], "7")
            self.assertEqual(float(lspec["weights"]["life_loss"]), -85.0)
            self.assertEqual(float(lspec["weights"]["power_pellet"]), 18.0)
            self.assertEqual(lspec["bc_pipeline"]["demos"]["pairs"], 1200)
            self.assertEqual(lspec["bc_pipeline"]["demos"]["seed"], 4321)
            self.assertEqual(lspec["bc_pipeline"]["demos"]["planner"]["depth"], 2)
            self.assertEqual(lspec["bc_pipeline"]["demos"]["planner"]["horizon"], 48)
            self.assertEqual(lspec["bc_pipeline"]["demos"]["teacher"]["priority"], ["pred_002@v1", "exp_001@v1"])
            self.assertEqual(lspec["bc_pipeline"]["bc"]["epochs"], 6)
            self.assertEqual(lspec["bc_pipeline"]["bc"]["aux_prim_coef"], 0.25)
            self.assertEqual(lspec["bc_pipeline"]["bc"]["label_smooth"], 0.05)

            replan = SRV.build_run(lspec)
            self.assertTrue(replan["ok"], replan["errors"])
            self.assertEqual(replan["pipeline_preview"]["collision_mode"], "legacy")
            self.assertEqual(replan["resolved"]["reward"]["weights"]["life_loss"], -85.0)
            self.assertEqual(replan["resolved"]["reward"]["weights"]["power_pellet"], 18.0)

            # 2. Save & reload a standard PPO-only configuration (backward compatibility)
            ppo_spec = {"name": "std_saved", "objective": "score", "timesteps": "100000", "seed": "3",
                        "variant": "standard", "init_mode": "scratch", "weights": {"life_loss": "-10"}}
            SRV.save_config({"name": "my_std_ppo", "description": "standard ppo", "spec": ppo_spec})
            loaded_ppo = SRV.load_saved("my_std_ppo")
            self.assertEqual(loaded_ppo["spec"]["init_mode"], "scratch")
            self.assertEqual(loaded_ppo["spec"]["objective"], "score")
            self.assertEqual(float(loaded_ppo["spec"]["weights"]["life_loss"]), -10.0)
            self.assertTrue(SRV.build_run(loaded_ppo["spec"])["ok"])


class TestLabBcPipelineSmokeAndCancel(unittest.TestCase):
    """Real end-to-end BC -> PPO smoke run and cancellation through the Lab's TRAIN queue."""

    def setUp(self):
        self.smoke_name = f"smoke_bc_ppo_{os.getpid()}_{int(time.time())}"
        self.cancel_name = f"cancel_bc_ppo_{os.getpid()}_{int(time.time())}"
        self.smoke_dir = os.path.join(SRV.RUNS_DIR, self.smoke_name)
        self.cancel_dir = os.path.join(SRV.RUNS_DIR, self.cancel_name)
        self.addCleanup(self._cleanup)

    def _cleanup(self):
        for j in list(SRV.TRAIN.jobs):
            if j.name in (self.smoke_name, self.cancel_name):
                SRV.TRAIN.stop(j.id)
                SRV.TRAIN.remove(j.id)
        for d in (self.smoke_dir, self.cancel_dir):
            if os.path.exists(d):
                shutil.rmtree(d, ignore_errors=True)

    def test_end_to_end_smoke_run_and_cancellation(self):
        manifests = SRV.manifest_choices()
        m3 = next((m for m in manifests if m.get("manifest_hash") == "634496e87197af70b54e8c553fa678828c559e1727f60026cd3732cbc10aad0a"), manifests[0])
        smoke_spec = {
            "name": self.smoke_name,
            "objective": "profile_combined",
            "timesteps": "64",
            "seed": "1",
            "variant": "hybrid_single_step",
            "init_mode": "bc",
            "live": False,
            "auto_replay": False,
            "weights": {"life_loss": "-80", "ghost": "30"},
            "hybrid": {"manifest": m3["id"], "allow_non_production": True},
            "advanced": {
                "env.collision_mode": '"strict"',
                "env.max_episode_steps": "60",
                "mask.mode": '"stationary"',
                "train.n_envs": "1",
                "train.checkpoint_freq": "50000",
                "eval.freq": "250000",
                "ppo.n_steps": "32",
                "ppo.batch_size": "32",
                "ppo.n_epochs": "1",
            },
            "bc_pipeline": {
                "demos": {
                    "pairs": "32",
                    "segment": "16",
                    "seed": "9980",
                    "validation_mod": "4",
                    "validation_rem": "3",
                    "planner": {"depth": "1", "horizon": "16"},
                    "teacher": {"strategy": "priority", "priority": ""},
                },
                "bc": {"epochs": "2", "lr": "0.001", "batch_size": "16", "aux_prim_coef": "0.5", "label_smooth": "0.08"},
                "ppo": {"eval_episodes": "1"},
            },
        }
        job_dict = SRV.add_train(smoke_spec)
        job = SRV.TRAIN.find(job_dict["id"])
        seen_stages = set()
        t0 = time.time()
        while job.status in ("queued", "running") and time.time() - t0 < 120:
            prog = SRV.live_progress(job)
            if prog.get("stage"):
                seen_stages.add(prog["stage"])
            time.sleep(0.25)

        self.assertEqual(job.status, "done", f"Smoke job failed: {job.error}\n" + "\n".join(list(job.log)[-20:]))
        self.assertTrue(os.path.isfile(os.path.join(self.smoke_dir, "pipeline_summary.json")))
        self.assertTrue(os.path.isfile(os.path.join(self.smoke_dir, "bc", "model.zip")))
        self.assertTrue(os.path.isfile(os.path.join(self.smoke_dir, "ppo", "model.zip")))

        # Verify custom reward weights reached the actual PPO training config and recorded metadata
        ppo_cfg = json.load(open(os.path.join(self.smoke_dir, "ppo", "config.json"), encoding="utf-8"))
        ppo_meta = json.load(open(os.path.join(self.smoke_dir, "ppo", "meta.json"), encoding="utf-8"))
        self.assertEqual(ppo_cfg["reward"]["weights"]["life_loss"], -80.0)
        self.assertEqual(ppo_cfg["reward"]["weights"]["ghost"], 30.0)
        self.assertEqual(ppo_meta["reward_configuration"]["weights"]["life_loss"], -80.0)
        self.assertEqual(ppo_meta["reward_configuration"]["weights"]["ghost"], 30.0)

        # Recognized as ONE entry in Runs and Model Library (bc/model.zip is NOT a separate entry)
        self.assertIn(self.smoke_name, SRV.run_names())
        lib = SRV.library()
        entries = lib.entries()
        matching = [e for e in entries if e["name"] == self.smoke_name]
        self.assertEqual(len(matching), 1)
        detail = lib.get(f"local:{self.smoke_name}")
        self.assertEqual(detail["pipeline"]["demos_pairs"], 32)
        self.assertEqual(detail["pipeline"]["bc_samples"], 32)
        self.assertIsNotNone(detail["pipeline"]["bc_best_epoch"])
        self.assertIsNotNone(detail["pipeline"]["bc_val_acc"])
        self.assertIsNotNone(detail["pipeline"]["bc_val_nll"])
        self.assertIn("bc_model", detail["pipeline"]["present_artifacts"])
        # BC samples separate from PPO steps
        self.assertEqual(detail["lineage"]["behaviour_cloning"]["total_samples"], 32)
        self.assertEqual(detail["lineage"]["cumulative_ppo_steps"], detail["lineage"]["current_ppo_steps"])

        # Runs training_detail exposes pipeline summary
        td = SRV.training_detail(self.smoke_name)
        self.assertEqual(td["pipeline"]["demos_pairs"], 32)

        # Cancellation test: start a larger BC -> PPO job and stop it promptly
        cancel_spec = json.loads(json.dumps(smoke_spec))
        cancel_spec["name"] = self.cancel_name
        cancel_spec["bc_pipeline"]["demos"]["pairs"] = "5000"
        cjob_dict = SRV.add_train(cancel_spec)
        cjob = SRV.TRAIN.find(cjob_dict["id"])
        t1 = time.time()
        while cjob.status == "queued" and time.time() - t1 < 10:
            time.sleep(0.1)
        self.assertEqual(cjob.status, "running")
        self.assertTrue(SRV.TRAIN.stop(cjob.id))
        t2 = time.time()
        while cjob.status == "running" and time.time() - t2 < 10:
            time.sleep(0.1)
        self.assertEqual(cjob.status, "stopped")


if __name__ == "__main__":
    unittest.main()
