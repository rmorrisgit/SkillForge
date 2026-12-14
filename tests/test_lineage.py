"""Regression tests for cumulative training lineage and provenance tracking across SkillForge."""
import json
import os
import tempfile
import unittest

from skillforge import config as C
from skillforge import evaluate, experiment_meta, lineage, replay
from lab import library as lab_library
from lab import server as lab_server

STRONGEST_3CAP = "runs/bcft_3cap_abstain_escape_h40_bc_p80_200k_s1"
RUN_2CAP = "runs/bcft_exp001_safe_looping_h60_600k_200k_s1"
SCRATCH_1M = "runs/speedrun_1M_maskstationary_seed2"


class TestStrongest3CapLineage(unittest.TestCase):
    def test_strongest_3cap_full_verified_lineage_chain(self):
        lin = lineage.for_run(STRONGEST_3CAP)
        self.assertEqual(lin["schema"], lineage.SCHEMA)
        self.assertEqual(lin["status"], "complete")
        self.assertEqual(lin["unknown_reasons"], [])
        self.assertEqual(lin["current_ppo_steps"], 200704)
        self.assertEqual(lin["inherited_ppo_steps"], 800704)       # 600,000 checkpoint + 200,704 final
        self.assertEqual(lin["cumulative_ppo_steps"], 1001408)

        # Parent & exact source checkpoint
        par = lin["parent"]
        self.assertIsNotNone(par)
        self.assertTrue(par["init_model_verified"])
        self.assertEqual(par["source_run"], RUN_2CAP)
        self.assertEqual(par["source_checkpoint"], "final")
        self.assertEqual(par["source_checkpoint_steps"], 200704)
        self.assertEqual(par["via_artifact"], "runs/scratch/bcft_exp001_h60_to_8act_bc_p80")

        # 7 ordered stages: BC -> 5->6 -> PPO 600k -> 6->7 -> PPO 200.7k -> 7->8 BC -> PPO 200.7k
        kinds = [s["kind"] for s in lin["stages"]]
        self.assertEqual(
            kinds,
            ["behaviour_cloning", "action_expansion", "ppo", "action_expansion", "ppo", "action_expansion_bc", "ppo"],
        )
        self.assertEqual([s["ppo_steps"] for s in lin["stages"]], [0, 0, 600000, 0, 200704, 0, 200704])
        self.assertEqual(lin["stages"][2]["checkpoint"], 600000)
        self.assertEqual([s["action_space"] for s in lin["stages"]], [5, 6, 6, 7, 7, 8, 8])

        # BC samples tracked strictly separately from PPO env steps
        bc = lin["behaviour_cloning"]
        self.assertEqual(bc["stages"], 2)
        self.assertEqual(bc["total_samples"], 75000 + 7876)
        self.assertEqual(lin["stages"][0]["bc_samples"], 75000)
        self.assertEqual(lin["stages"][5]["bc_samples"], 7876)

        # Predictive simulation steps tracked strictly separately
        ps = lin["predictive_simulation"]
        self.assertIsNotNone(ps)
        self.assertTrue(ps["uses_predictive_capabilities"])

        # Capability identities and origins
        caps = lin["capabilities"]
        self.assertEqual([c["action_index"] for c in caps], [5, 6, 7])
        self.assertEqual([c["skill_id"] for c in caps], ["exp_001", "pred_001", "pred_002"])
        self.assertEqual([c["origin"] for c in caps], ["llm_experimental", "human_reference", "human_reference"])

    def test_checkpoint_specific_cumulative_steps(self):
        lin_100k = lineage.for_run(STRONGEST_3CAP, checkpoint=100000)
        self.assertEqual(lin_100k["status"], "complete")
        self.assertEqual(lin_100k["current_ppo_steps"], 100000)
        self.assertEqual(lin_100k["inherited_ppo_steps"], 800704)
        self.assertEqual(lin_100k["cumulative_ppo_steps"], 900704)
        self.assertEqual(lin_100k["stages"][-1]["checkpoint"], 100000)

    def test_scratch_run_has_zero_inherited_steps(self):
        lin = lineage.for_run(SCRATCH_1M)
        self.assertEqual(lin["status"], "complete")
        self.assertIsNone(lin["parent"])
        self.assertEqual(lin["inherited_ppo_steps"], 0)
        self.assertEqual(lin["cumulative_ppo_steps"], lin["current_ppo_steps"])
        self.assertEqual(lin["behaviour_cloning"]["stages"], 0)
        self.assertEqual(lin["behaviour_cloning"]["total_samples"], 0)


class TestUnknownAndUnverifiedLineageNeverGuesses(unittest.TestCase):
    def _write_json(self, path, obj):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(obj, f)

    def test_missing_init_model_marked_unknown(self):
        with tempfile.TemporaryDirectory() as tmp:
            rdir = os.path.join(tmp, "run_missing_parent")
            cfg = C.load_config(None, ['train.init_model="does/not/exist/model.zip"'])
            self._write_json(os.path.join(rdir, "config.json"), cfg)
            self._write_json(os.path.join(rdir, "meta.json"), {
                "experiment_type": "standard_ppo",
                "init_model": {"path": "does/not/exist/model.zip", "sha256": "deadbeef" * 8},
            })
            self._write_json(os.path.join(rdir, "train_summary.json"), {"total_timesteps": 50000})

            lin = lineage.for_run(rdir, root=tmp)
            self.assertEqual(lin["status"], "unknown")
            self.assertEqual(lin["current_ppo_steps"], 50000)
            self.assertIsNone(lin["inherited_ppo_steps"])
            self.assertIsNone(lin["cumulative_ppo_steps"])
            self.assertTrue(any("not found" in r for r in lin["unknown_reasons"]))

    def test_sha256_mismatch_marked_unknown(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdir = os.path.join(tmp, "parent_run")
            cdir = os.path.join(tmp, "child_run")
            os.makedirs(pdir, exist_ok=True)
            pm = os.path.join(pdir, "model.zip")
            with open(pm, "wb") as f:
                f.write(b"fake-model-bytes")
            self._write_json(os.path.join(pdir, "meta.json"), {"experiment_type": "standard_ppo"})
            self._write_json(os.path.join(pdir, "train_summary.json"), {"total_timesteps": 100000})

            self._write_json(os.path.join(cdir, "config.json"), C.load_config(None, [f'train.init_model="{pm.replace(os.sep, "/")}"']))
            self._write_json(os.path.join(cdir, "meta.json"), {
                "experiment_type": "standard_ppo",
                "init_model": {"path": pm, "sha256": "0" * 64},
            })
            self._write_json(os.path.join(cdir, "train_summary.json"), {"total_timesteps": 25000})

            lin = lineage.for_run(cdir, root=tmp)
            self.assertEqual(lin["status"], "unknown")
            self.assertIsNone(lin["inherited_ppo_steps"])
            self.assertIsNone(lin["cumulative_ppo_steps"])
            self.assertTrue(any("sha256 mismatch" in r for r in lin["unknown_reasons"]))

    def test_ancestor_without_train_summary_marked_partial_and_never_guesses_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdir = os.path.join(tmp, "parent_incomplete")
            cdir = os.path.join(tmp, "child_run")
            os.makedirs(pdir, exist_ok=True)
            pm = os.path.join(pdir, "model.zip")
            with open(pm, "wb") as f:
                f.write(b"parent-weights")
            psha = lineage._sha256(pm)
            # Parent has config.json (budget=1,000,000) and meta.json, but NO train_summary.json!
            self._write_json(os.path.join(pdir, "config.json"), C.load_config(None, ["train.total_timesteps=1000000"]))
            self._write_json(os.path.join(pdir, "meta.json"), {"experiment_type": "standard_ppo"})

            self._write_json(os.path.join(cdir, "config.json"), C.load_config(None, [f'train.init_model="{pm.replace(os.sep, "/")}"']))
            self._write_json(os.path.join(cdir, "meta.json"), {
                "experiment_type": "standard_ppo",
                "init_model": {"path": pm, "sha256": psha},
            })
            self._write_json(os.path.join(cdir, "train_summary.json"), {"total_timesteps": 50000})

            lin = lineage.for_run(cdir, root=tmp)
            self.assertEqual(lin["status"], "partial")
            self.assertEqual(lin["current_ppo_steps"], 50000)
            self.assertIsNone(lin["inherited_ppo_steps"])
            self.assertIsNone(lin["cumulative_ppo_steps"])
            self.assertTrue(any("train_summary.json missing" in r for r in lin["unknown_reasons"]))

    def test_stored_lineage_adjusts_for_checkpoint_query(self):
        with tempfile.TemporaryDirectory() as tmp:
            rdir = os.path.join(tmp, "stored_run")
            stored = {
                "schema": lineage.SCHEMA, "status": "complete", "reconstructed": False,
                "current_ppo_steps": 200000, "inherited_ppo_steps": 600000, "cumulative_ppo_steps": 800000,
                "parent": {"source_run": "runs/p", "source_checkpoint": 600000, "init_model_verified": True},
                "behaviour_cloning": {"stages": 0, "total_samples": 0, "details": []},
                "predictive_simulation": None, "capabilities": [],
                "stages": [
                    {"kind": "ppo", "run": "runs/p", "checkpoint": 600000, "ppo_steps": 600000, "verified": True},
                    {"kind": "ppo", "run": "runs/stored_run", "checkpoint": "final", "ppo_steps": 200000, "verified": True},
                ],
                "unknown_reasons": [],
            }
            self._write_json(os.path.join(rdir, "meta.json"), {"lineage": stored})
            lin50 = lineage.for_run(rdir, checkpoint=50000, root=tmp)
            self.assertEqual(lin50["current_ppo_steps"], 50000)
            self.assertEqual(lin50["inherited_ppo_steps"], 600000)
            self.assertEqual(lin50["cumulative_ppo_steps"], 650000)
            self.assertEqual(lin50["stages"][-1]["checkpoint"], 50000)


class TestPropagationAcrossEvalReplayAndLab(unittest.TestCase):
    def test_evaluate_record_backward_compat_and_lineage_attachment(self):
        cfg = evaluate.run_config(STRONGEST_3CAP)
        r_old = evaluate.record(cfg, "ppo", {}, label="final", timesteps=200704)
        self.assertNotIn("lineage", r_old)
        lin = lineage.for_run(STRONGEST_3CAP)
        r_new = evaluate.record(cfg, "ppo", {}, label="final", timesteps=200704, lineage=lin)
        self.assertEqual(r_new["lineage"]["cumulative_ppo_steps"], 1001408)

    def test_replay_experiment_meta_and_training_params_propagate_lineage(self):
        cfg = evaluate.run_config(STRONGEST_3CAP)
        tp = replay.training_params(STRONGEST_3CAP, checkpoint=None, timesteps=200704)
        self.assertEqual(tp["timesteps"], 200704)
        self.assertEqual(tp["inherited_ppo_steps"], 800704)
        self.assertEqual(tp["cumulative_ppo_steps"], 1001408)
        self.assertEqual(tp["lineage_status"], "complete")

        exp = experiment_meta.build_experiment(
            STRONGEST_3CAP, cfg, checkpoint=None, checkpoint_timesteps=200704, suite_name="sto_fixed",
        )
        self.assertEqual(exp["training"]["trained_timesteps"], 200704)
        self.assertEqual(exp["training"]["inherited_ppo_steps"], 800704)
        self.assertEqual(exp["training"]["cumulative_ppo_steps"], 1001408)
        self.assertEqual(exp["training"]["lineage_status"], "complete")
        self.assertEqual(exp["lineage"]["cumulative_ppo_steps"], 1001408)

        # Validate embedded experiment block cleanly
        fake_replay = {
            "source": {"checkpoint": "final", "timesteps": 200704, "seed": cfg["train"]["seed"],
                       "objective": cfg["reward"]["objective"], "action_mask": "stationary",
                       "eval_seed": cfg["eval"]["seed"], "suite": "sto_fixed", "deterministic": False},
            "engine": {"frame_skip": cfg["env"]["frame_skip"], "max_episode_steps": cfg["env"]["max_episode_steps"]},
            "experiment": exp,
        }
        errors, _ = experiment_meta.validate_experiment(fake_replay)
        self.assertEqual(errors, [])

    def test_lab_server_and_library_expose_lineage(self):
        name = "bcft_3cap_abstain_escape_h40_bc_p80_200k_s1"
        ri = lab_server.run_info(name)
        self.assertEqual(ri["timesteps_done"], 200704)
        self.assertEqual(ri["lineage"]["inherited_ppo_steps"], 800704)
        self.assertEqual(ri["lineage"]["cumulative_ppo_steps"], 1001408)
        self.assertEqual(ri["lineage"]["bc_samples"], 82876)

        td = lab_server.training_detail(name)
        self.assertEqual(td["lineage"]["cumulative_ppo_steps"], 1001408)
        self.assertEqual(len(td["lineage"]["stages"]), 7)

        lib_detail = lab_library.Library().get(f"local:{name}")
        self.assertEqual(lib_detail["lineage"]["cumulative_ppo_steps"], 1001408)
        self.assertEqual(lib_detail["lineage"]["status"], "complete")
        self.assertEqual(len(lib_detail["lineage"]["capabilities"]), 3)


if __name__ == "__main__":
    unittest.main()


class TestBehaviourCloningActionSpace(unittest.TestCase):
    """A BC parent's stage reports the cloned policy's own action count: 8 for a joint hybrid BC, 5 for primitive planner BC."""

    def _bc_run(self, tmp, name, meta):
        d = os.path.join(tmp, name)
        os.makedirs(d)
        with open(os.path.join(d, "meta.json"), "w") as f:
            json.dump(dict(meta, experiment_type="planner_behaviour_cloning",
                           behaviour_cloning={"epochs": 12, "best_epoch": 6, "data_meta": {"pairs": 100, "validation_pairs": 10}}), f)
        with open(os.path.join(d, "config.json"), "w") as f:
            json.dump({}, f)
        with open(os.path.join(d, "model.zip"), "wb") as f:
            f.write(b"PK\x03\x04bc")
        return d

    def test_joint_hybrid_bc_parent_has_eight_actions(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = self._bc_run(tmp, "joint", {"hybrid": {"action_space_size": 8}})
            self.assertEqual(lineage.bc_action_space(json.load(open(os.path.join(d, "meta.json")))), 8)
            stage = lineage.for_run(d, root=tmp)["stages"][-1]
            self.assertEqual((stage["kind"], stage["action_space"]), ("behaviour_cloning", 8))

    def test_primitive_planner_bc_parent_keeps_five_actions(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = self._bc_run(tmp, "planner", {})
            stage = lineage.for_run(d, root=tmp)["stages"][-1]
            self.assertEqual((stage["action_space"], stage["capabilities"]), (5, []))
            self.assertEqual(lineage.for_bc_run(d, pairs=100, root=tmp)["stages"][-1]["action_space"], 5)   # planner_bc.py's call: unchanged default

    def test_strict_v2_a2_reports_its_bc_parent_with_eight_actions(self):
        run = "runs/strict_v2_a2_joint_auxprim_15k_50k_s1"
        if not os.path.isdir(run):
            self.skipTest("run not on this machine")
        # the trace from disk (what new runs record); the run's stored meta.json lineage predates the fix and is left as written
        bc = lineage.for_run(run, prefer_stored=False)["stages"][0]
        self.assertEqual((bc["kind"], bc["action_space"]), ("behaviour_cloning", 8))
        self.assertEqual([c["action_index"] for c in bc["capabilities"]], [5, 6, 7])
