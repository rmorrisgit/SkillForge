"""Lightweight reproducibility tests for the 7-stage 3-capability Hybrid PPO experiment and metadata-only replay backfill."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from diagnostics import reproduce_3cap as r3
from skillforge import config as C
from skillforge import experiment_meta, replay
from skillforge import evaluate
from skillforge.skills.experimental import ExperimentalLibrary
from skillforge.skills.hybrid import HybridActionSpace
from skillforge.skills.library import MixedLibrary, load_manifest
from tests.helpers import require_historical_artifacts
from tests.lineage_fixtures import seven_stage_lineage

REPLAY_3CAP = "pacman_gym/web/replays/bcft_3cap_abstain_escape_h40_bc_p80_200k_s1_final_det_noop30_4.json"
RUN_3CAP = "runs/bcft_3cap_abstain_escape_h40_bc_p80_200k_s1"


class TestReproduce3Cap(unittest.TestCase):
    def test_clean_clone_library_and_manifest_materialization(self):
        """From a clean empty runs directory, setup_libraries materializes all 3 libraries and 1/2/3-cap manifests cleanly."""
        with tempfile.TemporaryDirectory() as tmp:
            res = r3.setup_libraries(runs_root=tmp)
            # 1-cap experimental manifest reproduces exact pinned hash
            m1_info = res["manifests"]["1cap"]
            self.assertEqual(m1_info["action_space_size"], 6)
            self.assertEqual(m1_info["manifest_hash"], r3.EXPECTED_MANIFEST_HASHES["1cap"])
            m1 = load_manifest(m1_info["path"])
            sp1 = HybridActionSpace.from_manifest(
                m1, ExperimentalLibrary(res["libraries"]["exp_001"]),
                allow_non_production=True, allow_experimental=True,
            )
            self.assertEqual(sp1.size, 6)
            self.assertEqual(m1["skills"][0]["origin"], "llm_experimental")

            # 2-cap mixed manifest loads cleanly with exact origins and action indices
            m2 = load_manifest(res["manifests"]["2cap"]["path"])
            self.assertEqual(m2["action_space_size"], 7)
            self.assertEqual([s["skill_id"] for s in m2["skills"]], ["exp_001", "pred_001"])
            self.assertEqual([s["origin"] for s in m2["skills"]], ["llm_experimental", "human_reference"])
            sp2 = HybridActionSpace.from_manifest(
                m2, MixedLibrary(), allow_non_production=True, allow_experimental=True,
            )
            self.assertEqual(sp2.size, 7)

            # 3-cap mixed manifest loads cleanly with exact origins, hashes, and action indices 5, 6, 7
            m3 = load_manifest(res["manifests"]["3cap"]["path"])
            self.assertEqual(m3["action_space_size"], 8)
            self.assertEqual([s["action_index"] for s in m3["skills"]], [5, 6, 7])
            self.assertEqual([s["skill_id"] for s in m3["skills"]], ["exp_001", "pred_001", "pred_002"])
            self.assertEqual([s["origin"] for s in m3["skills"]], ["llm_experimental", "human_reference", "human_reference"])
            self.assertEqual([s["sha256"] for s in m3["skills"]], [s["sha256"] for s in r3.CAPABILITY_SPECS])
            sp3 = HybridActionSpace.from_manifest(
                m3, MixedLibrary(), allow_non_production=True, allow_experimental=True,
            )
            self.assertEqual(sp3.size, 8)

            # Idempotent second run succeeds cleanly without overwriting
            res2 = r3.setup_libraries(runs_root=tmp)
            self.assertEqual(res2["manifests"]["3cap"]["manifest_hash"], res["manifests"]["3cap"]["manifest_hash"])

    def test_check_reproducibility_passes_for_configs_capabilities_and_reference_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = seven_stage_lineage(tmp)
            load_experiment = r3.load_experiment

            def fixture_experiment(name):
                exp = load_experiment(name)
                weights = Path(tmp) / f"{name}-fixture.zip"
                weights.write_bytes(f"synthetic config hash input: {name}".encode())
                exp["sets"] = [s for s in exp["sets"] if not s.startswith("train.init_model=")]
                exp["sets"].append(f"train.init_model={json.dumps(weights.as_posix())}")
                return exp

            with mock.patch.object(r3, "load_experiment", side_effect=fixture_experiment):
                res = r3.check_reproducibility(str(fixture["final"]))
            self._check_reproducibility(res, 1010, 800, 153)

    def test_historical_reproduction_of_configs_capabilities_and_reference_run(self):
        require_historical_artifacts(self, "runs/planner_bc/bc_d1h64_exp001_warmstart/model.zip",
                                     "runs/planner_bc/bc_d1h64_exp001_warmstart/warmstart.json",
                                     "runs/scratch/bcft_exp001_600k_to_7act_warmstart/model.zip",
                                     "runs/scratch/bcft_exp001_h60_to_8act_bc_p80/model.zip",
                                     *(os.path.join(RUN_3CAP, name) for name in ("config.json", "meta.json", "train_summary.json", "model.zip")))
        self._check_reproducibility(r3.check_reproducibility(RUN_3CAP), 1001408, 800704, 82876)

    def _check_reproducibility(self, res, cumulative, inherited, samples):
        self.assertTrue(res["ok"], f"reproducibility check failed: {res['problems']}")
        self.assertEqual(len(res["capabilities"]), 3)
        self.assertEqual([c["origin"] for c in res["capabilities"]], ["llm_experimental", "human_reference", "human_reference"])
        self.assertEqual(len(res["configs"]), 3)
        self.assertIsNotNone(res["lineage"])
        self.assertEqual(res["lineage"]["status"], "complete")
        self.assertEqual(res["lineage"]["cumulative_ppo_steps"], cumulative)
        self.assertEqual(res["lineage"]["inherited_ppo_steps"], inherited)
        self.assertEqual(res["lineage"]["bc_samples"], samples)
        self.assertEqual(res["lineage"]["stages"], 7)

    def test_existing_replay_metadata_only_lineage_backfill_and_verification(self):
        """Construct a short fixture replay and backfill metadata without another simulation."""
        with tempfile.TemporaryDirectory() as tmp:
            run = str(seven_stage_lineage(tmp)["final"])
            cfg = evaluate.run_config(run)
            actions = [0] * 12
            metrics, _ = replay.simulate(0, actions, cfg["env"]["frame_skip"], collision_mode=C.collision_mode(cfg))
            episode = {"noop_start": 0, "actions": actions, "metrics": metrics, "telemetry": {}}
            orig = replay.replay_from_episode(run, cfg, episode, 0, 210, "sto_fixed", "index:0", title="synthetic lineage fixture")
            orig["experiment"].pop("lineage")
            for training in (orig["source"]["training"], orig["experiment"]["training"]):
                for key in ("inherited_ppo_steps", "cumulative_ppo_steps", "lineage_status"):
                    training.pop(key, None)
            updated = self._check_backfill(orig, run, tmp, cumulative=1010, inherited=800)
            self.assertEqual(replay.hard_problems(replay.verify(updated)), [])

    def test_historical_replay_metadata_only_lineage_backfill_and_verification(self):
        require_historical_artifacts(self, REPLAY_3CAP, *(os.path.join(RUN_3CAP, name) for name in
                                     ("config.json", "meta.json", "train_summary.json", "model.zip")))
        with open(REPLAY_3CAP, encoding="utf-8") as f:
            orig = json.load(f)
        self._check_backfill(orig, RUN_3CAP, None, cumulative=1001408, inherited=800704)

    def _check_backfill(self, orig, run, root, cumulative, inherited):
        self.assertEqual(orig["source"]["run"], os.path.basename(run))
        with mock.patch.object(replay, "simulate", side_effect=AssertionError("backfill must not simulate gameplay")):
            updated, lin, err = replay.backfill_lineage(orig, root=root)
        self.assertIsNone(err)
        self.assertEqual(lin["cumulative_ppo_steps"], cumulative)
        self.assertEqual(updated["source"]["training"]["inherited_ppo_steps"], inherited)
        self.assertEqual(updated["source"]["training"]["cumulative_ppo_steps"], cumulative)
        self.assertEqual(updated["experiment"]["training"]["cumulative_ppo_steps"], cumulative)
        self.assertEqual(updated["experiment"]["lineage"]["cumulative_ppo_steps"], cumulative)
        # Actions, telemetry, outcome, and extensions stay untouched
        self.assertEqual(updated["actions"], orig["actions"])
        self.assertEqual(updated["telemetry"], orig["telemetry"])
        self.assertEqual(updated["outcome"], orig["outcome"])
        self.assertEqual(updated["experiment"]["extensions"], orig["experiment"]["extensions"])
        errors, _ = experiment_meta.validate_experiment(updated)
        self.assertEqual(errors, [])

        # Refuses to attach lineage when training_hash mismatches
        bad = json.loads(json.dumps(orig))
        bad["source"]["training_hash"] = "0000000000000000"
        _, _, err_bad = replay.backfill_lineage(bad, root=root)
        self.assertIsNotNone(err_bad)
        self.assertIn("training_hash mismatch", err_bad)
        return updated


if __name__ == "__main__":
    unittest.main()
