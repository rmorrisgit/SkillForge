"""Lightweight reproducibility tests for the 7-stage 3-capability Hybrid PPO experiment and metadata-only replay backfill."""
import json
import os
import tempfile
import unittest

from diagnostics import reproduce_3cap as r3
from skillforge import config as C
from skillforge import experiment_meta, replay
from skillforge.skills.experimental import ExperimentalLibrary
from skillforge.skills.hybrid import HybridActionSpace
from skillforge.skills.library import MixedLibrary, load_manifest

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
        res = r3.check_reproducibility(RUN_3CAP if os.path.isdir(RUN_3CAP) else None)
        self.assertTrue(res["ok"], f"reproducibility check failed: {res['problems']}")
        self.assertEqual(len(res["capabilities"]), 3)
        self.assertEqual([c["origin"] for c in res["capabilities"]], ["llm_experimental", "human_reference", "human_reference"])
        self.assertEqual(len(res["configs"]), 3)
        if res["lineage"] is not None:
            self.assertEqual(res["lineage"]["status"], "complete")
            self.assertEqual(res["lineage"]["cumulative_ppo_steps"], 1001408)
            self.assertEqual(res["lineage"]["inherited_ppo_steps"], 800704)
            self.assertEqual(res["lineage"]["bc_samples"], 82876)
            self.assertEqual(res["lineage"]["stages"], 7)

    def test_existing_replay_metadata_only_lineage_backfill_and_verification(self):
        """Existing replay receives verified cumulative lineage metadata without re-simulating and still verifies cleanly."""
        if not (os.path.isfile(REPLAY_3CAP) and os.path.isdir(RUN_3CAP)):
            self.skipTest("local 3-cap replay or run not present")
        with open(REPLAY_3CAP, encoding="utf-8") as f:
            orig = json.load(f)
        updated, lin, err = replay.backfill_lineage(orig)
        self.assertIsNone(err)
        self.assertEqual(lin["cumulative_ppo_steps"], 1001408)
        self.assertEqual(updated["source"]["training"]["inherited_ppo_steps"], 800704)
        self.assertEqual(updated["source"]["training"]["cumulative_ppo_steps"], 1001408)
        self.assertEqual(updated["experiment"]["training"]["cumulative_ppo_steps"], 1001408)
        self.assertEqual(updated["experiment"]["lineage"]["cumulative_ppo_steps"], 1001408)
        # Actions, telemetry, outcome, and extensions stay untouched
        self.assertEqual(updated["actions"], orig["actions"])
        self.assertEqual(updated["outcome"], orig["outcome"])
        self.assertEqual(updated["experiment"]["extensions"], orig["experiment"]["extensions"])
        errors, _ = experiment_meta.validate_experiment(updated)
        self.assertEqual(errors, [])

        # Refuses to attach lineage when training_hash mismatches
        bad = json.loads(json.dumps(orig))
        bad["source"]["training_hash"] = "0000000000000000"
        _, _, err_bad = replay.backfill_lineage(bad)
        self.assertIsNotNone(err_bad)
        self.assertIn("training_hash mismatch", err_bad)


if __name__ == "__main__":
    unittest.main()
