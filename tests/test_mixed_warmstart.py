"""Mixed-tier manifests (tier='mixed') and hybrid-to-hybrid warm-starting (Discrete(5+M) -> Discrete(5+N))."""
import argparse
import json
import os
import tempfile
import unittest

import numpy as np

from skillforge import config as C
from skillforge.predictive.library import PredictiveLibrary
from skillforge.skills.diagnostic import build_diagnostic_library
from skillforge.skills.experimental import ExperimentalLibrary
from skillforge.skills.hybrid import HybridActionSpace
from skillforge.skills.hybrid_env import build_space
from skillforge.skills.library import (
    Library,
    MixedLibrary,
    RegistrationError,
    load_manifest,
    make_manifest,
    manifest_capabilities,
    snapshot_mixed,
    verify_manifest,
)
from tests.helpers import needs_native
from tests.test_capability import PROVENANCE, qualified_record

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

EXP_SRC = "def skill(state):\n    if state.time.ticks % 8 < 4:\n        return None\n    return UP\n"
PRED_SRC = (
    'CAPABILITY_KIND = "predictive"\n'
    "HORIZON = 8\n"
    'CONTINUATION = "controller"\n'
    "def skill(state):\n"
    "    best = None\n"
    "    best_v = None\n"
    "    for o in predict(state, HORIZON, CONTINUATION):\n"
    "        v = o.pellets_eaten - (100 if o.life_lost else 0)\n"
    "        if best_v is None or v > best_v:\n"
    "            best_v = v\n"
    "            best = o.action\n"
    "    return best\n"
)


def _row(idx, origin, tier=None, profile=None, library="runs/lib"):
    r = {
        "action_index": idx,
        "skill_id": f"s_{idx}",
        "version": 1,
        "sha256": f"{idx:064x}",
        "name": f"skill_{idx}",
        "origin": origin,
        "acceptance_mode": None,
        "profile": profile,
        "library": library,
    }
    if tier is not None:
        r["tier"] = tier
    return r


class MixedManifestTests(unittest.TestCase):
    def test_mixed_manifest_rules_and_hash_binding(self):
        rows = [_row(5, "llm_experimental", tier="experimental"), _row(6, "human_reference", tier="predictive", profile="predictive")]
        m = make_manifest(rows, tier="mixed")
        self.assertEqual(m["tier"], "mixed")
        self.assertFalse(m["production"])
        self.assertEqual(m["action_space_size"], 7)
        verify_manifest(m)

        # tampering fails verification
        with self.assertRaises(RegistrationError):
            verify_manifest(dict(m, production=True))

        # single-tier or empty rows are refused by tier="mixed"
        with self.assertRaises(RegistrationError):
            make_manifest([_row(5, "llm_experimental", tier="experimental")], tier="mixed")
        with self.assertRaises(RegistrationError):
            make_manifest([_row(5, "llm"), _row(6, "llm")], tier="mixed")
        with self.assertRaises(RegistrationError):
            make_manifest(
                [_row(5, "llm_experimental", tier="experimental"), _row(6, "llm_experimental", tier="experimental")],
                tier="mixed",
            )

        # existing untiered and experimental rules stay intact
        with self.assertRaises(RegistrationError):
            make_manifest(rows, tier=None)
        with self.assertRaises(RegistrationError):
            make_manifest(rows, tier="experimental")

    def test_snapshot_mixed_preserves_order_provenance_and_tier_isolation(self):
        with tempfile.TemporaryDirectory() as d:
            exp_lib = ExperimentalLibrary(os.path.join(d, "exp_lib"))
            exp_lib.register_experimental(EXP_SRC, "safe_pellet", "exp cap", {"name": "pellet"}, qualified_record(EXP_SRC), PROVENANCE)

            pred_lib = PredictiveLibrary(os.path.join(d, "pred_lib"))
            pred_lib.register_reference("safe_loop", "pred cap", PRED_SRC, {"source": "test"})

            out_file = os.path.join(d, "mixed", "mixed_manifest.json")
            m, path = snapshot_mixed([(exp_lib.root, "exp_001@v1"), (pred_lib.root, "pred_001@v1")], out=out_file)
            self.assertEqual(path, os.path.abspath(out_file))
            self.assertTrue(os.path.isfile(path))
            self.assertEqual((m["tier"], m["production"], m["action_space_size"]), ("mixed", False, 7))

            # exact action order and per-skill provenance
            r0, r1 = m["skills"]
            self.assertEqual((r0["action_index"], r0["skill_id"], r0["origin"], r0["tier"], r0["name"]), (5, "exp_001", "llm_experimental", "experimental", "safe_pellet"))
            self.assertEqual((r1["action_index"], r1["skill_id"], r1["origin"], r1["tier"], r1["name"]), (6, "pred_001", "human_reference", "predictive", "safe_loop"))
            self.assertIn("library_id", r1)
            self.assertIn("ref", r1)
            self.assertEqual(manifest_capabilities(m)[1]["ref"], r1["ref"])

            # idempotent when writing the exact same manifest; refuses overwriting with a different one
            m2, _ = snapshot_mixed([(exp_lib.root, "exp_001@v1"), (pred_lib.root, "pred_001@v1")], out=out_file)
            self.assertEqual(m2["manifest_hash"], m["manifest_hash"])
            with self.assertRaises(FileExistsError):
                snapshot_mixed([(pred_lib.root, "pred_001@v1"), (exp_lib.root, "exp_001@v1")], out=out_file)

            # single-tier libraries refuse to load a mixed manifest
            with self.assertRaises(RegistrationError):
                Library(pred_lib.root).load_sources(m)
            with self.assertRaises(RegistrationError):
                ExperimentalLibrary(exp_lib.root).load_sources(m)

            # HybridActionSpace gating: experimental row requires BOTH allow_non_production and allow_experimental
            with self.assertRaises(ValueError):
                HybridActionSpace.from_manifest(m, MixedLibrary())
            with self.assertRaises(ValueError):
                HybridActionSpace.from_manifest(m, MixedLibrary(), allow_non_production=True)
            with self.assertRaises(ValueError):
                HybridActionSpace.from_manifest(m, MixedLibrary(), allow_experimental=True)

            space = HybridActionSpace.from_manifest(m, allow_non_production=True, allow_experimental=True)
            self.assertEqual(space.size, 7)
            self.assertEqual(space.tier, "mixed")
            self.assertTrue(space.needs_simulation)
            meta = space.training_metadata()
            self.assertEqual(meta["tier"], "mixed")
            self.assertEqual(meta["action_map"], ["noop", "up", "down", "left", "right", "exp_001@v1", "pred_001@v1"])
            self.assertEqual(meta["skills"][0]["origin"], "llm_experimental")
            self.assertEqual(meta["skills"][0]["tier"], "experimental")
            self.assertEqual(meta["skills"][1]["origin"], "human_reference")
            self.assertEqual(meta["skills"][1]["tier"], "predictive")

            # tampering with a source file on disk is caught by MixedLibrary
            p = os.path.join(pred_lib.skill_dir("pred_001", 1), "skill.py")
            with open(p, "a", encoding="utf-8") as f:
                f.write("# tampered\n")
            with self.assertRaises(RegistrationError):
                MixedLibrary().load_sources(m)

    def test_mixed_manifest_without_experimental_refuses_allow_experimental_flag(self):
        with tempfile.TemporaryDirectory() as d:
            diag_lib, _ = build_diagnostic_library(os.path.join(d, "diag_lib"), [("always_up", "diag", "def skill(state):\n    return UP\n")])
            pred_lib = PredictiveLibrary(os.path.join(d, "pred_lib"))
            pred_lib.register_reference("safe_loop", "pred cap", PRED_SRC, {"source": "test"})
            m, _ = snapshot_mixed([(diag_lib.root, "diag_001@v1"), (pred_lib.root, "pred_001@v1")])
            with self.assertRaises(ValueError):
                HybridActionSpace.from_manifest(m, MixedLibrary())
            with self.assertRaises(ValueError):
                HybridActionSpace.from_manifest(m, MixedLibrary(), allow_non_production=True, allow_experimental=True)
            space = HybridActionSpace.from_manifest(m, MixedLibrary(), allow_non_production=True)
            self.assertEqual((space.size, space.tier), (7, "mixed"))

    def test_cli_snapshot_mixed(self):
        from skillforge.discovery import cli
        with tempfile.TemporaryDirectory() as d:
            exp_lib = ExperimentalLibrary(os.path.join(d, "exp_lib"))
            exp_lib.register_experimental(EXP_SRC, "safe_pellet", "exp cap", {"name": "pellet"}, qualified_record(EXP_SRC), PROVENANCE)
            pred_lib = PredictiveLibrary(os.path.join(d, "pred_lib"))
            pred_lib.register_reference("safe_loop", "pred cap", PRED_SRC, {"source": "test"})
            out = os.path.join(d, "out", "mixed.json")
            rc = cli.main(["library", "snapshot-mixed", "--entry", f"{exp_lib.root}:exp_001@v1", "--entry", f"{pred_lib.root}:pred_001@v1", "--out", out])
            self.assertEqual(rc, 0)
            m = load_manifest(out)
            self.assertEqual((m["tier"], m["action_space_size"]), ("mixed", 7))


@needs_native
class MixedEnvAndWarmstartTests(unittest.TestCase):
    def _build_libs(self, d):
        exp_lib = ExperimentalLibrary(os.path.join(d, "exp_lib"))
        exp_lib.register_experimental(EXP_SRC, "safe_pellet", "exp cap", {"name": "pellet"}, qualified_record(EXP_SRC), PROVENANCE)
        exp_manifest = exp_lib.snapshot()
        exp_manifest_path = os.path.join(exp_lib.root, "manifests", f"experimental_{exp_manifest['manifest_hash']}.json")

        pred_lib = PredictiveLibrary(os.path.join(d, "pred_lib"))
        pred_lib.register_reference("safe_loop", "pred cap", PRED_SRC, {"source": "test"})

        mixed_path = os.path.join(d, "mixed", "mixed_manifest.json")
        mixed_manifest, _ = snapshot_mixed([(exp_lib.root, "exp_001@v1"), (pred_lib.root, "pred_001@v1")], out=mixed_path)
        return exp_lib, exp_manifest, exp_manifest_path, pred_lib, mixed_manifest, mixed_path

    def test_build_space_make_env_and_replay_info_for_mixed_manifest(self):
        from skillforge.envs import make_env
        from skillforge.replay import hybrid_info
        with tempfile.TemporaryDirectory() as d:
            _, _, _, _, _, mixed_path = self._build_libs(d)
            cfg = C.load_config(
                None,
                [
                    'mask.mode="stationary"',
                    'reward.objective="speedrun"',
                    f"hybrid.manifest={json.dumps(mixed_path)}",
                    f"hybrid.library={json.dumps(os.path.dirname(mixed_path))}",
                    "hybrid.allow_non_production=true",
                    "hybrid.allow_experimental=true",
                ],
            )
            space = build_space(cfg)
            self.assertEqual((space.size, space.tier), (7, "mixed"))
            info = hybrid_info(cfg)
            self.assertEqual([s["name"] for s in info["skills"]], ["safe_pellet", "safe_loop"])
            env = make_env(cfg, noop_max=0)
            try:
                self.assertEqual(env.action_space.n, 7)
                obs, _ = env.reset(seed=1)
                mask = env.action_masks()
                self.assertEqual(len(mask), 7)
                act = 6 if mask[6] else (5 if mask[5] else int(np.flatnonzero(mask[:5])[0]))
                _, _, _, _, step_info = env.step(act)
                self.assertEqual(len(step_info["hybrid_available"]), 7)
            finally:
                env.close()

    def test_warmstart_widens_5_to_6_and_6_to_7_preserving_weights_and_distributions(self):
        import torch
        from sb3_contrib import MaskablePPO
        from diagnostics import hybrid_warmstart as hw
        from skillforge.envs import make_training_env, make_vec_env

        with tempfile.TemporaryDirectory() as d:
            exp_lib, exp_manifest, exp_manifest_path, _, mixed_manifest, mixed_path = self._build_libs(d)

            # 1) Primitive (5-action) source run -> widen to 6 (backward compatibility)
            prim_dir = os.path.join(d, "prim_run")
            os.makedirs(prim_dir)
            prim_cfg = C.load_config(None, ['mask.mode="stationary"', 'reward.objective="speedrun"', "policy.net_arch=[32, 32]"])
            with open(os.path.join(prim_dir, "config.json"), "w", encoding="utf-8") as f:
                json.dump(prim_cfg, f)
            venv5 = make_vec_env(prim_cfg, 1)
            try:
                m5 = MaskablePPO("MultiInputPolicy", venv5, seed=1, device="cpu", policy_kwargs=dict(net_arch=[32, 32]))
                m5.save(os.path.join(prim_dir, "model.zip"))
            finally:
                venv5.close()

            ws6_dir = os.path.join(d, "ws6")
            hw.main(argparse.Namespace(run=prim_dir, out=ws6_dir, capabilities=1, checkpoint=None, manifest=exp_manifest_path, init_prob=0.02, bias=None, sample_steps=30))
            with open(os.path.join(ws6_dir, "warmstart.json"), encoding="utf-8") as f:
                ws6_meta = json.load(f)
            self.assertEqual(ws6_meta["new_action_space"], "Discrete(6)")
            self.assertLess(ws6_meta["verification"]["primitive_distribution_max_abs_diff_caps_masked"], 1e-5)
            self.assertTrue(ws6_meta["verification"]["greedy_action_identical_caps_masked"])
            self.assertEqual(ws6_meta["verification"]["value_max_abs_diff"], 0.0)

            # 2) Hybrid (6-action) source run with a checkpoint -> widen to 7 (preserving rows 0..5 including exp_001!)
            hyb6_dir = os.path.join(d, "hyb6_run")
            os.makedirs(os.path.join(hyb6_dir, "checkpoints"))
            hyb6_cfg = C.load_config(
                None,
                [
                    'mask.mode="stationary"',
                    'reward.objective="speedrun"',
                    "policy.net_arch=[32, 32]",
                    f"hybrid.manifest={json.dumps(exp_manifest_path)}",
                    f"hybrid.library={json.dumps(exp_lib.root)}",
                    "hybrid.allow_non_production=true",
                    "hybrid.allow_experimental=true",
                ],
            )
            with open(os.path.join(hyb6_dir, "config.json"), "w", encoding="utf-8") as f:
                json.dump(hyb6_cfg, f)
            space6 = build_space(hyb6_cfg)
            with open(os.path.join(hyb6_dir, "meta.json"), "w", encoding="utf-8") as f:
                json.dump({"hybrid": space6.training_metadata()}, f)
            venv6 = make_vec_env(hyb6_cfg, 1)
            try:
                m6 = MaskablePPO("MultiInputPolicy", venv6, seed=2, device="cpu", policy_kwargs=dict(net_arch=[32, 32]))
                # give row 5 non-trivial learned weights so preservation is genuinely tested
                with torch.no_grad():
                    m6.policy.action_net.weight[5].fill_(0.25)
                    m6.policy.action_net.bias[5] = 0.75
                m6.save(os.path.join(hyb6_dir, "checkpoints", "model_600000_steps.zip"))
            finally:
                venv6.close()

            # rejects non-widening target
            with self.assertRaises(SystemExit):
                hw.main(argparse.Namespace(run=hyb6_dir, out=os.path.join(d, "bad_w"), capabilities=1, checkpoint=600000, manifest=None, init_prob=0.02, bias=None, sample_steps=15))

            # rejects a manifest with reversed capability order (action 5 != exp_001)
            bad_mixed = os.path.join(d, "mixed", "reversed.json")
            snapshot_mixed([(os.path.join(d, "pred_lib"), "pred_001@v1"), (exp_lib.root, "exp_001@v1")], out=bad_mixed)
            with self.assertRaises(SystemExit):
                hw.main(argparse.Namespace(run=hyb6_dir, out=os.path.join(d, "bad_m"), capabilities=2, checkpoint=600000, manifest=bad_mixed, init_prob=0.02, bias=None, sample_steps=15))

            # valid 6 -> 7 expansion
            ws7_dir = os.path.join(d, "ws7")
            hw.main(argparse.Namespace(run=hyb6_dir, out=ws7_dir, capabilities=2, checkpoint=600000, manifest=mixed_path, init_prob=0.02, bias=None, sample_steps=30))
            with open(os.path.join(ws7_dir, "warmstart.json"), encoding="utf-8") as f:
                ws7_meta = json.load(f)
            self.assertEqual((ws7_meta["source_action_space"], ws7_meta["new_action_space"]), ("Discrete(6)", "Discrete(7)"))
            self.assertEqual((ws7_meta["existing_capabilities"], ws7_meta["added_capabilities"]), (1, 1))
            self.assertEqual(ws7_meta["target_manifest_hash"], mixed_manifest["manifest_hash"])
            v7 = ws7_meta["verification"]
            self.assertLess(v7["existing_distribution_max_abs_diff_new_caps_masked"], 1e-5)
            self.assertLess(v7["existing_capability_max_abs_diff_new_caps_masked"], 1e-5)
            self.assertTrue(v7["greedy_action_identical_caps_masked"])
            self.assertEqual(v7["value_max_abs_diff"], 0.0)

            # verify exact tensor preservation on disk
            src6 = MaskablePPO.load(os.path.join(hyb6_dir, "checkpoints", "model_600000_steps.zip"), device="cpu")
            dst7 = MaskablePPO.load(os.path.join(ws7_dir, "model.zip"), device="cpu")
            sd6, sd7 = src6.policy.state_dict(), dst7.policy.state_dict()
            for k in sd6:
                if not k.startswith("action_net"):
                    self.assertTrue(torch.equal(sd6[k], sd7[k]), k)
            self.assertTrue(torch.equal(sd6["action_net.weight"], sd7["action_net.weight"][:6]))
            self.assertTrue(torch.equal(sd6["action_net.bias"], sd7["action_net.bias"][:6]))
            self.assertTrue(torch.equal(sd7["action_net.weight"][6], torch.zeros_like(sd7["action_net.weight"][6])))

            # verify train.py's init_model path loads the 7-action warmstart into a mixed-manifest Discrete(7) PPO cleanly
            hyb7_cfg = C.load_config(
                None,
                [
                    'mask.mode="stationary"',
                    'reward.objective="speedrun"',
                    "policy.net_arch=[32, 32]",
                    "train.n_envs=1",
                    f"train.init_model={json.dumps(os.path.join(ws7_dir, 'model.zip'))}",
                    f"hybrid.manifest={json.dumps(mixed_path)}",
                    f"hybrid.library={json.dumps(os.path.dirname(mixed_path))}",
                    "hybrid.allow_non_production=true",
                    "hybrid.allow_experimental=true",
                ],
            )
            venv7 = make_training_env(hyb7_cfg)
            try:
                m7 = MaskablePPO("MultiInputPolicy", venv7, seed=1, device="cpu", policy_kwargs=dict(net_arch=[32, 32]))
                m7.policy.load_state_dict(dst7.policy.state_dict())
                self.assertEqual(m7.action_space.n, 7)
            finally:
                venv7.close()

    def test_real_workspace_exp001_and_safe_looping_h60_warmstart_dry_run(self):
        exp_dir = os.path.join(ROOT, "runs", "ra_experimental_library")
        pred_dir = os.path.join(ROOT, "runs", "scratch", "safe_looping_h60_library")
        src_run = os.path.join(ROOT, "runs", "bcft_exp001_combined_600k_s1")
        src_ckpt = os.path.join(src_run, "checkpoints", "model_600000_steps.zip")
        if not (os.path.isdir(exp_dir) and os.path.isdir(pred_dir) and os.path.isfile(src_ckpt)):
            self.skipTest("workspace 600k checkpoint or capability libraries not present")

        import torch
        from sb3_contrib import MaskablePPO
        from diagnostics import hybrid_warmstart as hw
        from skillforge.envs import make_env

        with tempfile.TemporaryDirectory() as d:
            mixed_path = os.path.join(d, "mixed_exp001_safe_looping_h60.json")
            m, _ = snapshot_mixed([(exp_dir, "exp_001@v1"), (pred_dir, "pred_001@v1")], out=mixed_path)
            self.assertEqual((m["tier"], m["production"], m["action_space_size"]), ("mixed", False, 7))
            self.assertEqual(m["skills"][0]["library"], "runs/ra_experimental_library")
            self.assertEqual(m["skills"][1]["library"], "runs/scratch/safe_looping_h60_library")

            ws_dir = os.path.join(d, "ws7")
            hw.main(argparse.Namespace(run=src_run, out=ws_dir, capabilities=2, checkpoint=600000, manifest=mixed_path, init_prob=0.02, bias=None, sample_steps=30))
            with open(os.path.join(ws_dir, "warmstart.json"), encoding="utf-8") as f:
                ws_meta = json.load(f)
            self.assertEqual((ws_meta["source_action_space"], ws_meta["new_action_space"]), ("Discrete(6)", "Discrete(7)"))
            self.assertLess(ws_meta["verification"]["existing_distribution_max_abs_diff_new_caps_masked"], 1e-5)
            self.assertLess(ws_meta["verification"]["existing_capability_max_abs_diff_new_caps_masked"], 1e-5)
            self.assertTrue(ws_meta["verification"]["greedy_action_identical_caps_masked"])
            self.assertEqual(ws_meta["verification"]["value_max_abs_diff"], 0.0)

            src6 = MaskablePPO.load(src_ckpt, device="cpu")
            dst7 = MaskablePPO.load(os.path.join(ws_dir, "model.zip"), device="cpu")
            self.assertTrue(torch.equal(src6.policy.state_dict()["action_net.weight"], dst7.policy.state_dict()["action_net.weight"][:6]))
            self.assertTrue(torch.equal(src6.policy.state_dict()["action_net.bias"], dst7.policy.state_dict()["action_net.bias"][:6]))

            # verify mixed 7-action env initializes and steps cleanly with the real model
            cfg7 = C.load_config(
                None,
                [
                    'mask.mode="stationary"',
                    'reward.objective="profile_combined"',
                    f"hybrid.manifest={json.dumps(mixed_path)}",
                    f"hybrid.library={json.dumps(d)}",
                    "hybrid.allow_non_production=true",
                    "hybrid.allow_experimental=true",
                ],
            )
            env = make_env(cfg7, noop_max=0)
            try:
                obs, _ = env.reset(seed=1)
                mask = env.action_masks()
                self.assertEqual(len(mask), 7)
                act = int(dst7.predict(obs, deterministic=True, action_masks=mask)[0])
                self.assertTrue(mask[act])
                env.step(act)
            finally:
                env.close()


if __name__ == "__main__":
    unittest.main()
