"""Model Library > Load settings / Retrain for hybrid runs trained on a mixed-tier capability manifest.

A mixed manifest (skillforge.skills.library.snapshot_mixed) sits in its own folder, outside any library's manifests/ directory. The
Skills catalogue must still list it (after verifying its hash) so the training form can restore the capability set, and the form must
never fall back to Standard PPO when a hybrid configuration cannot be resolved.

    .\\.venv\\Scripts\\python -W ignore -m unittest tests.test_lab_mixed_manifest -v

Synthetic libraries and runs in temporary folders; no training."""
import json, os, shutil, sys, tempfile, unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from lab import server as S                                          # noqa: E402
from lab import skills as skills_mod                                 # noqa: E402
from skillforge import config as C                                   # noqa: E402
from skillforge.predictive.library import PredictiveLibrary          # noqa: E402
from skillforge.skills.experimental import ExperimentalLibrary       # noqa: E402
from skillforge.skills.library import snapshot_mixed                 # noqa: E402
from tests.test_capability import PROVENANCE, qualified_record       # noqa: E402
from tests.test_gameplay_ablation import CAP5_SRC, CAP6_SRC          # noqa: E402
from tests.test_library import make_run                              # noqa: E402


class MixedManifestLoadSettings(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="sf_mixed_lab_")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.runs = os.path.join(self.tmp, "runs")
        os.makedirs(self.runs)
        for p in (mock.patch.object(S, "RUNS_DIR", self.runs), mock.patch.object(S, "ROOT", self.tmp)):
            p.start()
            self.addCleanup(p.stop)
        cwd = os.getcwd()
        os.chdir(self.tmp)                                           # config paths are relative to the repository root
        self.addCleanup(os.chdir, cwd)
        exp = ExperimentalLibrary(os.path.join(self.runs, "scratch", "exp_lib"))
        exp.register_experimental(CAP5_SRC, "safe_pellets", "cap 5", {"name": "pellets"}, qualified_record(CAP5_SRC), PROVENANCE)
        pred = PredictiveLibrary(os.path.join(self.runs, "scratch", "pred_lib"))
        pred.register_reference("safe_looping", "cap 6", CAP6_SRC, {"source": "test"})
        self.mixed_path = os.path.join(self.runs, "scratch", "mixed_set", "mixed_manifest.json")
        self.manifest, _ = snapshot_mixed([(exp.root, "exp_001@v1"), (pred.root, "pred_001@v1")], out=self.mixed_path)

    def rel(self, path):
        return os.path.relpath(path, self.tmp).replace(os.sep, "/")

    def make_hybrid_run(self, name="strict_mixed", **extra):
        sets = ['mask.mode="stationary"', 'reward.objective="speedrun"', 'env.collision_mode="strict"', "ppo.ent_coef=0.02",
                f"hybrid.manifest={json.dumps(self.rel(self.mixed_path))}",
                f"hybrid.library={json.dumps(self.rel(os.path.dirname(self.mixed_path)))}",
                "hybrid.allow_non_production=true", "hybrid.allow_experimental=true"]
        cfg = C.load_config(None, sets)
        d = make_run(self.runs, name, cfg)
        meta = json.load(open(os.path.join(d, "meta.json")))
        meta["hybrid"] = {"manifest_hash": self.manifest["manifest_hash"], "action_space_size": self.manifest["action_space_size"]}
        json.dump(meta, open(os.path.join(d, "meta.json"), "w"))
        return cfg, meta

    # -- the catalogue

    def test_a_mixed_manifest_outside_any_manifests_folder_is_listed_and_verified(self):
        rows = [r for r in S.manifest_choices() if r["tier"] == "mixed"]
        self.assertEqual(len(rows), 1)
        r = rows[0]
        self.assertEqual(r["manifest_hash"], self.manifest["manifest_hash"])
        self.assertTrue(r["file"].endswith("scratch/mixed_set/mixed_manifest.json"))
        self.assertTrue(r["library"].endswith("scratch/mixed_set"))      # hybrid.library = the manifest's folder, as stored by training
        self.assertFalse(r["production"])
        self.assertTrue(r["experimental"])
        self.assertEqual(len(r["skills"]), 2)

    def test_a_tampered_mixed_manifest_is_not_listed_and_is_reported(self):
        m = json.load(open(self.mixed_path))
        m["skills"][0]["name"] = "edited"                           # the recorded manifest_hash no longer matches the content
        json.dump(m, open(self.mixed_path, "w"))
        cat = skills_mod.Catalogue(runs_dir=self.runs).manifests()
        self.assertEqual([r for r in cat["manifests"] if r["tier"] == "mixed"], [])
        self.assertTrue(any("not a valid mixed manifest" in p for p in cat["problems"]), cat["problems"])

    def test_experimental_opt_in_follows_the_manifest_contents(self):
        errors = []
        h = S.hybrid_sets({"manifest": S.manifest_choices()[-1]["id"], "allow_non_production": True}, [], errors)
        self.assertEqual(errors, [])
        self.assertIn("hybrid.allow_experimental=true", h["sets"])
        self.assertIn("hybrid.allow_non_production=true", h["sets"])
        self.assertIn('mask.mode="stationary"', h["sets"])

    # -- Load settings

    def test_load_settings_restores_the_mixed_hybrid_configuration_and_its_training_hash(self):
        cfg, meta = self.make_hybrid_run()
        fs = S.form_settings("local:strict_mixed")
        spec = fs["spec"]
        self.assertIsNotNone(spec["hybrid"])
        self.assertTrue(spec["hybrid"]["allow_non_production"])
        self.assertNotIn("hybrid_unresolved", spec)
        self.assertTrue(fs["plan"]["ok"], fs["plan"]["errors"])
        self.assertEqual(fs["plan"]["training_hash"], meta["training_hash"])            # the command reproduces the stored configuration
        self.assertTrue(fs["reproduces_settings"], (fs["notes"], fs["differences"]))
        cmd = fs["plan"]["command"]
        for part in ("hybrid.manifest=", "hybrid.allow_experimental=true", "hybrid.allow_non_production=true", 'env.collision_mode="strict"',
                     "ppo.ent_coef=0.02", "mask.mode="):
            self.assertTrue(part in cmd or part in spec["extra_sets"], part)
        self.assertIn("from scratch", " ".join(fs["notes"]))                              # retraining is still not a continuation

    def test_an_unresolvable_manifest_never_becomes_standard_ppo(self):
        self.make_hybrid_run()
        os.remove(self.mixed_path)
        fs = S.form_settings("local:strict_mixed")
        spec = fs["spec"]
        self.assertIsNone(spec["hybrid"])
        self.assertEqual(spec["hybrid_unresolved"]["manifest_hash"], self.manifest["manifest_hash"])
        self.assertEqual(spec["variant"], "hybrid_single_step")
        self.assertNotEqual(spec["variant"], "standard")
        self.assertFalse(fs["plan"]["ok"])
        self.assertTrue(any("needs a capability set" in e and "not on this machine" in e for e in fs["plan"]["errors"]), fs["plan"]["errors"])
        self.assertFalse(spec["hybrid_unresolved"]["present"])
        self.assertTrue(any("never falls back to Standard PPO" in n for n in fs["notes"]), fs["notes"])

    def test_standard_runs_are_unchanged(self):
        make_run(self.runs, "plain", C.load_config(None, ['reward.objective="speedrun"']))
        fs = S.form_settings("local:plain")
        self.assertIsNone(fs["spec"]["hybrid"])
        self.assertNotIn("hybrid_unresolved", fs["spec"])
        self.assertNotIn("variant", fs["spec"])
        self.assertTrue(fs["plan"]["ok"], fs["plan"]["errors"])


if __name__ == "__main__":
    unittest.main()
