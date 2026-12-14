"""End-to-end verification of bundled reference_runs/ and Lab integration in an isolated fresh checkout.

    .\\.venv\\Scripts\\python -W ignore -m unittest tests.test_reference_runs_bundle -v

Simulates a fresh checkout with copies of capabilities/ and reference_runs/ and NO runs/ directory at all,
changing cwd into the temporary root so existing local runs/ cannot mask missing bundled dependencies."""
import json
import os
import re
import shutil
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from lab import capabilities as CAP
from lab import library as LIB
from lab import server as SRV
from skillforge import config as CFG
from skillforge import evaluate as EV
from skillforge import hybrid_pipeline as HP
from skillforge import replay as REP
from skillforge.skills import library as SL

CAP_SRC = os.path.join(ROOT, "capabilities")
REF_SRC = os.path.join(ROOT, "reference_runs")
EXPECTED_REFS = [
    "std_profile_combined_s1",
    "strict_pipeline_reference_s1",
    "strict_v2_a2_joint_auxprim_15k_50k_s1",
    "strict_v2_a2_joint_auxprim_15k_plus100k_s1",
]
EXPECTED_3CAP_HASH = "634496e87197af70b54e8c553fa678828c559e1727f60026cd3732cbc10aad0a"


class IsolatedFreshCheckout(unittest.TestCase):
    """Temporary repo root containing only capabilities/ and reference_runs/ (no runs/)."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = os.path.realpath(tempfile.mkdtemp(prefix="sf_ref_bundle_"))
        shutil.copytree(CAP_SRC, os.path.join(cls.tmp, "capabilities"))
        shutil.copytree(REF_SRC, os.path.join(cls.tmp, "reference_runs"))
        cls.runs_dir = os.path.join(cls.tmp, "runs")
        cls.ref_dir = os.path.join(cls.tmp, "reference_runs")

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


class TestReferenceBundleIntegrity(IsolatedFreshCheckout):
    def test_no_machine_paths_or_excluded_artifacts_in_reference_runs(self):
        pat = re.compile(r"[A-Za-z]:\\\\Users|[A-Za-z]:/Users|/home/")
        for dp, dns, fns in os.walk(self.ref_dir):
            self.assertNotIn("checkpoints", dns, dp)
            self.assertNotIn("monitor", dns, dp)
            self.assertNotIn("demos.npz", fns, dp)
            for fn in fns:
                if fn.endswith((".json", ".jsonl")):
                    txt = open(os.path.join(dp, fn), encoding="utf-8").read()
                    self.assertNotRegex(txt, pat, os.path.join(dp, fn))

    def test_hybrid_pipeline_validate_dependencies_without_local_runs(self):
        self.assertFalse(os.path.exists(self.runs_dir))
        pcfg = json.load(open(os.path.join(self.ref_dir, "strict_pipeline_reference_s1", "pipeline_config.json"), encoding="utf-8"))
        out_dir = os.path.join(self.runs_dir, "_validate_only")
        dep = HP.validate_dependencies(pcfg, out_dir, root=self.tmp)
        self.assertEqual(dep["manifest_hash"], EXPECTED_3CAP_HASH)
        self.assertEqual(dep["n_capabilities"], 3)
        self.assertTrue(os.path.realpath(dep["manifest_path"]).startswith(os.path.realpath(os.path.join(self.tmp, "capabilities"))))

    def test_all_reference_models_load_and_step_cleanly(self):
        self.assertFalse(os.path.exists(self.runs_dir))
        expected = {
            "strict_v2_a2_joint_auxprim_15k_plus100k_s1": (8, "strict"),
            "strict_v2_a2_joint_auxprim_15k_50k_s1": (8, "strict"),
            "strict_pipeline_reference_s1": (8, "strict"),
            "std_profile_combined_s1": (5, "legacy"),
        }
        for name, (n_actions, cm) in expected.items():
            folder = LIB.run_folder(self.ref_dir, name)
            cfg = EV.run_config(folder)
            self.assertEqual(CFG.collision_mode(cfg), cm, name)
            EV.verify_run_manifest(folder, cfg)
            model = EV.load_model(folder)
            self.assertEqual(model.action_space.n, n_actions, name)
            envs = EV.make_eval_envs(cfg)
            try:
                venv = next(iter(envs.values()))
                obs = venv.reset()
                act = EV.policy_act(model, cfg, venv, True)
                a = act(obs)
                venv.step(a)
            finally:
                EV.close_all(envs)

    def test_bundled_reference_replays_verify(self):
        rdir = os.path.join(self.ref_dir, "strict_v2_a2_joint_auxprim_15k_50k_s1", "replays")
        files = sorted(f for f in os.listdir(rdir) if f.endswith(".json"))
        self.assertEqual(len(files), 2)
        for fn in files:
            data = json.load(open(os.path.join(rdir, fn), encoding="utf-8"))
            problems = REP.verify(data)
            self.assertEqual(problems, [], f"{fn}: {problems}")

    def test_lineage_keeps_ppo_steps_separate_from_bc_samples(self):
        lib = SRV.library()
        e_plus = lib.get("reference:strict_v2_a2_joint_auxprim_15k_plus100k_s1")
        lin = e_plus["lineage"]
        self.assertEqual(lin["current_ppo_steps"], 100352)
        self.assertEqual(lin["cumulative_ppo_steps"], 151552)
        self.assertEqual(lin["behaviour_cloning"]["total_samples"], 15000)


class TestReferenceLabIntegration(IsolatedFreshCheckout):
    def test_lab_discovers_reference_and_local_runs_without_duplicates(self):
        self.assertEqual(SRV.run_names(), EXPECTED_REFS)
        for name in EXPECTED_REFS:
            self.assertTrue(SRV.is_reference_run(name))
            info = SRV.run_info(name)
            self.assertEqual(info["source"], "reference")
            self.assertTrue(info["read_only"])

        # Add one distinct local run and one local run with the same name as a reference run
        from tests.test_library import make_run
        cfg = CFG.load_config(None, ['mask.mode="stationary"'])
        make_run(self.runs_dir, "local_only_run", cfg)
        make_run(self.runs_dir, "std_profile_combined_s1", cfg)

        names = SRV.run_names()
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(names, sorted(EXPECTED_REFS + ["local_only_run"]))
        self.assertFalse(SRV.is_reference_run("local_only_run"))
        self.assertFalse(SRV.is_reference_run("std_profile_combined_s1"))
        self.assertTrue(SRV.is_reference_run("strict_pipeline_reference_s1"))

        # Capabilities evaluation lists also deduplicate (local wins)
        pr = CAP.policy_runs(self.runs_dir)
        self.assertEqual(len(pr), len({r["run"] for r in pr}))
        by_name = {r["run"]: r["source"] for r in pr}
        self.assertEqual(by_name["local_only_run"], "local")
        self.assertEqual(by_name["std_profile_combined_s1"], "local")

    def test_reference_replays_are_served_and_read_only_guards_hold(self):
        lib = SRV.library()
        e = lib.get("reference:strict_v2_a2_joint_auxprim_15k_50k_s1")
        self.assertEqual(len(e["replays"]), 2)
        r0 = e["replays"][0]
        self.assertIn("/api/library/replay/reference:strict_v2_a2_joint_auxprim_15k_50k_s1/", r0["url"])
        rpath = lib.replay_file("reference:strict_v2_a2_joint_auxprim_15k_50k_s1", r0["file"])
        self.assertTrue(os.path.isfile(rpath))

        td = SRV.training_detail("strict_v2_a2_joint_auxprim_15k_50k_s1")
        self.assertEqual(len(td["replays"]), 2)
        self.assertTrue(td["run"]["read_only"])

        # Read-only 403 protection on mutating endpoints
        with self.assertRaises(SRV.ApiError) as cm:
            SRV.evaluate_plan({"run": "std_profile_combined_s1"})
        self.assertEqual(cm.exception.status, 403)
        with self.assertRaises(SRV.ApiError) as cm:
            SRV.queue_games("std_profile_combined_s1", "final")
        self.assertEqual(cm.exception.status, 403)
        with self.assertRaises(CAP.CapabilityError) as cm:
            CAP.build_manifest({"library": "capabilities/libraries/safe_looping_h60_library", "selection": ["pred_001@v1"]}, runs_dir=self.runs_dir)
        self.assertEqual(cm.exception.status, 403)

    def test_evaluation_plans_read_reference_and_write_to_runs(self):
        pr = CAP.policy_runs(self.runs_dir)
        hr = CAP.hybrid_runs(self.runs_dir)
        self.assertEqual([(r["run"], r["source"]) for r in pr], [("std_profile_combined_s1", "reference")])
        self.assertEqual(sorted(r["run"] for r in hr), [
            "strict_pipeline_reference_s1",
            "strict_v2_a2_joint_auxprim_15k_50k_s1",
            "strict_v2_a2_joint_auxprim_15k_plus100k_s1",
        ])
        self.assertTrue(all(r["source"] == "reference" for r in hr))

        hplan = CAP.hybrid_analysis_plan({"run": "strict_pipeline_reference_s1"}, runs_dir=self.runs_dir)
        self.assertIn("runs/diagnostics/lab_capability_eval/", hplan["out"].replace("\\", "/"))
        self.assertNotIn("reference_runs", hplan["out"])
        run_arg = hplan["args"][hplan["args"].index("--run") + 1]
        self.assertIn("reference_runs", run_arg)

    def test_form_settings_loads_all_reference_models_for_training_page(self):
        for name in EXPECTED_REFS:
            fs = SRV.form_settings(f"reference:{name}")
            self.assertEqual(fs["entry"]["source"], "reference")
            self.assertEqual(fs["plan"].get("errors") or [], [], name)
            self.assertTrue(fs["spec"]["name"].endswith("_retrain"))
            if name == "strict_pipeline_reference_s1":
                self.assertEqual(fs["spec"].get("init_mode"), "bc")
                self.assertTrue(fs["plan"]["ok"])
            else:
                self.assertEqual(fs["plan"]["training_hash"], fs["original_training_hash"], name)


if __name__ == "__main__":
    unittest.main()
