"""Tests for the bundled evaluation results (configs/examples/<run>.evaluation.json), hybrid-schema handling and the replay
recorder's engine/hybrid metadata.

    .\\.venv\\Scripts\\python -W ignore -m unittest tests.test_bundled_evaluation -v

Everything runs on the repository's bundled files and synthetic runs in temporary folders; no training, no model loading."""
import copy, hashlib, io, json, os, shutil, sys, tempfile, unittest, zipfile
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from lab import library as L                      # noqa: E402
from lab import server as S                       # noqa: E402
from skillforge import config as C                # noqa: E402
from skillforge import experiment_meta as X      # noqa: E402
from skillforge import replay as R                # noqa: E402
from tests.test_library import make_run           # noqa: E402
from tests.test_replay_metadata import Base as MetaBase, ACTIONS, suite_summary   # noqa: E402

RUNS = ["score_1M_maskstationary_seed1", "speedrun_1M_maskstationary_seed3", "balanced_1M_maskstationary_seed1",
        "speedrun_1M_maskstationary_seed2", "speedrun_1M_maskstationary_ent001_seed1"]
LABELS = ["200000", "400000", "600000", "800000", "1000000", "final"]


class BundledEvaluation(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="sf_beval_test_")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.lib = L.Library(runs_dir=os.path.join(self.tmp, "no_runs"))

    def test_every_bundled_example_ships_its_original_evaluation(self):
        entries = self.lib.bundled()
        self.assertEqual(len(entries), 5)
        for e in entries:
            self.assertEqual(e["status"], "finished", e["id"])
            self.assertEqual(e["timesteps_done"], 1_001_472)
            a = e["artifacts"]
            self.assertTrue(a["evaluation_history"] and a["training_summary"] and a["config"], e["id"])
            self.assertFalse(a["model"] or a["checkpoints"])                                  # no weights
            d = self.lib.get(e["id"])
            self.assertEqual([str(r["label"]) for r in d["history"]["rows"]], LABELS)
            self.assertEqual(len(d["evaluation_records"]), 6)
            self.assertEqual(d["summary"]["total_timesteps"], 1_001_472)
            self.assertIn("first_level_clear_timesteps", d["summary"]["training_episodes"])
            info = e["bundled_evaluation"]
            self.assertEqual(set(info["source_files"]), {"config.json", "meta.json", "train_summary.json", "eval_history.csv", "evals.jsonl"})
            self.assertTrue(all(len(f["sha256"]) == 64 for f in info["source_files"].values()))
            self.assertTrue(any("per-episode" in o for o in info["omitted"]) and any("model weights" in o for o in info["omitted"]))
        self.assertEqual(self.lib.problems, [])

    def test_the_bundle_is_lightweight_and_has_no_model_files(self):
        sizes = {f: os.path.getsize(os.path.join(L.EXAMPLES_DIR, f)) for f in os.listdir(L.EXAMPLES_DIR)}
        self.assertFalse([f for f in sizes if f.endswith((".zip", ".pt", ".pth", ".npz", ".pkl"))])
        self.assertEqual(len([f for f in sizes if f.endswith(".evaluation.json")]), 5)
        self.assertLess(max(sizes.values()), 64 * 1024)
        self.assertLess(sum(sizes.values()), 300 * 1024)

    @unittest.skipUnless(all(os.path.isfile(os.path.join(ROOT, "runs", r, "evals.jsonl")) for r in RUNS), "original runs not present locally")
    def test_bundled_evaluation_equals_the_original_run_artifacts(self):
        for run in RUNS:
            d = os.path.join(ROOT, "runs", run)
            ev = json.load(open(os.path.join(L.EXAMPLES_DIR, f"{run}.evaluation.json"), encoding="utf-8"))
            self.assertEqual(ev["train_summary"], json.load(open(os.path.join(d, "train_summary.json"), encoding="utf-8")), run)
            self.assertEqual(ev["eval_history_csv"], open(os.path.join(d, "eval_history.csv"), encoding="utf-8", newline="").read(), run)
            originals = [json.loads(l) for l in open(os.path.join(d, "evals.jsonl"), encoding="utf-8") if l.strip()]
            self.assertEqual(len(originals), len(ev["records"]))
            for orig, rec in zip(originals, ev["records"]):
                self.assertEqual({n: s["summary"] for n, s in orig["suites"].items()}, {n: s["summary"] for n, s in rec["suites"].items()})
                self.assertEqual((orig["label"], orig["training_hash"], orig["eval_hash"]), (rec["label"], rec["training_hash"], rec["eval_hash"]))
                self.assertTrue(all("episodes" not in s for s in rec["suites"].values()))        # per-episode lists are not bundled
            for name, ref in ev["source"]["files"].items():
                self.assertEqual(ref, X.file_ref(os.path.join(d, name)), f"{run}/{name} changed since it was bundled")

    def test_aggregate_evaluation_is_distinct_from_the_selected_replay_outcome(self):
        d = self.lib.get("bundled:speedrun_1M_maskstationary_seed3")
        replay = d["replays"][0]
        row = next(r for r in d["history"]["rows"] if str(r["label"]) == "600000")
        self.assertEqual(replay["kind"], "single_episode")
        self.assertEqual(replay["outcome"]["score"], 5940)
        self.assertLess(row["det_noop30_score"], 4000)                                          # the aggregate over 30 games
        self.assertEqual(row["det_noop30_score_max"], 5940)                                     # the replay is the best of them
        self.assertEqual(replay["experiment"], None)                                            # legacy replay: nothing embedded

    def test_curves_and_comparison_work_without_weights(self):
        a, b = "bundled:score_1M_maskstationary_seed1", "bundled:speedrun_1M_maskstationary_ent001_seed1"
        with mock.patch.object(S, "library", return_value=self.lib):
            d = S.compare([a, b])
        self.assertFalse(d["eval_hash_mismatch"])
        for r in d["runs"]:
            self.assertFalse(r["replay_only"])
            self.assertEqual(len(r["history"]["rows"]), 6)
            self.assertIsNotNone(r["summary"]["final_eval"])
            self.assertEqual(len(r["replays"]), 1)
        keys = {x["key"] for x in d["diff"]}
        self.assertIn("ppo.ent_coef", keys)

    def test_inconsistent_bundled_evaluation_is_ignored_and_reported(self):
        ex = os.path.join(self.tmp, "ex")
        shutil.copytree(L.EXAMPLES_DIR, ex)
        p = os.path.join(ex, "score_1M_maskstationary_seed1.evaluation.json")
        doc = json.load(open(p, encoding="utf-8"))
        doc["records"][2]["eval_hash"] = "0" * 16
        json.dump(doc, open(p, "w", encoding="utf-8"))
        lib = L.Library(runs_dir=os.path.join(self.tmp, "no_runs"), examples_dir=ex)
        e = next(x for x in lib.bundled() if x["original_run"] == "score_1M_maskstationary_seed1")
        self.assertEqual(e["status"], "replay_only")
        self.assertFalse(e["artifacts"]["evaluation_history"])
        self.assertTrue(any("different eval_hash" in x for x in lib.problems))

    def test_export_of_a_bundled_example_carries_its_evaluation(self):
        buf = io.BytesIO()
        self.lib.export_package("bundled:balanced_1M_maskstationary_seed1", buf)
        z = zipfile.ZipFile(buf)
        self.assertEqual(json.loads(z.read("train_summary.json"))["total_timesteps"], 1_001_472)
        self.assertTrue(z.read("eval_history.csv").decode().startswith("label,timesteps"))
        res = L.Library(runs_dir=os.path.join(self.tmp, "mate")).import_package(buf.getvalue())
        got = L.Library(runs_dir=os.path.join(self.tmp, "mate")).get(res["id"])
        self.assertEqual(len(got["history"]["rows"]), 6)

    def test_freeze_evaluation_uses_only_existing_artifacts(self):
        base = os.path.join(self.tmp, "runs")
        os.makedirs(base)
        cfg = C.load_config(None, [])
        th, eh = C.training_hash(cfg), C.eval_hash(cfg)
        run = make_run(base, "r1", cfg)
        with open(os.path.join(run, "evals.jsonl"), "w") as f:
            for label, ts in (("1000", 1000), ("final", 2048)):
                f.write(json.dumps({"label": label, "timesteps": ts, "policy": "ppo", "action_mask": "none", "training_hash": th, "eval_hash": eh,
                                    "eval_protocol": {"seed": 1}, "suites": {"sto_fixed": {"episodes": [{"x": 1}] * 30, "summary": suite_summary(10, 0.0)}}}) + "\n")
        out = os.path.join(self.tmp, "out")
        path, doc = L.freeze_evaluation(run, examples_dir=out)
        self.assertTrue(path.endswith("r1.evaluation.json"))
        self.assertEqual([r["label"] for r in doc["records"]], ["1000", "final"])
        self.assertNotIn("episodes", doc["records"][0]["suites"]["sto_fixed"])
        self.assertEqual(doc["train_summary"], json.load(open(os.path.join(run, "train_summary.json"))))
        self.assertEqual(doc["source"]["files"]["evals.jsonl"], X.file_ref(os.path.join(run, "evals.jsonl")))
        with self.assertRaises(L.LibraryError):                                                  # never overwrites
            L.freeze_evaluation(run, examples_dir=out)
        bad = make_run(base, "r2", cfg)
        with open(os.path.join(bad, "evals.jsonl"), "w") as f:
            f.write(json.dumps({"label": "final", "training_hash": "0" * 16, "eval_hash": eh, "suites": {}}) + "\n")
        with self.assertRaises(L.LibraryError):                                                  # hashes must agree with the run
            L.freeze_evaluation(bad, examples_dir=out)
        with self.assertRaises(L.LibraryError):                                                  # nothing is invented for missing files
            L.freeze_evaluation(make_run(base, "r3", cfg), examples_dir=out)


def hybrid_cfg(enabled=True):
    cfg = C.load_config(None, ['reward.objective="speedrun"', 'mask.mode="stationary"'])
    cfg["features"] = {"timers": False}
    cfg["hybrid"] = ({"manifest": "runs/x/manifests/m.json", "library": "runs/x/lib", "allow_non_production": True} if enabled
                     else {"manifest": "", "library": "", "allow_non_production": False})
    return cfg


def make_hybrid_run(runs, name, enabled=True, stored=None):
    cfg = hybrid_cfg(enabled)
    d = make_run(runs, name, cfg)
    meta = json.load(open(os.path.join(d, "meta.json")))
    meta["training_hash"] = stored or "e8191d373ba1d2a2"                   # computed by the branch that knows these sections
    if enabled:
        meta["hybrid"] = {"manifest_hash": "6b65" * 16, "action_space_size": 7, "n_primitive": 5, "api_version": "2", "steps_per_selection": 1,
                          "mask_mode": "stationary", "action_map": ["noop", "up", "down", "left", "right", "diag_001@v1", "diag_002@v1"],
                          "skills": [{"skill_id": "diag_001", "version": 1, "sha256": "de" * 32}, {"skill_id": "diag_002", "version": 1, "sha256": "f3" * 32}]}
    json.dump(meta, open(os.path.join(d, "meta.json"), "w"))
    open(os.path.join(d, "hybrid_eval.jsonl"), "w").write(json.dumps({"label": "final"}) + "\n")
    json.dump({"skill_calls": {"diag_001": 3}}, open(os.path.join(d, "hybrid_telemetry.json"), "w"))
    return d


class HybridSchema(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="sf_hybrid_test_")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.runs = os.path.join(self.tmp, "runs")
        os.makedirs(self.runs)
        self.lib = L.Library(runs_dir=self.runs)
        p = mock.patch.object(S, "RUNS_DIR", self.runs)
        p.start()
        self.addCleanup(p.stop)

    def test_a_configuration_from_another_branch_is_reported_as_unsupported_not_as_a_hash_mismatch(self):
        make_hybrid_run(self.runs, "hyb")
        e = self.lib.find("local:hyb")
        cs = e["config_status"]
        self.assertEqual(cs["verification"], "unsupported_schema")
        self.assertEqual(cs["unsupported_sections"], ["features", "hybrid"])
        self.assertEqual(cs["training_hash"]["status"], "not_comparable")
        self.assertEqual(cs["training_hash"]["stored"], "e8191d373ba1d2a2")
        self.assertEqual(cs["eval_hash"]["status"], "match")                                   # the evaluation protocol is still verifiable
        self.assertIn("Unsupported configuration schema", cs["label"])
        self.assertNotIn("mismatch", cs["label"].lower())
        self.assertEqual(cs["level"], "warn")

    def test_a_disabled_hybrid_section_with_a_matching_hash_still_says_what_is_not_covered(self):
        cfg = hybrid_cfg(False)
        d = make_hybrid_run(self.runs, "ctl", enabled=False, stored=C.training_hash(cfg))
        cs = self.lib.find("local:ctl")["config_status"]
        self.assertEqual(cs["verification"], "match")
        self.assertIn("not covered", cs["label"])
        self.assertEqual(cs["level"], "warn")
        self.assertFalse(self.lib.find("local:ctl")["hybrid"]["enabled"])

    def test_a_genuinely_wrong_configuration_is_still_a_mismatch(self):
        d = make_run(self.runs, "plain", C.load_config(None, []))
        meta = json.load(open(os.path.join(d, "meta.json")))
        meta["training_hash"] = "1" * 16
        json.dump(meta, open(os.path.join(d, "meta.json"), "w"))
        self.assertEqual(self.lib.find("local:plain")["config_status"]["verification"], "mismatch")
        make_hybrid_run(self.runs, "hyb2")
        meta = json.load(open(os.path.join(self.runs, "hyb2", "meta.json")))
        meta["eval_hash"] = "2" * 16                                                           # the evaluation hash has no such excuse
        json.dump(meta, open(os.path.join(self.runs, "hyb2", "meta.json"), "w"))
        self.assertEqual(self.lib.find("local:hyb2")["config_status"]["verification"], "mismatch")

    def test_the_hash_algorithm_is_untouched(self):
        cfg = hybrid_cfg()
        plain = {k: v for k, v in cfg.items() if k not in ("features", "hybrid")}
        self.assertEqual(C.training_hash(cfg), C.training_hash(plain))                         # it still ignores unknown sections
        self.assertEqual(C.SECTIONS.keys(), {"env", "reward", "ppo", "policy", "mask", "normalize", "train", "eval"})
        with self.assertRaises(C.ConfigError):
            C.resolve(cfg)

    def test_hybrid_configuration_and_skill_provenance_are_preserved(self):
        make_hybrid_run(self.runs, "hyb")
        h = self.lib.find("local:hyb")["hybrid"]
        self.assertTrue(h["enabled"])
        self.assertEqual((h["manifest"], h["api_version"], h["action_space_size"], h["n_primitive"]), ("runs/x/manifests/m.json", "2", 7, 5))
        self.assertEqual([s["skill_id"] for s in h["skills"]], ["diag_001", "diag_002"])
        self.assertEqual(h["skills"][0]["sha256"], "de" * 32)
        self.assertEqual(h["action_map"][-1], "diag_002@v1")
        self.assertEqual(h["features"], {"timers": False})
        names = {f["name"]: f["export"] for f in self.lib.find("local:hyb")["artifacts"]["files"]}
        self.assertEqual((names["hybrid_eval.jsonl"], names["hybrid_telemetry.json"]), ("optional", "optional"))

    def test_actions_that_this_branch_cannot_perform_are_disabled_with_a_reason(self):
        make_hybrid_run(self.runs, "hyb")
        actions = self.lib.model_actions(self.lib.find("local:hyb"))
        for a in actions.values():
            self.assertFalse(a["ok"])
            self.assertIn("another branch", a["why"])
        with self.assertRaises(S.ApiError) as cm:
            S.form_settings("local:hyb")
        self.assertEqual(cm.exception.status, 409)
        self.assertIn("another branch", str(cm.exception))
        with self.assertRaises(ValueError) as cm2:
            R.record(os.path.join(self.runs, "hyb"), "sto_fixed")
        self.assertIn("cannot play", str(cm2.exception))
        cmp = S.compare(["hyb"])                                                              # comparing and charting still work
        self.assertEqual(cmp["runs"][0]["source"], "local")
        self.assertEqual(len(cmp["runs"][0]["history"]["rows"]), 2)

    def test_hybrid_files_export_only_when_evaluation_records_are_requested(self):
        make_hybrid_run(self.runs, "hyb")
        light, full = io.BytesIO(), io.BytesIO()
        self.lib.export_package("local:hyb", light)
        self.lib.export_package("local:hyb", full, include_evaluations=True)
        a, b = set(zipfile.ZipFile(light).namelist()), set(zipfile.ZipFile(full).namelist())
        self.assertFalse({"hybrid_eval.jsonl", "hybrid_telemetry.json", "evals.jsonl"} & a)
        self.assertTrue({"hybrid_eval.jsonl", "hybrid_telemetry.json"} <= b)
        other = L.Library(runs_dir=os.path.join(self.tmp, "mate"))
        e = other.find(other.import_package(full.getvalue())["id"])
        self.assertEqual(e["config_status"]["verification"], "unsupported_schema")
        self.assertEqual(e["hybrid"]["skills"][1]["skill_id"], "diag_002")
        self.assertEqual(len([f for f in e["artifacts"]["files"] if f["name"].startswith("hybrid_")]), 2)


class RecorderMetadata(MetaBase):
    def test_engine_and_environment_information_is_embedded_and_checked(self):
        r = self.make()
        x = r["experiment"]
        self.assertEqual(x["engine"]["environment"], "pacman")
        self.assertEqual(x["engine"]["frame_skip"], 4)
        self.assertEqual(x["engine"]["engine_source_sha256"], r["engine"]["engine_source_sha256"])
        self.assertEqual(x["config_schema"], {"supported": True, "unsupported_sections": []})
        self.assertTrue(x["hashes"]["comparable"])
        bad = copy.deepcopy(r)
        bad["experiment"]["engine"]["engine_source_sha256"] = "0" * 64
        self.assertTrue(any("engine" in e for e in X.validate_experiment(bad)[0]))

    def test_hybrid_runs_get_their_skill_references_automatically(self):
        cfg = hybrid_cfg()
        d = make_hybrid_run(os.path.join(self.tmp), "hyb")
        r = R.replay_from_episode(d, cfg, self.episode(), 0, 1_001_472, "sto_fixed", "index:0", None, "t")
        x = r["experiment"]
        self.assertFalse(x["config_schema"]["supported"])
        self.assertIsNone(x["hashes"]["match"])
        self.assertEqual(x["config"]["hybrid"]["manifest"], "runs/x/manifests/m.json")
        sk = x["extensions"]["skills"]
        self.assertEqual(sk["manifest_ref"]["manifest_hash"], "6b65" * 16)
        self.assertEqual([s["skill_id"] for s in sk["skills"]], ["diag_001", "diag_002"])
        self.assertEqual(sk["usage_telemetry"]["file"], "hybrid_telemetry.json")
        self.assertEqual(sorted(x["extensions"]["hybrid"]["files"]), ["hybrid_eval.jsonl", "hybrid_telemetry.json"])
        errors, warnings = X.validate_experiment(r)
        self.assertEqual(errors, [])
        self.assertTrue(any("not verifiable here" in w for w in warnings))
        self.assertEqual(R.verify(r), [])
        entry = L.replay_summary("h.json", "t", {"source": r["source"], "outcome": r["outcome"], "experiment": r["experiment"],
                                                  "experiment_problems": errors, "experiment_warnings": warnings}, "/u")
        self.assertEqual(entry["experiment"]["extensions"], ["hybrid", "skills"])

    def test_unsupported_sections_do_not_excuse_other_inconsistencies(self):
        cfg = hybrid_cfg()
        d = make_hybrid_run(os.path.join(self.tmp), "hyb")
        r = R.replay_from_episode(d, cfg, self.episode(), 0, 1_001_472, "sto_fixed", "index:0", None, "t")
        r["source"]["seed"] = 99
        self.assertTrue(any("source.seed" in e for e in X.validate_experiment(r)[0]))

    def test_nothing_in_a_recording_depends_on_a_trained_model_or_on_new_evaluations(self):
        before = self.listing(self.run)
        self.make(checkpoint=1000, timesteps=1000)
        self.assertEqual(self.listing(self.run), before)


class DiffHygiene(unittest.TestCase):
    """No personal paths, no model files and no oversized data in what this work adds to the repository."""

    def tracked_candidates(self):
        out = []
        for base in ("configs/examples", "lab", "tests", "docs", "skillforge/experiment_meta.py", "skillforge/replay.py"):
            p = os.path.join(ROOT, *base.split("/"))
            if os.path.isfile(p):
                out.append(p)
            for a, dirs, fs in os.walk(p):
                dirs[:] = [d for d in dirs if d not in ("__pycache__", "logs", "static_logs")]
                out += [os.path.join(a, f) for f in fs if not f.endswith(".pyc")]
        return out

    def test_no_personal_machine_paths(self):
        needles = ("C:\\\\Users", "C:/Users", "/Users/", "/home/", "ryanm", "AppData")
        for p in self.tracked_candidates():
            if p.endswith(os.path.join("tests", "test_bundled_evaluation.py")):
                continue                                           # this file names the needles
            text = open(p, encoding="utf-8", errors="ignore").read()
            for n in needles:
                self.assertNotIn(n, text, f"{os.path.relpath(p, ROOT)} contains {n!r}")

    def test_no_binary_or_large_files(self):
        for p in self.tracked_candidates():
            self.assertFalse(p.endswith((".zip", ".pt", ".pth", ".exe", ".dll", ".wasm", ".npz", ".pkl")), p)
            self.assertLess(os.path.getsize(p), 200 * 1024, p)


if __name__ == "__main__":
    unittest.main()
