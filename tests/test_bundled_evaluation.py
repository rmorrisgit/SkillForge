"""Tests for the bundled evaluation results (configs/examples/<run>.evaluation.json), hybrid-schema handling and the replay
recorder's engine/hybrid metadata.

    .\\.venv\\Scripts\\python -W ignore -m unittest tests.test_bundled_evaluation -v

Everything runs on synthetic bundled examples (tests/example_fixtures.py) and synthetic runs in temporary folders; no training, no model loading."""
import copy, io, json, os, re, shutil, sys, tempfile, unittest, zipfile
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
from tests import example_fixtures as FX          # noqa: E402
from tests.test_replay_metadata import Base as MetaBase, suite_summary   # noqa: E402

RUNS = ["score_1M_maskstationary_seed1", "speedrun_1M_maskstationary_seed3", "balanced_1M_maskstationary_seed1",
        "speedrun_1M_maskstationary_seed2", "speedrun_1M_maskstationary_ent001_seed1"]
LABELS = ["200000", "400000", "600000", "800000", "1000000", "final"]


class BundledEvaluation(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="sf_beval_test_")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.fx = FX.install(self)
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

    def test_bundled_evaluation_equals_the_original_run_artifacts(self):
        for run in RUNS:
            d = os.path.join(self.fx["runs"], run)                                              # the run each example was frozen from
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
        best = FX.SPECS[1]["outcome"]["score"]
        self.assertEqual(replay["outcome"]["score"], best)
        self.assertLess(row["det_noop30_score"], best)                                          # the aggregate over 30 games
        self.assertEqual(row["det_noop30_score_max"], best)                                     # the replay is the best of them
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


MANIFEST_HASH = "6b65" * 16


def write_manifest(folder):
    """A minimal skill manifest file: the training hash of a hybrid run reads the manifest's own hash from it."""
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, "m.json")
    json.dump({"manifest_hash": MANIFEST_HASH, "skills": []}, open(path, "w"))
    return path


def hybrid_cfg(enabled=True, manifest=None):
    cfg = C.load_config(None, ['reward.objective="speedrun"', 'mask.mode="stationary"'])
    cfg["hybrid"] = ({"manifest": manifest or "runs/x/manifests/m.json", "library": "runs/x/lib", "allow_non_production": True} if enabled
                     else {"manifest": "", "library": "", "allow_non_production": False})
    return cfg


def make_hybrid_run(runs, name, enabled=True, manifest_present=True):
    """A synthetic hybrid PPO run. Its manifest lives beside it, so its hashes are computed exactly as for a real run; with
    manifest_present=False the manifest file is deleted afterwards (an experiment received without its skill library)."""
    manifest = write_manifest(os.path.join(runs, name + "_skills")) if enabled else None
    cfg = hybrid_cfg(enabled, manifest)
    d = make_run(runs, name, cfg)
    meta = json.load(open(os.path.join(d, "meta.json")))
    if enabled:
        meta["hybrid"] = {"manifest_hash": MANIFEST_HASH, "action_space_size": 7, "n_primitive": 5, "api_version": "2", "steps_per_selection": 1,
                          "mask_mode": "stationary", "action_map": ["noop", "up", "down", "left", "right", "diag_001@v1", "diag_002@v1"],
                          "skills": [{"skill_id": "diag_001", "version": 1, "sha256": "de" * 32}, {"skill_id": "diag_002", "version": 1, "sha256": "f3" * 32}]}
    json.dump(meta, open(os.path.join(d, "meta.json"), "w"))
    open(os.path.join(d, "hybrid_eval.jsonl"), "w").write(json.dumps({"label": "final"}) + "\n")
    json.dump({"skill_calls": {"diag_001": 3}}, open(os.path.join(d, "hybrid_telemetry.json"), "w"))
    if enabled and not manifest_present:
        os.remove(manifest)
    return d


class HybridSchema(unittest.TestCase):
    """Hybrid PPO runs are first-class: the configuration loader knows the hybrid and features sections, their hashes are verified,
    and their models can be replayed, evaluated and retrained. Sections that no SkillForge version here knows are still reported as
    unsupported rather than as a hash mismatch."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="sf_hybrid_test_")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.runs = os.path.join(self.tmp, "runs")
        os.makedirs(self.runs)
        self.lib = L.Library(runs_dir=self.runs)
        p = mock.patch.object(S, "RUNS_DIR", self.runs)
        p.start()
        self.addCleanup(p.stop)

    def test_a_hybrid_configuration_is_supported_and_its_hashes_verify(self):
        make_hybrid_run(self.runs, "hyb")
        cs = self.lib.find("local:hyb")["config_status"]
        self.assertEqual(cs["unsupported_sections"], [])
        self.assertEqual(cs["verification"], "match")
        self.assertEqual((cs["training_hash"]["status"], cs["eval_hash"]["status"]), ("match", "match"))
        self.assertEqual(cs["level"], "ok")

    def test_a_hybrid_run_received_without_its_manifest_is_not_computable_not_an_error(self):
        make_hybrid_run(self.runs, "hyb", manifest_present=False)
        cs = self.lib.find("local:hyb")["config_status"]
        self.assertEqual(cs["training_hash"]["status"], "not_computable")
        self.assertEqual(cs["eval_hash"]["status"], "match")
        self.assertNotEqual(cs["verification"], "mismatch")

    def test_a_disabled_hybrid_section_is_a_standard_run(self):
        cfg = hybrid_cfg(False)
        make_hybrid_run(self.runs, "ctl", enabled=False)
        e = self.lib.find("local:ctl")
        self.assertEqual(e["config_status"]["verification"], "match")
        self.assertIsNone(e["hybrid"])
        self.assertFalse(C.is_hybrid(cfg))

    def test_a_section_no_version_here_knows_is_reported_as_unsupported_not_as_a_mismatch(self):
        cfg = C.load_config(None, [])
        th, eh = L.config_hashes(cfg)
        cfg["future_section"] = {"x": 1}
        d = make_run(self.runs, "newer", cfg)
        meta = json.load(open(os.path.join(d, "meta.json")))
        meta["training_hash"] = "e8191d373ba1d2a2"                                             # computed by a newer version's algorithm
        json.dump(meta, open(os.path.join(d, "meta.json"), "w"))
        cs = self.lib.find("local:newer")["config_status"]
        self.assertEqual(cs["unsupported_sections"], ["future_section"])
        self.assertEqual(cs["verification"], "unsupported_schema")
        self.assertEqual(cs["training_hash"]["status"], "not_comparable")
        self.assertEqual(cs["eval_hash"]["status"], "match")
        self.assertNotIn("mismatch", cs["label"].lower())
        actions = self.lib.model_actions(self.lib.find("local:newer"))
        self.assertTrue(all(not a["ok"] and "different SkillForge version" in a["why"] for a in actions.values()))
        with self.assertRaises(S.ApiError) as cm:
            S.form_settings("local:newer")
        self.assertEqual(cm.exception.status, 409)

    def test_a_genuinely_wrong_configuration_is_still_a_mismatch(self):
        d = make_run(self.runs, "plain", C.load_config(None, []))
        meta = json.load(open(os.path.join(d, "meta.json")))
        meta["training_hash"] = "1" * 16
        json.dump(meta, open(os.path.join(d, "meta.json"), "w"))
        self.assertEqual(self.lib.find("local:plain")["config_status"]["verification"], "mismatch")
        make_hybrid_run(self.runs, "hyb2")
        meta = json.load(open(os.path.join(self.runs, "hyb2", "meta.json")))
        meta["eval_hash"] = "2" * 16
        json.dump(meta, open(os.path.join(self.runs, "hyb2", "meta.json"), "w"))
        self.assertEqual(self.lib.find("local:hyb2")["config_status"]["verification"], "mismatch")

    def test_the_hash_algorithm_is_unchanged_for_standard_runs_and_covers_the_manifest_for_hybrid_runs(self):
        plain = C.load_config(None, [])
        stored = {k: v for k, v in plain.items() if k not in ("hybrid", "features")}              # a config saved before those sections existed
        self.assertEqual(C.training_hash(plain), C.training_hash(stored))
        self.assertEqual(C.with_optional_sections(stored), plain)
        manifest = write_manifest(os.path.join(self.tmp, "m"))
        hyb = hybrid_cfg(True, manifest)
        self.assertNotEqual(C.training_hash(hyb), C.training_hash(hybrid_cfg(False)))
        self.assertTrue(C.is_hybrid(hyb))
        self.assertEqual(set(C.SECTIONS), {"env", "reward", "ppo", "policy", "mask", "normalize", "train", "eval", "hybrid", "features"})

    def test_hybrid_configuration_and_skill_provenance_are_preserved(self):
        d = make_hybrid_run(self.runs, "hyb")
        h = self.lib.find("local:hyb")["hybrid"]
        self.assertTrue(h["enabled"])
        self.assertEqual((h["api_version"], h["action_space_size"], h["n_primitive"]), ("2", 7, 5))
        self.assertTrue(h["manifest"].endswith("m.json"))
        self.assertEqual([s["skill_id"] for s in h["skills"]], ["diag_001", "diag_002"])
        self.assertEqual(h["skills"][0]["sha256"], "de" * 32)
        self.assertEqual(h["action_map"][-1], "diag_002@v1")
        self.assertEqual(h["features"], {"timers": False})
        names = {f["name"]: f["export"] for f in self.lib.find("local:hyb")["artifacts"]["files"]}
        self.assertEqual((names["hybrid_eval.jsonl"], names["hybrid_telemetry.json"]), ("optional", "optional"))

    def test_a_local_hybrid_run_offers_its_model_actions_and_can_be_loaded_into_the_training_form(self):
        make_hybrid_run(self.runs, "hyb")
        actions = self.lib.model_actions(self.lib.find("local:hyb"))
        self.assertTrue(all(a["ok"] for a in actions.values()), actions)
        fs = S.form_settings("local:hyb")
        sets = fs["spec"]["extra_sets"]
        self.assertIn("hybrid.manifest=", sets)                                                 # the hybrid settings travel with the configuration
        self.assertIn("hybrid.allow_non_production=true", sets)
        self.assertTrue(fs["reproduces_settings"], fs["notes"])
        cmp = S.compare(["hyb"])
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
        self.assertNotEqual(e["config_status"]["verification"], "mismatch")                     # recomputable once the skill library is shared too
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
        d = make_hybrid_run(os.path.join(self.tmp), "hyb")
        cfg = json.load(open(os.path.join(d, "config.json")))
        r = R.replay_from_episode(d, cfg, self.episode(), 0, 1_001_472, "sto_fixed", "index:0", None, "t")
        x = r["experiment"]
        self.assertTrue(x["config_schema"]["supported"])
        self.assertTrue(x["hashes"]["match"])
        self.assertTrue(x["config"]["hybrid"]["manifest"].endswith("m.json"))
        sk = x["extensions"]["skills"]
        self.assertEqual(sk["manifest_ref"]["manifest_hash"], MANIFEST_HASH)
        self.assertEqual([s["skill_id"] for s in sk["skills"]], ["diag_001", "diag_002"])
        self.assertEqual(sk["usage_telemetry"]["file"], "hybrid_telemetry.json")
        self.assertEqual(sorted(x["extensions"]["hybrid"]["files"]), ["hybrid_eval.jsonl", "hybrid_telemetry.json"])
        errors, warnings = X.validate_experiment(r)
        self.assertEqual(errors, [])
        self.assertEqual(R.verify(r), [])
        entry = L.replay_summary("h.json", "t", {"source": r["source"], "outcome": r["outcome"], "experiment": r["experiment"],
                                                  "experiment_problems": errors, "experiment_warnings": warnings}, "/u")
        self.assertEqual(entry["experiment"]["extensions"], ["hybrid", "skills"])

    def test_standard_runs_get_no_hybrid_extensions(self):
        r = self.make()
        self.assertEqual(r["experiment"]["extensions"], {})

    def test_hybrid_metadata_does_not_excuse_other_inconsistencies(self):
        d = make_hybrid_run(os.path.join(self.tmp), "hyb")
        cfg = json.load(open(os.path.join(d, "config.json")))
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
        # Match an actual account path, including escaped Windows paths. A regex
        # spelling a directory prefix alone is not a recorded machine path.
        account_path = re.compile(r"(?:(?i:[A-Za-z]:[\\/]+Users[\\/]+)|(?<![\w/])/(?:Users|home)/)[A-Za-z0-9_.-]+")
        self.assertRegex(r"C:\Users\somebody\model.zip", account_path)
        self.assertRegex(r"C:\\Users\\somebody\\model.zip", account_path)
        self.assertRegex("/home/somebody/model.zip", account_path)
        self.assertNotRegex(r"[A-Za-z]:\\\\Users|[A-Za-z]:/Users|/home/", account_path)
        self.assertNotRegex("ArrowLeft/ArrowRight/Home/End", account_path)
        for p in self.tracked_candidates():
            if p.endswith(os.path.join("tests", "test_bundled_evaluation.py")):
                continue                                           # this file names the needles
            text = open(p, encoding="utf-8", errors="ignore").read()
            match = account_path.search(text)
            self.assertIsNone(match, f"{os.path.relpath(p, ROOT)} contains {match.group() if match else ''!r}")
            for n in ("ryanm", "AppData"):
                self.assertNotIn(n, text, f"{os.path.relpath(p, ROOT)} contains {n!r}")

    def test_no_binary_or_large_files(self):
        for p in self.tracked_candidates():
            self.assertFalse(p.endswith((".zip", ".pt", ".pth", ".exe", ".dll", ".wasm", ".npz", ".pkl")), p)
            self.assertLess(os.path.getsize(p), 200 * 1024, p)


if __name__ == "__main__":
    unittest.main()
