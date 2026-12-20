"""Tests for the experiment metadata embedded in new replays (skillforge/experiment_meta.py, skillforge/replay.py) and how
the Library uses it.

    .\\.venv\\Scripts\\python -W ignore -m unittest tests.test_replay_metadata -v

No training, no model loading and no evaluation: runs are synthetic folders in a temporary directory, episodes are short
fixed action lists re-simulated on the real engine."""
import copy, hashlib, json, os, shutil, subprocess, sys, tempfile, unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from lab import library as L                      # noqa: E402
from skillforge import config as C                # noqa: E402
from skillforge import experiment_meta as X      # noqa: E402
from skillforge import replay as R                # noqa: E402
from tests.test_library import make_run           # noqa: E402

ACTIONS = [0] * 12


def suite_summary(score, completion):
    return {"episodes": 30, "completion_rate": completion, "score": {"mean": score, "std": 10.0, "max": score + 100},
            "levels_cleared": {"mean": 0.1}, "first_level_fraction": {"mean": 0.8}, "deaths": {"mean": 3.0}, "steps": {"mean": 900.0},
            "first_level_clear_ticks": {"mean": 4000.0, "min": 3500.0}}


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="sf_meta_test_")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        from tests import example_fixtures as FX
        FX.install(self)                                     # legacy-format bundled replays (synthetic) for the compatibility tests
        self.runs = os.path.join(self.tmp, "runs")
        os.makedirs(self.runs)
        self.cfg = C.load_config(None, ['reward.objective="speedrun"', 'mask.mode="stationary"', "train.seed=3"])
        self.run = make_run(self.runs, "myrun", self.cfg, checkpoints=(1000, 2000))
        th, eh = C.training_hash(self.cfg), C.eval_hash(self.cfg)
        with open(os.path.join(self.run, "evals.jsonl"), "w") as f:       # evaluations the run already recorded
            for label, ts, score in (("1000", 1000, 500.0), ("final", 1_001_472, 900.0)):
                f.write(json.dumps({"label": label, "timesteps": ts, "training_hash": th, "eval_hash": eh,
                                    "suites": {"sto_fixed": {"summary": suite_summary(score, 0.1)}}}) + "\n")
        with open(os.path.join(self.run, "train_summary.json"), "w") as f:
            json.dump({"total_timesteps": 1_001_472, "wall_seconds": 10.0, "training_episodes": {"episodes": 1, "level_clears": []}}, f)

    def episode(self, actions=ACTIONS):
        metrics, _ = R.simulate(0, actions)
        n = len(actions)
        return {"noop_start": 0, "actions": list(actions), "metrics": metrics,
                "telemetry": {"action_probs": [[0.2] * 5] * n, "value": [0.0] * n}}

    def make(self, checkpoint=None, timesteps=1_001_472, **kw):
        return R.replay_from_episode(self.run, self.cfg, self.episode(), 0, timesteps, "sto_fixed", "index:0", checkpoint, "t", **kw)

    def listing(self, d):
        return sorted(os.path.relpath(os.path.join(a, f), d) for a, _, fs in os.walk(d) for f in fs)


class Embedding(Base):
    def test_final_model_replay_preserves_the_experiment(self):
        r = self.make()
        x = r["experiment"]
        self.assertEqual(x["schema"], X.SCHEMA)
        self.assertEqual(x["config"], self.cfg)                                           # the resolved config.json, complete
        with open(os.path.join(self.run, "config.json"), "rb") as f:
            self.assertEqual(x["config_source"]["sha256"], hashlib.sha256(f.read()).hexdigest())
        th, eh = C.training_hash(self.cfg), C.eval_hash(self.cfg)
        self.assertEqual(x["hashes"], {"training": th, "evaluation": eh, "recomputed": {"training": th, "evaluation": eh}, "comparable": True,
                                       "match": True})
        t = x["training"]
        self.assertEqual((t["requested_budget"], t["trained_timesteps"], t["checkpoint"], t["checkpoint_timesteps"]),
                         (1_000_000, 1_001_472, "final", 1_001_472))
        self.assertEqual((t["checkpoint_freq"], t["n_envs"], t["complete"]), (500_000, 8, True))
        self.assertEqual(x["policy"], {"algorithm": "MaskablePPO", "observation": {"id": "features_v2", "source": "skillforge/features.py"},
                                       "action_mask": "stationary", "actions": ["no-op", "up", "down", "left", "right"]})
        self.assertEqual(x["reward"], {"objective": "speedrun", "weights": self.cfg["reward"]["weights"]})
        self.assertEqual(x["provenance"]["git_commit"], "abc123")
        self.assertEqual(x["provenance"]["stable_baselines3"], "2.9.2")
        self.assertNotIn("platform", x["provenance"])
        self.assertEqual(x["extensions"], {})
        self.assertEqual(x["environment"], "pacman")
        self.assertLess(len(json.dumps(x)), 16 * 1024)                                     # lightweight

    def test_checkpoint_identity_and_budgets(self):
        r = self.make(checkpoint=1000, timesteps=1000)
        t = r["experiment"]["training"]
        self.assertEqual((t["checkpoint"], t["checkpoint_timesteps"], t["trained_timesteps"], t["requested_budget"]), (1000, 1000, 1000, 1_000_000))
        self.assertEqual(r["source"]["checkpoint"], 1000)
        self.assertTrue(r["experiment"]["artifacts"]["model"]["file"].endswith("checkpoints/model_1000_steps.zip"))
        self.assertEqual(R.verify(r), [])

    def test_artifacts_are_referenced_not_embedded(self):
        a = self.make()["experiment"]["artifacts"]
        self.assertEqual(set(a["files"]), {"config.json", "meta.json", "train_summary.json", "eval_history.csv", "evals.jsonl"})
        for name, ref in a["files"].items():
            with open(os.path.join(self.run, name), "rb") as f:
                self.assertEqual(ref, {"bytes": os.path.getsize(os.path.join(self.run, name)), "sha256": hashlib.sha256(f.read()).hexdigest()})
        self.assertEqual(a["model"]["bytes"], os.path.getsize(os.path.join(self.run, "model.zip")))
        self.assertEqual(len(a["model"]["sha256"]), 64)

    def test_existing_evaluation_is_reused_not_rerun(self):
        before = self.listing(self.run)
        mtimes = {f: os.path.getmtime(os.path.join(self.run, f)) for f in before}
        r = self.make()
        agg = r["experiment"]["evaluation"]["aggregate"]
        self.assertEqual((agg["label"], agg["suite"], agg["score_mean"], agg["completion_rate"], agg["episodes"]), ("final", "sto_fixed", 900.0, 0.1, 30))
        self.assertEqual(agg["first_level_clear_ticks_min"], 3500.0)
        self.assertEqual(r["experiment"]["evaluation"]["reference"]["records"], "evals.jsonl")
        ck = self.make(checkpoint=1000, timesteps=1000)["experiment"]["evaluation"]["aggregate"]
        self.assertEqual((ck["label"], ck["score_mean"]), ("1000", 500.0))
        self.assertEqual(self.listing(self.run), before)                                    # nothing written into the run
        self.assertEqual({f: os.path.getmtime(os.path.join(self.run, f)) for f in before}, mtimes)

    def test_checkpoint_without_a_recorded_evaluation_says_so(self):
        r = self.make(checkpoint=2000, timesteps=2000)
        ev = r["experiment"]["evaluation"]
        self.assertIsNone(ev["aggregate"])
        self.assertIn("no evaluation was recorded at 2000", ev["aggregate_unavailable"])
        errors, warnings = X.validate_experiment(r)
        self.assertEqual(errors, [])
        self.assertTrue(any("no evaluation was recorded" in w for w in warnings))

    def test_missing_meta_and_summary_are_tolerated_and_recorded(self):
        os.remove(os.path.join(self.run, "meta.json"))
        os.remove(os.path.join(self.run, "train_summary.json"))
        r = self.make(timesteps=2048)
        x = r["experiment"]
        self.assertEqual(sorted(x["unavailable"]), ["meta.json", "train_summary.json"])
        self.assertIsNone(x["hashes"]["training"])
        self.assertIsNone(x["hashes"]["match"])
        self.assertEqual(x["provenance"], {})
        self.assertFalse(x["training"]["complete"])
        self.assertEqual(x["training"]["trained_timesteps"], 2048)                          # from the loaded model
        errors, warnings = X.validate_experiment(r)
        self.assertEqual(errors, [])
        self.assertTrue(any("no stored training_hash" in w for w in warnings))

    def test_source_and_training_fields_older_tools_read_are_unchanged(self):
        r = self.make()
        self.assertEqual(r["format"], "skillforge-replay/1")
        for k in ("run", "checkpoint", "timesteps", "objective", "seed", "policy_obs", "action_mask", "training_hash", "eval_hash", "suite",
                  "deterministic", "eval_seed", "episode", "selected_by", "training"):
            self.assertIn(k, r["source"])
        self.assertEqual(r["source"]["training"]["ent_coef"], self.cfg["ppo"]["ent_coef"])
        self.assertEqual(list(r)[:4], ["format", "engine", "source", "experiment"])
        self.assertEqual(R.verify(r), [])

    def test_unknown_environment_is_refused(self):
        with self.assertRaises(ValueError):
            X.build_experiment(self.run, self.cfg, checkpoint=None, checkpoint_timesteps=1, suite_name="sto_fixed", environment="tetris")


class Validation(Base):
    def problems(self, mutate):
        r = copy.deepcopy(self.make())
        mutate(r)
        return X.validate_experiment(r)[0]

    def test_a_good_replay_has_no_errors(self):
        self.assertEqual(X.validate_experiment(self.make())[0], [])

    def test_tampered_configuration_is_detected(self):
        e = self.problems(lambda r: r["experiment"]["config"]["ppo"].update(learning_rate=0.5))
        self.assertTrue(any("recomputed" in x or "hashes to" in x for x in e), e)

    def test_inconsistent_identity_is_detected(self):
        for name, mutate, text in (
                ("seed", lambda r: r["source"].update(seed=9), "source.seed"),
                ("objective", lambda r: r["source"].update(objective="score"), "source.objective"),
                ("mask", lambda r: r["source"].update(action_mask="none"), "source.action_mask"),
                ("checkpoint", lambda r: r["source"].update(checkpoint=1000), "checkpoint"),
                ("timesteps", lambda r: r["source"].update(timesteps=5), "checkpoint_timesteps"),
                ("budget", lambda r: r["experiment"]["training"].update(requested_budget=5), "requested_budget"),
                ("trained", lambda r: r["experiment"]["training"].update(trained_timesteps=0), "trained_timesteps"),
                ("training hash", lambda r: r["source"].update(training_hash="0" * 16), "training_hash"),
                ("eval hash", lambda r: r["source"].update(eval_hash="0" * 16), "eval_hash"),
                ("frame skip", lambda r: r["engine"].update(frame_skip=2), "frame_skip"),
                ("suite", lambda r: r["source"].update(suite="nope"), "suite"),
                ("reward", lambda r: r["experiment"]["reward"].update(objective="score"), "experiment.reward"),
                ("policy", lambda r: r["experiment"]["policy"].update(action_mask="none"), "action_mask"),
                ("aggregate protocol", lambda r: r["experiment"]["evaluation"]["aggregate"].update(eval_hash="f" * 16), "aggregate")):
            with self.subTest(name):
                e = self.problems(mutate)
                self.assertTrue(any(text in x for x in e), (name, e))

    def test_malformed_records_are_rejected(self):
        for name, mutate in (("schema", lambda r: r["experiment"].update(schema="x/9")),
                             ("config type", lambda r: r["experiment"].update(config=[1])),
                             ("incomplete config", lambda r: r["experiment"].update(config={"env": {}})),
                             ("provenance nested", lambda r: r["experiment"].update(provenance={"a": {"b": 1}})),
                             ("extensions type", lambda r: r["experiment"].update(extensions=[1])),
                             ("too large", lambda r: r["experiment"]["extensions"].update(blob="x" * X.MAX_BYTES)),
                             ("aggregate nested", lambda r: r["experiment"]["evaluation"].update(aggregate={"a": [1]}))):
            with self.subTest(name):
                self.assertTrue(self.problems(mutate), name)

    def test_verify_reports_metadata_problems_and_integrity_problems(self):
        r = copy.deepcopy(self.make())
        r["experiment"]["config"]["ppo"]["gamma"] = 0.5
        self.assertTrue(any(p.startswith("metadata:") for p in R.verify(r)))
        r2 = copy.deepcopy(self.make())
        r2["actions"][3] = 4
        self.assertTrue(R.hard_problems(R.verify(r2)))

    def test_legacy_replays_have_nothing_to_validate_and_still_verify(self):
        d = R.REPLAY_DIR
        files = [e["file"] for e in json.load(open(os.path.join(d, "index.json")))["replays"]]
        self.assertEqual(len(files), 5)
        for f in files:
            data = json.load(open(os.path.join(d, f)))
            self.assertNotIn("experiment", data)
            self.assertEqual(X.validate_experiment(data), ([], []))
            self.assertEqual(R.hard_problems(R.verify(data)), [], f)


class ExtensionsForHybridRuns(Base):
    def skills(self, series="skill_active"):
        return {"skills": {"manifest": {"skills": [{"name": "flee", "sha256": "ab" * 32}]}, "usage_telemetry": {"series": series}}}

    def test_skill_manifest_and_usage_telemetry_round_trip(self):
        r = self.make(extensions=self.skills(), extra_telemetry={"skill_active": [i % 2 for i in range(len(ACTIONS))]})
        self.assertEqual(r["experiment"]["extensions"]["skills"]["manifest"]["skills"][0]["name"], "flee")
        self.assertEqual(len(r["telemetry"]["skill_active"]), len(ACTIONS))
        self.assertEqual(X.validate_experiment(r)[0], [])
        self.assertEqual(R.verify(r), [])
        entry = L.replay_summary("x.json", "t", {"source": r["source"], "outcome": r["outcome"], "experiment": r["experiment"],
                                                  "experiment_problems": [], "experiment_warnings": []}, "/u")
        self.assertEqual(entry["experiment"]["extensions"], ["skills"])

    def test_usage_series_must_exist_and_match_the_actions(self):
        with self.assertRaises(ValueError):                                                # series missing
            self.make(extensions=self.skills())
        with self.assertRaises(ValueError):                                                # wrong length
            self.make(extensions=self.skills(), extra_telemetry={"skill_active": [1, 2]})
        with self.assertRaises(ValueError):                                                # cannot shadow a built-in series
            self.make(extra_telemetry={"value": [0] * len(ACTIONS)})

    def test_a_skills_record_without_manifest_only_warns(self):
        r = self.make(extensions={"skills": {}})
        errors, warnings = X.validate_experiment(r)
        self.assertEqual(errors, [])
        self.assertTrue(any("manifest" in w for w in warnings))


class LibraryUse(Base):
    def library(self, with_run=True, replays=None):
        rdir = os.path.join(self.tmp, "replays")
        os.makedirs(rdir, exist_ok=True)
        files = []
        for name, replay in (replays or {}).items():
            with open(os.path.join(rdir, name), "w") as f:
                json.dump(replay, f)
            files.append({"file": name, "title": name})
        with open(os.path.join(rdir, "index.json"), "w") as f:
            json.dump({"format": "skillforge-replay-index/1", "replays": files}, f)
        runs = self.runs if with_run else os.path.join(self.tmp, "no_runs")
        return L.Library(runs_dir=runs, replay_dir=rdir, examples_dir=os.path.join(self.tmp, "no_examples"))

    def test_new_replay_appears_under_its_local_run_with_its_metadata(self):
        lib = self.library(replays={"a.json": self.make()})
        self.assertEqual([e["id"] for e in lib.bundled()], [])                          # not a bundled example: the run is local
        e = lib.find("local:myrun")
        x = e["replays"][0]["experiment"]
        self.assertEqual((x["requested_budget"], x["trained_timesteps"], x["algorithm"]), (1_000_000, 1_001_472, "MaskablePPO"))
        self.assertEqual(x["aggregate"]["score_mean"], 900.0)
        self.assertEqual(x["problems"], [])
        self.assertEqual(x["references"]["model"]["file"].endswith("model.zip"), True)
        self.assertEqual(e["provenance"]["checkpoint"]["trained_timesteps"], 1_001_472)
        self.assertIn("evals.jsonl", [f["name"] for f in e["artifacts"]["files"]])
        self.assertEqual({f["name"]: f["export"] for f in e["artifacts"]["files"]}["evals.jsonl"], "optional")

    def test_replay_of_a_run_that_is_not_here_stands_alone_with_its_embedded_configuration(self):
        lib = self.library(with_run=False, replays={"a.json": self.make(checkpoint=1000, timesteps=1000)})
        (e,) = lib.bundled()
        self.assertEqual(e["id"], "bundled:myrun")
        self.assertEqual(e["config_status"]["kind"], "bundled")
        self.assertEqual(e["config_status"]["verification"], "match")
        self.assertIn("embedded in the replay", e["config_status"]["detail"])
        self.assertEqual(lib.get(e["id"])["config"], self.cfg)
        self.assertEqual(e["provenance"]["git_commit"], "abc123")
        self.assertEqual((e["seed"], e["objective"], e["training_budget"], e["action_mask"]), (3, "speedrun", 1_000_000, "stationary"))
        row = lib.examples()[0]
        self.assertEqual((row["checkpoint"], row["recorded_timesteps"], row["can_load"]), (1000, 1000, True))
        self.assertEqual([b["key"] for b in row["budgets"]], ["original", "checkpoint"])        # original vs checkpoint timestep

    def test_inconsistent_embedded_metadata_is_reported_and_not_trusted(self):
        bad = copy.deepcopy(self.make())
        bad["experiment"]["config"]["ppo"]["learning_rate"] = 0.5
        lib = self.library(with_run=False, replays={"a.json": bad})
        (e,) = lib.bundled()
        self.assertTrue(e["replays"][0]["experiment"]["problems"])
        self.assertIsNone(e["replays"][0]["experiment"]["aggregate"])
        self.assertNotEqual(e["config_status"]["kind"], "bundled")                       # fell back to reconstruction from source
        self.assertNotEqual(e["config"] if "config" in e else None, bad["experiment"]["config"])

    def test_legacy_and_new_replays_coexist(self):
        legacy = json.load(open(os.path.join(R.REPLAY_DIR, "score_seed1_final_sto_fixed_ep25.json")))
        lib = self.library(replays={"old.json": legacy, "new.json": self.make()})
        old = [e for e in lib.bundled()]
        self.assertEqual([e["original_run"] for e in old], ["score_1M_maskstationary_seed1"])
        self.assertIsNone(old[0]["replays"][0]["experiment"])
        self.assertEqual(lib.find("local:myrun")["replays"][0]["file"], "new.json")

    def test_export_includes_replays_with_metadata_and_evaluation_records_are_optional(self):
        import io, zipfile
        lib = self.library(replays={"a.json": self.make()})
        light, full = io.BytesIO(), io.BytesIO()
        lib.export_package("local:myrun", light)
        lib.export_package("local:myrun", full, include_evaluations=True)
        a, b = set(zipfile.ZipFile(light).namelist()), set(zipfile.ZipFile(full).namelist())
        self.assertNotIn("evals.jsonl", a)
        self.assertIn("evals.jsonl", b)
        self.assertEqual(b - a, {"evals.jsonl"})
        self.assertIn("replays/a.json", a)
        self.assertIn("eval_history.csv", a)
        packed = json.loads(zipfile.ZipFile(light).read("replays/a.json"))
        self.assertEqual(packed["experiment"]["config"], self.cfg)
        res = L.Library(runs_dir=os.path.join(self.tmp, "mate", "runs")).import_package(light.getvalue())
        got = L.Library(runs_dir=os.path.join(self.tmp, "mate", "runs")).find(res["id"])
        self.assertEqual(got["replays"][0]["experiment"]["trained_timesteps"], 1_001_472)

    def test_new_replay_is_listed_by_the_record_command_check(self):
        self.assertEqual(R.library_listing("score_seed1_final_sto_fixed_ep25.json"), ["bundled:score_1M_maskstationary_seed1"] +
                         (["local:score_1M_maskstationary_seed1"] if os.path.isfile(os.path.join(R.ROOT, "runs", "score_1M_maskstationary_seed1", "config.json")) else []))
        self.assertEqual(R.library_listing("does_not_exist.json"), [])


class ViewerCompatibility(Base):
    def test_new_replays_play_in_the_wasm_verifier_like_old_ones(self):
        node = shutil.which("node")
        wasm = os.path.join(ROOT, "pacman_gym", "web", "pacman_core.wasm")
        if not node or not os.path.exists(wasm):
            self.skipTest("node or pacman_core.wasm not available")
        path = os.path.join(self.tmp, "new.json")
        with open(path, "w") as f:
            json.dump(self.make(), f, separators=(",", ":"))
        r = subprocess.run([node, os.path.join(ROOT, "pacman_gym", "web", "replay.mjs"), path,
                            os.path.join(R.REPLAY_DIR, "score_seed1_final_sto_fixed_ep25.json")], capture_output=True, text=True, cwd=ROOT)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(r.stdout.count("OK"), 2, r.stdout)

    def test_viewer_checks_only_what_it_always_checked(self):
        html = open(os.path.join(ROOT, "pacman_gym", "web", "viewer.mjs"), encoding="utf-8").read()   # the viewer's script (shared by both pages)
        body = html[html.index("function replayProblem"):html.index("async function openReplay")]
        self.assertNotIn("experiment", body)                                              # new field is optional for the viewer
        for key in ("format", "actions", "noop_start", "outcome"):
            self.assertIn(key, body)


if __name__ == "__main__":
    unittest.main()
