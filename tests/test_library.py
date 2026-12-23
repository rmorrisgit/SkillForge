"""Tests for the experiment library (lab/library.py), the Lab's use of it (lab/server.py) and the pages' wiring.

    .\\.venv\\Scripts\\python -m unittest tests.test_library -v

Bundled examples are synthetic (tests/example_fixtures.py: real engine games, files written by the platform's own code); everything else
happens in temporary folders. No training
is started and no model is loaded."""
import copy, io, json, os, re, shutil, stat, sys, tempfile, unittest, zipfile
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from lab import library as L          # noqa: E402
from lab import server as S           # noqa: E402
from skillforge import config as C    # noqa: E402
from tests import example_fixtures as FX   # noqa: E402

STATIC = os.path.join(ROOT, "lab", "static")
def EXPECTED():
    """(objective, seed, checkpoint, recorded timesteps, display name, training hash) of each fixture example, from its own configuration."""
    FX.fixture()
    return [(s["config"]["reward"]["objective"], s["config"]["train"]["seed"], s["checkpoint"], s["timesteps"], s["name"], s["training_hash"])
            for s in FX.SPECS]


EVAL_HASH = C.eval_hash(C.load_config(None, []))       # the default evaluation protocol every example was evaluated with


def make_run(runs_dir, name, cfg, summary=True, model=True, checkpoints=(), history=True, meta=True):
    d = os.path.join(runs_dir, name)
    os.makedirs(d)
    json.dump(cfg, open(os.path.join(d, "config.json"), "w"))
    if meta:
        th, eh = L.config_hashes(cfg)
        json.dump({"training_hash": th, "eval_hash": eh, "git_commit": "abc123", "started": "2026-01-02T03:04:05",
                   "algorithm": "PPO", "python": "3.13", "stable_baselines3": "2.9.2"}, open(os.path.join(d, "meta.json"), "w"))
    if summary:
        json.dump({"total_timesteps": 2048, "wall_seconds": 12.5, "steps_per_second": 100.0, "eval_seconds": 2.0,
                   "steps_per_second_excluding_eval": 120.0,
                   "training_episodes": {"episodes": 4, "episodes_clearing_a_level": 0, "level_clears": []}}, open(os.path.join(d, "train_summary.json"), "w"))
    if history:
        with open(os.path.join(d, "eval_history.csv"), "w", newline="") as f:
            f.write("label,timesteps,wall_seconds,sto_fixed_score,sto_fixed_completion_rate,sto_fixed_first_level_fraction\n"
                    "1000,1000,1.0,500.0,0.0,0.5\nfinal,2048,2.0,700.0,0.1,0.6\n")
    if model:
        open(os.path.join(d, "model.zip"), "wb").write(b"PK\x03\x04model")
    if checkpoints:
        os.makedirs(os.path.join(d, "checkpoints"))
        for n in checkpoints:
            open(os.path.join(d, "checkpoints", f"model_{n}_steps.zip"), "wb").write(b"PK\x03\x04ckpt")
    return d


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="sf_lib_test_")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.runs = os.path.join(self.tmp, "runs")
        os.makedirs(self.runs)
        FX.install(self)                                       # the bundled examples of these tests (synthetic)
        self.lib = L.Library(runs_dir=self.runs)
        p = mock.patch.object(S, "RUNS_DIR", self.runs)
        p.start()
        self.addCleanup(p.stop)

    def example(self, i):
        return self.lib.examples()[i]

    def sample_cfg(self, **sets):
        return C.load_config(None, [f"{k}={v}" for k, v in sets.items()])

    def export_bytes(self, entry_id, models=False, lib=None):
        buf = io.BytesIO()
        (lib or self.lib).export_package(entry_id, buf, include_models=models)
        return buf.getvalue()

    @staticmethod
    def build_zip(files, manifest=True, mutate=None):
        """files: {name: bytes}; writes a package with a valid manifest unless told otherwise."""
        buf = io.BytesIO()
        listed = {n: {"sha256": __import__("hashlib").sha256(b).hexdigest(), "size": len(b)} for n, b in files.items()}
        with zipfile.ZipFile(buf, "w") as zf:
            for n, b in files.items():
                zf.writestr(n, b)
            if manifest:
                zf.writestr("manifest.json", json.dumps({"format": L.FORMAT_PACKAGE, "created": "x", "files": listed}))
            if mutate:
                mutate(zf)
        return buf.getvalue()

    @staticmethod
    def minimal_files(name="Teammate run", **extra):
        exp = {"format": L.FORMAT_ENTRY, "name": name, "environment": "pacman", "hashes": {}}
        files = {"experiment.json": json.dumps(exp).encode()}
        files.update(extra)
        return files


class BundledExamples(Base):
    def test_five_examples_are_discovered_from_the_replay_index(self):
        rows = self.lib.examples()
        self.assertEqual([r["name"] for r in rows], [e[4] for e in EXPECTED()])
        index = json.load(open(os.path.join(L.REPLAY_DIR, "index.json")))
        self.assertEqual([r["replay_file"] for r in rows], [e["file"] for e in index["replays"]])
        for r, (obj, seed, ck, ts, _, th) in zip(rows, EXPECTED()):
            self.assertEqual((r["objective"], r["seed"], r["checkpoint"], r["recorded_timesteps"]), (obj, seed, ck, ts))
            self.assertEqual(r["training_budget"], 1_000_000)
            self.assertEqual(r["config_status"]["training_hash"]["computed"], th)

    def test_example_shows_replay_result_and_config_status(self):
        r = self.example(1)
        o = FX.SPECS[1]["outcome"]                             # the recorded game, re-simulated on the engine
        self.assertEqual(r["replay"]["outcome"]["score"], o["score"])
        self.assertGreaterEqual(o["levels_cleared"], 1)
        self.assertEqual(r["replay"]["outcome"]["levels_cleared"], o["levels_cleared"])
        self.assertEqual(r["replay"]["outcome"]["level_clear_ticks"], o["level_clear_ticks"])
        self.assertEqual(r["config_status"]["verification"], "match")
        self.assertEqual(r["config_status"]["kind"], "original")
        self.assertEqual(self.example(4)["notable"], [{"key": "ppo.ent_coef", "value": 0.01, "default": 0.05}])
        self.assertEqual(self.example(0)["notable"], [])

    def test_lab_panel_and_library_share_one_catalogue(self):
        ids = {e["id"] for e in self.lib.entries() if e["source"] == "bundled"}
        self.assertEqual(ids, {r["id"] for r in self.lib.examples()})
        for r in self.lib.examples():
            self.assertTrue(r["details_url"].startswith("/library.html?id=bundled:"))
            self.assertIn(f"replay={r['replay_file']}", r["watch_url"])

    def test_bundled_check_passes(self):
        self.assertEqual(L.check_bundled(self.lib), [])

    def test_fresh_install_without_runs(self):
        lib = L.Library(runs_dir=os.path.join(self.tmp, "does-not-exist"))
        self.assertEqual(len(lib.bundled()), 5)
        self.assertEqual(lib.local(), [])
        self.assertEqual(lib.imported(), [])
        self.assertEqual(len(lib.entries()), 5)
        self.assertEqual(len(lib.examples()), 5)

    def test_empty_replay_index(self):
        d = os.path.join(self.tmp, "replays")
        os.makedirs(d)
        json.dump({"format": "skillforge-replay-index/1", "replays": []}, open(os.path.join(d, "index.json"), "w"))
        lib = L.Library(runs_dir=self.runs, replay_dir=d)
        self.assertEqual(lib.entries(), [])
        self.assertEqual(L.Library(runs_dir=self.runs, replay_dir=os.path.join(self.tmp, "nowhere")).entries(), [])


class Reconstruction(Base):
    def replays(self):
        # the bundled examples (all 1M-step runs); recordings made on this machine (index.local.json) have other budgets
        return [(f, p) for f, _, p in self.lib.replay_index(bundled_only=True)]

    def test_reconstruction_from_metadata_matches_stored_hashes(self):
        for f, p in self.replays():
            cfg, assumed, missing, notes = L.reconstruct_config(p["source"], budget=1_000_000)
            th, eh = L.config_hashes(cfg)
            self.assertEqual((th, eh), (p["source"]["training_hash"], p["source"]["eval_hash"]), f)
            self.assertEqual(missing, [])
            self.assertNotIn("train.seed", assumed)
            self.assertIn("env.frame_skip", assumed)             # defaults are listed, never silent
            self.assertEqual(cfg["env"], {"frame_skip": 4, "max_episode_steps": 10000, "noop_max": 0})
            self.assertEqual((cfg["train"]["n_envs"], cfg["ppo"]["n_steps"], cfg["ppo"]["batch_size"], cfg["ppo"]["n_epochs"]), (8, 256, 512, 4))
            self.assertEqual((cfg["ppo"]["gae_lambda"], cfg["ppo"]["clip_range"], cfg["policy"]["net_arch"], cfg["normalize"]["reward"]),
                             (0.95, 0.2, [256, 256], True))

    def test_final_replays_note_that_timesteps_are_not_the_budget(self):
        f, p = next((f, p) for f, p in self.replays() if "seed1_final_sto" in f)
        _, _, _, notes = L.reconstruct_config(p["source"], budget=1_000_000)
        self.assertTrue(any("1,001,472" in n for n in notes))

    def test_hashes_confirm_only_what_they_cover(self):
        cs = self.example(0)["config_status"]
        self.assertIn("seed", cs["covers"])
        self.assertIn("does not guarantee identical", cs["covers"])

    def test_bundled_configs_do_not_change_with_repository_defaults(self):
        changed = os.path.join(self.tmp, "changed.toml")
        text = open(C.DEFAULT, encoding="utf-8").read().replace("n_steps = 256", "n_steps = 512").replace("[256, 256]", "[64, 64]")
        open(changed, "w", encoding="utf-8").write(text)
        with mock.patch.object(C, "DEFAULT", changed):
            for f, p in self.replays():                        # a fresh reconstruction now drifts away from the stored hash ...
                cfg, *_ = L.reconstruct_config(p["source"], budget=1_000_000)
                self.assertNotEqual(L.config_hashes(cfg)[0], p["source"]["training_hash"])
            for e in L.Library(runs_dir=self.runs).bundled():  # ... while the stored configurations still verify
                self.assertEqual(e["config_status"]["verification"], "match", e["id"])
            fs = S.form_settings(self.example(1)["id"], self.example(1)["replay_file"], "original")
            self.assertTrue(fs["reproduces_settings"])         # and loading them restores the original values over the new defaults
            self.assertEqual(fs["plan"]["training_hash"], FX.SPECS[1]["training_hash"])

    def test_missing_metadata_gives_partial_reconstruction_without_silent_defaults(self):
        cfg, assumed, missing, notes = L.reconstruct_config({"objective": "speedrun", "seed": 4, "action_mask": "stationary"})
        self.assertIn("reward weights", missing)
        self.assertIn("ppo.ent_coef", missing)
        self.assertIn("ppo.learning_rate", missing)
        status = L.config_status(cfg, "partial", "test", "0" * 16, None, assumed=assumed, missing=missing)
        self.assertEqual(status["verification"], "mismatch")
        self.assertIn("mismatch", status["label"])
        self.assertNotEqual(status["kind"], "original")

    def test_untrusted_metadata_cannot_inject_settings(self):
        cfg, _, missing, _ = L.reconstruct_config({"training": {"objective": "score", "ent_coef": "0.1\n[x]", "gamma": True,
                                                                "reward_weights": {"score": 1, "bad": 1}, "action_mask": "evil", "seed": -3}})
        self.assertIn("ppo.ent_coef", missing)
        self.assertIn("ppo.gamma", missing)
        self.assertIn("reward weights", missing)
        self.assertIn("mask.mode", missing)
        self.assertIn("train.seed", missing)
        self.assertEqual(cfg["mask"]["mode"], "none")

    def test_status_distinguishes_the_four_cases(self):
        cfg = self.sample_cfg()
        th, eh = L.config_hashes(cfg)
        self.assertEqual(L.config_status(cfg, "original", "x", th, eh)["label"], "Original configuration available · training and evaluation hashes match")
        self.assertEqual(L.config_status(cfg, "reconstructed", "x", th, eh)["label"], "Reconstructed configuration, training and evaluation hashes match")
        self.assertTrue(L.config_status(cfg, "partial", "x", th, eh)["label"].startswith("Partially reconstructed"))
        self.assertEqual(L.config_status(cfg, "reconstructed", "x", "f" * 16, eh)["label"], "Configuration hash mismatch")
        self.assertEqual(L.config_status(None, "original", "x", th, eh)["verification"], "none")
        self.assertEqual(L.config_status(cfg, "original", "x", None, None)["verification"], "unverified")


class RetrainingForm(Base):
    def test_loading_each_example_reproduces_its_training_hash_at_the_original_budget(self):
        for r, (obj, seed, ck, ts, _, th) in zip(self.lib.examples(), EXPECTED()):
            fs = S.form_settings(r["id"], r["replay_file"], "original")
            self.assertEqual(fs["spec"]["timesteps"], "1000000", r["name"])
            self.assertTrue(fs["plan"]["ok"], (r["name"], fs["plan"]["errors"]))
            self.assertEqual(fs["plan"]["training_hash"], th, r["name"])
            self.assertEqual(fs["plan"]["eval_hash"], EVAL_HASH)
            self.assertTrue(fs["reproduces_settings"])
            self.assertEqual(fs["differences"], [])
            self.assertEqual(fs["spec"]["objective"], obj)
            self.assertEqual(fs["spec"]["seed"], str(seed))

    def test_form_receives_every_recoverable_setting(self):
        fs = S.form_settings(self.example(4)["id"], self.example(4)["replay_file"], "original")
        spec = fs["spec"]
        self.assertEqual(spec["weights"], {"score": "0.0", "pellet": "10.0", "level_clear": "1000.0", "step": "-0.5", "life_loss": "0.0"})
        adv = spec["advanced"]
        for key in ("ppo.ent_coef", "ppo.learning_rate", "ppo.gamma", "ppo.n_steps", "ppo.batch_size", "ppo.n_epochs", "ppo.gae_lambda",
                    "ppo.clip_range", "policy.net_arch", "train.n_envs", "mask.mode", "normalize.reward", "env.frame_skip",
                    "env.max_episode_steps", "env.noop_max", "train.checkpoint_freq", "eval.freq", "eval.seed"):
            self.assertIn(key, adv, key)
        self.assertEqual(adv["ppo.ent_coef"], "0.01")
        self.assertEqual(adv["mask.mode"], '"stationary"')
        self.assertEqual(adv["normalize.reward"], "true")
        self.assertEqual(adv["policy.net_arch"], "[256,256]")
        self.assertEqual(adv["train.checkpoint_freq"], "200000")  # the original's value, not the default
        self.assertEqual({a["key"] for a in S.bootstrap_info()["advanced"]} >= set(adv), True)

    def test_original_vs_checkpoint_budget(self):
        r = self.example(1)                                    # speedrun seed 3, 600K checkpoint of a 1M run
        self.assertEqual([b["key"] for b in r["budgets"]], ["original", "checkpoint"])
        orig = S.form_settings(r["id"], r["replay_file"], "original")
        ck = S.form_settings(r["id"], r["replay_file"], "checkpoint")
        self.assertEqual((orig["spec"]["timesteps"], ck["spec"]["timesteps"]), ("1000000", "600000"))
        self.assertTrue(orig["training_hash_matches_original"])
        self.assertFalse(ck["training_hash_matches_original"])
        self.assertFalse(ck["reproduces_settings"])
        self.assertNotEqual(ck["plan"]["training_hash"], orig["plan"]["training_hash"])
        self.assertEqual(ck["differences"], ["train.total_timesteps"])
        self.assertFalse(ck["budget"]["reproduces_original"])
        self.assertTrue(any("not the same model" in n for n in ck["notes"]))
        self.assertTrue(any("from scratch" in n for n in orig["notes"]))
        self.assertIn("600K checkpoint", " ".join(orig["notes"]))

    def test_other_examples_offer_a_single_budget(self):
        self.assertEqual([[b["key"] for b in r["budgets"]] for r in self.lib.examples()],
                         [["original"], ["original", "checkpoint"], ["original"], ["original"], ["original"]])
        with self.assertRaises(S.ApiError) as cm:
            S.form_settings(self.example(0)["id"], self.example(0)["replay_file"], "checkpoint")
        self.assertEqual(cm.exception.status, 400)

    def test_nothing_is_queued_or_started(self):
        before = len(S.TRAIN.jobs)
        S.form_settings(self.example(0)["id"], self.example(0)["replay_file"], "original")
        self.assertEqual(len(S.TRAIN.jobs), before)

    def test_run_name_suggestion_is_unique(self):
        r = self.example(1)
        first = S.form_settings(r["id"], r["replay_file"], "original")["spec"]["name"]
        self.assertEqual(first, "speedrun_1M_maskstationary_seed3_retrain")
        os.makedirs(os.path.join(self.runs, first))
        open(os.path.join(self.runs, first, "config.json"), "w").write("{}")
        second = S.form_settings(r["id"], r["replay_file"], "original")["spec"]["name"]
        self.assertEqual(second, first + "2")
        self.assertEqual(S.form_settings(r["id"], r["replay_file"], "checkpoint")["spec"]["name"], "speedrun_600k_maskstationary_seed3_retrain")
        self.assertEqual(S.form_settings(self.example(4)["id"], self.example(4)["replay_file"], "original")["spec"]["name"],
                         "speedrun_1M_maskstationary_ent001_seed1_retrain")

    def test_generated_command_and_validation(self):
        fs = S.form_settings(self.example(4)["id"], self.example(4)["replay_file"], "original")
        cmd = fs["plan"]["command"]
        self.assertIn("-m skillforge.train --objective speedrun --timesteps 1000000 --seed 1 --name speedrun_1M_maskstationary_ent001_seed1_retrain", cmd)
        self.assertIn('--set "mask.mode=\\"stationary\\""', cmd)
        self.assertIn("--set ppo.ent_coef=0.01", cmd)
        self.assertIn("--live", cmd)
        self.assertTrue(fs["plan"]["ok"])
        bad = dict(fs["spec"], advanced=dict(fs["spec"]["advanced"], **{"ppo.n_steps": "-5", "mask.mode": '"nope"'}))
        plan = S.build_run(bad)
        self.assertFalse(plan["ok"])
        self.assertTrue(any("ConfigError" in e or "mask" in e for e in plan["errors"]))
        taken = dict(fs["spec"], name="x y")
        self.assertFalse(S.build_run(taken)["ok"])

    def test_settings_without_configuration_are_refused(self):
        with self.assertRaises(S.ApiError) as cm:
            with mock.patch.object(L.Library, "get", return_value={"config": None, "replays": [], "hashes": {}}):
                S.form_settings("bundled:whatever")
        self.assertEqual(cm.exception.status, 409)

    def test_unknown_stored_settings_are_kept_as_extra_set_lines(self):
        cfg = self.sample_cfg()
        cfg["ppo"]["target_kl"] = 0.02
        cfg["ppo"]["vf_coef"] = 0.4
        run = make_run(self.runs, "extra_run", cfg)
        fs = S.form_settings("local:extra_run")
        self.assertIn("ppo.target_kl=0.02", fs["spec"]["extra_sets"])
        self.assertEqual(fs["plan"]["training_hash"], L.config_hashes(cfg)[0])
        self.assertTrue(fs["reproduces_settings"], fs["differences"])


class LocalExperiments(Base):
    def test_discovery_and_artifacts(self):
        cfg = self.sample_cfg()
        make_run(self.runs, "done_run", cfg, checkpoints=(1000, 2000))
        make_run(self.runs, "partial_run", cfg, summary=False, model=False, history=False)
        os.makedirs(os.path.join(self.runs, "_archive"))
        os.makedirs(os.path.join(self.runs, "references"))
        os.makedirs(os.path.join(self.runs, "no_config"))
        e = {x["name"]: x for x in self.lib.local()}
        self.assertEqual(set(e), {"done_run", "partial_run"})
        done = e["done_run"]
        self.assertEqual(done["id"], "local:done_run")
        self.assertEqual(done["status"], "finished")
        self.assertEqual(done["artifacts"]["checkpoints"], [1000, 2000])
        self.assertTrue(done["artifacts"]["model"] and done["artifacts"]["evaluation_history"] and done["artifacts"]["config"])
        self.assertEqual(done["config_status"]["kind"], "original")
        self.assertEqual(done["config_status"]["verification"], "match")
        self.assertEqual(done["provenance"]["git_commit"], "abc123")
        self.assertEqual(e["partial_run"]["status"], "incomplete")
        self.assertFalse(e["partial_run"]["artifacts"]["model"])
        self.assertEqual(L.Library(runs_dir=self.runs, running=lambda: {"partial_run"}).find("local:partial_run")["status"], "running")

    def test_detail_has_history_summary_and_no_heavy_fields_in_the_list(self):
        make_run(self.runs, "done_run", self.sample_cfg())
        listed = self.lib.entries()
        self.assertFalse(any("config" in e or "history" in e for e in listed))
        d = self.lib.get("local:done_run")
        self.assertEqual(len(d["history"]["rows"]), 2)
        self.assertEqual(d["summary"]["wall_seconds"], 12.5)
        self.assertEqual(d["config"]["train"]["seed"], 1)

    def test_corrupt_files_do_not_break_the_library(self):
        d = make_run(self.runs, "bad_run", self.sample_cfg())
        open(os.path.join(d, "eval_history.csv"), "w").write("")
        open(os.path.join(d, "train_summary.json"), "w").write("{not json")
        e = self.lib.find("local:bad_run")
        self.assertFalse(e["artifacts"]["evaluation_history"])
        self.assertEqual(e["status"], "incomplete")

    def test_model_dependent_actions_need_model_files(self):
        make_run(self.runs, "with_model", self.sample_cfg())
        make_run(self.runs, "no_model", self.sample_cfg(), model=False)
        a = self.lib.model_actions(self.lib.find("local:with_model"))
        b = self.lib.model_actions(self.lib.find("local:no_model"))
        self.assertTrue(a["record_replay"]["ok"] and a["evaluate"]["ok"])
        self.assertFalse(b["record_replay"]["ok"])
        self.assertIn("no model.zip", b["evaluate"]["why"])
        bundled = self.lib.model_actions(self.lib.bundled()[0])
        self.assertFalse(bundled["record_replay"]["ok"] or bundled["evaluate"]["ok"])
        self.assertIn("replay-only", bundled["record_replay"]["why"])
        # settings, replays and retraining do not need weights
        fs = S.form_settings("local:no_model")
        self.assertTrue(fs["plan"]["ok"])

    def test_evaluate_plan_uses_existing_tooling(self):
        make_run(self.runs, "r1", self.sample_cfg(), checkpoints=(1000,))
        make_run(self.runs, "r2", self.sample_cfg(), model=False)
        self.assertEqual(S.evaluate_plan({"run": "r1"})["args"], ["-m", "skillforge.evaluate", os.path.join("runs", "r1")])
        self.assertEqual(S.evaluate_plan({"run": "r1", "checkpoint": "1000"})["args"][-2:], ["--checkpoint", "1000"])
        for body in ({"run": "r2"}, {"run": "r1", "checkpoint": "5"}, {"run": "../x"}):
            with self.assertRaises(S.ApiError):
                S.evaluate_plan(body)

    def test_new_run_is_discovered_after_training_writes_its_folder(self):
        self.assertEqual(self.lib.local(), [])
        make_run(self.runs, "fresh", self.sample_cfg(), summary=False, model=False, history=False)
        self.assertEqual([e["name"] for e in self.lib.local()], ["fresh"])


class SharingExperiments(Base):
    def test_lightweight_export_import_roundtrip(self):
        src = self.example(1)["id"]
        data = self.export_bytes(src)
        names = set(zipfile.ZipFile(io.BytesIO(data)).namelist())
        self.assertEqual(names, {"manifest.json", "experiment.json", "config.json", "meta.json", "train_summary.json", "eval_history.csv",
                                 "replays/speedrun_seed3_600000_det_noop30_ep2.json"})
        other = L.Library(runs_dir=os.path.join(self.tmp, "teammate", "runs"))
        res = other.import_package(data)
        self.assertEqual(res["id"], "imported:Speedrun_seed_3")
        e = other.get(res["id"])
        self.assertEqual(e["source"], "imported")
        self.assertEqual(e["config"], self.lib.get(src)["config"])
        self.assertEqual(e["config_status"]["verification"], "match")
        self.assertEqual(e["config_status"]["kind"], "exported")
        self.assertIn("original", e["config_status"]["detail"])
        self.assertEqual(e["hashes"]["stored_training"], FX.SPECS[1]["training_hash"])
        self.assertEqual(len(e["replays"]), 1)
        self.assertEqual(e["replays"][0]["outcome"]["score"], FX.SPECS[1]["outcome"]["score"])
        self.assertEqual(e["provenance"]["git_commit"], self.lib.get(src)["provenance"]["git_commit"])
        self.assertEqual(e["provenance"]["export"]["id"], src)
        self.assertEqual(e["provenance"]["import"]["package_format"], L.FORMAT_PACKAGE)
        self.assertTrue(os.path.exists(other.replay_file(res["id"], e["replays"][0]["file"])))
        self.assertIn("no model weights", " ".join(res["warnings"]))
        self.assertEqual(S.RUNS_DIR, self.runs)

    def test_import_never_overwrites(self):
        data = self.export_bytes(self.example(0)["id"])
        a = self.lib.import_package(data)
        marker = os.path.join(self.lib.import_dir, a["id"].split(":")[1], "marker.txt")
        open(marker, "w").write("keep")
        b = self.lib.import_package(data)
        self.assertNotEqual(a["id"], b["id"])
        self.assertTrue(b["id"].endswith("-2"))
        self.assertEqual(open(marker).read(), "keep")
        self.assertEqual(len(self.lib.imported()), 2)
        self.assertEqual(len([n for n in os.listdir(self.lib.import_dir) if n.startswith(".")]), 0)

    def test_metadata_is_preserved_verbatim(self):
        data = self.export_bytes(self.example(2)["id"])
        pkg = zipfile.ZipFile(io.BytesIO(data))
        res = self.lib.import_package(data)
        folder = os.path.join(self.lib.import_dir, res["id"].split(":")[1])
        for name in ("experiment.json", "config.json", "meta.json", "manifest.json"):
            self.assertEqual(open(os.path.join(folder, name), "rb").read(), pkg.read(name), name)

    def test_models_are_optional_and_stay_inert(self):
        make_run(self.runs, "big", self.sample_cfg(), checkpoints=(1000,))
        light = zipfile.ZipFile(io.BytesIO(self.export_bytes("local:big"))).namelist()
        full = zipfile.ZipFile(io.BytesIO(self.export_bytes("local:big", models=True))).namelist()
        self.assertFalse(any("model" in n and n.endswith(".zip") for n in light))
        self.assertIn("model.zip", full)
        self.assertIn("checkpoints/model_1000_steps.zip", full)
        for n in ("eval_history.csv", "train_summary.json", "config.json", "meta.json"):
            self.assertIn(n, light)
        res = self.lib.import_package(self.export_bytes("local:big", models=True))
        e = self.lib.find(res["id"])
        self.assertTrue(e["artifacts"]["model"])
        self.assertTrue(e["models_inert"])
        actions = self.lib.model_actions(e)
        self.assertFalse(actions["record_replay"]["ok"] or actions["evaluate"]["ok"])
        self.assertIn("never loaded automatically", actions["evaluate"]["why"])
        self.assertEqual(self.lib.get(res["id"])["history"]["rows"][-1]["label"], "final")

    def test_missing_artifacts_are_handled(self):
        res = self.lib.import_package(self.build_zip(self.minimal_files()))
        e = self.lib.get(res["id"])
        self.assertFalse(e["has_config"])
        self.assertEqual(e["config_status"]["verification"], "none")
        self.assertEqual(e["status"], "incomplete")
        self.assertEqual(e["replays"], [])
        self.assertTrue(any("config.json" in w for w in res["warnings"]))
        with self.assertRaises(S.ApiError):
            with mock.patch.object(S, "library", return_value=self.lib):
                S.form_settings(res["id"])
        with self.assertRaises(L.LibraryError):
            self.lib.config_download(res["id"])
        self.assertFalse(self.lib.model_actions(self.lib.find(res["id"]))["evaluate"]["ok"])

    def test_tampered_configuration_is_reported_as_hash_mismatch(self):
        cfg = self.sample_cfg()
        th, eh = L.config_hashes(cfg)
        tampered = copy.deepcopy(cfg)
        tampered["ppo"]["learning_rate"] = 0.5
        files = self.minimal_files(**{"config.json": json.dumps(tampered).encode(),
                                      "meta.json": json.dumps({"training_hash": th, "eval_hash": eh}).encode()})
        res = self.lib.import_package(self.build_zip(files))
        e = self.lib.find(res["id"])
        self.assertEqual(e["config_status"]["verification"], "mismatch")
        self.assertEqual(e["config_status"]["label"], "Configuration hash mismatch")
        self.assertTrue(any("do not match" in w for w in res["warnings"]))

    def test_unsafe_and_malformed_imports_are_rejected_without_side_effects(self):
        good = self.minimal_files()
        cases = {}
        cases["not a zip"] = b"this is not a zip"
        cases["empty"] = b""
        cases["traversal"] = self.build_zip({**good, "../evil.json": b"{}"})
        cases["absolute"] = self.build_zip({**good, "/etc/passwd": b"x"})
        cases["backslash"] = self.build_zip({**good, "replays\\a.json": b"{}"})
        cases["unexpected file"] = self.build_zip({**good, "run.py": b"print(1)"})
        cases["nested unknown dir"] = self.build_zip({**good, "extra/config.json": b"{}"})
        cases["bad replay name"] = self.build_zip({**good, "replays/.hidden": b"{}"})
        cases["no manifest"] = self.build_zip(good, manifest=False)
        cases["no experiment"] = self.build_zip({"config.json": b"{}"})
        bad_sum = io.BytesIO()
        with zipfile.ZipFile(bad_sum, "w") as zf:
            zf.writestr("experiment.json", good["experiment.json"])
            zf.writestr("manifest.json", json.dumps({"format": L.FORMAT_PACKAGE, "files": {"experiment.json": {"sha256": "0" * 64, "size": 1}}}))
        cases["bad checksum"] = bad_sum.getvalue()
        unlisted = io.BytesIO()
        with zipfile.ZipFile(unlisted, "w") as zf:
            zf.writestr("experiment.json", good["experiment.json"])
            zf.writestr("config.json", b"{}")
            zf.writestr("manifest.json", json.dumps({"format": L.FORMAT_PACKAGE, "files": {}}))
        cases["file not in manifest"] = unlisted.getvalue()
        cases["wrong experiment format"] = self.build_zip({"experiment.json": json.dumps({"format": "x", "name": "n", "environment": "pacman"}).encode()})
        cases["bad name"] = self.build_zip({"experiment.json": json.dumps({"format": L.FORMAT_ENTRY, "name": "", "environment": "pacman"}).encode()})
        cases["bad environment"] = self.build_zip({"experiment.json": json.dumps({"format": L.FORMAT_ENTRY, "name": "n", "environment": "../x"}).encode()})
        cases["config not a configuration"] = self.build_zip(self.minimal_files(**{"config.json": json.dumps({"os": {"system": 1}}).encode()}))
        cases["config not json"] = self.build_zip(self.minimal_files(**{"config.json": b"\xff\xfe"}))
        cases["bad evals.jsonl"] = self.build_zip(self.minimal_files(**{"evals.jsonl": b"[1]\n"}))
        cases["bad history csv"] = self.build_zip(self.minimal_files(**{"eval_history.csv": b"a,b\n1,2\n"}))
        cases["model not a zip"] = self.build_zip(self.minimal_files(**{"model.zip": b"MZ not a zip"}))
        replay_ok = {"format": L.FORMAT_REPLAY, "source": {}, "outcome": {}, "actions": [0, 1]}
        cases["replay actions out of range"] = self.build_zip(self.minimal_files(**{"replays/a.json": json.dumps({**replay_ok, "actions": [0, 9]}).encode()}))
        cases["replay wrong format"] = self.build_zip(self.minimal_files(**{"replays/a.json": json.dumps({**replay_ok, "format": "other"}).encode()}))

        def symlink(zf):
            info = zipfile.ZipInfo("config.json")
            info.external_attr = (stat.S_IFLNK | 0o777) << 16
            zf.writestr(info, "/etc/passwd")
        cases["symlink"] = self.build_zip(good, mutate=symlink)
        for name, data in cases.items():
            with self.subTest(name):
                with self.assertRaises(L.LibraryError):
                    self.lib.import_package(data)
        self.assertEqual(self.lib.imported(), [])
        self.assertEqual(os.listdir(self.lib.import_dir) if os.path.isdir(self.lib.import_dir) else [], [])
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "evil.json")))

    def test_size_limits(self):
        files = self.minimal_files(**{"meta.json": b"{" + b" " * 2000 + b"}"})
        data = self.build_zip(files)
        with mock.patch.dict(L.PACKAGE_FILES, {"meta.json": ("text", 100)}):
            with self.assertRaises(L.LibraryError):
                self.lib.import_package(data)
        with mock.patch.object(L, "MAX_PACKAGE_BYTES", 100):
            with self.assertRaises(L.LibraryError) as cm:
                self.lib.import_package(data)
            self.assertEqual(cm.exception.status, 413)
        with mock.patch.object(L, "MAX_FILES", 1):
            with self.assertRaises(L.LibraryError):
                self.lib.import_package(data)
        with mock.patch.object(L, "MAX_TOTAL_BYTES", 500):
            with self.assertRaises(L.LibraryError):
                self.lib.import_package(self.build_zip(self.minimal_files(**{"meta.json": b"{" + b" " * 1000 + b"}"})))
        with mock.patch.object(L, "MAX_REPLAY_ACTIONS", 1):
            r = {"format": L.FORMAT_REPLAY, "source": {}, "outcome": {}, "actions": [0, 1]}
            with self.assertRaises(L.LibraryError):
                self.lib.import_package(self.build_zip(self.minimal_files(**{"replays/a.json": json.dumps(r).encode()})))
        self.assertEqual(self.lib.imported(), [])

    def test_hostile_text_is_stored_as_data_only(self):
        exp = {"format": L.FORMAT_ENTRY, "name": "<img src=x onerror=alert(1)>", "environment": "pacman",
               "notes": "<script>alert(1)</script>", "hashes": {}}
        res = self.lib.import_package(self.build_zip({"experiment.json": json.dumps(exp).encode()}))
        e = self.lib.find(res["id"])
        self.assertEqual(e["name"], "<img src=x onerror=alert(1)>")      # kept as text; the pages insert it with textContent
        self.assertTrue(re.fullmatch(r"imported:[A-Za-z0-9._-]+", res["id"]))
        for page in ("library.js", "compare.js", "discovery.js", "livejobs.js"):
            js = open(os.path.join(STATIC, page), encoding="utf-8").read()
            self.assertNotIn(".innerHTML = `", js)
            self.assertFalse(re.search(r"innerHTML\s*=\s*[^\"'\s][^;]*\$\{", js), page)

    def test_ids_are_validated(self):
        for bad in ("local:../x", "bundled:", "other:x", "x", "local:a/b", None):
            with self.assertRaises(L.LibraryError):
                self.lib.find(bad)
        with self.assertRaises(L.LibraryError):
            self.lib.replay_file("imported:nope", "a.json")

    def test_replay_serving_is_limited_to_listed_files(self):
        res = self.lib.import_package(self.export_bytes(self.example(0)["id"]))
        file = self.lib.find(res["id"])["replays"][0]["file"]
        self.assertTrue(os.path.isfile(self.lib.replay_file(res["id"], file)))
        for bad in ("../experiment.json", "config.json", "..\\x.json", "other.json"):
            with self.assertRaises(L.LibraryError):
                self.lib.replay_file(res["id"], bad)
        with self.assertRaises(L.LibraryError):
            self.lib.replay_file(self.example(0)["id"], file)          # only imported experiments serve files this way

    def test_importing_does_not_start_training_or_load_models(self):
        before = (len(S.TRAIN.jobs), len(S.REPLAY.jobs), len(S.EVALUATE.jobs))
        make_run(self.runs, "big", self.sample_cfg(), checkpoints=(1000,))
        with mock.patch("subprocess.Popen") as popen:
            self.lib.import_package(self.export_bytes("local:big", models=True))
            popen.assert_not_called()
        self.assertEqual(before, (len(S.TRAIN.jobs), len(S.REPLAY.jobs), len(S.EVALUATE.jobs)))


class CompareIntegration(Base):
    def test_bundled_and_local_experiments_compare_together(self):
        make_run(self.runs, "mine", self.sample_cfg(**{"reward.objective": '"speedrun"', "mask.mode": '"stationary"'}))
        a, b = self.lib.bundled()[0]["id"], self.lib.bundled()[4]["id"]
        d = S.compare([a, b, "mine"])
        self.assertEqual([r["name"] for r in d["runs"]], [a, b, "mine"])
        self.assertEqual([r["source"] for r in d["runs"]], ["bundled", "bundled", "local"])
        keys = {x["key"] for x in d["diff"]}
        self.assertIn("ppo.ent_coef", keys)
        self.assertIn("reward.objective", keys)
        self.assertIn("meta.training_hash", keys)
        self.assertEqual(d["eval_hashes"][a], EVAL_HASH)

    def test_replay_only_entries_have_replays_but_no_invented_results(self):
        # a bundled example without a bundled evaluation (a contributed replay) has settings and replays but no curves
        tmp_examples = os.path.join(self.tmp, "examples_no_eval")
        os.makedirs(tmp_examples)
        for f in os.listdir(L.EXAMPLES_DIR):
            if not f.endswith(".evaluation.json"):
                shutil.copy(os.path.join(L.EXAMPLES_DIR, f), tmp_examples)
        bare = L.Library(runs_dir=self.runs, examples_dir=tmp_examples)
        with mock.patch.object(S, "library", return_value=bare):
            d = S.compare([bare.bundled()[0]["id"]])
        r = d["runs"][0]
        self.assertTrue(r["replay_only"])
        self.assertEqual(r["history"]["rows"], [])
        self.assertIsNone(r["summary"])
        self.assertEqual(len(r["replays"]), 1)
        self.assertEqual(r["replays"][0]["outcome"]["score"], FX.SPECS[0]["outcome"]["score"])
        self.assertEqual(r["replays"][0]["kind"], "single_episode")

    def test_different_evaluation_hashes_are_flagged(self):
        other = self.sample_cfg()
        other["eval"]["seed"] = 77
        make_run(self.runs, "other_protocol", other)
        make_run(self.runs, "same_protocol", self.sample_cfg())
        make_run(self.runs, "same_protocol2", self.sample_cfg(**{"ppo.ent_coef": 0.1}))
        mismatch = S.compare(["other_protocol", "same_protocol"])
        self.assertTrue(mismatch["eval_hash_mismatch"])
        self.assertFalse(S.compare(["same_protocol", "same_protocol2"])["eval_hash_mismatch"])
        self.assertTrue(S.compare([self.lib.bundled()[0]["id"], "other_protocol"])["eval_hash_mismatch"])
        self.assertFalse(S.compare([self.lib.bundled()[0]["id"], "same_protocol"])["eval_hash_mismatch"])

    def test_imported_experiments_can_be_compared(self):
        res = self.lib.import_package(self.export_bytes(self.example(3)["id"]))
        d = S.compare([res["id"], self.lib.bundled()[3]["id"]])
        self.assertEqual({r["source"] for r in d["runs"]}, {"imported", "bundled"})
        self.assertFalse(d["eval_hash_mismatch"])

    def test_existing_run_names_still_work(self):
        make_run(self.runs, "plain", self.sample_cfg())
        d = S.compare(["plain"])
        self.assertEqual(d["runs"][0]["name"], "plain")
        self.assertEqual(len(d["runs"][0]["history"]["rows"]), 2)
        local_cmp = S.compare(["local:plain"])["runs"][0]
        self.assertEqual(local_cmp["name"], "plain")
        self.assertEqual(local_cmp["source"], "local")
        self.assertEqual(local_cmp["label"], local_cmp["display_name"])
        self.assertEqual(local_cmp["label"], "Standard Score 2K Ent0.05")
        self.assertEqual(d["runs"][0]["summary"]["training_episodes"]["first_level_clear_timesteps"], None)


class Pages(unittest.TestCase):
    PAGES = ("overview.html", "experiments.html", "discovery.html", "library.html", "skills.html", "evaluation.html", "compare.html", "runs.html", "replay.html")
    # the sidebar: Workspace (Overview, Model Library, Skill Library), Development (Discovery, Training), Analysis (Runs, Evaluation, Compare, Replay)
    ORDER = ["Overview", "Model Library", "Skill Library", "Discovery", "Training", "Runs", "Evaluation", "Compare", "Replay"]
    GROUPS = ["Workspace", "Development", "Analysis"]

    def read(self, name):
        return open(os.path.join(STATIC, name), encoding="utf-8").read()

    def test_navigation_is_identical_on_every_page(self):
        for page in self.PAGES:
            nav = re.search(r"<nav>(.*?)</nav>", self.read(page), re.S).group(1)
            self.assertEqual(re.findall(r">([^<]+)</a>", nav), self.ORDER, page)
            self.assertEqual(re.findall(r'<div class="nav-group">([^<]+)</div>', nav), self.GROUPS, page)
            self.assertIn('href="/library.html"', nav)
            html = self.read(page)
            self.assertIn('<a class="brand" href="/"', html, page)               # the logo opens the standalone home page
            self.assertNotIn('expert-mode', html, page)                          # one interface: no Standard/Expert display modes
            self.assertIn('<script src="shell.js"></script>', html, page)
        for page, active in (("overview.html", "Overview"), ("experiments.html", "Training"), ("discovery.html", "Discovery"), ("compare.html", "Compare"), ("runs.html", "Runs"),
                             ("library.html", "Model Library"), ("skills.html", "Skill Library"), ("evaluation.html", "Evaluation"), ("replay.html", "Replay")):
            nav = re.search(r"<nav>(.*?)</nav>", self.read(page), re.S).group(1)
            self.assertEqual(re.findall(r'class="active"[^>]*>([^<]+)<', nav), [active], page)

    def test_bundled_examples_are_in_the_library_and_on_the_experiments_page(self):
        html = self.read("experiments.html")
        self.assertIn('id="examples"', html)                     # the Example experiments panel, after the queue
        self.assertLess(html.index("<h2>Queue"), html.index('id="examples"'))
        self.assertNotIn('id="replay-panel"', html)              # manual replays are recorded on the Replay page (Record replay tab)
        replay = self.read("replay.html")
        self.assertIn('data-tabs="rp"', replay)
        self.assertLess(replay.index('data-tabpane="viewer"'), replay.index('data-tabpane="record"'))
        for i in ("rp-run", "rp-checkpoint", "rp-suite", "rp-select", "rp-title", "rp-command", "rp-copy", "rp-record", "replay-jobs"):
            self.assertIn(f'id="{i}"', replay, i)
        self.assertIn('<script src="recorder.js"></script>', replay)
        self.assertIn('<script src="examples.js"></script>', html)
        ex = self.read("examples.js")
        self.assertIn('api("library/examples")', ex)             # one catalogue for the panel and the Library
        self.assertIn("loadSettingsFromLibrary(", ex)           # the shared loader (fills the form, never queues)
        for text in ("Load settings", "Watch replay", "View details", "ex.watch_url", "ex.details_url", "examples-toggle"):
            self.assertIn(text, ex)
        self.assertNotIn("queue", ex.replace("never starts or queues", "").replace("Nothing is queued", ""))
        self.assertIn('href="/library.html"', html)
        self.assertFalse(os.path.exists(os.path.join(STATIC, "index.html")))   # / is the standalone page (pacman_gym/web/index.html)
        js = self.read("library.js")
        for label in ("Bundled examples", "Load settings into the Lab", "Watch replay"):
            self.assertIn(label, js)
        self.assertNotIn('api("queue"', js)                      # loading settings never queues
        self.assertNotIn("api(`queue", js)

    def test_loading_settings_never_queues_in_the_lab_script(self):
        js = self.read("lab.js")
        body = js[js.index("async function loadSettingsFromLibrary"):js.index("function handleQuery")]
        self.assertNotIn("addToQueue", body)
        self.assertNotIn('api("queue"', body)

    def test_library_page_wiring(self):
        html, js = self.read("library.html"), self.read("library.js")
        for fid in ("f-env", "f-objective", "f-budget", "f-seed", "f-status", "f-artifact", "f-search", "import-file", "compare-selected"):
            self.assertIn(f'id="{fid}"', html)
        for text in ("Bundled examples", "Local models", "Imported", "Watch replay", "Download configuration", "Export model package",
                     "Record a new replay", "Evaluate a trained model", "Retrain with these settings", "Load settings into the Lab"):
            self.assertIn(text, js)

    def test_viewer_accepts_only_library_replay_urls(self):
        html = open(os.path.join(ROOT, "pacman_gym", "web", "viewer.mjs"), encoding="utf-8").read()
        self.assertIn("replay_url", html)
        self.assertIn("recordingUrl", html)
        resolver = open(os.path.join(ROOT, "pacman_gym", "web", "public", "replay_catalogue.mjs"), encoding="utf-8").read()
        self.assertIn("api\\/library\\/replay", resolver)

    def test_replay_page_and_standalone_page_share_one_viewer(self):
        web = lambda n: open(os.path.join(ROOT, "pacman_gym", "web", n), encoding="utf-8").read()
        lab, standalone = self.read("replay.html"), web("index.html")
        self.assertIn('src="/viewer.mjs"', lab)
        self.assertIn('src="viewer.mjs"', standalone)
        self.assertIn('href="/viewer.css"', lab)
        self.assertIn('href="viewer.css"', standalone)
        for page in (lab, standalone):
            self.assertIn('id="viewer-root"', page)
            self.assertNotIn("loadPacman", page)                      # no second copy of the viewer in either page
            self.assertNotIn("<canvas", page)
        self.assertIn('data-default-mode="replay"', lab)
        self.assertNotIn("data-default-mode", standalone)             # the standalone page opens on the SkillForge landing screen
        self.assertIn('href="/?mode=replay"', lab)                    # the standalone page is the site root, linked from the Replay page
        viewer_js = web("viewer.mjs")
        console_js = self.read("console.js")
        # SkillForge logos: the bold block-letter logo on the terminal's credits screen, the compact pixel logo on the landing page
        self.assertIn("███████║██║  ██╗██║███████╗███████╗██║     ╚██████╔╝██║  ██║╚██████╔╝███████╗", console_js)
        self.assertIn('id="landing-banner"', viewer_js)
        self.assertIn('viewBox="0 0 1002 125"', viewer_js)
        self.assertIn('id="landing-screen"', viewer_js)
        self.assertIn('id="enter-prompt"', viewer_js)
        self.assertIn(">ENTER<", viewer_js)
        self.assertIn("sessionStorage", viewer_js)
        self.assertNotIn('id="replay-file"', viewer_js)               # file upload control removed from the replay sidebar
        self.assertNotIn('id="mode-baseline"', viewer_js)             # pathfinding baseline removed from primary visitor nav

    def test_home_page_and_lab_link_each_other(self):
        standalone = open(os.path.join(ROOT, "pacman_gym", "web", "index.html"), encoding="utf-8").read()
        nav = open(os.path.join(ROOT, "pacman_gym", "web", "public", "nav.mjs"), encoding="utf-8").read()
        # the shared public navigation: the home page carries it statically (first paint) and public/nav.mjs renders the same links
        self.assertIn('id="to-workspace" class="sf-workspace-btn workspace-link" href="/experiments.html" hidden', standalone)
        self.assertIn('id="brand-splash" class="sf-brand sfv-logo" href="/"', standalone)
        self.assertIn('mountPublicNav(document.getElementById("public-nav"), { active: "replays" })', standalone)
        self.assertIn('ws.href = "/experiments.html"', nav)
        for key, href in (("replays", "/?mode=replay"), ("models", "/models.html"), ("discoveries", "/discoveries.html")):
            self.assertIn(f'href="{href}" data-nav-key="{key}"', standalone)
            self.assertIn(f'href: "{href}"', nav)
        for page in self.PAGES:
            html = self.read(page)
            self.assertIn('<a class="brand" href="/"', html, page)
            self.assertIn('<a href="/experiments.html"', html, page)
            self.assertNotIn("/viewer/", html, page)


class ServerRoutes(Base):
    """The API handlers, called directly (no sockets)."""

    def route(self, method, parts, query=None, body=None):
        h = S.Handler.__new__(S.Handler)
        h._body = lambda: body or {}
        h._raw_body = lambda limit: body
        return h._route(method, parts, query or {})

    def test_library_listing_and_detail(self):
        listing = self.route("GET", ["library"])
        self.assertEqual(len(listing["entries"]), 5)
        self.assertTrue(all("actions" in e for e in listing["entries"]))
        d = self.route("GET", ["library", "bundled:speedrun_1M_maskstationary_seed3"])
        self.assertEqual(d["replays"][0]["budget_options"][1]["key"], "checkpoint")
        self.assertEqual(d["environment_info"]["label"], "Pac-Man")
        ex = self.route("GET", ["library", "examples"])
        self.assertEqual(len(ex["examples"]), 5)

    def test_settings_route_and_errors(self):
        r = self.route("GET", ["library", "settings"], {"id": ["bundled:balanced_1M_maskstationary_seed1"], "budget": ["original"]})
        self.assertTrue(r["reproduces_settings"])
        with self.assertRaises(L.LibraryError):
            self.route("GET", ["library", "settings"], {"id": ["bundled:nope"]})
        with self.assertRaises(S.ApiError):
            self.route("GET", ["library", "nonsense", "x", "y"])

    def test_compare_route_accepts_library_ids_and_local_names(self):
        make_run(self.runs, "mine", self.sample_cfg())
        a = "bundled:score_1M_maskstationary_seed1"
        r = self.route("GET", ["compare"], {"runs": [f"{a},mine,local:mine"]})
        self.assertEqual([x["name"] for x in r["runs"]], [a, "mine", "mine"])
        with self.assertRaises(S.ApiError) as cm:
            self.route("GET", ["compare"], {"runs": ["bundled:nope"]})
        self.assertEqual(cm.exception.status, 404)

    def test_export_config_and_import_routes(self):
        raw = self.route("GET", ["library", "export"], {"id": ["bundled:score_1M_maskstationary_seed1"]})
        self.assertEqual(raw.content_type, "application/zip")
        data = raw.body.read()
        self.assertTrue(raw.filename.endswith(".skillforge.zip"))
        cfg = self.route("GET", ["library", "config"], {"id": ["bundled:score_1M_maskstationary_seed1"]})
        self.assertEqual(json.loads(cfg.body)["reward"]["objective"], "score")
        res = self.route("POST", ["library", "import"], body=data)
        self.assertTrue(res["id"].startswith("imported:"))
        self.assertTrue(os.path.isdir(os.path.join(self.runs, "_library", "imported")))
        replay = self.route("GET", ["library", "replay", res["id"].split(":")[1], "score_seed1_final_sto_fixed_ep25.json"])
        self.assertEqual(json.loads(replay.body)["format"], "skillforge-replay/1")


class DisplayNameTests(Base):
    def test_auto_display_names_for_standard_hybrid_continued_and_seed_collisions(self):
        std_a = {"id": "reference:a", "name": "a", "source": "reference", "objective": "profile_combined",
                 "training_budget": 1_000_000, "timesteps_done": 1_001_472, "ent_coef": 0.01, "seed": 1,
                 "classification": {"policy": "standard"}, "replays": [{}], "_detail": {}}
        std_b = {"id": "reference:b", "name": "b", "source": "reference", "objective": "profile_combined",
                 "training_budget": 1_000_000, "timesteps_done": 1_001_472, "ent_coef": 0.01, "seed": 2,
                 "classification": {"policy": "standard"}, "replays": [], "_detail": {}}
        std_5m = {"id": "reference:c", "name": "c", "source": "reference", "objective": "speedrun",
                  "training_budget": 5_000_000, "timesteps_done": 5_001_216, "ent_coef": 0.01, "seed": 1,
                  "classification": {"policy": "standard"}, "replays": [], "_detail": {}}
        hyb_pipe = {"id": "reference:p", "name": "p", "source": "reference", "objective": "profile_combined",
                    "training_budget": 50_000, "timesteps_done": 51_200, "ent_coef": 0.005, "seed": 1,
                    "hybrid": {"enabled": True}, "pipeline": {"bc_samples": 15_000},
                    "lineage": {"bc_samples": 15_000, "inherited_ppo_steps": 0, "cumulative_ppo_steps": 51_200},
                    "classification": {"policy": "hybrid"}, "replays": [{}], "_detail": {}}
        hyb_cont = {"id": "reference:k", "name": "k", "source": "reference", "objective": "profile_combined",
                    "training_budget": 100_000, "timesteps_done": 100_352, "ent_coef": 0.005, "seed": 1,
                    "hybrid": {"enabled": True},
                    "lineage": {"bc_samples": 15_000, "inherited_ppo_steps": 51_200, "cumulative_ppo_steps": 151_552},
                    "classification": {"policy": "hybrid"}, "replays": [],
                    "_detail": {"lineage": {"behaviour_cloning": {"total_samples": 15_000, "details": [{"teacher": "strict_joint_hybrid_bc(priority, aux=0.5)"}]}}}}
        entries = L.resolve_display_names([std_a, std_b, std_5m, hyb_pipe, hyb_cont])
        by_id = {e["id"]: e for e in entries}
        self.assertEqual(by_id["reference:a"]["display_name"], "Standard Combined 1Mil Ent0.01 S1")
        self.assertEqual(by_id["reference:b"]["display_name"], "Standard Combined 1Mil Ent0.01 S2")
        self.assertEqual(by_id["reference:c"]["display_name"], "Standard Speedrun 5Mil Ent0.01")
        self.assertEqual(by_id["reference:p"]["display_name"], "Hybrid Pipeline BC15K PPO50K Ent0.005")
        self.assertEqual(by_id["reference:k"]["display_name"], "Hybrid Joint BC15K PPO150K Ent0.005")
        self.assertEqual(by_id["reference:p"]["replays"][0]["owner_display_name"], "Hybrid Pipeline BC15K PPO50K Ent0.005")

    def test_custom_display_name_sidecar_preserves_id_and_hashes(self):
        cfg = self.sample_cfg(**{"reward.objective": "profile_combined", "train.total_timesteps": 1_000_000, "ppo.ent_coef": 0.01})
        make_run(self.runs, "my_run", cfg)
        before = self.lib.find("local:my_run")
        res = self.lib.set_custom_name("local:my_run", "Custom Pacman Agent")
        self.assertEqual(res["display_name"], "Custom Pacman Agent")
        self.assertEqual(res["custom_name"], "Custom Pacman Agent")
        after = self.lib.find("local:my_run")
        self.assertEqual(after["id"], "local:my_run")
        self.assertEqual(after["name"], "my_run")
        self.assertEqual(after["hashes"], before["hashes"])
        cleared = self.lib.set_custom_name("local:my_run", "")
        self.assertIsNone(cleared["custom_name"])
        self.assertEqual(cleared["display_name"], cleared["auto_display_name"])


if __name__ == "__main__":
    unittest.main()
