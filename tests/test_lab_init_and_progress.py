"""Training page model initialization and Runs page cumulative PPO progress for warm-started runs.

- A configuration with train.init_model shows "Initialize from existing weights" with its source, and says whether the weights are
  behaviour-cloned or existing PPO weights when the artifact's own metadata verifies it. Load settings keeps the original run's
  initialization weights; it never substitutes the loaded model's final weights. Runs without train.init_model still train from scratch.
- Cumulative PPO steps = verified inherited PPO steps + this run's recorded PPO steps, for finished and unfinished runs; unfinished runs
  are marked provisional. BC samples stay separate; unverifiable lineage stays unknown.

    .\\.venv\\Scripts\\python -W ignore -m unittest tests.test_lab_init_and_progress -v

Synthetic runs in temporary folders; no training, no model loading."""
import json, os, shutil, sys, tempfile, unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from lab import server as S                       # noqa: E402
from skillforge import config as C                # noqa: E402
from tests.test_library import make_run           # noqa: E402


def cfg_with(init_model=None):
    sets = ['reward.objective="speedrun"']
    if init_model:
        sets.append(f"train.init_model={json.dumps(init_model)}")
    return C.load_config(None, sets)


def make_bc(folder, pairs=15000):
    """A behaviour-cloning artifact as diagnostics/strict_v2_collect_and_train.py writes it: meta.json + model.zip, no PPO steps."""
    os.makedirs(folder)
    json.dump({"experiment_type": "planner_behaviour_cloning",
               "behaviour_cloning": {"data_meta": {"pairs": pairs, "validation_pairs": 100}, "epochs": 3, "best_epoch": 2}},
              open(os.path.join(folder, "meta.json"), "w"))
    open(os.path.join(folder, "model.zip"), "wb").write(b"PK\x03\x04bc-weights")
    return os.path.join(folder, "model.zip")


def write_progress(run_dir, *steps):
    with open(os.path.join(run_dir, "progress.csv"), "w", newline="") as f:
        f.write("time/total_timesteps,time/fps,time/time_elapsed\n" + "".join(f"{s},100,{i}\n" for i, s in enumerate(steps)))


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="sf_init_prog_")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.runs = os.path.join(self.tmp, "runs")
        os.makedirs(self.runs)
        p = mock.patch.object(S, "RUNS_DIR", self.runs)
        p.start()
        self.addCleanup(p.stop)
        S._INIT_CACHE.clear()
        self.parent = make_run(self.runs, "parent", cfg_with())                 # standard PPO from scratch, 2048 steps (train_summary.json)
        self.parent_model = os.path.join(self.parent, "model.zip")
        self.bc_model = make_bc(os.path.join(self.tmp, "bc"))


class ModelInitialization(Base):
    def test_a_run_without_init_model_trains_from_scratch(self):
        fs = S.form_settings("local:parent")
        self.assertIsNone(fs["plan"]["init_model"])
        self.assertTrue(any("from scratch" in n for n in fs["notes"]), fs["notes"])

    def test_existing_ppo_weights_are_named_and_the_original_init_model_is_kept(self):
        child = make_run(self.runs, "child", cfg_with(self.parent_model))
        fs = S.form_settings("local:child")
        init = fs["plan"]["init_model"]
        self.assertEqual((init["kind"], init["verified"], init["ppo_steps"]), ("ppo", True, 2048))
        self.assertTrue(init["source_run"].endswith("runs/parent"), init)
        # the original run's initialization weights, never the loaded model's own final weights
        self.assertEqual(fs["plan"]["resolved"]["train"]["init_model"], self.parent_model)
        self.assertNotEqual(os.path.normcase(fs["plan"]["resolved"]["train"]["init_model"]), os.path.normcase(os.path.join(child, "model.zip")))
        self.assertIn("train.init_model=", fs["spec"]["extra_sets"])
        self.assertEqual(fs["plan"]["training_hash"], json.load(open(os.path.join(child, "meta.json")))["training_hash"])
        joined = " ".join(fs["notes"])
        self.assertIn("initialized from the original run's initialization weights", joined)
        self.assertIn("existing PPO weights", joined)
        self.assertNotIn("from scratch", joined)

    def test_behaviour_cloned_weights_are_distinguished_and_their_samples_are_not_ppo_steps(self):
        make_run(self.runs, "from_bc", cfg_with(self.bc_model))
        init = S.form_settings("local:from_bc")["plan"]["init_model"]
        self.assertEqual((init["kind"], init["verified"], init["bc_samples"], init["ppo_steps"]), ("behaviour_cloning", True, 15000, 0))
        self.assertIn("behaviour-cloned", init["label"])

    def test_unverifiable_weights_are_not_classified(self):
        loose = os.path.join(self.tmp, "loose")
        os.makedirs(loose)
        open(os.path.join(loose, "model.zip"), "wb").write(b"PK\x03\x04no-metadata")
        info = S.init_model_info(os.path.join(loose, "model.zip"))
        self.assertEqual((info["exists"], info["verified"], info["kind"]), (True, False, None))
        missing = S.init_model_info(os.path.join(self.tmp, "nowhere", "model.zip"))
        self.assertEqual((missing["exists"], missing["verified"], missing["kind"]), (False, False, None))
        self.assertIsNone(S.init_model_info(None))


class CumulativeProgress(Base):
    def lin(self, name):
        return S.run_info(name)["lineage"]

    def test_an_unfinished_warm_started_run_shows_provisional_cumulative_steps(self):
        child = make_run(self.runs, "child", cfg_with(self.parent_model), summary=False, model=False, history=False)
        self.assertEqual(self.lin("child")["cumulative_ppo_steps"], None)                 # nothing recorded yet: unknown, not 0
        write_progress(child, 2048, 4096)
        info = S.run_info("child")
        lin = info["lineage"]
        self.assertEqual(info["status"], "incomplete")
        self.assertEqual((lin["status"], lin["inherited_ppo_steps"], lin["current_ppo_steps"], lin["cumulative_ppo_steps"]), ("complete", 2048, 4096, 6144))
        self.assertTrue(lin["provisional"])
        self.assertTrue(S.training_detail("child")["lineage"]["provisional"])

    def test_the_further_of_progress_and_evaluation_history_is_the_recorded_count(self):
        child = make_run(self.runs, "child", cfg_with(self.parent_model), summary=False, model=False, history=True)   # eval history ends at 2048
        write_progress(child, 1024)
        self.assertEqual(S.run_info("child")["timesteps_done"], 2048)
        write_progress(child, 1024, 3072)
        self.assertEqual(S.run_info("child")["timesteps_done"], 3072)

    def test_a_finished_run_shows_its_final_cumulative_steps(self):
        make_run(self.runs, "child", cfg_with(self.parent_model))
        lin = self.lin("child")
        self.assertEqual((lin["inherited_ppo_steps"], lin["current_ppo_steps"], lin["cumulative_ppo_steps"]), (2048, 2048, 4096))
        self.assertFalse(lin["provisional"])
        self.assertFalse(self.lin("parent")["provisional"])

    def test_behaviour_cloning_samples_stay_separate(self):
        child = make_run(self.runs, "from_bc", cfg_with(self.bc_model), summary=False, model=False, history=False)
        write_progress(child, 512)
        lin = self.lin("from_bc")
        self.assertEqual((lin["inherited_ppo_steps"], lin["cumulative_ppo_steps"], lin["bc_samples"]), (0, 512, 15000))

    def test_unknown_lineage_stays_unknown(self):
        gone = os.path.join(self.tmp, "gone", "model.zip")
        child = make_run(self.runs, "orphan", cfg_with(gone), summary=False, model=False, history=False)
        write_progress(child, 4096)
        lin = self.lin("orphan")
        self.assertNotEqual(lin["status"], "complete")
        self.assertIsNone(lin["inherited_ppo_steps"])
        self.assertIsNone(lin["cumulative_ppo_steps"])
        self.assertEqual(lin["current_ppo_steps"], 4096)


if __name__ == "__main__":
    unittest.main()
