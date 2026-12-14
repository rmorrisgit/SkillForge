"""Hybrid BC->PPO pipeline runs (skillforge/hybrid_pipeline.py) are discoverable where every other run is: the Runs page, the Model
Library and the public Models page (which reads the Library). The pipeline keeps its layout (runs/<name>/{pipeline_config.json, demos/,
bc/, ppo/}); its PPO stage is found in place, nothing is moved or copied, and every other run resolves exactly as before.

    .\\.venv\\Scripts\\python -W ignore -m unittest tests.test_pipeline_discovery -v

Synthetic runs in a temporary folder; no training."""
import json, os, shutil, sys, tempfile, unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from lab import library as L                      # noqa: E402
from lab import server as S                       # noqa: E402
from skillforge import config as C                # noqa: E402
from tests.test_library import make_run           # noqa: E402


def tree(path):
    return sorted(os.path.relpath(os.path.join(d, f), path) for d, _, fs in os.walk(path) for f in fs)


class PipelineDiscovery(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="sf_pipe_disc_")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.runs = os.path.join(self.tmp, "runs")
        os.makedirs(self.runs)
        p = mock.patch.object(S, "RUNS_DIR", self.runs)
        p.start()
        self.addCleanup(p.stop)
        cfg = C.load_config(None, ['reward.objective="speedrun"'])
        make_run(self.runs, "plain", cfg)
        pipe = os.path.join(self.runs, "pipe")
        os.makedirs(pipe)
        json.dump({"pipeline": {"objective": "speedrun"}}, open(os.path.join(pipe, "pipeline_config.json"), "w"))
        os.makedirs(os.path.join(pipe, "bc"))
        json.dump({"experiment_type": "planner_behaviour_cloning"}, open(os.path.join(pipe, "bc", "meta.json"), "w"))
        make_run(pipe, "ppo", cfg)                                   # the pipeline's PPO stage: a standard training run
        os.makedirs(os.path.join(self.runs, "notarun", "ppo"))          # a folder with ppo/ but no pipeline record stays invisible
        json.dump(cfg, open(os.path.join(self.runs, "notarun", "ppo", "config.json"), "w"))
        self.before = tree(self.runs)

    def test_the_resolver_finds_the_ppo_stage_and_leaves_other_runs_alone(self):
        self.assertEqual(L.run_folder(self.runs, "pipe"), os.path.join(self.runs, "pipe", "ppo"))
        self.assertEqual(L.run_folder(self.runs, "plain"), os.path.join(self.runs, "plain"))
        self.assertEqual(L.run_folder(self.runs, "notarun"), os.path.join(self.runs, "notarun"))
        self.assertEqual(S.run_arg("plain"), os.path.join("runs", "plain"))                  # job commands unchanged for every other run
        self.assertEqual(S.run_arg("pipe"), os.path.join("runs", "pipe", "ppo"))

    def test_runs_page_lists_and_details_the_pipeline_run(self):
        self.assertEqual(S.run_names(), ["pipe", "plain"])
        info = S.run_info("pipe")
        self.assertEqual((info["status"], info["has_model"], info["has_config"], info["timesteps_done"]), ("finished", True, True, 2048))
        detail = S.training_detail("pipe")
        self.assertEqual(len(detail["history"]["rows"]), 2)

    def test_model_library_and_public_models_page_list_it(self):
        lib = L.Library(runs_dir=self.runs)
        names = {e["name"]: e for e in lib.entries() if e["source"] == "local"}
        self.assertEqual(set(names), {"pipe", "plain"})
        e = names["pipe"]
        self.assertTrue(e["folder"].replace("\\", "/").endswith("pipe/ppo"))
        self.assertTrue(e["artifacts"]["model"])
        self.assertEqual(e["config_status"]["verification"], "match")
        self.assertTrue(lib.get("local:pipe")["history"]["rows"])
        self.assertTrue(lib.model_actions(lib.find("local:pipe"))["evaluate"]["ok"])

    def test_nothing_is_moved_or_copied(self):
        S.run_names(); S.run_info("pipe"); S.training_detail("pipe")
        L.Library(runs_dir=self.runs).entries()
        self.assertEqual(tree(self.runs), self.before)


if __name__ == "__main__":
    unittest.main()
