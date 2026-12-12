"""Tests for "Automatically save replay after training": the form option, the follow-up replay job, the recorder's `auto`
selection and generated title/filename, and the queue's Watch replay link.

    .\\.venv\\Scripts\\python -W ignore -m unittest tests.test_auto_replay -v

Nothing here trains a model, loads a model or starts the real queues: the follow-up job is captured instead of run, and the
"training" that finishes is a one-line Python command."""
import json, os, shutil, sys, tempfile, time, unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from lab import server as S                       # noqa: E402
from skillforge import replay as R                # noqa: E402
from tests.test_library import make_run           # noqa: E402
from tests.test_replay_metadata import Base as MetaBase   # noqa: E402

STATIC = os.path.join(ROOT, "lab", "static")


def ep(cleared=0, ticks=None, dots=0, score=0):
    return {"levels_cleared": cleared, "level_clear_ticks": ticks or [], "dots_eaten_final_level": dots, "score": score}


class Selection(unittest.TestCase):
    def test_a_level_completing_episode_is_preferred(self):
        eps = [ep(0, dots=240, score=9000), ep(1, [4500], dots=2), ep(0, dots=243), ep(1, [4100], dots=0)]
        self.assertEqual(R.select(eps, "auto"), 3)                                # the fastest of the clearing episodes
        self.assertEqual(R.selection_label("auto", eps, 3), "auto:cleared")

    def test_ties_take_the_earliest_episode(self):
        self.assertEqual(R.select([ep(0), ep(1, [4000]), ep(1, [4000])], "auto"), 1)

    def test_without_a_clear_the_most_pellets_wins(self):
        eps = [ep(0, dots=100), ep(0, dots=221), ep(0, dots=221), ep(0, dots=5, score=99999)]
        self.assertEqual(R.select(eps, "auto"), 1)                                # most pellets, not highest score; earliest on ties
        self.assertEqual(R.selection_label("auto", eps, 1), "auto:max_pellets")

    def test_more_levels_count_as_more_pellets_when_nothing_cleared_cannot_happen_but_cleared_beats_all(self):
        self.assertEqual(R.select([ep(0, dots=243), ep(1, [9000])], "auto"), 1)

    def test_other_selections_are_unchanged(self):
        eps = [ep(0, dots=10, score=5), ep(1, [4000], dots=3, score=1)]
        self.assertEqual(R.select(eps, "index:0"), 0)
        self.assertEqual(R.select(eps, "cleared"), 1)
        self.assertEqual(R.select(eps, "max_score"), 0)
        self.assertEqual(R.selection_label("max_pellets", eps, 1), "max_pellets")
        with self.assertRaises(ValueError):
            R.select(eps, "best")


class TitlesAndFiles(MetaBase):
    def test_generated_title_names_the_run_and_the_result(self):
        r = self.make()
        t = R.auto_title(r)
        self.assertTrue(t.startswith("myrun | seed 3 | 1,001,472 steps (final model) | sto_fixed ep 0 | "), t)
        self.assertIn("highest pellet count, no level cleared", t)
        r["outcome"].update(levels_cleared=1, level_clear_ticks=[4129])
        self.assertTrue(R.auto_title(r).endswith("level cleared in 4129 ticks"))
        r["source"]["run"] = "other"
        self.assertNotEqual(R.auto_title(r), t)                                    # different runs never share a title

    def test_the_title_has_the_shape_the_viewer_selector_understands(self):
        parts = R.auto_title(self.make()).split(" | ")
        self.assertRegex(parts[1], r"^seed \d+$")
        self.assertRegex(parts[2], r"^[\d,]+ steps(?: \(.+\))?$")

    def test_file_names_and_index_titles_stay_unique(self):
        d = os.path.join(self.tmp, "rp")
        os.makedirs(d)
        p = os.path.join(d, "a.json")
        self.assertEqual(R.unique_path(p), p)
        open(p, "w").write("{}")
        open(os.path.join(d, "a_2.json"), "w").write("{}")
        self.assertEqual(R.unique_path(p), os.path.join(d, "a_3.json"))
        for f in ("x.json", "y.json", "z.json"):
            R.add_to_index(d, f, "same title")
        titles = [e["title"] for e in json.load(open(os.path.join(d, "index.json")))["replays"]]
        self.assertEqual(titles, ["same title", "same title (2)", "same title (3)"])

    def record_cli(self, replay, out_dir, extra=()):
        """Run `record --select auto --auto-title` with the recording itself replaced by a prepared replay."""
        with mock.patch.object(R, "record", return_value=replay) as rec, mock.patch.object(R, "REPLAY_DIR", out_dir), \
                mock.patch.object(R, "library_listing", return_value=["local:myrun"]):
            rc = R.main(["record", self.run, "--suite", "sto_fixed", "--select", "auto", "--auto-title", *extra])
        self.assertEqual(rc, 0)
        return rec

    def test_the_recorder_command_names_indexes_and_validates_the_replay(self):
        out_dir = os.path.join(self.tmp, "web_replays")
        r1 = self.make()
        rec = self.record_cli(r1, out_dir)
        self.assertEqual(rec.call_args.args[2], "auto")
        self.assertFalse(os.path.exists(os.path.join(out_dir, "index.json")))      # the bundled list is never touched by recording
        index = json.load(open(os.path.join(out_dir, R.LOCAL_INDEX)))["replays"]
        self.assertEqual(len(index), 1)
        self.assertEqual(index[0]["title"], R.auto_title(r1))
        self.assertEqual(index[0]["file"], "myrun_final_sto_fixed_0.json")
        written = json.load(open(os.path.join(out_dir, index[0]["file"])))
        self.assertEqual(written["title"], index[0]["title"])
        self.assertEqual(R.hard_problems(R.verify(written)), [])
        self.assertEqual(written["experiment"]["config"], self.cfg)                # complete configuration and provenance travel along
        self.assertEqual(written["experiment"]["provenance"]["git_commit"], "abc123")
        # recording the same run again never overwrites: new file name, new index title
        self.record_cli(self.make(), out_dir)
        index = json.load(open(os.path.join(out_dir, R.LOCAL_INDEX)))["replays"]
        self.assertEqual([e["file"] for e in index], ["myrun_final_sto_fixed_0.json", "myrun_final_sto_fixed_0_2.json"])
        self.assertEqual(index[1]["title"], index[0]["title"] + " (2)")

    def test_an_explicit_title_or_output_is_still_respected(self):
        out_dir = os.path.join(self.tmp, "web_replays")
        with mock.patch.object(R, "record", return_value=self.make()), mock.patch.object(R, "REPLAY_DIR", out_dir), \
                mock.patch.object(R, "library_listing", return_value=["x"]):
            R.main(["record", self.run, "--auto-title", "--title", "my own"])
        self.assertEqual(json.load(open(os.path.join(out_dir, R.LOCAL_INDEX)))["replays"][0]["title"], "my own")

    def test_a_replay_that_does_not_validate_is_removed_not_indexed(self):
        out_dir = os.path.join(self.tmp, "web_replays")
        bad = self.make()
        bad["experiment"]["config"]["ppo"]["gamma"] = 0.5
        with mock.patch.object(R, "record", return_value=bad), mock.patch.object(R, "REPLAY_DIR", out_dir):
            rc = R.main(["record", self.run, "--select", "auto", "--auto-title"])
        self.assertEqual(rc, 1)
        self.assertFalse(os.path.exists(os.path.join(out_dir, "index.json")))
        self.assertFalse(os.path.exists(os.path.join(out_dir, R.LOCAL_INDEX)))
        self.assertEqual([f for f in os.listdir(out_dir)], [])


class Scheduling(unittest.TestCase):
    """The training queue schedules the replay; the replay queue runs it; neither can change the other's result."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="sf_autorp_test_")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.runs = os.path.join(self.tmp, "runs")
        os.makedirs(self.runs)
        from skillforge import config as C
        self.cfg = C.load_config(None, [])
        self.added = []

        class FakeReplay:
            jobs = []

            def __init__(s, outer):
                s.outer = outer

            def add(s, job):
                s.outer.added.append(job)
                return job

            def find(s, jid):
                return next((j for j in s.outer.added if j.id == jid), None)

        self.fake = FakeReplay(self)
        for target, value in ((S, {"RUNS_DIR": self.runs, "REPLAY": self.fake, "LOG_DIR": os.path.join(self.tmp, "logs")}),):
            for name, v in value.items():
                p = mock.patch.object(target, name, v)
                p.start()
                self.addCleanup(p.stop)

    def finished_train_job(self, name="run_a", status="done", exit_code=0, info=None, model=True):
        make_run(self.runs, name, self.cfg, model=model, history=False)
        job = S.Job("train", name, ["-c", "pass"], "cmd", info=info if info is not None else {"auto_replay": True})
        job.status, job.exit_code = status, exit_code
        return job

    def test_a_successful_run_gets_exactly_one_replay_job_for_its_final_model(self):
        job = self.finished_train_job()
        S.schedule_auto_replay(job)
        self.assertEqual(len(self.added), 1)
        rj = self.added[0]
        self.assertEqual(rj.kind, "replay")
        self.assertEqual(rj.args, ["-m", "skillforge.replay", "record", os.path.join("runs", "run_a"), "--suite", "sto_fixed",
                                   "--select", "auto", "--auto-title"])
        self.assertNotIn("--checkpoint", rj.args)                                  # the final model only, never every checkpoint
        self.assertEqual((rj.info["auto"], rj.info["train_job"], rj.info["select"]), (True, job.id, "auto"))
        self.assertEqual(job.info["replay_job"], rj.id)
        self.assertEqual(job.status, "done")

    def test_it_is_on_by_default_and_off_when_unticked(self):
        S.schedule_auto_replay(self.finished_train_job("r1", info={}))             # an older queue entry without the field
        self.assertEqual(len(self.added), 1)
        S.schedule_auto_replay(self.finished_train_job("r2", info={"auto_replay": False}))
        self.assertEqual(len(self.added), 1)

    def test_only_successful_training_is_recorded(self):
        for status, code in (("failed", 1), ("stopped", None), ("running", None), ("queued", None)):
            S.schedule_auto_replay(self.finished_train_job(f"r_{status}", status=status, exit_code=code))
        S.schedule_auto_replay(self.finished_train_job("r_code", status="done", exit_code=3))
        self.assertEqual(self.added, [])

    def test_a_missing_model_is_reported_and_training_stays_done(self):
        job = self.finished_train_job(model=False)
        S.schedule_auto_replay(job)
        self.assertEqual(self.added, [])
        self.assertIn("model.zip", job.info["replay_error"])
        self.assertEqual(job.status, "done")
        self.assertEqual(S.replay_of(job)["status"], "not_started")

    def test_a_failure_while_scheduling_never_touches_the_training_result(self):
        job = self.finished_train_job()
        with mock.patch.object(self.fake, "add", side_effect=RuntimeError("queue broken")):
            S.schedule_auto_replay(job)                                            # must not raise
        self.assertEqual(job.status, "done")
        self.assertIn("queue broken", job.info["replay_error"])

    def test_suite_choice_prefers_the_labs_usual_suite_then_the_most_games(self):
        make_run(self.runs, "s1", self.cfg)
        self.assertEqual(S.auto_replay_suite("s1"), "sto_fixed")
        cfg = json.loads(json.dumps(self.cfg))
        cfg["eval"]["suites"] = [{"name": "a", "deterministic": True, "noop_max": 0, "episodes": 3},
                                 {"name": "b", "deterministic": True, "noop_max": 0, "episodes": 9}]
        make_run(self.runs, "s2", cfg)
        self.assertEqual(S.auto_replay_suite("s2"), "b")
        cfg["eval"]["suites"] = [cfg["eval"]["suites"][0], {"name": "det_noop30", "deterministic": True, "noop_max": 30, "episodes": 1}]
        make_run(self.runs, "s3", cfg)
        self.assertEqual(S.auto_replay_suite("s3"), "det_noop30")

    def test_the_queue_reports_the_replay_beside_the_training_job(self):
        job = self.finished_train_job()
        S.schedule_auto_replay(job)
        rj = self.added[0]
        self.assertEqual(S.replay_of(job), {"status": "queued", "file": None, "error": None, "job": rj.id})
        rj.status, rj.info["replay_file"] = "done", "run_a_final_sto_fixed_3.json"
        self.assertEqual(S.replay_of(job)["file"], "run_a_final_sto_fixed_3.json")
        rj.status, rj.info["replay_file"], rj.exit_code = "failed", None, 1
        failed = S.replay_of(job)
        self.assertEqual((failed["status"], failed["file"]), ("failed", None))
        self.assertIn("exited with code 1", failed["error"])
        self.assertEqual(job.status, "done")                                       # a failed recording does not fail the training
        self.added.clear()
        self.assertEqual(S.replay_of(job)["status"], "dismissed")
        self.assertIsNone(S.replay_of(S.Job("train", "x", [], "c", info={"auto_replay": False})))

    def test_the_training_worker_schedules_after_a_real_subprocess_finishes(self):
        make_run(self.runs, "w_ok", self.cfg, history=False)
        make_run(self.runs, "w_bad", self.cfg, history=False)
        worker = S.Worker("train", after_finish=S.schedule_auto_replay)
        ok = S.Job("train", "w_ok", ["-c", "print('trained')"], "cmd", info={"auto_replay": True})
        bad = S.Job("train", "w_bad", ["-c", "import sys; sys.exit(1)"], "cmd", info={"auto_replay": True})
        worker.add(ok)
        worker.add(bad)
        for _ in range(100):
            if ok.status in ("done", "failed") and bad.status in ("done", "failed") and ok.info.get("replay_job"):
                break
            time.sleep(0.2)
        self.assertEqual((ok.status, bad.status), ("done", "failed"))
        self.assertEqual([j.name for j in self.added], ["w_ok"])                   # only the success is recorded
        self.assertEqual(ok.info["replay_job"], self.added[0].id)

    def test_an_exception_in_the_follow_up_cannot_change_a_finished_run(self):
        calls = []

        def explode(job):
            calls.append(job.status)
            raise RuntimeError("boom")

        worker = S.Worker("train", after_finish=explode)
        job = S.Job("train", "w_x", ["-c", "pass"], "cmd")
        worker.add(job)
        for _ in range(100):
            if calls:
                break
            time.sleep(0.2)
        time.sleep(0.3)
        self.assertEqual(calls, ["done"])
        self.assertEqual((job.status, job.exit_code, job.error), ("done", 0, None))

    def test_a_failing_recording_is_a_failed_replay_job_next_to_a_done_training_job(self):
        worker = S.Worker("replay")
        rj = S.Job("replay", "run_a", ["-c", "import sys; sys.exit(2)"], "cmd", info={"auto": True})
        worker.add(rj)
        job = self.finished_train_job()
        job.info["replay_job"] = rj.id
        with mock.patch.object(S, "REPLAY", worker):
            for _ in range(100):
                if rj.status in ("done", "failed"):
                    break
                time.sleep(0.2)
            self.assertEqual(rj.status, "failed")
            self.assertEqual(S.replay_of(job)["status"], "failed")
        self.assertEqual(job.status, "done")


class FormOption(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="sf_autorp_form_")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        p = mock.patch.object(S, "RUNS_DIR", self.tmp)
        p.start()
        self.addCleanup(p.stop)
        self.spec = {"objective": "score", "timesteps": "1000", "seed": "1", "name": "t_auto"}

    def test_the_option_does_not_change_the_training_command(self):
        on = S.build_run(dict(self.spec, auto_replay=True))
        off = S.build_run(dict(self.spec, auto_replay=False))
        default = S.build_run(self.spec)
        self.assertTrue(on["ok"] and off["ok"])
        self.assertEqual((on["auto_replay"], off["auto_replay"], default["auto_replay"]), (True, False, True))
        self.assertEqual(on["args"], off["args"])
        self.assertEqual(on["args"], default["args"])
        self.assertEqual(on["training_hash"], off["training_hash"])
        self.assertNotIn("replay", on["command"])

    def test_the_choice_travels_with_the_queued_job(self):
        class FakeTrain:
            jobs = []

            def add(self, job):
                self.jobs.append(job)
                return job
        fake = FakeTrain()
        with mock.patch.object(S, "TRAIN", fake):
            S.add_train(dict(self.spec, auto_replay=False))
            S.add_train(dict(self.spec, name="t_auto2"))
        self.assertEqual([j.info["auto_replay"] for j in fake.jobs], [False, True])

    def test_checkpoints_are_never_scheduled_by_the_option(self):
        src = open(S.__file__, encoding="utf-8").read()
        body = src[src.index("def schedule_auto_replay"):src.index("TRAIN = Worker(")]
        self.assertNotIn("--checkpoint", body)
        self.assertEqual(body.count("REPLAY.add("), 1)


class Page(unittest.TestCase):
    def read(self, name):
        with open(os.path.join(STATIC, name), encoding="utf-8") as f:
            return f.read()

    def test_the_checkbox_is_on_by_default(self):
        html = self.read("experiments.html")
        # a toggle switch (class="switch" role="switch") is still a checkbox, ticked by default
        self.assertRegex(html, r'<input type="checkbox"[^>]*\bid="auto-replay"[^>]*\schecked>\s*Automatically save replay after training')

    def test_the_form_sends_the_choice_and_the_queue_links_to_the_replay(self):
        js = self.read("lab.js")
        self.assertIn('auto_replay: $("auto-replay").checked', js)
        self.assertIn("Watch replay", js)
        self.assertIn("/replay.html?replay=${encodeURIComponent(job.replay.file)}", js)
        self.assertIn("job.replay?.file", js)
        self.assertIn("the automatic replay was not saved", js)                    # a failed recording is explained, not hidden
        self.assertIn("Training finished successfully", js)


if __name__ == "__main__":
    unittest.main()
