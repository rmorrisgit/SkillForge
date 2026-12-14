"""Clear command-line errors (skillforge/cli_util.py): bad arguments, bad --set values, missing run folders, missing or
damaged model files. Each must end in one readable message and a non-zero exit status, never a Python traceback.

Everything that needs a run folder uses a temporary one; the checkout's runs/ is never written."""
import argparse
import contextlib
import io
import json
import os
import shutil
import tempfile
import unittest

from skillforge import cli_util, config as config_mod


def run_cli(main, argv):
    """Run a command's main through cli_util.run; return (exit status, stderr). argparse errors exit via SystemExit."""
    err = io.StringIO()
    with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
        try:
            status = cli_util.run(main, "prog", argv)
        except SystemExit as e:
            status = e.code
    return status, err.getvalue()


class ArgumentTypes(unittest.TestCase):
    def test_positive_int(self):
        self.assertEqual(cli_util.positive_int("5"), 5)
        for bad in ("0", "-5", "abc", "1.5", ""):
            with self.assertRaises(argparse.ArgumentTypeError):
                cli_util.positive_int(bad)

    def test_nonneg_int(self):
        self.assertEqual(cli_util.nonneg_int("0"), 0)
        with self.assertRaises(argparse.ArgumentTypeError):
            cli_util.nonneg_int("-1")

    def test_positive_float(self):
        self.assertEqual(cli_util.positive_float("2.5"), 2.5)
        for bad in ("0", "-1", "nan", "inf", "x"):
            with self.assertRaises(argparse.ArgumentTypeError):
                cli_util.positive_float(bad)


class RunDir(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_missing_folder(self):
        with self.assertRaisesRegex(argparse.ArgumentTypeError, "run folder not found"):
            cli_util.run_dir(os.path.join(self.tmp, "nope"))

    def test_folder_without_config(self):
        with self.assertRaisesRegex(argparse.ArgumentTypeError, "no config.json"):
            cli_util.run_dir(self.tmp)

    def test_valid_folder(self):
        open(os.path.join(self.tmp, "config.json"), "w").close()
        self.assertEqual(cli_util.run_dir(self.tmp), os.path.normpath(self.tmp))


class SetTypes(unittest.TestCase):
    def test_word_for_number(self):
        with self.assertRaisesRegex(config_mod.ConfigError, "must be a number"):
            config_mod.apply_sets({"ppo": {"learning_rate": 0.00025}}, ["ppo.learning_rate=abc"])

    def test_number_for_bool(self):
        with self.assertRaisesRegex(config_mod.ConfigError, "true or false"):
            config_mod.apply_sets({"normalize": {"reward": True}}, ["normalize.reward=5"])

    def test_valid_overrides_unchanged(self):
        raw = config_mod.apply_sets({"ppo": {"learning_rate": 0.00025, "n_steps": 128}, "normalize": {"reward": True}},
                                    ["ppo.learning_rate=0.001", "ppo.n_steps=256", "normalize.reward=false"])
        self.assertEqual(raw, {"ppo": {"learning_rate": 0.001, "n_steps": 256}, "normalize": {"reward": False}})

    def test_int_for_float_allowed(self):
        raw = config_mod.apply_sets({"ppo": {"ent_coef": 0.01}}, ["ppo.ent_coef=0"])
        self.assertEqual(raw["ppo"]["ent_coef"], 0)


class Wrapper(unittest.TestCase):
    def test_expected_failures_become_one_line(self):
        def missing(argv):
            open(os.path.join(tempfile.gettempdir(), "skillforge_no_such_file.json"))
        def bad_json(argv):
            json.loads("{not json")
        def bad_config(argv):
            raise config_mod.ConfigError("ppo.n_steps must be >= 1")
        for main, text in ((missing, "file not found"), (bad_json, "damaged or not JSON"), (bad_config, "ppo.n_steps")):
            status, err = run_cli(main, [])
            self.assertEqual(status, 2)
            self.assertIn(f"prog: error: ", err)
            self.assertIn(text, err)
            self.assertNotIn("Traceback", err)

    def test_return_values(self):
        self.assertEqual(run_cli(lambda argv: 1, [])[0], 1)
        self.assertEqual(run_cli(lambda argv: {"a": 1}, [])[0], 0)       # evaluate.main returns its record

    def test_programming_errors_not_hidden(self):
        def bug(argv):
            raise TypeError("a bug")
        with self.assertRaises(TypeError):
            run_cli(bug, [])

    def test_debug_shows_traceback(self):
        def missing(argv):
            raise FileNotFoundError(2, "No such file", "x.json")
        os.environ["SKILLFORGE_DEBUG"] = "1"
        try:
            with self.assertRaises(FileNotFoundError):
                run_cli(missing, [])
        finally:
            del os.environ["SKILLFORGE_DEBUG"]


class Commands(unittest.TestCase):
    """The real command lines reject bad values before any work starts."""
    def test_train_arguments(self):
        from skillforge import train
        for argv, text in ((["--timesteps", "-5"], "at least 1"), (["--timesteps", "abc"], "whole number"),
                           (["--live-hz", "0"], "greater than 0"), (["--seed", "-1"], "0 or more")):
            status, err = run_cli(train.main, argv)
            self.assertEqual(status, 2, argv)
            self.assertIn(text, err)

    def test_evaluate_missing_run(self):
        from skillforge import evaluate
        status, err = run_cli(evaluate.main, [os.path.join(tempfile.gettempdir(), "skillforge_no_such_run")])
        self.assertEqual(status, 2)
        self.assertIn("run folder not found", err)

    def test_evaluate_damaged_model(self):
        from skillforge import evaluate
        tmp = tempfile.mkdtemp()
        try:
            with open(os.path.join(tmp, "config.json"), "w") as f:
                json.dump({}, f)
            with open(os.path.join(tmp, "model.zip"), "w") as f:
                f.write("not a zip")
            with self.assertRaisesRegex(evaluate.ModelLoadError, "damaged"):
                evaluate.load_model(tmp)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
