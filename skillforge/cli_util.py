"""Shared command-line helpers: argument checks and clear error messages instead of Python tracebacks.

Argument types (used as argparse `type=`): a bad value stops the command before any work starts, with argparse's
usage line and one sentence saying what was wrong, e.g.

    python -m skillforge.train: error: argument --timesteps: must be a whole number of at least 1, got -5

`run(main, prog)` wraps a command's main(): the failures a user can cause (a missing or unreadable file, a bad
config value, a damaged model file, Ctrl+C) print one `<prog>: error: ...` line and exit with status 2 (1 for
Ctrl+C) instead of a traceback. Programming errors are not caught. Set SKILLFORGE_DEBUG=1 to see the full
traceback for the caught failures too.
"""
import argparse
import json
import os
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _int(text):
    try:
        return int(text)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError(f"must be a whole number, got {text!r}") from None


def _float(text):
    try:
        value = float(text)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError(f"must be a number, got {text!r}") from None
    if value != value or value in (float("inf"), float("-inf")):
        raise argparse.ArgumentTypeError(f"must be a finite number, got {text!r}")
    return value


def positive_int(text):
    """An int >= 1 (step budgets, episode and game counts, thread counts, checkpoint timesteps)."""
    value = _int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be a whole number of at least 1, got {value}")
    return value


def nonneg_int(text):
    """An int >= 0 (seeds, no-op limits)."""
    value = _int(text)
    if value < 0:
        raise argparse.ArgumentTypeError(f"must be a whole number of 0 or more, got {value}")
    return value


def positive_float(text):
    """A finite float > 0 (rates such as --live-hz)."""
    value = _float(text)
    if value <= 0:
        raise argparse.ArgumentTypeError(f"must be greater than 0, got {text}")
    return value


def _available_runs(limit=5):
    runs_dir = os.path.join(ROOT, "runs")
    try:
        names = sorted(n for n in os.listdir(runs_dir)
                       if not n.startswith(("_", ".")) and os.path.isfile(os.path.join(runs_dir, n, "config.json")))
    except OSError:
        return []
    return names[:limit] + ([f"and {len(names) - limit} more in runs/"] if len(names) > limit else [])


def run_dir(text):
    """A training run folder: it must exist and hold the config.json that skillforge.train writes."""
    path = os.path.normpath(text)
    if not os.path.isdir(path):
        alt = os.path.join(ROOT, "runs", text)
        if not os.path.isabs(text) and os.path.isdir(alt):
            path = alt                                  # accept a bare run name as well as runs/<name>
        else:
            runs = _available_runs()
            hint = f" Runs on this machine: {', '.join(runs)}." if runs else " There are no runs yet: train one with python -m skillforge.train."
            raise argparse.ArgumentTypeError(f"run folder not found: {text}.{hint}")
    if not os.path.isfile(os.path.join(path, "config.json")):
        raise argparse.ArgumentTypeError(f"{text} is not a training run folder (it has no config.json)")
    return path


def _message(exc):
    if isinstance(exc, FileNotFoundError):
        return f"file not found: {exc.filename}" if exc.filename else str(exc)
    if isinstance(exc, PermissionError):
        return f"permission denied: {exc.filename or exc}"
    if isinstance(exc, IsADirectoryError):
        return f"expected a file but found a folder: {exc.filename or exc}"
    if isinstance(exc, json.JSONDecodeError):
        return f"a JSON file is damaged or not JSON ({exc.msg} at line {exc.lineno})"
    if isinstance(exc, zipfile.BadZipFile):
        return f"a model file is damaged or not a model zip ({exc})"
    return str(exc) or type(exc).__name__


def run(main, prog, argv=None):
    """Call main(argv) and turn user-caused failures into one clear line. Returns the exit status."""
    from skillforge.config import ConfigError
    from skillforge.evaluate import ManifestMismatch             # a run whose skills no longer match the ones it trained with
    expected = (ConfigError, ManifestMismatch, OSError, json.JSONDecodeError, zipfile.BadZipFile)
    try:
        result = main(argv)
    except KeyboardInterrupt:
        print(f"\n{prog}: stopped", file=sys.stderr)
        return 1
    except expected as exc:
        if os.environ.get("SKILLFORGE_DEBUG"):
            raise
        print(f"{prog}: error: {_message(exc)}", file=sys.stderr)
        print("(set SKILLFORGE_DEBUG=1 to see the full Python traceback)", file=sys.stderr)
        return 2
    return result if isinstance(result, int) else 0
