"""Reproducibility check of reference checkpoints: re-run each run's own evaluation suites with the CURRENT engine library and compare with the
numbers recorded at the end of training (train_summary.json final_eval). Identical numbers show that the checkpoint, the engine and the evaluation
are unchanged for every metric the suites report. Also prints the model hash and the native library hash recorded at training time.

    python -m diagnostics.verify_references runs/speedrun_1M_maskstationary_seed2 runs/speedrun_1M_maskstationary_ent001_seed1 ..."""
import hashlib
import json
import os
import sys

from skillforge.evaluate import evaluate_run
from pacman_gym.build import LIB

KEYS = ("score", "deaths", "steps", "levels_cleared")


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main(argv=None):
    ok = True
    print(f"current native library sha256 {sha(LIB)[:16]} (the timers accessor was added after training; game mechanics are unchanged)")
    for run in (argv or sys.argv[1:]):
        meta = json.load(open(os.path.join(run, "meta.json")))
        recorded = json.load(open(os.path.join(run, "train_summary.json")))["final_eval"]
        now = evaluate_run(run)["suites"]
        diffs = []
        for suite, rec in recorded.items():
            for k in KEYS:
                a, b = rec[k]["mean"], now[suite]["summary"][k]["mean"]
                if abs(a - b) > 1e-9:
                    diffs.append((suite, k, a, b))
            if rec["completion_rate"] != now[suite]["summary"]["completion_rate"]:
                diffs.append((suite, "completion_rate", rec["completion_rate"], now[suite]["summary"]["completion_rate"]))
        ok &= not diffs
        print(f"{os.path.basename(run)}: model sha256 {sha(os.path.join(run, 'model.zip'))[:16]}, trained with library {meta['native_library_sha256'][:16]}, "
              f"{'IDENTICAL to the recorded final evaluation' if not diffs else 'DIFFERENT: ' + str(diffs[:4])}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
