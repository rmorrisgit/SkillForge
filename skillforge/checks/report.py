"""Report area: runs are grouped by training configuration and budget, not pooled by name; independent seeds,
budget variants and repeats are told apart; the report on the archive equals the report on the local runs."""
import csv, json, os, shutil, tempfile

from skillforge import archive, report
from skillforge.checks import ROOT, check

SUITE_COLS = ["score", "first_level_fraction", "completion_rate", "deaths"]


def _fake_run(root, name, seed_dir, seed, budget, training_hash, rows, overrides=None):
    """A minimal run directory: config.json, meta.json and a per-suite eval_history.csv."""
    d = os.path.join(root, name, "standard", seed_dir)
    os.makedirs(d)
    cfg = {"name": name, "env": {"frame_skip": 4, "max_episode_steps": 10000, "noop_max": 0},
           "ppo": {"ent_coef": 0.05}, "policy": {"net_arch": [256, 256]},
           "normalize": {"obs_keys": [], "reward": True, "clip_obs": 10.0},
           "train": {"total_timesteps": budget, "n_envs": 8, "seeds": [1, 2, 3], "checkpoint_freq": 100000},
           "arm": "standard", "action_mode": "primitive", "seed": seed, "overrides": overrides or {}}
    json.dump(cfg, open(os.path.join(d, "config.json"), "w"))
    meta = {"eval_hash": "e" * 16}
    if training_hash:                                    # None: a run whose meta.json predates training hashes
        meta["training_hash"] = training_hash
    json.dump(meta, open(os.path.join(d, "meta.json"), "w"))
    cols = ["label", "timesteps"] + [f"{s}_{k}" for s in report.SUITES for k in SUITE_COLS]
    with open(os.path.join(d, "eval_history.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for label, steps, score in rows:
            w.writerow([label, steps] + [v for _ in report.SUITES for v in (score, 0.5, 0.0, 3.0)])


def synthetic(ctx):
    tmp = tempfile.mkdtemp(prefix="sf_report_")
    try:
        # "x": 2M runs (seeds 1, 2, plus a repeat of seed 1) and 1M runs of the same config (seeds 1, 2)
        for seed, score in ((1, 200), (2, 400)):
            _fake_run(tmp, "x", f"seed{seed}", seed, 2_000_000, "h2m", [("1000000", 1_000_000, score), ("final", 2_000_000, score + 100)])
            _fake_run(tmp, "x", f"seed{seed}_t1000000", seed, 1_000_000, "h1m", [("final", 1_000_000, score)],
                      overrides={"total_timesteps": 1_000_000})
        _fake_run(tmp, "x", "seed1_repeat", 1, 2_000_000, "h2m", [("final", 2_000_000, 9999)])
        groups, _ = report.collect(["x"], tmp)
        summary = [(g["budget"], g["seeds"], len(g["repeats"])) for g in groups]
        check("report: a 1M and a 2M run of one config are separate groups, not extra seeds",
              summary == [(1_000_000, [1, 2], 0), (2_000_000, [1, 2], 1)], str(summary))
        big = groups[1]["suites"]["sto_fixed"]
        check("report: a repeat (same training_hash and seed) counts once and does not change the mean",
              big["seeds"] == [1, 2] and big["vals"]["score"] == [300.0, 500.0], str(big["vals"]["score"]))
        text = report.report(["x"], tmp)
        check("report: budgets differ, budget variants share seeds that are not independent, repeat is named",
              "Budgets differ" in text and "differ only in training budget; seeds 1, 2 are the same training run" in text
              and "Repeat: x/standard/seed1_repeat" in text)
        at = report.report(["x"], tmp, at=1_000_000)
        check("report --at: every row at the same timestep is reported as matched",
              "every row is evaluated at the same timestep (matched)" in at)
        at2 = report.report(["x"], tmp, at=1_500_000)
        check("report --at: rows of runs that ended before --at are flagged",
              "(before --at)" in at2 and "trained for less than --at: x @ 1M" in at2)
        one = report.report(["x"], tmp, exclude={"x/standard/seed1_t1000000", "x/standard/seed2_t1000000"})
        check("report: a single budget is reported as matched", "Matched budget: every group trained for 2000000" in one)
        # runs without a recorded training hash: hashed from config.json, so different budgets never look alike
        _fake_run(tmp, "old", "seed1", 1, 2_000_000, None, [("final", 2_000_000, 100)])
        _fake_run(tmp, "old", "seed1_t100000", 1, 100_000, None, [("final", 100_000, 50)], overrides={"total_timesteps": 100_000})
        groups, _ = report.collect(["old"], tmp)
        check("report: runs without a recorded training hash at different budgets are separate groups, not repeats",
              [(g["budget"], g["seeds"], len(g["repeats"])) for g in groups] == [(100_000, [1], 0), (2_000_000, [1], 0)]
              and all(g["computed_hash"] for g in groups))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def real(ctx):
    arch = os.path.join(ROOT, "results", "runs")
    if not os.path.isdir(arch):
        print("SKIP  report on the archive (results/runs not present)")
        return
    groups, _ = report.collect(["ppo_h4_ent_coef_005"], arch)
    got = [(g["budget"], g["seeds"]) for g in groups]
    check("report on the archive: H4 is two groups (1M: seeds 1-3, 2M: seeds 1-3), not six seeds",
          got == [(1_000_000, [1, 2, 3]), (2_000_000, [1, 2, 3])], str(got))
    groups, _ = report.collect(["comparison_v1"], arch)
    got = [(g["budget"], g["seeds"], g["training_hash"]) for g in groups]
    check("report on the archive: B0 seed 1 (no recorded training hash) joins seeds 2 and 3 by its computed hash",
          got == [(2_000_000, [1, 2, 3], "21c3ce8fdd1c0c20")], str(got))
    names = sorted(n for n in os.listdir(arch) if n != "references" and os.path.isdir(os.path.join(arch, n)))
    local = os.path.join(ROOT, "runs")
    if not os.path.isdir(local):
        print("SKIP  report consistency with local runs (runs/ not present)")
        return
    for at in (None, 1_000_000):
        a = report.report(names, arch, at=at)
        b = report.report(names, local, at=at, exclude=archive.EXCLUDE)
        check(f"report on results/runs equals report on runs/ for all {len(names)} run names (at={at})", a == b)


def run(ctx):
    synthetic(ctx)
    real(ctx)
