"""Aggregate training runs into a markdown table (reads runs only).

    python -m skillforge.report ppo_x_features_v2_3m ppo_s2_features_v2 [--runs-dir runs] [--arm standard]
        [--at 1000000] [--exclude NAME/ARM/SEEDDIR ...] [--out report.md]

Runs are grouped by run name and training configuration (meta.json training_hash, which includes the training
budget), never by name alone. One row per (group, suite): over the group's independent seeds, the mean of the last
evaluation at or before --at (default: each seed's final evaluation) for score, first-level pellet fraction,
first-level completion rate and deaths, plus the seed range of the pellet fraction.

Notes below the table say which comparisons are matched:
  - budgets: whether all groups have the same training budget; if not, rows compare across budgets unless --at
    puts every row at the same evaluation timestep (rows evaluated earlier than --at are flagged)
  - budget variants: groups whose training settings differ only in the budget (for example a 1M and a 2M run of
    the same config); seeds shared between them are the same training run cut at different lengths, not
    independent seeds
  - same configuration under different names (identical training_hash, or identical settings and budget with a
    hash that differs only in bookkeeping), e.g. comparison_v2 seed 1 and x_features_v2_3m; shared seeds are not
    independent
  - repeats: a second run directory with the same training_hash and seed counts once
  - different evaluation protocols (eval_hash)

Evaluations come from eval_history.csv (in training) or evals_posthoc/history.csv, so it works on runs/ and on the
archive (--runs-dir results/runs). Histories written before the pellet metrics show n/a for the pellet fraction;
their per-episode pellet counts are in the archived evals/episodes.csv.gz."""
import argparse, csv, glob, json, os, statistics, sys

SUITES = ["det_fixed", "sto_fixed", "det_noop30"]
METRICS = ("score", "first_level_fraction", "completion_rate", "deaths")
OPTIONAL_ENV = {"policy_obs": "raw_v1", "life_penalty": 0.0}          # as skillforge.config.OPTIONAL
NOT_TRAINING = {"total_timesteps", "seeds", "checkpoint_freq"}        # [train] keys that are budget or bookkeeping


def history(run_dir):
    for p in (os.path.join(run_dir, "eval_history.csv"), os.path.join(run_dir, "evals_posthoc", "history.csv")):
        if os.path.exists(p):
            rows = list(csv.DictReader(open(p)))
            if rows and "label" in rows[0]:      # per-suite history (the first B0 run's own history predates suites)
                return rows
    return []


def pick(rows, at):
    if at is not None:
        rows = [r for r in rows if int(r["timesteps"]) <= at]
    return max(rows, key=lambda r: int(r["timesteps"])) if rows else None


def num(row, key):
    v = row.get(key)
    return float(v) if v not in ("", None) else None


def load_run(run_dir):
    cfg = json.load(open(os.path.join(run_dir, "config.json")))
    meta = json.load(open(os.path.join(run_dir, "meta.json")))
    env = {**OPTIONAL_ENV, **cfg["env"]}
    settings = {"env": env, "ppo": cfg["ppo"], "policy": cfg.get("policy"), "normalize": cfg["normalize"],
                "train": {k: v for k, v in cfg["train"].items() if k not in NOT_TRAINING},
                "action_mode": cfg.get("action_mode", "primitive"), "skill_library": cfg.get("skill_library")}
    seed = cfg.get("seed")
    if seed is None:                                     # fall back on the directory name (seed<N>[_t<steps>])
        seed = int(os.path.basename(run_dir)[4:].split("_")[0])
    h, computed = meta.get("training_hash"), False
    if not h:                                            # the earliest runs predate recorded training hashes
        from skillforge import config as config_mod
        h, computed = config_mod.training_hash(cfg), True
    return {"dir": run_dir, "name": cfg["name"], "seed": seed, "budget": cfg["train"]["total_timesteps"],
            "training_hash": h, "hash_computed": computed, "eval_hash": meta.get("eval_hash"),
            "settings": json.dumps(settings, sort_keys=True)}


def collect(names, runs_dir, arm="standard", at=None, exclude=()):
    """Groups of runs: one per (run name, training_hash), with independent seeds, repeats and per-suite results."""
    groups, skipped = [], []
    for name in names:
        by_hash = {}
        for d in sorted(glob.glob(os.path.join(runs_dir, name, arm, "seed*"))):
            rel = os.path.relpath(d, runs_dir).replace(os.sep, "/")
            if rel in exclude or not os.path.exists(os.path.join(d, "config.json")):
                continue
            run = load_run(d)
            run["rel"] = rel
            by_hash.setdefault(run["training_hash"], []).append(run)
        for h, runs in sorted(by_hash.items(), key=lambda kv: (kv[1][0]["budget"], kv[0])):
            seeds, repeats = {}, []
            for run in runs:
                if run["seed"] in seeds:
                    repeats.append(run)
                else:
                    seeds[run["seed"]] = run
            g = {"name": name, "training_hash": h, "budget": runs[0]["budget"], "settings": runs[0]["settings"],
                 "computed_hash": sorted(r["rel"] for r in runs if r["hash_computed"]),
                 "eval_hashes": sorted({r["eval_hash"] for r in runs if r["eval_hash"]}),
                 "seeds": sorted(seeds), "runs": [seeds[s] for s in sorted(seeds)], "repeats": repeats, "suites": {}}
            for suite in SUITES:
                vals, steps, seeds_used = {k: [] for k in METRICS}, [], []
                for run in g["runs"]:
                    r = pick(history(run["dir"]), at)
                    if r is None or num(r, f"{suite}_score") is None:
                        continue
                    steps.append(int(r["timesteps"]))
                    seeds_used.append(run["seed"])
                    for k in METRICS:
                        v = num(r, f"{suite}_{k}")   # None: column absent (histories written before the pellet metrics)
                        if v is not None:
                            vals[k].append(v)
                if steps:
                    g["suites"][suite] = {"seeds": seeds_used, "steps": steps, "vals": vals}
            (groups if g["suites"] else skipped).append(g)
    return groups, skipped


def relations(groups):
    """Budget variants and identical configurations among groups (indices into groups)."""
    variants, same = [], []
    for i, a in enumerate(groups):
        for j in range(i + 1, len(groups)):
            b = groups[j]
            shared = sorted(set(a["seeds"]) & set(b["seeds"]))
            if a["training_hash"] == b["training_hash"]:
                same.append((i, j, shared, "identical training_hash"))
            elif a["settings"] == b["settings"] and a["budget"] == b["budget"]:
                same.append((i, j, shared, "training_hash differs only in bookkeeping (seed list, checkpoint frequency)"))
            elif a["settings"] == b["settings"]:
                variants.append((i, j, shared))
    return variants, same


def fmt_steps(n):
    return f"{n / 1e6:g}M" if n >= 1_000_000 else f"{n / 1e3:g}k"


def label(g):
    return f"{g['name']} @ {fmt_steps(g['budget'])}"


def report(names, runs_dir, arm="standard", at=None, exclude=()):
    groups, skipped = collect(names, runs_dir, arm, at, exclude)
    L = ["| Run | Budget | Training hash | Seeds | Suite | Evaluated at | Score | First-level pellet fraction (min-max) | Completion rate | Deaths |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    early = []
    for g in groups:
        for suite in SUITES:
            s = g["suites"].get(suite)
            if not s:
                continue
            vals, frac = s["vals"], s["vals"]["first_level_fraction"]
            m = lambda k, f: format(statistics.fmean(vals[k]), f) if vals[k] else "n/a"
            rng = f" ({min(frac):.3f}-{max(frac):.3f})" if frac else ""
            when = f"{min(s['steps'])}" if min(s["steps"]) == max(s["steps"]) else f"{min(s['steps'])}-{max(s['steps'])}"
            flag = ""
            if at is not None and min(s["steps"]) < at:
                flag = " (before --at)"
                early.append(f"{label(g)} {suite}")
            L.append(f"| {g['name']} | {g['budget']} | {g['training_hash']} | {len(s['seeds'])} ({', '.join(map(str, s['seeds']))}) | "
                     f"{suite} | {when}{flag} | {m('score', '.0f')} | {m('first_level_fraction', '.3f')}{rng} | "
                     f"{m('completion_rate', '.3f')} | {m('deaths', '.2f')} |")
    notes = []
    budgets = sorted({g["budget"] for g in groups})
    if len(budgets) <= 1:
        notes.append(f"Matched budget: every group trained for {budgets[0] if budgets else 'n/a'} timesteps.")
    else:
        notes.append("Budgets differ: " + ", ".join(f"{label(g)}" for g in groups) + ". Rows are matched-budget "
                     "comparisons only within the same budget.")
    if at is not None:
        notes.append(f"Evaluations at or before {at} timesteps: " + ("every row is evaluated at the same timestep (matched)."
                     if not early and len({st for g in groups for s in g['suites'].values() for st in s['steps']}) == 1
                     else "not every row is at the same timestep" + (f"; trained for less than --at: {', '.join(early)}" if early else "") + "."))
    variants, same = relations(groups)
    for i, j, shared in variants:
        notes.append(f"Budget variants: {label(groups[i])} and {label(groups[j])} differ only in training budget"
                     + (f"; seeds {', '.join(map(str, shared))} are the same training run at different lengths, not independent seeds."
                        if shared else "."))
    for i, j, shared, why in same:
        notes.append(f"Same training configuration ({why}): {label(groups[i])} and {label(groups[j])}"
                     + (f"; seeds {', '.join(map(str, shared))} are repeats, not independent seeds." if shared else "."))
    for g in groups:
        if g["computed_hash"]:
            notes.append(f"Training hash computed from config.json (meta.json predates recorded training hashes): "
                         f"{', '.join(g['computed_hash'])}.")
        for r in g["repeats"]:
            notes.append(f"Repeat: {r['rel']} has the same training_hash and seed as {g['runs'][g['seeds'].index(r['seed'])]['rel']}; counted once.")
    evals = sorted({h for g in groups for h in g["eval_hashes"]})
    if len(evals) > 1:
        notes.append("Evaluation protocols differ (eval_hash " + ", ".join(evals) + "): scores are not directly comparable.")
    for g in skipped:
        notes.append(f"No per-suite evaluation history: {label(g)} ({', '.join(r['rel'] for r in g['runs'])}).")
    return "\n".join(L) + "\n\n" + "\n".join(f"- {n}" for n in notes) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("names", nargs="+", help="run names (directories under runs/)")
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--arm", default="standard")
    p.add_argument("--at", type=int, default=None, help="use the last evaluation at or before this timestep")
    p.add_argument("--exclude", action="append", default=[], help="run directory to leave out, e.g. NAME/standard/seed1_t100000")
    p.add_argument("--out", default=None, help="write to this (new) file instead of stdout")
    a = p.parse_args(argv)
    text = report(a.names, a.runs_dir, a.arm, a.at, set(a.exclude))
    if a.out:
        open(a.out, "x").write(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
