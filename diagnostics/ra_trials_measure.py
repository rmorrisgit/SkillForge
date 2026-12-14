"""Measure the reward-aligned trials against their baselines on GAME metrics (2026-12-12). Exploratory: one seed per arm.
Games: each run's own sto_fixed (30 sampled) and det_noop30 (30 argmax, seeded no-op starts) suites, played by diagnostics.stage1_eval.play_suite,
so the available final numbers reproduce evals.jsonl (checked). The hybrid run is also played with its capability REMOVED (masked out).
Per game: level completion, pellets (first-level fraction, total), time to first death (primitive steps and game ticks; censored if no life is
lost), stagnation (stationary %, stalls, longest stop; pellet drought = steps since the last pellet: longest, and the share of steps >= 50 since
the last pellet), lives lost, score. Differences vs baseline: mean and two-sided 95% bootstrap interval over games (4000 resamples).
Training returns are never compared across reward configurations.
    python -m diagnostics.ra_trials_measure [hybrid] [standard]      Output: runs/ra_trials_20261212/measure.json"""
import json, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import skillforge.metrics as M
from diagnostics import stage1_eval as S1

DROUGHT = 50
SUITES = ("sto_fixed", "det_noop30")
GROUPS = {"hybrid": ("stage1_standard_s1", ["ra_hybrid_single_s1"]),
          "standard": ("reward_baseline_s1", ["ra_safe_nav_s1", "ra_efficient_nav_s1", "ra_power_pellet_s1"])}
OUT = os.path.join(ROOT, "runs", "ra_trials_20261212")


class Tracker(M.EpisodeTracker):
    def __init__(self, reset_info):
        super().__init__(reset_info)
        self.first_death_step = self.first_death_tick = None
        self.dots, self.since, self.longest_drought, self.stagnant = int(reset_info.get("dots_eaten", 0)), 0, 0, 0

    def update(self, info, stopped=False):
        n = len(info.get("option_stopped") or [stopped])
        level = self.level
        super().update(info, stopped)
        if self.deaths and self.first_death_step is None:
            self.first_death_step, self.first_death_tick = self.steps, int(info["ticks"])
        ate = info["level"] > level or int(info["dots_eaten"]) > self.dots
        self.dots = int(info["dots_eaten"])
        for j in range(n):                       # an option's pellets are credited to its last step (conservative for droughts)
            self.since = 0 if (ate and j == n - 1) else self.since + 1
            self.longest_drought = max(self.longest_drought, self.since)
            self.stagnant += self.since >= DROUGHT

    def finish(self, info, truncated):
        m = super().finish(info, truncated)
        m.update(first_death_step=self.first_death_step, first_death_tick=self.first_death_tick, longest_drought=self.longest_drought,
                 stagnant_share=self.stagnant / max(self.steps, 1))
        return m


M.EpisodeTracker = Tracker                      # play_suite imports it at call time


def play(run, removed):
    from skillforge.evaluate import close_all, load_model, make_eval_envs, run_config
    cfg = run_config(os.path.join("runs", run))
    model, envs = load_model(os.path.join("runs", run), None), make_eval_envs(cfg)
    try:
        return {s["name"]: S1.play_suite(model, cfg, envs[s["name"]], s, removed) for s in cfg["eval"]["suites"] if s["name"] in SUITES}
    finally:
        close_all(envs)


def per_game(games):
    fd = [g["first_death_step"] for g in games]
    return {"completion": np.array([g["levels_cleared"] > 0 for g in games], float), "levels": np.array([g["levels_cleared"] for g in games], float),
            "pellet_fraction": np.array([g["first_level_fraction"] for g in games], float),
            "pellets_total": np.array([sum(g["pellets_per_level"]) for g in games], float),
            "first_death_step": np.array([x if x is not None else g["steps"] for x, g in zip(fd, games)], float),
            "first_death_tick": np.array([g["first_death_tick"] if g["first_death_tick"] is not None else g["game_ticks"] for g in games], float),
            "stationary_pct": np.array([g["stationary_pct"] for g in games], float), "stalls": np.array([g["stalls"] for g in games], float),
            "longest_drought": np.array([g["longest_drought"] for g in games], float), "stagnant_share": np.array([g["stagnant_share"] for g in games], float),
            "lives_lost": np.array([g["deaths"] for g in games], float), "score": np.array([g["score"] for g in games], float),
            "censored_first_death": sum(x is None for x in fd)}


def summary(games):
    d = per_game(games)
    out = {k: round(float(v.mean()), 4) for k, v in d.items() if k != "censored_first_death"}
    out["censored_first_death"] = d["censored_first_death"]
    if games and "capability_selections" in games[0]:
        dec, sel = sum(g["decisions"] for g in games), sum(g["capability_selections"] for g in games)
        out["capability_selection_rate"] = round(sel / dec, 4) if dec else 0.0
    return out


rng = np.random.default_rng(1)


def diff(a, b, n=4000):
    d = [rng.choice(b, len(b)).mean() - rng.choice(a, len(a)).mean() for _ in range(n)]
    return [round(float(b.mean() - a.mean()), 3), round(float(np.percentile(d, 2.5)), 3), round(float(np.percentile(d, 97.5)), 3)]


os.makedirs(OUT, exist_ok=True)
path = os.path.join(OUT, "measure.json")
res = json.load(open(path)) if os.path.exists(path) else {"note": "exploratory, one seed per arm, game metrics only", "runs": {}, "differences": {}}
games = {}
for group in (sys.argv[1:] or list(GROUPS)):
    base, arms = GROUPS[group]
    for run in [base] + arms:
        if not os.path.exists(os.path.join("runs", run, "model.zip")):
            print(f"{run}: not trained yet, skipped", flush=True)
            continue
        modes = ["available", "removed"] if run.startswith("ra_hybrid") else ["available"]
        res["runs"][run] = {}
        for mode in modes:
            g = play(run, mode == "removed")
            games[(run, mode)] = g
            res["runs"][run][mode] = {s: summary(v) for s, v in g.items()}
        res["runs"][run]["reproduces_evals"] = S1.check_against_evals(os.path.join("runs", run), {s: {"score_mean": float(np.mean([x["score"] for x in v]))}
                                                                                                    for s, v in games[(run, "available")].items()})
        print(f"{run}: measured {modes}", flush=True)
    for run in arms:
        for mode in ("available", "removed"):
            if (run, mode) not in games or (base, "available") not in games:
                continue
            res["differences"][f"{run}:{mode} - {base}"] = {s: {m: diff(per_game(games[(base, "available")][s])[m], per_game(games[(run, mode)][s])[m])
                                                                 for m in per_game(games[(base, "available")][s]) if m != "censored_first_death"} for s in SUITES}
    if ("ra_hybrid_single_s1", "removed") in games:
        g = games
        res["differences"]["ra_hybrid_single_s1:available - removed"] = {s: {m: diff(per_game(g[("ra_hybrid_single_s1", "removed")][s])[m],
                                                                                  per_game(g[("ra_hybrid_single_s1", "available")][s])[m])
                                                                              for m in ("completion", "pellet_fraction", "first_death_step", "stagnant_share", "score")}
                                                                          for s in SUITES}
json.dump(res, open(path, "w"), indent=1)
for run, r in res["runs"].items():
    for mode in ("available", "removed"):
        for s, v in (r.get(mode) or {}).items():
            print(f"{run:<22} {mode:<9} {s:<10} clear {v['completion']:.3f} pellets {v['pellet_fraction']:.3f} first-death {v['first_death_step']:.0f} steps "
                  f"(censored {v['censored_first_death']}) stationary {v['stationary_pct']:.2f}% drought {v['longest_drought']:.0f} stagnant {v['stagnant_share']:.3f} "
                  f"lives {v['lives_lost']:.2f} score {v['score']:.0f}" + (f" cap-rate {v['capability_selection_rate']}" if "capability_selection_rate" in v else ""))
for k, d in res["differences"].items():
    print(f"\n{k}")
    for s, m in d.items():
        print(f"   {s:<10} " + "  ".join(f"{n} {x[0]:+} [{x[1]:+}, {x[2]:+}]" for n, x in m.items()))
