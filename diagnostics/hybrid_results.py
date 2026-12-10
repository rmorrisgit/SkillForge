"""Analyse the matched standard / hybrid PPO positive-control runs from their SAVED artifacts (docs/HYBRID_POSITIVE_CONTROL_RESULTS.md).

    python -m diagnostics.hybrid_results                       # recorded artifacts only (+ replay files when they exist)
    python -m diagnostics.hybrid_results --probe runs/diagnostics/hybrid_probe --probe-checkpoints runs/diagnostics/hybrid_probe_ckpt

Reads, for runs/exp_hybrid_A_standard_s1 and runs/exp_hybrid_B_hybrid_s1: config.json, meta.json, evals.jsonl, eval_history.csv, progress.csv, monitor/*.csv, train_summary.json,
hybrid_telemetry.json, hybrid_eval.jsonl; the standalone controller / random records under runs/references/<eval_hash>/; and, when present, the per-step replays written by
`diagnostics.hybrid_probe` (a replay of the saved models on the recorded suites, verified to reproduce the recorded evaluation). Writes runs/diagnostics/hybrid_results/:
summary.json (every number used in the report), tables.md and SVG learning curves. No model is trained, nothing is evaluated here, no protocol, threshold or skill is read for writing."""
import argparse
import collections
import csv
import glob
import json
import math
import os
import random
import statistics
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

RUNS = {"A": "runs/exp_hybrid_A_standard_s1", "B": "runs/exp_hybrid_B_hybrid_s1"}
REF_DIR = "runs/references/7d0bf23cd2c43538"
SUITES = ("det_fixed", "sto_fixed", "det_noop30")
COLORS = {"A": "#4c78a8", "B": "#f58518", "controller": "#54a24b", "flee": "#b279a2", "clone": "#e45756", "primitive": "#9d9d9d"}
ACTIONS = ("noop", "up", "down", "left", "right")


# ---- statistics (no scipy) ------------------------------------------------------------------------------------------------------------------------

def wilson(k, n, z=1.96):
    if n == 0:
        return (None, None)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(max(c - h, 0.0), 3), round(min(c + h, 1.0), 3))


def fisher_two_sided(a, b, c, d):
    """Exact two-sided p of the 2x2 table [[a, b], [c, d]] (sum of tables at most as probable as the observed one)."""
    n1, n2, k = a + b, c + d, a + c
    total = math.comb(n1 + n2, k)

    def prob(x):
        return math.comb(n1, x) * math.comb(n2, k - x) / total
    p0 = prob(a)
    return min(1.0, sum(prob(x) for x in range(max(0, k - n2), min(n1, k) + 1) if prob(x) <= p0 * (1 + 1e-9)))


def boot_ci(values, stat=statistics.fmean, n=4000, seed=0):
    values = list(values)
    if len(values) < 2:
        return (None, None)
    rng = random.Random(seed)
    xs = sorted(stat([values[rng.randrange(len(values))] for _ in values]) for _ in range(n))
    return (round(xs[int(0.025 * n)], 2), round(xs[int(0.975 * n)], 2))


def mean(xs):
    xs = [x for x in xs if x is not None]
    return statistics.fmean(xs) if xs else None


def f(x, d=2):
    return "-" if x is None else (f"{x:.{d}f}" if isinstance(x, float) else str(x))


def pct(x, d=0):
    return "-" if x is None else f"{100 * x:.{d}f}%"


# ---- loading --------------------------------------------------------------------------------------------------------------------------------------

def load_json(path):
    with open(os.path.join(ROOT, path), encoding="utf-8") as fh:
        return json.load(fh)


def load_jsonl(path):
    with open(os.path.join(ROOT, path), encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_csv(path):
    with open(os.path.join(ROOT, path), encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(line for line in fh if not line.startswith("#")))


def flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flatten(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def load_run(path):
    return {"dir": path, "config": load_json(f"{path}/config.json"), "meta": load_json(f"{path}/meta.json"), "evals": load_jsonl(f"{path}/evals.jsonl"),
            "summary": load_json(f"{path}/train_summary.json"), "progress": load_csv(f"{path}/progress.csv"),
            "monitor": [r for p in sorted(glob.glob(os.path.join(ROOT, path, "monitor", "env*.monitor.csv"))) for r in [load_csv(os.path.relpath(p, ROOT))]],
            "hybrid_eval": load_jsonl(f"{path}/hybrid_eval.jsonl") if os.path.exists(os.path.join(ROOT, path, "hybrid_eval.jsonl")) else [],
            "telemetry": load_json(f"{path}/hybrid_telemetry.json") if os.path.exists(os.path.join(ROOT, path, "hybrid_telemetry.json")) else None}


# ---- 1. configuration -----------------------------------------------------------------------------------------------------------------------------

def config_comparison(a, b):
    fa, fb = flatten(a["config"]), flatten(b["config"])
    diffs = [(k, fa.get(k), fb.get(k)) for k in sorted(set(fa) | set(fb)) if fa.get(k) != fb.get(k)]
    ma, mb = flatten(a["meta"]), flatten(b["meta"])
    mdiffs = [(k, ma.get(k), mb.get(k)) for k in sorted(set(ma) | set(mb)) if ma.get(k) != mb.get(k) and not k.startswith("hybrid.")]
    return {"config_differences": diffs, "config_keys_compared": len(set(fa) | set(fb)), "meta_differences": mdiffs,
            "hybrid_meta": b["meta"].get("hybrid"), "same_eval_hash": a["meta"]["eval_hash"] == b["meta"]["eval_hash"]}


# ---- 2. evaluation results ------------------------------------------------------------------------------------------------------------------------

def game_key(e):
    """Identity of the GAME an episode played. The no-op prefix of up to about 18 steps is absorbed by the game's intro, so different starts can play the identical game (same score,
    ticks and clear times); `steps` is not part of the key because it counts the prefix."""
    return (e["score"], tuple(e.get("level_clear_ticks") or ()), e["game_ticks"], e["levels_cleared"], e["deaths"])


def games(episodes):
    """[{key, episodes, starts, completed, levels}] one row per distinct game, in order of first appearance."""
    out = {}
    for e in episodes:
        g = out.setdefault(game_key(e), {"episodes": 0, "starts": set(), "completed": e["levels_cleared"] >= 1, "levels": e["levels_cleared"], "score": e["score"],
                                         "first_clear_ticks": e["level_clear_ticks"][0] if e.get("level_clear_ticks") else None})
        g["episodes"] += 1
        g["starts"].add(e.get("noop_start", 0))
    return [dict(v, starts=sorted(v["starts"])) for v in out.values()]


def suite_stats(episodes):
    """Per-suite figures from the per-episode records of evals.jsonl or a reference record."""
    n = len(episodes)
    done = [e for e in episodes if e["levels_cleared"] >= 1]
    clear = [e["level_clear_ticks"][0] for e in done if e.get("level_clear_ticks")]
    starts = collections.defaultdict(list)
    for e in episodes:
        starts[e.get("noop_start", 0)].append(e["levels_cleared"] >= 1)
    g = games(episodes)
    return {"episodes": n, "completed": len(done), "completion": len(done) / n if n else None, "completion_ci": wilson(len(done), n),
            "distinct_starts": len(starts), "distinct_games": len(g), "completed_distinct_games": sum(1 for x in g if x["completed"]),
            "largest_game_episodes": max(x["episodes"] for x in g), "completed_distinct_starts": sum(1 for v in starts.values() if any(v)),
            "levels_mean": mean(e["levels_cleared"] for e in episodes), "score_mean": mean(e["score"] for e in episodes), "score_ci": boot_ci([e["score"] for e in episodes]),
            "first_level_fraction": mean(e["first_level_fraction"] for e in episodes) if "first_level_fraction" in episodes[0] else None,
            "steps_mean": mean(e["steps"] for e in episodes), "game_ticks_mean": mean(e["game_ticks"] for e in episodes), "deaths_mean": mean(e["deaths"] for e in episodes),
            "first_clear_ticks_mean": mean(clear), "first_clear_ticks_median": statistics.median(clear) if clear else None, "first_clear_ticks_n": len(clear),
            "pellets_first_level_mean": mean(e["pellets_per_level"][0] for e in episodes if e.get("pellets_per_level")),
            "pellets_total_mean": mean(sum(e["pellets_per_level"]) for e in episodes if e.get("pellets_per_level"))}


def eval_curves(run):
    out = {}
    for rec in run["evals"]:
        out[rec["label"]] = {"timesteps": rec["timesteps"], **{s: suite_stats(rec["suites"][s]["episodes"]) for s in SUITES}}
    return out


def reference_stats():
    out = {}
    for name in ("pathfinding", "random"):
        p = f"{REF_DIR}/{name}.json"
        if os.path.exists(os.path.join(ROOT, p)):
            rec = load_json(p)
            out[name] = {s: suite_stats([dict(e, first_level_fraction=e.get("first_level_fraction", float("nan"))) for e in rec["suites"][s]["episodes"]]) for s in SUITES}
            out[name]["_episodes"] = {s: rec["suites"][s]["episodes"] for s in SUITES}
    return out


def start_table(final_a, final_b, ref):
    """Per distinct no-op start of det_noop30: did each policy complete the first level (one row per start, the evaluation's 30 episodes counted once each)."""
    rows = {}
    for name, eps in (("A", final_a), ("B", final_b), ("controller", ref)):
        for e in eps:
            rows.setdefault(e["noop_start"], {})[name] = (e["levels_cleared"] >= 1, e["level_clear_ticks"][0] if e["level_clear_ticks"] else None, e["levels_cleared"])
    mult = collections.Counter(e["noop_start"] for e in final_b)
    return [{"noop_start": k, "episodes_with_this_start": mult[k], **{n: v for n, v in sorted(r.items())}} for k, r in sorted(rows.items())]


# ---- 3. training data -----------------------------------------------------------------------------------------------------------------------------

def training_windows(run, width=100_000):
    """Per-episode training records placed on an approximate global step axis (the 8 envs advance in lock step: one env's cumulative length x n_envs)."""
    n_env = run["config"]["train"]["n_envs"]
    eps = []
    for rows in run["monitor"]:
        cum = 0
        for r in rows:
            cum += int(r["l"])
            eps.append({"step": cum * n_env, "r": float(r["r"]), "l": int(r["l"]), "score": int(r["score"]), "cleared": int(r["level"]) > 0, "levels": int(r["level"])})
    eps.sort(key=lambda e: e["step"])
    out = []
    for lo in range(0, 1_000_000, width):
        w = [e for e in eps if lo <= e["step"] < lo + width]
        out.append({"from": lo, "to": lo + width, "episodes": len(w), "clear_rate": (sum(e["cleared"] for e in w) / len(w)) if w else None,
                    "mean_return": mean(e["r"] for e in w), "mean_length": mean(e["l"] for e in w), "mean_score": mean(e["score"] for e in w),
                    "multi_level": sum(1 for e in w if e["levels"] >= 2)})
    return {"windows": out, "episodes": len(eps), "first_clear_step": next((e["step"] for e in eps if e["cleared"]), None), "clears": sum(e["cleared"] for e in eps)}


def progress_series(run, key):
    return [(int(float(r["time/total_timesteps"])), float(r[key])) for r in run["progress"] if r.get(key) not in (None, "")]


def cost(run):
    s = run["summary"]
    return {"wall_seconds": s["wall_seconds"], "steps_per_second": s["steps_per_second"], "steps_per_second_excluding_eval": s["steps_per_second_excluding_eval"], "eval_seconds": s["eval_seconds"],
            "train_seconds": round(s["wall_seconds"] - s["eval_seconds"], 1), "total_timesteps": s["total_timesteps"],
            "interpreter_steps_per_decision": (run["telemetry"] or {}).get("mean_interpreter_steps")}


# ---- 4. hybrid telemetry --------------------------------------------------------------------------------------------------------------------------

def telemetry_rows(t):
    acts = {a["name"]: a for a in t["actions"]}
    prim = sum(acts[n]["chosen_rate"] for n in ACTIONS)
    skills = [n for n in acts if n not in ACTIONS]
    c = t["commitment"]
    return {"steps": t["steps"], "primitive": prim, **{n: acts[n]["chosen_rate"] for n in acts}, "available": {n: acts[n]["available_rate"] for n in acts},
            "chosen_when_available": {n: acts[n]["chosen_when_available"] for n in acts}, "skills": skills, "mean_run": c["mean_run_length"], "max_run": c["max_run_length"],
            "reselect": c["reselect_rate_when_available"], "histogram": c["run_length_histogram"], "per_skill": c["per_skill"], "skill_runs": c["skill_runs"], "skill_steps": c["skill_steps"]}


def telemetry_progress(run):
    return {rec["label"]: {s: telemetry_rows(t) for s, t in rec["suites"].items()} for rec in run["hybrid_eval"]}


# ---- 5. replay analyses ---------------------------------------------------------------------------------------------------------------------------

def load_npz(path):
    if not os.path.exists(os.path.join(ROOT, path)):
        return None
    z = np.load(os.path.join(ROOT, path))
    return {k: z[k] for k in z.files}


def bit(mask, i):
    return ((mask >> i) & 1).astype(bool)


def circumstances(z):
    """Boolean/categorical labels per step (all derived from the replay record, none from a skill's own opinion except the distance to danger)."""
    d = z["danger"]
    return {"danger": np.select([d < 0, d <= 3, d <= 6, d <= 10], ["none", "1: 0-3", "2: 4-6", "3: 7-10"], "4: 11+"),
            "frightened": np.where(z["frightened"] > 0, "frightened ghost present", "no frightened ghost"),
            "level_progress": np.select([z["pellets"] > 183, z["pellets"] > 122, z["pellets"] > 61], ["1: 0-25% eaten", "2: 25-50%", "3: 50-75%"], "4: 75-100%"),
            "level": np.where(z["level"] == 0, "level 1", "level 2+"), "lives": np.char.add("lives ", z["lives"].astype(str)),
            "phase": np.where(z["phase"] == 2, "scatter", "chase")}


def selection_by(z, labels, hybrid=True):
    out = {}
    sel, ex, ctrl = z["selected"], z["executed"], z["controller"]
    for name, lab in labels.items():
        rows = {}
        for v in sorted(set(lab)):
            m = lab == v
            n = int(m.sum())
            rows[v] = {"steps": n, "share": n / len(lab), "primitive": float((sel[m] < 5).mean()), "flee": float((sel[m] == 5).mean()) if hybrid else None,
                       "clone": float((sel[m] == 6).mean()) if hybrid else None, "executed_equals_controller": float((ex[m] == ctrl[m]).mean())}
        out[name] = rows
    return out


def agreement(z, hybrid=True):
    sel, ex, ctrl, clone, flee, mask = z["selected"], z["executed"], z["controller"], z["clone"], z["flee"], z["mask"]
    n = len(sel)
    legal = np.stack([bit(mask, i) for i in range(5)], 1).sum(1)
    out = {"steps": n, "executed_equals_controller": float((ex == ctrl).mean()), "chance_if_uniform_over_legal": float((1.0 / np.maximum(legal, 1)).mean())}
    cl = bit(mask, 6) if mask.max() > 31 else np.zeros(n, bool)
    fl = bit(mask, 5) if mask.max() > 31 else np.zeros(n, bool)
    out["clone_available"] = float(cl.mean())
    out["flee_available"] = float(fl.mean())
    out["clone_equals_controller_when_available"] = float((clone[cl] == ctrl[cl]).mean()) if cl.any() else None
    out["flee_equals_controller_when_available"] = float((flee[fl] == ctrl[fl]).mean()) if fl.any() else None
    if hybrid:
        prim, cs, fs = sel < 5, sel == 6, sel == 5
        out["share_primitive"], out["share_clone"], out["share_flee"] = float(prim.mean()), float(cs.mean()), float(fs.mean())
        out["primitive_equals_controller"] = float((ex[prim] == ctrl[prim]).mean()) if prim.any() else None
        out["primitive_equals_clone_when_clone_available"] = float((ex[prim & cl] == clone[prim & cl]).mean()) if (prim & cl).any() else None
        out["flee_equals_controller_when_selected"] = float((ex[fs] == ctrl[fs]).mean()) if fs.any() else None
        out["steps_executed_equal_controller_via"] = {"clone selected": float(((ex == ctrl) & cs).mean()), "flee selected": float(((ex == ctrl) & fs).mean()),
                                                      "primitive chosen": float(((ex == ctrl) & prim).mean()), "differs from controller": float((ex != ctrl).mean())}
        both = prim & cl & (ex == clone)
        out["primitive_matches_clone_share_of_all_steps"] = float(both.mean())
        # the policy's own view: probability mass on the clone skill when it is available
        pc = z["p6"] if "p6" in z else None
        out["mean_probability_on_clone_when_available"] = float(pc[cl].mean()) if pc is not None and cl.any() else None
    probs = np.stack([z[k] for k in sorted(k for k in z if k.startswith("p") and k[1:].isdigit())], 1)
    out["mean_entropy_nats"] = float((-(probs * np.log(np.clip(probs, 1e-12, 1))).sum(1)).mean())
    out["mean_top_probability"] = float(probs.max(1).mean())
    out["top_probability_above_0.9"] = float((probs.max(1) > 0.9).mean())
    return out


def pre_death(z, window=10):
    """Decisions in the `window` steps before each life lost, against all decisions taken with a dangerous ghost within 6 maze steps (the same circumstance, without the loss)."""
    ep, lives, sel, ex, ctrl, d = z["ep"], z["lives"], z["selected"], z["executed"], z["controller"], z["danger"]
    lost = np.nonzero((ep[:-1] == ep[1:]) & (lives[1:] < lives[:-1]))[0]
    keep = np.zeros(len(ep), bool)
    for t in lost:
        keep[max(t - window + 1, 0):t + 1] = True
    near = (d >= 0) & (d <= 6)
    avail = bit(z["mask"], 6) if z["mask"].max() > 31 else np.zeros(len(ep), bool)

    def row(m):
        n = int(m.sum())
        return {"steps": n, "clone_available": float(avail[m].mean()) if n else None, "clone_chosen_when_available": float((sel[m & avail] == 6).mean()) if (m & avail).any() else None, "clone": float((sel[m] == 6).mean()) if n else None, "flee": float((sel[m] == 5).mean()) if n else None, "primitive": float((sel[m] < 5).mean()) if n else None,
                "executed_equals_controller": float((ex[m] == ctrl[m]).mean()) if n else None, "mean_danger_distance": float(d[m & (d >= 0)].mean()) if (m & (d >= 0)).any() else None}
    return {"lives_lost": int(len(lost)), "window": window, "before_a_life_is_lost": row(keep), "all_steps_with_ghost_within_6": row(near), "other_steps_with_ghost_within_6": row(near & ~keep)}


def availability_information(z):
    """What the skill masks reveal about the state, with the observation in mind: the flee bit is the 'a dangerous ghost is within 3 maze steps' indicator; the clone bit says whether the controller has a legal move."""
    mask, d = z["mask"], z["danger"]
    fl, cl = bit(mask, 5), bit(mask, 6)
    near = (d >= 0) & (d <= 3)
    out = {"flee_available": float(fl.mean()), "danger_within_3": float(near.mean()), "flee_available_given_danger_within_3": float(fl[near].mean()) if near.any() else None,
           "danger_within_3_given_flee_available": float(near[fl].mean()) if fl.any() else None, "clone_unavailable": float((~cl).mean()),
           "clone_unavailable_because_no_action": float(((~cl) & (z["clone"] < 0)).mean()), "clone_unavailable_because_masked": float(((~cl) & (z["clone"] >= 0)).mean())}
    # 'euclidean-near but not maze-near': the window of the observation shows a ghost nearby that a walking path does not reach within 3 steps
    return out


def variant_table(path_prefix):
    rows = {}
    rep = os.path.join(ROOT, path_prefix, "replay.json")
    if not os.path.exists(rep):
        return rows
    for key, v in json.load(open(rep, encoding="utf-8")).items():
        if key.startswith("_"):
            continue
        rows[key] = {"stats": suite_stats(v["episodes"]), "reproduces": v.get("reproduces_recorded_final_evaluation", v.get("reproduces_recorded_evaluation")), "steps": v["steps"]}
    return rows


# ---- SVG ------------------------------------------------------------------------------------------------------------------------------------------

def svg_lines(path, title, xlabel, ylabel, series, ylim=None, hlines=(), width=560, height=300, xmax=1_000_000):
    """series: [(label, colour, [(x, y), ...], dashed)]"""
    L, R, T, B = 58, 150, 34, 44
    pw, ph = width - L - R, height - T - B
    ys = [y for _, _, pts, _ in series for _, y in pts if y is not None] + [y for _, y, _ in hlines]
    lo, hi = ylim if ylim else (min(0, min(ys, default=0)), max(ys, default=1) * 1.08 or 1)
    X = lambda x: L + pw * x / xmax
    Y = lambda y: T + ph * (1 - (y - lo) / ((hi - lo) or 1))
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" font-family="Segoe UI, Arial, sans-serif" font-size="11">', '<rect width="100%" height="100%" fill="white"/>',
         f'<text x="{L}" y="18" font-size="13" font-weight="bold">{title}</text>']
    for k in range(6):
        v = lo + (hi - lo) * k / 5
        o += [f'<line x1="{L}" y1="{Y(v):.1f}" x2="{L + pw}" y2="{Y(v):.1f}" stroke="#e5e5e5"/>', f'<text x="{L - 6}" y="{Y(v) + 4:.1f}" text-anchor="end">{v:.3g}</text>']
    for k in range(6):
        x = xmax * k / 5
        o += [f'<line x1="{X(x):.1f}" y1="{T}" x2="{X(x):.1f}" y2="{T + ph}" stroke="#f0f0f0"/>', f'<text x="{X(x):.1f}" y="{T + ph + 15}" text-anchor="middle">{x / 1000:.0f}k</text>']
    o += [f'<rect x="{L}" y="{T}" width="{pw}" height="{ph}" fill="none" stroke="#999"/>', f'<text x="{L + pw / 2}" y="{height - 6}" text-anchor="middle">{xlabel}</text>',
          f'<text transform="translate(14 {T + ph / 2}) rotate(-90)" text-anchor="middle">{ylabel}</text>']
    for label, y, colour in hlines:
        o += [f'<line x1="{L}" y1="{Y(y):.1f}" x2="{L + pw}" y2="{Y(y):.1f}" stroke="{colour}" stroke-dasharray="6 4"/>']
    for i, (label, colour, pts, dashed) in enumerate(series):
        pts = [(x, y) for x, y in pts if y is not None]
        if pts:
            o += [f'<polyline fill="none" stroke="{colour}" stroke-width="2"{" stroke-dasharray=\"5 3\"" if dashed else ""} points="{" ".join(f"{X(x):.1f},{Y(y):.1f}" for x, y in pts)}"/>']
            o += [f'<circle cx="{X(x):.1f}" cy="{Y(y):.1f}" r="2.8" fill="{colour}"/>' for x, y in pts] if len(pts) < 20 else []
        o += [f'<line x1="{L + pw + 12}" y1="{T + 14 + 16 * i}" x2="{L + pw + 32}" y2="{T + 14 + 16 * i}" stroke="{colour}" stroke-width="2"{" stroke-dasharray=\"5 3\"" if dashed else ""}/>',
              f'<text x="{L + pw + 36}" y="{T + 18 + 16 * i}">{label}</text>']
    for k, (label, y, colour) in enumerate(hlines):
        o += [f'<text x="{L + pw + 12}" y="{T + 18 + 16 * (len(series) + k)}" fill="{colour}">- - {label}</text>']
    o.append("</svg>")
    with open(os.path.join(ROOT, path), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(o))


def svg_stacked(path, title, categories, parts, width=640, height=300):
    """parts: [(label, colour, [share per category])]; shares sum to 1 per category."""
    L, R, T, B = 50, 150, 34, 70
    pw, ph = width - L - R, height - T - B
    bw = pw / max(len(categories), 1) * 0.7
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" font-family="Segoe UI, Arial, sans-serif" font-size="11">', '<rect width="100%" height="100%" fill="white"/>',
         f'<text x="{L}" y="18" font-size="13" font-weight="bold">{title}</text>']
    for k in range(5):
        v = k / 4
        o += [f'<line x1="{L}" y1="{T + ph * (1 - v):.1f}" x2="{L + pw}" y2="{T + ph * (1 - v):.1f}" stroke="#e5e5e5"/>', f'<text x="{L - 6}" y="{T + ph * (1 - v) + 4:.1f}" text-anchor="end">{int(v * 100)}%</text>']
    for i, cat in enumerate(categories):
        x, base = L + pw * (i + 0.15) / len(categories), 0.0
        for label, colour, shares in parts:
            h = ph * shares[i]
            o.append(f'<rect x="{x:.1f}" y="{T + ph - base - h:.1f}" width="{bw:.1f}" height="{h:.1f}" fill="{colour}"/>')
            base += h
        o.append(f'<text x="{x + bw / 2:.1f}" y="{T + ph + 14}" text-anchor="middle" font-size="10">{cat}</text>')
    for i, (label, colour, _) in enumerate(parts):
        o += [f'<rect x="{L + pw + 12}" y="{T + 6 + 16 * i}" width="12" height="10" fill="{colour}"/>', f'<text x="{L + pw + 30}" y="{T + 15 + 16 * i}">{label}</text>']
    o.append("</svg>")
    with open(os.path.join(ROOT, path), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(o))


# ---- tables ---------------------------------------------------------------------------------------------------------------------------------------

def md(header, rows):
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]) + "\n"


def suite_row(label, s, with_traj=True):
    return [label, f"{s['completed']}/{s['episodes']} ({pct(s['completion'])}; {pct(s['completion_ci'][0])} to {pct(s['completion_ci'][1])})", f(s["levels_mean"]), f"{s['score_mean']:.0f}",
            f(s["first_level_fraction"], 3) if s["first_level_fraction"] == s["first_level_fraction"] else "-", f"{s['pellets_total_mean']:.0f}" if s["pellets_total_mean"] else "-", f"{s['steps_mean']:.0f}",
            f"{s['first_clear_ticks_mean']:.0f} (n={s['first_clear_ticks_n']})" if s["first_clear_ticks_mean"] else "-", f"{s['distinct_games']} ({s['completed_distinct_games']})"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="runs/diagnostics/hybrid_results")
    ap.add_argument("--run-a", default=RUNS["A"], help="the standard run (default: seed 1)")
    ap.add_argument("--run-b", default=RUNS["B"], help="the hybrid run (default: seed 1)")
    ap.add_argument("--figures", default="docs/figures/hybrid_positive_control", help="where the SVG charts go (tracked, so the report can embed them)")
    ap.add_argument("--probe", default="runs/diagnostics/hybrid_probe")
    ap.add_argument("--probe-rules", default="runs/diagnostics/hybrid_probe_rules")
    ap.add_argument("--probe-checkpoints", default="runs/diagnostics/hybrid_probe_ckpt")
    a = ap.parse_args(argv)
    out_dir = os.path.join(ROOT, a.out)
    os.makedirs(out_dir, exist_ok=True)
    RUNS["A"], RUNS["B"] = a.run_a, a.run_b
    A, B = load_run(RUNS["A"]), load_run(RUNS["B"])
    global REF_DIR
    REF_DIR = f"runs/references/{A['meta']['eval_hash']}"
    S = {"config": config_comparison(A, B)}
    curves = {"A": eval_curves(A), "B": eval_curves(B)}
    ref = reference_stats()
    S["eval_curves"], S["reference"] = curves, {k: {s: v[s] for s in SUITES} for k, v in ref.items()}
    final = {n: curves[n]["final"] for n in curves}
    S["fisher"] = {s: {"A": [final["A"][s]["completed"], final["A"][s]["episodes"]], "B": [final["B"][s]["completed"], final["B"][s]["episodes"]],
                       "p": fisher_two_sided(final["A"][s]["completed"], final["A"][s]["episodes"] - final["A"][s]["completed"], final["B"][s]["completed"],
                                             final["B"][s]["episodes"] - final["B"][s]["completed"])} for s in SUITES}
    fa = [e for e in A["evals"] if e["label"] == "final"][0]["suites"]["det_noop30"]["episodes"]
    fb = [e for e in B["evals"] if e["label"] == "final"][0]["suites"]["det_noop30"]["episodes"]
    S["starts"] = start_table(fa, fb, ref["pathfinding"]["_episodes"]["det_noop30"])
    # distinct-start comparison (each start counted once; the policies are deterministic and so is the game)
    st = S["starts"]
    S["distinct_start_completion"] = {n: [sum(1 for r in st if r[n][0]), len(st)] for n in ("A", "B", "controller")}
    S["B_vs_controller_distinct"] = {"both": sum(1 for r in st if r["B"][0] and r["controller"][0]), "B_only": sum(1 for r in st if r["B"][0] and not r["controller"][0]),
                                     "controller_only": sum(1 for r in st if r["controller"][0] and not r["B"][0]), "neither": sum(1 for r in st if not r["B"][0] and not r["controller"][0])}
    paired = [(r["B"][1], r["controller"][1]) for r in st if r["B"][1] and r["controller"][1]]
    S["clear_time_paired"] = {"n": len(paired), "B_mean": mean(b for b, _ in paired), "controller_mean": mean(c for _, c in paired), "B_slower_in": sum(1 for b, c in paired if b > c)}
    S["games"] = {"A": games(fa), "B": games(fb), "controller": games(ref["pathfinding"]["_episodes"]["det_noop30"])}
    dg = {n: [sum(1 for g in v if g["completed"]), len(v)] for n, v in S["games"].items()}
    S["distinct_game_completion"] = dg
    S["distinct_game_fisher_A_vs_B"] = fisher_two_sided(dg["A"][0], dg["A"][1] - dg["A"][0], dg["B"][0], dg["B"][1] - dg["B"][0])
    S["distinct_game_fisher_B_vs_controller"] = fisher_two_sided(dg["B"][0], dg["B"][1] - dg["B"][0], dg["controller"][0], dg["controller"][1] - dg["controller"][0])
    S["training"] = {n: training_windows(r) for n, r in (("A", A), ("B", B))}
    S["cost"] = {n: cost(r) for n, r in (("A", A), ("B", B))}
    S["first_completion"] = {n: {k: r["summary"][k] for k in ("first_eval_completion_timesteps", "first_eval_reliable_completion_timesteps")} for n, r in (("A", A), ("B", B))}
    S["parameters"] = {}
    try:
        from stable_baselines3.common.utils import get_device  # noqa: F401
        from sb3_contrib import MaskablePPO
        for n, r in (("A", A), ("B", B)):
            m = MaskablePPO.load(os.path.join(ROOT, r["dir"], "model.zip"), device="cpu")
            S["parameters"][n] = {"total": int(sum(p.numel() for p in m.policy.parameters())), "action_head": list(m.policy.action_net.weight.shape),
                                  "observation_keys": sorted(m.observation_space.spaces), "action_space": str(m.action_space)}
    except Exception as e:  # noqa: BLE001 - report, do not fail the report
        S["parameters"]["error"] = repr(e)
    S["telemetry_training"] = telemetry_rows(B["telemetry"])
    S["telemetry_progress"] = telemetry_progress(B)
    # ---- replays
    probe = {}
    for name, hybrid in (("recorded", True), ("standard", False)):
        for suite in SUITES:
            z = load_npz(f"{a.probe}/{name}__{suite}.npz")
            if z is not None:
                lab = circumstances(z)
                probe[f"{name}/{suite}"] = {"agreement": agreement(z, hybrid), "by_circumstance": selection_by(z, lab, hybrid), "availability": availability_information(z) if hybrid else None,
                                            "pre_death": pre_death(z)}
                if hybrid:
                    mask = z["mask"]
                    near = (z["danger"] >= 0) & (z["danger"] <= 3)
                    cl = bit(mask, 6)
                    probe[f"{name}/{suite}"]["clone_availability_by_danger"] = {k: float(cl[m].mean()) if m.any() else None for k, m in (
                        ("ghost 0-3 steps", near), ("ghost 4-6 steps", (z["danger"] >= 4) & (z["danger"] <= 6)), ("ghost 7+ steps", z["danger"] >= 7), ("no dangerous ghost", z["danger"] < 0))}
    S["replay"] = probe
    S["replay_variants"] = variant_table(a.probe)
    S["replay_checkpoints"] = variant_table(a.probe_checkpoints)
    S["replay_rules"] = variant_table(a.probe_rules)
    ck = {}
    for p in sorted(glob.glob(os.path.join(ROOT, a.probe_checkpoints, "*__det_noop30.npz"))):
        key = os.path.basename(p).split("__")[0]
        z = load_npz(os.path.relpath(p, ROOT))
        lab = circumstances(z)
        ck[key] = {"agreement": agreement(z, key.startswith("recorded")), "by_danger": selection_by(z, {"danger": lab["danger"]}, key.startswith("recorded"))["danger"]}
    S["checkpoint_replay"] = ck
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(S, fh, indent=1, default=lambda o: None if o != o else str(o))
    os.makedirs(os.path.join(ROOT, a.figures), exist_ok=True)
    charts(os.path.join(ROOT, a.figures), S, curves, ref, a)
    tables(out_dir, S, curves, ref)
    print(f"wrote {a.out}/summary.json, tables.md and the SVG charts")
    return 0


def charts(out_dir, S, curves, ref, a):
    rel = os.path.relpath(out_dir, ROOT)
    for suite, title in (("det_fixed", "det_fixed (1 game)"), ("sto_fixed", "sto_fixed (30 stochastic games)"), ("det_noop30", "det_noop30 (30 games, 17 distinct starts)")):
        hl = []
        c = ref["pathfinding"][suite]["completion"]
        hl.append(("standalone controller", c, COLORS["controller"]))
        svg_lines(f"{rel}/curve_completion_{suite}.svg", f"First-level completion rate, {title}", "training steps", "completion rate",
                  [("A standard", COLORS["A"], [(c_["timesteps"], c_[suite]["completion"]) for c_ in curves["A"].values()], False),
                   ("B hybrid", COLORS["B"], [(c_["timesteps"], c_[suite]["completion"]) for c_ in curves["B"].values()], False)], ylim=(0, 1.05), hlines=hl)
    for suite in ("det_noop30", "sto_fixed"):
        svg_lines(f"{rel}/curve_fraction_{suite}.svg", f"Pellets eaten on level 1 (mean share), {suite}", "training steps", "share of level-1 pellets",
                  [("A standard", COLORS["A"], [(c_["timesteps"], c_[suite]["first_level_fraction"]) for c_ in curves["A"].values()], False),
                   ("B hybrid", COLORS["B"], [(c_["timesteps"], c_[suite]["first_level_fraction"]) for c_ in curves["B"].values()], False)], ylim=(0.7, 1.02))
    svg_lines(f"{rel}/curve_score_det_noop30.svg", "Game score, det_noop30 (mean of 30 games)", "training steps", "score",
              [("A standard", COLORS["A"], [(c_["timesteps"], c_["det_noop30"]["score_mean"]) for c_ in curves["A"].values()], False),
               ("B hybrid", COLORS["B"], [(c_["timesteps"], c_["det_noop30"]["score_mean"]) for c_ in curves["B"].values()], False)],
              hlines=[("standalone controller", ref["pathfinding"]["det_noop30"]["score_mean"], COLORS["controller"])], ylim=(0, 10500))
    for key, title, ylab in (("clear_rate", "Training episodes that clear level 1 (100k-step windows)", "share of episodes"), ("mean_return", "Training return per episode (speedrun reward, 100k-step windows)", "return"),
                             ("mean_length", "Training episode length (policy decisions, 100k-step windows)", "decisions")):
        svg_lines(f"{rel}/curve_train_{key}.svg", title, "training steps (approx.)", ylab,
                  [(f"{n} {'standard' if n == 'A' else 'hybrid'}", COLORS[n], [((w["from"] + w["to"]) / 2, w[key]) for w in S["training"][n]["windows"]], False) for n in ("A", "B")])
    for key, title in (("rollout/ep_rew_mean", "SB3 rollout/ep_rew_mean (rolling 100 episodes)"), ("train/entropy_loss", "train/entropy_loss (negative policy entropy)"),
                       ("train/explained_variance", "train/explained_variance of the value function")):
        svg_lines(f"{rel}/curve_progress_{key.split('/')[1]}.svg", title, "training steps", key.split("/")[1],
                  [(f"{n} {'standard' if n == 'A' else 'hybrid'}", COLORS[n], progress_series(r, key), False) for n, r in (("A", load_run(RUNS["A"])), ("B", load_run(RUNS["B"])))])
    tp = S["telemetry_progress"]
    labels = [k for k in tp if k != "final"] + ["final"]
    xs = {k: (int(k) if k != "final" else 1_001_472) for k in labels}
    for suite in ("det_noop30", "sto_fixed"):
        svg_lines(f"{rel}/curve_selection_{suite}.svg", f"Share of decisions by type during evaluation, {suite}", "training steps", "share of decisions",
                  [("primitive actions", COLORS["primitive"], [(xs[k], tp[k][suite]["primitive"]) for k in labels], False), ("controller clone (diag_002)", COLORS["clone"], [(xs[k], tp[k][suite]["diag_002@v1"]) for k in labels], False),
                   ("flee within 3 (diag_001)", COLORS["flee"], [(xs[k], tp[k][suite]["diag_001@v1"]) for k in labels], False)], ylim=(0, 1))
    r = S["replay"].get("recorded/det_noop30")
    if r:
        cats = list(r["by_circumstance"]["danger"])
        parts = [("primitive", COLORS["primitive"], [r["by_circumstance"]["danger"][c]["primitive"] for c in cats]), ("flee (diag_001)", COLORS["flee"], [r["by_circumstance"]["danger"][c]["flee"] for c in cats]),
                 ("clone (diag_002)", COLORS["clone"], [r["by_circumstance"]["danger"][c]["clone"] for c in cats])]
        svg_stacked(f"{rel}/bars_selection_by_danger.svg", "Decision type by maze distance to the nearest dangerous ghost (final model, det_noop30)", [c.split(": ")[-1] for c in cats], parts)
        cats = list(r["by_circumstance"]["level_progress"])
        parts = [("primitive", COLORS["primitive"], [r["by_circumstance"]["level_progress"][c]["primitive"] for c in cats]), ("flee (diag_001)", COLORS["flee"], [r["by_circumstance"]["level_progress"][c]["flee"] for c in cats]),
                 ("clone (diag_002)", COLORS["clone"], [r["by_circumstance"]["level_progress"][c]["clone"] for c in cats])]
        svg_stacked(f"{rel}/bars_selection_by_progress.svg", "Decision type by share of the level's pellets eaten (final model, det_noop30)", [c.split(": ")[-1] for c in cats], parts)
    ck = S["checkpoint_replay"]
    if ck:
        xs2 = sorted(int(k.split("_")[1]) for k in ck if k.startswith("recorded"))
        svg_lines(f"{rel}/curve_agreement_with_controller.svg", "Share of executed actions equal to the controller's action (det_noop30 replay)", "training steps", "share of steps",
                  [("B hybrid", COLORS["B"], [(x, ck[f"recorded_{x}"]["agreement"]["executed_equals_controller"]) for x in xs2], False),
                   ("A standard", COLORS["A"], [(x, ck[f"standard_{x}"]["agreement"]["executed_equals_controller"]) for x in xs2 if f"standard_{x}" in ck], False)], ylim=(0, 1))
        svg_lines(f"{rel}/curve_clone_share_near_danger.svg", "Clone selection share when a dangerous ghost is 0-3 steps away vs far (replay)", "training steps", "share of decisions",
                  [("clone share, ghost 0-3 steps", COLORS["clone"], [(x, ck[f"recorded_{x}"]["by_danger"].get("1: 0-3", {}).get("clone")) for x in xs2], False),
                   ("clone share, no dangerous ghost", COLORS["B"], [(x, ck[f"recorded_{x}"]["by_danger"].get("none", {}).get("clone")) for x in xs2], True),
                   ("flee share, ghost 0-3 steps", COLORS["flee"], [(x, ck[f"recorded_{x}"]["by_danger"].get("1: 0-3", {}).get("flee")) for x in xs2], False)], ylim=(0, 1))


def tables(out_dir, S, curves, ref):
    """Markdown tables (the numbers quoted in the report)."""
    o = []
    cfg = S["config"]
    o.append("## T1 Configuration differences\n")
    o.append(md(["key", "A standard", "B hybrid"], [[k, f"`{x}`", f"`{y}`"] for k, x, y in cfg["config_differences"]]))
    o.append(f"Keys compared in `config.json`: {cfg['config_keys_compared']}. Differences in `meta.json` outside the hybrid block: " + (", ".join(f"`{k}` ({x} vs {y})" for k, x, y in cfg["meta_differences"]) or "none") + f". Same `eval_hash`: {cfg['same_eval_hash']}.\n")
    o.append("## T2 Final evaluation (final model, 1,001,472 steps)\n")
    hdr = ["policy / suite", "completed level 1 (95% Wilson interval)", "levels cleared", "score", "level-1 pellet share", "pellets per game (all levels)", "decisions per game", "ticks to first clear", "distinct games (completed)"]
    rows = []
    for s in SUITES:
        rows += [suite_row(f"A standard / {s}", curves["A"]["final"][s]), suite_row(f"B hybrid / {s}", curves["B"]["final"][s])]
        if "pathfinding" in ref:
            rows.append(suite_row(f"standalone controller / {s}", ref["pathfinding"][s]))
        if "random" in ref:
            rows.append(suite_row(f"random actions / {s}", ref["random"][s]))
    o.append(md(hdr, rows))
    o.append("Exact two-sided Fisher tests, A against B (completion): " + "; ".join(f"{s} {v['A'][0]}/{v['A'][1]} vs {v['B'][0]}/{v['B'][1]}, p = {v['p']:.2g}" for s, v in S["fisher"].items()) + ".\n")
    o.append("## T3 Evaluation at every checkpoint\n")
    rows = []
    for lab in curves["A"]:
        for s in SUITES:
            a, b = curves["A"][lab][s], curves["B"][lab][s]
            rows.append([lab, s, f"{a['completed']}/{a['episodes']}", f"{b['completed']}/{b['episodes']}", f"{a['completed_distinct_games']}/{a['distinct_games']}", f"{b['completed_distinct_games']}/{b['distinct_games']}", f"{a['score_mean']:.0f}", f"{b['score_mean']:.0f}", f(a["first_level_fraction"], 3), f(b["first_level_fraction"], 3),
                         f"{a['steps_mean']:.0f}", f"{b['steps_mean']:.0f}", f"{b['first_clear_ticks_mean']:.0f}" if b["first_clear_ticks_mean"] else "-"])
    o.append(md(["checkpoint", "suite", "A completed", "B completed", "A distinct games completed", "B distinct games completed", "A score", "B score", "A pellet share", "B pellet share", "A decisions/game", "B decisions/game", "B ticks to clear"], rows))
    o.append("## T4 Per distinct start in det_noop30 (first level completed?)\n")
    rows = [[r["noop_start"], r["episodes_with_this_start"]] + [("yes" if r[n][0] else "no") + (f" ({r[n][1]})" if r[n][1] else "") for n in ("A", "B", "controller")] for r in S["starts"]]
    o.append(md(["no-op start", "episodes with it", "A", "B", "standalone controller (ticks to clear)"], rows))
    d = S["distinct_start_completion"]
    o.append(f"Distinct starts completed: A {d['A'][0]}/{d['A'][1]}, B {d['B'][0]}/{d['B'][1]}, controller {d['controller'][0]}/{d['controller'][1]}. B against controller: {S['B_vs_controller_distinct']}. "
             f"Ticks to first clear where both completed (n={S['clear_time_paired']['n']}): B {S['clear_time_paired']['B_mean']:.0f}, controller {S['clear_time_paired']['controller_mean']:.0f}; B slower in {S['clear_time_paired']['B_slower_in']}.\n")
    o.append("## T4b Distinct games in det_noop30 (the same game is replayed by every start whose prefix the game's intro absorbs)\n")
    rows = []
    for n in ("A", "B", "controller"):
        for i, g in enumerate(S["games"][n]):
            rows.append([n, i + 1, g["episodes"], ",".join(str(x) for x in g["starts"]), "yes" if g["completed"] else "no", g["levels"], g["score"], g["first_clear_ticks"] or "-"])
    o.append(md(["policy", "game", "episodes", "no-op starts", "level 1 completed", "levels", "score", "ticks to first clear"], rows))
    dg = S["distinct_game_completion"]
    o.append(f"Completed distinct games: A {dg['A'][0]}/{dg['A'][1]}, B {dg['B'][0]}/{dg['B'][1]}, controller {dg['controller'][0]}/{dg['controller'][1]}. Exact two-sided Fisher on distinct games: A vs B p = {S['distinct_game_fisher_A_vs_B']:.2g}; B vs controller p = {S['distinct_game_fisher_B_vs_controller']:.2g}.\n")
    o.append("## T5 Training episodes (100k-step windows, approximate step axis)\n")
    rows = []
    for wa, wb in zip(S["training"]["A"]["windows"], S["training"]["B"]["windows"]):
        rows.append([f"{wa['from'] // 1000}k-{wa['to'] // 1000}k", wa["episodes"], pct(wa["clear_rate"], 1), f(wa["mean_return"], 0), f(wa["mean_length"], 0), wb["episodes"], pct(wb["clear_rate"], 1), f(wb["mean_return"], 0), f(wb["mean_length"], 0), wb["multi_level"]])
    o.append(md(["window", "A episodes", "A clear rate", "A return", "A length", "B episodes", "B clear rate", "B return", "B length", "B 2+ levels"], rows))
    o.append(f"Episodes clearing level 1 in training: A {S['training']['A']['clears']} of {S['training']['A']['episodes']}, B {S['training']['B']['clears']} of {S['training']['B']['episodes']}. First recorded clear at about step {S['training']['A']['first_clear_step']} (A) and {S['training']['B']['first_clear_step']} (B).\n")
    o.append("## T6 Computational cost\n")
    c = S["cost"]
    o.append(md(["", "A standard", "B hybrid", "B / A"], [[k, f(c["A"][k], 1), f(c["B"][k], 1), f(c["B"][k] / c["A"][k], 2) if c["A"][k] and c["B"][k] else "-"] for k in ("wall_seconds", "train_seconds", "eval_seconds", "steps_per_second", "steps_per_second_excluding_eval")] +
               [["skill interpreter steps per decision", "-", f(c["B"]["interpreter_steps_per_decision"], 0), "-"]]))
    p = S["parameters"]
    if "A" in p:
        o.append(f"Policy parameters: A {p['A']['total']:,}, B {p['B']['total']:,}; action head A {p['A']['action_head']}, B {p['B']['action_head']}; observation keys identical: {p['A']['observation_keys'] == p['B']['observation_keys']}.\n")
    t = S["telemetry_training"]
    o.append("## T7 Action use over the whole training run (stochastic policy, 8 environments)\n")
    names = [n for n in ("noop", "up", "down", "left", "right", "diag_001@v1", "diag_002@v1")]
    o.append(md(["action", "chosen share", "available share", "chosen share when available"], [[n, pct(t[n], 1), pct(t["available"][n], 1), pct(t["chosen_when_available"][n], 1)] for n in names]))
    o.append(f"Skills chosen in {pct(t['primitive'] and 1 - t['primitive'], 1)} of decisions. Skill runs: {t['skill_runs']:,}; mean run length {t['mean_run']:.2f}, longest {t['max_run']}; re-selection when still available {pct(t['reselect'], 1)}; histogram {t['histogram']}; per skill {json.dumps({k: {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items()} for k, v in t['per_skill'].items()})}.\n")
    o.append("## T8 Action use and commitment at each evaluation checkpoint\n")
    rows = []
    for lab, suites in S["telemetry_progress"].items():
        for s in SUITES:
            x = suites[s]
            rows.append([lab, s, x["steps"], pct(x["primitive"], 1), pct(x["diag_001@v1"], 1), pct(x["diag_002@v1"], 1), pct(x["available"]["diag_001@v1"], 1), pct(x["available"]["diag_002@v1"], 1), f(x["mean_run"], 2), x["max_run"], pct(x["reselect"], 0)])
    o.append(md(["checkpoint", "suite", "decisions", "primitive", "flee", "clone", "flee available", "clone available", "mean run", "max run", "re-select"], rows))
    if S["replay"]:
        o.append("## T9 Replay: agreement with the controller and policy confidence\n")
        rows = []
        for key, r in S["replay"].items():
            g = r["agreement"]
            rows.append([key, g["steps"], pct(g["executed_equals_controller"], 1), pct(g["chance_if_uniform_over_legal"], 1), pct(g.get("share_clone"), 1), pct(g.get("share_flee"), 1), pct(g.get("primitive_equals_controller"), 1),
                         pct(g["clone_equals_controller_when_available"], 1), f(g["mean_entropy_nats"], 2), pct(g["top_probability_above_0.9"], 0)])
        o.append(md(["replay", "steps", "executed = controller action", "chance (uniform legal)", "clone chosen", "flee chosen", "primitive = controller action", "clone = controller (when available)", "mean entropy (nats)", "top prob > 0.9"], rows))
        for key in ("recorded/det_noop30", "recorded/sto_fixed"):
            if key in S["replay"]:
                g = S["replay"][key]["agreement"]
                o.append(f"`{key}`: executed action equals the controller's action via {json.dumps({k: round(v, 3) for k, v in g['steps_executed_equal_controller_via'].items()})}. Primitive choices equal the clone's action on {pct(g['primitive_equals_clone_when_clone_available'], 1)} of the steps where the clone was available.\n")
        for key in ("recorded/det_noop30", "standard/det_noop30"):
            if key in S["replay"]:
                o.append(f"## T10 `{key}`: decisions by circumstance\n")
                for cname, rows_ in S["replay"][key]["by_circumstance"].items():
                    o.append(f"**{cname}**\n")
                    o.append(md(["bin", "steps", "share of steps", "primitive", "flee", "clone", "executed = controller action"],
                                [[v, r_["steps"], pct(r_["share"], 1), pct(r_["primitive"], 1), pct(r_["flee"], 1) if r_["flee"] is not None else "-", pct(r_["clone"], 1) if r_["clone"] is not None else "-", pct(r_["executed_equals_controller"], 1)] for v, r_ in rows_.items()]))
        av = S["replay"].get("recorded/det_noop30", {}).get("availability")
        if av:
            o.append("## T11 What the skill availability masks reveal\n")
            labels = {"flee_available": "flee skill available", "danger_within_3": "a dangerous ghost within 3 maze steps", "flee_available_given_danger_within_3": "flee available, given a ghost within 3 steps",
                      "danger_within_3_given_flee_available": "ghost within 3 steps, given flee available", "clone_unavailable": "clone skill silent or masked",
                      "clone_unavailable_because_no_action": "clone silent (returns no action)", "clone_unavailable_because_masked": "clone's action masked by the primitive mask"}
            o.append(md(["quantity", "share of decisions"], [[labels.get(k, k), pct(v, 2) if isinstance(v, float) else v] for k, v in av.items()]))
    for key in ("recorded/det_noop30", "recorded/sto_fixed", "standard/det_noop30"):
        if key in S["replay"] and "pre_death" in S["replay"][key]:
            if key == "recorded/det_noop30":
                o.append("## T14 Decisions in the 10 steps before a life is lost\n")
            pdth = S["replay"][key]["pre_death"]
            o.append(f"`{key}`: {pdth['lives_lost']} lives lost.\n")
            o.append(md(["decisions", "steps", "primitive", "flee", "clone", "clone available", "clone chosen when available", "executed = controller action", "mean distance to nearest dangerous ghost"],
                        [[lab, r_["steps"], pct(r_["primitive"], 1), pct(r_["flee"], 1), pct(r_["clone"], 1), pct(r_["clone_available"], 1) if key.startswith("recorded") else "-",
                          pct(r_["clone_chosen_when_available"], 1) if key.startswith("recorded") else "-", pct(r_["executed_equals_controller"], 1), f(r_["mean_danger_distance"], 1)]
                         for lab, r_ in (("10 steps before a life is lost", pdth["before_a_life_is_lost"]), ("other steps, ghost within 6", pdth["other_steps_with_ghost_within_6"]), ("all steps, ghost within 6", pdth["all_steps_with_ghost_within_6"]))]))
    if "recorded/det_noop30" in S["replay"] and "clone_availability_by_danger" in S["replay"]["recorded/det_noop30"]:
        o.append("Clone availability by distance to danger (recorded/det_noop30): " + ", ".join(f"{k} {pct(v, 1)}" for k, v in S["replay"]["recorded/det_noop30"]["clone_availability_by_danger"].items()) + ".\n")
    if S["replay_variants"]:
        o.append("## T12 Reliance probe: the frozen policy with skill actions masked at inference\n")
        rows = []
        for key, v in S["replay_variants"].items():
            s_ = v["stats"]
            rows.append([key, f"{s_['completed']}/{s_['episodes']}", f"{s_['distinct_starts']}", f(s_["levels_mean"]), f"{s_['score_mean']:.0f}", f"{s_['steps_mean']:.0f}", f"{s_['first_clear_ticks_mean']:.0f}" if s_["first_clear_ticks_mean"] else "-", "-" if v["reproduces"] is None else str(v["reproduces"])])
        o.append(md(["variant / suite", "completed", "distinct no-op starts", "levels", "score", "decisions per game", "ticks to clear", "reproduces recorded"], rows))
        o.append("Distinct games (completed): " + "; ".join(f"{k} {v['stats']['distinct_games']} ({v['stats']['completed_distinct_games']})" for k, v in S["replay_variants"].items()) + ".\n")
    if S["replay_rules"]:
        o.append("## T12b Model-free reference policies on the same suites\n")
        rows = []
        for key, v in S["replay_rules"].items():
            s_ = v["stats"]
            rows.append([key, f"{s_['completed']}/{s_['episodes']} ({pct(s_['completion'])})", f"{s_['completed_distinct_games']}/{s_['distinct_games']}", f(s_["levels_mean"]), f"{s_['score_mean']:.0f}", f"{s_['steps_mean']:.0f}",
                         f"{s_['first_clear_ticks_mean']:.0f}" if s_["first_clear_ticks_mean"] else "-", "-" if v["reproduces"] is None else str(v["reproduces"])])
        o.append(md(["policy / suite", "completed", "distinct games completed", "levels", "score", "decisions per game", "ticks to first clear", "reproduces recorded reference"], rows))
    if S["checkpoint_replay"]:
        o.append("## T13 Checkpoint replays (det_noop30): training progression of controller agreement and clone use\n")
        rows = []
        for key, r in sorted(S["checkpoint_replay"].items(), key=lambda kv: (kv[0].split("_")[0], int(kv[0].split("_")[1]))):
            g = r["agreement"]
            rows.append([key, pct(g["executed_equals_controller"], 1), pct(g.get("share_clone"), 1), pct(g.get("share_flee"), 1), pct(r["by_danger"].get("1: 0-3", {}).get("clone"), 1) if r["by_danger"].get("1: 0-3") else "-",
                         pct(r["by_danger"].get("none", {}).get("clone"), 1) if r["by_danger"].get("none") else "-", pct(g.get("primitive_equals_controller"), 1)])
        o.append(md(["checkpoint", "executed = controller", "clone chosen", "flee chosen", "clone chosen, ghost 0-3 steps", "clone chosen, no dangerous ghost", "primitive = controller"], rows))
    with open(os.path.join(out_dir, "tables.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(o))


if __name__ == "__main__":
    raise SystemExit(main())
