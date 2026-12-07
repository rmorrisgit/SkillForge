"""Death / remaining-pellet diagnostic for trained checkpoints (read-only; writes only the report).

    python -m skillforge.diagnose --run runs/ppo_s2_features_v2/standard/seed1 --run ... --checkpoint 800000 \\
        [--suites det_fixed sto_fixed det_noop30] [--monitor-root runs] [--out report.md]

Re-plays the evaluation protocol exactly (skillforge.replay.play) while reading the raw game observation at every
step. Per episode: deaths (location, pellets remaining, nearest dangerous ghost, whether a remaining pellet was
inside the 11x11 features_v2 window), power-pill use (ghosts eaten per pill), revisits of visited tiles and the
pellets left at the end. Every episode is verified against the stored evaluation record. It also scans the training
Monitor logs under --monitor-root for level completions."""
import argparse, csv, glob, json, os, statistics, sys, time
from collections import Counter

import numpy as np

from skillforge import replay as rp

R = 5                                               # features_v2 window radius
GHOSTS = ["Blinky", "Pinky", "Inky", "Clyde"]


def tile(x, y):
    return int(x) // 8, int(y) // 8 - 3             # (col, row)


def wrap_dx(dx):
    dx = abs(dx) % 28
    return min(dx, 28 - dx)


def pellets(raw):
    t = raw["tiles"]
    return {(int(c), int(r)) for r, c in zip(*np.nonzero((t == 2) | (t == 3)))}


class Observer:
    """Per-step hook for replay.play; collects one record per episode."""

    def __init__(self):
        self.episodes, self._index, self._ep = [], -1, None

    def _start(self, raw, info):
        self._ep = {"deaths": [], "pills": [], "moves": 0, "revisits": 0, "level_clears": 0, "lives": int(raw["stats"][1]),
                    "level": info["level"], "visited": set(), "last_tile": None}

    def __call__(self, index, prev, action, info, cur):
        if index != self._index:
            self._index = index
            self._start(prev, info)
        ep, p = self._ep, prev["pacman"]
        if info["lives"] < ep["lives"]:
            pc, pr = tile(p[0], p[1])
            left = pellets(prev)
            danger = [(abs(tile(g[0], g[1])[1] - pr) + wrap_dx(tile(g[0], g[1])[0] - pc), i, int(g[3]))
                      for i, g in enumerate(prev["ghosts"]) if int(g[3]) in (1, 2)]
            ep["deaths"].append({
                "tile": (pc, pr), "left": len(left), "ghost": min(danger) if danger else None,
                "in_window": sum(1 for c, r in left if abs(r - pr) <= R and wrap_dx(c - pc) <= R),
                "nearest_pellet": min((abs(r - pr) + wrap_dx(c - pc) for c, r in left), default=None),
                "states": sorted(int(g[3]) for g in prev["ghosts"])})
        ep["lives"] = info["lives"]
        if info["level"] > ep["level"]:
            ep["level_clears"] += 1
            ep["level"] = info["level"]
            ep["visited"] = set()
        if cur is not None:
            before, after = int((prev["tiles"] == 3).sum()), int((cur["tiles"] == 3).sum())
            eaten = sum(1 for a, b in zip(prev["ghosts"], cur["ghosts"]) if int(a[3]) == 3 and int(b[3]) == 4)
            if after < before:
                ep["pills"].append({"ghosts_eaten": 0})
            if eaten and ep["pills"]:
                ep["pills"][-1]["ghosts_eaten"] += eaten
            t = tile(cur["pacman"][0], cur["pacman"][1])
            if t != ep["last_tile"]:
                ep["moves"] += 1
                ep["revisits"] += t in ep["visited"]
                ep["visited"].add(t)
                ep["last_tile"] = t
        else:                                            # last step of the episode: prev is the final observation
            ep["left"] = sorted(pellets(prev))
            ep["pills_left"] = int((prev["tiles"] == 3).sum())
            self.episodes.append(ep)


def diagnose_run(run_dir, checkpoint, suite):
    """Returns (episodes, identical_to_stored_evaluation)."""
    obs = Observer()
    played, _ = rp.play(run_dir, checkpoint, suite, hook=obs)
    stored = json.load(open(rp.eval_record_path(run_dir, checkpoint)))["suites"][suite]["episodes"]
    keys = ("score", "dots_eaten_final_level", "steps", "deaths", "noop_start")
    ok = len(played) == len(stored) and all(
        tuple(e["metrics"][k] for k in keys) == tuple(s[k] for k in keys) for e, s in zip(played, stored))
    for o, e in zip(obs.episodes, played):
        o.update(score=e["metrics"]["score"], dots=e["metrics"]["dots_eaten_final_level"], steps=e["metrics"]["steps"])
    return obs.episodes, ok


def heatmap(counts, walls, n):
    rows = []
    for r in range(31):
        rows.append("".join("#" if walls[r, c] else ("." if counts.get((c, r), 0) == 0 else str(min(9, 1 + 9 * counts[(c, r)] // max(n, 1))))
                            for c in range(28)))
    return "\n".join(rows)


def scan_monitors(root):
    total, cleared = 0, []
    for path in glob.glob(os.path.join(root, "*", "standard", "*", "monitor", "*.monitor.csv")):
        with open(path) as f:
            next(f)
            for row in csv.DictReader(f):
                total += 1
                if int(float(row["level"])) > 0:
                    cleared.append((os.path.relpath(path, root), row["score"], row["level"], row["t"]))
    return total, cleared


def report(runs, checkpoint, suites, monitor_root):
    from pacman_gym import PacmanEnv
    e = PacmanEnv()
    o, _ = e.reset()
    walls = np.isin(o["tiles"], (1, 4))
    e.close()
    L = [f"# Death and remaining-pellet diagnostic ({checkpoint} checkpoints)\n"]
    allep = []
    for run in runs:
        label = os.path.basename(run.rstrip("/\\"))
        for sn in suites:
            eps, ok = diagnose_run(run, checkpoint, sn)
            for ep in eps:
                ep.update(run=label, suite=sn)
            allep += eps
            L.append(f"- {label} {sn}: {len(eps)} episodes replayed; identical to recorded evaluation: {ok}")
    L.append("\n## Summary per run and suite\n")
    L.append("| Run | Suite | eps | pellets eaten mean (max) | pellets left mean | deaths with no pellet in window | "
             "nearest remaining pellet at death (mean tiles) | pills / episode | ghosts eaten per pill | revisit share | level clears |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for run in runs:
        label = os.path.basename(run.rstrip("/\\"))
        for sn in suites:
            es = [e for e in allep if e["run"] == label and e["suite"] == sn]
            d = [x for e in es for x in e["deaths"]]
            pills = [p for e in es for p in e["pills"]]
            near = [x["nearest_pellet"] for x in d if x["nearest_pellet"] is not None]
            L.append(f"| {label} | {sn} | {len(es)} | {statistics.fmean(e['dots'] for e in es):.0f} ({max(e['dots'] for e in es)}) | "
                     f"{statistics.fmean(len(e['left']) for e in es):.0f} | {sum(x['in_window'] == 0 for x in d)}/{len(d)} | "
                     f"{(statistics.fmean(near) if near else float('nan')):.1f} | {statistics.fmean(len(e['pills']) for e in es):.2f} | "
                     f"{(statistics.fmean(p['ghosts_eaten'] for p in pills) if pills else 0):.2f} | "
                     f"{statistics.fmean(e['revisits'] / max(e['moves'], 1) for e in es):.2f} | {sum(e['level_clears'] for e in es)} |")
    deaths = [(x, e) for e in allep for x in e["deaths"]]
    L.append("\n## Deaths (all replayed episodes)\n")
    by_order = {}
    for e in allep:
        for i, x in enumerate(e["deaths"]):
            by_order.setdefault(i + 1, []).append(x)
    L.append("| Death # | count | pellets remaining (mean, min-max) | remaining in window (mean) | none in window | "
             "nearest dangerous ghost (mean tiles) | killer chase / scatter |")
    L.append("|---|---|---|---|---|---|---|")
    for k, xs in sorted(by_order.items()):
        gd = [x["ghost"][0] for x in xs if x["ghost"]]
        st = Counter(x["ghost"][2] for x in xs if x["ghost"])
        L.append(f"| {k} | {len(xs)} | {statistics.fmean(x['left'] for x in xs):.0f} ({min(x['left'] for x in xs)}-{max(x['left'] for x in xs)}) | "
                 f"{statistics.fmean(x['in_window'] for x in xs):.1f} | {sum(x['in_window'] == 0 for x in xs)} | "
                 f"{(statistics.fmean(gd) if gd else float('nan')):.1f} | {st.get(1, 0)} / {st.get(2, 0)} |")
    killers = Counter(GHOSTS[x["ghost"][1]] for x, _ in deaths if x["ghost"])
    L.append(f"\nNearest dangerous ghost at death (likely killer): {dict(killers)}; deaths with none nearby: "
             f"{sum(1 for x, _ in deaths if not x['ghost'])}")
    L.append(f"Most common death tiles (col, row): {Counter(x['tile'] for x, _ in deaths).most_common(8)}")
    left = Counter(t for e in allep for t in e["left"])
    n = len(allep)
    L.append("\n## Pellets left at game over: frequency over all replayed episodes\n")
    L.append(f"Digit = share of episodes with the pellet still there (1 = <10%, 9 = >=90%); '.' never left; '#' wall. n = {n}.\n")
    L.append("```\n" + heatmap(left, walls, n) + "\n```")
    L.append(f"Most frequently remaining pellets (col, row): {left.most_common(12)}")
    quad = Counter(("upper" if r < 15 else "lower") + "-" + ("left" if c < 14 else "right") for e in allep for c, r in e["left"])
    L.append(f"Remaining pellets by quadrant (summed over episodes): {dict(quad)}")
    L.append(f"Power pills uneaten at game over: mean {statistics.fmean(e['pills_left'] for e in allep):.2f} of 4")
    if monitor_root:
        total, cleared = scan_monitors(monitor_root)
        L.append("\n## Training episodes (Monitor logs) that cleared a level\n")
        L.append(f"Training episodes scanned: {total}; ending at level >= 1: {len(cleared)}")
        L += [f"- {c}" for c in cleared[:20]]
    return "\n".join(L) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", action="append", required=True)
    p.add_argument("--checkpoint", default="final")
    p.add_argument("--suites", nargs="+", default=["det_fixed", "sto_fixed", "det_noop30"])
    p.add_argument("--monitor-root", default=None, help="e.g. runs; scans training Monitor logs for level completions")
    p.add_argument("--out", default=None, help="report path (default runs/_logs/diagnose_<time>.md); never overwritten")
    a = p.parse_args(argv)
    ck = None if a.checkpoint == "final" else int(a.checkpoint)
    text = report(a.run, a.checkpoint if ck is None else ck, a.suites, a.monitor_root)
    out = a.out or os.path.join(rp.ROOT, "runs", "_logs", f"diagnose_{time.strftime('%Y%m%d_%H%M%S')}.md")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    open(out, "x").write(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
