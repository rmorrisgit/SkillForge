"""Cross-pool replication and commit-alignment tables from the feasibility JSON files (no evaluation is run).

    python -m diagnostics.feasibility_pools runs/diagnostics/feasibility_phase1.json runs/diagnostics/feasibility_pool9031.json runs/diagnostics/feasibility_pool9032.json
"""
import json
import os
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMMITS = ("1", "5", "20")


def load(p):
    return json.load(open(os.path.join(ROOT, p), encoding="utf-8"))


def cell(r, c, ref="speedrun_ppo"):
    return (((r.get("pcf") or {}).get("references") or {}).get(ref, {}).get("cells", {}).get(c, {}).get("policy", {}).get("240"))


def gate_pass(r, c):
    return bool(r.get("gate_pass", {}).get(c)) and bool(r["dev"]["passed"])


def spearman(xs, ys):
    def rank(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        out = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                out[order[k]] = (i + j) / 2
            i = j + 1
        return out
    rx, ry = rank(xs), rank(ys)
    mx, my = statistics.fmean(rx), statistics.fmean(ry)
    sxx, syy = sum((x - mx) ** 2 for x in rx), sum((y - my) ** 2 for y in ry)
    return sum((x - mx) * (y - my) for x, y in zip(rx, ry)) / (sxx * syy) ** 0.5 if sxx and syy else float("nan")


def main(argv=None):
    files = (argv if argv is not None else sys.argv[1:]) or ["runs/diagnostics/feasibility_phase1.json"]
    pools = [load(f) for f in files]
    names = [n for n in pools[0]["skills"]]
    for p in pools[1:]:
        for n in p["skills"]:
            if n not in names:
                names.append(n)
    print("pools (dev_seed): " + ", ".join(str(p["dev_seed"]) for p in pools))
    print("\n== A. commit-20 net benefit (lower bound) on speedrun_ppo per development pool; PASS = every dev requirement incl. all three references passes at the gate commit")
    print(f"{'skill':34s} " + " ".join(f"{'pool ' + str(p['dev_seed']):>26s}" for p in pools))
    for n in names:
        row = []
        for p in pools:
            r = p["skills"].get(n)
            x = cell(r, "20") if r else None
            row.append("-" if not r else ("n/a" if not x else f"{x['net']:+.2f} ({x['net_lb']:+.2f}) {'PASS' if gate_pass(r, '20') else 'fail'}"))
        print(f"{n:34s} " + " ".join(f"{c:>26s}" for c in row))
    print("\n== B. same, for commit 1 (the hybrid wrapper's semantics) and commit 5")
    for c in ("1", "5"):
        print(f"commit {c}:")
        for n in names:
            row = []
            for p in pools:
                r = p["skills"].get(n)
                x = cell(r, c) if r else None
                row.append("-" if not r else ("n/a" if not x else f"{x['net']:+.2f} ({x['net_lb']:+.2f}) {'PASS' if gate_pass(r, c) else 'fail'}"))
            print(f"  {n:34s} " + " ".join(f"{v:>26s}" for v in row))
    print("\n== C. commit alignment over all (skill, pool) pairs with a counterfactual: does the 20-step result predict the 1-step result?")
    pairs = []
    for p in pools:
        for n, r in p["skills"].items():
            x1, x5, x20 = cell(r, "1"), cell(r, "5"), cell(r, "20")
            if x1 and x5 and x20:
                pairs.append((n, p["dev_seed"], x1["net"], x5["net"], x20["net"], x1["net_lb"], x20["net_lb"]))
    for a, b, label in ((2, 4, "commit 1 vs commit 20"), (2, 3, "commit 1 vs commit 5"), (3, 4, "commit 5 vs commit 20")):
        xs, ys = [q[a] for q in pairs], [q[b] for q in pairs]
        same = sum((x > 0) == (y > 0) for x, y in zip(xs, ys))
        print(f"{label}: n={len(pairs)} Spearman {spearman(xs, ys):+.2f}, sign agreement {same}/{len(pairs)}, mean |net| {statistics.fmean(abs(x) for x in xs):.3f} vs {statistics.fmean(abs(y) for y in ys):.3f}")
    flips = [(q[0], q[1], q[2], q[4]) for q in pairs if (q[2] > 0.03) != (q[4] > 0.03) and abs(q[2] - q[4]) > 0.05]
    print("pairs where commit 1 and commit 20 disagree about benefit (threshold +0.03, difference > 0.05):")
    for n, s, a1, a20 in flips:
        print(f"  {n:34s} pool {s}: commit 1 {a1:+.2f}, commit 20 {a20:+.2f}")
    print("\ngate decision by commit (a skill counts as 'passing' when it passes on that pool):")
    for c in COMMITS:
        passing = [(n, p["dev_seed"]) for p in pools for n, r in p["skills"].items() if r.get("pcf") and gate_pass(r, c)]
        print(f"  commit {c}: " + (", ".join(f"{n}@{s}" for n, s in passing) or "none"))


if __name__ == "__main__":
    main()
