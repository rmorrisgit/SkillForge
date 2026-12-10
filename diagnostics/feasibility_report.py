"""Tables from runs/diagnostics/feasibility_phase1.json (written by diagnostics.feasibility). No evaluation is run."""
import argparse
import json
import os
import statistics

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMMITS = ("1", "5", "20")
REFS = ("speedrun_ppo", "speedrun_ent001_ppo", "score_ppo")


def f(v, nd=3, sign=True):
    if v is None:
        return "n/a"
    return (f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="runs/diagnostics/feasibility_phase1.json")
    a = ap.parse_args(argv)
    d = json.load(open(os.path.join(ROOT, a.inp), encoding="utf-8"))
    sk = d["skills"]
    print(f"protocol hash {d['protocol_hash']} (frozen), exploratory commits {d['exploratory_commits']}, dev pool seed {d['dev_seed']}\n")

    print("== 1. dev behaviour and primary-reference counterfactual by commit (speedrun_ppo, checkpoint 240; net = share better - share worse; lb = one-sided 95% lower bound)")
    print(f"{'skill':34s} {'kind':10s} {'dev':5s} {'effect':>7s} {'situat':>6s} {'branch/eps':>10s} | " + " | ".join(f'commit {c}: net (lb) deaths_ub pellets_lb' for c in COMMITS))
    for name, r in sk.items():
        dev = r.get("dev", {})
        head = f"{name:34s} {r['kind']:10s} {'PASS' if dev.get('passed') else 'fail':5s} {f(dev.get('mean_effect'), 2):>7s} {str(dev.get('situation_states', '')):>6s} "
        if "pcf" not in r:
            print(head + f"{'-':>10s} | " + r.get("pcf_skipped", "not evaluated"))
            continue
        p = r["pcf"]["references"]["speedrun_ppo"]
        cells = []
        for c in COMMITS:
            x = p["cells"].get(c, {}).get("policy", {}).get("240")
            cells.append(f"{f(x['net'], 2)} ({f(x['net_lb'], 2)}) {f(x['death_ub'], 2)} {f(x['pellet_lb'], 1)}" if x else "n/a")
        print(head + f"{p['branched']:>4d}/{p['episodes']:<5d} | " + " | ".join(cells))

    print("\n== 2. protocol requirements evaluated as if the gate commit were 1 / 5 / 20 (all three references; behaviour requirements of the dev stage included)")
    print(f"{'skill':34s} " + " ".join(f"c{c:>2s}" for c in COMMITS) + "   failed counterfactual requirements at the frozen gate (commit 20)")
    for name, r in sk.items():
        if "gate_requirements" not in r:
            continue
        marks = []
        for c in COMMITS:
            reqs = r["gate_requirements"][c]
            ok = all(x["passed"] for x in reqs) and r["dev"]["passed"]
            marks.append("PASS" if ok else f"{sum(not x['passed'] for x in reqs)}F ")
        print(f"{name:34s} " + " ".join(f"{m:>4s}" for m in marks) + "   " + ", ".join(x["name"] for x in r["gate_requirements"]["20"] if not x["passed"]))

    print("\n== 3. which requirement limits (count of failures among skills that ran a counterfactual)")
    for c in COMMITS:
        counts = {}
        n = 0
        for r in sk.values():
            if "gate_requirements" not in r:
                continue
            n += 1
            for x in r["gate_requirements"][c]:
                counts[x["name"]] = counts.get(x["name"], 0) + (not x["passed"])
        print(f"commit {c} (n={n}): " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items(), key=lambda kv: -kv[1]) if v))

    print("\n== 4. across reference policies (commit 20 net benefit, lb, branched states; checkpoint 240)")
    print(f"{'skill':34s} " + " ".join(f"{ref:>34s}" for ref in REFS))
    for name, r in sk.items():
        if "pcf" not in r:
            continue
        cells = []
        for ref in REFS:
            p = r["pcf"]["references"][ref]
            x = p["cells"].get("20", {}).get("policy", {}).get("240")
            cells.append(f"{f(x['net'], 2)} ({f(x['net_lb'], 2)}) n={p['branched']}" if x else "n/a")
        print(f"{name:34s} " + " ".join(f"{c:>34s}" for c in cells))

    print("\n== 5. net benefit over time (speedrun_ppo, commit 20): checkpoints 20 / 60 / 120 / 240, and vs a random sequence of the same length (checkpoint 240)")
    for name, r in sk.items():
        if "pcf" not in r:
            continue
        p = r["pcf"]["references"]["speedrun_ppo"]
        cp = p["cells"].get("20", {}).get("policy", {})
        rnd = p["cells"].get("20", {}).get("random_legal", {}).get("240")
        print(f"{name:34s} " + " / ".join(f(cp[k]['net'], 2) if cp.get(k) else 'n/a' for k in ('20', '60', '120', '240')) + f"   vs random {f(rnd['net'], 2) if rnd else 'n/a'}")

    print("\n== 6. split-half consistency (games split in two halves; commit 20 net benefit of each half, speedrun_ppo)")
    for name, r in sk.items():
        if "pcf" not in r:
            continue
        h = r["pcf"]["references"]["speedrun_ppo"]["halves"]
        v = [(h[k]["20"] or {}).get("net") for k in ("0", "1")]
        print(f"{name:34s} half0 {f(v[0], 2)} (n={h['0']['branched']})  half1 {f(v[1], 2)} (n={h['1']['branched']})")

    print("\n== 7. short-term behaviour versus longer-term benefit")
    xs = [(r["dev"]["mean_effect"], r["pcf"]["references"]["speedrun_ppo"]["cells"]["20"]["policy"]["240"]["net"]) for r in sk.values()
          if "pcf" in r and r["dev"].get("mean_effect") is not None and r["pcf"]["references"]["speedrun_ppo"]["cells"].get("20")]
    if len(xs) > 2:
        mx, my = statistics.fmean(x for x, _ in xs), statistics.fmean(y for _, y in xs)
        sxx = sum((x - mx) ** 2 for x, _ in xs)
        syy = sum((y - my) ** 2 for _, y in xs)
        sxy = sum((x - mx) * (y - my) for x, y in xs)
        print(f"Pearson r between dev mean effect and commit-20 net benefit over {len(xs)} skills: {sxy / (sxx * syy) ** 0.5:+.2f}")
    for name, r in sk.items():
        if "pcf" in r and r["dev"].get("passed"):
            x = r["pcf"]["references"]["speedrun_ppo"]["cells"]["20"]["policy"]["240"]
            print(f"  dev-passing {name:34s} commit-20 net {f(x['net'], 2)} (lb {f(x['net_lb'], 2)})")


if __name__ == "__main__":
    main()
