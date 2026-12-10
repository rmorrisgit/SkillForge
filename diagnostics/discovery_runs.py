"""D5/D6: what the recorded real-LLM discovery runs did, measured from their own files (no model call).

    python -m diagnostics.discovery_runs

Per run: objectives chosen, how many candidates there were, how many behaved differently on 400 fixed development states (behaviour
fingerprint, evaluator.behaviour_fingerprint), and what happened at each revision: duplicate code, same behaviour as an earlier candidate,
better or worse than the best so far (evaluator.rank_key). Runs are grouped by whether a critic review preceded the revision, which is the
only place where critic involvement varies in the recorded data (round 0 has no critic input). This is observational, not a causal
comparison of critic against no critic."""
import collections
import glob
import json
import os

from skillforge.discovery.config import resolve
from skillforge.discovery.evaluator import SkillEvaluator, behaviour_fingerprint, rank_key
from skillforge.skills.runtime import compile_skill


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main():
    cfg = resolve({})
    ev = SkillEvaluator(cfg)
    dev = ev.dev()
    runs = collections.defaultdict(list)
    for cp in glob.glob("runs/**/candidates/*/candidate.json", recursive=True):
        runs[os.path.dirname(os.path.dirname(cp))].append(cp)
    report, totals = [], collections.Counter()
    objectives = collections.Counter()
    for rdir, cps in sorted(runs.items()):
        cands = []
        for cp in cps:
            d = os.path.dirname(cp)
            c = load(cp)
            c["dir"] = d
            c.setdefault("revision", max(c.get("version", 1) - 1, 0))
            c["source"] = open(os.path.join(d, "skill.py"), encoding="utf-8").read() if os.path.exists(os.path.join(d, "skill.py")) else None
            c["report"] = load(os.path.join(d, "evaluation.json")) if os.path.exists(os.path.join(d, "evaluation.json")) else None
            c["critique"] = load(os.path.join(d, "critique.json")) if os.path.exists(os.path.join(d, "critique.json")) else None
            cands.append(c)
        cands.sort(key=lambda c: c.get("version", 0))
        origin = load(os.path.join(os.path.dirname(rdir), "run.json")) if os.path.exists(os.path.join(os.path.dirname(rdir), "run.json")) else {}
        run_json = os.path.join(os.path.dirname(rdir), "run.json")
        meta = load(run_json) if os.path.exists(run_json) else {}
        fp_seen, best, best_rank = {}, None, None
        events = []
        for c in cands:
            if c["report"] is None:
                events.append((c["revision"], "no_evaluation:" + str(c.get("outcome"))))
                continue
            obj = c["report"]["objective"]
            objectives[f"{obj['situation']}/{obj['metric']}"] += 1
            fp = None
            if c["source"]:
                try:
                    sk = compile_skill(c["source"])
                    outs = [(lambda r: (r.action, r.error_kind))(sk.run(ev._state(s), 20000)) for s in dev]
                    fp = behaviour_fingerprint(outs)
                except Exception:
                    fp = None
            rk = rank_key(c["report"])
            kind = "first"
            if best_rank is not None:
                if fp is not None and fp in fp_seen:
                    kind = "same_behaviour_as_earlier"
                elif rk > best_rank:
                    kind = "improved_best"
                elif rk == best_rank:
                    kind = "tied_best"
                else:
                    kind = "worse_than_best"
            if fp is not None:
                fp_seen.setdefault(fp, c.get("version", 0))
            if best_rank is None or rk > best_rank:
                best, best_rank = c, rk
            events.append((c["revision"], kind))
        n_eval = sum(1 for c in cands if c["report"])
        info = {"run": rdir.replace("\\", "/"), "backend": (meta.get("backend")), "model": (meta.get("agents", {}).get("programmer", {}) or {}).get("model"),
                "candidates": len(cands), "evaluated": n_eval, "distinct_behaviours": len(fp_seen),
                "duplicate_code": sum(1 for c in cands if c.get("outcome") == "duplicate"),
                "critic_verdicts": dict(collections.Counter((c["critique"] or {}).get("verdict") for c in cands if c["critique"])),
                "events": dict(collections.Counter(("revision0" if r == 0 else "after_critic_review") + ":" + k for r, k in events)),
                "best_last_stage": best["report"]["last_stage"] if best else None, "accepted": any(c.get("outcome") == "accepted" for c in cands)}
        report.append(info)
        for k, v in info["events"].items():
            totals[k] += v
    print(f"{len(report)} recorded runs\n")
    for r in report:
        print(f"{r['run'][-60:]:60s} backend={r['backend']} cands={r['candidates']:2d} eval={r['evaluated']:2d} distinct_behaviours={r['distinct_behaviours']} dup_code={r['duplicate_code']} "
              f"best_stage={r['best_last_stage']} accepted={r['accepted']} critic={r['critic_verdicts']}")
    print("\nrevision outcomes (all runs):")
    for k, v in sorted(totals.items()):
        print(f"  {k:55s} {v}")
    print("\nobjectives evaluated (candidates per situation/metric):", dict(objectives))
    out = {"runs": report, "revision_outcomes": dict(totals), "objective_candidates": dict(objectives)}
    from diagnostics.common import write_json
    write_json("discovery_runs.json", out)
    ev.close()


if __name__ == "__main__":
    main()

