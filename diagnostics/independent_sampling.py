"""Phase 3 of the architecture review: independent candidate sampling against the existing iterative refinement workflow (EXPLORATORY).

    python -m diagnostics.independent_sampling sample   --out runs/exp_sampling/qwen_s1 --model qwen2.5-coder:7b --n 64 --seed 1 [--temperature 0.2]
    python -m diagnostics.independent_sampling evaluate --out runs/exp_sampling/qwen_s1 --shortlist 3
    python -m diagnostics.independent_sampling report   --out runs/exp_sampling/qwen_s1 [--refine RUN_DIR ...]

sample    N independent programmer calls for the fixed flee objective. The prompt is the first-round prompt of the workflow (K1 knowledge, the evidence examples drawn with the
          call's seed) with NO previous candidate code and NO feedback; each call has its own generation seed. One attempt per call, no formatting retry.
evaluate  cheap stages first for every sample (structure, dev behaviour on the development scenarios: ~0.1 s each), then the expensive development PPO-relative
          counterfactual (the frozen protocol's dev_pcf stage, commit 20, three references) only for the shortlisted strongest DISTINCT candidates of each budget prefix
          (8, 16, 32, 64). Only development pools are used. No held-out behaviour set, no confirmatory pool, no ledger entry.
report    metrics per budget prefix; with --refine the same metrics for the candidates of existing refinement workflow runs (their first N programmer calls).
"""
import argparse
import ast
import glob
import json
import os
import statistics
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from skillforge.discovery import agents as agent_mod, config as dcfg, knowledge as kn, ppo_relative as ppo_mod, weakness      # noqa: E402
from skillforge.discovery.evaluator import EVALUATOR_VERSION, SkillEvaluator                                              # noqa: E402
from skillforge.discovery.llm import Agents, OllamaProvider                                                                # noqa: E402
from skillforge.discovery.schemas import OUTPUT_SCHEMAS, SchemaError, parse_objective, parse_proposal                       # noqa: E402
from skillforge.discovery.workflow import generation_seed                                                                  # noqa: E402
from skillforge.skills.helpers import HELPERS                                                                              # noqa: E402
from skillforge.skills.lang import SkillValidationError                                                                    # noqa: E402
from skillforge.skills.runtime import code_fingerprint, compile_skill, source_hash                                         # noqa: E402

CONFIG = "configs/discovery_ppo_speedrun.toml"
PROTOCOL = "runs/protocol_ppo_speedrun_v1.json"
OBJECTIVE = "configs/objectives/avoid_ghost_flee.json"
EVIDENCE = "runs/evidence_speedrun_v1.json"
BUDGETS = (8, 16, 32, 64)


def load_cfg(model, knowledge="K1", temperature=None, seed=1):
    sets = [f"llm.model={model}", f"llm.seed={seed}", f"discovery.knowledge={knowledge}", f"discovery.evidence={EVIDENCE}", "llm.num_ctx=12288", "llm.max_tokens=2048"]
    if temperature is not None:
        sets.append(f"llm.temperature={temperature}")
    return dcfg.load(os.path.join(ROOT, CONFIG), sets)


def jl_read(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def jl_append(path, row):
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, default=str) + "\n")


# ------------------------------------------------------------------ sample
def cmd_sample(a):
    cfg = load_cfg(a.model, a.knowledge, a.temperature, a.seed)
    out = os.path.join(ROOT, a.out)
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "samples.jsonl")
    have = len(jl_read(path))
    evidence = json.load(open(os.path.join(ROOT, EVIDENCE), encoding="utf-8"))
    kb = kn.load(cfg, evidence)
    objective = parse_objective(open(os.path.join(ROOT, OBJECTIVE), encoding="utf-8").read(), cfg["acceptance"])
    settings = {r: dcfg.agent_settings(cfg, r) for r in dcfg.ROLES}
    agents = Agents(OllamaProvider(), settings)
    backend = agent_mod.DirectBackend(agents, kb.role_specs())
    base = settings["programmer"]["seed"]
    n_ex = cfg["discovery"]["evidence_examples"]
    for k in range(have, a.n):
        seed = generation_seed(base, proposal=k)
        ex = weakness.render_examples(evidence, n_ex, np.random.default_rng(seed)) or None
        prompt = agent_mod.programmer_prompt_kb(kb, objective, [], None, None, None, structured=True, evidence=ex)
        t0 = time.time()
        text, err = None, None
        try:
            text = backend.run("programmer", prompt, {"sample": k, "seed": seed}, {"seed": seed, "schema": OUTPUT_SCHEMAS["programmer"]})
        except Exception as e:                                                  # noqa: BLE001 - recorded, the sample counts as failed
            err = f"{type(e).__name__}: {e}"
        dur = time.time() - t0
        row = {"index": k, "seed": seed, "model": a.model, "temperature": settings["programmer"]["temperature"], "seconds": round(dur, 2), "prompt_chars": len(prompt),
               "reply": text, "error": err, "source": None, "parse_problems": None}
        if text is not None:
            try:
                row["source"] = parse_proposal(text).source
            except SchemaError as e:
                row["parse_problems"] = list(e.problems)[:3]
        jl_append(path, row)
        print(f"sample {k + 1}/{a.n}: {dur:.1f}s {'ok' if row['source'] else 'UNREADABLE'}", flush=True)
    json.dump({"model": a.model, "knowledge": a.knowledge, "n": a.n, "seed": a.seed, "temperature": settings["programmer"]["temperature"], "objective": OBJECTIVE,
               "config": CONFIG, "evidence": EVIDENCE, "num_ctx": 12288, "note": "independent first-round prompts; no previous code, no feedback"},
              open(os.path.join(out, "meta.json"), "w", encoding="utf-8"), indent=1)
    return 0


# ------------------------------------------------------------------ evaluate
def helper_signature(source):
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return ()
    return tuple(sorted({n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in HELPERS}))


def build_eval():
    cfg = dcfg.load(os.path.join(ROOT, CONFIG))
    frozen = json.load(open(os.path.join(ROOT, PROTOCOL), encoding="utf-8"))
    now = dcfg.protocol_hash(cfg, EVALUATOR_VERSION)
    if frozen["protocol_hash"] != now:
        raise SystemExit(f"protocol hash {now} differs from the frozen {frozen['protocol_hash']}")
    cfg["evaluation"]["seed_ledger"] = ""
    return cfg, SkillEvaluator(cfg)


def cheap(ev, obj, source):
    """Structure and development behaviour (no gameplay, no counterfactual)."""
    t0 = time.time()
    row = {"sha": source_hash(source), "code_fp": None, "helpers": list(helper_signature(source))}
    try:
        skill = compile_skill(source)
    except SkillValidationError as e:
        row.update(structural_ok=False, issues=e.issues[:2], seconds=round(time.time() - t0, 3))
        return row, None
    row["structural_ok"] = True
    row["code_fp"] = code_fingerprint(source)
    dev = ev._measure(skill, obj, ev.dev(), "dev", collect_examples=False)
    dev.pop("outputs")
    reqs = ev._behaviour_requirements(dev, obj, "dev")
    cov = (dev["usable_in_situation"] / dev["situation_states"]) if dev["situation_states"] else 0.0
    row.update(runtime_clean=dev["errors"] == 0 and dev["masked_actions"] == 0, errors=dev["errors"], masked=dev["masked_actions"], coverage=round(cov, 3),
               effect=dev["mean_effect"], effect_random=dev["mean_effect_random_legal"], fingerprint=dev["fingerprint"], action_hist=dev.get("action_hist"),
               requirements_met=sum(r["passed"] for r in reqs), requirements=len(reqs), dev_pass=all(r["passed"] for r in reqs),
               failed=[r["name"].split(":", 1)[1] for r in reqs if not r["passed"]], seconds=round(time.time() - t0, 3))
    return row, skill


def fitness(row):
    """Cheap development fitness used to shortlist: more requirements met, then larger margin of the effect over the random-action effect, then coverage."""
    if not row.get("structural_ok") or not row.get("runtime_clean"):
        return (-1, 0.0, 0.0)
    eff = row["effect"] if row["effect"] is not None else -9.0
    rnd = row["effect_random"] if row["effect_random"] is not None else 0.0
    return (row["requirements_met"], round(eff - rnd, 4), row["coverage"])


def pcf(ev, obj, source):
    t0 = time.time()
    skill = compile_skill(source)
    stage = ev._ppo_counterfactual(skill, obj, "dev")
    p = ev.ev["ppo_relative"]
    reqs = ppo_mod.requirements(list(stage["references"].items()), p, ev.acc, "dev_pcf:")
    s = stage["summary"]
    g = s["gate"]
    c = s["cells"][str(g["commit"])]["policy"][str(g["checkpoint"])]
    return {"branched": s["branched"], "episodes": s["episodes"], "net": c["net_benefit"]["mean"], "net_lb": c["net_benefit"]["lo"], "benefit": c["benefit"], "harm": c["harm"],
            "death_ub": c["death_delta"]["hi"], "pellet_mean": (c.get("pellet_delta_ci") or {}).get("mean"), "pellet_lb": (c.get("pellet_delta_ci") or {}).get("lo"),
            "requirements_met": sum(r["passed"] for r in reqs), "requirements": len(reqs), "all_pass": all(r["passed"] for r in reqs),
            "failed": [r["name"].split(":", 1)[1] for r in reqs if not r["passed"]], "seconds": round(time.time() - t0, 1)}


def cmd_evaluate(a):
    out = os.path.join(ROOT, a.out)
    samples = jl_read(os.path.join(out, "samples.jsonl"))
    cfg, ev = build_eval()
    obj = parse_objective(open(os.path.join(ROOT, OBJECTIVE), encoding="utf-8").read(), cfg["acceptance"]).to_dict()
    cheap_path, pcf_path = os.path.join(out, "cheap.jsonl"), os.path.join(out, "pcf.jsonl")
    done = {r["index"] for r in jl_read(cheap_path)}
    skills = {}
    for s in samples:
        if s["index"] in done:
            continue
        if not s["source"]:
            jl_append(cheap_path, {"index": s["index"], "readable": False})
            continue
        row, _ = cheap(ev, obj, s["source"])
        jl_append(cheap_path, dict(row, index=s["index"], readable=True))
    rows = {r["index"]: r for r in jl_read(cheap_path)}
    pcf_done = {r["sha"]: r for r in jl_read(pcf_path)}
    for b in BUDGETS:
        if b > len(samples):
            continue
        seen, ranked = set(), []
        for i in range(b):
            r = rows.get(i)
            if not r or not r.get("readable") or not r.get("runtime_clean") or r["fingerprint"] in seen:
                continue
            seen.add(r["fingerprint"])
            ranked.append((fitness(r), i))
        ranked.sort(key=lambda t: (t[0], -t[1]), reverse=True)
        for _, i in ranked[:a.shortlist]:
            r = rows[i]
            if r["sha"] in pcf_done:
                continue
            print(f"budget {b}: dev_pcf for sample {i} (fitness {fitness(r)})", flush=True)
            res = pcf(ev, obj, samples[i]["source"])
            row = dict(res, sha=r["sha"], index=i)
            jl_append(pcf_path, row)
            pcf_done[r["sha"]] = row
    ev.close()
    return 0


# ------------------------------------------------------------------ report
def metrics_for(rows, pcf_by_sha, gen_seconds, budget):
    n = len(rows)
    readable = [r for r in rows if r.get("readable")]
    valid = [r for r in readable if r.get("structural_ok")]
    clean = [r for r in valid if r.get("runtime_clean")]
    passed = [r for r in clean if r.get("dev_pass")]
    exact = len({r["sha"] for r in readable})
    code = len({r["code_fp"] for r in valid})
    beh = len({r["fingerprint"] for r in clean})
    strat = len({tuple(r["helpers"]) for r in clean})
    best = max((fitness(r) for r in clean), default=None)
    shortlisted = list({r["sha"]: pcf_by_sha[r["sha"]] for r in readable if r["sha"] in pcf_by_sha}.values())          # distinct programs only
    best_pcf = max(shortlisted, key=lambda p: (p["all_pass"], p["requirements_met"], p["net_lb"] if p["net_lb"] is not None else -9), default=None)
    return {"budget": budget, "samples": n, "unreadable": n - len(readable), "structural_valid": len(valid), "structural_valid_rate": round(len(valid) / n, 3) if n else None,
            "runtime_clean": len(clean), "runtime_reliability": round(len(clean) / len(valid), 3) if valid else None,
            "exact_duplicate_rate": round(1 - exact / len(readable), 3) if readable else None, "code_duplicate_rate": round(1 - code / len(valid), 3) if valid else None,
            "distinct_behaviours": beh, "behaviour_duplicate_rate": round(1 - beh / len(clean), 3) if clean else None, "distinct_helper_signatures": strat,
            "dev_pass": len(passed), "dev_pass_distinct": len({r["fingerprint"] for r in passed}), "best_dev_fitness": best,
            "pcf_evaluated": len(shortlisted), "pcf_all_pass": sum(p["all_pass"] for p in shortlisted),
            "pcf_valid_sample_best_lb": max((p["net_lb"] for p in shortlisted if p["branched"] >= 60 and p["net_lb"] is not None), default=None), "best_pcf": best_pcf, "generation_seconds": round(gen_seconds, 1)}


def refine_rows(run_dir):
    """Rows (same fields as the cheap stage) for the candidates of an existing refinement workflow run, in programmer-call order. A duplicate repeats the row of the candidate it
    duplicates (it is the same program); malformed replies count as unreadable."""
    cdirs = sorted(glob.glob(os.path.join(run_dir, "candidates", "*")), key=lambda p: int(os.path.basename(p).split("_v")[-1]))
    by_id, rows = {}, []
    for c in cdirs:
        cid = os.path.basename(c)
        cand = json.load(open(os.path.join(c, "candidate.json"), encoding="utf-8"))
        src_path = os.path.join(c, "skill.py")
        source = open(src_path, encoding="utf-8").read() if os.path.exists(src_path) else None
        row = {"index": len(rows), "candidate": cid, "gen_seconds": cand.get("generation_s", 0), "readable": source is not None}
        ev_path = os.path.join(c, "evaluation.json")
        if cand["outcome"] == "duplicate" and cand.get("duplicate_of") in by_id:
            row.update({k: v for k, v in by_id[cand["duplicate_of"]].items() if k not in ("index", "candidate", "gen_seconds")})
        elif source is not None:
            row.update(sha=source_hash(source), helpers=list(helper_signature(source)))
            if os.path.exists(ev_path):
                rep = json.load(open(ev_path, encoding="utf-8"))
                dev = rep["stages"].get("dev") or {}
                reqs = [r for r in rep["requirements"] if r["name"].startswith("dev:") or r["name"] == "structural_validation"]
                row["structural_ok"] = rep["last_stage"] != "structural"
                if row["structural_ok"] and dev.get("states"):
                    sit = dev["situation_states"] or 1
                    row.update(code_fp=code_fingerprint(source), runtime_clean=dev["errors"] == 0 and dev["masked_actions"] == 0, errors=dev["errors"], masked=dev["masked_actions"],
                               coverage=round(dev["usable_in_situation"] / sit, 3), effect=dev["mean_effect"], effect_random=dev["mean_effect_random_legal"], fingerprint=dev["fingerprint"],
                               requirements_met=sum(r["passed"] for r in reqs if r["name"].startswith("dev:")), dev_pass=all(r["passed"] for r in reqs), seconds=rep.get("seconds", 0))
                pc = (rep["stages"].get("dev_pcf") or {}).get("summary")
                if pc:
                    g = pc["gate"]
                    x = pc["cells"][str(g["commit"])]["policy"][str(g["checkpoint"])]
                    row["pcf"] = {"net": x["net_benefit"]["mean"], "net_lb": x["net_benefit"]["lo"], "requirements_met": sum(r["passed"] for r in rep["requirements"] if r["name"].startswith("dev_pcf:")),
                                  "requirements": sum(1 for r in rep["requirements"] if r["name"].startswith("dev_pcf:")), "seconds": 0}
            else:
                row["structural_ok"] = False
        by_id[cid] = row
        rows.append(row)
    return rows


def cmd_report(a):
    out = os.path.join(ROOT, a.out)
    samples = jl_read(os.path.join(out, "samples.jsonl"))
    rows = {r["index"]: r for r in jl_read(os.path.join(out, "cheap.jsonl"))}
    pcf_by_sha = {r["sha"]: r for r in jl_read(os.path.join(out, "pcf.jsonl"))}
    table = []
    for b in BUDGETS:
        if b > len(samples):
            continue
        sub = [rows[i] for i in range(b) if i in rows]
        gen = sum(s["seconds"] for s in samples[:b])
        m = metrics_for(sub, pcf_by_sha, gen, b)
        m["cheap_eval_seconds"] = round(sum(r.get("seconds", 0) for r in sub if r.get("readable")), 2)
        # dev_pcf cost attributable to this budget's shortlist
        m["pcf_seconds"] = round(sum({r["sha"]: pcf_by_sha[r["sha"]]["seconds"] for r in sub if r.get("readable") and r["sha"] in pcf_by_sha}.values()), 1)
        table.append(m)
    result = {"independent": table}
    for run_dir in a.refine or []:
        rows = refine_rows(os.path.join(ROOT, run_dir))
        res = json.load(open(os.path.join(ROOT, run_dir, "result.json"), encoding="utf-8"))
        tab = []
        for b in BUDGETS:
            if b > len(rows):
                continue
            sub = rows[:b]
            pc = {r["sha"]: dict(r["pcf"], sha=r["sha"]) for r in sub if r.get("pcf")}
            m = metrics_for(sub, pc, sum(r["gen_seconds"] for r in sub), b)
            tab.append(m)
        result.setdefault("refinement", {})[run_dir] = {"table": tab, "calls": len(rows), "status": res["status"], "critic_calls": (res["metrics"]["per_role"].get("critic") or {}).get("calls"),
                                                       "total_generation_seconds": res["metrics"]["generation_seconds"], "total_evaluation_seconds": res["metrics"]["evaluation_seconds"]}
        print("REFINEMENT", run_dir, res["status"])
        for m in tab:
            print(json.dumps(m, default=str))
    json.dump(result, open(os.path.join(out, "report.json"), "w", encoding="utf-8"), indent=1, default=str)
    for m in table:
        print(json.dumps(m, default=str))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--out", required=True)
    s.add_argument("--model", default="qwen2.5-coder:7b")
    s.add_argument("--n", type=int, default=64)
    s.add_argument("--seed", type=int, default=1)
    s.add_argument("--temperature", type=float, default=None)
    s.add_argument("--knowledge", default="K1")
    e = sub.add_parser("evaluate")
    e.add_argument("--out", required=True)
    e.add_argument("--shortlist", type=int, default=3)
    r = sub.add_parser("report")
    r.add_argument("--out", required=True)
    r.add_argument("--refine", nargs="*", default=[], help="run directories of existing refinement workflow runs (runs/.../discovery/<id>)")
    a = ap.parse_args(argv)
    return {"sample": cmd_sample, "evaluate": cmd_evaluate, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
