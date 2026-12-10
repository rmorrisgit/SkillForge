"""Command line for skill discovery.

    python -m skillforge.discovery check-llm                        # probe Ollama (no model is pulled or started)
    python -m skillforge.discovery demo-mock                        # scripted end-to-end run in a temporary library
    python -m skillforge.discovery run [--objective-file F]         # real discovery with the configured Ollama model(s)
    python -m skillforge.discovery evaluate SKILL.py --objective-file F   # evaluate one source file (no LLM)
    python -m skillforge.discovery library list|show ID|snapshot    # inspect accepted skills, freeze a manifest
Common options: --config FILE (default configs/discovery.toml), --set section.key=value (repeatable), --library DIR."""
import argparse
import json
import os
import sys
import tempfile

from skillforge.discovery import config as dcfg
from skillforge.skills.library import Library, RegistrationError


def _load(a):
    cfg = dcfg.load(a.config, a.sets)
    if getattr(a, "provider", None):
        cfg["discovery"]["provider"] = a.provider
    if getattr(a, "backend", None):
        cfg["discovery"]["backend"] = a.backend
    return cfg


def _library_root(cfg, a):
    default = cfg["predictive"]["library"] if cfg["discovery"]["capability_kind"] == "predictive" else cfg["discovery"]["library"]
    root = a.library or default
    return root if os.path.isabs(root) else os.path.join(dcfg.ROOT, root)


class CliError(Exception):
    pass


def _json_file(path, what):
    """A JSON object from a user-supplied file; CliError (reported, exit code 2) when it is missing, unreadable or not an object."""
    if not path:
        return {}
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError) as e:
        raise CliError(f"cannot read {what} file {path!r}: {e}")
    if not isinstance(data, dict):
        raise CliError(f"{what} file {path!r} must contain a JSON object")
    return data


def _fixed_objective(cfg, path):
    """Load and validate --objective-file before any work starts."""
    from skillforge.discovery.schemas import SchemaError, parse_objective
    data = _json_file(path, "objective")
    if not data:
        return None
    try:
        parse_objective(json.dumps(data), cfg["acceptance"])
    except SchemaError as e:
        raise CliError(f"invalid objective in {path!r}: " + "; ".join(e.problems))
    return data


def build_workflow(cfg, library, provider, research=None, evaluator=None):
    from skillforge.discovery.agents import DirectBackend
    from skillforge.discovery.evaluator import SkillEvaluator
    from skillforge.discovery.llm import Agents
    from skillforge.discovery.workflow import DiscoveryWorkflow
    settings = {r: dcfg.agent_settings(cfg, r) for r in dcfg.ROLES}
    agents = Agents(provider, settings)
    if cfg["discovery"]["backend"] == "crewai":
        from skillforge.discovery.crew_backend import CrewAIBackend
        backend = CrewAIBackend(agents)
    else:
        backend = DirectBackend(agents)
    if evaluator is None and cfg["discovery"]["capability_kind"] == "predictive":
        from skillforge.predictive.evaluator import PredictiveEvaluator
        evaluator = PredictiveEvaluator(cfg)
    return DiscoveryWorkflow(cfg, library, backend, agents, evaluator or SkillEvaluator(cfg), research)


def _make_library(cfg, root):
    """The library a run registers into: the predictive tier for predictive runs, the production library otherwise."""
    if cfg["discovery"]["capability_kind"] == "predictive":
        from skillforge.predictive.library import PredictiveLibrary
        return PredictiveLibrary(root)
    return Library(root)


def _print_summary(s):
    m = s["metrics"]
    print(f"\nrun {s['run_id']}: {s['status']} (origin: {s['origin']})")
    for o in s["objectives"]:
        name = (o.get("objective") or {}).get("name", "-")
        print(f"  objective {o['index']} {name}: {o['status']}" + (f" -> {o['skill_id']}" if o.get("skill_id") else "") + f" ({o.get('reason', '')})")
        for c in o["candidates"]:
            print(f"    candidate v{c['version']}: {c['outcome']}" + (f" failed={c.get('failed_requirements', [])[:4]}" if c.get("failed_requirements") else ""))
    print(f"  candidates {m['candidates_total']} (evaluated {m['candidates_evaluated']}, unreadable {m['malformed_responses']}), "
          f"malformed-response rate {m['malformed_response_rate']}, structurally valid rate {m['structurally_valid_rate']}, "
          f"formatting retries {m['format_retry_calls']}, behavioural revisions {m['behavioural_revisions']}, discovery rate {m['discovery_rate']}, "
          f"generation {m['generation_seconds']}s, evaluation {m['evaluation_seconds']}s")
    print(f"  records: {s['run_dir']}")
    if s.get("note"):
        print(f"  NOTE: {s['note']}")


def cmd_check_llm(a):
    from skillforge.discovery.llm import OllamaProvider
    cfg, p, ok = _load(a), OllamaProvider(), True
    for role in dcfg.ROLES:
        s = dcfg.agent_settings(cfg, role)
        if not s["model"]:
            print(f"{role}: no model configured (set llm.model or llm.agents.{role}.model)")
            ok = False
            continue
        digest = p.digest(s)
        print(f"{role}: model {s['model']!r} at {s['endpoint']}: " + (f"available, digest {digest[:12]}" if digest else "NOT FOUND (is Ollama running and the model pulled?)"))
        ok &= bool(digest)
    return 0 if ok else 1


def cmd_run(a, mock=False, script=None):
    cfg = _load(a)
    _check_protocol(a, cfg)
    research = _json_file(getattr(a, "research", None), "research")
    fixed = _fixed_objective(cfg, getattr(a, "objective_file", None))
    mock = mock or cfg["discovery"]["provider"] == "mock"
    if mock:
        from skillforge.discovery.llm import MockProvider
        if script is None:
            from skillforge.discovery.mock import SCRIPT as script
        provider = MockProvider(script)
        root = a.library or tempfile.mkdtemp(prefix="skillforge_mock_library_")
        print(f"MOCKED DEMONSTRATION: every model reply is scripted. Temporary library: {root}")
    else:
        from skillforge.discovery.llm import OllamaProvider
        provider = OllamaProvider()
        root = _library_root(cfg, a)
        missing = [r for r in dcfg.ROLES if not provider.digest(dcfg.agent_settings(cfg, r))]     # fail fast, before any evaluation work
        if missing:
            print(f"error: the model for {missing} is not available. Run `python -m skillforge.discovery check-llm` for details "
                  f"(is `ollama serve` running and each model pulled?). Nothing was started or downloaded.", file=sys.stderr)
            return 3
    from skillforge.discovery.llm import LLMUnavailable
    try:
        wf = build_workflow(cfg, _make_library(cfg, root), provider, research)
    except ImportError as e:
        print(f"error: {e}\nInstall the discovery dependencies (pip install -r requirements-discovery.txt) or use --backend direct.", file=sys.stderr)
        return 2
    try:
        summary = wf.run(fixed)
    except LLMUnavailable as e:
        print(f"error: {e}", file=sys.stderr)
        return 3
    finally:
        if hasattr(wf.evaluator, "close"):
            wf.evaluator.close()
    _print_summary(summary)
    if cfg["discovery"]["capability_kind"] == "predictive":
        print(f"  predictive library: {wf.lib.root} ({len(wf.lib.skills())} capability record(s))")
    return 0 if summary["status"] in ("accepted", "screened") else 1


def _check_protocol(a, cfg):
    """--protocol FILE: refuse to run when the acceptance/evaluation settings differ from the frozen protocol."""
    path = getattr(a, "protocol", None)
    if not path:
        return
    from skillforge.discovery.evaluator import EVALUATOR_VERSION
    frozen = _json_file(path, "protocol")
    now = dcfg.protocol_hash(cfg, EVALUATOR_VERSION)
    if frozen.get("protocol_hash") != now:
        raise CliError(f"the acceptance/evaluation settings (protocol hash {now}) differ from the frozen protocol {path} "
                       f"(hash {frozen.get('protocol_hash')}); acceptance criteria must not change after they were frozen")


def cmd_references(a):
    """Provenance of the configured PPO references (hashes to pin in evaluation.ppo_relative.references)."""
    from skillforge.discovery import reference
    cfg = _load(a)
    provs = reference.describe_all(cfg["evaluation"]["ppo_relative"]["references"])
    for p in provs:
        print(f"{p['name']}: {p['algorithm']} (mask {p['mask_mode']}, reward {p['reward_objective']}, seed {p['seed']}) {p['run']}  model sha256 {p['model_sha256']}")
    if a.out:
        _write_new(a.out, provs)
    return 0


def _write_new(path, obj):
    if os.path.exists(path):
        raise CliError(f"{path} exists; it is not overwritten")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=1, sort_keys=True)
    print(f"written {path}")


def cmd_evidence(a):
    """Build the trajectory evidence file for the curriculum and programmer agents (plays games; takes a few minutes)."""
    from skillforge.discovery import weakness
    cfg = _load(a)
    ev = weakness.build_evidence(cfg, games=a.games, seed=a.seed, takeover_points=a.points)
    _write_new(a.out, ev)
    for r in weakness.rank_objectives(ev)[:5]:
        print(f"  {r['situation']}/{r['metric']}: score {r['score']} ({r['why'][:110]}...)")
    return 0


def cmd_replicate(a):
    """Run the counterfactual requirements of the configured protocol on independent fresh pools (seeds not inspected, not in the ledger)."""
    import copy
    from skillforge.discovery.evaluator import SkillEvaluator
    from skillforge.discovery.ledger import SeedLedger
    from skillforge.discovery.schemas import parse_objective
    from skillforge.discovery.scenarios import state_key
    from skillforge.skills.runtime import compile_skill, source_hash
    base = _load(a)
    mode = base["acceptance"]["mode"]
    if mode == "global":
        raise CliError("replicate needs acceptance.mode = specialist or ppo_relative")
    ev0 = base["evaluation"]
    ledger = SeedLedger(ev0.get("seed_ledger", ""))
    taken = [s for s in a.seeds if s in ev0["inspected_seeds"] or ledger.uses(s)]
    if taken and not a.allow_reuse:
        raise CliError(f"seeds {taken} are not fresh (inspected before or in the ledger); replication needs pools nobody has used (--allow-reuse to override)")
    with open(a.skill, encoding="utf-8") as f:
        source = f.read()
    obj = parse_objective(json.dumps(_fixed_objective(base, a.objective_file) or {}), base["acceptance"]).to_dict()
    sha, rows = source_hash(source), []
    from skillforge.discovery import ppo_relative, specialist
    for seed in a.seeds:
        cfg = copy.deepcopy(base)
        key = "specialist" if mode == "specialist" else "ppo_relative"
        cfg["evaluation"][key]["dev_seed"] = seed
        ev = SkillEvaluator(cfg)
        try:
            skill = compile_skill(source)
            if mode == "specialist":
                stage = ev._counterfactual(skill, obj, "dev")
                reqs = specialist.requirements(stage["summary"], cfg["evaluation"]["specialist"], cfg["acceptance"], "rep:")
            else:
                stage = ev._ppo_counterfactual(skill, obj, "dev")
                reqs = ppo_relative.requirements(list(stage["references"].items()), cfg["evaluation"]["ppo_relative"], cfg["acceptance"], "rep:")
            s = stage["summary"]
            g = s["gate"]
            c = s["cells"][str(g["commit"])][g["reference"]][str(g["checkpoint"])]
            rows.append({"seed": seed, "states": s["branched"], "games": s["episodes"], "net": c["net_benefit"]["mean"], "net_lb": c["net_benefit"]["lo"],
                         "deaths": c["death_delta"]["mean"], "deaths_ub": c["death_delta"]["hi"], "passes": all(r["passed"] for r in reqs),
                         "failed": [r["name"].split(":", 1)[1] for r in reqs if not r["passed"]]})
            ledger.record(seed, sha, mode, "replication", "replication")
            print(rows[-1], flush=True)
        finally:
            ev.close()
    nets = [r["net"] for r in rows if r["net"] is not None]
    print(f"\npools passing every requirement: {sum(r['passes'] for r in rows)}/{len(rows)}; net benefit mean {sum(nets) / max(len(nets), 1):+.3f}, "
          f"min {min(nets):+.3f}, max {max(nets):+.3f}")
    if a.out:
        _write_new(a.out, rows)
    return 0


def cmd_protocol(a):
    """Freeze the acceptance protocol before confirmatory experiments: print and optionally write its hash, seeds and thresholds."""
    from skillforge.discovery.evaluator import EVALUATOR_VERSION
    cfg = _load(a)
    ev, acc, spec = cfg["evaluation"], cfg["acceptance"], cfg["evaluation"]["specialist"]
    seeds = ev["ppo_relative"]["confirm_seeds"] if acc["mode"] == "ppo_relative" else [spec["confirm_seed"]]
    body = {"protocol_hash": dcfg.protocol_hash(cfg, EVALUATOR_VERSION), "evaluator_version": EVALUATOR_VERSION, "mode": acc["mode"],
            "confirm_seed": seeds[0], "confirm_seeds": seeds, "confirm_seed_fresh": not (set(seeds) & set(ev["inspected_seeds"])),
            "inspected_seeds": ev["inspected_seeds"], "acceptance": acc, "evaluation": ev}
    if acc["mode"] == "ppo_relative":
        from skillforge.discovery import reference
        body["references"] = reference.describe_all(ev["ppo_relative"]["references"])
    print(f"protocol hash {body['protocol_hash']}  mode {body['mode']}  confirmatory seeds {body['confirm_seeds']} "
          f"({'fresh' if body['confirm_seed_fresh'] else 'NOT fresh: inspected before'})")
    if a.out:
        if os.path.exists(a.out) and not a.force:
            raise CliError(f"{a.out} exists; a frozen protocol is not overwritten (use --force to replace it deliberately)")
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w", encoding="utf-8", newline="\n") as f:
            json.dump(body, f, indent=1, sort_keys=True)
        print(f"frozen protocol written to {a.out}")
    return 0 if body["confirm_seed_fresh"] or body["mode"] != "specialist" else 1


def cmd_evaluate(a):
    from skillforge.discovery.evaluator import SkillEvaluator
    from skillforge.discovery.schemas import parse_objective
    cfg = _load(a)
    _check_protocol(a, cfg)
    with open(a.skill, encoding="utf-8") as f:
        source = f.read()
    obj = parse_objective(json.dumps(_fixed_objective(cfg, a.objective_file) or {}), cfg["acceptance"])
    if cfg["discovery"]["capability_kind"] == "predictive":
        return _evaluate_predictive(a, cfg, source, obj)
    evaluator = SkillEvaluator(cfg)
    lib = Library(_library_root(cfg, a))
    evaluator.set_known_skills([(e["skill_id"], lib.get(e["skill_id"])[1]) for e in lib.skills()])
    report = evaluator.evaluate(source, obj)
    print(report["feedback"])
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=1, sort_keys=True, default=str)
    return 0 if report["accepted"] else 1


def _register_confirmed(a, lib):
    """Register a candidate that a SEPARATE confirmation (`evaluate`) accepted. Refuses everything the library would refuse (report not accepted, source hash mismatch,
    evidence not confirmatory) and, when --protocol is given, a report made under another protocol. Never touches a rejected or merely screened candidate."""
    if not (a.candidate and a.report):
        raise CliError("library register needs --candidate DIR (a candidate directory of a discovery run) and --report FILE (the accepted evaluation report of `evaluate --out`)")
    cdir = os.path.abspath(a.candidate)
    run_dir = os.path.dirname(os.path.dirname(cdir))                 # <run>/candidates/<id> -> <run>
    run, report = _json_file(os.path.join(run_dir, "run.json"), "run record"), _json_file(a.report, "report")
    prop = _json_file(os.path.join(cdir, "proposal.json"), "proposal")
    with open(os.path.join(cdir, "skill.py"), encoding="utf-8") as f:
        source = f.read()
    if a.protocol_file:
        frozen = _json_file(a.protocol_file, "protocol")
        if frozen.get("protocol_hash") != (report.get("protocol") or {}).get("protocol_hash"):
            raise CliError("the report was not made under the frozen protocol (protocol hashes differ)")
    provenance = {"run_id": run.get("run_id"), "origin": run.get("origin"), "provider": run.get("provider"), "backend": run.get("backend"),
                  "objective_source": run.get("objective_source"), "agents": run.get("agents"), "screening_run_dir": run_dir,
                  "confirmed_by_report": os.path.abspath(a.report), "candidate_dir": cdir}
    try:
        record = lib.register(source, prop["name"], prop["description"], report["objective"], prop["applicability"], report, provenance, run.get("origin"))
    except RegistrationError as e:
        raise CliError(f"not registered: {e}")
    print(f"registered {record['skill_id']} v{record['version']} ({record['acceptance']['mode']}, {record['acceptance']['evidence_level']})")
    return 0


def _evaluate_predictive(a, cfg, source, obj):
    """`evaluate` for predictive runs: the predictive development evaluation. A bare scoring function (no CAPABILITY_KIND marker) is composed first."""
    from skillforge.predictive.evaluator import PredictiveEvaluator
    from skillforge.predictive.language import ComposeError, compose, is_predictive
    if not is_predictive(source):
        try:
            source = compose(source)
        except ComposeError as e:
            raise CliError("not a predictive capability or scoring function: " + "; ".join(e.problems))
    ev = PredictiveEvaluator(cfg)
    try:
        report = ev.evaluate(source, obj)
    finally:
        ev.close()
    print(report["feedback"])
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=1, sort_keys=True, default=str)
    return 0 if report["accepted"] else 1


def cmd_library(a):
    cfg = _load(a)
    predictive = cfg["discovery"]["capability_kind"] == "predictive"
    lib = _make_library(cfg, _library_root(cfg, a))
    if a.action == "register":
        if predictive:
            raise CliError("predictive capabilities are registered by the discovery run itself (or `predictive-references` for the human references)")
        return _register_confirmed(a, lib)
    if a.action == "list":
        for e in lib.skills():
            print(f"{e['skill_id']}  v{e['latest_version']}  {e['origin']:16s} {e['signature']:40s} {e['name']}")
        what = "predictive capability record(s)" if predictive else "accepted skill(s)"
        print(f"{len(lib.skills())} {what} in {lib.root}; {len(lib.attempts())} attempt(s) recorded")
    elif a.action == "show":
        record, source = lib.get(a.id)
        print(json.dumps({k: v for k, v in record.items() if k not in ("evaluation", "provenance")}, indent=1))
        ev = record.get("evaluation")
        print("--- evaluation:", f"{ev['status']} failed: {ev['failed_requirements']}" if ev else "none (human-reference record: not evaluated for registration)")
        prov = record.get("provenance") or {}
        print("--- provenance:", json.dumps({k: prov.get(k) for k in ("origin", "provider", "run_id", "agents", "skill_class", "base_candidate", "human_written", "source_module")
                                            if k in prov}, indent=1))
        print(source)
    elif predictive:
        from skillforge.predictive.library import ORIGINS
        entries = lib.skills()
        if a.ids:
            ids = list(a.ids)
        elif a.origin:
            ids = [e["skill_id"] for e in entries if e["origin"] == a.origin]
        else:
            raise CliError(f"predictive snapshot needs --origin ({' | '.join(ORIGINS)}) or --ids, so origins are never mixed by accident")
        origins = {e["origin"] for e in entries if e["skill_id"] in ids}
        if not ids or len(origins) != 1:
            raise CliError(f"a predictive manifest holds capabilities of exactly one origin; selected {sorted(origins) or 'none'}")
        m, path = lib.snapshot(ids)
        print(f"manifest {path}\n  {len(m['skills'])} capability(ies) of origin {origins.pop()}, action space {m['action_space_size']}, production false")
    else:
        m = lib.snapshot(allow_non_llm=a.allow_non_llm)
        print(f"manifest {m['manifest_hash']} with {len(m['skills'])} skill(s), action space {m['action_space_size']}")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m skillforge.discovery", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config")
    common.add_argument("--set", dest="sets", action="append", default=[], metavar="KEY=VALUE")
    common.add_argument("--library")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check-llm", parents=[common])
    sub.add_parser("demo-mock", parents=[common])
    dp = sub.add_parser("demo-predictive", parents=[common], help="scripted end-to-end run of the PREDICTIVE pathway in a temporary predictive library")
    dp.add_argument("--search", choices=["refine", "independent"], default="refine")
    pl = sub.add_parser("predictive-references", parents=[common], help="write the human-reference predictive capabilities and their manifest into a predictive library")
    pl.add_argument("--names", nargs="+", choices=["margin_escape", "route_planner", "pellet_lure"])
    r = sub.add_parser("run", parents=[common])
    r.add_argument("--objective-file", help="JSON objective: skip the curriculum agent and compare models on a fixed objective")
    r.add_argument("--research", help="JSON file with existing research findings given to the curriculum agent")
    r.add_argument("--provider", choices=["ollama", "mock"])
    r.add_argument("--backend", choices=["crewai", "direct"])
    rf = sub.add_parser("references", parents=[common])
    rf.add_argument("--out")
    evd = sub.add_parser("evidence", parents=[common])
    evd.add_argument("--out", required=True)
    evd.add_argument("--games", type=int, default=40)
    evd.add_argument("--points", type=int, default=300)
    evd.add_argument("--seed", type=int, default=9400)
    rp = sub.add_parser("replicate", parents=[common])
    rp.add_argument("skill")
    rp.add_argument("--objective-file", required=True)
    rp.add_argument("--seeds", type=int, nargs="+", required=True)
    rp.add_argument("--allow-reuse", action="store_true")
    rp.add_argument("--out")
    pr = sub.add_parser("protocol", parents=[common])
    pr.add_argument("--out", help="write the frozen protocol (hash, seeds, thresholds) here")
    pr.add_argument("--force", action="store_true")
    r.add_argument("--protocol", help="frozen protocol file: refuse to run if the acceptance/evaluation settings differ")
    e = sub.add_parser("evaluate", parents=[common])
    e.add_argument("--protocol", help="frozen protocol file: refuse to run if the acceptance/evaluation settings differ")
    e.add_argument("skill")
    e.add_argument("--objective-file", required=True)
    e.add_argument("--out")
    lib = sub.add_parser("library", parents=[common])
    lib.add_argument("action", choices=["list", "show", "snapshot", "register"])
    lib.add_argument("--candidate", help="register: candidate directory of a discovery run")
    lib.add_argument("--report", help="register: the accepted evaluation report written by `evaluate --out`")
    lib.add_argument("--protocol-file", help="register: frozen protocol file the report must have been made under")
    lib.add_argument("id", nargs="?")
    lib.add_argument("--allow-non-llm", action="store_true", help="include mock/fixture skills (tests only)")
    lib.add_argument("--origin", choices=["human_reference", "llm_predictive", "mock_predictive"], help="predictive snapshot: every capability of this origin")
    lib.add_argument("--ids", nargs="+", help="predictive snapshot: these skill ids (one origin)")
    a = p.parse_args(argv)
    try:
        if a.cmd == "demo-mock":
            a.provider, a.backend, a.objective_file, a.research = None, None, None, None
            return cmd_run(a, mock=True)
        if a.cmd == "demo-predictive":
            from skillforge.predictive.mock import SCRIPT as PREDICTIVE_SCRIPT
            a.sets = ["discovery.capability_kind=predictive", "discovery.knowledge=KP", "discovery.provider=mock", "discovery.backend=direct",
                      "discovery.max_revisions=1", f"discovery.search={a.search}", "discovery.sampling_budget=4", "discovery.shortlist=2"] + list(a.sets)
            a.provider, a.backend, a.objective_file, a.research = None, None, None, None
            return cmd_run(a, mock=True, script=PREDICTIVE_SCRIPT)
        if a.cmd == "predictive-references":
            from skillforge.predictive.library import build_reference_library
            cfg = _load(a)
            root = a.library or os.path.join(dcfg.ROOT, cfg["predictive"]["library"])
            lib, manifest, path = build_reference_library(root, a.names)
            for e in lib.skills():
                print(f"{e['skill_id']}  {e['origin']:16s} {e['name']}")
            print(f"manifest {path} (production false, action space {manifest['action_space_size']})")
            return 0
        return {"check-llm": cmd_check_llm, "run": cmd_run, "evaluate": cmd_evaluate, "library": cmd_library, "protocol": cmd_protocol,
                "references": cmd_references, "evidence": cmd_evidence, "replicate": cmd_replicate}[a.cmd](a)
    except (CliError, dcfg.DiscoveryConfigError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
