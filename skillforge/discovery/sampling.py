"""Independent batch sampling: an alternative to the iterative refinement loop of workflow.py (discovery.search = "independent"; docs/SEARCH.md).

    1 generate     `sampling_budget` first-round programmer calls. Each call has its own generation seed and a prompt WITHOUT previous candidate code or evaluator feedback
                   (the objective, the knowledge bundle, the evidence examples drawn with that call's seed). Unreadable replies are retried by the workflow's format
                   retry rules, nothing else is.
    2 deduplicate  syntactic duplicates (code fingerprint: formatting, comments and docstrings ignored) are dropped before anything is evaluated.
    3 screen       structure and development behaviour (`SkillEvaluator.screen_cheap`, about 0.1 s each). Behavioural duplicates (equal action fingerprints on the
                   development states) are dropped. Candidates that do not run cleanly are kept for the record only.
    4 select       deterministic rank: development behaviour passed, requirements met, effect margin over a random action, coverage, then earlier sample first.
                   The best `shortlist` distinct candidates continue.
    5 optimise     optional (`optimize_parameters`): a shortlisted candidate that declares PARAM_* constants gets the bounded parameter search of params.py, scored by
                   `SkillEvaluator.development_fitness` (development evidence only). The chosen variant is a NEW source; the LLM's original is kept.
    6 evaluate     the frozen source (original or chosen variant) gets the full `SkillEvaluator.evaluate` of the configured protocol, exactly as a refinement candidate
                   would. Confirmatory pools are touched there and only there, once per frozen source. The first accepted (or, in a screening run, screened) candidate in
                   rank order ends the search.
The critic is advisory: with critic_mode = "llm" the best candidate is reviewed once for the record; its review never changes selection."""
import dataclasses
import os
import time

from skillforge.discovery import params as params_mod
from skillforge.discovery.evaluator import rank_key, summary_metrics
from skillforge.discovery.llm import LLMUnavailable
from skillforge.discovery.schemas import SchemaError
from skillforge.capability_kind import source_kind
from skillforge.skills.library import RegistrationError
from skillforge.skills.runtime import code_fingerprint, source_hash


# discovery.degeneracy_repair (degeneracy-repair-v1): the targeted message, the same wording as the predictive evaluator's development feedback
# (skillforge/predictive/evaluator.py, dev:non_degenerate). It names the measured problem and the two generic remedies; it gives no game strategy.
DEGENERACY_REPAIR_MESSAGE = ("the development screen found the code reliable but DEGENERATE (dev:non_degenerate): one action was returned in almost every "
                             "state, which makes the capability a primitive action behind a gate. In a predictive capability the legal action with the highest "
                             "score is played and TIES go to the lowest action id, so NOOP (0) wins whenever score() gives the same value to several actions. "
                             "Make score() distinguish the actions' futures, or return None where no action is better. Reply with the complete corrected reply.")


# the same repair under discovery.tie_policy = abstain, where ties already return None (the predictive evaluator's matching feedback)
DEGENERACY_REPAIR_MESSAGE_ABSTAIN = ("the development screen found the code reliable but DEGENERATE (dev:non_degenerate): one action was returned in almost "
                                     "every state, which makes the capability a primitive action behind a gate. Ties already make this capability return "
                                     "None (tie policy: abstain), so score() gives that one action the single highest value almost everywhere it applies. "
                                     "Make score() distinguish the actions' futures, or return None where no action is better. Reply with the complete "
                                     "corrected reply.")


def _degenerate(cheap, ev):
    """The evaluator's own dev:non_degenerate rule (skillforge/predictive/evaluator.py) applied to the screen's action counts; False when the
    evaluator has no such rule (reactive evaluators) or the screen recorded no counts."""
    hist, p = cheap.get("action_hist"), getattr(ev, "p", None) or {}
    if not hist or "max_action_share" not in p:
        return False
    used = sum(hist)
    share = max(hist) / used if used else 1.0
    return not (sum(1 for h in hist if h) >= p["min_distinct_actions"] and share <= p["max_action_share"])


def dev_rank(cheap, index):
    """Deterministic shortlist rank (larger is better) from a screen_cheap result."""
    margin = (cheap["effect"] if cheap["effect"] is not None else -9.0) - (cheap["effect_random"] if cheap["effect_random"] is not None else 0.0)
    return (bool(cheap["dev_passed"]), cheap["requirements_met"], round(margin, 6), cheap["coverage"], -index)


def fitness_key(fit):
    """Rank key of an optimiser variant (development evidence only): all requirements passed, how many were met, then the counterfactual lower bound and mean."""
    return (bool(fit["all_passed"]), fit["requirements_met"], fit["net_lb"] if fit["net_lb"] is not None else -9.0, fit["net"] if fit["net"] is not None else -9.0)


def optimize_candidate(ev, objective, source, max_evaluations, grid_points):
    """The parameter search of one frozen source on development evidence only. Shared by the workflow and diagnostics.parameter_ablation so both run the same search."""
    return params_mod.optimize(
        source, lambda v: ev.development_fitness(v, objective), fitness_key, max_evaluations, grid_points,
        fingerprint=lambda v: ev.screen_cheap(v, objective)["fingerprint"],
        usable=lambda v: (lambda c: c["structural_ok"] and c["runtime_clean"])(ev.screen_cheap(v, objective)))


def run_independent(wf, index, objective):
    from skillforge.discovery.workflow import BackendError, _dump, _text, generation_seed
    d, ev = wf.d, wf.evaluator
    odir = os.path.join(wf.run_dir, "objectives", str(index))
    call0 = len(wf.agents.recorder.calls)
    prog_seed = wf.agents.settings["programmer"]["seed"]
    lib_summary = wf.lib.history_summary()["accepted_skills"]
    cost = {"generation_s": 0.0, "screen_s": 0.0, "optimizer_s": 0.0, "full_evaluation_s": 0.0}
    stats = {"strategy": "independent", "budget": d["sampling_budget"], "generated": 0, "unreadable": 0, "code_duplicates": 0, "behaviour_duplicates": 0, "structural_invalid": 0,
             "unreliable": 0, "dev_passed": 0, "shortlisted": 0, "optimizer_evaluations": 0, "optimizer_equivalent_skipped": 0, "full_evaluations": 0, "parameterised": 0,
             # parameter declarations (docs/SEARCH.md): required mode asks for them and repairs missing or invalid ones within the generation budget
             "declaration_mode": d["parameter_declarations"], "calls_used": 0, "declaration_status": {"valid": 0, "invalid": 0, "missing": 0},
             "declaring_candidates": 0, "declaration_rejections": 0, "declaration_failed_samples": 0, "valid_unused_parameters": 0,
             "eligible_for_optimization": 0, "optimization_attempts": 0, "candidates_with_changed_parameters": 0, "parameter_values_changed": 0,
             "optimization_skipped": {}}
    required = d["parameter_declarations"] == "required"
    skip = lambda reason: stats["optimization_skipped"].__setitem__(reason, stats["optimization_skipped"].get(reason, 0) + 1)
    entries, by_fp, by_behaviour = [], {}, {}

    # ---- 1 and 2: generate and deduplicate syntactically
    k, calls_used = -1, 0
    while calls_used < d["sampling_budget"]:
        k += 1
        cid = f"{index}_s{k + 1}"
        cdir = os.path.join(wf.run_dir, "candidates", cid)
        cand = {"candidate_id": cid, "objective_index": index, "version": k + 1, "revision": 0, "proposal": k, "duplicate_attempt": 0, "outcome": None, "sha256": None,
                "search": "independent", "skill_class": "pure_llm"}
        wf.candidates.append(cand)
        ev_text = wf._evidence_text(generation_seed(prog_seed, 0, k, 0, 0))
        build = lambda fp, ev_text=ev_text: wf._programmer_prompt(objective, wf.doc, lib_summary, None, None, fp, "", None, None, ev_text)
        t = time.perf_counter()
        rejected_before = stats["declaration_rejections"]
        last_failure = {"kind": None}                         # what the most recent parse failure was (runtime_repair only reads "runtime")

        def parse(text):
            parses["n"] += 1                                  # attempts parsed so far for this sample (degeneracy_repair needs one left)
            last_failure["kind"] = None
            proposal = wf._parse_proposal(text)                    # predictive runs: the scoring function composed into the full capability
            if required:                                      # a reply without a valid, used declaration is repaired like an unreadable one (targeted message, same budget)
                v = params_mod.validate(proposal.source)
                if v["status"] != "valid":
                    stats["declaration_rejections"] += 1
                    raise SchemaError(["parameter declaration: " + m for m in v["messages"]])
            if d.get("runtime_repair"):                       # a sample that crashes is repaired once like an unreadable one (targeted message, same budget)
                err = ev.runtime_probe(proposal.source)
                if err:
                    stats["runtime_repair_requests"] = stats.get("runtime_repair_requests", 0) + 1
                    last_failure["kind"] = "runtime"
                    risks = [r["message"] for r in ((wf.static_of(proposal.source).get("static_check") or {}).get("risks") or [])[:2]]
                    raise SchemaError(["runtime error: " + err[:700]] + ["runtime error: (static risk) " + r for r in risks])
            if d.get("degeneracy_repair") and not parses["degeneracy_asked"] and parses["n"] < parses["max"]:
                cheap = ev.screen_cheap(proposal.source, objective)     # memoised: the screen in step 3 reuses this result
                if cheap.get("structural_ok") and cheap.get("runtime_clean") and cheap.get("dev_passed") and _degenerate(cheap, ev):
                    parses["degeneracy_asked"] = True
                    stats["degeneracy_repair_requests"] = stats.get("degeneracy_repair_requests", 0) + 1
                    last_failure["kind"] = "degenerate"
                    raise SchemaError(["behaviour: " + (DEGENERACY_REPAIR_MESSAGE_ABSTAIN if d.get("tie_policy") in ("abstain", "abstain_v2") else DEGENERACY_REPAIR_MESSAGE)])
            return proposal
        parses = {"n": 0, "degeneracy_asked": False, "max": min(1 + d["format_retries"], d["sampling_budget"] - calls_used)}
        try:
            proposal = wf._ask("programmer", build, parse, os.path.join(cdir, "programmer"), {"candidate": cid, "sample": k, "revision": 0, "proposal": k, "duplicate_attempt": 0},
                               lambda a, k=k: generation_seed(prog_seed, 0, k, 0, a), max_attempts=min(1 + d["format_retries"], d["sampling_budget"] - calls_used))
            calls_used += wf.last_attempts
        except SchemaError as e:
            calls_used += getattr(e, "attempts", 1)
            declaration = stats["declaration_rejections"] > rejected_before          # the last failure was a rejected declaration, not an unreadable reply
            runtime = last_failure["kind"] == "runtime"                       # readable code that still crashed after its repair
            static = wf.last_static_failure                                  # readable code with a static API error after its repairs
            outcome = ("runtime_error" if runtime else "static_invalid" if static else "declaration_invalid" if declaration else "malformed_response")
            category = {"runtime_error": "runtime", "static_invalid": "static", "declaration_invalid": "parameters", "malformed_response": "format"}[outcome]
            stats.setdefault("failure_categories", {})[category] = stats.setdefault("failure_categories", {}).get(category, 0) + 1
            cand.update(outcome=outcome, failure_category=category, problems=e.problems, generation_s=round(time.perf_counter() - t, 3),
                        format_retries_used=getattr(e, "attempts", 1) - 1, repair_attempts=getattr(e, "attempts", 1) - 1)
            _dump(os.path.join(cdir, "candidate.json"), cand)
            wf.log("unreadable_sample", candidate=cid, problems=e.problems[:4])
            if runtime:
                stats["runtime_failed_samples"] = stats.get("runtime_failed_samples", 0) + 1
            elif static:
                stats["static_failed_samples"] = stats.get("static_failed_samples", 0) + 1
            else:
                stats["declaration_failed_samples" if declaration else "unreadable"] += 1
            continue
        except (LLMUnavailable, BackendError) as e:
            cand["outcome"] = "aborted"
            _dump(os.path.join(cdir, "candidate.json"), cand)
            return wf._abort(index, objective, str(e))
        cand["generation_s"] = round(time.perf_counter() - t, 3)
        cand["format_retries_used"] = wf.last_attempts - 1
        cand["repair_attempts"] = wf.last_attempts - 1
        cand.update(wf.static_of(proposal.source))                 # discovery.static_check: the report of the code that was kept
        decl = params_mod.validate(proposal.source)
        cand["declaration"] = {"status": decl["status"], "parameters": [p["name"] for p in decl["params"]], "messages": decl["messages"], "attempts": wf.last_attempts}
        stats["declaration_status"][decl["status"]] += 1
        stats["declaring_candidates"] += decl["status"] != "missing"
        stats["valid_unused_parameters"] += len(decl["unused"])
        cost["generation_s"] += cand["generation_s"]
        stats["generated"] += 1
        _text(os.path.join(cdir, "skill.py"), proposal.source)
        _dump(os.path.join(cdir, "proposal.json"), {"name": proposal.name, "description": proposal.description, "applicability": proposal.applicability, "notes": proposal.notes})
        fp = code_fingerprint(proposal.source)
        cand.update(sha256=source_hash(proposal.source), capability_kind=source_kind(proposal.source), fingerprint=fp, **wf.normalization_of(proposal.source))
        if fp in by_fp:
            cand.update(outcome="duplicate", duplicate_of=by_fp[fp]["cid"])
            stats["code_duplicates"] += 1
            wf.log("duplicate_candidate", candidate=cid, duplicate_of=by_fp[fp]["cid"])
            _dump(os.path.join(cdir, "candidate.json"), cand)
            continue
        entry = {"cid": cid, "k": k, "version": k + 1, "source": proposal.source, "proposal": proposal, "cdir": cdir, "cand": cand}
        by_fp[fp] = entry
        entries.append(entry)

    stats["calls_used"] = calls_used

    # ---- 3: cheap screen and behavioural deduplication
    for e in entries:
        t = time.perf_counter()
        cheap = ev.screen_cheap(e["source"], objective)
        cost["screen_s"] += time.perf_counter() - t
        if d.get("degeneracy_repair") and cheap.get("structural_ok") and _degenerate(cheap, ev):
            # degeneracy-repair-v1, screen rule: the full development stage rejects a degenerate capability (dev:non_degenerate), so the screen applies
            # the same rule before the shortlist; otherwise degenerate samples crowd out distinct ones (shortlist ties go to the earlier sample)
            cheap = dict(cheap, dev_passed=False, failed=list(cheap["failed"]) + ["non_degenerate"],
                         requirements_total=cheap["requirements_total"] + 1)
            stats["screen_degenerate"] = stats.get("screen_degenerate", 0) + 1
        e["cheap"], cand = cheap, e["cand"]
        cand.update(last_stage="dev" if cheap["structural_ok"] else "structural", behaviour_fingerprint=cheap["fingerprint"], dev_requirements_met=cheap["requirements_met"],
                    dev_requirements_total=cheap["requirements_total"], dev_effect=cheap["effect"], dev_coverage=cheap["coverage"], screen_s=cheap.get("seconds"))
        # additive: the screen's evidence (runtime errors with counts, a failing state, cost, the requirements) stays in the candidate record
        cand["screen"] = {k: cheap.get(k) for k in ("issues", "errors", "masked", "error_counts", "error_examples", "first_failing_state", "mean_steps",
                                                    "max_steps", "requirements", "navigation") if cheap.get(k) not in (None, [], {})}
        if not cheap["structural_ok"]:
            cand.update(outcome="structural_invalid", failed_requirements=["structural_validation"], failure_category="static")
            stats["structural_invalid"] += 1
        elif not cheap["runtime_clean"]:
            cand.update(outcome="unreliable", failed_requirements=cheap["failed"] or ["execution_reliable"],
                        failure_category="runtime" if cheap.get("errors") else "legality")
            stats["unreliable"] += 1
        elif cheap["fingerprint"] in by_behaviour:
            cand.update(outcome="behaviour_duplicate", behaviour_duplicate_of=by_behaviour[cheap["fingerprint"]]["cid"], failed_requirements=cheap["failed"],
                        failure_category="duplicate")
            stats["behaviour_duplicates"] += 1
        else:
            by_behaviour[cheap["fingerprint"]] = e
            cand.update(outcome="screened_candidate", failed_requirements=cheap["failed"],
                        failure_category=None if cheap["dev_passed"] else ("cost" if "bounded_cost" in cheap["failed"] else "behaviour"))
            stats["dev_passed"] += bool(cheap["dev_passed"])
            e["eligible"] = True
        if cand.get("failure_category"):
            stats.setdefault("failure_categories", {})[cand["failure_category"]] = stats.setdefault("failure_categories", {}).get(cand["failure_category"], 0) + 1
        _dump(os.path.join(e["cdir"], "candidate.json"), cand)

    # ---- 4: deterministic shortlist
    ranked = sorted((e for e in entries if e.get("eligible")), key=lambda e: dev_rank(e["cheap"], e["k"]), reverse=True)
    shortlist = ranked[:d["shortlist"]]
    stats["shortlisted"] = len(shortlist)
    for rank, e in enumerate(shortlist, 1):
        e["cand"]["shortlist_rank"] = rank
        wf.log("shortlisted", candidate=e["cid"], rank=rank, dev_passed=e["cheap"]["dev_passed"], requirements_met=e["cheap"]["requirements_met"])

    status, reason, accepted_record, best, history, evaluated = "rejected_budget_exhausted", "no shortlisted candidate was accepted", None, None, [], []
    if not shortlist:
        status, reason = "rejected_no_candidate", "no sample was readable, structurally valid, reliable and behaviourally distinct"
    optimizer_left = d["optimizer_total_evaluations"]

    # ---- 5 and 6: optional parameter optimisation, then the full evaluation of the frozen source
    for e in shortlist:
        cand, source, proposal, cid, cdir = e["cand"], e["source"], e["proposal"], e["cid"], e["cdir"]
        final = {"cid": cid, "cdir": cdir, "source": source, "cand": cand, "proposal": proposal, "version": e["version"]}
        decl = params_mod.validate(source)
        reason_skip = None
        if not d["optimize_parameters"]:
            reason_skip = "optimization_disabled"
        elif optimizer_left <= 0:
            reason_skip = "evaluation_budget_exhausted"
        elif decl["status"] == "missing":
            reason_skip = "no_declaration"
        elif decl["status"] == "invalid":
            reason_skip = "invalid_declaration"
        else:
            sens = params_mod.sensitivity(source, lambda v: ev.screen_cheap(v, objective)["fingerprint"])
            cand["parameter_sensitivity"] = sens
            if not sens["sensitive"]:
                reason_skip = "parameters_do_not_change_development_behaviour"
        if reason_skip is None:
            stats["eligible_for_optimization"] += 1
            t = time.perf_counter()
            stats["optimization_attempts"] += 1
            res = optimize_candidate(ev, objective, source, min(d["optimizer_max_evaluations"], optimizer_left), d["optimizer_grid"])
            cost["optimizer_s"] += time.perf_counter() - t
            optimizer_left -= res["evaluations"]
            stats["optimizer_evaluations"] += res["evaluations"]
            stats["optimizer_equivalent_skipped"] += res["equivalent_skipped"]
            stats["parameterised"] += 1
            stats["candidates_with_changed_parameters"] += bool(res["changed"])
            stats["parameter_values_changed"] += sum(1 for k2, v2 in res["chosen_values"].items() if v2 != res["base_values"][k2])
            cand["optimization"] = {"status": "optimized", "changed": res["changed"], "evaluations": res["evaluations"]}
            record = {"skill_class": "llm_parameter_optimized" if res["changed"] else "pure_llm", "base_candidate": cid, "base_sha256": cand["sha256"],
                      "declared": res["declared"], "problems": res["problems"], "base_values": res["base_values"], "chosen_values": res["chosen_values"],
                      "changed": res["changed"], "reason": res["reason"], "evaluations": res["evaluations"], "budget": res["budget"], "grid_points": res["grid_points"],
                      "equivalent_skipped": res["equivalent_skipped"], "unusable_skipped": res["unusable_skipped"], "trace": res["trace"],
                      "evidence": "development pools only; the frozen source is evaluated afterwards by the protocol", "seconds": round(time.perf_counter() - t, 2)}
            _dump(os.path.join(cdir, "parameters.json"), record)
            cand["parameters"] = {k: record[k] for k in ("changed", "base_values", "chosen_values", "evaluations")}
            if res["changed"]:
                vcid = f"{cid}_p"
                vdir = os.path.join(wf.run_dir, "candidates", vcid)
                vcand = {"candidate_id": vcid, "objective_index": index, "version": e["version"], "revision": 0, "proposal": e["k"], "duplicate_attempt": 0, "outcome": None,
                         "sha256": source_hash(res["chosen_source"]), "capability_kind": source_kind(res["chosen_source"]), "search": "independent", "skill_class": "llm_parameter_optimized", "base_candidate": cid,
                         "parameters": record["chosen_values"], "fingerprint": code_fingerprint(res["chosen_source"]), "generation_s": 0.0,
                         **wf.normalization_of(res["chosen_source"])}
                wf.candidates.append(vcand)
                _text(os.path.join(vdir, "skill.py"), res["chosen_source"])
                tuned = dataclasses.replace(proposal, source=res["chosen_source"], description=proposal.description + " (parameters tuned on development evidence)")
                _dump(os.path.join(vdir, "proposal.json"), {"name": tuned.name, "description": tuned.description,
                                                             "applicability": tuned.applicability, "notes": tuned.notes})
                _dump(os.path.join(vdir, "parameters.json"), record)
                # the registered proposal must carry the evaluated (tuned) source: registration checks the report's source hash
                final = {"cid": vcid, "cdir": vdir, "source": res["chosen_source"], "cand": vcand, "proposal": tuned, "version": e["version"]}
                wf.log("parameters_chosen", candidate=vcid, base=cid, values=record["chosen_values"], evaluations=res["evaluations"])
        else:
            skip(reason_skip)
            cand["optimization"] = {"status": "skipped", "reason": reason_skip, "declaration": decl["status"]}
            if decl["status"] != "missing" and reason_skip != "optimization_disabled":
                wf.log("optimization_skipped", candidate=cid, reason=reason_skip, declaration_messages=decl["messages"][:3])
        fc = final["cand"]
        t = time.perf_counter()
        report = ev.evaluate(final["source"], objective, final["version"], final["cid"])
        fc["evaluation_s"] = round(time.perf_counter() - t, 3)
        cost["full_evaluation_s"] += fc["evaluation_s"]
        stats["full_evaluations"] += 1
        _dump(os.path.join(final["cdir"], "evaluation.json"), report)
        fc.update(outcome=report["status"], failed_requirements=report["failed_requirements"], last_stage=report["last_stage"], behaviour_fingerprint=report.get("behaviour_fingerprint"))
        proto = report.get("protocol") if isinstance(report.get("protocol"), dict) else {}
        if proto.get("evidence_level") is not None:
            fc["evidence_level"] = proto["evidence_level"]
        if "confirm_seeds_fresh" in proto:
            fc["confirm_seeds_fresh"] = proto["confirm_seeds_fresh"]
        elif "confirm_seed_fresh" in proto:
            fc["confirm_seed_fresh"] = proto["confirm_seed_fresh"]
        if report.get("last_stage") in ("heldout_pcf", "heldout_cf"):
            stats["confirmatory_stage_evaluations"] = stats.get("confirmatory_stage_evaluations", 0) + 1
            if str(proto.get("evidence_level") or "").startswith("exploratory"):
                stats["exploratory_reused_seed_evaluations"] = stats.get("exploratory_reused_seed_evaluations", 0) + 1
        wf.log("evaluated", candidate=final["cid"], status=report["status"], last_stage=report["last_stage"], failed=report["failed_requirements"][:8], sha256=fc["sha256"][:12])
        entry = dict(final, report=report, summary=summary_metrics(report))
        evaluated.append(entry)
        history.append({"version": final["version"], "sha256": fc["sha256"][:12], "status": report["status"], "last_stage": report["last_stage"], "failed": report["failed_requirements"][:6]})
        if best is None or rank_key(report) > rank_key(best["report"]):
            best = entry
        fc["best_so_far"] = best["cid"]
        stop = False
        if report["accepted"]:
            try:
                accepted_record = wf._register(objective, final["proposal"], report, history, call0, extra={"skill_class": fc["skill_class"] if "skill_class" in fc else "pure_llm",
                                                                                                       "search": "independent", "base_candidate": fc.get("base_candidate")})
            except RegistrationError as err:
                fc["outcome"], status, reason = "registration_refused", "rejected_registration_refused", str(err)
            else:
                fc["skill_id"] = accepted_record["skill_id"]
                status, reason = "accepted", f"accepted as {accepted_record['skill_id']} v{accepted_record['version']}"
            stop = True
        elif report.get("screened"):
            status, reason, stop = "screened", "passed every development stage; confirmation on fresh seeds is pending (not registered)", True
            fc["screened"] = True
        _dump(os.path.join(final["cdir"], "candidate.json"), fc)
        if stop:
            break

    # ---- critic: advisory, for the record
    if best is not None and d["critic_mode"] == "llm":
        wf._advisory_critique(objective, best["source"], best["report"], history, best["cdir"], best["cid"], None, 0)
    if best is not None:
        best["cand"]["best_of_objective"] = True
        _dump(os.path.join(best["cdir"], "candidate.json"), best["cand"])
    stats["seconds"] = {k: round(v, 3) for k, v in cost.items()}
    stats["programmer_calls"] = sum(1 for c in wf.agents.recorder.calls[call0:] if c["role"] == "programmer")
    stats["critic_calls"] = sum(1 for c in wf.agents.recorder.calls[call0:] if c["role"] == "critic")
    _dump(os.path.join(odir, "search.json"), stats)
    wf.lib.record_attempt({
        "run_id": wf.run_id, "objective_name": objective.name, "signature": objective.signature,
        "outcome": "accepted" if status == "accepted" else ("screened" if status == "screened" else "rejected"), "status": status, "reason": reason,
        "objective_source": wf.objective_source, "skill_id": accepted_record["skill_id"] if accepted_record else None, "versions_tried": len(evaluated),
        "best_metrics": None if best is None else {"version": best["version"], "failed": best["report"]["failed_requirements"][:6], "dev_mean_effect": best["summary"]["dev_mean_effect"],
                                                  "dev_coverage": best["summary"]["dev_coverage"]}, "origin": wf.origin})
    wf._flush_calls()
    return {"index": index, "status": status, "reason": reason, "objective": objective.to_dict(), "candidates": [c for c in wf.candidates if c["objective_index"] == index],
            "best_candidate": best["cid"] if best else None, "skill_id": accepted_record["skill_id"] if accepted_record else None, "search": stats}
