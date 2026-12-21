"""Tests for the Skill Library (lab/skills.py), its HTTP routes and its pages.

    .\\.venv\\Scripts\\python -m unittest tests.test_skills -v

Synthetic libraries and discovery runs are built in temporary folders (accepted, diagnostic, rejected, screened, invalid, duplicate, optimized,
partially written); a second group of tests reads the repository's real runs/ when it exists and is skipped otherwise. Nothing is trained,
discovered, executed or registered, and runs/ is never written to (imports go to a temporary folder)."""
import hashlib, io, json, os, shutil, subprocess, sys, tempfile, threading, unittest, urllib.request, zipfile
from http.server import ThreadingHTTPServer
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from lab import library as L          # noqa: E402
from lab import server as S           # noqa: E402
from lab import skills as K           # noqa: E402
from skillforge import config as C    # noqa: E402

STATIC = os.path.join(ROOT, "lab", "static")
REAL_RUNS = os.path.join(ROOT, "runs")

SRC_FLEE = "def skill(state):\n    here = state.player.tile\n    if state.player.tile in danger_tiles(state, 2):\n        return opposite(state.player.direction)\n    return None\n"
SRC_PARAM = ("PARAM_RADIUS = 2\nPARAM_RADIUS_MIN = 1\nPARAM_RADIUS_MAX = 4\n\ndef skill(state):\n    if state.player.tile in danger_tiles(state, PARAM_RADIUS):\n"
             "        return 1\n    return None\n")
SRC_PARAM3 = SRC_PARAM.replace("PARAM_RADIUS = 2", "PARAM_RADIUS = 3")


def sha(src):
    return K.source_hash(src)


def wj(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f)


def wt(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(text)


def req(name, value, threshold, passed, op=">="):
    return {"name": name, "value": value, "threshold": threshold, "passed": passed, "op": op, "detail": f"detail of {name}"}


def old_report(accepted, cand_id, source, last="dev_gameplay", mode_keys=True):
    """A report of the older (global, forced-activation) protocol: no `protocol` block, stages dev / dev_gameplay."""
    reqs = [req("structural_validation", 0, "no issues", True, None), req("dev:coverage", 0.6, 0.3, True), req("dev:objective_effect", 0.7, 0.5, True)]
    if last == "dev_gameplay":
        reqs += [req("dev_gameplay:survival", 0.7, 0.9, False), req("dev_gameplay:pellets", 1.0, 0.9, True)]
    return {"accepted": accepted, "candidate_id": cand_id, "config": {"config_hash": "aaaa1111aaaa1111"}, "evaluator_version": "3", "failed_requirements": [r["name"] for r in reqs if not r["passed"]],
            "failure_examples": [], "feedback": "Evaluator status: rejected.\nStages: ...", "last_stage": last, "objective": {"name": "chase", "situation": "frightened_present", "metric": "frightened_distance_gain"},
            "requirements": reqs, "scenarios": {}, "source_sha256": sha(source), "stages": {"structural": {"passed": True}, "dev": {"errors": 0}, ("dev_gameplay" if mode_keys else "dev"): {"episodes": 16}},
            "status": "accepted" if accepted else "rejected", "version": 1, "evidence": {"dev": {"states": 400}}}


def new_report(cand_id, source, accepted=False, protocol_hash="5706baad6327e54e", version="3", failed=True):
    reqs = [req("structural_validation", 0, "no issues", True, None), req("dev:execution_reliable", 0, "error rate <= 0.0", True, None), req("dev:legal_actions", 0, "masked-action rate <= 0.0", True, None),
            req("dev:deterministic", 0, 0, True, "=="), req("dev:bounded_cost", 1438.7, "mean interpreter steps <= 8000", True, None), req("dev:coverage", 0.67, 0.3, True),
            req("dev:objective_effect", 0.83, 0.5, True), req("dev_pcf:replay_integrity", 0, 0, True, "=="),
            req("dev_pcf:net_benefit", {"lower_bound": -0.2, "mean": -0.07}, {"lower_bound": 0.0, "mean": 0.1}, not failed),
            req("dev_pcf:pellet_advantage", {"lower_bound": -5.3, "mean": -0.5}, 0.0, not failed), req("dev_pcf:no_harm_speedrun_ent001_ppo", {"net_benefit": -0.17}, {"net_benefit": 0.0}, not failed)]
    return {"accepted": accepted, "candidate_id": cand_id, "config": {"config_hash": "bbbb2222bbbb2222"}, "evaluator_version": "4", "failed_requirements": [r["name"] for r in reqs if not r["passed"]],
            "failure_examples": ["example one"], "feedback": "Evaluator status: rejected (last stage run: dev_pcf).\nStages: ...", "last_stage": "dev_pcf",
            "objective": {"name": "avoid_ghost_flee", "situation": "danger_near", "metric": "danger_distance_gain"}, "profile": {"kind": "locally_effective_globally_harmful", "basis": "x"},
            "protocol": {"config_hash": "bbbb2222bbbb2222", "confirm_seeds": [9341, 9342], "confirm_seeds_fresh": True, "evaluator_version": "4", "evidence_level": "confirmatory", "mode": "ppo_relative",
                         "outcome": "reward", "ppo_relative_protocol": version, "protocol_hash": protocol_hash, "references": [{"name": "speedrun_ppo", "model_sha256": "9b4615ad6de84c14" + "0" * 48, "run": "runs/x",
                                                                                                                       "algorithm": "MaskablePPO", "reward_objective": "speedrun", "eval_hash": "7d0b"}]},
            "requirements": reqs, "scenarios": {"dev_seed": 101}, "source_sha256": sha(source), "stages": {"structural": {"passed": True}, "dev": {"errors": 0}, "dev_pcf": {"seed": 101, "summary": {}},
                                                                                                             "heldout": {"skipped": True}}, "status": "rejected", "version": 7, "evidence": {"dev": {"states": 400}}}


def build_runs(tmp):
    """A small but complete world: one library (registered llm skill, a mock-origin skill, a diagnostic), a refinement run, an independent run, a hybrid experiment."""
    runs = os.path.join(tmp, "runs")
    lib = os.path.join(runs, "acceptedlib")                                 # a directory NAME says nothing: status comes from the records
    run_a = os.path.join(lib, "discovery", "RUN-A")
    run_b = os.path.join(runs, "exp_search", "independent_opt", "s1", "discovery", "RUN-B")
    # --- library -----------------------------------------------------------
    def record(sid, name, src, origin, status, **prov):
        return {"schema": 1, "skill_id": sid, "version": 1, "name": name, "description": f"{name} description", "applicability": "frightened_present", "origin": origin, "status": status,
                "api_version": "2", "language": "skillforge-restricted-python-1", "sha256": sha(src), "objective": {"name": "chase", "situation": "frightened_present", "metric": "frightened_distance_gain", "description": "step toward food", "min_coverage": 0.1, "min_effect": 0.5},
                "acceptance": {"mode": "specialist", "protocol_hash": "0fd9204c94866b42", "evaluator_version": "4", "evidence_level": "confirmatory"},
                "evaluation": old_report(status == "accepted", "0_v2", src, last="dev", mode_keys=False) if status == "accepted" else {}, "provenance": {"run_id": "RUN-A", "provider": "ollama", **prov}}
    wj(os.path.join(lib, "library.json"), {"schema": 1, "next_id": 4, "skills": [{"skill_id": "skill_001", "name": "chase_edible", "latest_version": 1, "origin": "llm"},
                                                                                {"skill_id": "skill_002", "name": "mock_skill", "latest_version": 1, "origin": "mock"},
                                                                                {"skill_id": "diag_001", "name": "diag_flee", "latest_version": 1, "origin": "diagnostic"}]})
    src1 = "def skill(state):\n    return None\n"
    for sid, name, src, origin, status, prov in (("skill_001", "chase_edible", SRC_FLEE, "llm", "accepted", {}), ("skill_002", "mock_skill", src1, "mock", "accepted", {"provider": "mock"}),
                                                  ("diag_001", "diag_flee", SRC_PARAM, "diagnostic", "diagnostic", {"diagnostic": True, "note": "hand-written diagnostic control", "run_id": None})):
        d = os.path.join(lib, "skills", sid, "v1")
        wj(os.path.join(d, "record.json"), record(sid, name, src, origin, status, **prov))
        wt(os.path.join(d, "skill.py"), src)
    mh = "ab" * 32
    wj(os.path.join(lib, "manifests", f"nonproduction_{mh}.json"), {"schema": 1, "manifest_hash": mh, "production": False, "api_version": "2", "language": "skillforge-restricted-python-1", "n_primitive": 5, "action_space_size": 7,
                                                                    "primitive_actions": ["noop", "up", "down", "left", "right"], "skill_information": "info",
                                                                    "skills": [{"skill_id": "diag_001", "version": 1, "name": "diag_flee", "origin": "diagnostic", "sha256": sha(SRC_PARAM), "action_index": 5},
                                                                               {"skill_id": "skill_001", "version": 1, "name": "chase_edible", "origin": "llm", "sha256": sha(SRC_FLEE), "action_index": 6}]})
    # --- refinement run (older protocol, critic) ----------------------------
    wj(os.path.join(run_a, "run.json"), {"run_id": "RUN-A", "backend": "direct", "provider": "ollama", "origin": "llm", "agents": {"programmer": {"model": "qwen2.5-coder:7b", "temperature": 0.2}},
                                          "config": {"acceptance": {"mode": "specialist"}, "discovery": {"critic_mode": "llm"}}, "evaluator_version": "4", "budgets": {"max_revisions": 3}})
    wj(os.path.join(run_a, "result.json"), {"status": "accepted", "objectives": [{"outcome": "accepted"}], "metrics": {}})
    wj(os.path.join(run_a, "objectives", "0", "objective.json"), {"name": "chase", "situation": "frightened_present", "metric": "frightened_distance_gain", "description": "step toward food"})
    wt(os.path.join(run_a, "objectives", "0", "curriculum_response0.txt"), "curriculum raw reply")
    wt(os.path.join(run_a, "events.jsonl"), json.dumps({"kind": "objective", "name": "chase"}) + "\n" + json.dumps({"kind": "evaluation", "candidate": "0_v1", "accepted": False}) + "\n" + '{"kind": "evalu')   # last line partial
    wj(os.path.join(run_a, "llm_calls.json"), [{"role": "programmer", "model": "qwen2.5-coder:7b", "seed": 1, "meta": {"candidate": "0_v1"}, "duration_s": 2.0, "parse": {"ok": True, "problems": []}, "response": "reply v1",
                                                 "messages": [{"role": "user", "content": "prompt text " * 5}], "prompt_tokens": 100, "completion_tokens": 10, "finish_reason": "stop"},
                                                {"role": "critic", "model": "qwen2.5-coder:7b", "seed": 2, "meta": {"candidate": "0_v1"}, "response": "critic reply", "messages": []}])
    src_v1 = SRC_FLEE.replace("danger_tiles(state, 2)", "danger_tiles(state, 1)")
    for cid, src, outcome, accepted in (("0_v1", src_v1, "rejected", False), ("0_v2", SRC_FLEE, "accepted", True)):
        d = os.path.join(run_a, "candidates", cid)
        wj(os.path.join(d, "candidate.json"), {"candidate_id": cid, "objective_index": 0, "outcome": outcome, "sha256": sha(src), "version": int(cid[-1]), "proposal": 0, "revision": int(cid[-1]) - 1,
                                               "last_stage": "dev_gameplay" if not accepted else "heldout_cf", "failed_requirements": [] if accepted else ["dev_gameplay:survival"], "behaviour_fingerprint": "fp" + cid,
                                               **({"skill_id": "skill_001"} if accepted else {})})
        wt(os.path.join(d, "skill.py"), src)
        wj(os.path.join(d, "proposal.json"), {"name": "chase_edible", "description": "go to food", "applicability": "frightened_present", "notes": ""})
        wj(os.path.join(d, "evaluation.json"), old_report(accepted, cid, src, last="dev_gameplay"))
        wt(os.path.join(d, "programmer_response0.txt"), f"programmer raw reply for {cid}")
    wj(os.path.join(run_a, "candidates", "0_v1", "critique.json"), {"verdict": "revise", "issues": ["too aggressive"], "instructions": ["be careful"]})
    # --- independent sampling run (protocol 3, optimization) ----------------------
    wj(os.path.join(run_b, "run.json"), {"run_id": "RUN-B", "environment": "pacman", "search": "independent", "backend": "direct", "provider": "ollama", "origin": "llm",
                                          "agents": {"programmer": {"model": "qwen2.5-coder:7b", "temperature": 0.2}}, "knowledge": {"name": "K1P"}, "evaluator_version": "4",
                                          "config": {"acceptance": {"mode": "ppo_relative"}, "discovery": {"critic_mode": "none", "optimize_parameters": True, "sampling_budget": 16, "shortlist": 3}}})
    # no result.json yet: the run may still be running
    wj(os.path.join(run_b, "objectives", "0", "objective.json"), {"name": "avoid_ghost_flee", "situation": "danger_near", "metric": "danger_distance_gain", "description": "flee"})
    wj(os.path.join(run_b, "objectives", "0", "search.json"), {"budget": 16, "calls_used": 6, "declaration_mode": "optional", "optimization_skipped": {"no_declaration": 2}, "eligible_for_optimization": 1})

    def cand(cid, outcome, src=None, **kw):
        d = os.path.join(run_b, "candidates", cid)
        wj(os.path.join(d, "candidate.json"), {"candidate_id": cid, "objective_index": 0, "outcome": outcome, "sha256": sha(src) if src else "0" * 64, "version": 1, "proposal": int(cid.split("_s")[1].split("_")[0]), "revision": 0,
                                               "search": "independent", "skill_class": kw.pop("skill_class", "pure_llm"), **kw})
        if src:
            wt(os.path.join(d, "skill.py"), src)
            wj(os.path.join(d, "proposal.json"), {"name": "avoid_ghost_flee", "description": "flees", "applicability": "danger_near"})
        return d
    cand("0_s1", "unreliable", SRC_FLEE, last_stage="dev", dev_requirements_met=3, dev_requirements_total=9, failed_requirements=["dev:execution_reliable"])
    cand("0_s2", "duplicate", SRC_FLEE, duplicate_of="0_s1")
    cand("0_s3", "screened_candidate", SRC_FLEE + "\n# s3\n", last_stage="dev", dev_requirements_met=9, dev_requirements_total=9, shortlist_rank=2,
         declaration={"status": "missing", "attempts": 1, "messages": ["add PARAM_X"], "parameters": []}, optimization={"status": "skipped", "reason": "no_declaration", "declaration": "missing"})
    d4 = cand("0_s4", "rejected", SRC_PARAM, last_stage="dev_pcf", failed_requirements=["dev_pcf:net_benefit"], declaration={"status": "valid", "attempts": 1, "messages": [], "parameters": ["PARAM_RADIUS"]})
    wj(os.path.join(d4, "evaluation.json"), new_report("0_s4", SRC_PARAM))
    wj(os.path.join(d4, "parameters.json"), {"base_candidate": "0_s4", "base_sha256": sha(SRC_PARAM), "base_values": {"PARAM_RADIUS": 2}, "chosen_values": {"PARAM_RADIUS": 3}, "changed": True, "budget": 8, "evaluations": 3,
                                              "grid_points": 5, "declared": [{"name": "PARAM_RADIUS", "default": 2, "min": 1, "max": 4, "type": "int"}], "reason": "a strictly better rank key was found", "problems": [],
                                              "skill_class": "llm_parameter_optimized", "equivalent_skipped": 0, "unusable_skipped": 0, "seconds": 0.3, "evidence": "development pools only",
                                              "trace": [{"label": "defaults", "values": {"PARAM_RADIUS": 2}, "fitness": {"requirements_met": 5, "requirements_total": 9, "net": None, "net_lb": None, "failed": ["coverage"], "sha256": sha(SRC_PARAM)}},
                                                        {"label": "PARAM_RADIUS=3", "values": {"PARAM_RADIUS": 3}, "fitness": {"requirements_met": 8, "requirements_total": 9, "net": 0.1, "net_lb": -0.1, "failed": [], "sha256": sha(SRC_PARAM3)}},
                                                        {"label": "PARAM_RADIUS=4", "values": {"PARAM_RADIUS": 4}, "fitness": {"requirements_met": 6, "requirements_total": 9}}]})
    dp = cand("0_s4_p", "rejected", SRC_PARAM3, skill_class="llm_parameter_optimized", base_candidate="0_s4", parameters={"PARAM_RADIUS": 3}, last_stage="dev_pcf", failed_requirements=["dev_pcf:net_benefit"])
    wj(os.path.join(dp, "evaluation.json"), new_report("0_s4_p", SRC_PARAM3))
    shutil.copy(os.path.join(d4, "parameters.json"), os.path.join(dp, "parameters.json"))
    cand("0_s5", "malformed_response")                                       # reply never became code: no skill.py
    wt(os.path.join(run_b, "candidates", "0_s5", "programmer_response0.txt"), "not json")
    os.makedirs(os.path.join(run_b, "candidates", "0_s6"))
    wt(os.path.join(run_b, "candidates", "0_s6", "candidate.json"), '{"candidate_id": "0_s6", "outcom')   # being written right now
    cand("0_s7", "structural_invalid", "def skill(state:\n")
    wj(os.path.join(run_b, "llm_calls.json"), [{"role": "programmer", "model": "qwen2.5-coder:7b", "seed": 7, "meta": {"candidate": "0_s4", "sample": 3}, "response": "r", "messages": [{"role": "user", "content": "p"}],
                                                 "parse": {"ok": True, "problems": []}}])
    return runs


def hybrid_run(runs, name="hyb_B", skills=((("diag_001"), SRC_PARAM),), with_telemetry=True):
    cfg = C.load_config(None, [])
    cfg["hybrid"] = {"manifest": "m.json", "library": "lib", "allow_non_production": True}
    d = os.path.join(runs, name)
    wj(os.path.join(d, "config.json"), cfg)
    th, eh = L.config_hashes(cfg)
    names = [f"{sid}@v1" for sid, _ in skills]
    wj(os.path.join(d, "meta.json"), {"training_hash": th, "eval_hash": eh, "seed": 1, "hybrid": {"manifest_hash": "ab" * 32, "action_space_size": 5 + len(skills), "n_primitive": 5, "api_version": "2", "mask_mode": "stationary",
                                                                                                    "steps_per_selection": 1, "action_map": ["noop", "up", "down", "left", "right"] + names,
                                                                                                    "skills": [{"skill_id": sid, "version": 1, "sha256": sha(src)} for sid, src in skills]}})
    if with_telemetry:
        acts = [{"name": n, "chosen": 1, "chosen_rate": 0.1, "available_rate": 0.5, "chosen_when_available": 0.2} for n in ("noop", "up", "down", "left", "right")] + \
               [{"name": n, "chosen": 5, "chosen_rate": 0.3, "available_rate": 0.9, "chosen_when_available": 0.33} for n in names]
        tele = {"steps": 1000, "episodes": 10, "actions": acts, "skill_selection_rate": 0.3, "never_chosen_skills": [], "mean_interpreter_steps": 1300.0,
                "commitment": {"skill_runs": 200, "skill_steps": 300, "mean_run_length": 1.5, "max_run_length": 9, "run_length_histogram": {"1": 150}, "reselect_rate_when_available": 0.3,
                               "per_skill": {n: {"runs": 100, "mean_run_length": 1.5, "max_run_length": 9, "reselect_rate_when_available": 0.3} for n in names}}}
        wj(os.path.join(d, "hybrid_telemetry.json"), tele)
        wt(os.path.join(d, "hybrid_eval.jsonl"), json.dumps({"label": "final", "timesteps": 1000, "suites": {"det_fixed": tele}}) + "\n" + '{"label": "par')
    return d


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="sf_skills_test_")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.runs = build_runs(self.tmp)
        self.cat = K.Catalogue(runs_dir=self.runs)

    def by_name(self, name, kind=None):
        return next(e for e in self.cat.entries() if e["name"] == name and (kind is None or e["kind"] == kind))

    def cid(self, cand, run="RUN-B"):
        return next(e["id"] for e in self.cat.entries() if e["kind"] == "candidate" and e["id"].endswith(f"{run}:{cand}"))


class Catalogue(Base):
    def test_discovery_finds_libraries_runs_and_candidates(self):
        sc = self.cat.scan()
        self.assertEqual(len(sc["libraries"]), 1)
        self.assertEqual(len(sc["runs"]), 2)                                # the run inside the library and the independent run
        kinds = {e["kind"] for e in self.cat.entries()}
        self.assertEqual(kinds, {"library", "candidate"})

    def test_status_classification_comes_from_records_not_names(self):
        st = {e["name"] if e["kind"] == "library" else e["id"].split(":")[-1]: e["status"] for e in self.cat.entries()}
        self.assertEqual(st["chase_edible"], "registered_production")
        self.assertEqual(st["mock_skill"], "registered_other")              # accepted record but origin mock: not production eligible
        self.assertEqual(st["diag_flee"], "diagnostic")
        self.assertEqual(st["0_v1"], "rejected")
        self.assertEqual(st["0_s1"], "invalid")                             # unreliable
        self.assertEqual(st["0_s2"], "duplicate")
        self.assertEqual(st["0_s3"], "screened")
        self.assertEqual(st["0_s4"], "rejected")
        self.assertEqual(st["0_s5"], "invalid")                             # malformed reply
        self.assertEqual(st["0_s7"], "invalid")                             # structural error
        self.assertNotIn("0_v2", st)                                         # folded into the registered skill it became

    def test_directory_name_does_not_make_a_skill_accepted(self):
        # the library folder is called "acceptedlib"; the rejected candidates in the run inside it stay rejected and a record that is not accepted is not production
        rec_path = os.path.join(self.runs, "acceptedlib", "skills", "skill_002", "v1", "record.json")
        rec = json.load(open(rec_path))
        rec["status"] = "rejected"
        wj(rec_path, rec)
        cat = K.Catalogue(runs_dir=self.runs)
        e = next(x for x in cat.entries() if x["name"] == "mock_skill")
        self.assertEqual(e["status"], "unclassified")
        self.assertFalse(e["production_eligible"])
        self.assertEqual(next(x for x in cat.entries() if x["id"].endswith("RUN-A:0_v1"))["status"], "rejected")

    def test_production_needs_accepted_llm_origin_and_registered_provider(self):
        ok = self.by_name("chase_edible")
        self.assertTrue(ok["production_eligible"] and ok["registered"])
        self.assertFalse(self.by_name("mock_skill")["production_eligible"])
        self.assertFalse(self.by_name("diag_flee")["production_eligible"])
        self.assertEqual(self.cat.listing()["counts"]["production"], 1)

    def test_a_candidate_whose_report_does_not_say_accepted_is_not_accepted(self):
        p = os.path.join(self.runs, "exp_search", "independent_opt", "s1", "discovery", "RUN-B", "candidates", "0_s4", "candidate.json")
        c = json.load(open(p))
        c["outcome"] = "accepted"                                           # the evaluation.json beside it says rejected
        wj(p, c)
        e = next(x for x in K.Catalogue(runs_dir=self.runs).entries() if x["id"].endswith("RUN-B:0_s4"))
        self.assertEqual(e["status"], "unclassified")

    def test_accepted_without_a_library_twin_is_accepted_unregistered(self):
        shutil.rmtree(os.path.join(self.runs, "acceptedlib", "skills", "skill_001"))
        wj(os.path.join(self.runs, "acceptedlib", "library.json"), {"schema": 1, "skills": []})
        e = next(x for x in K.Catalogue(runs_dir=self.runs).entries() if x["id"].endswith("RUN-A:0_v2"))
        self.assertEqual(e["status"], "accepted_unregistered")
        self.assertFalse(e["registered"] or e["production_eligible"])

    def test_skill_classes_and_optimization_status(self):
        self.assertEqual(self.by_name("diag_flee")["skill_class"], "diagnostic")
        self.assertEqual(next(e for e in self.cat.entries() if e["id"].endswith("0_s1"))["skill_class"], "pure_llm")
        p = next(e for e in self.cat.entries() if e["id"].endswith("0_s4_p"))
        self.assertEqual((p["skill_class"], p["optimization"]["status"]), ("llm_parameter_optimized", "optimized"))
        self.assertEqual(next(e for e in self.cat.entries() if e["id"].endswith("RUN-B:0_s4"))["optimization"]["status"], "has_optimized_variant")
        self.assertEqual(next(e for e in self.cat.entries() if e["id"].endswith("0_s3"))["optimization"]["status"], "skipped")

    def test_refinement_candidates_without_a_recorded_class_are_labelled_inferred(self):
        e = next(x for x in self.cat.entries() if x["id"].endswith("RUN-A:0_v1"))
        self.assertEqual(e["skill_class"], "pure_llm")
        self.assertIn("inferred", e["skill_class_source"])

    def test_listing_has_facets_status_help_and_light_entries(self):
        lst = self.cat.listing()
        for k in ("environment", "status", "skill_class", "objective", "situation", "run", "model", "backend", "protocol", "optimization", "version", "search"):
            self.assertIn(k, lst["facets"])
        self.assertEqual(lst["facets"]["search"].get("independent"), 7)
        self.assertTrue(all("source" not in e and not any(k.startswith("_") for k in e) for e in lst["entries"]))
        self.assertIn("help", lst["status"]["rejected"])

    def test_partially_written_and_missing_files_are_reported_not_fatal(self):
        self.assertTrue(any("0_s6" in p and "unreadable" in p for p in self.cat.listing()["problems"]))
        s5 = next(e for e in self.cat.entries() if e["id"].endswith("0_s5"))
        self.assertFalse(s5["has"]["source"])
        d = self.cat.detail(s5["id"])
        self.assertFalse(d["source"]["available"])
        self.assertIn("source", d["fields"]["missing"])

    def test_empty_runs_folder_is_a_useful_state(self):
        empty = os.path.join(self.tmp, "empty")
        os.makedirs(empty)
        lst = K.Catalogue(runs_dir=empty).listing()
        self.assertEqual((lst["counts"]["total"], lst["counts"]["production"]), (0, 0))
        self.assertIn("pacman", lst["environments"])
        self.assertEqual(K.Catalogue(runs_dir=os.path.join(self.tmp, "does_not_exist")).listing()["entries"], [])

    def test_zero_production_skills_still_lists_candidates_and_diagnostics(self):
        shutil.rmtree(os.path.join(self.runs, "acceptedlib", "skills", "skill_001"))
        lst = K.Catalogue(runs_dir=self.runs).listing()
        self.assertEqual(lst["counts"]["production"], 0)
        self.assertGreater(lst["status"]["rejected"]["count"], 0)
        self.assertEqual(lst["status"]["diagnostic"]["count"], 1)


class Source(Base):
    def test_source_hash_is_recomputed_and_checked(self):
        d = self.cat.detail(self.by_name("chase_edible")["id"])
        self.assertTrue(d["source"]["hash_verified"])
        self.assertEqual(d["source"]["recomputed_sha256"], sha(SRC_FLEE))
        wt(os.path.join(self.runs, "acceptedlib", "skills", "skill_001", "v1", "skill.py"), SRC_FLEE + "\n# tampered\n")
        d2 = K.Catalogue(runs_dir=self.runs).detail(self.by_name("chase_edible")["id"])
        self.assertFalse(d2["source"]["hash_verified"])

    def test_static_analysis_never_executes_and_reports_helpers_parameters_and_actions(self):
        a = K.analyse_source(SRC_PARAM)
        self.assertEqual(a["parameters"], [{"name": "PARAM_RADIUS", "default": 2, "min": 1, "max": 4}])
        self.assertEqual(a["helpers"], ["danger_tiles"])
        self.assertEqual(a["returns"], [1])
        self.assertTrue(a["returns_none"])
        bad = K.analyse_source("def skill(state:\n")
        self.assertFalse(bad["syntax_ok"])
        marker = os.path.join(self.tmp, "ran")
        K.analyse_source(f"open({marker!r}, 'w').write('x')\ndef skill(state):\n    return None\n")
        self.assertFalse(os.path.exists(marker))

    def test_detail_reports_what_is_missing_honestly(self):
        d = self.cat.detail(self.by_name("diag_flee")["id"])
        self.assertIn("evaluation report", d["fields"]["missing"])
        self.assertIn("discovery history", d["fields"]["missing"])
        self.assertEqual(d["environment_source"], "assumed")
        self.assertEqual(d["skill_api"]["version"], "2")

    def test_source_route_is_a_download_of_the_stored_text(self):
        out = K.route("GET", ["source"], {"id": [self.by_name("chase_edible")["id"]]}, runs_dir=self.runs)
        self.assertIsInstance(out, K.Raw)
        self.assertEqual(out.body.decode(), SRC_FLEE)
        self.assertTrue(out.filename.endswith(".py"))

    def test_unknown_id_and_traversal_are_rejected(self):
        for bad in ("cand:../../etc:x", "lib:nope:skill_001:v1", "", "imp:../x"):
            with self.assertRaises(L.LibraryError):
                self.cat.detail(bad)


class Evaluation(Base):
    def test_older_protocol_without_a_protocol_block_is_presented_and_marked_inferred(self):
        ev = self.cat.evaluation(next(e["id"] for e in self.cat.entries() if e["id"].endswith("RUN-A:0_v1")))
        self.assertTrue(ev["available"])
        self.assertEqual((ev["protocol"]["mode"], ev["protocol"]["mode_inferred"], ev["protocol"]["hash"]), ("global", True, None))
        self.assertIn("predates", ev["protocol"]["note"])
        st = {s["key"]: s["status"] for s in ev["stages"]}
        self.assertEqual(st["dev_gameplay"], "failed")
        self.assertEqual(st["heldout"], "not_run")                          # never reached is not failed
        self.assertEqual(st["heldout_gameplay"], "not_run")

    def test_newer_protocol_shows_hash_version_references_and_unreached_stages(self):
        ev = self.cat.evaluation(self.cid("0_s4"))
        p = ev["protocol"]
        self.assertEqual((p["mode"], p["hash"], p["version"], p["evaluator_version"]), ("ppo_relative", "5706baad6327e54e", "3", "4"))
        self.assertEqual(p["references"][0]["name"], "speedrun_ppo")
        st = {s["key"]: s["status"] for s in ev["stages"]}
        self.assertEqual((st["structural"], st["dev"], st["dev_pcf"], st["heldout"], st["heldout_pcf"]), ("passed", "passed", "failed", "not_run", "not_run"))
        self.assertIn("dev_pcf:net_benefit", ev["failed"])

    def test_every_requirement_has_value_threshold_status_stage_and_evidence(self):
        ev = self.cat.evaluation(self.cid("0_s4"))
        r = next(x for x in ev["requirements"] if x["base"] == "net_benefit")
        self.assertEqual((r["stage"], r["passed"], r["category"]), ("dev_pcf", False, "Counterfactual benefit"))
        self.assertEqual(r["threshold"], {"lower_bound": 0.0, "mean": 0.1})
        self.assertIn("detail", r)
        cats = {c["category"] for c in ev["categories"]}
        self.assertTrue({"Structural validation", "Runtime reliability", "Legal actions", "Determinism", "Execution cost", "Coverage", "Objective effect", "Counterfactual benefit"} <= cats)

    def test_environment_metadata_supplies_game_specific_labels(self):
        ev = self.cat.evaluation(self.cid("0_s4"))
        r = next(x for x in ev["requirements"] if x["base"] == "pellet_advantage")
        self.assertEqual(r["label"], "Pellet advantage over the reference policy")        # from ENVIRONMENTS["pacman"], not from skills.py
        self.assertNotIn("pellet", json.dumps(K.REQUIREMENT_LABELS))

    def test_unknown_environment_gets_generic_labels_and_no_error(self):
        ev = K.normalise_evaluation(new_report("x", SRC_PARAM), env_id="tetris_not_registered")
        self.assertEqual(ev["environment"], "tetris_not_registered")
        r = next(x for x in ev["requirements"] if x["base"] == "pellet_advantage")
        self.assertEqual(r["label"], "Pellet advantage")                                   # humanised, no game knowledge assumed
        self.assertFalse(K.environment_info("tetris_not_registered")["known"])

    def test_library_skill_uses_the_report_stored_with_its_record(self):
        ev = self.cat.evaluation(self.by_name("chase_edible")["id"])
        self.assertTrue(ev["available"] and ev["accepted"])
        self.assertEqual(ev["protocol"]["hash"], "0fd9204c94866b42")                       # from the record's acceptance block

    def test_screened_candidate_has_no_report_and_says_why(self):
        ev = self.cat.evaluation(self.cid("0_s3"))
        self.assertFalse(ev["available"])
        self.assertEqual(ev["screening"]["requirements"], {"met": 9, "total": 9})

    def test_unreadable_report_is_not_an_error(self):
        wt(os.path.join(self.runs, "exp_search", "independent_opt", "s1", "discovery", "RUN-B", "candidates", "0_s4", "evaluation.json"), '{"accepted": fal')
        ev = K.Catalogue(runs_dir=self.runs).evaluation(self.cid("0_s4"))
        self.assertFalse(ev["available"])
        self.assertIn("still being written", ev["reason"])

    def test_comparability_flags_protocol_and_reference_differences(self):
        a = K.normalise_evaluation(new_report("a", SRC_PARAM), "pacman")
        b = K.normalise_evaluation(new_report("b", SRC_PARAM, protocol_hash="b34037ac5e9680fa", version="2"), "pacman")
        old = K.normalise_evaluation(old_report(False, "o", SRC_PARAM), "pacman")
        self.assertEqual(K.comparability(a, a), [])
        why = " ".join(K.comparability(a, b))
        self.assertIn("protocol hashes differ", why)
        self.assertIn("protocol versions differ", why)
        why2 = " ".join(K.comparability(a, old))
        self.assertIn("evaluation modes differ", why2)
        self.assertIn("evaluator versions differ", why2)
        self.assertNotEqual(a["protocol"]["comparability_key"], b["protocol"]["comparability_key"])


class History(Base):
    def test_refinement_history_has_critic_revisions_events_calls_and_partial_lines(self):
        h = self.cat.history(next(e["id"] for e in self.cat.entries() if e["id"].endswith("RUN-A:0_v1")))
        self.assertEqual((h["workflow"], h["has_critic"]), ("refine", True))
        self.assertEqual({r["relation"] for r in h["lineage"]}, {"revision"})
        self.assertEqual([c["role"] for c in h["calls"]], ["programmer", "critic"])
        self.assertEqual(h["critique"]["verdict"], "revise")
        self.assertEqual(h["curriculum_response"], "curriculum raw reply")
        self.assertEqual(h["event_lines_unreadable"], 1)                                  # the half-written last line is skipped, not fatal
        self.assertEqual(h["responses"][0]["text"], "programmer raw reply for 0_v1")
        self.assertEqual(h["objective"]["name"], "chase")

    def test_independent_run_distinguishes_proposals_from_optimized_variants_and_has_no_critic(self):
        h = self.cat.history(self.cid("0_s4"))
        self.assertEqual((h["workflow"], h["has_critic"]), ("independent", False))
        rel = {r["id"]: r["relation"] for r in h["lineage"]}
        self.assertEqual(rel["0_s1"], "independent proposal")
        self.assertEqual(rel["0_s4_p"], "optimized variant")
        self.assertEqual(h["search"]["calls_used"], 6)
        self.assertEqual(h["settings"]["sampling_budget"], 16)

    def test_a_run_without_result_json_is_flagged_as_possibly_still_running(self):
        h = self.cat.history(self.cid("0_s4"))
        self.assertFalse(h["run_complete"])
        self.assertIn("still be running", h["note"])
        self.assertTrue(self.cat.history(next(e["id"] for e in self.cat.entries() if e["id"].endswith("RUN-A:0_v1")))["run_complete"])

    def test_prompts_are_loaded_lazily_and_only_for_this_candidate(self):
        h = self.cat.history(self.cid("0_s4"))
        self.assertNotIn("messages", h["calls"][0])
        m = self.cat.call_prompt(self.cid("0_s4"), h["calls"][0]["index"])
        self.assertEqual(m["messages"][0]["content"], "p")
        with self.assertRaises(L.LibraryError):
            self.cat.call_prompt(self.cid("0_s1"), 0)

    def test_registered_skill_links_back_to_its_generating_candidate(self):
        entry_id = self.by_name("chase_edible")["id"]
        h = self.cat.history(entry_id)
        self.assertTrue(h["available"])
        self.assertEqual(h["candidate_id"], "0_v2")
        self.assertEqual(next(r for r in h["lineage"] if r["id"] == "0_v2")["entry_id"], entry_id)
        self.assertFalse(self.cat.history(self.by_name("diag_flee")["id"])["available"])

    def test_source_difference_between_revisions(self):
        a = next(e["id"] for e in self.cat.entries() if e["id"].endswith("RUN-A:0_v1"))
        d = self.cat.diff(a, self.by_name("chase_edible")["id"])
        self.assertFalse(d["identical"])
        self.assertEqual((d["added"], d["removed"]), (1, 1))
        self.assertTrue(self.cat.diff(a, a)["identical"])


class ExperimentalEvidence(Base):
    def setUp(self):
        super().setUp()
        lib = os.path.join(self.runs, "experimental")
        version = os.path.join(lib, "skills", "exp", "v1")
        self.candidate = os.path.join(self.runs, "exp_search", "independent_opt", "s1", "discovery", "RUN-B", "candidates", "0_s4")
        wj(os.path.join(lib, "experimental_library.json"), {"skills": [{"skill_id": "exp"}]})
        wj(os.path.join(version, "record.json"), {"name": "experimental_skill", "skill_id": "exp", "version": 1,
            "status": "experimental", "origin": "llm_experimental", "sha256": sha(SRC_PARAM),
            "provenance": {"run_id": "RUN-B"}, "acceptance": {"mode": "reward-aligned-v1", "protocol_hash": "registration"}})
        wt(os.path.join(version, "skill.py"), SRC_PARAM)
        os.remove(os.path.join(self.candidate, "skill.py"))

    def test_original_rejection_and_trace_are_linked_without_a_second_source(self):
        e = self.by_name("experimental_skill")
        i = e["id"]
        self.assertEqual(e["status"], "experimental")
        self.assertFalse(e["production_eligible"])
        self.assertEqual(e["outcome"], "experimental")
        self.assertTrue(e["has"]["history"] and e["has"]["evaluation"] and e["has"]["parameters"])
        ev = self.cat.evaluation(i)
        self.assertFalse(ev["accepted"])
        self.assertEqual(ev["protocol"]["hash"], "5706baad6327e54e")
        self.assertEqual(self.cat.detail(i)["fields"]["acceptance"]["protocol_hash"], "registration")
        history = self.cat.history(i)
        self.assertEqual(history["candidate_id"], "0_s4")
        self.assertEqual(history["candidate"]["outcome"], "rejected")
        self.assertEqual(self.cat.call_prompt(i, history["calls"][0]["index"])["messages"][0]["content"], "p")
        self.assertTrue(self.cat.parameters(i)["available"])
        self.assertEqual(self.cat.source(self.cid("0_s4"))[0], SRC_PARAM)
        from lab import discovery
        row = next(r for r in discovery.candidate_rows(e["_run_dir"], self.runs) if r["candidate"] == "0_s4")
        self.assertTrue(row["has_source"])
        self.assertEqual(row["entry_id"], self.cid("0_s4"))
        buf = io.BytesIO()
        self.cat.export_run(e["run"], buf)
        with zipfile.ZipFile(buf) as z:
            self.assertEqual(z.read("candidates/0_s4/skill.py").decode(), SRC_PARAM)

    def test_mismatched_report_is_not_used_as_registration_evidence(self):
        wj(os.path.join(self.candidate, "evaluation.json"), new_report("0_s4", SRC_PARAM3))
        e = self.by_name("experimental_skill")
        self.assertFalse(e["has"]["evaluation"])
        self.assertFalse(self.cat.evaluation(e["id"])["available"])
        self.assertTrue(self.cat.history(e["id"])["available"])

    def test_source_type_takes_precedence_over_historical_metadata_and_run_intent(self):
        lib = os.path.join(self.runs, "experimental", "skills", "exp", "v1")
        predictive = 'CAPABILITY_KIND = "predictive"\n' + SRC_PARAM
        with open(os.path.join(lib, "record.json"), encoding="utf-8") as f:
            record = json.load(f)
        record.update(sha256=sha(predictive), capability_kind="reactive")
        wj(os.path.join(lib, "record.json"), record)
        wt(os.path.join(lib, "skill.py"), predictive)
        e = self.by_name("experimental_skill")
        self.assertEqual((e["capability_kind"], e["status"]), ("predictive", "experimental"))
        self.assertFalse(e["production_eligible"])


class Parameters(Base):
    def test_declarations_values_sweep_and_before_after(self):
        p = self.cat.parameters(self.cid("0_s4"))
        self.assertTrue(p["available"])
        self.assertEqual((p["base_values"], p["chosen_values"], p["changed"]), ({"PARAM_RADIUS": 2}, {"PARAM_RADIUS": 3}, True))
        self.assertEqual([x["value"] for x in p["sweep"]["PARAM_RADIUS"]], [2, 3, 4])
        self.assertEqual(p["static_declarations"][0]["name"], "PARAM_RADIUS")
        ba = p["before_after"]
        self.assertEqual((ba["base"]["candidate_id"], ba["optimized"]["candidate_id"]), ("0_s4", "0_s4_p"))
        self.assertEqual(ba["optimized"]["requirements"], {"met": 8, "total": 11})
        self.assertEqual(len(p["diff_ids"]), 2)
        self.assertEqual(self.cat.diff(*p["diff_ids"])["added"], 1)

    def test_the_variant_shows_the_same_record(self):
        p = self.cat.parameters(self.cid("0_s4_p"))
        self.assertTrue(p["available"] and p["before_after"]["base"]["candidate_id"] == "0_s4")

    def test_skip_reason_and_run_level_counters_without_a_parameter_record(self):
        p = self.cat.parameters(self.cid("0_s3"))
        self.assertFalse(p["available"])
        self.assertEqual(p["eligibility"]["optimization"]["reason"], "no_declaration")
        self.assertEqual(p["eligibility"]["declaration"]["status"], "missing")
        self.assertEqual(p["eligibility"]["run_level"]["optimization_skipped"], {"no_declaration": 2})

    def test_unreadable_parameter_record_is_reported(self):
        wt(os.path.join(self.runs, "exp_search", "independent_opt", "s1", "discovery", "RUN-B", "candidates", "0_s4", "parameters.json"), '{"trace": [')
        p = K.Catalogue(runs_dir=self.runs).parameters(self.cid("0_s4"))
        self.assertFalse(p["available"])
        self.assertIn("still being written", p["reason"])

    def test_optimization_is_never_rerun(self):
        src = open(K.__file__, encoding="utf-8").read()
        import re
        code = src.replace("`skillforge.discovery`", "").replace("`skillforge.skills`", "").replace("python -m skillforge.discovery", "")
        for banned in ("import subprocess", "os.system", "exec(", "eval(", "importlib", "skillforge.discovery", "skillforge.skills"):
            self.assertNotIn(banned, code, banned)
        self.assertIsNone(re.search(r"(?<![\w.])compile\(", code))                       # re.compile is fine; the builtin compile of source is not


class Compare(Base):
    def test_same_protocol_and_objective_is_comparable_and_still_not_ranked(self):
        c = self.cat.compare([self.cid("0_s4"), self.cid("0_s4_p")])
        self.assertTrue(c["comparable"], c["warnings"])
        self.assertNotIn("rank", json.dumps(c).lower().replace("ranked", ""))
        self.assertEqual(len(c["diffs"]), 1)
        self.assertEqual(c["rows"][0]["requirements"], {"met": 8, "total": 11})

    def test_different_protocols_objectives_and_environments_warn(self):
        c = self.cat.compare([self.cid("0_s4"), self.by_name("chase_edible")["id"]])
        text = " ".join(c["warnings"])
        self.assertFalse(c["comparable"])
        self.assertIn("objectives differ", text)
        self.assertIn("protocol hashes differ", text)
        self.assertIn("deliberately not ranked", c["reading"])

    def test_same_source_hash_is_called_out(self):
        c = self.cat.compare([self.cid("0_s1"), self.cid("0_s2")])
        self.assertTrue(any("same program" in w for w in c["warnings"]))

    def test_needs_two_to_six_entries(self):
        with self.assertRaises(L.LibraryError):
            self.cat.compare([self.cid("0_s1")])


class Manifests(Base):
    def test_manifest_inspection_verifies_skills_against_the_library(self):
        mid = self.cat.manifests()["manifests"][0]["id"]
        m = self.cat.manifest(mid)
        self.assertFalse(m["production"])
        self.assertEqual([a["name"] for a in m["action_map"]], ["noop", "up", "down", "left", "right", "diag_001@v1", "skill_001@v1"])
        self.assertTrue(all(s["check"].startswith("verified") for s in m["skills"]))
        self.assertEqual({s["entry_status"] for s in m["skills"]}, {"diagnostic", "registered_production"})
        self.assertIn("allow_non_production", m["eligibility"]["reason"])
        self.assertIn("cannot create, edit or approve", m["note"])
        self.assertEqual(m["environment"]["id"], "pacman")
        self.assertIn("assumed", m["environment"]["source"])

    def test_tampered_library_record_is_detected(self):
        p = os.path.join(self.runs, "acceptedlib", "skills", "skill_001", "v1", "record.json")
        r = json.load(open(p))
        r["sha256"] = "f" * 64
        wj(p, r)
        cat = K.Catalogue(runs_dir=self.runs)
        m = cat.manifest(cat.manifests()["manifests"][0]["id"])
        self.assertTrue(any(s["check"].startswith("MISMATCH") for s in m["skills"]))

    def test_manifest_hash_in_the_file_name_is_checked(self):
        mdir = os.path.join(self.runs, "acceptedlib", "manifests")
        os.rename(os.path.join(mdir, os.listdir(mdir)[0]), os.path.join(mdir, "renamed.json"))
        cat = K.Catalogue(runs_dir=self.runs)
        self.assertTrue(cat.manifest(cat.manifests()["manifests"][0]["id"])["problems"])

    def test_skills_know_which_manifests_hold_them(self):
        self.assertEqual(self.by_name("diag_flee")["manifests"][0]["production"], False)


class HybridConnections(Base):
    def test_skill_to_experiments_and_experiment_to_skills(self):
        hybrid_run(self.runs)
        cat = K.Catalogue(runs_dir=self.runs)
        e = next(x for x in cat.entries() if x["name"] == "diag_flee")
        r = cat.experiments_for(e["id"])
        self.assertEqual([x["name"] for x in r["experiments"]], ["hyb_B"])
        row = r["experiments"][0]
        self.assertEqual((row["skill"]["action_index"], row["role"]), (5, "hand-written diagnostic positive control"))
        self.assertAlmostEqual(row["usage_training"]["chosen_share"], 0.3)
        self.assertIn("Use is not benefit", r["caveat"])
        x = cat.experiment_skills("local:hyb_B")
        self.assertEqual(x["skills"][0]["entry_id"], e["id"])
        self.assertEqual(x["skills"][0]["role"], "hand-written diagnostic positive control")
        self.assertIn("hand-written diagnostic positive controls", x["caveats"][0])
        self.assertAlmostEqual(x["usage_training"]["skills"]["diag_001@v1"]["mean_run_length"], 1.5)
        self.assertEqual(x["usage_progress"][0]["label"], "final")                         # the half-written second line is skipped
        self.assertEqual(x["telemetry_files"], {"hybrid_telemetry.json": True, "hybrid_eval.jsonl": True})

    def test_registered_production_skill_is_labelled_as_such_not_as_diagnostic(self):
        hybrid_run(self.runs, "hyb_P", skills=(("skill_001", SRC_FLEE),))
        cat = K.Catalogue(runs_dir=self.runs)
        self.assertEqual(cat.experiment_skills("local:hyb_P")["skills"][0]["role"], "registered production skill")

    def test_missing_telemetry_means_no_numbers_not_zeros(self):
        hybrid_run(self.runs, "hyb_N", with_telemetry=False)
        x = K.Catalogue(runs_dir=self.runs).experiment_skills("local:hyb_N")
        self.assertIsNone(x["usage_training"])
        self.assertEqual(x["usage_progress"], [])
        self.assertIsNone(x["circumstances"])

    def test_standard_arm_and_unrelated_experiments_have_no_skills(self):
        cfg = C.load_config(None, [])
        wj(os.path.join(self.runs, "plain", "config.json"), cfg)
        x = K.Catalogue(runs_dir=self.runs).experiment_skills("local:plain")
        self.assertIsNone(x["hybrid"])
        self.assertEqual(K.Catalogue(runs_dir=self.runs).experiments_for(self.by_name("chase_edible")["id"])["experiments"], [])

    def test_unknown_experiment_is_a_404(self):
        with self.assertRaises(L.LibraryError):
            self.cat.experiment_skills("local:nope")

    def test_experiment_library_entries_are_unchanged_by_the_skill_library(self):
        hybrid_run(self.runs)
        before = [e["id"] for e in L.Library(runs_dir=self.runs).entries()]
        K.Catalogue(runs_dir=self.runs).entries()
        self.assertEqual(before, [e["id"] for e in L.Library(runs_dir=self.runs).entries()])


class Sharing(Base):
    def export(self, entry_id):
        buf = io.BytesIO()
        self.cat.export_skill(entry_id, buf)
        return buf.getvalue()

    def make_pkg(self, mutate=None, extra=None, skill=None):
        files = {"skill.py": SRC_FLEE.encode(), "skill.json": json.dumps({"name": "shared", "environment": "pacman", "sha256": sha(SRC_FLEE), "status": "accepted", "objective": {"name": "chase"}}).encode()}
        files.update(extra or {})
        if mutate:
            mutate(files)
        man = {"format": K.FORMAT_SKILL_PACKAGE, "files": {n: {"sha256": hashlib.sha256(b).hexdigest(), "bytes": len(b)} for n, b in files.items()}}
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr("manifest.json", json.dumps(man))
            for n, b in files.items():
                z.writestr(n, b)
        return buf.getvalue()

    def test_export_contains_source_hashes_reports_and_related_manifests(self):
        data = self.export(self.by_name("chase_edible")["id"])
        z = zipfile.ZipFile(io.BytesIO(data))
        names = set(z.namelist())
        self.assertTrue({"manifest.json", "skill.py", "skill.json", "record.json", "evaluation.json"} <= names)
        self.assertTrue(any(n.startswith("manifests/") for n in names))
        man = json.loads(z.read("manifest.json"))
        for n, m in man["files"].items():
            self.assertEqual(hashlib.sha256(z.read(n)).hexdigest(), m["sha256"])
        meta = json.loads(z.read("skill.json"))
        self.assertEqual((meta["environment"], meta["sha256"]), ("pacman", sha(SRC_FLEE)))
        self.assertIn("must not treat it as acceptance", meta["status_note"])

    def test_candidate_export_keeps_parameter_records(self):
        z = zipfile.ZipFile(io.BytesIO(self.export(self.cid("0_s4_p"))))
        self.assertIn("parameters.json", z.namelist())

    def test_import_is_inert_unverified_and_never_registers(self):
        target = os.path.join(self.tmp, "imports")
        cat = K.Catalogue(runs_dir=self.runs, import_dir=target)
        lib_before = open(os.path.join(self.runs, "acceptedlib", "library.json"), "rb").read()
        res = cat.import_skill(self.make_pkg())
        self.assertEqual(res["status"], "imported_unverified")
        e = next(x for x in K.Catalogue(runs_dir=self.runs, import_dir=target).entries() if x["kind"] == "imported")
        self.assertEqual((e["status"], e["production_eligible"], e["registered"], e["skill_class"]), ("imported_unverified", False, False, "imported"))
        self.assertTrue(any("claims status" in r for r in e["reasons"]))      # the package said "accepted"; that claim is shown, never believed
        self.assertEqual(open(os.path.join(self.runs, "acceptedlib", "library.json"), "rb").read(), lib_before)
        self.assertEqual(res["verification"]["hash_matches_claim"], True)
        d = K.Catalogue(runs_dir=self.runs, import_dir=target).detail(e["id"])
        self.assertTrue(d["source"]["hash_verified"] is None or d["source"]["hash_verified"])

    def test_import_flags_a_source_that_does_not_match_its_claimed_hash(self):
        def mut(f):
            f["skill.py"] = (SRC_FLEE + "# changed\n").encode()
        res = K.Catalogue(runs_dir=self.runs, import_dir=os.path.join(self.tmp, "i2")).import_skill(self.make_pkg(mut))
        self.assertIs(res["verification"]["hash_matches_claim"], False)

    def test_import_never_overwrites_and_rolls_back_cleanly(self):
        target = os.path.join(self.tmp, "i3")
        cat = K.Catalogue(runs_dir=self.runs, import_dir=target)
        a = cat.import_skill(self.make_pkg())
        b = cat.import_skill(self.make_pkg())
        self.assertNotEqual(a["name"], b["name"])
        self.assertEqual(sorted(n for n in os.listdir(target) if not n.startswith(".")), sorted([a["name"], b["name"]]))
        self.assertFalse([n for n in os.listdir(target) if n.startswith(".incoming")])

    def test_hostile_packages_are_rejected_and_leave_nothing_behind(self):
        target = os.path.join(self.tmp, "i4")
        cat = K.Catalogue(runs_dir=self.runs, import_dir=target)
        bad = []
        bad.append(("not a zip", b"hello"))
        bad.append(("traversal", self.make_pkg(extra={"../evil.py": b"x"})))
        bad.append(("unknown member", self.make_pkg(extra={"run.sh": b"rm -rf /"})))
        bad.append(("absolute", self.make_pkg(extra={"/etc/passwd": b"x"})))
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr("manifest.json", json.dumps({"format": K.FORMAT_SKILL_PACKAGE, "files": {"skill.py": {"sha256": "0" * 64}, "skill.json": {"sha256": "0" * 64}}}))
            z.writestr("skill.py", SRC_FLEE)
            z.writestr("skill.json", "{}")
        bad.append(("checksum", buf.getvalue()))
        buf2 = io.BytesIO()
        with zipfile.ZipFile(buf2, "w") as z:
            z.writestr("skill.py", SRC_FLEE)
        bad.append(("no manifest", buf2.getvalue()))
        bad.append(("invalid json member", self.make_pkg(extra={"evaluation.json": b"{not json"})))
        for label, data in bad:
            with self.subTest(label):
                with self.assertRaises(L.LibraryError):
                    cat.import_skill(data)
        self.assertEqual([n for n in os.listdir(target)] if os.path.isdir(target) else [], [])

    def test_symlink_member_is_rejected(self):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            info = zipfile.ZipInfo("skill.py")
            info.external_attr = (0o120777 << 16)
            z.writestr(info, "/etc/passwd")
        with self.assertRaises(L.LibraryError):
            K.Catalogue(runs_dir=self.runs, import_dir=os.path.join(self.tmp, "i5")).import_skill(buf.getvalue())

    def test_text_from_packages_stays_text(self):
        def mut(f):
            f["skill.json"] = json.dumps({"name": "<img src=x onerror=alert(1)>", "sha256": sha(SRC_FLEE), "environment": "pacman"}).encode()
        cat = K.Catalogue(runs_dir=self.runs, import_dir=os.path.join(self.tmp, "i6"))
        cat.import_skill(self.make_pkg(mut))
        e = next(x for x in cat.entries() if x["kind"] == "imported")
        self.assertIn("<img", e["name"])                                      # data is kept as data; the pages insert it with textContent only
        self.assertNotIn("<", e["id"])


class EnvironmentMetadata(unittest.TestCase):
    def test_one_registry_serves_experiments_and_skills(self):
        self.assertIs(K.L.ENVIRONMENTS, L.ENVIRONMENTS)
        info = K.environment_info("pacman")
        self.assertEqual(info["label"], "Pac-Man")
        self.assertIn("danger_tiles", info["skill_api"]["helpers"])
        for path in ("lab", "skillforge"):
            for fn in os.listdir(os.path.join(ROOT, path)):
                if fn.endswith(".py") and fn not in ("library.py",):
                    self.assertNotIn("\nENVIRONMENTS =", open(os.path.join(ROOT, path, fn), encoding="utf-8").read(), fn)

    def test_skills_module_has_no_game_vocabulary_outside_environment_metadata(self):
        src = open(K.__file__, encoding="utf-8").read().lower()
        for word in ("ghost", "pellet", "maze", "pac-man", "pacman_gym"):
            code = [ln for ln in src.splitlines() if word in ln and not ln.lstrip().startswith(("#", '"""'))]
            allowed = [ln for ln in code if "pacman" in ln and word == "pac-man"]
            self.assertLessEqual(len(code) - len(allowed), 3, f"{word}: {code[:3]}")

    def test_pacman_stays_the_only_registered_environment(self):
        self.assertEqual(list(L.ENVIRONMENTS), ["pacman"])


class Server(Base):
    """The routes and pages through a real HTTP server on an ephemeral port (read-only: only the skill import writes, into a temporary folder)."""

    def setUp(self):
        super().setUp()
        hybrid_run(self.runs)
        patches = [mock.patch.object(S, "RUNS_DIR", self.runs)]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), S.Handler)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.addCleanup(self.srv.server_close)
        self.addCleanup(self.srv.shutdown)
        self.base = f"http://127.0.0.1:{self.srv.server_address[1]}"

    def get(self, path):
        with urllib.request.urlopen(self.base + path, timeout=30) as r:
            return r.status, r.headers, r.read()

    def test_catalogue_detail_evaluation_history_parameters_and_downloads(self):
        _, _, body = self.get("/api/skills")
        lst = json.loads(body)
        self.assertGreater(lst["counts"]["total"], 8)
        cid = next(e["id"] for e in lst["entries"] if e["id"].endswith("RUN-B:0_s4"))
        from urllib.parse import quote
        for ep in ("detail", "evaluation", "history", "parameters", "experiments"):
            st, _, b = self.get(f"/api/skills/{ep}?id={quote(cid)}")
            self.assertEqual(st, 200, ep)
            self.assertIsInstance(json.loads(b), dict)
        st, h, b = self.get(f"/api/skills/source?id={quote(cid)}")
        self.assertIn("attachment", h["Content-Disposition"])
        self.assertEqual(b.decode(), SRC_PARAM)
        st, h, b = self.get(f"/api/skills/export?id={quote(cid)}")
        self.assertEqual(h["Content-Type"], "application/zip")
        self.assertTrue(zipfile.is_zipfile(io.BytesIO(b)))
        st, _, b = self.get("/api/skills/manifests")
        self.assertEqual(len(json.loads(b)["manifests"]), 1)
        st, _, b = self.get("/api/skills/experiment?id=" + quote("local:hyb_B"))
        self.assertEqual(json.loads(b)["skills"][0]["skill_id"], "diag_001")

    def test_errors_are_json_with_the_right_status(self):
        for path, status in (("/api/skills/detail?id=nope", 404), ("/api/skills/compare?ids=a", 400), ("/api/skills/unknown", 404)):
            with self.assertRaises(urllib.error.HTTPError) as cm:
                self.get(path)
            self.assertEqual(cm.exception.code, status, path)
            self.assertIn("error", json.loads(cm.exception.read()))

    def test_import_through_http_goes_to_the_runs_import_folder_and_is_unverified(self):
        data = Sharing.make_pkg(self)
        req_ = urllib.request.Request(self.base + "/api/skills/import", data=data, method="POST", headers={"Content-Type": "application/octet-stream"})
        with urllib.request.urlopen(req_, timeout=30) as r:
            out = json.loads(r.read())
        self.assertEqual(out["status"], "imported_unverified")
        self.assertTrue(os.path.isdir(os.path.join(self.runs, "_library", "skills", out["name"])))
        st, _, b = self.get("/api/skills")
        self.assertTrue(any(e["status"] == "imported_unverified" for e in json.loads(b)["entries"]))

    def test_existing_experiment_library_and_pages_still_work(self):
        st, _, b = self.get("/api/library")
        entries = json.loads(b)["entries"]
        self.assertTrue(any(e["id"] == "local:hyb_B" for e in entries))
        for page in ("/", "/experiments.html", "/viewer.mjs", "/replay.html", "/library.html", "/compare.html", "/live.html", "/runs.html", "/discovery.html", "/skills.html", "/skills.js", "/capsets.js", "/skillview.js", "/common.js", "/style.css"):
            self.assertEqual(self.get(page)[0], 200, page)
        st, _, b = self.get("/api/library/" + "local:hyb_B")
        self.assertTrue(json.loads(b)["hybrid"]["enabled"])


class Pages(unittest.TestCase):
    def read(self, name):
        return open(os.path.join(STATIC, name), encoding="utf-8").read()

    def test_untrusted_text_is_never_inserted_as_html_or_executed(self):
        for name in ("skills.js", "skillview.js", "capsets.js", "libraries.js", "capshared.js", "evaluation.js"):
            src = self.read(name)
            for banned in ("innerHTML", "insertAdjacentHTML", "outerHTML", "document.write", "eval(", "new Function", "setTimeout(\""):
                self.assertNotIn(banned, src, f"{name}: {banned}")
            self.assertNotRegex(src, r"html:\s")                                # el()'s html attribute would be innerHTML

    def test_every_page_has_the_same_sidebar_and_no_collection_switch(self):
        import re
        expected = ["Overview", "Model Library", "Skill Library", "Discovery", "Training", "Runs", "Evaluation", "Compare", "Replay"]
        for page in ("overview", "library", "skills", "discovery", "evaluation", "experiments", "runs", "compare", "replay"):
            html = self.read(page + ".html")
            self.assertEqual(re.findall(r"<a href=\"/[a-z]+\.html\"[^>]*>([^<]+)</a>", html.split("</nav>")[0]), expected, page)
            self.assertNotIn('id="collection"', html, page)
            self.assertEqual(len(re.findall(r'class="active"', html.split("</nav>")[0])), 1, page)
        for page, label in (("library", "Model Library"), ("skills", "Skill Library"), ("experiments", "Training")):
            self.assertRegex(self.read(page + ".html"), r'<a href="/\w+\.html" class="active"[^>]*>' + label + "</a>")
        self.assertIn("skills.js", self.read("skills.html"))
        self.assertIn("capsets.js", self.read("skills.html"))
        self.assertNotIn("collectionSwitch", self.read("common.js") + self.read("skills.js") + self.read("library.js"))

    def test_every_dom_id_the_script_uses_exists_in_the_page(self):
        import re
        html, js = self.read("skills.html"), self.read("skills.js")
        ids = set(re.findall(r'\$\("([A-Za-z0-9_-]+)"\)', js)) | {"f-" + k for k in re.findall(r'\["([a-z_]+)", \(e\)', js)}
        for i in sorted(ids):
            self.assertIn(f'id="{i}"', html, i)

    def test_scripts_parse(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("node not available")
        for name in ("skills.js", "capsets.js", "skillview.js", "library.js", "common.js", "workspace.js"):
            r = subprocess.run([node, "--check", os.path.join(STATIC, name)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, f"{name}: {r.stderr}")

    def test_experiment_detail_links_to_skills(self):
        js = self.read("library.js")
        self.assertIn("skills/experiment?id=", js)
        self.assertIn("renderExperimentSkills", js)

    def test_the_library_page_still_has_its_own_controls(self):
        html = self.read("library.html")
        for i in ("f-search", "f-env", "import-btn", "compare-selected", "list", "detail"):
            self.assertIn(f'id="{i}"', html)


@unittest.skipUnless(os.path.isdir(os.path.join(REAL_RUNS, "exp_hybrid", "diagnostic_library")), "needs the repository's runs/ (not present on a fresh clone)")
class RealArtifacts(unittest.TestCase):
    """Read-only checks against the actual discovery results of this repository."""

    @classmethod
    def setUpClass(cls):
        cls.cat = K.Catalogue(runs_dir=REAL_RUNS)
        cls.es = cls.cat.entries()

    def test_hand_written_diagnostic_skills_are_diagnostic_and_not_production(self):
        diag = [e for e in self.es if e["status"] == "diagnostic"]
        self.assertGreaterEqual(len(diag), 2)
        self.assertTrue(all(not e["production_eligible"] and e["skill_class"] == "diagnostic" for e in diag))
        self.assertTrue(all(e["has"]["source"] for e in diag))

    def test_rejected_independent_and_refinement_candidates_exist_and_have_reports(self):
        rej = [e for e in self.es if e["status"] == "rejected" and e["has"]["evaluation"]]
        self.assertTrue(any(e["search"] == "independent" for e in self.es))
        self.assertTrue(rej)
        for e in rej[:25]:
            ev = self.cat.evaluation(e["id"])
            self.assertTrue(ev["available"], e["id"])
            self.assertTrue(ev["failed"] or ev["status"] != "rejected", e["id"])
            self.assertTrue(any(s["status"] == "not_run" for s in ev["stages"]) or ev["last_stage"], e["id"])

    def test_every_evaluation_report_normalises_older_and_newer_protocols(self):
        modes = set()
        for e in self.es:
            if e["has"]["evaluation"]:
                ev = self.cat.evaluation(e["id"])
                modes.add(ev["protocol"]["mode"])
                self.assertTrue(all(isinstance(r["passed"], bool) for r in ev["requirements"]))
        self.assertGreaterEqual(len(modes), 2)

    def test_incomplete_candidates_do_not_break_detail_or_history(self):
        partial = [e for e in self.es if not e["has"]["source"]]
        for e in partial[:10]:
            self.cat.detail(e["id"])
            self.cat.history(e["id"])
            self.cat.parameters(e["id"])

    def test_registered_skill_has_status_from_its_record_and_history(self):
        reg = [e for e in self.es if e["status"] == "registered_production"]
        for e in reg:
            self.assertTrue(e["registered"])
            self.assertTrue(self.cat.history(e["id"])["available"])
            self.assertTrue(self.cat.detail(e["id"])["source"]["hash_verified"])

    def test_parameter_records_of_optimized_candidates_load(self):
        opt = [e for e in self.es if e["skill_class"] == "llm_parameter_optimized"]
        for e in opt:
            p = self.cat.parameters(e["id"])
            self.assertTrue(p["available"] and p["sweep"], e["id"])

    def test_real_manifests_and_hybrid_experiments_connect(self):
        ms = self.cat.manifests()["manifests"]
        self.assertTrue(ms)
        for m in ms:
            self.assertTrue(all(s["check"].startswith("verified") for s in self.cat.manifest(m["id"])["skills"]), m["file"])
        hy = [e for e in L.Library(runs_dir=REAL_RUNS).entries() if e.get("hybrid", {}) and e["hybrid"].get("enabled")]
        for e in hy:
            x = self.cat.experiment_skills(e["id"])
            self.assertTrue(all(s["entry_id"] for s in x["skills"]), e["id"])

    def test_the_catalogue_is_light_enough_to_browse(self):
        self.assertLess(len(json.dumps(self.cat.listing())), 3_000_000)

    def test_runs_folder_is_not_modified(self):
        marker = os.path.join(REAL_RUNS, "_library", "skills")
        before = os.path.isdir(marker)
        K.Catalogue(runs_dir=REAL_RUNS).listing()
        self.assertEqual(os.path.isdir(marker), before)


if __name__ == "__main__":
    unittest.main()
