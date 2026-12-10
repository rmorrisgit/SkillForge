"""Independent sampling (discovery.search = "independent"), the parameter optimiser and the evaluation-integrity options. The optimiser tests need no game."""
import json
import os
import tempfile
import unittest

from skillforge.discovery import config as dcfg
from skillforge.discovery import mock, ppo_relative as ppo_mod
from skillforge.discovery import params as P
from skillforge.discovery.evaluator import EVALUATOR_VERSION
from skillforge.discovery.llm import MockProvider
from skillforge.skills.library import Library
from tests.gameplay_controls import FLEE_FIXTURE, FLEE_OBJECTIVE
from tests.helpers import fast_config, needs_native

SRC = '''\
PARAM_REACH = 4        # how far a threat may be for the skill to act
PARAM_REACH_MIN = 1
PARAM_REACH_MAX = 9
PARAM_GAIN = 0.5
PARAM_GAIN_MIN = 0.0
PARAM_GAIN_MAX = 1.0

def skill(state):
    if PARAM_REACH > PARAM_GAIN:
        return None
    return RIGHT
'''


class DeclarationTests(unittest.TestCase):
    def test_valid_declarations(self):
        params, problems = P.declared(SRC)
        self.assertEqual(problems, [])
        self.assertEqual([(p.name, p.default, p.lo, p.hi, p.is_int) for p in params],
                         [("PARAM_REACH", 4, 1, 9, True), ("PARAM_GAIN", 0.5, 0.0, 1.0, False)])

    def test_invalid_declarations_are_reported_and_the_skill_stays_untunable(self):
        cases = {
            "missing bounds": "PARAM_A = 3\ndef skill(state):\n    return None\n",
            "bounds without parameter": "PARAM_A_MIN = 1\nPARAM_A_MAX = 3\ndef skill(state):\n    return None\n",
            "default outside": "PARAM_A = 9\nPARAM_A_MIN = 1\nPARAM_A_MAX = 3\ndef skill(state):\n    return None\n",
            "min not below max": "PARAM_A = 2\nPARAM_A_MIN = 3\nPARAM_A_MAX = 3\ndef skill(state):\n    return None\n",
            "not a literal": "PARAM_A = 1 + 1\nPARAM_A_MIN = 1\nPARAM_A_MAX = 3\ndef skill(state):\n    return None\n",
            "boolean": "PARAM_A = True\nPARAM_A_MIN = 0\nPARAM_A_MAX = 3\ndef skill(state):\n    return None\n",
            "twice": "PARAM_A = 2\nPARAM_A = 2\nPARAM_A_MIN = 1\nPARAM_A_MAX = 3\ndef skill(state):\n    return None\n",
        }
        for label, src in cases.items():
            params, problems = P.declared(src)
            self.assertEqual(params, [], label)
            self.assertTrue(problems, label)
        self.assertEqual(P.declared("def skill(state):\n    return None\n"), ([], []))

    def test_at_most_three_parameters(self):
        src = "".join(f"PARAM_P{i} = 2\nPARAM_P{i}_MIN = 1\nPARAM_P{i}_MAX = 3\n" for i in range(5)) + "def skill(state):\n    return None\n"
        params, problems = P.declared(src)
        self.assertEqual(len(params), 3)
        self.assertTrue(any("at most 3" in p for p in problems))

    def test_apply_rewrites_only_the_default_literal(self):
        params, _ = P.declared(SRC)
        out = P.apply(SRC, params, {"PARAM_REACH": 7, "PARAM_GAIN": 0.25})
        self.assertIn("PARAM_REACH = 7        # how far a threat may be for the skill to act", out)
        self.assertIn("PARAM_GAIN = 0.25", out)
        self.assertEqual(out.replace("PARAM_REACH = 7", "PARAM_REACH = 4").replace("PARAM_GAIN = 0.25", "PARAM_GAIN = 0.5"), SRC)
        with self.assertRaises(P.ParamError):
            P.apply(SRC, params, {"PARAM_REACH": 12})

    def test_grid_is_bounded_sorted_and_contains_the_default(self):
        params, _ = P.declared(SRC)
        g = P.grid(params[0], 5)
        self.assertEqual(g, [1, 3, 4, 5, 7, 9])
        self.assertTrue(all(isinstance(v, int) for v in g))
        gf = P.grid(params[1], 3)
        self.assertEqual(gf, [0.0, 0.5, 1.0])
        self.assertEqual(P.schedule(params, 5)["PARAM_REACH"][0], 3)                 # nearest to the default first, smaller value first on ties


class OptimiserTests(unittest.TestCase):
    def run_opt(self, peak, budget=20, fingerprint=None, usable=None, src=SRC):
        calls = []

        def evaluate(variant):
            params, _ = P.declared(variant)
            v = params[0].default
            calls.append(v)
            return {"score": -abs(v - peak)}
        res = P.optimize(src, evaluate, lambda f: (f["score"],), budget, 5, fingerprint=fingerprint, usable=usable)
        return res, calls

    def test_finds_the_best_grid_value_deterministically(self):
        a, calls = self.run_opt(peak=7)
        b, _ = self.run_opt(peak=7)
        self.assertEqual(a["chosen_values"]["PARAM_REACH"], 7)
        self.assertTrue(a["changed"])
        self.assertEqual(a["chosen_values"], b["chosen_values"])
        self.assertEqual(a["chosen_source"], b["chosen_source"])
        self.assertEqual(a["trace"][0]["label"], "defaults")
        self.assertEqual(calls[0], 4)                                                # the LLM's own default is always evaluated first
        self.assertIn("PARAM_REACH = 7", a["chosen_source"])

    def test_keeps_the_defaults_when_nothing_is_strictly_better(self):
        res, _ = self.run_opt(peak=4)
        self.assertFalse(res["changed"])
        self.assertEqual(res["chosen_source"], SRC)

    def test_budget_is_a_hard_cap(self):
        res, calls = self.run_opt(peak=9, budget=3)
        self.assertEqual(len(calls), 3)
        self.assertEqual(res["evaluations"], 3)
        self.assertTrue(res["exhausted"])

    def test_equivalent_behaviours_are_not_evaluated_twice(self):
        fp = lambda v: "same" if P.declared(v)[0][0].default in (3, 4, 5) else P.declared(v)[0][0].default
        res, calls = self.run_opt(peak=9, fingerprint=fp)
        self.assertEqual(calls.count(3) + calls.count(5), 0)
        self.assertGreaterEqual(res["equivalent_skipped"], 2)

    def test_unusable_variants_are_skipped(self):
        res, calls = self.run_opt(peak=9, usable=lambda v: P.declared(v)[0][0].default != 9)
        self.assertNotIn(9, calls)
        self.assertEqual(res["chosen_values"]["PARAM_REACH"], 7)

    def test_no_declaration_returns_the_source_untouched(self):
        src = "def skill(state):\n    return None\n"
        res = P.optimize(src, lambda v: 1 / 0, lambda f: f, 5)
        self.assertEqual((res["chosen_source"], res["evaluations"], res["changed"]), (src, 0, False))

    def test_is_environment_independent(self):
        text = open(P.__file__, encoding="utf-8").read()
        for word in ("pacman", "ghost", "pellet", "maze", "tile", "tetris"):
            self.assertNotIn(word, text.lower())


class MatrixTests(unittest.TestCase):
    def test_arms_differ_only_in_search_and_optimisation_and_use_one_model_and_bundle(self):
        from diagnostics import discovery_matrix as dm
        cmds = {arm: " ".join(dm.command(arm, 1, python="py")[1]) for arm in dm.ARMS}
        for arm, text in cmds.items():
            self.assertEqual(text.count("qwen2.5-coder:7b"), 3, arm)
            self.assertIn("discovery.knowledge=" + ("K1R" if arm == "independent_opt_required" else "K1P"), text)
            self.assertIn("evaluation.ppo_relative.screen_only=true", text)
            self.assertIn("--protocol runs/protocol_ppo_speedrun_v1.json", text)                 # the frozen protocol 2
        self.assertIn("discovery.search=refine", cmds["refine"])
        self.assertIn("discovery.max_programmer_calls=16", cmds["refine"])
        self.assertIn("discovery.optimize_parameters=false", cmds["independent"])
        self.assertIn("discovery.optimize_parameters=true", cmds["independent_opt"])
        self.assertIn("discovery.objective_policy=evidence", cmds["curriculum_opt"])
        self.assertNotIn("--objective-file", cmds["curriculum_opt"])
        self.assertIn("--objective-file", cmds["independent_opt"])
        p3 = " ".join(dm.command("independent_opt", 1, python="py", integrity=True)[1])
        self.assertIn("start_random_steps=20", p3)
        self.assertIn("protocol_ppo_speedrun_v3.json", p3)
        self.assertNotIn("protocol_ppo_speedrun_v1.json", p3)

    def test_plan_is_complete_interleaved_and_repeatable(self):
        from diagnostics import discovery_matrix as dm
        runs = dm.plan(dm.DEFAULT_ARMS, [1, 2, 3])
        self.assertEqual(len(set(runs)), 12)
        self.assertEqual(runs, dm.plan(dm.DEFAULT_ARMS, [1, 2, 3]))
        self.assertEqual({s for _, s in runs[:4]}, {1})

    def test_confirmation_spends_one_explicit_fresh_pair(self):
        from diagnostics import discovery_matrix as dm
        text = " ".join(dm.confirm_command("runs/x", "0_s3_p", (9411, 9412), python="py"))
        self.assertIn("confirm_seeds=[9411, 9412]", text)
        self.assertIn("screen_only=false", text)


class IntegrityConfigTests(unittest.TestCase):
    def test_new_options_leave_the_frozen_protocol_hash_alone(self):
        cfg = dcfg.load("configs/discovery_ppo_speedrun.toml")
        frozen = json.load(open("runs/protocol_ppo_speedrun_v1.json"))["protocol_hash"] if os.path.exists("runs/protocol_ppo_speedrun_v1.json") else None
        h = dcfg.protocol_hash(cfg, EVALUATOR_VERSION)
        if frozen:
            self.assertEqual(h, frozen)
        self.assertEqual(ppo_mod.version(cfg["evaluation"]["ppo_relative"]), "2")
        for key, value in (("start_random_steps", 20), ("pellet_accounting", "reward_wrapper"), ("outside_branches", 30)):
            cfg2 = dcfg.load("configs/discovery_ppo_speedrun.toml", [f"evaluation.ppo_relative.{key}={json.dumps(value)}"])
            self.assertNotEqual(dcfg.protocol_hash(cfg2, EVALUATOR_VERSION), h, key)
            self.assertEqual(ppo_mod.version(cfg2["evaluation"]["ppo_relative"]), "3", key)

    def test_validation(self):
        for sets in (["evaluation.ppo_relative.pellet_accounting=\"bogus\""], ["evaluation.ppo_relative.start_random_steps=-1"],
                     ["evaluation.ppo_relative.outside_min_net_benefit_lb=0.0"], ["discovery.search=\"bogus\""], ["discovery.sampling_budget=0"]):
            with self.assertRaises(dcfg.DiscoveryConfigError):
                dcfg.load("configs/discovery_ppo_speedrun.toml", sets)
        dcfg.load("configs/discovery_ppo_speedrun.toml", ["evaluation.ppo_relative.outside_branches=10", "evaluation.ppo_relative.outside_min_net_benefit_lb=0.0"])


REACH_FLEE = ("PARAM_REACH = 6\nPARAM_REACH_MIN = 2\nPARAM_REACH_MAX = 8\n\n" + FLEE_FIXTURE.replace("d_here > 6", "d_here > PARAM_REACH"))


UNUSED = REACH_FLEE.replace("d_here > PARAM_REACH", "d_here > 6")                      # declared, never read
NO_DECL = FLEE_FIXTURE


class DeclarationValidationTests(unittest.TestCase):
    def test_status_and_messages(self):
        self.assertEqual(P.validate(NO_DECL)["status"], "missing")
        self.assertIn("add PARAM_<NAME>", P.validate(NO_DECL)["messages"][0])
        bad = P.validate("PARAM_A = 3\ndef skill(state):\n    return PARAM_A\n")
        self.assertEqual(bad["status"], "invalid")
        self.assertTrue(any("_MIN" in m for m in bad["messages"]))
        unused = P.validate(UNUSED)
        self.assertEqual((unused["status"], unused["unused"]), ("invalid", ["PARAM_REACH"]))
        self.assertTrue(any("never used" in m for m in unused["messages"]))
        ok = P.validate(REACH_FLEE)
        self.assertEqual((ok["status"], ok["messages"], [p["name"] for p in ok["params"]]), ("valid", [], ["PARAM_REACH"]))

    def test_one_bad_declaration_among_good_ones_makes_the_whole_declaration_invalid(self):
        src = REACH_FLEE.replace("PARAM_REACH = 6", "PARAM_REACH = 6\nPARAM_OTHER = 2")
        self.assertEqual(P.validate(src)["status"], "invalid")

    def test_sensitivity_uses_a_behaviour_fingerprint_not_the_text(self):
        params, _ = P.declared(REACH_FLEE)
        flat = P.sensitivity(REACH_FLEE, lambda v: "same")
        self.assertEqual(flat, {"sensitive": False, "parameters": {"PARAM_REACH": False}})
        varying = P.sensitivity(REACH_FLEE, lambda v: P.declared(v)[0][0].default)
        self.assertTrue(varying["sensitive"])
        self.assertTrue(P.sensitivity(REACH_FLEE, lambda v: None)["sensitive"])                # unknown default behaviour: nothing can be concluded

    def test_the_prompt_example_is_a_valid_complete_reply_and_sits_last(self):
        import re
        from skillforge.discovery import agents as agent_mod, knowledge as kn
        from skillforge.discovery.schemas import parse_objective, parse_proposal
        k = kn.Knowledge("K1R", "knowledge/pacman", "ppo_relative_v2", "speedrun")
        tail = k.tail_sections("programmer")
        self.assertEqual([s.id for s in tail], ["parameters.md#Required parameter declaration"])
        reply = re.search(r"```json\n(.*?)\n```", tail[0].text, re.S).group(1)
        proposal = parse_proposal(reply)                                                      # the example is a reply the parser accepts
        self.assertEqual(P.validate(proposal.source)["status"], "valid")
        from skillforge.skills.runtime import compile_skill
        compile_skill(proposal.source)
        for word in ("ghost", "pellet", "maze", "tile", "pac-man", "flee"):                    # environment neutral, no strategy
            self.assertNotIn(word, tail[0].text.lower())
        obj = parse_objective(json.dumps(FLEE_OBJECTIVE), {"min_effect_floor": 0.3, "min_coverage_floor": 0.1})
        prompt = agent_mod.programmer_prompt_kb(k, obj, [], None, None, None, structured=True, evidence="EVIDENCE-X")
        self.assertTrue(prompt.rstrip().endswith(tail[0].text.rstrip()))
        self.assertLess(prompt.index("Reply with ONE JSON object"), prompt.index("Required parameter declaration"))
        self.assertLess(prompt.index("EVIDENCE-X"), prompt.index("Required parameter declaration"))
        optional = agent_mod.programmer_prompt_kb(kn.Knowledge("K1P", "knowledge/pacman", "ppo_relative_v2", "speedrun"), obj, [], None, None, None, structured=True)
        self.assertNotIn("Required parameter declaration", optional)                          # the optional mode is unchanged

    def test_config_and_workflow_refuse_a_requirement_the_model_was_never_told(self):
        with self.assertRaises(dcfg.DiscoveryConfigError):
            dcfg.resolve({"discovery": {"parameter_declarations": "required"}})                # needs independent search
        with self.assertRaises(dcfg.DiscoveryConfigError):
            dcfg.resolve({"discovery": {"parameter_declarations": "sometimes"}})
        from skillforge.discovery.cli import build_workflow
        cfg = fast_config(**{"discovery.search": "independent", "discovery.parameter_declarations": "required", "discovery.knowledge": "K1P"})
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                build_workflow(cfg, Library(tmp), MockProvider({}), evaluator=object())
        self.assertEqual(dcfg.resolve({})["discovery"]["parameter_declarations"], "optional")


@needs_native
class IndependentWorkflowTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self._tmp.cleanup()

    def run_search(self, programmer, **over):
        import tests.test_discovery as td
        seen = []

        class Counting(MockProvider):
            def complete(self, settings, messages, schema=None):
                seen.append((settings["role"], settings["seed"], "\n".join(m["content"] for m in messages)))
                return super().complete(settings, messages, schema)
        cfg = fast_config(**dict({"discovery.search": "independent", "discovery.sampling_budget": len(programmer), "discovery.shortlist": 2, "discovery.max_objectives": 1,
                                  "discovery.critic_mode": "none"}, **over))
        scripted = td.script(programmer=programmer)
        from skillforge.discovery.cli import build_workflow
        wf = build_workflow(cfg, Library(self._tmp.name), Counting(scripted), evaluator=td.make_evaluator())
        return wf, wf.run(FLEE_OBJECTIVE), seen

    def test_pipeline_deduplicates_screens_selects_and_never_shows_previous_code(self):
        import tests.test_discovery as td
        reformatted = FLEE_FIXTURE.replace("    here = state.player.tile\n", "    # same code\n    here = state.player.tile\n\n")
        programmer = [td.prog(FLEE_FIXTURE), td.prog(reformatted), td.prog(mock.V1_FORBIDDEN_IMPORT), td.prog(mock.V2_WRONG_DIRECTION)]
        wf, summary, seen = self.run_search(programmer)
        res = summary["objectives"][0]
        outcomes = {c["candidate_id"]: c["outcome"] for c in res["candidates"]}
        self.assertEqual(outcomes["0_s2"], "duplicate")
        self.assertEqual(outcomes["0_s3"], "structural_invalid")
        self.assertEqual(res["search"]["code_duplicates"], 1)
        self.assertEqual(res["search"]["generated"], 4)
        self.assertEqual(res["search"]["programmer_calls"], 4)
        self.assertLessEqual(res["search"]["shortlisted"], 2)
        self.assertIn(res["best_candidate"], ("0_s1", "0_s4"))
        programmer_prompts = [p for role, _, p in seen if role == "programmer"]
        self.assertEqual(len(programmer_prompts), 4)
        for p in programmer_prompts:
            for banned in ("Your previous version", "Best version so far", "Feedback to address", "NOTICE:"):
                self.assertNotIn(banned, p)
        self.assertEqual(len({s for role, s, _ in seen if role == "programmer"}), 4)               # independent generation seeds
        self.assertTrue(os.path.exists(os.path.join(wf.run_dir, "objectives", "0", "search.json")))
        self.assertEqual(summary["metrics"]["duplicate_proposals"], 1)
        from diagnostics.compare_search import run_row
        row = run_row(wf.run_dir)
        self.assertEqual((row["programmer_calls"], row["generated"]), (4, 4))
        self.assertEqual(row["duplicates"], 1)
        self.assertGreater(row["seconds"]["generation"] + row["seconds"]["full_evaluation"], 0)
        self.assertEqual(row["param"]["declared_and_searched"], 0)

    def test_parameter_optimisation_keeps_the_original_and_records_provenance(self):
        import tests.test_discovery as td
        wf, summary, _ = self.run_search([td.prog(REACH_FLEE)], **{"discovery.optimize_parameters": True, "discovery.optimizer_max_evaluations": 3, "discovery.optimizer_grid": 3})
        res = summary["objectives"][0]
        base_dir = os.path.join(wf.run_dir, "candidates", "0_s1")
        self.assertEqual(open(os.path.join(base_dir, "skill.py"), encoding="utf-8").read().strip(), REACH_FLEE.strip())        # the LLM's original is preserved
        rec = json.load(open(os.path.join(base_dir, "parameters.json"), encoding="utf-8"))
        self.assertEqual(rec["base_values"], {"PARAM_REACH": 6})
        self.assertEqual(rec["trace"][0]["label"], "defaults")
        self.assertLessEqual(rec["evaluations"], 3)
        self.assertIn(rec["chosen_values"]["PARAM_REACH"], (2, 4, 6, 8))
        self.assertIn("development pools only", rec["evidence"])
        self.assertLessEqual(res["search"]["optimizer_evaluations"], 3)
        if rec["changed"]:
            self.assertTrue(os.path.exists(os.path.join(wf.run_dir, "candidates", "0_s1_p", "skill.py")))
            vc = [c for c in res["candidates"] if c["candidate_id"] == "0_s1_p"][0]
            self.assertEqual(vc["skill_class"], "llm_parameter_optimized")
            self.assertEqual(vc["base_candidate"], "0_s1")

    def test_cheap_screen_and_development_fitness_use_development_evidence_only(self):
        from skillforge.discovery.evaluator import SkillEvaluator
        from skillforge.discovery.schemas import parse_objective
        ev = SkillEvaluator(fast_config())
        obj = parse_objective(json.dumps(FLEE_OBJECTIVE), {"min_effect_floor": 0.3, "min_coverage_floor": 0.1})
        cheap = ev.screen_cheap(FLEE_FIXTURE, obj)
        self.assertTrue(cheap["structural_ok"] and cheap["runtime_clean"])
        self.assertEqual(cheap["requirements_total"], 9)
        self.assertEqual(ev.screen_cheap(FLEE_FIXTURE, obj)["fingerprint"], cheap["fingerprint"])
        bad = ev.screen_cheap(mock.V1_FORBIDDEN_IMPORT, obj)
        self.assertFalse(bad["structural_ok"])
        fit = ev.development_fitness(FLEE_FIXTURE, obj)
        self.assertEqual(fit["requirements_met"], cheap["requirements_met"])
        self.assertFalse(fit["counterfactual_ran"])                                       # global mode: behaviour only, nothing else is run
        self.assertFalse(ev.development_fitness(mock.V1_FORBIDDEN_IMPORT, obj)["all_passed"])

    def test_required_mode_repairs_within_the_call_budget_and_records_statistics(self):
        import tests.test_discovery as td
        wf, summary, seen = self.run_search([td.prog(NO_DECL), td.prog(UNUSED), td.prog(REACH_FLEE)],
                                            **{"discovery.knowledge": "K1R", "discovery.parameter_declarations": "required", "discovery.sampling_budget": 3,
                                               "discovery.shortlist": 1})
        s = summary["objectives"][0]["search"]
        self.assertEqual((s["programmer_calls"], s["calls_used"], s["generated"]), (3, 3, 1))                 # two repairs and the sample, all inside the budget of 3
        self.assertEqual(s["declaration_rejections"], 2)
        self.assertEqual(s["declaration_status"], {"valid": 1, "invalid": 0, "missing": 0})
        self.assertEqual((s["declaring_candidates"], s["declaration_mode"]), (1, "required"))
        prompts = [p for role, _, p in seen if role == "programmer"]
        self.assertNotIn("declaration was rejected", prompts[0])
        self.assertIn("tunable-parameter declaration was rejected", prompts[1])
        self.assertIn("no tunable parameter is declared", prompts[1])
        self.assertIn("PARAM_REACH is declared but never used", prompts[2])
        for p in prompts:
            self.assertTrue(p.rstrip().endswith("```") or "Required parameter declaration" in p)             # the requirement is in every attempt's prompt
            self.assertIn("MUST declare 1 to 3 tunable parameters", p)
        cand = summary["objectives"][0]["candidates"][0]
        self.assertEqual(cand["declaration"]["status"], "valid")
        self.assertEqual(cand["declaration"]["attempts"], 3)
        self.assertEqual(s["optimization_skipped"], {"optimization_disabled": 1})                           # optimisation was off: the reason is recorded, not silent

    def test_required_mode_that_never_gets_a_valid_declaration_fails_visibly(self):
        import tests.test_discovery as td
        wf, summary, _ = self.run_search([td.prog(NO_DECL), td.prog(NO_DECL), td.prog(NO_DECL)],
                                         **{"discovery.knowledge": "K1R", "discovery.parameter_declarations": "required", "discovery.sampling_budget": 2})
        res = summary["objectives"][0]
        s = res["search"]
        self.assertEqual((s["calls_used"], s["declaration_failed_samples"], s["generated"]), (2, 1, 0))      # the budget caps the repairs
        self.assertEqual(res["candidates"][0]["outcome"], "declaration_invalid")
        self.assertEqual(res["status"], "rejected_no_candidate")

    def test_optional_mode_records_why_optimisation_was_skipped(self):
        import tests.test_discovery as td
        wf, summary, _ = self.run_search([td.prog(NO_DECL), td.prog(REACH_FLEE), td.prog(UNUSED)],
                                         **{"discovery.optimize_parameters": True, "discovery.shortlist": 3, "discovery.optimizer_max_evaluations": 2, "discovery.optimizer_grid": 3})
        s = summary["objectives"][0]["search"]
        self.assertEqual(s["declaration_status"], {"valid": 1, "invalid": 1, "missing": 1})
        self.assertEqual(s["declaring_candidates"], 2)
        self.assertEqual(s["valid_unused_parameters"], 1)
        self.assertEqual(s["optimization_attempts"], s["eligible_for_optimization"])
        self.assertLessEqual(s["optimization_attempts"], 1)
        skipped = s["optimization_skipped"]
        self.assertTrue(set(skipped) <= {"no_declaration", "invalid_declaration", "parameters_do_not_change_development_behaviour", "evaluation_budget_exhausted"})
        self.assertEqual(sum(skipped.values()) + s["eligible_for_optimization"], s["shortlisted"])             # every shortlisted candidate is accounted for

    def test_refinement_is_still_the_default(self):
        self.assertEqual(dcfg.resolve({})["discovery"]["search"], "refine")


if __name__ == "__main__":
    unittest.main()


class AblationAndStatsTests(unittest.TestCase):
    SRC = "PARAM_T = 3\nPARAM_T_MIN = 1\nPARAM_T_MAX = 9\n\ndef skill(state):\n    if len(state.legal_actions) > PARAM_T:\n        return state.legal_actions[0]\n    return 'NOOP'\n"

    def make_run(self, root):
        import json
        for cid, src in (("0_s1", self.SRC), ("1_s2", "def skill(state):\n    return 'NOOP'\n"), ("2_s3_p", self.SRC)):
            d = os.path.join(root, "candidates", cid)
            os.makedirs(d)
            json.dump({"candidate_id": cid, "skill_class": "pure_llm"}, open(os.path.join(d, "candidate.json"), "w"))
            open(os.path.join(d, "skill.py"), "w").write(src)

    def test_frozen_candidates_keep_only_valid_declarations_and_skip_tuned_variants(self):
        import tempfile
        from diagnostics import parameter_ablation as pa
        with tempfile.TemporaryDirectory() as t:
            self.make_run(t)
            got = pa.frozen_candidates([t])
        self.assertEqual([c[1] for c in got], ["0_s1"])

    def test_compare_and_summarize(self):
        from diagnostics import parameter_ablation as pa
        lo = {"all_passed": False, "requirements_met": 1, "requirements_total": 4, "net_lb": 0.0, "net": 0.0}
        hi = dict(lo, requirements_met=3)
        self.assertEqual(pa.compare(lo, hi), "better")
        self.assertEqual(pa.compare(hi, lo), "worse")
        self.assertEqual(pa.compare(lo, dict(lo)), "same")
        rows = [{"changed": True, "search_pool_comparison": "better", "check_pool_comparison": "same", "evaluations": 5, "seconds": 1.0},
                {"changed": False, "search_pool_comparison": "same", "evaluations": 1, "seconds": 2.0}]
        s = pa.summarize(rows)
        self.assertEqual((s["optimised_changed"], s["search_pool"]["better"], s["check_pool"]["same"], s["evaluations"]), (1, 1, 1, 6))

    def test_declaration_stats_sum_over_objectives(self):
        from diagnostics import compare_search as cs
        s = [{"declaring_candidates": 2, "declaration_status": {"valid": 1, "invalid": 1}, "optimization_skipped": {"no_declaration": 3}, "declaration_mode": "required"},
             {"declaring_candidates": 1, "declaration_status": {"valid": 1}, "optimization_skipped": {"no_declaration": 1, "invalid_declaration": 2}}]
        d = cs.declaration_stats(s)
        self.assertEqual(d["declaring_candidates"], 3)
        self.assertEqual(d["declaration_status"], {"valid": 2, "invalid": 1})
        self.assertEqual(d["optimization_skipped"], {"no_declaration": 4, "invalid_declaration": 2})
        self.assertEqual(d["mode"], ["required"])


class NumericLiteralTests(unittest.TestCase):
    def labels(self, src):
        from diagnostics.numeric_literals import classify_literals
        return {(l["value"], l["label"]) for l in classify_literals(src)}

    def test_thresholds_are_tunable_and_indexes_actions_and_offsets_are_not(self):
        src = ("def skill(state):\n    d = state.dist[0]\n    if d < 6:\n        return 2\n    xs = state.items[:3]\n    t = danger(state, 4)\n"
               "    if d * 0.5 > len(xs):\n        return 1\n    return near(state, radius=3) + 1\n")
        got = self.labels(src)
        self.assertIn((6, "tunable"), got)
        self.assertIn((4, "tunable"), got)
        self.assertIn((0.5, "tunable"), got)
        self.assertIn((3, "tunable"), got)             # radius=3 (the slice [:3] is also a 3: both labels exist)
        self.assertIn((0, "structural"), got)
        self.assertIn((2, "action_id"), got)
        self.assertIn((1, "action_id"), got)

    def test_unparseable_source_has_no_literals(self):
        from diagnostics.numeric_literals import classify_literals
        self.assertEqual(classify_literals("def ("), [])
