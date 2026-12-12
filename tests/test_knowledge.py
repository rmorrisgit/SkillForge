"""Knowledge configurations K0 / K1 / K2: the frozen control, the sectioned bundles, role-specific content, compact feedback, run records, and the
mechanics numbers against the engine. Native-core tests are skipped when the core is not built."""
import json
import os
import re
import tempfile
import unittest

from skillforge.discovery import agents as agent_mod
from skillforge.discovery import config as dcfg
from skillforge.discovery import knowledge as kn
from skillforge.discovery.evaluator import feedback_text, feedback_text_compact
from skillforge.skills.api import FRIGHT_TICKS_BY_LEVEL, build_state
from skillforge.skills.runtime import compile_skill
from tests import knowledge_inputs as ki
from tests.helpers import fast_config, needs_native, synthetic_raw
from tests.test_discovery_iteration import synthetic_report

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GOLDEN = {
    "role_specs": "bac75ca15f09395f44c1f197726ccc2fba876816c872c94def7e49b13df2fd67",
    "curriculum": "2a86cfc066bca1f431c53226776ffc6f8adb6228d15004abdf1f63cf8f6ada4e",
    "curriculum_retry": "a7f53925e2342da7051aa73efe887c11b03ac801d48635f3ed993fbbe1dc89ef",
    "curriculum_evidence": "cce3656ebd339b15fd3465b0f2ac27792b3d8bd3b6d54fbd9f99a37cf9688904",
    "programmer_first": "f3f5875760cf84c9f608581cd7729b3d5db527a82abd5fe47eb17dac4f538f2f",
    "programmer_revision": "4242ca35b0229f8e5c1e7248bb28a35c5fc477e349c12b049cb735d8f173f40f",
    "critic": "0660309d8d16408de7ac1ffb04d922e9d5226fb8e151ff06cba68b3fb534eec5",
    "critic_legend": "1150ca37654ea4a2d6096028c5387a526e4d0a39700acc5630544e98dc1419b5",
    "feedback_global": "170fff49928a204b2ea880221dac7c7e3c3bcff7f22fff7ae12d1613ff005bb3",
    "feedback_global_heldout": "4cec1ac55eafeb0fadaff6fd72172e06806202cca701aa14c60451717d993253",
}
API_K0_SHA = "7de35739ea69384869ac48c2d92a0faac9df54afde8db61faf69eca0391af53b"
PROTOCOLS = ("global", "specialist", "ppo_relative_v1", "ppo_relative_v2")


def kb(name, protocol="ppo_relative_v2", goal="speedrun"):
    return kn.Knowledge(name, "knowledge/pacman", protocol, goal)


class FrozenControlTests(unittest.TestCase):
    def test_k0_prompts_are_byte_identical_to_the_originals(self):
        for key, text in ki.k0_components().items():
            self.assertEqual(ki.sha(text), GOLDEN[key], f"K0 component {key} changed; earlier experiments are no longer comparable")

    def test_k0_api_text_is_frozen(self):
        self.assertEqual(ki.sha(ki.k0_api()), API_K0_SHA)
        self.assertEqual(ki.sha(kb("K0").legacy_api()), API_K0_SHA)

    def test_k0_has_no_sections_and_default_is_k0(self):
        k = kb("K0")
        self.assertTrue(k.legacy)
        self.assertFalse(k.compact_feedback)
        self.assertEqual(k.sections("programmer"), [])
        self.assertIs(k.role_specs(), agent_mod.ROLE_SPECS)
        self.assertEqual(dcfg.resolve({})["discovery"]["knowledge"], "K0")

    def test_k0_feedback_is_the_original_text(self):
        # the evaluator keeps feedback_text for K0; the compact text is only used by K1/K2
        self.assertEqual(ki.sha(feedback_text(synthetic_report())), GOLDEN["feedback_global"])


class LoaderTests(unittest.TestCase):
    def test_bundle_names_and_config_validation(self):
        self.assertEqual(kn.bundle_names("knowledge/pacman"), ["K0", "K1", "K1P", "K1R", "K2", "K3", "K3R", "KP", "KP3", "KP3R", "KP4", "KP4C", "KP4R", "KP5"])
        self.assertEqual(dcfg.resolve({"discovery": {"knowledge": "K2"}})["discovery"]["knowledge"], "K2")
        with self.assertRaises(dcfg.DiscoveryConfigError):
            dcfg.resolve({"discovery": {"knowledge": "K9"}})

    def test_every_bundle_resolves_for_every_protocol_and_goal(self):
        for name in ("K1", "K1P", "K2"):
            for protocol in PROTOCOLS:
                for goal in kn.GOALS:
                    k = kb(name, protocol, goal)
                    for role in kn.ROLES:
                        self.assertTrue(k.sections(role), (name, protocol, goal, role))
                    self.assertEqual(k.budget_report(), [], f"{name}/{protocol}/{goal} exceeds its budget: {k.budget_report()}")

    def test_unknown_sections_fail_loudly(self):
        with self.assertRaises(kn.KnowledgeError):
            kn.Knowledge("K9", "knowledge/pacman", "global", "general")
        with self.assertRaises(kn.KnowledgeError):
            kn.Knowledge("K1", "knowledge/pacman", "bogus", "general")

    def test_k1p_is_k1_plus_only_the_generic_parameter_section(self):
        ids1 = [s.id for s in kb("K1").sections("programmer")]
        idsp = [s.id for s in kb("K1P").sections("programmer")]
        self.assertEqual([i for i in idsp if i not in ids1], ["parameters.md#Tunable parameters"])
        for role in ("curriculum", "critic"):
            self.assertEqual([s.id for s in kb("K1P").sections(role)], [s.id for s in kb("K1").sections(role)])
        text = kb("K1P").text("programmer")
        self.assertIn("PARAM_LIMIT_MIN", text)
        for word in ("ghost", "pellet", "maze", "Pac-Man"):                      # generic mechanism text: no game content, no strategy
            self.assertNotIn(word, kb("K1P").sections("programmer")[3].text)

    def test_k2_is_k1_plus_mechanics(self):
        for role in kn.ROLES:
            ids1 = [s.id for s in kb("K1").sections(role)]
            ids2 = [s.id for s in kb("K2").sections(role)]
            extra = [i for i in ids2 if i not in ids1]
            self.assertEqual([i for i in ids2 if i in ids1], ids1, role)           # K2 contains every K1 section, in the same order
            self.assertTrue(extra and all(i.startswith("mechanics.md#") for i in extra), (role, extra))
        self.assertNotIn("mechanics.md", " ".join(s.id for r in kn.ROLES for s in kb("K1").sections(r)))

    def test_role_contents(self):
        k1, k2 = kb("K1"), kb("K2")
        self.assertIn("```python example", k1.text("programmer"))
        self.assertNotIn("```python example", k1.text("critic"))                       # the critic gets the API reference, not the syntax fragments
        self.assertNotIn("```python example", k1.text("curriculum"))
        self.assertIn("goal:speedrun", " ".join(s.id for s in k1.sections("curriculum")))
        self.assertIn("Ghost targeting", k2.text("programmer"))
        self.assertNotIn("Ghost targeting", k2.text("critic"))
        for role in kn.ROLES:
            self.assertNotIn("Ghost movement and speeds", k1.text(role))
        self.assertIn("Ghost movement and speeds", k2.text("curriculum"))

    def test_api_doc_is_one_copy(self):
        for name in ("K1", "K2"):
            text = kb(name).text("programmer")
            self.assertEqual(text.count("# Skill API"), 1)
            self.assertEqual(text.count("## Helper functions"), 1)

    def test_record_has_sections_hashes_and_sizes_and_is_stable(self):
        a, b = kb("K2").record(), kb("K2").record()
        self.assertEqual(a, b)
        self.assertNotEqual(a["bundle_sha256"], kb("K1").record()["bundle_sha256"])
        sec = a["roles"]["programmer"]["sections"][0]
        self.assertEqual(set(sec), {"id", "source", "chars", "est_tokens", "sha256"})
        self.assertEqual(len(sec["sha256"]), 64)
        self.assertEqual(kb("K0").record()["api_doc"]["sha256"], API_K0_SHA)
        json.dumps(a)

    def test_protocol_and_goal_selection(self):
        cfg = dcfg.resolve({})
        self.assertEqual(kn.protocol_key(cfg), "global")
        self.assertEqual(kn.goal_key(cfg), "general")
        self.assertEqual(kn.goal_key({"acceptance": {"mode": "ppo_relative"}}, {"reward_weights": {"score": 0.0, "pellet": 10}}), "speedrun")
        self.assertEqual(kn.goal_key({"acceptance": {"mode": "ppo_relative"}}, {"reward_weights": {"score": 1.0}}), "score")

    def test_wording_is_protocol_aware(self):
        ppo = kb("K1", "ppo_relative_v2").text("programmer")
        glob = kb("K1", "global").text("programmer")
        spec = kb("K1", "specialist").text("programmer")
        self.assertIn("survival, then pellets", ppo)
        self.assertIn("confirmatory", ppo)
        self.assertNotIn("What your skill replaces", ppo)
        self.assertIn("handcrafted pathfinding controller", glob)
        self.assertIn("Whole-game play is only a catastrophe floor", spec)
        self.assertIn("does NOT pause", kb("K2").text("programmer"))
        for text in (ppo, glob):
            self.assertIn("instead of", text)
        self.assertIn("tunnel_rows", ppo)

    def test_roles_are_loaded_and_protocol_neutral(self):
        specs = kb("K1").role_specs()
        self.assertEqual(set(specs), set(kn.ROLES))
        self.assertNotEqual(specs["critic"].backstory, agent_mod.ROLE_SPECS["critic"].backstory)
        self.assertIn("deterministic evaluator decides", specs["critic"].backstory)


class PromptTests(unittest.TestCase):
    def setUp(self):
        import json as _j
        from skillforge.discovery import mock
        from skillforge.discovery.schemas import parse_objective
        self.obj = parse_objective(_j.dumps(mock.OBJECTIVE), ki.FLOORS)
        self.acc = dcfg.resolve({})["acceptance"]
        self.ctx = {"baseline": {"baseline_effects": [{"situation": "any", "metric": "pellet_distance_gain", "states": 120, "baseline_mean_effect": 0.5}]},
                    "library": {"accepted_skills": []}, "research_inputs": {}}

    def test_programmer_prompt_contains_bundle_and_feedback(self):
        k = kb("K2")
        p = agent_mod.programmer_prompt_kb(k, self.obj, [], "def skill(state):\n    return None\n", "FEEDBACK-X", None, structured=True, comparison="CMP", evidence="EV")
        for needle in ("Reference material", "FEEDBACK-X", "CMP", "EV", "Mode changes and timing", "Skill API", "pellet_distance_gain"):
            self.assertIn(needle, p)
        self.assertLess(p.index("Reference material"), p.index("FEEDBACK-X"))

    def test_critic_prompt_requires_measured_and_interpretation(self):
        p = agent_mod.critic_prompt_kb(kb("K1"), self.obj, "def skill(state):\n    return None\n", "REPORT-X", [{"v": 1}], None, "CMP")
        self.assertIn("Measured:", p)
        self.assertIn("Interpretation:", p)
        self.assertIn("REPORT-X", p)
        self.assertIn("it alone decides acceptance", p)

    def test_curriculum_drops_controller_baseline_in_ppo_modes_with_evidence(self):
        ev_ctx = dict(self.ctx, trajectory_evidence={"how_to_read": "x", "policies": {"p": {"deaths_per_1000_steps": 3.0}}})
        ppo = agent_mod.curriculum_prompt_kb(kb("K1", "ppo_relative_v2"), ev_ctx, self.acc)
        self.assertNotIn("baseline_effects", ppo)
        self.assertNotIn("baseline's mean effect is poor", ppo)
        glob = agent_mod.curriculum_prompt_kb(kb("K1", "global", "general"), self.ctx, self.acc)
        self.assertIn("baseline_effects", glob)

    def test_k1_k2_prompts_are_smaller_or_equal_than_budget_window(self):
        for name in ("K1", "K2"):
            for protocol in PROTOCOLS:
                k = kb(name, protocol)
                p = agent_mod.programmer_prompt_kb(k, self.obj, [], "x = 1\n" * 40, "F" * 3000, None, comparison="C" * 1500, evidence="E" * 1500)
                self.assertLess(kn.est_tokens(p), 10240, (name, protocol, kn.est_tokens(p)))


class CompactFeedbackTests(unittest.TestCase):
    def test_shorter_and_keeps_failed_values_and_thresholds(self):
        rep = synthetic_report()
        full, compact = feedback_text(rep), feedback_text_compact(rep)
        self.assertLess(len(compact), len(full))
        self.assertIn("FAIL dev_game:survival: measured 0.476; required >= 0.900", compact)
        self.assertIn("PASSED requirements", compact)
        self.assertIn("dev:coverage 1.000 >= 0.300", compact)
        self.assertNotIn("Largest remaining gaps", compact)
        self.assertNotIn("How the skill is used", compact)
        self.assertLess(compact.index("FAILED requirements"), compact.index("PASSED requirements"))

    def test_heldout_numbers_stay_hidden(self):
        rep = synthetic_report(heldout=True)
        compact = feedback_text_compact(rep)
        for r in rep["requirements"]:
            if r["name"].startswith("heldout") and isinstance(r["value"], float):
                self.assertNotIn(f"{r['value']:.3f}", compact.split("Failed held-out")[-1] if "Failed held-out" in compact else "")
        visible = [r for r in rep["requirements"] if r["name"].startswith("heldout")]
        for r in visible:
            self.assertNotIn(f"{r['name']}: measured", compact)

    def test_evaluator_switches_on_the_knowledge_setting(self):
        from skillforge.discovery.evaluator import SkillEvaluator
        rep = synthetic_report()
        for name, expect_compact in (("K0", False), ("K1", True), ("K2", True)):
            ev = SkillEvaluator.__new__(SkillEvaluator)
            ev.cfg = {"discovery": {"knowledge": name}}
            text = ev._make_feedback(rep)
            self.assertEqual("PASSED requirements" in text, expect_compact, name)
        self.assertEqual(ki.sha(SkillEvaluator._feedback(rep)), GOLDEN["feedback_global"])


class ApiExampleTests(unittest.TestCase):
    """Every ```python example fragment of docs/SKILL_API.md is the body of skill(state) and must run without a runtime error."""

    @staticmethod
    def fragments():
        with open(os.path.join(ROOT, "docs", "SKILL_API.md"), encoding="utf-8") as f:
            return re.findall(r"```python example\n(.*?)```", f.read(), re.S)

    def wrap(self, body):
        return "def skill(state):\n" + "".join("    " + l + "\n" if l.strip() else "\n" for l in body.split("\n")) + "    return None\n"

    def test_there_are_several_neutral_examples_and_none_uses_first_action(self):
        frags = self.fragments()
        self.assertGreaterEqual(len(frags), 6)
        self.assertFalse([f for f in frags if "first_action" in f])

    def test_fragments_compile_and_run_on_synthetic_states(self):
        for body in self.fragments():
            skill = compile_skill(self.wrap(body))
            for ghosts in ([((8, 5), 1), ((12, 12), 3)], [((8, 5), 3)], []):
                r = skill.run(build_state(synthetic_raw(player=(5, 5), ghosts=ghosts)))
                self.assertIsNone(r.error_kind, (body, ghosts, r.error))

    @needs_native
    def test_fragments_run_on_real_game_states(self):
        import tests.test_discovery as td
        from skillforge.discovery.evaluator import SkillEvaluator
        ev = td.SHARED or SkillEvaluator(fast_config())
        states = [build_state(s.raw) for s in ev.dev()[:25]]
        for body in self.fragments():
            skill = compile_skill(self.wrap(body))
            for st in states:
                r = skill.run(st)
                self.assertIsNone(r.error_kind, (body, r.error))


class MechanicsAgainstEngineTests(unittest.TestCase):
    """Numbers in knowledge/pacman/mechanics.md checked against the engine source and the maze."""

    @classmethod
    def setUpClass(cls):
        with open(os.path.join(ROOT, "pacman.c", "pacman.c"), encoding="utf-8") as f:
            cls.src = f.read()
        with open(os.path.join(ROOT, "knowledge", "pacman", "mechanics.md"), encoding="utf-8") as f:
            cls.doc = f.read()

    def test_constants_in_the_engine_source(self):
        self.assertRegex(self.src, r"#define NUM_LIVES\s+\(3\)")
        self.assertRegex(self.src, r"#define NUM_DOTS\s+\(244\)")
        self.assertRegex(self.src, r"#define NUM_PILLS\s+\(4\)")
        self.assertIn("{ 25, 0 }, { 2, 0 }, { 27, 34 }, { 0, 34 }", self.src)                  # scatter corners; skill y = engine y - 3
        for text in ("(25,-3)", "(2,-3)", "(27,31)", "(0,31)", "244", "3 lives"):
            self.assertIn(text, self.doc)

    def test_frightened_durations_in_the_doc_match_the_level_table(self):
        seconds = [t // 60 for t in FRIGHT_TICKS_BY_LEVEL[:16]]
        self.assertEqual(seconds, [6, 5, 4, 3, 2, 5, 2, 2, 1, 5, 2, 1, 1, 3, 1, 1])
        self.assertIn("6, 5, 4, 3, 2, 5, 2, 2, 1, 5, 2, 1, 1, 3, 1, 1", self.doc)
        self.assertEqual(FRIGHT_TICKS_BY_LEVEL[16:], (1, 60, 1, 1, 1))

    def test_speed_numbers(self):
        from skillforge.skills.api import PLAYER_TICKS_PER_TILE, PHASE_SCHEDULE
        self.assertAlmostEqual(PLAYER_TICKS_PER_TILE, 9.14, places=2)
        self.assertAlmostEqual(8 * 7 / 6, 9.33, places=2)                                         # ghosts: 6 of 7 ticks move one pixel
        self.assertAlmostEqual(8 / 0.5, 16.0)
        self.assertAlmostEqual(8 / 1.5, 5.33, places=2)
        self.assertEqual([end for end, _ in PHASE_SCHEDULE], [420, 1620, 2040, 3240, 3540, 4740, 5040])
        self.assertIn("420, 1620, 2040, 3240, 3540, 4740, 5040", self.doc)

    @needs_native
    def test_maze_structure(self):
        import tests.test_discovery as td
        from skillforge.discovery.evaluator import SkillEvaluator
        from skillforge.skills.maze import COLS, ROWS, graph_for, blocked_bytes
        ev = td.SHARED or SkillEvaluator(fast_config())
        raw = ev.dev()[0].raw
        state = build_state(raw)
        tiles = state.get("tiles")
        g = graph_for(blocked_bytes(tiles))
        start = (13, 23)
        seen, stack = {start}, [start]
        while stack:
            x, y = stack.pop()
            for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
                nx, ny = (x + dx) % COLS, y + dy
                if 0 <= ny < ROWS and tiles[ny][nx] not in (1, 4) and (nx, ny) not in seen:
                    seen.add((nx, ny))
                    stack.append((nx, ny))
        exits = {}
        for x, y in seen:
            exits[(x, y)] = sum(1 for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0))
                                if 0 <= y + dy < ROWS and tiles[y + dy][(x + dx) % COLS] not in (1, 4))
        self.assertEqual(len(seen), 300)
        self.assertEqual(sum(1 for v in exits.values() if v >= 3), 34)
        self.assertEqual(sum(1 for v in exits.values() if v == 3), 28)
        self.assertEqual(sum(1 for v in exits.values() if v == 4), 6)
        self.assertEqual(sum(1 for v in exits.values() if v < 2), 0)
        self.assertIsNotNone(g)

    @needs_native
    def test_level_start_pellets(self):
        from skillforge.discovery.scenarios import collect_scenarios  # noqa: F401  (module import check only)
        import tests.test_discovery as td
        from skillforge.discovery.evaluator import SkillEvaluator
        ev = td.SHARED or SkillEvaluator(fast_config())
        states = [build_state(s.raw) for s in ev.dev()]
        self.assertLessEqual(max(s.get("pellets_remaining") for s in states), 244)
        for s in states:
            self.assertTrue(set(s.get("power_pellets")) <= {(1, 3), (26, 3), (1, 23), (26, 23)})


@needs_native
class KnowledgeWorkflowTests(unittest.TestCase):
    """Mocked workflows (no model): the run record, the prompts each agent really receives, and that K0 is unchanged."""

    def run_wf(self, knowledge):
        import tests.test_discovery as td
        over = {"discovery.knowledge": knowledge, "discovery.max_revisions": 1}
        cfg = fast_config(**over)
        with tempfile.TemporaryDirectory() as tmp:
            from skillforge.discovery.llm import MockProvider
            from skillforge.skills.library import Library
            from skillforge.discovery.cli import build_workflow
            from skillforge.discovery import mock
            provider = MockProvider({k: list(v) for k, v in mock.SCRIPT.items()})
            wf = build_workflow(cfg, Library(tmp), provider, evaluator=td.make_evaluator(**over))
            summary = wf.run()
            run = json.load(open(os.path.join(wf.run_dir, "run.json"), encoding="utf-8"))
            know = json.load(open(os.path.join(wf.run_dir, "knowledge.json"), encoding="utf-8"))
            calls = json.load(open(os.path.join(wf.run_dir, "llm_calls.json"), encoding="utf-8"))
        return wf, summary, run, know, calls

    def test_k0_workflow_prompts_are_the_legacy_prompts(self):
        wf, summary, run, know, calls = self.run_wf("K0")
        self.assertTrue(know["legacy"])
        self.assertEqual(run["knowledge"]["api_doc"]["sha256"], API_K0_SHA)
        prog = [c for c in calls if c["role"] == "programmer"][0]
        text = prog["messages"][1]["content"]
        self.assertIn("What your skill replaces", text)                                            # the original API text, not the corrected one
        self.assertNotIn("Reference material", text)

    def test_k1_and_k2_records_and_prompts(self):
        sizes = {}
        for name in ("K1", "K2"):
            wf, summary, run, know, calls = self.run_wf(name)
            self.assertEqual(run["knowledge"], know)
            self.assertEqual(know["name"], name)
            self.assertFalse(know["legacy"])
            self.assertEqual(set(know["roles"]), set(kn.ROLES))
            for c in calls:
                self.assertGreater(c["prompt_chars"], 0)
                self.assertEqual(c["est_prompt_tokens"], int(round(c["prompt_chars"] / kn.CHARS_PER_TOKEN)))
            for role in kn.ROLES:
                self.assertIn("max_prompt_chars", summary["metrics"]["per_role"][role])
            prog = [c for c in calls if c["role"] == "programmer"][0]["messages"][1]["content"]
            critic = [c for c in calls if c["role"] == "critic"][0]["messages"][1]["content"]
            self.assertIn("Reference material", prog)
            self.assertIn("```python example", prog)
            self.assertNotIn("```python example", critic)
            self.assertIn("Measured:", critic)
            self.assertIn("Measured by the evaluator", critic)
            self.assertNotIn("What your skill replaces", prog)
            sizes[name] = len(prog)
        self.assertLess(sizes["K1"], sizes["K2"])


if __name__ == "__main__":
    unittest.main()


class PilotToolsTests(unittest.TestCase):
    def test_pilot_plan_is_complete_interleaved_and_identical_apart_from_the_bundle(self):
        from diagnostics import knowledge_pilot as kp
        runs = kp.plan(kp.BUNDLES, list(kp.MODES), [1, 2, 3])
        self.assertEqual(len(runs), 18)
        self.assertEqual(len(set(runs)), 18)
        self.assertEqual(runs, kp.plan(kp.BUNDLES, list(kp.MODES), [1, 2, 3]))                # fixed shuffle
        self.assertEqual({r[2] for r in runs[:6]}, {1})                                       # seeds are outermost
        cmds = {}
        for bundle, mode, seed in runs:
            lib, cmd = kp.command(bundle, mode, seed, python="python")
            cmds[(bundle, mode, seed)] = " ".join(cmd).replace(f"discovery.knowledge={bundle}", "discovery.knowledge=X").replace(lib, "LIB")
        for mode in kp.MODES:
            for seed in (1, 2, 3):
                self.assertEqual(len({cmds[(b, mode, seed)] for b in kp.BUNDLES}), 1, (mode, seed))
        text = cmds[("K1", "flee", 1)]
        for needle in ("screen_only=true", "critic_mode=llm", "num_ctx=12288", "max_tokens=2048", "protocol_ppo_speedrun_v1.json", "avoid_ghost_flee.json"):
            self.assertIn(needle, text)
        self.assertNotIn("avoid_ghost", cmds[("K1", "curriculum", 1)])
        self.assertIn("objective_policy=evidence", cmds[("K1", "curriculum", 1)])

    def test_compare_helpers(self):
        from diagnostics import compare_knowledge as ck
        calls, attrs = ck.helper_calls("def skill(state):\n    d = danger_distance(state, state.player.tile)\n    t = state.ghosts[0].frightened_ticks_left\n    return None\n")
        self.assertEqual(calls, {"danger_distance"})
        self.assertIn("frightened_ticks_left", attrs)
        self.assertEqual(ck.helper_calls("def skill(:"), (set(), set()))
        report = {"requirements": [{"name": "dev:coverage", "passed": True}, {"name": "dev_pcf:net_benefit", "passed": False}],
                  "feedback": "coverage 0.456 net -0.100"}
        crit = {"issues": ["Measured: net -0.100 fails", "Interpretation: dev:coverage is too low, try 0.777", "uses magic_helper(state)"],
                "instructions": ["call first_action(...) and magic_helper(state)"], "summary": "s"}
        s = ck.critic_scores(crit, report)
        self.assertEqual((s["issues"], s["issues_citing_passed_requirement"], s["prefixed_issues"]), (3, 1, 2))
        self.assertEqual(s["numbers_not_in_report"], 1)
        self.assertEqual(s["unknown_call_names"], ["magic_helper"])


class PilotModelOptionTests(unittest.TestCase):
    def test_other_model_changes_only_the_model_and_the_library(self):
        from diagnostics import knowledge_pilot as kp
        for bundle in kp.BUNDLES:
            lib_q, q = kp.command(bundle, "flee", 2, kp.default_root(kp.QWEN), python="python")
            lib_l, l = kp.command(bundle, "flee", 2, kp.default_root(kp.LLAMA), python="python", model=kp.LLAMA)
            norm = lambda cmd, lib, model: " ".join(cmd).replace(lib, "LIB").replace(model, "MODEL")
            self.assertEqual(norm(q, lib_q, kp.QWEN), norm(l, lib_l, kp.LLAMA))
            self.assertNotEqual(lib_q, lib_l)
        self.assertEqual(kp.default_root(kp.QWEN), "runs/exp_knowledge")
        self.assertEqual(kp.default_root(kp.LLAMA), "runs/exp_knowledge_llama31_8b")
        self.assertEqual(" ".join(l).count(kp.LLAMA), 3)
        self.assertNotIn(kp.QWEN, " ".join(l))
