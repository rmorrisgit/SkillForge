"""Static checks of generated capability code (skillforge/skills/static_check.py, static-check-v1), runtime errors that name their expression, and the
bounded static repair of the discovery workflow. The 16 candidates of discovery run 20261210-212009-1c1e7c are regression cases (tests/fixtures/)."""
import json
import os
import tempfile
import unittest

from skillforge.discovery.schemas import all_metric_names
from skillforge.skills import static_check as S
from skillforge.skills.runtime import compile_skill

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIX = os.path.join(ROOT, "tests", "fixtures", "regression_20261210_212009")


def fixture(name):
    with open(os.path.join(FIX, name + ".py"), encoding="utf-8") as f:
        return f.read()


def codes(report, bucket):
    return {x["code"] for x in report[bucket]}


class SchemaTests(unittest.TestCase):
    """The checker's record schemas are the live ones: every field a skill can read, and nothing else."""

    @classmethod
    def setUpClass(cls):
        from skillforge.discovery.scenarios import collect_scenarios
        cls.scen = collect_scenarios(101, 3, with_snapshots=True)

    def test_state_records_match_build_state(self):
        from skillforge.skills.api import build_state
        s = self.scen[0]
        st = build_state(s.raw, s.ticks, timers=s.timers)
        self.assertEqual(set(st._fields), set(S.RECORDS["state"]))
        for field, rec in (("maze", "maze"), ("player", "player"), ("stats", "stats"), ("level", "level"), ("time", "time")):
            self.assertEqual(set(st.get(field)._fields), set(S.RECORDS[rec]), field)
        self.assertEqual(set(st.get("ghosts")[0]._fields), set(S.RECORDS["ghost"]))

    def test_outcome_record_matches_the_simulator_and_predict_is_unchanged_by_tracing(self):
        from skillforge.predictive.simulator import Simulator
        sim = Simulator()
        try:
            _, outs = sim.rollouts(self.scen[0].snapshot, 5, "controller")
            self.assertEqual(set(outs[0]), set(S.RECORDS["outcome"]))                      # predict() outcomes: no trace key, no lead key
            traced = sim.branch(self.scen[0].snapshot, outs[0]["action"], 5, trace=True)
            self.assertEqual(set(traced) - set(S.RECORDS["outcome"]), {"trace"})
            self.assertEqual(len(traced["trace"]), traced["steps"])
        finally:
            sim.close()


class RegressionTests(unittest.TestCase):
    """What the static check says about each of the 16 saved candidates (13 were rejected as unreliable at runtime)."""
    FIELD = ("0_s1", "0_s2", "0_s4", "0_s5", "0_s8", "0_s9", "0_s12", "0_s14", "0_s16")      # outcome.pellet_distance_gain (0_s2 never ran that line)

    def report(self, name):
        return S.check(fixture(name), all_metric_names(), predictive=True)

    def test_metric_read_as_outcome_field_is_an_error_with_the_metric_explained(self):
        for name in self.FIELD:
            r = self.report(name)
            self.assertEqual(codes(r, "errors"), {"unknown_field"}, name)
            msg = r["errors"][0]["message"]
            self.assertIn("'pellet_distance_gain' is the objective's METRIC", msg)
            self.assertIn("end_pellet_distance", msg)                                      # a related documented field is suggested
            self.assertFalse(r["passed"])

    def test_indexing_a_function_and_float_of_a_string_are_errors(self):
        self.assertIn("index_function", codes(self.report("0_s7"), "errors"))
        self.assertIn("string_number", codes(self.report("0_s11"), "errors"))
        self.assertIn("no infinity", self.report("0_s11")["errors"][0]["message"])

    def test_empty_sequences_nullable_fields_and_cost_are_risks_not_errors(self):
        for name in ("0_s6", "0_s10", "0_s13"):
            r = self.report(name)
            self.assertEqual(r["errors"], [], name)
            self.assertIn("empty_sequence", codes(r, "risks"), name)
            self.assertIn("repeated_search", codes(r, "risks"), name)                     # 0_s10 and 0_s13 failed bounded_cost
        for name in ("0_s6", "0_s13"):                                                     # both passed outcome.end_tile (None after a lost life) to maze_distance
            self.assertIn("nullable_field", codes(self.report(name), "risks"), name)
        self.assertNotIn("nullable_field", codes(self.report("0_s10"), "risks"))         # it tests end_tile is not None

    def test_every_runtime_failure_of_the_run_is_flagged_before_execution(self):
        unreliable = ("0_s1", "0_s4", "0_s5", "0_s6", "0_s7", "0_s8", "0_s9", "0_s10", "0_s11", "0_s12", "0_s13", "0_s14", "0_s16")
        for name in unreliable:
            r = self.report(name)
            self.assertTrue(r["errors"] or r["risks"], name)
        for name in ("0_s3", "0_s15"):                                                     # ran cleanly: nothing to report
            r = self.report(name)
            self.assertEqual((r["errors"], r["risks"]), ([], []), name)

    def test_hidden_fields_are_never_named(self):
        r = S.check(fixture("0_s1"), all_metric_names(), predictive=True, hidden_fields=S.PLAIN_OUTCOME_HIDDEN)
        msg = r["errors"][0]["message"]
        for hidden in S.PLAIN_OUTCOME_HIDDEN:
            self.assertNotIn(hidden, msg)
        ok = "CAPABILITY_KIND = \"predictive\"\nHORIZON = 10\nCONTINUATION = \"controller\"\ndef score(state, outcome):\n    return outcome.end_safe_tiles\n" \
             "def applies(state):\n    return True\n"
        self.assertEqual(S.check(ok, (), predictive=True, hidden_fields=S.PLAIN_OUTCOME_HIDDEN)["errors"], [])   # reading an undocumented real field is not an error

    def test_helper_arity_and_method_calls(self):
        src = "def skill(state):\n    d = maze_distance(state, state.player.tile)\n    e = state.maze_distance(state.player.tile, (1, 1))\n    return None\n"
        r = S.check(src)
        self.assertIn("helper_arity", codes(r, "errors"))
        self.assertTrue(any("Helpers are plain functions" in e["message"] for e in r["errors"]))

    def test_number_fields_used_as_containers_are_errors(self):
        # static-check-v2. The applies() line of discovery run 20261212-221538-177b75 (corridor_traversal): it failed with the same runtime error in every
        # development state on all three repair attempts, because the static check had no rule for it and the repair request carried only the raw error
        bad = ("CAPABILITY_KIND = \"predictive\"\ndef applies(state):\n"
               "    return state.player.tile in state.maze.rows and len(state.maze.rows) == 2 and len(state.maze.cols) == 28 and state.player.direction in (1, 2, 3, 4)\n"
               "def score(state, outcome):\n    for r in state.pellets_remaining:\n        pass\n    return outcome.steps[0]\n")
        r = S.check(bad, (), predictive=True)
        found = [(e["code"], e["expression"]) for e in r["errors"]]
        for expr in ("state.maze.rows", "state.maze.cols", "state.pellets_remaining", "outcome.steps"):
            self.assertIn(("scalar_container", expr), found, expr)
        self.assertFalse(r["passed"])
        self.assertIn("state.tiles[y][x]", next(e["message"] for e in r["errors"] if e["expression"] == "state.maze.rows"))
        self.assertEqual(S.VERSION, "static-check-v2")
        # containers are fine: tiles, tuples of tiles, legal actions, ghost lists, tunnel rows; a number compared or used in arithmetic is fine
        ok = ("CAPABILITY_KIND = \"predictive\"\ndef applies(state):\n"
              "    x, y = state.player.tile\n    return state.tiles[y][x] != WALL and 3 in state.legal_actions and y in state.maze.tunnel_rows "
              "and len(state.power_pellets) > 0 and len(state.ghosts) == 4 and x < state.maze.cols and state.player.tile in state.power_pellets\n"
              "def score(state, outcome):\n    return outcome.pellets_eaten - outcome.steps\n")
        self.assertEqual(codes(S.check(ok, (), predictive=True), "errors"), set())
        # and each flagged use really fails at runtime (so the static error rejects nothing that could have run)
        from skillforge.skills.lang import SkillRuntimeError
        from tests.test_skill_language import value
        for expr in ("len(state.maze.rows)", "(1, 1) in state.maze.rows", "state.maze.cols[0]", "[r for r in state.maze.rows]"):
            with self.assertRaises(SkillRuntimeError, msg=expr):
                value(expr)


class LocatedRuntimeErrorTests(unittest.TestCase):
    def test_runtime_errors_name_the_failing_expression_and_keep_their_kind(self):
        from skillforge.discovery.scenarios import collect_scenarios
        from skillforge.skills.api import build_state
        s = collect_scenarios(101, 1)[0]
        st = build_state(s.raw, s.ticks, timers=s.timers)
        r = compile_skill("def skill(state):\n    return state.player.heading\n").run(st, 20000)
        self.assertEqual(r.error_kind, "name")
        self.assertIn("in `state.player.heading`", r.error)
        r = compile_skill("def f(x):\n    return x\ndef skill(state):\n    return f[0]\n").run(st, 20000)
        self.assertEqual(r.error_kind, "type")
        self.assertIn("in `f[0]`", r.error)
        r = compile_skill("def skill(state):\n    return min([p for p in state.power_pellets if p[0] < 0])\n").run(st, 20000)
        self.assertEqual(r.error_kind, "bad_argument")
        self.assertEqual(r.error.count(" in `"), 1)                                         # the innermost expression, once


class UndocumentedFieldTests(unittest.TestCase):
    def test_a_no_field_error_never_names_the_undocumented_outcome_fields(self):
        from skillforge.predictive.language import OutcomeRec
        from skillforge.skills.lang import Rec, SkillRuntimeError
        fields = {"pellets_eaten": 1, "end_safe_tiles": 7, "end_isolated_pellets": 2, "isolated_pellets_start": 1, "dangerous_near_power_pellet": False}
        r = OutcomeRec(fields)
        self.assertEqual(r.get("end_safe_tiles"), 7)                                         # still readable
        with self.assertRaises(SkillRuntimeError) as cm:
            r.get("pellet_distance_gain")
        self.assertEqual(cm.exception.kind, "name")
        self.assertIn("pellets_eaten", cm.exception.message)
        for hidden in fields:
            if hidden != "pellets_eaten":
                self.assertNotIn(hidden, cm.exception.message)
        with self.assertRaises(SkillRuntimeError) as cm:                                      # other records still list every field
            Rec({"a": 1, "end_safe_tiles": 2}).get("b")
        self.assertIn("end_safe_tiles", cm.exception.message)
        self.assertEqual(S.PLAIN_OUTCOME_HIDDEN, tuple(k for k in fields if k != "pellets_eaten"))


class WorkflowRepairTests(unittest.TestCase):
    """discovery.static_check = repair: a static error gets a targeted repair request inside the candidate budget, and every outcome is categorised."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self._tmp.cleanup()

    def run_search(self, programmer, **over):
        import tests.test_discovery as td
        from skillforge.discovery.cli import build_workflow
        from skillforge.discovery.llm import MockProvider
        from skillforge.skills.library import Library
        from tests.gameplay_controls import FLEE_OBJECTIVE
        from tests.test_search import fast_config
        seen = []

        class Counting(MockProvider):
            def complete(self, settings, messages, schema=None):
                seen.append((settings["role"], "\n".join(m["content"] for m in messages)))
                return super().complete(settings, messages, schema)
        cfg = fast_config(**dict({"discovery.search": "independent", "discovery.sampling_budget": len(programmer), "discovery.shortlist": 1,
                                  "discovery.max_objectives": 1, "discovery.critic_mode": "none", "discovery.static_check": "repair"}, **over))
        wf = build_workflow(cfg, Library(self._tmp.name), Counting(td.script(programmer=programmer)), evaluator=td.make_evaluator())
        return wf, wf.run(FLEE_OBJECTIVE), [p for role, p in seen if role == "programmer"]

    def test_a_static_error_is_repaired_within_the_budget(self):
        import tests.test_discovery as td
        from tests.gameplay_controls import FLEE_FIXTURE
        bad = FLEE_FIXTURE.replace("state.player.tile", "state.player.position", 1)
        self.assertNotEqual(bad, FLEE_FIXTURE)
        wf, summary, prompts = self.run_search([td.prog(bad), td.prog(FLEE_FIXTURE)])
        s = summary["objectives"][0]["search"]
        self.assertEqual((s["programmer_calls"], s["calls_used"], s["generated"]), (2, 2, 1))   # the repair counted inside the budget of 2
        self.assertIn("static check of its code", prompts[1])
        self.assertIn("player record has no field 'position'", prompts[1])
        self.assertNotIn("static check", prompts[0])
        cand = summary["objectives"][0]["candidates"][0]
        self.assertEqual((cand["repair_attempts"], cand["static_check"]["errors"]), (1, []))
        self.assertEqual(cand["static_check"]["version"], S.VERSION)
        run = json.load(open(os.path.join(wf.run_dir, "run.json"), encoding="utf-8"))
        self.assertEqual(run["generation_pipeline"]["static_check"], {"mode": "repair", "version": S.VERSION})
        reply0 = open(os.path.join(wf.run_dir, "candidates", "0_s1", "programmer_response0.txt"), encoding="utf-8").read()
        self.assertIn("state.player.position", reply0)                                         # the model's original reply is kept verbatim

    def test_a_repair_that_never_succeeds_is_a_static_failure_and_stops_at_the_budget(self):
        import tests.test_discovery as td
        from tests.gameplay_controls import FLEE_FIXTURE
        bad = FLEE_FIXTURE.replace("state.player.tile", "state.player.position", 1)
        wf, summary, prompts = self.run_search([td.prog(bad), td.prog(bad), td.prog(bad)], **{"discovery.sampling_budget": 2})
        res = summary["objectives"][0]
        self.assertEqual(len(prompts), 2)                                                      # no unbounded retry loop
        self.assertEqual((res["candidates"][0]["outcome"], res["candidates"][0]["failure_category"]), ("static_invalid", "static"))
        self.assertEqual(res["search"]["static_failed_samples"], 1)
        self.assertEqual(res["search"]["failure_categories"], {"static": 1})

    def test_report_mode_records_without_repairing(self):
        import tests.test_discovery as td
        from tests.gameplay_controls import FLEE_FIXTURE
        bad = FLEE_FIXTURE.replace("state.player.tile", "state.player.position", 1)
        wf, summary, prompts = self.run_search([td.prog(bad)], **{"discovery.static_check": "report"})
        cand = summary["objectives"][0]["candidates"][0]
        self.assertEqual(len(prompts), 1)
        self.assertEqual(cand["static_check"]["errors"][0]["code"], "unknown_field")
        self.assertEqual(cand["failure_category"], "runtime")                                 # it then failed where the static check said it would
        self.assertTrue(cand["screen"]["error_counts"])
        self.assertIn("in `state.player.position`", cand["screen"]["error_counts"][0]["error"])

    def test_off_is_the_default_and_keeps_config_hashes(self):
        from skillforge.discovery import config as dcfg
        self.assertEqual(dcfg.resolve({})["discovery"]["static_check"], "off")
        self.assertEqual(dcfg.config_hash(dcfg.resolve({})), dcfg.config_hash(dcfg.resolve({"discovery": {"static_check": "off"}})))
        with self.assertRaises(dcfg.DiscoveryConfigError):
            dcfg.resolve({"discovery": {"static_check": "fix"}})


if __name__ == "__main__":
    unittest.main()
