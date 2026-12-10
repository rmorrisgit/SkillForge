"""Regression tests for the refinement-loop, feedback, skill-API and selective-use changes that followed the comparative
audit of four Qwen2.5-Coder 7B discovery runs. Tests marked needs_native use the real game for scenarios and gameplay."""
import json
import os
import tempfile
import unittest

from skillforge.discovery import mock
from skillforge.discovery import selective as sel
from skillforge.discovery.cli import build_workflow
from skillforge.discovery.evaluator import OVERRIDE_NOTE, _death_contexts, death_summary, feedback_text, rank_key, summary_metrics
from skillforge.discovery.llm import MockProvider
from skillforge.discovery.schemas import parse_objective
from skillforge.discovery.workflow import generation_seed, retry_seed
from skillforge.skills.api import build_state
from skillforge.skills.lang import SkillValidationError
from skillforge.skills.library import Library
from skillforge.skills.maze import blocked_bytes, graph_for
from skillforge.skills.runtime import code_fingerprint, compile_skill, source_hash
from tests.helpers import fast_config, jload, needs_native, synthetic_raw

ACC = fast_config()["acceptance"]
FRIGHTENED = parse_objective(json.dumps({"name": "chase_edible", "situation": "frightened_present", "metric": "frightened_distance_gain",
                                         "description": "Move toward the nearest frightened ghost.", "weakness": "w",
                                         "min_effect": 0.3, "min_coverage": 0.3}), ACC)
CHASE = '''\
def skill(state):
    here = state.player.tile
    tiles = [g.tile for g in state.ghosts if g.frightened]
    found = nearest(state, here, tiles)
    if found is None or found[0] == here:
        return None
    return first_action(state, here, found[0])
'''
NONE_SKILL = "def skill(state):\n    return None\n"


def prog(source, name="cand"):
    return mock._programmer(name, "d", "a", source)


def shared():
    """The memoizing evaluator and scenario sets of tests.test_discovery (set up here too when this module runs alone)."""
    import tests.test_discovery as td
    if td.SHARED is None:
        td.setUpModule()
    return td


# ---------------------------------------------------------------- skill language: keywords ------------------------------

class KeywordValidationTests(unittest.TestCase):
    def ok(self, body):
        return compile_skill("def skill(state):\n    " + body + "\n")

    def bad(self, body):
        with self.assertRaises(SkillValidationError) as cm:
            self.ok(body)
        return " ".join(cm.exception.issues)

    def test_documented_keywords_are_accepted(self):
        for body in ("return first_action(state, (1, 1), (2, 1), avoid=((3, 3),))",
                     "return shortest_path(state, (1, 1), (2, 1), avoid=danger_tiles(state))",
                     "return distance_map(state, (1, 1), limit=3)",
                     "return danger_tiles(state, radius=3)",
                     "return is_danger_tile(state, (1, 1), radius=1)",
                     "return min([2, 1], key=lambda v: v, default=None)",
                     "return sorted([2, 1], key=lambda v: v)"):
            self.ok(body)

    def test_other_keywords_are_rejected_and_the_message_names_the_accepted_ones(self):
        msg = self.bad("return first_action(state, (1, 1), (2, 1), avoids=())")
        self.assertIn("avoids= not accepted by first_action(); accepted keywords: avoid=", msg)
        msg = self.bad("return distance_map(state, (1, 1), avoid=())")
        self.assertIn("accepted keywords: limit=", msg)
        self.assertIn("sorted()", self.bad("return sorted([1], default=1)"))
        self.assertIn("accepted keywords: none", self.bad("return nearest(state, (1, 1), targets=[(2, 2)])"))
        self.assertIn("this call", self.bad("return state.ghosts.get(name=1)"))

    def test_user_functions_take_no_keywords(self):
        with self.assertRaises(SkillValidationError) as cm:
            compile_skill("def helper(a):\n    return a\n\ndef skill(state):\n    return helper(a=1)\n")
        self.assertIn("helper()", " ".join(cm.exception.issues))

    def test_keyword_and_positional_forms_behave_identically(self):
        state = build_state(synthetic_raw(player=(5, 5), ghosts=[((8, 5), 1), ((12, 12), 3)]))
        kw = self.ok("return first_action(state, state.player.tile, (12, 12), avoid=danger_tiles(state))").run(state)
        pos = self.ok("return first_action(state, state.player.tile, (12, 12), danger_tiles(state))").run(state)
        self.assertEqual((kw.action, kw.error_kind), (pos.action, pos.error_kind))
        self.assertIsNotNone(kw.action)


# ---------------------------------------------------------------- skill API: danger helpers -----------------------------

class DangerHelperTests(unittest.TestCase):
    def run_body(self, body, ghosts):
        state = build_state(synthetic_raw(player=(5, 5), ghosts=ghosts))
        return compile_skill("def skill(state):\n    return " + body + "\n").run(state)

    def value(self, body, ghosts):
        """Raw return value of a helper expression (CompiledSkill.run only accepts action ids)."""
        from skillforge.skills import lang
        from skillforge.skills.helpers import BUILTINS, KNOWN_NAMES
        state = build_state(synthetic_raw(player=(5, 5), ghosts=ghosts))
        prog_ = lang.compile_program("def skill(state):\n    return " + body + "\n", BUILTINS, KNOWN_NAMES)
        return lang.run_program(prog_, BUILTINS, "skill", (state,))[0]

    def test_danger_tiles_follow_the_controller_rule(self):
        ghosts = [((8, 5), 1), ((12, 12), 3)]                # one chasing ghost, one frightened (not dangerous)
        tiles = self.value("danger_tiles(state)", ghosts)
        expected = {(x, y) for x in range(28) for y in range(31) if abs(x - 8) + abs(y - 5) <= 2 and 0 < x < 27 and 0 < y < 30 and not (x == 10 and 10 <= y < 20)}
        self.assertEqual(set(tiles), expected)
        self.assertEqual(list(tiles), sorted(tiles, key=lambda t: (t[1], t[0])))
        self.assertNotIn((12, 12), tiles)
        self.assertEqual(len(self.value("danger_tiles(state, 0)", ghosts)), 1)
        self.assertTrue(self.value("is_danger_tile(state, (7, 4))", ghosts))
        self.assertFalse(self.value("is_danger_tile(state, (5, 5))", ghosts))
        self.assertTrue(self.value("is_danger_tile(state, (5, 5), radius=3)", ghosts))

    def test_danger_distance(self):
        self.assertEqual(self.value("danger_distance(state, state.player.tile)", [((8, 5), 1)]), 3)
        self.assertIsNone(self.value("danger_distance(state, state.player.tile)", [((8, 5), 3)]))
        self.assertEqual(self.value("danger_tiles(state)", [((8, 5), 3)]), ())

    def test_bad_arguments_are_diagnosed(self):
        r = self.run_body("danger_tiles(state, 99)", [((8, 5), 1)])
        self.assertEqual(r.error_kind, "bad_argument")
        self.assertIn("danger_tiles(): argument 'radius' expected an int 0..10, got int 99", r.error)
        r = self.run_body("danger_distance(state, state.ghosts[0])", [((8, 5), 1)])
        self.assertIn("danger_distance(): argument 'tile'", r.error)

    def test_documented(self):
        from skillforge.skills.api import api_doc
        doc = api_doc()
        for name in ("danger_tiles(state, radius=2)", "is_danger_tile(state, tile, radius=2)", "danger_distance(state, tile)",
                     "How a skill is used", "avoid=danger_tiles(state)"):
            self.assertIn(name, doc)


# ---------------------------------------------------------------- fingerprints and seeds --------------------------------

class FingerprintAndSeedTests(unittest.TestCase):
    def test_formatting_comments_and_docstrings_do_not_change_the_fingerprint(self):
        a = "def skill(state):\n    return None\n"
        variants = ["def skill(state):\r\n    return None   \r\n\r\n",
                    "def skill(state):\n    # nothing to do\n    return None\n",
                    'def skill(state):\n    """Not applicable."""\n    return None\n',
                    '"""module doc"""\ndef skill( state ):\n    return (None)\n']
        for v in variants:
            self.assertEqual(code_fingerprint(v), code_fingerprint(a), v)
        self.assertNotEqual(code_fingerprint(a), code_fingerprint("def skill(state):\n    return 1\n"))
        self.assertTrue(code_fingerprint("def skill(:").startswith("text:"))

    def test_generation_seed_schedule(self):
        self.assertEqual(generation_seed(1), 1)
        self.assertEqual([retry_seed(1, k) for k in range(3)], [generation_seed(1, attempt=k) for k in range(3)])
        coords = [(r, p, d, a) for r in range(3) for p in range(2) for d in range(2) for a in range(3)]
        seeds = [generation_seed(1, *c) for c in coords]
        self.assertEqual(len(set(seeds)), len(seeds))                                # every call gets its own seed
        self.assertEqual(seeds, [generation_seed(1, *c) for c in coords])           # and the schedule is reproducible
        self.assertNotEqual(generation_seed(1, revision=1), generation_seed(1))


# ---------------------------------------------------------------- feedback accuracy (synthetic report) ------------------

def _req(name, passed, value, threshold, op=">=", detail=""):
    return {"name": name, "passed": passed, "value": value, "threshold": threshold, "op": op, "detail": detail}


def synthetic_report(heldout=False):
    reqs = [_req("structural_validation", True, 0, "no issues", None), _req("dev:coverage", True, 1.0, 0.3),
            _req("dev:objective_effect", True, 1.0, 0.5), _req("dev_game:survival", False, 0.476, 0.9),
            _req("dev_game:death_rate", False, 2.253, 1.386, "<=")]
    if heldout:
        reqs.append(_req("heldout:coverage", False, 0.123456, 0.3))
    deaths = [{"episode": 2, "noop_start": 5, "step": 300, "level": 1, "score": 900, "lives_before": 3, "pellets_left": 120,
               "skill_acted_at_death_step": True, "skill_steps_in_window": 6, "window": 8, "action": 3, "controller_action": 1,
               "action_differs": True, "danger_distance": 1, "min_danger_distance_in_window": 1,
               "ghost_modes": ["chase", "frightened", "house", "house"], "frightened_ghosts": 1, "dangerous_within_2_manhattan": 1}]
    gs = {"episodes": 8, "steps_mean": 1331.0, "deaths_per_1000_steps": 2.25, "score_mean": 6974.0, "pellets_mean": 321.0, "completion_rate": 0.62,
          "game_over_rate": 1.0, "skill_usage": 0.208, "usage_episode_fraction": 1.0}
    gb = dict(gs, steps_mean=2794.0, deaths_per_1000_steps=1.03, score_mean=10132.0, pellets_mean=852.0, completion_rate=0.88, game_over_rate=0.88, skill_usage=0.0)
    sel_summary = {"situation_states": 30, "not_available": 2, "same_as_controller": 3, "branched": 25, "benefit_states": 9, "harm_states": 11,
                   "neutral_states": 5, "progress_description": "frightened ghosts eaten", "by_frightened": {},
                   "by_danger": {"dangerous ghost within 3 steps": {"states": 10, "benefit_rate": 0.1, "harm_rate": 0.7, "skill_death_rate": 0.6, "controller_death_rate": 0.1}},
                   "overall": {"skill_death_rate": 0.3, "controller_death_rate": 0.1, "mean_score_delta": 120.0, "mean_progress_delta": 0.4}}
    report = {"status": "rejected", "last_stage": "dev_gameplay", "accepted": False, "requirements": reqs,
              "failed_requirements": [r["name"] for r in reqs if not r["passed"]],
              "stages": {"structural": {"passed": True},
                         "dev": {"states": 400, "situation_states": 86, "usable_in_situation": 86, "mean_effect": 1.0, "mean_effect_random_legal": -0.01,
                                 "mean_effect_baseline": 0.02, "errors": 0, "masked_actions": 0, "error_counts": [], "examples": [], "coverage": 1.0},
                         "dev_gameplay": {"with_skill": gs, "baseline": gb, "deaths": {"with_skill": deaths, "baseline": []},
                                          "death_summary": {"with_skill": death_summary(deaths, 8, 10648), "baseline": death_summary([], 8, 22352)},
                                          "action_safety": {"skill": {"onto_danger": 50, "actions": 2000}, "controller": {"onto_danger": 3, "actions": 8000}}}},
              "diagnostics": {"selective_dev": {"summary": sel_summary, "protocol": {"horizon": 40}, "examples": []},
                              "selective_heldout": {"summary": dict(sel_summary, benefit_states=777), "protocol": {"horizon": 40}, "examples": []}}}
    return report


class FeedbackAccuracyTests(unittest.TestCase):
    def test_pass_fail_values_thresholds_and_stage_summary(self):
        text = feedback_text(synthetic_report())
        self.assertIn("PASS dev:coverage: measured 1.000; required >= 0.300", text)
        self.assertIn("PASS dev:objective_effect: measured 1.000; required >= 0.500", text)
        self.assertIn("FAIL dev_game:survival: measured 0.476; required >= 0.900", text)
        self.assertIn("FAIL dev_game:death_rate: measured 2.253; required <= 1.386", text)
        self.assertIn("development behaviour PASSED (2/2 requirements met)", text)
        self.assertIn("development gameplay FAILED (0/2 requirements met)", text)
        self.assertIn("held-out behaviour NOT RUN", text)
        self.assertIn(OVERRIDE_NOTE, text)

    def test_deaths_and_safety_are_reported(self):
        text = feedback_text(synthetic_report())
        self.assertIn("Deaths with the skill: 1 in 8 episodes", text)
        self.assertIn("The skill chose the action at the death step in 1 of 1 deaths", text)
        self.assertIn("50 of 2000 (2.5%)", text)
        self.assertIn("Death example (development episode 2, step 300, level 1", text)
        self.assertIn("ghost modes chase, frightened, house, house", text)

    def test_selective_dev_shown_heldout_hidden(self):
        text = feedback_text(synthetic_report(heldout=True))
        self.assertIn("Selective-use diagnostic (development states; informational, not an acceptance requirement)", text)
        self.assertIn("Benefit in 9, harm in 11", text)
        self.assertIn("dangerous ghost within 3 steps: 10 states, benefit 10%, harm 70%", text)
        self.assertNotIn("777", text)                                                   # held-out selective numbers never appear
        self.assertNotIn("0.123", text)                                                 # held-out requirement value withheld
        self.assertIn("Failed held-out requirements (values are withheld): heldout:coverage", text)

    def test_summary_and_ranking_use_visible_information_only(self):
        r = synthetic_report(heldout=True)
        m = summary_metrics(r)
        self.assertEqual((m["requirements_met"], m["requirements_checked"], m["selective_benefit_states"]), (3, 5, 9))
        earlier = dict(r, last_stage="dev", requirements=r["requirements"][:2])
        self.assertGreater(rank_key(r), rank_key(earlier))


class DeathContextTests(unittest.TestCase):
    def test_deaths_are_located_with_their_window(self):
        graph = graph_for(blocked_bytes(synthetic_raw()["tiles"]))
        ghosts = ((8 * 8 + 4, 8 * 8 + 4, 2, 1, 0),) + ((20 * 8 + 4, 28 * 8 + 4, 2, 5, 0),) * 3
        def row(lives, flag, action):
            return (lives, 0, 100, (5 * 8 + 4, 8 * 8 + 4, 2), ghosts, flag, action, 1, 50)
        seg = [row(3, 0, 1), row(3, 1, 3), row(3, 1, 3), row(2, 0, 1), row(2, 0, 1), row(2, 1, 4)]
        out = _death_contexts(graph, seg, 0, {"terminated": True, "noop_start": 4}, window=3)
        self.assertEqual([d["step"] for d in out], [2, 5])                              # a lives drop, then the game-over step
        self.assertTrue(out[0]["skill_acted_at_death_step"])
        self.assertEqual((out[0]["skill_steps_in_window"], out[0]["action"], out[0]["controller_action"]), (2, 3, 1))
        self.assertEqual(out[0]["danger_distance"], 3)
        self.assertEqual(out[0]["ghost_modes"][0], "chase")


class SelectiveClassificationTests(unittest.TestCase):
    def branch(self, died=False, score=0, ghosts=0, min_danger=5):
        return {"died": died, "score": score, "ghosts_eaten": ghosts, "pills_eaten": 0, "pellets_eaten": 0, "min_danger": min_danger}

    def test_classify(self):
        b = self.branch
        self.assertEqual(sel.classify(b(died=True), b(), "ghosts_eaten"), "harm")
        self.assertEqual(sel.classify(b(), b(died=True), "ghosts_eaten"), "benefit")
        self.assertEqual(sel.classify(b(score=200, ghosts=1), b(score=0), "ghosts_eaten"), "benefit")
        self.assertEqual(sel.classify(b(score=-10), b(), "ghosts_eaten"), "harm")
        self.assertEqual(sel.classify(b(score=50, ghosts=0), b(score=0, ghosts=1), "ghosts_eaten"), "neutral")
        self.assertEqual(sel.classify(b(min_danger=None), b(min_danger=3), "min_danger"), "benefit")

    def test_noise_bands(self):
        b = self.branch
        pel = lambda **k: dict(b(**{x: v for x, v in k.items() if x != "pellets"}), pellets_eaten=k.get("pellets", 0))
        self.assertEqual(sel.classify(b(score=-10), b(), "ghosts_eaten", score_band=50), "neutral")     # one dot is noise
        self.assertEqual(sel.classify(b(score=-100), b(), "ghosts_eaten", score_band=50), "harm")
        self.assertEqual(sel.classify(pel(score=-20, pellets=-2), pel(), "pellets_eaten", 50, 3), "neutral")
        self.assertEqual(sel.classify(pel(score=-60, pellets=-6), pel(), "pellets_eaten", 50, 3), "harm")
        self.assertEqual(sel.classify(b(died=True, score=500), b(), "ghosts_eaten", 50, 3), "harm")      # a death is never noise


# ---------------------------------------------------------------- real game: selective diagnostic -----------------------

@needs_native
class SelectiveUseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ev = shared().make_evaluator()
        cls.report = cls.ev.evaluate(CHASE, FRIGHTENED, 1, "sel")

    def test_runs_on_identical_replayed_states_and_is_reproducible(self):
        d = self.report["diagnostics"]["selective_dev"]
        s = d["summary"]
        self.assertGreater(s["branched"], 0)
        self.assertEqual(s["replay_mismatches"], 0)                                     # replay reproduces every sampled state
        self.assertEqual(s["benefit_states"] + s["harm_states"] + s["neutral_states"], s["branched"])
        DEV, HELD = shared().DEV, shared().HELD
        from skillforge.discovery.evaluator import SkillEvaluator
        fresh = SkillEvaluator(fast_config(), DEV, HELD)
        try:
            again = fresh._selective(compile_skill(CHASE), FRIGHTENED.to_dict(), "dev")
        finally:
            fresh.close()
        self.assertEqual(again["summary"], s)

    def test_pools_are_disjoint_and_heldout_stays_out_of_feedback(self):
        from skillforge.discovery.scenarios import state_key
        dev_keys = {state_key(p.raw) for p in self.ev.selective_points("dev")}
        held_keys = {state_key(p.raw) for p in self.ev.selective_points("heldout")}
        behaviour_held = {state_key(s.raw) for s in self.ev.heldout()}
        behaviour_dev = {state_key(s.raw) for s in self.ev.dev()}
        self.assertFalse(dev_keys & held_keys)
        self.assertFalse(dev_keys & behaviour_held)                                      # agents never see a held-out state
        self.assertFalse(held_keys & behaviour_dev)
        self.assertIn("selective_heldout", self.report["diagnostics"])
        text = self.report["feedback"]
        self.assertIn("Selective-use diagnostic (development states", text)
        held = self.report["diagnostics"]["selective_heldout"]
        self.assertEqual(held["examples"], [])                                          # no held-out examples are even kept
        self.assertNotIn("held-out pool", text)

    def test_diagnostic_never_changes_the_verdict(self):
        cfg = fast_config(**{"evaluation.selective.enabled": False})
        DEV, HELD = shared().DEV, shared().HELD
        from skillforge.discovery.evaluator import SkillEvaluator
        off = SkillEvaluator(cfg, DEV, HELD).evaluate(CHASE, FRIGHTENED, 1, "off")
        self.assertEqual((off["accepted"], off["failed_requirements"]), (self.report["accepted"], self.report["failed_requirements"]))
        self.assertEqual(off["diagnostics"], {})

    def test_gameplay_records_death_context(self):
        game = self.report["stages"]["dev_gameplay"]
        ds = game["death_summary"]["with_skill"]
        self.assertEqual(ds["deaths"], len(game["deaths"]["with_skill"]))
        self.assertEqual(ds["deaths"], sum(e["deaths"] for e in game["per_episode"]["with_skill"]))
        self.assertGreater(game["action_safety"]["skill"]["actions"], 0)
        for d in game["deaths"]["with_skill"]:
            self.assertEqual(set(d) >= {"skill_acted_at_death_step", "action", "controller_action", "danger_distance", "ghost_modes", "level"}, True)

    def test_controller_never_steps_onto_its_own_danger_tiles(self):
        game = self.report["stages"]["dev_gameplay"]
        c = game["action_safety"]["controller"]
        self.assertLess(c["onto_danger"] / c["actions"], 0.02)                          # the helper reproduces the controller's rule


# ---------------------------------------------------------------- workflow --------------------------------------------

@needs_native
class RefinementLoopTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self._tmp.cleanup()

    def run_wf(self, programmer, critic=None, **over):
        make_evaluator = shared().make_evaluator
        seen, evaluated = [], []

        class Counting(MockProvider):
            def complete(self, settings, messages, schema=None):
                seen.append((settings["role"], settings["seed"], "\n".join(m["content"] for m in messages)))
                return super().complete(settings, messages, schema)

        ev = make_evaluator()
        orig = ev.evaluate

        def counting_evaluate(*a, **k):
            evaluated.append(a[0])
            return orig(*a, **k)
        ev.evaluate = counting_evaluate
        scripted = {k: list(v) for k, v in mock.SCRIPT.items()}
        scripted["programmer"] = programmer
        if critic:
            scripted["critic"] = critic
        cfg = fast_config(**dict({"discovery.max_revisions": 1}, **over))
        wf = build_workflow(cfg, Library(self._tmp.name), Counting(scripted), evaluator=ev)
        try:
            summary = wf.run()
        finally:
            ev.evaluate = orig
        return wf, summary, seen, evaluated

    def test_duplicates_are_detected_not_reevaluated_and_announced(self):
        formatted = mock.V2_WRONG_DIRECTION.replace("    here = state.player.tile\n", "    # same code, other formatting\n    here = state.player.tile\n\n")
        wf, summary, seen, evaluated = self.run_wf([prog(mock.V2_WRONG_DIRECTION), prog(formatted), prog(NONE_SKILL)])
        outcomes = [(c["version"], c["revision"], c["outcome"]) for c in summary["objectives"][0]["candidates"]]
        self.assertEqual(outcomes, [(1, 0, "rejected"), (2, 1, "duplicate"), (3, 1, "rejected")])
        self.assertEqual(len(evaluated), 2)                                              # the duplicate was not evaluated
        programmer = [p for r, _, p in seen if r == "programmer"]
        self.assertIn("Your code is identical (ignoring formatting, comments and docstrings) to version v1", programmer[2])
        self.assertNotIn("Your code is identical", programmer[1])
        self.assertEqual(summary["metrics"]["duplicate_proposals"], 1)

    def test_revisions_use_their_own_recorded_seeds(self):
        wf, summary, seen, _ = self.run_wf([prog(mock.V2_WRONG_DIRECTION), prog(NONE_SKILL), prog(mock.V1_FORBIDDEN_IMPORT), prog(mock.V3_IGNORES_GHOSTS)],
                                           **{"discovery.proposals_per_revision": 2})
        prog_seeds = [s for r, s, _ in seen if r == "programmer"]
        self.assertEqual(prog_seeds, [generation_seed(1, 0, 0), generation_seed(1, 0, 1), generation_seed(1, 1, 0), generation_seed(1, 1, 1)])
        self.assertEqual(prog_seeds[0], 1)                                               # the first call keeps the configured seed
        critic_seeds = [s for r, s, _ in seen if r == "critic"]
        self.assertEqual(critic_seeds, [generation_seed(1, 0)])                          # one review per round, last round excluded
        calls = jload(os.path.join(wf.run_dir, "llm_calls.json"))
        self.assertEqual([c["seed"] for c in calls if c["role"] == "programmer"], prog_seeds)
        run = jload(os.path.join(wf.run_dir, "run.json"))
        self.assertEqual(run["seed_schedule"]["programmer_first_call_per_round"], [generation_seed(1, revision=r) for r in range(2)])
        self.assertEqual(run["budgets"]["proposals_per_revision"], 2)
        cands = summary["objectives"][0]["candidates"]
        self.assertEqual([(c["revision"], c["proposal"]) for c in cands], [(0, 0), (0, 1), (1, 0), (1, 1)])

    def test_best_candidate_is_preserved_when_a_revision_regresses(self):
        wf, summary, seen, _ = self.run_wf([prog(mock.V3_IGNORES_GHOSTS), prog(mock.V2_WRONG_DIRECTION), prog(NONE_SKILL)],
                                           **{"discovery.max_revisions": 2})
        self.assertEqual(summary["objectives"][0]["best_candidate"], "0_v1")              # reached gameplay; later ones did not
        programmer = [p for r, _, p in seen if r == "programmer"]
        self.assertIn("Best version so far (v1, reached dev_gameplay)", programmer[2])
        self.assertIn("did not improve on the best version v1", programmer[2])
        self.assertIn("first_action(state, here, found[0])", programmer[2])              # v1's code is what to revise
        self.assertIn("- v1 (revision 0) BEST: reached stage dev_gameplay", programmer[2])
        self.assertIn("- v2 (revision 1): reached stage dev", programmer[2])
        critic = [p for r, _, p in seen if r == "critic"]
        self.assertIn("Evaluated versions so far", critic[1])
        self.assertTrue(jload(os.path.join(wf.run_dir, "candidates", "0_v1", "candidate.json"))["best_of_objective"])
        self.assertEqual(wf.lib.attempts()[-1]["best_metrics"]["version"], 1)

    def test_overall_programmer_budget_is_a_hard_limit(self):
        wf, summary, seen, _ = self.run_wf(["I would rather chat."] + [prog(NONE_SKILL)],
                                           **{"discovery.max_revisions": 3, "discovery.max_programmer_calls": 2, "discovery.format_retries": 2})
        self.assertEqual(sum(r == "programmer" for r, _, _ in seen), 2)
        self.assertIn("budget (2) spent", summary["objectives"][0]["reason"])

    def test_the_evaluator_stays_authoritative(self):
        fine = [mock._critique("acceptable", "ship it", [], [])]
        wf, summary, _, _ = self.run_wf([prog(mock.V3_IGNORES_GHOSTS), prog(NONE_SKILL)], critic=fine)
        self.assertNotEqual(summary["status"], "accepted")
        self.assertEqual(wf.lib.skills(), [])


if __name__ == "__main__":
    unittest.main()
