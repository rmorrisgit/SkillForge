"""Evaluator and the bounded discovery workflow, driven by the mock provider (no Ollama, no model). Uses the native
core for scenario collection and the gameplay stages."""
import contextlib
import importlib.util
import io
import json
import os
import tempfile
import unittest

import numpy as np

from skillforge.discovery import mock
from skillforge.discovery.cli import build_workflow, main as cli_main
from skillforge.discovery.evaluator import SkillEvaluator, gameplay_requirements
from skillforge.discovery.llm import LLMUnavailable, MockProvider, OllamaProvider, origin_for
from skillforge.discovery.scenarios import collect_scenarios, state_key
from skillforge.discovery.schemas import parse_objective
from skillforge.discovery.workflow import DiscoveryWorkflow
from skillforge.skills import fixtures
from skillforge.skills.library import Library, RegistrationError
from tests.gameplay_controls import FLEE_FIXTURE, FLEE_OBJECTIVE
from tests.helpers import fast_config, jload, needs_native
from tests.test_infrastructure import fake_report

DEV = HELD = SHARED = None
FLOORS = {"min_effect_floor": 0.3, "min_coverage_floor": 0.1}
OBJECTIVE = parse_objective(json.dumps(mock.OBJECTIVE), FLOORS)
GOOD, WRONG, IGNORES_GHOSTS = mock.V4_AVOIDS_GHOSTS, mock.V2_WRONG_DIRECTION, mock.V3_IGNORES_GHOSTS


def setUpModule():
    global DEV, HELD, SHARED
    if not os.path.exists(__import__("pacman_gym.build", fromlist=["LIB"]).LIB):
        return
    SHARED = SkillEvaluator(fast_config())                      # one evaluator: evaluations are memoized across tests
    DEV, HELD = SHARED.dev(), SHARED.heldout()


def make_evaluator(**over):
    if SHARED is None:                   # imported by another test module whose run did not include this module's setUpModule
        setUpModule()
    return SkillEvaluator(fast_config(**over), DEV, HELD) if over else SHARED


def script(**roles):
    base = {k: list(v) for k, v in mock.SCRIPT.items()}
    base.update(roles)
    return base


def prog(source, name="cand"):
    return mock._programmer(name, "d", "a", source)


def run_workflow(tmp, scripted, cfg=None, evaluator=None, fixed=None, library=None, backend="direct"):
    cfg = cfg or fast_config()
    cfg["discovery"]["backend"] = backend
    lib = library or Library(tmp)
    provider = scripted if isinstance(scripted, MockProvider) else MockProvider(scripted)
    wf = build_workflow(cfg, lib, provider, evaluator=evaluator or make_evaluator())
    return wf, wf.run(fixed), lib, provider


def rows(n=8, steps=2000, deaths=2, score=9000, pellets=800, levels=1, game_over=True, skill_steps=0, starts=None):
    return [{"noop_start": (starts or list(range(n)))[i], "steps": steps, "deaths": deaths, "score": score, "pellets": pellets,
             "levels": levels, "game_over": game_over, "truncated": not game_over, "stationary_pct": 0.0,
             "skill_steps": skill_steps, "masked_steps": 0} for i in range(n)]


class GameplayRequirementTests(unittest.TestCase):
    """The pure acceptance rule for gameplay, independent of any environment or model."""
    ACC = fast_config()["acceptance"]

    def failed(self, base, cand):
        return [r["name"].split(":")[1] for r in gameplay_requirements("g", base, cand, self.ACC) if not r["passed"]]

    def test_equivalent_controller_that_acts_passes(self):
        self.assertEqual(self.failed(rows(), rows(skill_steps=400)), [])

    def test_rare_activation_fails_even_if_everything_else_is_equal(self):
        self.assertEqual(self.failed(rows(), rows(skill_steps=2)), ["skill_usage"])               # acts on 0.1% of steps
        sparse = rows(skill_steps=0)
        sparse[0]["skill_steps"] = 1000                                                          # concentrated in one episode
        self.assertEqual(self.failed(rows(), sparse), ["skill_usage"])

    def test_dying_sooner_is_caught_although_deaths_per_episode_are_capped(self):
        # three deaths either way (the cap), but the candidate gets there in 900 steps instead of 2800
        self.assertEqual(self.failed(rows(steps=2800, deaths=3), rows(steps=900, deaths=3, skill_steps=200)),
                         ["survival", "death_rate"])

    def test_surviving_without_progress_fails(self):
        base, cand = rows(steps=2000, pellets=800, score=9000), rows(steps=5000, pellets=200, score=1500, deaths=0, game_over=False, levels=0, skill_steps=2500)
        f = self.failed(base, cand)
        self.assertTrue({"pellets", "score", "level_completion"} <= set(f), f)
        self.assertNotIn("survival", f)                                                          # it survived; it still fails on progress

    def test_game_over_versus_time_limit_is_distinguished(self):
        base = rows(steps=5000, deaths=1, game_over=False)
        self.assertIn("game_over_rate", self.failed(base, rows(steps=5000, deaths=1, game_over=True, skill_steps=500)))

    def test_unmatched_or_too_few_episodes_fail(self):
        self.assertIn("matched_scenarios", self.failed(rows(), rows(starts=list(range(1, 9)), skill_steps=400)))
        self.assertIn("matched_scenarios", self.failed(rows(4), rows(4, skill_steps=400)))

    def test_no_division_by_zero(self):
        zero = rows(steps=1, deaths=0, score=0, pellets=0, levels=0)
        self.assertIsInstance(gameplay_requirements("g", zero, rows(steps=1, deaths=0, score=0, pellets=0, levels=0, skill_steps=1), self.ACC), list)


class FeedbackIsolationTests(unittest.TestCase):
    def test_held_out_values_are_withheld_from_feedback(self):
        rep = {"status": "rejected", "last_stage": "heldout", "stages": {"heldout": {}},
               "requirements": [{"name": "dev:coverage", "passed": True, "value": 0.9, "threshold": 0.3},
                                {"name": "heldout:objective_effect", "passed": False, "value": 0.123456, "threshold": 0.987654},
                                {"name": "heldout_game:survival", "passed": False, "value": 0.246802, "threshold": 0.9}]}
        text = SkillEvaluator._feedback(rep)
        self.assertIn("heldout:objective_effect", text)
        for secret in ("0.123456", "0.987654", "0.246802"):
            self.assertNotIn(secret, text)

    def test_dev_failures_keep_their_numbers(self):
        rep = {"status": "rejected", "last_stage": "dev", "stages": {},
               "requirements": [{"name": "dev:objective_effect", "passed": False, "value": 0.111, "threshold": 0.5}]}
        self.assertIn("0.111", SkillEvaluator._feedback(rep))


class ObjectiveCompatibilityTests(unittest.TestCase):
    def test_meaningless_combinations_are_rejected(self):
        from skillforge.discovery.schemas import COMPATIBLE, SchemaError
        for metric, situations in COMPATIBLE.items():
            for sit in ("any", "danger_near", "frightened_present", "power_pellet_present"):
                text = json.dumps(dict(mock.OBJECTIVE, metric=metric, situation=sit))
                if sit in situations:
                    parse_objective(text, FLOORS)
                else:
                    with self.assertRaises(SchemaError, msg=f"{sit}/{metric}"):
                        parse_objective(text, FLOORS)


@needs_native
class ScenarioIsolationTests(unittest.TestCase):
    def test_collection_is_reproducible(self):
        a, b = collect_scenarios(5, 30, 3, 30), collect_scenarios(5, 30, 3, 30)
        self.assertEqual(len(a), 30)
        for x, y in zip(a, b):
            self.assertEqual((state_key(x.raw), x.ticks, x.baseline_action), (state_key(y.raw), y.ticks, y.baseline_action))

    def test_development_and_held_out_sets_share_no_state_and_have_no_repeats(self):
        dev, held = {state_key(s.raw) for s in DEV}, {state_key(s.raw) for s in HELD}
        self.assertEqual((len(dev), len(held)), (len(DEV), len(HELD)))                         # no repeats inside a set
        self.assertEqual(dev & held, set())                                                    # none shared between sets
        # also no shared position of Pac-Man and the ghosts with the same maze: (tiles, pacman, ghosts) alone
        pos = lambda S: {s.raw["pacman"].tobytes() + s.raw["ghosts"].tobytes() + s.raw["tiles"].tobytes() for s in S}
        self.assertEqual(pos(DEV) & pos(HELD), set())

    def test_exclusion_is_honoured_by_collection(self):
        first = collect_scenarios(7, 40, 3, 30)
        again = collect_scenarios(7, 40, 3, 30, exclude={state_key(s.raw) for s in first})
        self.assertEqual({state_key(s.raw) for s in first} & {state_key(s.raw) for s in again}, set())

    def test_scenario_sets_have_enough_applicable_states_for_the_mock_objective(self):
        report = make_evaluator().baseline_report()
        self.assertGreaterEqual(report["situation_counts"]["danger_near"], 20)
        self.assertTrue(report["baseline_effects"])
        from skillforge.discovery.schemas import COMPATIBLE
        self.assertTrue(all(r["situation"] in COMPATIBLE[r["metric"]] for r in report["baseline_effects"]))


@needs_native
class EvaluatorTests(unittest.TestCase):
    def test_valid_skill_passes_every_stage_and_report_is_structured(self):
        r = make_evaluator().evaluate(GOOD, OBJECTIVE, version=4, candidate_id="c4")
        self.assertTrue(r["accepted"], r["feedback"])
        for key in ("candidate_id", "version", "source_sha256", "objective", "config", "scenarios", "stages", "requirements",
                    "failed_requirements", "failure_examples", "status", "evaluator_version", "evidence"):
            self.assertIn(key, r)
        self.assertEqual((r["status"], r["failed_requirements"], r["last_stage"]), ("accepted", [], "heldout_gameplay"))
        self.assertEqual({"structural", "dev", "dev_gameplay", "heldout", "heldout_gameplay"}, set(r["stages"]))
        ev = r["evidence"]
        self.assertGreaterEqual(ev["dev"]["measured_states"], 15)
        self.assertGreaterEqual(ev["heldout"]["applicable_in_situation"], ev["heldout"]["measured_states"])
        self.assertTrue(all(g["episodes"] >= 8 for g in (r["stages"]["dev_gameplay"]["baseline"], r["stages"]["heldout_gameplay"]["with_skill"])))
        json.dumps(r, default=str)

    def test_bad_candidates_are_never_accepted(self):
        ev = make_evaluator()
        cases = {
            "forbidden import": "import os\ndef skill(state):\n    return None\n",
            "syntax error": "def skill(state:\n",
            "unsafe attribute": "def skill(state):\n    return ().__class__\n",
            "infinite loop": "def skill(state):\n    while True:\n        pass\n",
            "bad return type": "def skill(state):\n    return 'up'\n",
            "out of range action": "def skill(state):\n    return 7\n",
            "never applicable": fixtures.NEVER_APPLICABLE,
            "ineffective (farthest pellet)": WRONG,
            "constant action": fixtures.ALWAYS_UP,
            "crashes sometimes": "def skill(state):\n    return state.ghosts[state.player.tile[0]].tile[0]\n",
        }
        for label, src in cases.items():
            r = ev.evaluate(src, OBJECTIVE)
            self.assertFalse(r["accepted"], label)
            self.assertTrue(r["failed_requirements"], label)

    def test_harmful_flee_fixture_is_rejected_by_gameplay_requirements(self):
        obj = parse_objective(json.dumps(FLEE_OBJECTIVE), FLOORS)
        r = make_evaluator().evaluate(FLEE_FIXTURE, obj)
        self.assertFalse(r["accepted"])
        self.assertEqual(r["last_stage"], "dev_gameplay")                                       # passed the one-step behaviour stage
        self.assertTrue(all(q["passed"] for q in r["requirements"] if q["name"].startswith("dev:")))
        self.assertTrue({"dev_game:survival", "dev_game:death_rate", "dev_game:score", "dev_game:pellets"} <= set(r["failed_requirements"]))
        self.assertEqual(r["stages"]["heldout"], {"skipped": "development gameplay requirements failed"})
        g = r["stages"]["dev_gameplay"]
        self.assertLess(g["with_skill"]["steps_mean"], 0.6 * g["baseline"]["steps_mean"])
        # the same starts for both controllers
        self.assertEqual([e["noop_start"] for e in g["per_episode"]["baseline"]], [e["noop_start"] for e in g["per_episode"]["with_skill"]])
        # the original rule (extra deaths per episode <= 0.5 and first-level pellet fraction drop <= 0.1) accepted this skill
        b, s = g["per_episode"]["baseline"], g["per_episode"]["with_skill"]
        mean = lambda xs: sum(xs) / len(xs)
        extra_deaths = mean([e["deaths"] for e in s]) - mean([e["deaths"] for e in b])
        frac = lambda eps: mean([min(e["pellets"], 244) / 244 for e in eps])
        self.assertLessEqual(extra_deaths, 0.5)
        self.assertLessEqual(frac(b) - frac(s), 0.1)

    def test_ghost_ignoring_skill_passes_behaviour_but_not_gameplay(self):
        r = make_evaluator().evaluate(IGNORES_GHOSTS, OBJECTIVE)
        self.assertFalse(r["accepted"])
        self.assertEqual(r["last_stage"], "dev_gameplay")
        self.assertIn("dev_game:survival", r["failed_requirements"])

    def test_acceptance_is_not_indiscriminate(self):
        """A skill that follows the baseline's own idea and keeps clear of ghosts passes all five stages."""
        self.assertTrue(make_evaluator().evaluate(GOOD, OBJECTIVE)["accepted"])

    def test_acceptance_needs_the_gameplay_stages(self):
        gp = dict(fast_config()["evaluation"]["gameplay"], enabled=False)
        r = make_evaluator(**{"evaluation.gameplay": gp}).evaluate(GOOD, OBJECTIVE)
        self.assertFalse(r["accepted"])
        self.assertIn("gameplay_evaluated", r["failed_requirements"])

    def test_agent_feedback_contains_no_held_out_numbers(self):
        r = make_evaluator().evaluate(GOOD, OBJECTIVE)
        held = r["stages"]["heldout"]
        numbers = {f"{v:.3f}" for v in (held["mean_effect"], held["coverage"], held["success_fraction"]) if v is not None}
        game = r["stages"]["heldout_gameplay"]["with_skill"]
        numbers |= {f"{game[k]:.3f}" for k in ("deaths_per_1000_steps", "skill_usage")}
        held_text = r["feedback"].split("Held-out requirements")[-1]
        for n in numbers:
            self.assertNotIn(n, held_text)
        self.assertNotIn("heldout", json.dumps(r["failure_examples"]))

    def test_evaluation_is_reproducible(self):
        a = make_evaluator().evaluate(GOOD, OBJECTIVE)
        b = SkillEvaluator(fast_config(), DEV, HELD).evaluate(GOOD, OBJECTIVE)                # a fresh evaluator: no memo
        self.assertEqual(a["stages"]["dev"]["mean_effect"], b["stages"]["dev"]["mean_effect"])
        self.assertEqual(a["stages"]["heldout_gameplay"]["with_skill"], b["stages"]["heldout_gameplay"]["with_skill"])

    def test_insufficient_evidence_is_a_rejection(self):
        obj = parse_objective(json.dumps(dict(mock.OBJECTIVE, situation="frightened_present", metric="frightened_distance_gain")), FLOORS)
        r = SkillEvaluator(fast_config(), DEV[:30], HELD[:30]).evaluate(GOOD, obj)
        self.assertFalse(r["accepted"])
        self.assertIn("dev:sufficient_evidence", r["failed_requirements"])
        self.assertLess(r["evidence"]["dev"]["measured_states"], 15)                           # the count behind the rejection is reported


@needs_native
class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self._tmp.cleanup()

    def test_mocked_end_to_end_demonstration(self):
        seen = []

        def responder(role, messages, n):
            seen.append((role, "\n".join(m["content"] for m in messages)))
            return mock.SCRIPT[role][min(n, len(mock.SCRIPT[role]) - 1)]

        wf, summary, lib, provider = run_workflow(self._tmp.name, MockProvider(responder))
        self.assertEqual((summary["status"], summary["origin"]), ("accepted", "mock"))
        outcomes = [(c["version"], c["outcome"], c.get("last_stage")) for c in summary["objectives"][0]["candidates"]]
        self.assertEqual(outcomes, [(1, "rejected", "structural"), (2, "rejected", "dev"), (3, "rejected", "dev_gameplay"), (4, "accepted", "heldout_gameplay")])
        self.assertEqual(sum(r == "curriculum" for r, _ in seen), 2)                          # a malformed objective reply was re-asked
        critic_prompts = [t for r, t in seen if r == "critic"]
        self.assertIn("Failure example", critic_prompts[1])
        self.assertIn("Gameplay on development starts", critic_prompts[2])                    # the critic sees the gameplay numbers
        prog_prompts = [t for r, t in seen if r == "programmer"]
        self.assertIn("Critic feedback", prog_prompts[3])
        self.assertIn("avoid", prog_prompts[3])
        record, source = lib.get("skill_001")
        self.assertEqual((record["origin"], record["status"]), ("mock", "accepted"))
        self.assertEqual(record["provenance"]["agents"]["programmer"]["model"], "mock/programmer")
        self.assertEqual(record["provenance"]["objective_source"], "curriculum")
        with self.assertRaises(RegistrationError):
            lib.snapshot()
        for rel in ("run.json", "context.json", "events.jsonl", "llm_calls.json", "result.json", "objectives/0/objective.json",
                    "candidates/0_v1/evaluation.json", "candidates/0_v2/critic_response0.txt", "candidates/0_v4/skill.py"):
            self.assertTrue(os.path.exists(os.path.join(wf.run_dir, rel)), rel)
        self.assertEqual(len(jload(os.path.join(wf.run_dir, "llm_calls.json"))), 2 + 4 + 4)
        m = summary["metrics"]
        self.assertEqual((m["candidates_total"], m["skills_accepted"], m["revisions_used"]), (4, 1, 3))
        self.assertAlmostEqual(m["invalid_implementation_rate"], 1 / 4)
        self.assertEqual(lib.attempts()[0]["outcome"], "accepted")

    def test_ineffective_candidates_exhaust_the_budget_and_nothing_is_registered(self):
        critic_says_fine = [mock._critique("acceptable", "looks fine to me", [], [])]
        cfg = fast_config(**{"discovery.max_revisions": 2})
        wf, summary, lib, provider = run_workflow(self._tmp.name, script(programmer=[prog(WRONG)], critic=critic_says_fine), cfg)
        self.assertEqual(summary["status"], "rejected_budget_exhausted")
        self.assertEqual(lib.skills(), [])                                                    # the critic cannot override the evaluator
        cands = summary["objectives"][0]["candidates"]
        # one evaluation; each later round's proposal and its duplicate retry repeat v1 and are not evaluated again
        self.assertEqual([c["outcome"] for c in cands], ["rejected"] + ["duplicate"] * 4)
        self.assertEqual(lib.attempts()[0]["outcome"], "rejected")

    def test_revision_budget_zero_means_one_candidate(self):
        cfg = fast_config(**{"discovery.max_revisions": 0})
        wf, summary, lib, provider = run_workflow(self._tmp.name, script(programmer=[prog(WRONG)]), cfg)
        self.assertEqual(len(summary["objectives"][0]["candidates"]), 1)
        self.assertNotIn("critic", provider._counts)

    def test_malformed_programmer_replies_terminate_within_the_bounds(self):
        # formatting retries are separate from revisions: one unreadable revision ends the objective after 1 + format_retries calls
        cfg = fast_config(**{"discovery.max_revisions": 1, "discovery.format_retries": 2})
        wf, summary, lib, provider = run_workflow(self._tmp.name, script(programmer=["I would rather chat."]), cfg)
        self.assertEqual(summary["status"], "rejected_malformed_responses")
        self.assertEqual(provider._counts["programmer"] + 1, 3)
        self.assertEqual(lib.skills(), [])
        self.assertEqual(summary["metrics"]["malformed_responses"], 1)

    def test_unavailable_model_aborts_cleanly(self):
        wf, summary, lib, provider = run_workflow(self._tmp.name, script(programmer=[LLMUnavailable("Ollama is not running")]))
        self.assertEqual(summary["status"], "aborted_llm_unavailable")
        self.assertIn("not running", summary["objectives"][0]["reason"])
        self.assertEqual(lib.skills(), [])
        self.assertFalse(jload(os.path.join(wf.run_dir, "llm_calls.json"))[-1]["ok"])

    def test_unavailable_model_before_any_objective(self):
        wf, summary, lib, provider = run_workflow(self._tmp.name, script(curriculum=[LLMUnavailable("down")]))
        self.assertEqual(summary["status"], "aborted_llm_unavailable")

    def test_curriculum_that_never_gives_a_valid_objective_stops(self):
        cfg = fast_config(**{"discovery.objective_retries": 2})
        wf, summary, lib, provider = run_workflow(self._tmp.name, script(curriculum=["nonsense"]), cfg)
        self.assertEqual(summary["status"], "no_valid_objective")
        self.assertEqual(provider._counts["curriculum"] + 1, 3)
        self.assertNotIn("programmer", provider._counts)

    def test_curriculum_proposing_a_meaningless_pair_is_re_asked(self):
        bad = "```json\n" + json.dumps(dict(mock.OBJECTIVE, situation="any", metric="danger_distance_gain")) + "\n```"
        cfg = fast_config(**{"discovery.max_revisions": 0})
        wf, summary, lib, provider = run_workflow(self._tmp.name, script(curriculum=[bad, script()["curriculum"][1]]), cfg)
        self.assertEqual(summary["objectives"][0]["objective"]["metric"], "pellet_distance_gain")
        self.assertEqual(provider._counts["curriculum"], 1)

    def test_duplicate_objectives_are_not_accepted_from_the_curriculum(self):
        lib = Library(self._tmp.name)
        lib.register(fixtures.ALWAYS_UP, "existing", "d", mock.OBJECTIVE, "a", fake_report(fixtures.ALWAYS_UP), {}, "fixture")
        other = dict(mock.OBJECTIVE, name="escape_to_power_pellet", situation="danger_near", metric="power_pellet_distance_gain")
        seen = []

        def responder(role, messages, n):
            seen.append(role + ":" + messages[-1]["content"][-300:])
            if role == "curriculum":
                return "```json\n" + json.dumps(mock.OBJECTIVE if n == 0 else other) + "\n```"
            return mock.SCRIPT[role][min(n, len(mock.SCRIPT[role]) - 1)]

        wf, summary, _, provider = run_workflow(self._tmp.name, MockProvider(responder), library=lib, cfg=fast_config(**{"discovery.max_revisions": 0}))
        self.assertEqual(summary["objectives"][0]["objective"]["name"], "escape_to_power_pellet")
        self.assertTrue(any("already covers any/pellet_distance_gain" in s for s in seen if s.startswith("curriculum")))

    def test_critic_abandon_stops_refinement_but_cannot_accept(self):
        abandon = [mock._critique("abandon", "hopeless", [], [])]
        wf, summary, lib, provider = run_workflow(self._tmp.name, script(programmer=[prog(WRONG)], critic=abandon))
        self.assertEqual(summary["status"], "rejected_abandoned")
        self.assertEqual(len(summary["objectives"][0]["candidates"]), 1)

    def test_unchanged_resubmission_is_not_evaluated_again(self):
        cfg = fast_config(**{"discovery.max_revisions": 1})
        wf, summary, lib, provider = run_workflow(self._tmp.name, script(programmer=[prog(WRONG)]), cfg)
        c2 = jload(os.path.join(wf.run_dir, "candidates", "0_v2", "candidate.json"))
        self.assertEqual((c2["outcome"], c2["duplicate_of"]), ("duplicate", "0_v1"))
        self.assertFalse(os.path.exists(os.path.join(wf.run_dir, "candidates", "0_v2", "evaluation.json")))
        self.assertEqual(c2["sha256"], jload(os.path.join(wf.run_dir, "candidates", "0_v1", "evaluation.json"))["source_sha256"])

    def test_run_directories_are_never_overwritten(self):
        wf, *_ = run_workflow(self._tmp.name, script(curriculum=[LLMUnavailable("down")]))
        with self.assertRaises(FileExistsError):
            DiscoveryWorkflow(fast_config(), Library(self._tmp.name), wf.backend, wf.agents, wf.evaluator, run_id=wf.run_id)

    def test_per_agent_models_are_recorded_in_provenance(self):
        cfg = fast_config(**{"llm.agents": {"programmer": {"model": "coder-model", "temperature": 0.05}}, "discovery.max_revisions": 0})
        wf, summary, lib, provider = run_workflow(self._tmp.name, script(), cfg)
        run = jload(os.path.join(wf.run_dir, "run.json"))
        self.assertEqual((run["agents"]["programmer"]["model"], run["agents"]["programmer"]["temperature"]), ("coder-model", 0.05))
        self.assertEqual((run["agents"]["critic"]["model"], run["agents"]["critic"]["temperature"]), ("test-model", 0.2))
        calls = jload(os.path.join(wf.run_dir, "llm_calls.json"))
        self.assertEqual({c["settings"]["model"] for c in calls if c["role"] == "programmer"}, {"coder-model"})


@needs_native
class ProvenanceTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self._tmp.cleanup()

    def test_origin_comes_from_the_provider_not_from_configuration(self):
        self.assertEqual((origin_for(MockProvider({})), origin_for(OllamaProvider())), ("mock", "llm"))
        cfg = fast_config()
        cfg["discovery"]["provider"] = "ollama"                                               # configuration claims a real model ...
        wf = build_workflow(cfg, Library(self._tmp.name), MockProvider(script()), evaluator=make_evaluator())
        self.assertEqual(wf.origin, "mock")                                                   # ... but the provider in use is scripted
        wf.cfg["discovery"]["max_revisions"] = 3
        summary = wf.run()
        self.assertEqual((summary["status"], summary["origin"]), ("accepted", "mock"))
        record = wf.lib.get("skill_001")[0]
        self.assertEqual((record["origin"], record["provenance"]["provider"]), ("mock", "mock"))
        self.assertEqual(jload(os.path.join(wf.run_dir, "run.json"))["origin"], "mock")

    def test_library_refuses_llm_origin_without_a_real_provider(self):
        lib = Library(self._tmp.name)
        with self.assertRaises(RegistrationError):
            lib.register(fixtures.ALWAYS_UP, "x", "d", mock.OBJECTIVE, "a", fake_report(fixtures.ALWAYS_UP), {"provider": "mock"}, "llm")
        with self.assertRaises(RegistrationError):
            lib.register(fixtures.ALWAYS_UP, "x", "d", mock.OBJECTIVE, "a", fake_report(fixtures.ALWAYS_UP), {}, "llm")
        self.assertEqual(lib.skills(), [])
        lib.register(fixtures.ALWAYS_UP, "x", "d", mock.OBJECTIVE, "a", fake_report(fixtures.ALWAYS_UP), {"provider": "ollama"}, "llm")
        self.assertTrue(lib.snapshot()["production"])

    def test_mock_and_fixture_skills_cannot_enter_a_production_manifest(self):
        from skillforge.skills.hybrid import HybridActionSpace
        lib = Library(self._tmp.name)
        lib.register(fixtures.ALWAYS_UP, "m", "d", mock.OBJECTIVE, "a", fake_report(fixtures.ALWAYS_UP), {"provider": "mock"}, "mock")
        lib.register(fixtures.NOOP_SKILL, "f", "d", mock.OBJECTIVE, "a", fake_report(fixtures.NOOP_SKILL), {}, "fixture")
        with self.assertRaises(RegistrationError):
            lib.snapshot()
        with self.assertRaises(RegistrationError):
            lib.snapshot(enabled=["skill_001"])
        test_manifest = lib.snapshot(allow_non_llm=True)
        self.assertFalse(test_manifest["production"])
        self.assertTrue(os.path.basename(os.path.join(lib.root, "manifests", f"nonproduction_{test_manifest['manifest_hash']}.json")) in os.listdir(os.path.join(lib.root, "manifests")))
        with self.assertRaises(ValueError):
            HybridActionSpace.from_manifest(test_manifest, lib)                              # training loads production manifests only
        self.assertEqual(HybridActionSpace.from_manifest(test_manifest, lib, allow_non_production=True).size, 7)

    def test_fixed_objective_provenance(self):
        wf, summary, lib, provider = run_workflow(self._tmp.name, script(), fixed=mock.OBJECTIVE)
        self.assertEqual(summary["status"], "accepted")
        self.assertNotIn("curriculum", provider._counts)
        self.assertEqual(jload(os.path.join(wf.run_dir, "run.json"))["objective_source"], "fixed")
        self.assertEqual(lib.get("skill_001")[0]["provenance"]["objective_source"], "fixed")
        self.assertEqual(lib.attempts()[-1]["objective_source"], "fixed")

    def test_invalid_fixed_objectives_end_gracefully(self):
        for bad in ({"name": "x"}, dict(mock.OBJECTIVE, metric="score"), dict(mock.OBJECTIVE, situation="any", metric="danger_distance_gain"),
                    dict(mock.OBJECTIVE, min_effect="high")):
            with tempfile.TemporaryDirectory() as tmp:
                wf, summary, lib, provider = run_workflow(tmp, script(), fixed=bad)
                self.assertEqual(summary["status"], "no_valid_objective", bad)
                self.assertIn("invalid fixed objective", summary["objectives"][0]["reason"])
                self.assertEqual((provider.calls, lib.skills()), (0, []))                    # no model call, nothing registered

    def test_cli_reports_bad_objective_and_research_files_without_a_traceback(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = os.path.join(tmp, "nope.json")
            garbage = os.path.join(tmp, "garbage.json")
            invalid = os.path.join(tmp, "invalid.json")
            listy = os.path.join(tmp, "list.json")
            for path, text in ((garbage, "{not json"), (invalid, json.dumps({"name": "x"})), (listy, "[1]")):
                with open(path, "w") as f:
                    f.write(text)
            for args in (["--objective-file", missing], ["--objective-file", garbage], ["--objective-file", invalid],
                         ["--objective-file", listy], ["--research", garbage]):
                err = io.StringIO()
                with contextlib.redirect_stderr(err):
                    self.assertEqual(cli_main(["run", "--set", "llm.model=m", "--library", tmp] + args), 2, args)
                self.assertIn("error:", err.getvalue())
                self.assertNotIn("Traceback", err.getvalue())


@needs_native
class HybridOnRealEnvironmentTests(unittest.TestCase):
    """The hybrid contract against the real game: mask consistency, legal execution and no change to the environment."""

    def test_hybrid_resolution_over_a_real_episode(self):
        from pacman_gym import PacmanEnv
        from skillforge.masking import action_mask
        from skillforge.skills.hybrid import HybridActionSpace
        space = HybridActionSpace([("skill_001", 1, GOOD), ("skill_002", 1, fixtures.FIRST_NEIGHBOUR),
                                   ("skill_003", 1, fixtures.NEVER_APPLICABLE)], "test", "stationary")
        env = PacmanEnv()
        obs, info = env.reset()
        rng = np.random.default_rng(0)
        used_skill = 0
        try:
            for _ in range(600):
                res = space.resolve(obs, info["ticks"])
                self.assertEqual(list(res.mask[:5]), list(action_mask(obs, "stationary")))
                self.assertTrue(res.mask.any())
                choice = int(rng.choice(np.flatnonzero(res.mask)))
                r = res.resolve(choice)
                self.assertIn(r.primitive_action, range(5))
                if r.kind == "skill":
                    used_skill += 1
                    self.assertTrue(res.mask[:5][r.primitive_action])
                self.assertEqual(res.resolve(choice), r)
                obs, _, done, _, info = env.step(r.primitive_action)
                if done:
                    obs, info = env.reset()
        finally:
            env.close()
        self.assertGreater(used_skill, 50)


class CliTests(unittest.TestCase):
    def test_library_commands_and_check_llm_do_not_need_a_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(cli_main(["library", "list", "--library", tmp]), 0)
            self.assertIn("0 accepted skill(s)", buf.getvalue())
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(cli_main(["check-llm"]), 1)
            self.assertIn("no model configured", buf.getvalue())


@needs_native
@unittest.skipUnless(importlib.util.find_spec("crewai"), "crewai not installed (pip install -r requirements-discovery.txt)")
class CrewAITests(unittest.TestCase):
    def test_workflow_through_crewai_agents(self):
        with tempfile.TemporaryDirectory() as tmp:
            wf, summary, lib, provider = run_workflow(tmp, script(), backend="crewai")
            self.assertEqual((wf.backend.name, summary["status"], summary["origin"]), ("crewai", "accepted", "mock"))
            self.assertEqual(provider.calls, 2 + 4 + 4)                                       # exactly one model call per workflow step
            self.assertEqual(lib.get("skill_001")[0]["origin"], "mock")

    def test_crewai_unavailable_model_aborts(self):
        with tempfile.TemporaryDirectory() as tmp:
            wf, summary, lib, provider = run_workflow(tmp, script(programmer=[LLMUnavailable("down")]), backend="crewai")
            self.assertEqual(summary["status"], "aborted_llm_unavailable")


if __name__ == "__main__":
    unittest.main()
