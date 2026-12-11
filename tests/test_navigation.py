"""Option-navigation objectives (skillforge/predictive/navigation.py, nav-v1; predictive.protocol = "option_nav"): vocabulary and catalogue, situations,
the option-executed measurement (option-v1 terminations, matched-duration random option) and the protocol's separation from the one-step vocabulary.
Development states only; no PPO pool, no confirmatory seed."""
import glob
import json
import os
import unittest

from skillforge.discovery import config as dcfg
from skillforge.discovery.schemas import navigation_vocabulary, parse_objective, vocabulary_for
from skillforge.predictive import navigation as nav
from skillforge.skills.options import TERMINATIONS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG = os.path.join(ROOT, "configs", "discovery_predictive_option_nav.toml")
CATALOGUE = os.path.join(ROOT, "configs", "objectives", "catalogue_navigation")


def references():
    """The configuration's two PPO references replaced by tiny trained policies (tests/reference_fixtures.py): the configuration pins
    research models that are not part of a checkout; these tests measure the machinery, not a policy."""
    from tests import reference_fixtures as RF
    a, b = RF.references()
    return [RF.toml_references([dict(a, name="speedrun_ppo"), dict(b, name="speedrun_ent001_ppo")])]
SMALL = ["predictive.states_per_set=80", "evaluation.ppo_relative.commits=[1, 5]", "evaluation.ppo_relative.gate_commit=5"]


def objective(name):
    with open(os.path.join(CATALOGUE, name), encoding="utf-8") as f:
        return json.load(f)


class VocabularyTests(unittest.TestCase):
    def test_the_configuration_selects_the_navigation_vocabulary_and_never_a_confirmatory_seed(self):
        cfg = dcfg.load(CONFIG, [])
        self.assertEqual(vocabulary_for(cfg)["name"], "option_nav")
        self.assertTrue(cfg["evaluation"]["ppo_relative"]["screen_only"])
        self.assertEqual(cfg["evaluation"]["ppo_relative"]["execution"], "option")
        with self.assertRaises(dcfg.DiscoveryConfigError):                     # option navigation needs option execution
            dcfg.load(CONFIG, ['evaluation.ppo_relative.execution="commit"'])

    def test_catalogue_objectives_parse_with_their_own_floors_and_cover_the_six_capabilities(self):
        files = sorted(glob.glob(os.path.join(CATALOGUE, "*.json")))
        self.assertEqual(len(files), 6)
        pairs = set()
        for f in files:
            o = parse_objective(open(f, encoding="utf-8").read(), {"min_effect_floor": 0.3, "min_coverage_floor": 0.1}, navigation_vocabulary())
            pairs.add((o.name, o.situation, o.metric))
            self.assertGreaterEqual(o.min_effect, nav.metric_settings(o.metric)["min_effect_floor"])
        self.assertEqual({(n, s, m) for n, (s, m) in nav.CAPABILITY_PAIRS.items()}, pairs)
        with self.assertRaises(Exception):                                        # the one-step vocabulary is not the navigation one
            parse_objective(json.dumps(dict(objective("01_distant_pellet_navigation.json"), metric="pellet_distance_gain")),
                            {"min_effect_floor": 0.3, "min_coverage_floor": 0.1}, navigation_vocabulary())

    def test_every_metric_states_what_it_measures_and_its_shortcuts(self):
        for name, m in nav.NAV_METRICS.items():
            self.assertIn(m["measures"], ("intended behaviour", "outcome proxy"), name)
            self.assertTrue(m["shortcuts"] and m["definition"], name)
            self.assertIn("NOT a field", nav.semantics({"metric": name, "situation": nav.NAV_COMPATIBLE[name][0], "min_effect": 1, "min_coverage": 0.3})["how_it_is_measured"])


class MeasurementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from skillforge.predictive.evaluator import PredictiveEvaluator
        from skillforge.predictive.reference import composed
        from skillforge.skills.runtime import compile_skill
        cls.ev = PredictiveEvaluator(dcfg.load(CONFIG, SMALL + references()))
        cls.route = compile_skill(composed("route_planner"))

    @classmethod
    def tearDownClass(cls):
        cls.ev.close()

    def test_situations_are_computed_from_the_state_and_all_occur_in_development_states(self):
        counts = {s: 0 for s in nav.NAV_SITUATIONS}
        for sc in self.ev.dev():
            f = self.ev.facts(sc)
            for s in counts:
                counts[s] += nav.situation(s, f)
                self.assertEqual(nav.situation(s, f), f.situation(s), s)          # the PPO-relative stage's StateFacts sees the same situation
        self.assertEqual(counts["any"], len(self.ev.dev()))
        for s in ("cleared_area", "corridor", "pellet_cluster"):
            self.assertGreater(counts[s], 0, (s, counts))

    def test_option_measurement_uses_option_terminations_and_a_matched_duration_random_option(self):
        obj = objective("01_distant_pellet_navigation.json")
        s = next(sc for sc in self.ev.dev() if self.route.run(self.ev._state(sc), 20000).usable and nav.situation("cleared_area", self.ev.facts(sc)))
        first = self.route.run(self.ev._state(s), 20000).action
        cap, info = self.ev._nav_option(s, self.route, first, 40, 5)
        self.assertIn(info["reason"], TERMINATIONS)
        self.assertTrue(1 <= info["steps"] <= 5)
        rnd = self.ev._nav_random(s, info["steps"], 40)
        self.assertEqual(rnd["lead_steps_used"], info["steps"])                    # the random reference acts for exactly as long
        one, _ = self.ev._nav_option(s, self.route, first, 40, 1)
        plain = self.ev.sim.branch(s.snapshot, first, 40, "controller", trace=True)
        self.assertEqual({k: one[k] for k in ("pellets_eaten", "life_lost", "first_pellet_step", "steps")},
                         {k: plain[k] for k in ("pellets_eaten", "life_lost", "first_pellet_step", "steps")})      # K = 1: first action, then the controller
        m = self.ev._measure(self.route, obj, self.ev.dev(), "dev", collect_examples=True)
        self.assertEqual(sorted(m["navigation"]["durations"]), ["1", "5"])
        for row in m["navigation"]["durations"].values():
            self.assertTrue(set(row["terminations"]) <= set(TERMINATIONS))
        names = [r["name"] for r in self.ev._behaviour_requirements(m, obj, "dev")]
        self.assertIn("dev:objective_vs_random", names)
        self.assertIn("dev:option_safety", names)
        self.assertNotIn("dev:objective_effect", names)                            # no one-step proxy requirement
        self.assertNotIn("dev:margin_over_random", names)

    def test_feedback_of_a_failing_candidate_shows_option_examples_without_error(self):
        """Regression: failure examples of the navigation measurement carry the random-option future (no controller future); the feedback must print them."""
        from skillforge.predictive.reference import composed
        from skillforge.predictive.evaluator import PredictiveEvaluator
        ev = PredictiveEvaluator(dcfg.load(CONFIG, ["predictive.states_per_set=300", "evaluation.ppo_relative.commits=[5]", "evaluation.ppo_relative.gate_commit=5"] + references()))
        try:
            rep = ev.evaluate(composed("margin_escape"), objective("01_distant_pellet_navigation.json"), 1, "x")
        finally:
            ev.close()
        self.assertFalse(rep["accepted"])
        self.assertEqual(rep["status"], "rejected")
        self.assertIn("Example (state", rep["feedback"])
        self.assertIn("random-option future", rep["feedback"])

    def test_the_protocol_refuses_one_step_metrics_and_has_its_own_hash(self):
        rep = self.ev.evaluate(self.route.source, dict(objective("01_distant_pellet_navigation.json"), metric="pellet_distance_gain", situation="any"), 1, "x")
        self.assertEqual(rep["failed_requirements"], ["protocol_vocabulary"])
        proto = self.ev._protocol()
        self.assertEqual((proto["mode"], proto["navigation"]["version"]), ("predictive_option_nav", nav.NAV_VERSION))
        self.assertEqual(proto["claims"]["this_evaluation"], "forced_execution")
        from skillforge.predictive.evaluator import PredictiveEvaluator
        other = PredictiveEvaluator(dcfg.load(os.path.join(ROOT, "configs", "discovery_predictive_ppo_option.toml"), ["predictive.states_per_set=20"] + references()))
        try:
            self.assertNotEqual(other._protocol()["protocol_hash"], proto["protocol_hash"])
            self.assertNotIn("navigation", other._protocol())                       # the existing option protocol's report is unchanged
        finally:
            other.close()


class ScreeningOnlyTests(unittest.TestCase):
    """nav-v1 never accepts or registers a capability: the configuration cannot turn confirmation on, and the evaluator never reports 'accepted'."""

    def test_the_configuration_refuses_to_leave_screening(self):
        self.assertTrue(dcfg.load(CONFIG, [])["evaluation"]["ppo_relative"]["screen_only"])
        with self.assertRaises(dcfg.DiscoveryConfigError) as cm:
            dcfg.load(CONFIG, ["evaluation.ppo_relative.screen_only=false"])
        self.assertIn("screen_only", str(cm.exception))

    def test_a_passing_report_is_screened_never_accepted_at_any_stage(self):
        from skillforge.discovery.evaluator import _req
        from skillforge.predictive.evaluator import PredictiveEvaluator
        ev = PredictiveEvaluator(dcfg.load(CONFIG, references()))
        try:
            passing = [_req("dev:x", True, 1, 0, "")]
            for last, screened in (("dev_pcf", True), ("heldout_pcf", False), ("dev_gameplay", False)):
                rep = ev._finish({"stages": {}, "protocol": ev._protocol(), "screened": screened}, list(passing), last)
                self.assertFalse(rep["accepted"], last)
                self.assertEqual(rep["status"], "screened" if screened else "rejected", last)
                self.assertIsNone(rep["profile"], last)
                self.assertNotIn("ACCEPTED", rep["feedback"], last)
        finally:
            ev.close()


if __name__ == "__main__":
    unittest.main()
