"""reward-aligned-v1 (skillforge/discovery/reward_aligned.py), tie-abstain-v1 (skillforge/predictive/ties.py) and the training-ready route into the
experimental library. No reference model and no simulator needed."""
import os
import tempfile
import unittest

from skillforge.discovery import reward_aligned as RA
from skillforge.predictive import ties
from skillforge.predictive.language import WRAPPER
from skillforge.skills.experimental import ExperimentalLibrary
from skillforge.skills.library import RegistrationError
from skillforge.skills.runtime import compile_skill, source_hash

PRED = 'CAPABILITY_KIND = "predictive"\nHORIZON = 20\nCONTINUATION = "controller"\n\ndef applies(state):\n    return True\n\n' \
       'def score(state, outcome):\n    return outcome.pellets_eaten\n\n' + WRAPPER
REACTIVE = "def skill(state):\n    if NOOP in state.legal_actions:\n        return NOOP\n    return None\n"


def pts(games):
    return [({"episode": g, "index": 100 * g + i}, 1) for g, n in enumerate(games) for i in range(n)]


class Sampling(unittest.TestCase):
    def test_round_robin_covers_every_game_before_repeating(self):
        ch = RA.stratified(pts([50, 3, 2, 40]), 10)
        eps = [p["episode"] for p, _ in ch]
        self.assertEqual(eps[:4], [0, 1, 2, 3])
        self.assertEqual(len(set(eps)), 4)
        self.assertEqual(len(ch), 10)

    def test_pool_order_would_have_used_one_game(self):
        usable = pts([50, 3, 2, 40])
        self.assertEqual({p["episode"] for p, _ in usable[:10]}, {0})          # what taking states in pool order does
        self.assertEqual(len({p["episode"] for p, _ in RA.stratified(usable, 10)}), 4)

    def test_spread_within_a_game_and_no_duplicates(self):
        ch = RA.stratified(pts([16]), 4)
        idx = [p["index"] for p, _ in ch]
        self.assertEqual(len(set(idx)), 4)
        self.assertGreater(max(idx) - min(idx), 4)                             # not the first four states of the game

    def test_budget_larger_than_supply(self):
        self.assertEqual(len(RA.stratified(pts([2, 1]), 50)), 3)


class Requirements(unittest.TestCase):
    def rows(self, n_games, per_game, differs=True):
        return [{"episode": g, "first_differs": differs} for g in range(n_games) for _ in range(per_game)]

    def test_return_gain_and_safety_are_separate(self):
        rel = {"passed": True, "errors": 0, "masked": 0, "determinism_mismatches": 0, "mean_steps": 10, "usable_rate": 0.5}
        s = {"20": {"return_vs_policy": {"lo": 2.0}, "return_vs_random": {"lo": 5.0}, "lives_lost_vs_policy": {"hi": 0.3}}}
        req = {r["name"]: r["passed"] for r in RA.requirements(rel, self.rows(12, 6), s)}
        self.assertTrue(req["return_gain"])
        self.assertFalse(req["safety"])                                         # a return gain never hides extra deaths
        self.assertTrue(req["sample"])

    def test_too_few_games_fails_sample(self):
        rel = {"passed": True, "errors": 0, "masked": 0, "determinism_mismatches": 0, "mean_steps": 10, "usable_rate": 0.5}
        s = {"20": {"return_vs_policy": {"lo": 2.0}, "return_vs_random": {"lo": 5.0}, "lives_lost_vs_policy": {"hi": 0.0}}}
        req = {r["name"]: r["passed"] for r in RA.requirements(rel, self.rows(5, 30), s)}
        self.assertFalse(req["sample"])

    def test_policy_clone_fails_distinct(self):
        rel = {"passed": True, "errors": 0, "masked": 0, "determinism_mismatches": 0, "mean_steps": 10, "usable_rate": 0.5}
        s = {"20": {"return_vs_policy": {"lo": 2.0}, "return_vs_random": {"lo": 5.0}, "lives_lost_vs_policy": {"hi": 0.0}}}
        req = {r["name"]: r["passed"] for r in RA.requirements(rel, self.rows(12, 6, differs=False), s)}
        self.assertFalse(req["distinct"])

    def test_spec_hash_is_stable_and_versioned(self):
        self.assertEqual(RA.spec_hash(), RA.spec_hash())
        self.assertEqual(RA.VERSION, "reward-aligned-v1")
        self.assertEqual(RA.spec_hash(), "ada34d2f60c3a510")                    # v1 records (training-ready qualifications) carry this hash
        self.assertNotEqual(RA.spec_hash(RA.V2), RA.spec_hash())
        self.assertEqual(RA.V2["thresholds"], RA.THRESHOLDS)                    # v2 changes the safety MEASURE, not a threshold

    def test_v2_judges_safety_by_the_first_life_and_reports_total_lives(self):
        rel = {"passed": True, "errors": 0, "masked": 0, "determinism_mismatches": 0, "mean_steps": 10, "usable_rate": 0.5}
        s = {"20": {"return_vs_policy": {"lo": 2.0}, "return_vs_random": {"lo": 5.0}, "death_vs_policy": {"hi": 0.06}, "lives_lost_vs_policy": {"hi": 0.3}}}
        v1 = {r["name"]: r for r in RA.requirements(rel, self.rows(12, 6), s)}
        v2 = {r["name"]: r for r in RA.requirements(rel, self.rows(12, 6), s, RA.V2)}
        self.assertFalse(v1["safety"]["passed"])                                 # v1: all lives lost over the horizon
        self.assertTrue(v2["safety"]["passed"])                                  # v2: first life lost
        self.assertEqual(v2["safety"]["value"]["measure"], "first_life")
        self.assertEqual(v2["safety"]["value"]["total_lives_lost_diagnostic"], {"hi": 0.3})
        s["20"]["death_vs_policy"] = {"hi": 0.12}
        self.assertFalse({r["name"]: r for r in RA.requirements(rel, self.rows(12, 6), s, RA.V2)}["safety"]["passed"])


class Ties(unittest.TestCase):
    def test_transform_applies_to_the_standard_skeleton_only(self):
        src, ok = ties.abstain_on_ties(PRED)
        self.assertTrue(ok)
        self.assertIn("tied = True", src)
        compile_skill(src)
        self.assertNotEqual(source_hash(src), source_hash(PRED))               # a new implementation
        same, ok2 = ties.abstain_on_ties(REACTIVE)
        self.assertFalse(ok2)
        self.assertEqual(same, REACTIVE)


class TrainingReady(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.lib = ExperimentalLibrary(os.path.join(self.tmp.name, "lib"))

    def tearDown(self):
        self.tmp.cleanup()

    def report(self, passed):
        rel = {"passed": passed, "errors": 0 if passed else 3}
        return {"reliability": rel, "sha256": source_hash(REACTIVE), "evidence_level": "training_ready_experimental" if passed else "not_ready",
                "failed": ["return_gain"] + ([] if passed else ["reliable"])}

    def test_training_ready_record_registers_as_experimental_never_accepted(self):
        q = RA.readiness_qualification(self.report(True))
        rec = self.lib.register_experimental(REACTIVE, "noop_llm", "d", {"name": "x"}, q, {"provider": "ollama"})
        self.assertEqual((rec["origin"], rec["tier"], rec["status"]), ("llm_experimental", "experimental", "experimental"))
        self.assertEqual(rec["acceptance"]["evidence_level"], "training_ready_experimental")
        m = self.lib.snapshot()
        self.assertFalse(m["production"])
        self.assertEqual(m["tier"], "experimental")

    def test_unreliable_or_hand_written_sources_are_refused(self):
        with self.assertRaises(RegistrationError):
            self.lib.register_experimental(REACTIVE, "a", "d", {}, RA.readiness_qualification(self.report(False)), {"provider": "ollama"})
        with self.assertRaises(RegistrationError):
            self.lib.register_experimental(REACTIVE, "b", "d", {}, RA.readiness_qualification(self.report(True)), {"provider": None})
        q = dict(RA.readiness_qualification(self.report(True)), spec_hash="0" * 16)
        with self.assertRaises(RegistrationError):
            self.lib.register_experimental(REACTIVE, "c", "d", {}, q, {"provider": "ollama"})


if __name__ == "__main__":
    unittest.main()
