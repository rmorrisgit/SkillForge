"""Human-informed reference capabilities (diagnostics/reference_capabilities.py) and the experimental scoring-function runtime (diagnostics/score_runtime.py)."""
import random
import unittest

import numpy as np

from diagnostics import reference_capabilities as rc
from diagnostics.score_runtime import ScoreError, compile_score
from skillforge.discovery import params
from skillforge.skills.api import build_state
from skillforge.skills.lang import SkillValidationError
from skillforge.skills.runtime import compile_skill
from tests.helpers import needs_native

FACT_KEYS = ["lives_lost", "min_threat_distance", "end_threat_distance", "safe_exits_end", "pellets_eaten", "level_cleared", "end_pellet_distance", "ghosts_eaten",
             "power_pellets_eaten", "power_pellets_remaining", "end_power_pellet_distance"]


def random_facts(rng):
    return {k: (rng.randint(0, 1) if k in ("lives_lost", "level_cleared") else rng.randint(0, 99)) for k in FACT_KEYS}


class ProvenanceTests(unittest.TestCase):
    def test_every_reference_is_labelled_human_informed_and_non_production(self):
        self.assertEqual(rc.ORIGIN_CLASS, "human_reference")
        self.assertIn("non-production", rc.STATUS)
        self.assertEqual(set(rc.PROVENANCE), set(rc.ORIGINAL))
        for name, p in rc.PROVENANCE.items():
            self.assertEqual(p["origin_class"], "human_reference")
            self.assertIn("non-production", p["status"])

    def test_originals_compile_and_the_priority_three_have_valid_declarations(self):
        for src in rc.ORIGINAL.values():
            compile_skill(src)
        self.assertEqual(set(rc.PARAMETERIZED), {"margin_escape", "pellet_lure", "route_planner"})
        for name, src in rc.PARAMETERIZED.items():
            v = params.validate(src)
            self.assertEqual(v["status"], "valid", (name, v["messages"]))
            compile_skill(src)


@needs_native
class ParameterizedParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from pacman_gym import PacmanEnv
        env = PacmanEnv(frame_skip=4)
        env.reset()
        rng = np.random.default_rng(2)
        cls.states = []
        for t in range(700):
            raw = env._get_obs()
            if t % 7 == 0:
                cls.states.append(({k: v.copy() for k, v in raw.items()}, int(env._obs.ticks), env.timers()))
            _, _, term, _, _ = env.step(env.baseline_action() if rng.random() > 0.1 else int(rng.integers(0, 5)))
            if term:
                break
        env.close()

    def actions(self, src):
        sk = compile_skill(src)
        out = []
        for raw, ticks, timers in self.states:
            r = sk.run(build_state(raw, ticks, "stationary", timers=timers), 20000)
            out.append((r.error_kind, r.action))
        return out

    def test_default_parameters_reproduce_the_original_behaviour(self):
        self.assertGreater(len(self.states), 50)
        for name in rc.PARAMETERIZED:
            self.assertEqual(self.actions(rc.PARAMETERIZED[name]), self.actions(rc.ORIGINAL[name]), name)

    def test_the_declared_parameters_change_the_strategic_decision(self):
        for name, src in rc.PARAMETERIZED.items():
            ps, _ = params.declared(src)
            base = self.actions(src)
            changed = []
            for p in ps:
                for v in (p.lo, p.hi):
                    changed.append(self.actions(params.apply(src, ps, {p.name: v})) != base)
            self.assertTrue(any(changed), f"no declared parameter of {name} changes any decision on {len(self.states)} states")


class ScoreTests(unittest.TestCase):
    def test_restricted_language_scores_equal_the_python_scores(self):
        rng = random.Random(1)
        for name, src in rc.SCORE_SOURCES.items():
            f = compile_score(src)
            for _ in range(150):
                facts = random_facts(rng)
                self.assertAlmostEqual(f(facts), rc.SCORES[name](facts), places=9)

    def test_weighted_variants_default_to_the_hand_written_scores(self):
        rng = random.Random(2)
        for name, src in rc.SCORE_SOURCES_P.items():
            self.assertEqual(params.validate(src)["status"], "valid")
            f, g = compile_score(src), compile_score(rc.SCORE_SOURCES[name])
            for _ in range(100):
                facts = random_facts(rng)
                self.assertAlmostEqual(f(facts), g(facts), places=9)

    def test_the_skill_validator_and_budgets_apply_to_scoring_functions(self):
        with self.assertRaises(SkillValidationError):
            compile_score("import os\ndef skill(f):\n    return 1\n")
        f = compile_score("def skill(f):\n    return f.lives_lost\n")
        with self.assertRaises(ScoreError):
            f({"pellets": 1})                                                      # a misspelled or missing fact is an error, not a silent zero
        with self.assertRaises(ScoreError):
            compile_score("def skill(f):\n    return None\n")({})
        with self.assertRaises(ScoreError):
            compile_score("def skill(f):\n    return 1.0 / 0\n")({})
        loop = compile_score("def skill(f):\n    t = 0\n    for i in range(900000):\n        t = t + i\n    return t\n")
        with self.assertRaises(ScoreError):
            loop({})                                                               # the interpreter's step budget stops it
        self.assertEqual(compile_score("def skill(f):\n    return 2\n")({}), 2.0)

    def test_scores_are_pure_functions_of_their_facts(self):
        f = compile_score(rc.SCORE_SOURCES["balanced"])
        facts = random_facts(random.Random(3))
        self.assertEqual({f(facts) for _ in range(5)}, {f(dict(facts))})


if __name__ == "__main__":
    unittest.main()
