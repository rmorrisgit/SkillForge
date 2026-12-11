"""The exploratory feasibility and sampling diagnostics (diagnostics/feasibility*.py, gate_sweep.py, independent_sampling.py): pure helpers only, no game and no model."""
import os
import unittest

from diagnostics import feasibility as fz
from diagnostics import feasibility_pools as fp
from diagnostics import gate_sweep as gs
from diagnostics import independent_sampling as isamp
from skillforge.skills.api import build_state
from skillforge.skills.runtime import compile_skill
from tests.helpers import synthetic_raw

BASE = "def skill(state):\n    return RIGHT\n"


class GateWrapperTests(unittest.TestCase):
    def test_wrapper_acts_only_within_the_radius(self):
        near = build_state(synthetic_raw(player=(5, 5), ghosts=[((7, 5), 1)]))         # 2 steps from a chasing ghost
        far = build_state(synthetic_raw(player=(5, 5), ghosts=[((12, 12), 1)]))
        none = build_state(synthetic_raw(player=(5, 5), ghosts=[((7, 5), 3)]))         # frightened: not dangerous
        s3 = compile_skill(gs.wrap(BASE, 3))
        self.assertEqual(s3.run(near).action, 4)
        self.assertIsNone(s3.run(far).action)
        self.assertIsNone(s3.run(none).action)
        self.assertIsNone(compile_skill(gs.wrap(BASE, 1)).run(near).action)            # distance 2 > radius 1

    def test_catalogue_is_labelled_and_compiles(self):
        from skillforge.discovery import config as dcfg
        cfg = dcfg.load(fz.CONFIG)
        entries = fz.catalogue(cfg["acceptance"])
        kinds = {e["kind"] for e in entries}
        self.assertTrue({"control", "diagnostic"} <= kinds and kinds <= {"control", "diagnostic", "llm"}, kinds)
        if os.path.isdir(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runs", "exp_knowledge")):
            self.assertIn("llm", kinds)                                            # earlier LLM candidates exist only in the research workspace
        for e in entries:
            compile_skill(e["source"])
        self.assertEqual(len({e["name"] for e in entries}), len(entries))


class SamplingMetricTests(unittest.TestCase):
    def row(self, i, sha, fp_, ok=True, clean=True, passed=False, helpers=("moves",)):
        return {"index": i, "readable": True, "structural_ok": ok, "runtime_clean": clean, "dev_pass": passed, "sha": sha, "code_fp": sha, "fingerprint": fp_, "helpers": list(helpers),
                "effect": 0.5, "effect_random": 0.1, "coverage": 0.9, "requirements_met": 9 if passed else 5, "seconds": 0.1}

    def test_duplicate_and_reliability_rates(self):
        rows = [self.row(0, "a", "f1", passed=True), self.row(1, "a", "f1", passed=True), self.row(2, "b", "f1"), self.row(3, "c", "f2", clean=False), self.row(4, "d", None, ok=False)]
        m = isamp.metrics_for(rows, {}, 10.0, 5)
        self.assertEqual(m["structural_valid"], 4)
        self.assertEqual(m["runtime_clean"], 3)
        self.assertAlmostEqual(m["exact_duplicate_rate"], 1 - 4 / 5, places=3)
        self.assertEqual(m["distinct_behaviours"], 1)
        self.assertAlmostEqual(m["behaviour_duplicate_rate"], 1 - 1 / 3, places=3)
        self.assertEqual((m["dev_pass"], m["dev_pass_distinct"]), (2, 1))

    def test_fitness_orders_requirements_first_and_ignores_unreliable(self):
        good, weak = self.row(0, "a", "f", passed=True), self.row(1, "b", "g")
        bad = self.row(2, "c", "h", clean=False, passed=True)
        self.assertGreater(isamp.fitness(good), isamp.fitness(weak))
        self.assertEqual(isamp.fitness(bad), (-1, 0.0, 0.0))

    def test_spearman(self):
        self.assertAlmostEqual(fp.spearman([1, 2, 3, 4], [10, 20, 30, 40]), 1.0)
        self.assertAlmostEqual(fp.spearman([1, 2, 3, 4], [4, 3, 2, 1]), -1.0)


if __name__ == "__main__":
    unittest.main()

