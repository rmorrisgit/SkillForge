"""The fresh evaluation tool (diagnostics/fresh_eval.py) and the replay analysis helpers (diagnostics/hybrid_results.py): statistics, protocol integrity, start lists.
The tests that need the game core skip when the native library in this checkout lacks the timers accessor (rebuild with python pacman_gym/build.py)."""
import unittest

from diagnostics import fresh_eval as fe
from diagnostics import hybrid_results as hr


def episode(score=1000, levels=0, clear=(), ticks=5000, deaths=3, steps=900, fraction=0.9):
    return {"score": score, "levels_cleared": levels, "level_clear_ticks": list(clear), "game_ticks": ticks, "deaths": deaths, "steps": steps, "first_level_fraction": fraction}


class StatisticsTests(unittest.TestCase):
    def test_exact_mcnemar(self):
        self.assertAlmostEqual(fe.mcnemar_exact(0, 5), 2 / 32)
        self.assertEqual(fe.mcnemar_exact(3, 3), 1.0)
        self.assertEqual(fe.mcnemar_exact(0, 0), 1.0)

    def test_wilson_interval_contains_the_estimate_and_stays_in_range(self):
        lo, hi = fe.wilson(25, 30)
        self.assertLess(lo, 25 / 30)
        self.assertGreater(hi, 25 / 30)
        self.assertEqual(fe.wilson(0, 10)[0], 0.0)
        self.assertEqual(fe.wilson(10, 10)[1], 1.0)

    def test_fisher_matches_known_value(self):
        self.assertAlmostEqual(hr.fisher_two_sided(0, 30, 25, 5), 5.5e-12, delta=1e-12)
        self.assertEqual(hr.fisher_two_sided(5, 5, 5, 5), 1.0)

    def test_paired_bootstrap_has_the_sign_of_the_difference(self):
        a, b = [0] * 20, [1] * 15 + [0] * 5
        lo, hi = fe.paired_bootstrap(a, b)
        self.assertGreater(lo, 0)
        self.assertLessEqual(hi, 1.0)


class GamesTests(unittest.TestCase):
    def test_identical_games_are_counted_once_whatever_the_start_count(self):
        eps = [episode(4340, 1, (4813,), 6332, steps=1238), episode(4340, 1, (4813,), 6332, steps=1236), episode(2230, 0, (), 3190)]
        g = hr.games([dict(e, noop_start=k) for e, k in zip(eps, (1, 2, 22))])
        self.assertEqual([(x["episodes"], x["starts"], x["completed"]) for x in g], [(2, [1, 2], True), (1, [22], False)])

    def test_summary_reports_the_identical_game_share(self):
        games = [{"episode": episode(4340, 1, (4813,), 6332)} for _ in range(3)] + [{"episode": episode(2230, 0, (), 3190)}]
        s = fe.summarize(games)
        self.assertEqual((s["games"], s["completed"], s["distinct_games"]), (4, 3, 2))
        self.assertAlmostEqual(s["identical_game_share"], 0.5)

    def test_suite_stats_uses_distinct_games_for_the_effective_sample(self):
        eps = [dict(episode(4340, 1, (4813,), 6332), noop_start=k, pellets_per_level=[244, 106]) for k in range(1, 6)] + [dict(episode(2230, 0, (), 3190), noop_start=22, pellets_per_level=[200])]
        s = hr.suite_stats(eps)
        self.assertEqual((s["episodes"], s["completed"], s["distinct_games"], s["completed_distinct_games"]), (6, 5, 2, 1))


class ProtocolTests(unittest.TestCase):
    def test_hash_changes_with_any_edit(self):
        edited = dict(fe.PROTOCOL, games={"deterministic": 99, "stochastic": 100})
        self.assertNotEqual(fe.protocol_hash(), fe.protocol_hash(edited))

    def test_fresh_seeds_are_not_used_anywhere_else(self):
        import json
        import os
        from skillforge.discovery.config import DEFAULTS
        used = set(DEFAULTS["evaluation"]["inspected_seeds"]) | {10000, 9990, 9991, 9992, 9021, 9031, 9032, 9341, 9342, 9411, 9412, 9600, 9650}
        fresh = set(fe.PROTOCOL["seeds"].values()) | set(fe.PROTOCOL["reserved_second_pair"].values())
        self.assertFalse(fresh & used, fresh & used)
        ledger = os.path.join(fe.ROOT, "runs", "seed_ledger.json")
        if os.path.exists(ledger):
            self.assertFalse(fresh & {u["seed"] for u in json.load(open(ledger, encoding="utf-8"))["uses"]})

    def test_the_smoke_seed_is_never_a_fresh_seed(self):
        self.assertNotIn(fe.SMOKE_SEED, set(fe.PROTOCOL["seeds"].values()) | set(fe.PROTOCOL["reserved_second_pair"].values()))


class StartListTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from skillforge import config as C
        cls.cfg = C.load_config(None, ["reward.objective=speedrun", "mask.mode=stationary"])
        try:
            from pacman_gym.env import PacmanEnv
            PacmanEnv(frame_skip=4).close()
        except AttributeError as e:                      # the shared library was built from another branch's source
            raise unittest.SkipTest(f"game core without the timers accessor: {e}")

    def test_start_list_is_a_function_of_the_seed_only_and_states_are_unique(self):
        a, b = fe.make_starts(self.cfg, 9990, 6), fe.make_starts(self.cfg, 9990, 6)
        self.assertEqual(a, b)
        self.assertEqual(len({s["state_hash"] for s in a}), 6)
        self.assertNotEqual([s["state_hash"] for s in a], [s["state_hash"] for s in fe.make_starts(self.cfg, 9991, 6)])
        self.assertTrue(all(0 <= s["k"] <= fe.PROTOCOL["start"]["random_prefix_max"] and len(s["prefix"]) == s["k"] for s in a))

    def test_it_fails_loudly_when_the_prefix_cannot_give_enough_different_starts(self):
        with self.assertRaises(RuntimeError):
            fe.make_starts(self.cfg, 9990, 2, k_max=0)                # one possible start state only

    def test_hybrid_configuration_gets_the_same_starts(self):
        hybrid = dict(self.cfg, hybrid={"manifest": "x", "library": "y", "allow_non_production": True})
        self.assertEqual(fe.make_starts(hybrid, 9990, 4), fe.make_starts(self.cfg, 9990, 4))


if __name__ == "__main__":
    unittest.main()
