"""The predictive-headroom machinery: lockstep simulation equals the tested lookahead, batched policies equal sequential ones, and the analysis recovers known answers from synthetic tables."""
import argparse
import json
import os
import tempfile
import unittest

import numpy as np

from diagnostics import predictive_headroom as ph
from skillforge import forward as fw
from tests.helpers import require_snapshot_library, use_native_library

FACT = dict(steps=10, ticks=40, lives_lost=0, died=0, game_over=0, pellets_eaten=5, power_pellets_eaten=0, ghosts_eaten=0, score_delta=0, level_cleared=0, pellets_remaining=100,
            min_threat_distance=9, min_threat_step=0, end_threat_distance=9, threats_within_6_end=0, end_pellet_distance=3, frightened_left_end=0, safe_exits_end=1,
            power_pellets_remaining=2, end_power_pellet_distance=10)


class StubPpo:
    """A batch policy that always plays action 3, to compare the lockstep batch path with the sequential External continuation."""
    mask = staticmethod(lambda raw, mode: np.ones(5, bool))

    def batch(self, raws):
        return [3] * len(raws)


class LockstepTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = require_snapshot_library()
        cls._ctx = use_native_library(cls.lib)
        cls._ctx.__enter__()
        from pacman_gym import PacmanEnv
        from skillforge.adapters.pacman_forward import PacmanForward
        cls.live = PacmanEnv(frame_skip=4)
        cls.live.reset()
        cls.snaps = []
        rng = np.random.default_rng(1)
        for t in range(400):
            cls.live.step(cls.live.baseline_action() if rng.random() > 0.1 else int(rng.integers(0, 5)))
            if t % 40 == 20:
                cls.snaps.append(cls.live.save_state())
        cls.models = [PacmanForward() for _ in range(5)]
        cls.single = PacmanForward()

    @classmethod
    def tearDownClass(cls):
        for m in cls.models + [cls.single]:
            m.close()
        cls.live.close()
        cls._ctx.__exit__(None, None, None)

    def test_lockstep_equals_the_generic_lookahead_for_scripted_continuations(self):
        for snap in self.snaps[:4]:
            for cont, c in (("heading", fw.Heading()), ("controller", fw.Controller())):
                self.models[0].load(snap)
                cands = self.models[0].candidates()
                got = ph.rollout_lockstep(self.models, snap, cands, cont, (10, 20), None)
                want = fw.lookahead(self.single, snap, c, fw.Budget(horizon=20, max_steps=1000))
                for g, o in zip(got, want):
                    self.assertEqual(g[20], o.facts)

    def test_checkpoints_are_prefixes_of_one_trajectory(self):
        snap = self.snaps[2]
        self.models[0].load(snap)
        cands = self.models[0].candidates()
        both = ph.rollout_lockstep(self.models, snap, cands, "controller", (10, 40), None)
        ten = ph.rollout_lockstep(self.models, snap, cands, "controller", (10,), None)
        for a, b in zip(both, ten):
            self.assertEqual(a[10], b[10])

    def test_the_batch_policy_path_equals_a_sequential_external_continuation(self):
        snap = self.snaps[3]
        self.models[0].load(snap)
        cands = self.models[0].candidates()
        got = ph.rollout_lockstep(self.models, snap, cands, "ppo", (15,), StubPpo())
        want = fw.lookahead(self.single, snap, fw.External(lambda raw: 3, "stub"), fw.Budget(horizon=15, max_steps=1000))
        for g, o in zip(got, want):
            self.assertEqual(g[15], o.facts)

    def test_noisy_futures_are_reproducible_and_depend_on_the_key(self):
        snap = self.snaps[1]
        self.models[0].load(snap)
        cands = self.models[0].candidates()
        run = lambda key: ph.rollout_lockstep(self.models, snap, cands, "ppo", (40,), StubPpo(), rng_key=key, eps=0.5)
        a, b, c = run((1, 2)), run((1, 2)), run((9, 9))
        self.assertEqual([x[40] for x in a], [x[40] for x in b])
        self.assertNotEqual([x[40] for x in a], [x[40] for x in c])

    def test_finished_branches_keep_their_final_facts(self):
        for snap in self.snaps:
            self.models[0].load(snap)
            cands = self.models[0].candidates()
            res = ph.rollout_lockstep(self.models, snap, cands, "heading", (10, 40), None)
            for r in res:
                if r[10]["died"]:
                    self.assertEqual(r[10], r[40])


def synthetic_pool(seed, n=6, deadly_is_ppo=True):
    states = []
    for i in range(n):
        legal = [1, 2, 3, 4]
        ppo, deadly = (2, 2) if deadly_is_ppo else (2, 4)
        tabs = {}
        for cont, checks in ph.CHECKS.items():
            tabs[cont] = {}
            for act in legal:
                f = dict(FACT, **({"died": 1, "lives_lost": 1, "steps": 7} if act == deadly else {}))
                tabs[cont][str(act)] = {str(T): f for T in checks}
        caps = {c: {"action": None, "steps": 0, "error": None} for c in list(ph.CAP_NAMES) + ["flee_within_3"]}
        caps["flee_within_3"]["action"] = 3                               # a capability that applies and picks a safe action
        trees = {f"{k}|{s}": {"action": 3, "steps": 10, "truncated": False} for k in ph.TREE for s in ("safety", "balanced")}
        states.append({"index": i, "episode": 0, "legal": legal, "ppo_action": ppo, "controller_action": 1, "circumstance": {"threat_distance": 2 + i, "threats_within_6": 0,
                       "power_pellets": 2, "frightened_left": 0, "pellets": 100}, "tables": tabs, "caps": caps, "trees": trees})
    return {"seed": seed, "states": states}


class AnalysisTests(unittest.TestCase):
    def run_analysis(self, pools):
        with tempfile.TemporaryDirectory() as d:
            for seed, p in pools.items():
                json.dump(p, open(os.path.join(d, f"pool_{seed}.json"), "w"))
            out = os.path.join(d, "summary.json")
            import contextlib
            import io
            with contextlib.redirect_stdout(io.StringIO()):
                ph.analyse(argparse.Namespace(seeds=list(pools), select_on=None, dir=d, out=out))
            return json.load(open(out))

    def test_known_answers_on_synthetic_tables(self):
        s = self.run_analysis({1: synthetic_pool(1), 2: synthetic_pool(2)})
        ev = s["eval"]["ppo|T240"]
        self.assertEqual(ev["ppo"]["life_loss_rate"], 1.0)                                   # the PPO action is the deadly one in every state
        self.assertEqual(ev["oracle_same_future"]["life_loss_rate"], 0.0)
        self.assertAlmostEqual(ev["random_legal"]["life_loss_rate"], 0.25)                   # one of four legal actions is deadly: exact expectation, not a sample
        self.assertEqual(ev["cap:margin_escape"]["life_loss_rate"], 1.0)                      # a capability that never applies leaves the PPO action in charge
        self.assertEqual(ev["cap:flee_within_3"]["life_loss_rate"], 0.0)
        self.assertEqual(ev["look:controller|h20|safety"]["life_loss_rate"], 0.0)             # the safety score sees the death and avoids it
        self.assertEqual(ev["ppo"]["life_loss_reduction_vs_ppo"], [0.0, 0.0, 0.0])
        self.assertEqual(ev["oracle_same_future"]["life_loss_reduction_vs_ppo"][0], 1.0)
        self.assertEqual(ev["oracle_same_future"]["pools_improving"], 2)

    def test_availability_deviation_and_advice_quality(self):
        s = self.run_analysis({1: synthetic_pool(1)})
        self.assertEqual(s["profile"]["cap:margin_escape"]["availability"], 0.0)
        self.assertEqual(s["profile"]["cap:flee_within_3"]["availability"], 1.0)
        self.assertEqual(s["profile"]["cap:flee_within_3"]["differs_from_ppo_when_available"], 1.0)
        self.assertEqual(s["advice_quality"]["ppo"]["optimal_rate"], 0.0)                    # the PPO action is the only bad one
        self.assertEqual(s["advice_quality"]["cap:flee_within_3"]["optimal_rate"], 1.0)
        self.assertAlmostEqual(s["advice_quality"]["random_legal"]["optimal_rate"], 0.75)

    def test_selection_uses_one_pool_and_confirms_on_the_others(self):
        s = self.run_analysis({1: synthetic_pool(1), 2: synthetic_pool(2), 3: synthetic_pool(3)})
        self.assertEqual(s["selection"]["selected_on"], 1)
        self.assertEqual(s["selection"]["confirmed_on"], [2, 3])
        self.assertTrue(all(t["confirmation_pools"]["n"] == 12 for t in s["selection"]["top"]))

    def test_deduplication_groups_identical_behaviours(self):
        s = self.run_analysis({1: synthetic_pool(1)})
        d = s["deduplication"]
        self.assertLess(d["distinct_behaviours"], d["look_choosers"])                          # on these tables many scores pick the same actions
        self.assertGreaterEqual(d["largest_group"], 2)

    def test_bootstrap_and_ordering_helpers(self):
        b = ph.bootstrap([1.0] * 10)
        self.assertEqual(b, [1.0, 1.0, 1.0])
        m, lo, hi = ph.bootstrap(np.r_[np.ones(50), np.zeros(50)])
        self.assertTrue(lo < m < hi and abs(m - 0.5) < 1e-9)
        self.assertIsNone(ph.bootstrap([]))
        self.assertEqual(ph.bootstrap_clusters([1.0] * 6, ["a", "a", "b", "b", "c", "c"]), [1.0, 1.0, 1.0])
        self.assertIsNone(ph.bootstrap_clusters([], []))
        # games are resampled as units: two games with opposite results give a wide interval even though there are many states
        wide = ph.bootstrap_clusters([1.0] * 50 + [0.0] * 50, ["a"] * 50 + ["b"] * 50)
        narrow = ph.bootstrap(np.r_[np.ones(50), np.zeros(50)])
        self.assertEqual(wide[0], 0.5)
        self.assertGreater(wide[2] - wide[1], narrow[2] - narrow[1])
        alive, dead = dict(FACT), dict(FACT, died=1)
        self.assertGreater(ph.lex_key(alive), ph.lex_key(dead))
        self.assertGreater(ph.lex_key(dict(alive, level_cleared=1)), ph.lex_key(dict(alive, pellets_eaten=99)))
        self.assertGreater(ph.lex_key(dict(alive, pellets_eaten=6)), ph.lex_key(alive))


if __name__ == "__main__":
    unittest.main()
