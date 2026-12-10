"""Bounded forward simulation (skillforge/forward.py) and its Pac-Man model (skillforge/adapters/pacman_forward.py).

The generic part is tested on a toy environment with no game in it, which is the transferability claim in code: lookahead, choose, tree_search and budgets need only a ForwardModel."""
import os
import unittest

import numpy as np

from skillforge import forward as fw
from tests.helpers import require_snapshot_library, use_native_library

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class Toy(fw.ForwardModel):
    """A one-dimensional walk: the state is a position, actions 0 (stay), 1 (left), 2 (right); position -3 is a trap that ends the branch, +5 is a prize."""
    n_actions, neutral_action = 3, 0

    def __init__(self):
        self.pos, self.rec, self.live = 0, None, 0
        self.loads = 0

    def _new(self):
        return {"steps": 0, "trap": 0, "prize": 0, "max_pos": self.pos, "done": False}

    def load(self, state):
        self.loads += 1
        if isinstance(state, tuple):
            self.pos, rec = state[0], dict(state[1])
            self.rec = rec
        else:
            self.pos = state
            self.rec = self._new()

    def save(self):
        return self.pos, dict(self.rec)

    def candidates(self):
        return [0, 1, 2]

    def step(self, action):
        if self.rec["done"]:
            return True
        if action not in (0, 1, 2):
            raise ValueError("bad action")
        self.pos += {0: 0, 1: -1, 2: 1}[action]
        self.rec["steps"] += 1
        self.rec["max_pos"] = max(self.rec["max_pos"], self.pos)
        self.rec["trap"] |= self.pos == -3
        self.rec["prize"] |= self.pos == 5
        self.rec["done"] = bool(self.rec["trap"])
        return self.rec["done"]

    def outcome(self):
        return {k: int(v) for k, v in self.rec.items()}

    def observe(self):
        return self.pos

    def controller_action(self):
        return 2


class GenericTests(unittest.TestCase):
    def test_lookahead_is_deterministic_and_uses_the_continuation(self):
        m = Toy()
        a = fw.lookahead(m, 0, fw.Controller(), fw.Budget(horizon=6, max_steps=100))
        b = fw.lookahead(m, 0, fw.Controller(), fw.Budget(horizon=6, max_steps=100))
        self.assertEqual([(o.action, o.facts) for o in a], [(o.action, o.facts) for o in b])
        self.assertEqual([o.action for o in a], [0, 1, 2])
        self.assertEqual([o.facts["max_pos"] for o in a], [5, 4, 6])          # stay then run right 5 steps; left then 5 right; right then 5 right
        self.assertTrue(all(o.facts["steps"] == 6 for o in a))
        h = fw.lookahead(m, 0, fw.Heading(), fw.Budget(horizon=6, max_steps=100))
        self.assertEqual([o.facts["max_pos"] for o in h], [0, 0, 1])

    def test_a_threshold_event_ends_the_branch(self):
        m = Toy()
        out = fw.lookahead(m, -2, fw.Sequence([1, 1, 1]), fw.Budget(horizon=10, max_steps=100), candidates=[1])
        self.assertTrue(out[0].terminal)
        self.assertEqual((out[0].steps, out[0].facts["trap"]), (1, 1))

    def test_budget_is_enforced_before_any_simulation(self):
        m = Toy()
        with self.assertRaises(fw.BudgetExceeded):
            fw.lookahead(m, 0, fw.Heading(), fw.Budget(horizon=50, max_steps=100))
        self.assertEqual(m.loads, 1)                                           # only the candidate enumeration touched the model

    def test_choose_is_deterministic_with_ties(self):
        outs = [fw.Outcome(a, {"v": v}, 1, False) for a, v in ((0, 2.0), (1, 5.0), (2, 5.0))]
        self.assertEqual(fw.choose(outs, lambda f: f["v"])[0], 1)             # the earlier of equal scores
        self.assertEqual(fw.choose(outs, lambda f: -f["v"])[0], 0)

    def test_sequence_continuation_plays_its_actions_then_the_fallback(self):
        m = Toy()
        m.load(0)
        c = fw.Sequence([2, 2], then=fw.Heading())
        self.assertEqual([c(m) for _ in range(4)], [2, 2, 0, 0])
        c.reset()
        self.assertEqual(c(m), 2)

    def test_tree_search_finds_a_two_step_plan_and_respects_the_budget(self):
        m = Toy()
        score = lambda f: 100 * f["prize"] - 1000 * f["trap"] + f["max_pos"]
        best, leaves, spent, truncated = fw.tree_search(m, 4, fw.Controller(), score, depth=2, width=3, budget=fw.Budget(horizon=4, max_steps=100))
        self.assertEqual(best, 2)                                              # at 4, moving right reaches the prize
        self.assertFalse(truncated)
        self.assertLessEqual(spent, 100)
        best2, _, spent2, truncated2 = fw.tree_search(m, 4, fw.Controller(), score, depth=2, width=3, budget=fw.Budget(horizon=4, max_steps=5))
        self.assertTrue(truncated2)
        self.assertLessEqual(spent2, 5)

    def test_tree_search_facts_are_cumulative_along_the_path(self):
        m = Toy()
        # every path of length `horizon` has taken `horizon` steps in total: if the record restarted when a node was loaded, the leaf scores would be smaller
        best, leaves, spent, truncated = fw.tree_search(m, 4, fw.Heading(), lambda f: f["steps"], depth=3, width=27, budget=fw.Budget(horizon=5, max_steps=1000))
        self.assertEqual(set(leaves), {0, 1, 2})
        self.assertEqual(set(leaves.values()), {5.0})
        self.assertFalse(truncated)
        self.assertEqual(spent, 3 + 9 + 27 + 27 * 2)                            # level sizes, then two continuation steps per survivor

    def test_predictive_capability_returns_none_when_it_does_not_apply(self):
        m = Toy()
        cap = fw.PredictiveCapability("c", lambda f: f["max_pos"], fw.Controller(), fw.Budget(horizon=5, max_steps=50), applies=lambda outs: False)
        self.assertEqual(cap.recommend(m, 0), (None, []))
        cap = fw.PredictiveCapability("c", lambda f: f["max_pos"], fw.Controller(), fw.Budget(horizon=5, max_steps=50))
        self.assertEqual(cap.recommend(m, 0)[0], 2)

    def test_the_generic_module_has_no_game_vocabulary(self):
        text = open(os.path.join(ROOT, "skillforge", "forward.py"), encoding="utf-8").read().lower()
        for word in ("ghost", "pellet", "pacman", "pac-man", "maze", "frightened", "lives"):
            self.assertNotIn(word, text)


class PacmanForwardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = require_snapshot_library()
        cls._ctx = use_native_library(cls.lib)
        cls._ctx.__enter__()
        from pacman_gym import PacmanEnv
        from skillforge.adapters.pacman_forward import PacmanForward
        cls.live = PacmanEnv(frame_skip=4)
        cls.live.reset()
        rng = np.random.default_rng(0)
        cls.snaps = []
        for t in range(500):
            cls.live.step(cls.live.baseline_action() if rng.random() > 0.15 else int(rng.integers(0, 5)))
            if t % 20 == 10:
                cls.snaps.append(cls.live.save_state())
        cls.model = PacmanForward()

    @classmethod
    def tearDownClass(cls):
        cls.model.close()
        cls.live.close()
        cls._ctx.__exit__(None, None, None)

    def test_lookahead_does_not_mutate_the_live_game_and_is_reproducible(self):
        d = self.live.state_hash()
        s = self.snaps[5]
        a = fw.lookahead(self.model, s, fw.Controller(), fw.Budget(horizon=15, max_steps=200))
        b = fw.lookahead(self.model, s, fw.Controller(), fw.Budget(horizon=15, max_steps=200))
        self.assertEqual(self.live.state_hash(), d)
        self.assertEqual([(o.action, o.facts) for o in a], [(o.action, o.facts) for o in b])
        self.assertGreaterEqual(len(a), 3)

    def test_facts_match_a_plain_replay_of_the_same_branch(self):
        from pacman_gym import PacmanEnv
        s = self.snaps[7]
        outs = fw.lookahead(self.model, s, fw.Controller(), fw.Budget(horizon=12, max_steps=200))
        ref = PacmanEnv(frame_skip=4)
        try:
            for o in outs:
                ref.restore_state(s)
                info0 = ref._get_info()
                _, _, term, _, info = ref.step(o.action)
                n = 1
                while not (term or info["lives"] < info0["lives"]) and n < 12:
                    _, _, term, _, info = ref.step(ref.baseline_action())
                    n += 1
                self.assertEqual(o.steps, n)
                self.assertEqual(o.facts["pellets_eaten"], info["dots_eaten"] - info0["dots_eaten"] + 244 * (info["level"] - info0["level"]))
                self.assertEqual(o.facts["lives_lost"], max(info0["lives"] - info["lives"], 0))
                self.assertEqual(o.facts["score_delta"], info["score"] - info0["score"])
        finally:
            ref.close()
        self.model.load(s)
        self.assertEqual([o.action for o in outs], self.model.candidates())
    def test_a_branch_ends_at_the_first_life_lost(self):
        # find a snapshot from which the controller loses a life quickly, by trying heading continuation from many states
        found = None
        for s in self.snaps:
            for o in fw.lookahead(self.model, s, fw.Heading(), fw.Budget(horizon=40, max_steps=400)):
                if o.facts["died"]:
                    found = o
                    break
            if found:
                break
        if found is None:
            self.skipTest("no death within 40 heading steps from the recorded states")
        self.assertTrue(found.terminal)
        self.assertEqual(found.facts["lives_lost"], 1)
        self.assertLess(found.steps, 40)

    def test_invalid_actions_are_rejected(self):
        self.model.load(self.snaps[2])
        with self.assertRaises(ValueError):
            self.model.step(7)
        with self.assertRaises(ValueError):
            self.model.step(-1)

    def test_tree_search_depth_one_equals_flat_lookahead_ranking(self):
        s = self.snaps[9]
        score = lambda f: 1000 * (1 - f["lives_lost"]) + f["pellets_eaten"] + min(f["min_threat_distance"], 20)
        outs = fw.lookahead(self.model, s, fw.Controller(), fw.Budget(horizon=10, max_steps=200))
        flat = {o.action: score(o.facts) for o in outs}
        best, leaves, spent, truncated = fw.tree_search(self.model, s, fw.Controller(), score, depth=1, width=5, budget=fw.Budget(horizon=10, max_steps=200))
        self.assertEqual(leaves, flat)
        self.assertEqual(best, max(flat, key=lambda k: (flat[k], -k)))
        self.assertFalse(truncated)

    def test_skill_continuation_and_external_policy_are_pluggable(self):
        from skillforge.adapters.pacman_forward import SkillContinuation
        from skillforge.skills.runtime import compile_skill
        skill = compile_skill("def skill(state):\n    return None\n")
        out = fw.lookahead(self.model, self.snaps[3], SkillContinuation(skill, fw.Controller(), name="never"), fw.Budget(horizon=8, max_steps=100))
        ref = fw.lookahead(self.model, self.snaps[3], fw.Controller(), fw.Budget(horizon=8, max_steps=100))
        self.assertEqual([o.facts for o in out], [o.facts for o in ref])          # a skill that never applies leaves the fallback in charge
        calls = []
        ext = fw.External(lambda raw: (calls.append(1), 0)[1], name="stay")
        fw.lookahead(self.model, self.snaps[3], ext, fw.Budget(horizon=5, max_steps=100))
        self.assertGreater(len(calls), 0)

    def test_distance_matrix_is_symmetric_and_agrees_with_the_graph(self):
        from skillforge.adapters.pacman_forward import distance_matrix
        from skillforge.skills.maze import blocked_bytes, graph_for
        self.model.load(self.snaps[0])
        tiles = np.ctypeslib.as_array(self.model._o.tiles)
        D = distance_matrix(blocked_bytes(tiles))
        self.assertTrue(np.array_equal(D, D.T))
        g = graph_for(blocked_bytes(tiles))
        for s in (29, 200, 450):
            if not g.blocked[s]:
                self.assertEqual(list(D[s]), g.bfs([s])[0])

    def test_steps_are_counted_for_budgeting(self):
        before = self.model.steps_simulated
        fw.lookahead(self.model, self.snaps[4], fw.Heading(), fw.Budget(horizon=5, max_steps=100))
        used = self.model.steps_simulated - before
        self.assertGreater(used, 0)
        self.assertLessEqual(used, 5 * 5)


if __name__ == "__main__":
    unittest.main()
