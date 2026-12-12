"""Experimental predictive planner: planning never changes the live game, decisions are deterministic, objective estimates stay inspectable."""
import unittest

from pacman_gym import PacmanEnv
from skillforge.planner import COMPONENTS, Planner


def game(settings, steps=300):
    env = PacmanEnv(frame_skip=4)
    env.reset()
    p = Planner(env, settings)
    acts = []
    for _ in range(steps):
        before = env.state_hash(full=True)
        a = p.decide()
        self_check = env.state_hash(full=True) == before
        acts.append((a, self_check))
        _, _, over, _, _ = env.step(a)
        if over:
            break
    out = (acts, dict(p.stats), p.last_decision)
    p.close(); env.close()
    return out


class PlannerTest(unittest.TestCase):
    def test_planning_leaves_the_live_game_untouched_and_is_deterministic(self):
        a1, s1, last = game({})
        a2, _, _ = game({})
        self.assertTrue(all(ok for _, ok in a1))
        self.assertEqual([a for a, _ in a1], [a for a, _ in a2])
        self.assertGreater(s1["decisions"], 0)
        self.assertLess(s1["decisions"], s1["steps"])                 # event-driven replanning, not every step
        self.assertTrue(all(set(c["components"]) == set(COMPONENTS) for c in last["candidates"]))

    def test_depth_one_simulates_less(self):
        _, s2, _ = game({"depth": 2}, 120)
        _, s1, _ = game({"depth": 1}, 120)
        self.assertLess(s1["sim_steps"] / s1["decisions"], s2["sim_steps"] / s2["decisions"])


class WarmStartConfig(unittest.TestCase):
    def test_init_model_is_optional_and_hashed_by_content(self):
        import os, tempfile
        from skillforge import config as C
        base = C.load_config(None, [])
        self.assertNotIn("init_model", base["train"])
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "m.zip").replace("\\", "/")
            open(p, "wb").write(b"weights")
            a = C.load_config(None, [f'train.init_model="{p}"'])
            self.assertNotEqual(C.training_hash(a), C.training_hash(base))
            q = os.path.join(d, "copy.zip").replace("\\", "/")
            open(q, "wb").write(b"weights")
            self.assertEqual(C.training_hash(a), C.training_hash(C.load_config(None, [f'train.init_model="{q}"'])))


if __name__ == "__main__":
    unittest.main()
