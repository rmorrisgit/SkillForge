"""Optional curriculum starts (skillforge/curriculum.py): off by default with every config and hash unchanged; training-only; reproducible."""
import unittest

import numpy as np

from skillforge import config as C
from skillforge import curriculum, snapshots
from skillforge.envs import make_env, make_training_env
from skillforge.evaluate import close_all, make_eval_envs

ON = ["curriculum.enabled=true", "curriculum.pool_games=6", "train.n_envs=2"]


def cfg(sets=()):
    return C.load_config(None, list(sets))


class CurriculumConfig(unittest.TestCase):
    def test_absent_or_disabled_leaves_the_configuration_and_hashes_unchanged(self):
        base = cfg()
        self.assertNotIn("curriculum", base)
        off = cfg(["curriculum.enabled=false", "curriculum.probability=0.9"])
        self.assertEqual(off, base)
        self.assertEqual(C.training_hash(off), C.training_hash(base))

    def test_enabled_records_every_setting_and_changes_only_the_training_hash(self):
        on = cfg(ON)
        self.assertEqual(set(on["curriculum"]), set(curriculum.DEFAULTS))
        self.assertTrue(on["curriculum"]["enabled"])
        plain = cfg(["train.n_envs=2"])
        self.assertNotEqual(C.training_hash(on), C.training_hash(plain))
        self.assertEqual(C.eval_hash(on), C.eval_hash(plain))

    def test_invalid_settings_are_refused(self):
        for bad in (["curriculum.enabled=true", "curriculum.probability=1.5"], ["curriculum.enabled=true", "curriculum.nope=1"],
                    ["curriculum.enabled=1"], ["curriculum.enabled=true", "curriculum.weight_early=0", "curriculum.weight_mid=0",
                                               "curriculum.weight_late=0", "curriculum.weight_later=0"]):
            with self.assertRaises(C.ConfigError, msg=bad):
                cfg(bad)


class CurriculumStates(unittest.TestCase):
    def setUp(self):
        self.c = cfg(ON)

    def test_pool_is_reproducible_and_covers_every_stage_and_later_levels(self):
        a = curriculum.summary(self.c["curriculum"], 4)
        curriculum._pool.cache_clear()
        b = curriculum.summary(self.c["curriculum"], 4)
        self.assertEqual(a, b)
        self.assertTrue(all(n > 0 for n in a["per_stage"].values()), a["per_stage"])
        self.assertTrue({"2", "3"} <= set(a["per_level"]), a["per_level"])
        self.assertTrue(max(map(int, a["per_level"])) <= 4)
        self.assertGreater(len(a["per_lives"]), 1, a["per_lives"])

    def test_training_starts_vary_are_reproducible_and_rewards_start_from_the_restored_state(self):
        def starts(c):
            venv = make_training_env(c)
            venv.seed(7)
            venv.reset()
            out = []
            for e in venv.venv.envs:
                for _ in range(6):
                    _, info = e.reset()
                    out.append((info["curriculum_start"], info["level"], info["dots_eaten"], info["lives"]))
                    _, _, _, _, step = e.step(0)
                    self.assertLessEqual(step["reward_terms"]["pellet"], 2)          # measured from the restored state, not from a fresh game
            venv.close()
            return out
        c = cfg(ON + ["curriculum.probability=1.0"])
        a, b = starts(c), starts(c)
        self.assertEqual(a, b)
        self.assertNotIn("fresh", {s for s, *_ in a})
        self.assertGreater(len({s for s, *_ in a}), 1)

    def test_evaluation_and_plain_envs_always_start_a_fresh_level_one_game(self):
        c = cfg(ON + ["curriculum.probability=1.0"])
        envs = make_eval_envs(c)
        try:
            for s in c["eval"]["suites"]:
                venv = envs[s["name"]]
                for seed in (3, 4, 5):
                    venv.seed(seed)
                    venv.reset()
                    info = venv.reset_infos[0]
                    self.assertNotIn("curriculum_start", info)
                    self.assertEqual(info["level"], 0)
                    if s["noop_max"] == 0:
                        self.assertEqual((info["dots_eaten"], info["lives"]), (0, 3))
                self.assertNotIn("CurriculumStart", repr(venv.envs[0]))
        finally:
            close_all(envs)

    def test_wrapped_snapshots_accept_the_curriculum_wrapper(self):
        env = make_env(cfg(ON + ["curriculum.probability=1.0"]), curriculum=True)
        env.reset(seed=1)
        for _ in range(5):
            env.step(0)
        snap = snapshots.capture(env)
        h = env.unwrapped.state_hash()
        for _ in range(5):
            env.step(3)
        snapshots.restore(env, snap)
        self.assertEqual(env.unwrapped.state_hash(), h)
        env.close()


if __name__ == "__main__":
    unittest.main()
