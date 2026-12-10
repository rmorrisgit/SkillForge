"""Native snapshots (pacman_core.c pm_save / pm_restore, PacmanEnv.save_state / restore_state / fork): exact, independent, repeatable, non-mutating."""
import unittest

import numpy as np

from tests.helpers import needs_native


def _same_step(a, b):
    (oa, ra, ta, ua, ia), (ob, rb, tb, ub, ib) = a, b
    return all(np.array_equal(oa[k], ob[k]) for k in oa) and (ra, ta, ua, ia) == (rb, tb, ub, ib)


def _play(env, actions):
    return [(env.step(a), env.timers(), env.baseline_action()) for a in actions]


def _equal_runs(x, y):
    return len(x) == len(y) and all(_same_step(s1, s2) and t1 == t2 and b1 == b2 for (s1, t1, b1), (s2, t2, b2) in zip(x, y))


@needs_native
class SnapshotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from pacman_gym import PacmanEnv
        cls.PacmanEnv = PacmanEnv

    def setUp(self):
        self.envs = []

    def tearDown(self):
        for e in self.envs:
            e.close()

    def env(self):
        e = self.PacmanEnv()
        self.envs.append(e)
        return e

    def advance(self, env, steps, seed=0, eps=0.2):
        """Controller play with seeded noise (reaches ghosts, pellets, deaths)."""
        rng = np.random.default_rng(seed)
        env.reset()
        for _ in range(steps):
            a = env.baseline_action() if rng.random() > eps else int(rng.integers(0, 5))
            if env.step(a)[2]:
                env.reset()

    def test_restore_reproduces_the_future_exactly(self):
        a = self.env()
        self.advance(a, 400, seed=1)
        snap, h, hf = a.save_state(), a.state_hash(), a.state_hash(full=True)
        actions = [int(x) for x in np.random.default_rng(2).integers(0, 5, 600)]
        first = _play(a, actions)
        self.assertNotEqual(a.state_hash(), h)
        a.restore_state(snap)
        self.assertEqual((a.state_hash(), a.state_hash(full=True)), (h, hf))       # the WHOLE native struct is back, not just the copied regions
        self.assertTrue(_equal_runs(first, _play(a, actions)))

    def test_independent_instance_continues_identically_after_the_source_is_closed(self):
        a = self.env()
        self.advance(a, 700, seed=3)
        b = a.fork()
        self.envs.append(b)
        self.assertEqual(a.state_hash(full=True), b.state_hash(full=True))
        actions = [int(x) for x in np.random.default_rng(4).integers(0, 5, 400)]
        ra = _play(a, actions)
        snap = b.save_state()
        a.close()
        self.envs.remove(a)
        rb = _play(b, actions)                                         # b must not depend on a's library image (sound callback pointers are rebased)
        self.assertTrue(_equal_runs(ra, rb))
        c = self.env()
        c.restore_state(snap)
        self.assertEqual(snap, c.save_state())                         # a snapshot restored into a fresh instance saves back to the same bytes

    def test_repeated_branching_from_one_state(self):
        a, b = self.env(), self.env()
        self.advance(a, 300, seed=5)
        snap = a.save_state()
        copy_before = bytes(snap.data)
        outcomes = {}
        for branch in range(12):
            act = branch % 5
            b.restore_state(snap)
            outcomes.setdefault(act, []).append([b.step(act)[0]["pacman"].tolist() for _ in range(30)] + [b.state_hash()])
        for act, runs in outcomes.items():
            self.assertTrue(all(r == runs[0] for r in runs), f"branches with action {act} differ")
        self.assertGreater(len({str(r[0]) for r in outcomes.values()}), 1)                     # different actions do lead to different futures
        self.assertEqual(snap.data, copy_before)                                                # restoring never changes a snapshot

    def test_rng_timers_and_frightened_ghosts_are_preserved(self):
        a, b = self.env(), self.env()
        a.reset()
        frightened_seen = False
        for step in range(6000):                                       # the controller eats a power pellet within the first level
            a.step(a.baseline_action())
            if any(t > 0 for t in a.timers()[:4]):
                frightened_seen = True
                break
        self.assertTrue(frightened_seen)
        snap = a.save_state()
        b.restore_state(snap)
        self.assertEqual(a.timers(), b.timers())
        acts = [int(x) for x in np.random.default_rng(6).integers(0, 5, 250)]
        ra, rb = _play(a, acts), _play(b, acts)                        # frightened ghosts pick random targets from the engine's xorshift RNG
        self.assertTrue(_equal_runs(ra, rb))

    def test_through_deaths_level_and_game_over(self):
        a, b = self.env(), self.env()
        a.reset()
        b.restore_state(a.save_state())
        rng = np.random.default_rng(8)
        lives = []
        for _ in range(20000):
            act = a.baseline_action() if rng.random() > 0.5 else int(rng.integers(0, 5))
            sa, sb = a.step(act), b.step(act)
            self.assertTrue(_same_step(sa, sb))
            lives.append(sa[4]["lives"])
            if sa[2]:
                break
        self.assertTrue(sa[2], "the noisy controller should lose the game")
        self.assertGreater(len(set(lives)), 2)
        self.assertEqual(a.state_hash(full=True), b.state_hash(full=True))

    def test_simulating_on_a_fork_never_touches_the_live_env(self):
        live = self.env()
        self.advance(live, 500, seed=9)
        h, obs_before = live.state_hash(full=True), live.save_state()
        sim = live.fork()
        self.envs.append(sim)
        for _ in range(5):
            sim.restore_state(obs_before)
            for _ in range(80):
                sim.step(int(np.random.default_rng(10).integers(0, 5)))
        self.assertEqual(live.state_hash(full=True), h)
        self.assertEqual(live.save_state(), obs_before)

    def test_round_trips_do_not_change_play(self):
        """Saving and restoring at every step (what a planner does) leaves the trajectory identical to plain play: compatibility with training."""
        a, b = self.env(), self.env()
        a.reset(), b.reset()
        acts = [int(x) for x in np.random.default_rng(11).integers(0, 5, 1500)]
        for x in acts:
            b.restore_state(b.save_state())
            sa, sb = a.step(x), b.step(x)
            self.assertTrue(_same_step(sa, sb))
            if sa[2]:
                break

    def test_rewards_after_restore_match_the_original(self):
        a, b = self.env(), self.env()
        self.advance(a, 250, seed=12)
        b.restore_state(a.save_state())
        acts = [a.baseline_action()] + [3] * 40
        self.assertEqual([a.step(x)[1] for x in acts], [b.step(x)[1] for x in acts])

    def test_bad_snapshot_is_refused(self):
        from pacman_gym import Snapshot
        a = self.env()
        a.reset()
        with self.assertRaises(ValueError):
            a.restore_state(Snapshot(b"\0" * 10, 0, 4))


if __name__ == "__main__":
    unittest.main()
