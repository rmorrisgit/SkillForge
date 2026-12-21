"""Native state snapshots (pacman_gym/pacman_core.c) and wrapped-environment snapshots (skillforge/snapshots.py).

The tests use a PRIVATE build of the current pacman_core.c (tests/helpers.snapshot_library); the shared pacman_gym/pacman_core.dll is never rebuilt."""
import os
import subprocess
import sys
import tempfile
import unittest

import gymnasium as gym
import numpy as np

import pacman_gym.env as pgenv
from pacman_gym import PacmanEnv
from pacman_gym.build import LIB as SHARED_LIB
from skillforge import config as C
from skillforge import snapshots as snaps
from tests.helpers import NATIVE, _zig_paths, require_snapshot_library, use_native_library, zig_test_env

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# The native snapshot format is pacman_core.c's (pm_save / pm_restore, PacmanEnv.save_state / restore_state); these tests use only its API.


def wasm_exports(data):
    """Names in the export section of a wasm binary (minimal LEB128 parser)."""
    def leb(i):
        v = s = 0
        while True:
            b = data[i]
            i += 1
            v |= (b & 0x7F) << s
            s += 7
            if not b & 0x80:
                return v, i
    i = 8
    while i < len(data):
        sid = data[i]
        size, i = leb(i + 1)
        if sid == 7:
            n, j = leb(i)
            names = []
            for _ in range(n):
                ln, j = leb(j)
                names.append(data[j:j + ln].decode())
                j += ln + 1
                _, j = leb(j)
            return names
        i += size
    return []


def same_step(a, b):
    obs_a, r_a, t_a, i_a = a[:4]
    obs_b, r_b, t_b, i_b = b[:4]
    return (all(np.array_equal(obs_a[k], obs_b[k]) for k in obs_a) and r_a == r_b and t_a == t_b and i_a == i_b)


def record(env, seed, max_steps=1500, eps=0.15):
    """A game played by the pathfinding controller with random deviations; a snapshot and a digest before every step and after the last."""
    rng = np.random.default_rng(seed)
    env.reset()
    rec = {"acts": [], "steps": [], "snaps": [env.save_state()], "digs": [env.state_hash()]}
    for _ in range(max_steps):
        a = env.baseline_action() if rng.random() > eps else int(rng.integers(0, 5))
        obs, r, term, trunc, info = env.step(a)
        rec["acts"].append(a)
        rec["steps"].append((obs, r, term, info))
        rec["snaps"].append(env.save_state())
        rec["digs"].append(env.state_hash())
        if term:
            break
    return rec


def replay_from(env, rec, k, n):
    """Restore snapshot k and play the recorded actions k..k+n; returns the per-step results and digests."""
    env.restore_state(rec["snaps"][k])
    out = []
    for a in rec["acts"][k:k + n]:
        obs, r, term, trunc, info = env.step(a)
        out.append((obs, r, term, info, env.state_hash()))
    return out


class SnapBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = require_snapshot_library()
        cls._ctx = use_native_library(cls.lib)
        cls._ctx.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls._ctx.__exit__(None, None, None)


class NativeSnapshotTests(SnapBase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.env = PacmanEnv(frame_skip=4)
        cls.rec = record(cls.env, seed=0)
        cls.other = PacmanEnv(frame_skip=4)                      # a second, independent library instance

    @classmethod
    def tearDownClass(cls):
        cls.env.close()
        cls.other.close()
        super().tearDownClass()

    def check_window(self, k, n, env=None):
        env = env or self.other
        got = replay_from(env, self.rec, k, n)
        self.assertEqual(len(got), min(n, len(self.rec["acts"]) - k))
        for i, g in enumerate(got):
            self.assertTrue(same_step(g, self.rec["steps"][k + i]), f"step {k + i} differs after restoring snapshot {k}")
            self.assertEqual(g[4], self.rec["digs"][k + i + 1], f"state digest differs at step {k + i}")

    # -- format
    def test_size_and_determinism_of_the_snapshot(self):
        e = self.env
        self.assertEqual(len(self.rec["snaps"][0]), e._lib.pm_snapshot_size())
        self.assertLess(len(self.rec["snaps"][0]), 64 * 1024)                     # a fraction of the full state struct (~178 KB)
        e.restore_state(self.rec["snaps"][100])
        self.assertEqual(e.save_state(), e.save_state())
        self.assertEqual(e.save_state(), self.rec["snaps"][100])                    # restore then save is the identity

    def test_snapshot_does_not_change_the_game(self):
        e = self.env
        e.restore_state(self.rec["snaps"][50])
        d = e.state_hash()
        for _ in range(5):
            e.save_state()
        self.assertEqual(e.state_hash(), d)

    # -- exactness and replay equivalence
    def test_restore_replay_equivalence_over_the_whole_game(self):
        for k in (0, 1, 37, 400, 700):
            self.check_window(k, 150)

    def test_restore_replay_equals_replay_from_reset(self):
        e = PacmanEnv(frame_skip=4)
        try:
            e.reset()
            for i, a in enumerate(self.rec["acts"][:300]):
                e.step(a)
                if i + 1 in (50, 120, 300):
                    self.assertEqual(e.state_hash(), self.rec["digs"][i + 1])
                    self.assertEqual(e.save_state(), self.rec["snaps"][i + 1])   # byte-identical to the snapshot taken while playing
        finally:
            e.close()

    def test_digest_is_sensitive(self):
        d = self.rec["digs"]
        self.assertGreater(len(set(d)), len(d) * 0.9)                              # almost every step changes the state

    # -- branching
    def test_repeated_and_divergent_branching_from_one_snapshot(self):
        e = self.other
        base = self.rec["snaps"][200]
        rng = np.random.default_rng(5)
        branches = [rng.integers(0, 5, 80).tolist() for _ in range(6)]

        def play(actions):
            e.restore_state(base)
            last = None
            for a in actions:
                obs, r, term, trunc, info = e.step(a)
                last = (obs["pacman"].copy(), obs["ghosts"].copy(), r, info["score"], info["dots_eaten"], info["lives"], e.state_hash())
                if term:
                    break
            return last
        first = [play(b) for b in branches]
        second = [play(b) for b in branches]
        for a, b in zip(first, second):                                           # repeating a branch from the same snapshot is exact
            self.assertTrue(all(np.array_equal(x, y) if isinstance(x, np.ndarray) else x == y for x, y in zip(a, b)))
        self.assertGreater(len({f[-1] for f in first}), 4)                         # different actions diverge
        e.restore_state(base)
        self.assertEqual(e.save_state(), base)                                      # and the base is still intact

    def test_branch_in_one_instance_does_not_touch_the_other(self):
        a, b = self.env, self.other
        a.restore_state(self.rec["snaps"][300])
        b.restore_state(self.rec["snaps"][300])
        da = a.state_hash()
        for _ in range(60):
            b.step(2)
        self.assertEqual(a.state_hash(), da)
        self.assertNotEqual(b.state_hash(), da)
        for t in range(40):                                                       # same actions in both from the same snapshot: same game
            a.restore_state(self.rec["snaps"][300])
            b.restore_state(self.rec["snaps"][300])
            x, y = a.step(t % 5), b.step(t % 5)
            self.assertTrue(same_step(x, y))
        self.assertEqual(a.save_state(), b.save_state())                              # snapshot bytes do not depend on the library instance

    def test_two_envs_in_one_process_are_independent(self):
        a, b = PacmanEnv(frame_skip=4), PacmanEnv(frame_skip=4)
        try:
            a.reset()
            b.reset()
            for _ in range(80):
                a.step(1)
            self.assertNotEqual(a.state_hash(), b.state_hash())
            b.restore_state(a.save_state())
            self.assertEqual(a.state_hash(), b.state_hash())
            for _ in range(30):
                b.step(4)
            self.assertNotEqual(a.state_hash(), b.state_hash())
        finally:
            a.close()
            b.close()

    # -- engine events: restore a little before each one and replay across it
    def events(self):
        out, prev = {}, None
        for t, (obs, r, term, info) in enumerate(self.rec["steps"]):
            modes = [int(x) for x in obs["ghosts"][:, 3]]
            fright = any(m == 3 for m in modes)
            if prev:
                pm, pf, pl, plv = prev
                if any(p == 2 and m == 1 for p, m in zip(pm, modes)):
                    out.setdefault("scatter_to_chase", t)
                if any(p == 1 and m == 2 for p, m in zip(pm, modes)):
                    out.setdefault("chase_to_scatter", t)
                if fright and not pf:
                    out.setdefault("frightened_start", t)
                if pf and not fright:
                    out.setdefault("frightened_end", t)
                if info["lives"] < pl:
                    out.setdefault("life_lost", t)
                if info["level"] > plv:
                    out.setdefault("level_up", t)
                if any(p == 3 and m == 4 for p, m in zip(pm, modes)):
                    out.setdefault("ghost_eaten", t)
            if term:
                out["game_over"] = t
            prev = (modes, fright, info["lives"], info["level"])
        return out

    def test_restoration_across_engine_events(self):
        ev = self.events()
        for name in ("scatter_to_chase", "frightened_start", "frightened_end", "life_lost", "level_up", "game_over"):
            self.assertIn(name, ev, f"the recorded game never reaches {name}; change the seed")
            k = max(ev[name] - 12, 0)
            self.check_window(k, 40)

    def test_frightened_mode_and_rng_are_restored(self):
        ev = self.events()
        s, e = ev["frightened_start"], ev["frightened_end"]
        self.assertGreater(e - s, 40)
        k = s - 3
        self.check_window(k, (e - s) + 20)                                         # the whole frightened period, state hash after every step
        self.other.restore_state(self.rec["snaps"][k])
        for a in self.rec["acts"][k:e + 20]:
            self.other.step(a)
        self.assertEqual(self.other.save_state(), self.rec["snaps"][e + 20])       # RNG included: the snapshot covers the whole game struct

    def test_restore_after_game_over_and_level_clear_state(self):
        ev = self.events()
        self.check_window(ev["level_up"] - 2, 8)                                   # the level-won freeze and the new board
        self.other.restore_state(self.rec["snaps"][len(self.rec["acts"])])               # the final (game over) state
        self.assertEqual(self.other._obs.game_over, 1)
        self.assertEqual(self.other.state_hash(), self.rec["digs"][-1])

    # -- errors
    def test_a_snapshot_of_the_wrong_size_is_refused_without_touching_the_game(self):
        e = self.other
        e.restore_state(self.rec["snaps"][250])
        before = e.save_state(), e.state_hash()
        good = self.rec["snaps"][250]
        for data in (b"", good.data[:-1], good.data + b"\0"):
            with self.assertRaises(ValueError):
                e.restore_state(pgenv.Snapshot(data, good.score, good.frame_skip))
            self.assertEqual((e.save_state(), e.state_hash()), before)             # a refused restore changes nothing
        e.restore_state(good)                                                       # and the unmodified snapshot still restores
        self.assertEqual(e.save_state(), good)

    # -- multi-step helper
    def test_step_many_equals_repeated_step(self):
        a, b = PacmanEnv(frame_skip=4), PacmanEnv(frame_skip=4)
        try:
            a.reset()
            b.reset()
            acts = self.rec["acts"][:120]
            for x in acts:
                obs_a, *_ , info_a = a.step(x)
            n, over, obs_b, info_b = b.step_many(acts)
            self.assertEqual((n, over), (120, False))
            self.assertEqual(a.state_hash(), b.state_hash())
            self.assertTrue(all(np.array_equal(obs_a[k], obs_b[k]) for k in obs_a) and info_a == info_b)
            b.restore_state(self.rec["snaps"][len(self.rec["acts"]) - 5])
            n, over, *_ = b.step_many([0] * 20)                                   # stops at game over
            self.assertTrue(over and n < 20)
        finally:
            a.close()
            b.close()


class StepManyControllerTests(SnapBase):
    def test_minus_one_plays_the_controller_action_decided_natively(self):
        a, b = PacmanEnv(frame_skip=4), PacmanEnv(frame_skip=4)
        try:
            a.reset()
            b.reset()
            for _ in range(10):
                a.step(1)
            b.restore_state(a.save_state())
            for _ in range(150):
                a.step(a.baseline_action())
            n, over, *_ = b.step_many([-1] * 150)
            self.assertEqual((n, over), (150, False))
            self.assertEqual(a.state_hash(), b.state_hash())
            self.assertEqual(a.save_state(), b.save_state())
            first = b.save_state()
            b.restore_state(first)
            b.step_many([2, -1, -1, 3, -1])                                         # mixed sequences: fixed actions and controller actions
            c = PacmanEnv(frame_skip=4)
            c.restore_state(first)
            for x in (2, None, None, 3, None):
                c.step(c.baseline_action() if x is None else x)
            self.assertEqual(b.state_hash(), c.state_hash())
            c.close()
        finally:
            a.close()
            b.close()


class UnusedSnapshotTests(SnapBase):
    @unittest.skipUnless(NATIVE, "shared native core not built")
    def test_a_library_with_snapshots_plays_exactly_like_the_one_without(self):
        def trajectory(path):
            with use_native_library(path):
                e = PacmanEnv(frame_skip=4)
                try:
                    rng = np.random.default_rng(3)
                    out = [e.reset()[0]["tiles"].tobytes()]
                    for _ in range(900):
                        a = e.baseline_action() if rng.random() > 0.2 else int(rng.integers(0, 5))
                        obs, r, term, trunc, info = e.step(a)
                        out.append((obs["tiles"].tobytes(), obs["pacman"].tobytes(), obs["ghosts"].tobytes(), obs["stats"].tobytes(), r, term, tuple(info.items()), e.timers(), e.baseline_action()))
                        if term:
                            e.reset()
                    return out
                finally:
                    e.close()
        self.assertEqual(trajectory(self.lib), trajectory(SHARED_LIB))

    @unittest.skipUnless(NATIVE, "shared native core not built")
    def test_a_library_without_snapshots_still_loads_and_says_so(self):
        import ctypes
        if hasattr(ctypes.CDLL(SHARED_LIB), "pm_save"):
            self.skipTest("the shared library already has snapshots")
        with use_native_library(SHARED_LIB):
            e = PacmanEnv()
            try:
                e.reset()
                self.assertFalse(e.snapshots_supported)
                with self.assertRaises(RuntimeError):
                    e.save_state()
            finally:
                e.close()


class WrappedSnapshotTests(SnapBase):
    def cfg(self, *extra):
        return C.load_config(None, ["mask.mode=\"stationary\"", "reward.objective=\"speedrun\"", *extra])

    def play(self, env, seed, n):
        rng = np.random.default_rng(seed)
        env.reset()
        acts, rows, wsnaps = [], [], [snaps.capture(env)]
        for _ in range(n):
            a = env.unwrapped.baseline_action() if rng.random() > 0.15 else int(rng.integers(0, 5))
            obs, r, term, trunc, info = env.step(a)
            acts.append(a)
            rows.append((obs, r, term, trunc, info))
            wsnaps.append(snaps.capture(env))
            if term or trunc:
                break
        return acts, rows, wsnaps

    @staticmethod
    def same(x, y):
        (ox, rx, tx, ux, ix), (oy, ry, ty, uy, iy) = x, y
        keys = [k for k in ix if k != "episode"]
        return (all(np.array_equal(ox[k], oy[k]) for k in ox) and rx == ry and tx == ty and ux == uy and all(ix[k] == iy[k] for k in keys))

    def test_wrapped_restore_reproduces_observations_rewards_and_infos(self):
        from skillforge.envs import make_env
        env = make_env(self.cfg(), noop_max=0)
        try:
            acts, rows, ws = self.play(env, 1, 400)
            for k in (3, 150, 300):
                snaps.restore(env, ws[k])
                for i in range(k, min(k + 60, len(acts))):
                    got = env.step(acts[i])
                    self.assertTrue(self.same(got, rows[i]), f"wrapped restore at {k} differs at step {i}")
        finally:
            env.close()

    def test_native_only_restore_gives_a_wrong_first_reward(self):
        """The reason for skillforge/snapshots.py: RewardObjective keeps the previous counters, so restoring only the game after having played on is wrong."""
        from skillforge.envs import make_env
        env = make_env(self.cfg(), noop_max=0)
        try:
            acts, rows, ws = self.play(env, 1, 400)
            k = 100
            env.unwrapped.restore_state(ws[k].native)                                    # native only: the wrapper still remembers step 400
            _, r, _, _, info = env.step(acts[k])
            self.assertNotEqual(info["reward_terms"], rows[k][4]["reward_terms"])
            snaps.restore(env, ws[k])
            _, r2, _, _, info2 = env.step(acts[k])
            self.assertEqual(info2["reward_terms"], rows[k][4]["reward_terms"])
            self.assertEqual(r2, rows[k][1])
        finally:
            env.close()

    def test_time_limit_counter_is_restored(self):
        from skillforge.envs import make_env
        env = make_env(self.cfg("env.max_episode_steps=60"), noop_max=0)
        try:
            acts, rows, ws = self.play(env, 2, 200)
            self.assertTrue(rows[-1][3])                                           # truncated at step 60
            self.assertEqual(len(rows), 60)
            snaps.restore(env, ws[50])
            n = 0
            for a in acts[50:]:
                _, _, term, trunc, _ = env.step(a)
                n += 1
                if term or trunc:
                    break
            self.assertEqual((n, trunc), (10, True))
        finally:
            env.close()

    def test_unknown_wrappers_and_mismatched_stacks_are_refused(self):
        from skillforge.envs import make_env

        class Stateful(gym.Wrapper):
            pass
        env = make_env(self.cfg(), noop_max=0)
        try:
            env.reset()
            with self.assertRaises(snaps.UnsupportedWrapper):
                snaps.capture(Stateful(env))
            ws = snaps.capture(env)
            with self.assertRaises(snaps.UnsupportedWrapper):
                snaps.restore(Stateful(env), ws)
        finally:
            env.close()

    def test_hybrid_masks_are_recomputed_after_a_wrapped_restore(self):
        import json
        from skillforge.envs import make_env
        from skillforge.skills.diagnostic import build_diagnostic_library
        flee = ("def skill(state):\n    if state.time.ticks % 40 < 20:\n        return None\n    return UP\n")
        with tempfile.TemporaryDirectory() as d:
            lib, manifest = build_diagnostic_library(os.path.join(d, "lib"), [("gated", "diagnostic", flee)])
            path = os.path.join(d, "m.json")
            json.dump(manifest, open(path, "w"))
            env = make_env(self.cfg(f"hybrid.manifest={json.dumps(path)}", f"hybrid.library={json.dumps(lib.root)}", "hybrid.allow_non_production=true"), noop_max=0)
            try:
                env.reset()
                masks, ws = [], [snaps.capture(env)]
                masks.append(env.action_masks().copy())
                for t in range(120):
                    env.step(int(np.nonzero(env.action_masks()[:5])[0][0]))
                    masks.append(env.action_masks().copy())
                    ws.append(snaps.capture(env))
                self.assertEqual({bool(m[5]) for m in masks}, {True, False})
                for k in (5, 25, 45, 100):
                    snaps.restore(env, ws[k])
                    self.assertTrue(np.array_equal(env.action_masks(), masks[k]), f"mask differs after restoring step {k}")
            finally:
                env.close()


def _restore_evaluator(fz):
    """The frozen feasibility evaluator when the research reference and protocol are in runs/; otherwise the same configuration and
    protocol-3 options with a tiny trained speedrun reference (tests/reference_fixtures.py): these tests compare two restore paths, not policies."""
    if os.path.exists(os.path.join(ROOT, "runs", "speedrun_1M_maskstationary_seed2", "model.zip")) and os.path.exists(os.path.join(ROOT, "runs", "protocol_ppo_speedrun_v1.json")):
        return fz.build_evaluator(9061, integrity=True)[:2]
    from skillforge.discovery import config as dcfg
    from skillforge.discovery.evaluator import SkillEvaluator
    from tests import reference_fixtures as RF
    ref = next(r for r in RF.references() if r["name"] == "speedrun_ppo")
    cfg = dcfg.load(os.path.join(ROOT, "configs", "discovery_ppo_speedrun.toml"), [RF.toml_references([ref])])
    p = cfg["evaluation"]["ppo_relative"]
    p.update(start_random_steps=20, pellet_accounting="reward_wrapper", outside_branches=30, dev_seed=9061, commits=list(fz.COMMITS))
    cfg["evaluation"]["seed_ledger"] = ""
    return cfg, SkillEvaluator(cfg)


class EvaluatorRestoreTests(SnapBase):
    """The PPO-relative evaluator's ReferenceRunner: snapshot restore is opt-in, replay stays the default, and the outcomes are identical."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from diagnostics import feasibility as fz
        cls.fz = fz
        cls.cfg, cls.ev = _restore_evaluator(fz)
        cls.runner = cls.ev._reference_runners()[0]
        cls.points = cls.runner.collect_points(9061, 24, capture_snapshots=True)

    def test_default_is_replay_and_points_are_unchanged_without_capture(self):
        self.assertEqual(self.runner.restore_mode, "replay")
        plain = self.runner.collect_points(9061, 24)
        self.assertTrue(all("snapshot" not in p for p in plain))
        self.assertEqual([p["index"] for p in plain], [p["index"] for p in self.points])
        self.assertTrue(all(np.array_equal(a["prefix"], b["prefix"]) and a["policy_action"] == b["policy_action"] for a, b in zip(plain, self.points)))

    def test_snapshot_restore_gives_identical_branch_outcomes(self):
        from skillforge.skills.runtime import compile_skill
        skill = compile_skill(self.fz.FLEE_WITHIN.replace("RADIUS", "3"))
        conds = [dict(), dict(mode="random_legal", commit=5), dict(mode="controller", commit=1), dict(skill=skill, commit=20)]
        out = {}
        for mode in ("replay", "snapshot"):
            self.runner.use_snapshot_restore(mode == "snapshot")
            out[mode] = [[self.runner.play(p, **kw) for kw in conds] for p in self.points[:10]]
        self.runner.use_snapshot_restore(False)
        self.assertEqual(out["replay"], out["snapshot"])

    def test_replay_check_still_verifies_the_restored_state(self):
        self.runner.use_snapshot_restore(True)
        try:
            for p in self.points[:5]:
                self.assertTrue(self.runner.replay(p)[2])
            broken = dict(self.points[0], raw=self.points[1]["raw"])
            self.assertFalse(self.runner.replay(broken)[2])                       # a snapshot that does not match the stored state is reported, not trusted
        finally:
            self.runner.use_snapshot_restore(False)


@unittest.skipUnless(_zig_paths(), "zig not available")
class WasmCompatibilityTests(unittest.TestCase):
    def test_the_wasm_core_still_builds_and_exports_only_its_original_api(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "pacman_core.wasm")
            exports = ("pm_obs_size", "pm_obs_ptr", "pm_reset_w", "pm_step_w", "pm_bfs_action")
            cmd = [sys.executable, "-m", "ziglang", "cc", "--target=wasm32-wasi", "-mexec-model=reactor", "-O2", "-I" + os.path.join(ROOT, "pacman.c", "sokol"),
                   os.path.join(ROOT, "pacman_gym", "pacman_wasm.c"), "-o", out] + [f"-Wl,--export={n}" for n in exports]
            r = subprocess.run(cmd, capture_output=True, text=True, cwd=os.path.join(ROOT, "pacman_gym"),
                               env=zig_test_env(d, _zig_paths()[0]), timeout=180)
            self.assertEqual(r.returncode, 0, r.stderr[-800:])
            data = open(out, "rb").read()
            self.assertEqual(set(wasm_exports(data)) - {"memory", "_initialize"}, set(exports))      # the web build's export list is exactly the original one


if __name__ == "__main__":
    unittest.main()
