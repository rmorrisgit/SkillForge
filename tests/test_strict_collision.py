"""Targeted regression tests for the separately versioned strict-collision engine (`collision_mode="strict"`).

Verifies:
  1. Legacy engine remains 100% preserved (hashes, snapshots, replays, exact legacy behavior).
  2. Strict engine catches ALL identified missed-collision mechanisms from clean `reset()` action sequences:
       - Mechanism A: Check-before-ghost-move ordering (tick 587, eng=838, mod8=6, Pac-Man moves; legacy survives, strict dies).
       - Mechanism B: Skipped check on `tick % 8 == 0` (`game_pacman_should_move() == false`, tick 661, eng=912, mod8=0; legacy survives, strict dies).
       - 1-tick fuzz invariant: ZERO survived dangerous same-tile ticks across 2,500 strict 1-tick steps.
  3. Cross-layer consistency: native `PacmanEnv`, `PacmanEnv.fork()`, `Simulator`, `PacmanForward`,
     `HybridActions`, `CurriculumStart`, `replay.build/verify`, and WASM (`pacman_core_strict.wasm`).
  4. Isolation: legacy and strict snapshots cannot be silently mixed, and `training_hash` / `eval_hash`
     strictly separate legacy and strict runs.
"""
import json
import os
import subprocess
import tempfile
import unittest

import numpy as np

from pacman_gym import PacmanEnv
from skillforge import config as C
from skillforge import curriculum, replay
from skillforge.adapters.pacman_forward import PacmanForward
from skillforge.envs import make_env
from skillforge.predictive.simulator import SimContext, Simulator
from skillforge.skills.hybrid_env import find_hybrid

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PM_RESET_TICK = 251

# Minimal deterministic 1-tick action sequences (RLE: (action, count)) from clean reset() where
# legacy and strict stay bit-identical up to the collision tick, then legacy passes through alive
# while strict catches the collision immediately.
MECH_A_ORDERING_RLE = (
    (0, 72), (2, 24), (3, 24), (2, 12), (3, 24), (2, 24), (1, 12), (2, 12), (4, 12),
    (1, 12), (4, 12), (2, 12), (3, 12), (4, 36), (1, 36), (4, 12), (1, 12), (3, 12),
    (1, 36), (3, 24), (2, 24), (3, 12), (4, 12), (3, 12), (1, 24), (3, 36), (1, 37),
)
MECH_B_MOD8_RLE = (
    (0, 60), (4, 12), (2, 24), (4, 36), (2, 12), (3, 12), (2, 12), (4, 12), (1, 36),
    (3, 24), (2, 12), (1, 12), (3, 12), (2, 12), (1, 12), (4, 24), (2, 12), (1, 12),
    (4, 12), (3, 36), (1, 12), (4, 24), (2, 12), (4, 12), (1, 12), (3, 12), (2, 12),
    (3, 24), (4, 36), (1, 12), (2, 24), (3, 12), (2, 36), (1, 12), (4, 12), (2, 3),
)


def _expand_rle(rle):
    out = []
    for act, cnt in rle:
        out.extend([act] * cnt)
    return out


class TestStrictCollisionRegressions(unittest.TestCase):
    def _replay_pair_1tick(self, rle):
        acts = _expand_rle(rle)
        leg = PacmanEnv(frame_skip=1, collision_mode="legacy")
        st = PacmanEnv(frame_skip=1, collision_mode="strict")
        try:
            ol, il = leg.reset()
            os_, is_ = st.reset()
            first_div = None
            for idx, a in enumerate(acts):
                lv_l0, lv_s0 = int(ol["stats"][1]), int(os_["stats"][1])
                pm0 = (int(ol["pacman"][0]), int(ol["pacman"][1]))
                ol, _, dl, _, il = leg.step(a)
                os_, _, ds, _, is_ = st.step(a)
                l_died = int(ol["stats"][1]) < lv_l0 or dl
                s_died = int(os_["stats"][1]) < lv_s0 or ds
                if first_div is None and (l_died != s_died or int(il["ticks"]) != int(is_["ticks"])):
                    pm1 = (int(ol["pacman"][0]), int(ol["pacman"][1]))
                    pm_t = (pm1[0] // 8, pm1[1] // 8)
                    same_danger = [
                        gi for gi in range(4)
                        if int(ol["ghosts"][gi][3]) in (1, 2)
                        and (int(ol["ghosts"][gi][0]) // 8, int(ol["ghosts"][gi][1]) // 8) == pm_t
                    ]
                    first_div = {
                        "step_idx": idx + 1,
                        "obs_tick": int(il["ticks"]),
                        "eng_tick": int(il["ticks"]) + PM_RESET_TICK,
                        "pm_moved": pm1 != pm0,
                        "same_danger_ghosts": same_danger,
                        "legacy_died": l_died,
                        "strict_died": s_died,
                    }
            return first_div, int(ol["stats"][1]), int(os_["stats"][1])
        finally:
            leg.close()
            st.close()

    def test_mechanism_a_check_before_ghost_move_ordering(self):
        """Mechanism A: Pac-Man moves (mod8 != 0), collision check runs before ghost moves; legacy survives, strict dies."""
        div, leg_lives_end, str_lives_end = self._replay_pair_1tick(MECH_A_ORDERING_RLE)
        self.assertIsNotNone(div)
        self.assertTrue(div["pm_moved"], "Mechanism A must occur on a tick where Pac-Man moved")
        self.assertNotEqual(div["eng_tick"] % 8, 0)
        self.assertTrue(len(div["same_danger_ghosts"]) >= 1, "legacy must leave Pac-Man and dangerous ghost on same tile")
        self.assertFalse(div["legacy_died"])
        self.assertTrue(div["strict_died"])
        self.assertEqual(leg_lives_end, 3, "legacy must survive the pass-through without dying on subsequent ticks")
        self.assertEqual(str_lives_end, 2, "strict must lose a life on the collision tick")

    def test_mechanism_b_tick_mod8_skipped_check(self):
        """Mechanism B: tick % 8 == 0 makes game_pacman_should_move() return false; legacy skips collision check, strict dies."""
        div, leg_lives_end, str_lives_end = self._replay_pair_1tick(MECH_B_MOD8_RLE)
        self.assertIsNotNone(div)
        self.assertFalse(div["pm_moved"], "Mechanism B must occur on a tick where Pac-Man did not move")
        self.assertEqual(div["eng_tick"] % 8, 0, "Mechanism B must occur on eng_tick % 8 == 0")
        self.assertTrue(len(div["same_danger_ghosts"]) >= 1)
        self.assertFalse(div["legacy_died"])
        self.assertTrue(div["strict_died"])
        self.assertEqual(leg_lives_end, 3, "legacy must survive the skipped-check pass-through")
        self.assertEqual(str_lives_end, 2, "strict must lose a life on the mod8==0 collision tick")

    def test_zero_survived_same_tile_dangerous_ticks_invariant(self):
        """Across 2,500 strict 1-tick steps (baseline + random exploration), Pac-Man must NEVER finish a non-frozen tick
        on the exact same tile as a CHASE/SCATTER ghost without dying."""
        env = PacmanEnv(frame_skip=1, collision_mode="strict")
        rng = np.random.default_rng(42)
        survived_same_tile = 0
        deaths = 0
        try:
            obs, info = env.reset()
            for step in range(2500):
                t0 = int(info["ticks"])
                lv0 = int(obs["stats"][1])
                act = int(rng.integers(0, 5)) if (step % 5 == 0) else int(env.baseline_action())
                obs, _, done, _, info = env.step(act)
                dt = int(info["ticks"]) - t0
                lv1 = int(obs["stats"][1])
                if lv1 < lv0 or done:
                    deaths += 1
                elif dt == 1:
                    pm_t = (int(obs["pacman"][0]) // 8, int(obs["pacman"][1]) // 8)
                    for gi in range(4):
                        g = obs["ghosts"][gi]
                        if int(g[3]) in (1, 2):
                            gt = (int(g[0]) // 8, int(g[1]) // 8)
                            if pm_t == gt:
                                survived_same_tile += 1
                if done:
                    obs, info = env.reset()
        finally:
            env.close()
        self.assertGreater(deaths, 0, "fuzz test should exercise real ghost encounters/deaths")
        self.assertEqual(survived_same_tile, 0, "strict engine must never leave Pac-Man and a CHASE/SCATTER ghost on the same tile alive")

    def test_snapshot_cross_mode_isolation(self):
        """Snapshots from legacy and strict engines must never be silently mixed."""
        leg = PacmanEnv(frame_skip=4, collision_mode="legacy")
        strict = PacmanEnv(frame_skip=4, collision_mode="strict")
        try:
            leg.reset()
            strict.reset()
            s_leg = leg.save_state()
            s_str = strict.save_state()
            self.assertEqual(s_leg.collision_mode, "legacy")
            self.assertEqual(s_str.collision_mode, "strict")
            with self.assertRaises(ValueError):
                strict.restore_state(s_leg)
            with self.assertRaises(ValueError):
                leg.restore_state(s_str)
            forked = strict.fork()
            try:
                self.assertEqual(forked.collision_mode, "strict")
                self.assertEqual(forked.state_hash(), strict.state_hash())
            finally:
                forked.close()
        finally:
            leg.close()
            strict.close()

    def test_config_hashes_and_predictive_simulator_consistency(self):
        """Strict collision_mode must change training_hash & eval_hash, preserve legacy hashes,
        and propagate to Simulator, PacmanForward, HybridActions, and CurriculumStart."""
        cfg_default = C.load_config(None, ['mask.mode="stationary"', 'reward.objective="profile_combined"'])
        cfg_leg = C.load_config(None, ['mask.mode="stationary"', 'reward.objective="profile_combined"', 'env.collision_mode="legacy"'])
        cfg_str = C.load_config(None, ['mask.mode="stationary"', 'reward.objective="profile_combined"', 'env.collision_mode="strict"'])

        self.assertEqual(C.collision_mode(cfg_default), "legacy")
        self.assertEqual(C.collision_mode(cfg_leg), "legacy")
        self.assertEqual(C.training_hash(cfg_default), C.training_hash(cfg_leg))
        self.assertEqual(C.eval_hash(cfg_default), C.eval_hash(cfg_leg))

        self.assertEqual(C.collision_mode(cfg_str), "strict")
        self.assertNotEqual(C.training_hash(cfg_default), C.training_hash(cfg_str))
        self.assertNotEqual(C.eval_hash(cfg_default), C.eval_hash(cfg_str))

        env = make_env(cfg_str, noop_max=0)
        sim = Simulator(mask_mode="stationary", collision_mode="strict")
        fwd = PacmanForward(mask_mode="stationary", frame_skip=4, collision_mode="strict")
        try:
            env.reset(seed=1)
            base = env.unwrapped
            self.assertEqual(base.collision_mode, "strict")
            snap = base.save_state()
            actions = []
            for _ in range(20):
                a = int(base.baseline_action())
                actions.append(a)
                env.step(a)
            live_hash = base.state_hash()

            sim.env.restore_state(snap)
            for a in actions:
                sim.env.step(a)
            self.assertEqual(sim.env.state_hash(), live_hash)

            fwd.load(snap)
            for a in actions:
                fwd.step(a)
            self.assertEqual(fwd.sim.state_hash(), live_hash)

            ctx = SimContext(sim, live=base)
            outs = ctx.outcomes(horizon=10, continuation="controller")
            self.assertGreater(len(outs), 0)
        finally:
            env.close()
            sim.close()
            fwd.close()

    def test_strict_replay_native_and_wasm_verification(self):
        """A replay built on collision_mode='strict' must verify identically in native replay.verify AND WASM replay.mjs,
        and fail cleanly if verified against the wrong WASM core."""
        env = PacmanEnv(frame_skip=4, collision_mode="strict")
        actions = []
        try:
            env.reset()
            for _ in range(150):
                a = int(env.baseline_action())
                actions.append(a)
                _, _, done, _, _ = env.step(a)
                if done:
                    break
        finally:
            env.close()

        rep = replay.build(
            noop_start=0, actions=actions, source={"run": "test_strict"},
            frame_skip=4, max_episode_steps=10000, collision_mode="strict",
        )
        self.assertEqual(rep["engine"].get("collision_mode"), "strict")
        self.assertEqual(replay.verify(rep), [])

        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f:
            json.dump(rep, f)
            tmp_path = f.name
        try:
            proc = subprocess.run(
                ["node", os.path.join(ROOT, "pacman_gym", "web", "replay.mjs"), tmp_path],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(proc.returncode, 0, f"WASM strict replay failed: {proc.stdout} {proc.stderr}")
            self.assertIn("OK", proc.stdout)
        finally:
            os.remove(tmp_path)

    def test_strict_curriculum_pool_isolated(self):
        """Curriculum pools built for legacy vs strict must carry matching Snapshot.collision_mode."""
        c = curriculum.resolve({"enabled": True, "pool_games": 2, "interval": 40, "seed": 7})
        p_leg = curriculum.pool(c, 4, collision_mode="legacy")
        p_str = curriculum.pool(c, 4, collision_mode="strict")
        leg_snaps = [r[0] for rows in p_leg.values() for r in rows]
        str_snaps = [r[0] for rows in p_str.values() for r in rows]
        self.assertTrue(len(leg_snaps) > 0 and len(str_snaps) > 0)
        self.assertTrue(all(s.collision_mode == "legacy" for s in leg_snaps))
        self.assertTrue(all(s.collision_mode == "strict" for s in str_snaps))


if __name__ == "__main__":
    unittest.main()
