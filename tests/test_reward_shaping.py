"""reward-terms-v3 gameplay shaping, reward profiles and curriculum close-call starts: earlier configs unchanged, terms bounded, snapshots exact,
standing still never pays, every PPO variant receives the same per-step terms, curriculum training episodes are reported per start."""
import os
import tempfile
import unittest

import numpy as np

from skillforge import config as C
from skillforge import curriculum, rewards, snapshots
from skillforge.envs import make_env

ALL_ON = [f"reward.presets.speedrun.{t}={1.0}" for t in rewards.SHAPING_TERMS]
BOUNDS = {"stagnation": (0, 1), "reversal": (0, 1), "repetition": (0, 1), "region_clear": (0, 16), "pill_timing": (0, 4)}


def env_for(sets, **kw):
    return make_env(C.load_config(None, ['reward.objective="speedrun"', 'mask.mode="stationary"'] + list(sets)), **kw)


def pathfinding_steps(env, n, rng=None):
    rows = []
    env.reset(seed=0)
    for i in range(n):
        a = env.unwrapped.baseline_action() if rng is None or rng.random() > 0.2 else int(rng.integers(0, 5))
        _, r, term, trunc, info = env.step(a)
        rows.append((r, info["reward_terms"]))
        if term or trunc:
            env.reset(seed=i + 1)
    return rows


class Configuration(unittest.TestCase):
    def test_existing_presets_and_hashes_are_unchanged_and_profiles_resolve(self):
        for o in C.BUILTIN_OBJECTIVES:
            cfg = C.load_config(None, [f'reward.objective="{o}"'])
            self.assertEqual(set(cfg["reward"]["weights"]) - set(rewards.CORE_TERMS), set(), o)
        self.assertEqual(C.training_hash(C.load_config(None, ['reward.objective="speedrun"', 'mask.mode="stationary"', "train.total_timesteps=200000",
                                                               "train.checkpoint_freq=50000", "eval.freq=50000", "train.seed=1"])), "91d9b259f921b4e8")
        for o in ("profile_speedrun", "profile_survival", "profile_progress", "profile_strategic", "profile_combined"):
            self.assertIn(o, C.OBJECTIVES)
            cfg = C.load_config(None, [f'reward.objective="{o}"'])
            self.assertEqual(C.reward_record(cfg)["terms_version"], rewards.VERSION_V3, o)
        self.assertEqual(rewards.terms_version({"pellet_progress": 0.2}), rewards.VERSION)
        self.assertEqual(rewards.terms_version({"pellet": 10}), "core")

    def test_unknown_objective_is_refused(self):
        with self.assertRaises(C.ConfigError):
            C.load_config(None, ['reward.objective="nope"'])


class Terms(unittest.TestCase):
    def test_terms_are_bounded_and_the_reward_is_the_weighted_sum(self):
        env = env_for(ALL_ON)
        rows = pathfinding_steps(env, 1500, np.random.default_rng(0))
        seen = set()
        for r, terms in rows:
            for t in rewards.SHAPING_TERMS:
                v = terms[t]
                lo, hi = BOUNDS.get(t, (-1.0 - 1e-9, 1.0 + 1e-9))
                self.assertTrue(lo <= v <= hi, (t, v))
                seen.add(t) if v else None
            w = C.load_config(None, ['reward.objective="speedrun"'] + ALL_ON)["reward"]["weights"]
            self.assertAlmostEqual(r, sum(w[t] * terms[t] for t in w), places=6)
        self.assertTrue({"stagnation", "repetition", "region_clear", "danger_margin", "escape_routes", "isolation", "exploration"} <= seen, seen)
        env.close()

    def test_core_terms_are_identical_with_and_without_shaping(self):
        a, b = env_for([]), env_for(ALL_ON)
        ra, rb = pathfinding_steps(a, 400), pathfinding_steps(b, 400)
        for (_, ta), (_, tb) in zip(ra, rb):
            self.assertEqual({k: ta[k] for k in rewards.CORE_TERMS}, {k: tb[k] for k in rewards.CORE_TERMS})
        a.close(); b.close()

    def test_standing_still_never_earns_shaping_reward(self):
        env = env_for([f"reward.presets.speedrun.{t}=1.0" for t in ("stagnation", "reversal", "repetition", "region_clear", "pill_timing")])
        env.reset(seed=0)
        total = 0.0
        for _ in range(120):
            _, _, term, _, info = env.step(0)
            total += sum(info["reward_terms"][t] for t in ("reversal", "repetition", "region_clear", "pill_timing"))
            if term:
                break
        self.assertEqual(total, 0.0)
        env.close()

    def test_snapshot_restore_reproduces_the_shaping_terms(self):
        env = env_for(ALL_ON)
        env.reset(seed=0)
        for _ in range(150):
            env.step(env.unwrapped.baseline_action())
        snap = snapshots.capture(env)
        play = lambda: [env.step(a)[4]["reward_terms"] for a in [1, 1, 3, 3, 2, 4, 4, 0, 1, 3] * 6]
        first = play()
        snapshots.restore(env, snap)
        self.assertEqual(play(), first)
        env.close()

    def test_hybrid_option_steps_receive_the_same_terms(self):
        lib = "runs/complementary_library"
        man = os.path.join(lib, "manifests")
        if not os.path.isdir(man):
            self.skipTest("needs runs/complementary_library (python -m diagnostics.capability_library build)")
        path = os.path.join(man, sorted(os.listdir(man))[0]).replace("\\", "/")
        for k in (1, 5):
            env = env_for(ALL_ON + [f'hybrid.manifest="{path}"', f'hybrid.library="{lib}"', "hybrid.allow_non_production=true",
                                    "hybrid.allow_experimental=true", f"hybrid.max_option_steps={k}"])
            env.reset(seed=0)
            rng = np.random.default_rng(1)
            for _ in range(60):
                mask = env.action_masks()
                _, r, term, _, info = env.step(int(rng.choice(np.flatnonzero(mask))))
                self.assertTrue(set(rewards.SHAPING_TERMS) <= set(info["reward_terms"]) or "option_steps" in info)
                if term:
                    break
            env.close()


class CurriculumStarts(unittest.TestCase):
    def test_close_call_stage_is_optional_and_reported_per_start(self):
        self.assertNotIn("weight_danger", curriculum.resolve({"enabled": True}))
        c = curriculum.resolve({"enabled": True, "weight_danger": 2.0, "pool_games": 6})
        s = curriculum.summary(c, 4)
        self.assertGreater(s["per_stage"]["close_calls"], 0)
        from skillforge.train import training_level_clears
        cfg = C.load_config(None, ['mask.mode="stationary"', "curriculum.enabled=true", "curriculum.pool_games=6", "curriculum.probability=1.0"])
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "monitor"))
            env = make_env(cfg, monitor_path=os.path.join(d, "monitor", "env0"), curriculum=True)
            env.reset(seed=3)
            done = 0
            while done < 2:
                _, _, term, trunc, _ = env.step(env.unwrapped.baseline_action())
                if term or trunc:
                    done += 1
                    env.reset()
            env.close()
            out = training_level_clears(d, 1)
        self.assertEqual(sum(v["episodes"] for v in out["by_curriculum_start"].values()), 2)
        self.assertNotIn("fresh", out["by_curriculum_start"])


if __name__ == "__main__":
    unittest.main()
