"""Hybrid PPO readiness: commitment telemetry, availability and executed-action records, hybrid replays, diagnostic libraries and the matched four-arm pilot."""
import os
import tempfile
import unittest

import numpy as np

from skillforge import config as C
from skillforge import replay as rp
from skillforge.skills.hybrid import HybridActionSpace, SelectionTelemetry
from skillforge.skills.diagnostic import build_diagnostic_library
from tests.helpers import needs_native

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FLEE = "def skill(state):\n    return None\n"


class FakeSpace:
    size = 7
    manifest_hash = 'fake'

    def action_name(self, i):
        return ["noop", "up", "down", "left", "right", "skill_a", "skill_b"][i]


class FakeResolution:
    def __init__(self, mask):
        self.mask, self.interpreter_steps = np.array(mask, dtype=bool), 1

    def resolve(self, index):
        from skillforge.skills.hybrid import ResolvedAction
        if not self.mask[index]:
            raise ValueError("masked")
        return ResolvedAction(index, "primitive" if index < 5 else "skill", index if index < 5 else 1)


class CommitmentTests(unittest.TestCase):
    ALL = [1, 1, 1, 1, 1, 1, 1]

    def feed(self, seq, masks=None):
        t = SelectionTelemetry(FakeSpace())
        t.new_episode()
        for i, a in enumerate(seq):
            t.record(FakeResolution((masks or {}).get(i, self.ALL)), a)
        return t

    def test_run_lengths_and_reselection(self):
        t = self.feed([5, 5, 5, 2, 5, 5, 3, 5])
        c = t.summary()["commitment"]
        self.assertEqual((c["skill_runs"], c["skill_steps"], c["max_run_length"]), (3, 6, 3))
        self.assertAlmostEqual(c["mean_run_length"], 2.0)
        self.assertEqual(c["run_length_histogram"], {"1": 1, "2-4": 2, "5-9": 0, "10-19": 0, "20+": 0})
        self.assertAlmostEqual(c["reselect_rate_when_available"], 3 / 5)
        self.assertEqual(t.summary()["primitive_steps_spent"], 8)                      # one selection is one primitive step

    def test_no_reselect_opportunity_when_the_skill_is_unavailable(self):
        t = self.feed([5, 2, 5], masks={1: [1, 1, 1, 1, 1, 0, 1]})
        self.assertEqual(t.summary()["commitment"]["reselect_rate_when_available"], None)
        t = self.feed([5, 3], masks={1: [1, 1, 1, 1, 1, 0, 1]})                        # skill_a unavailable at step 1: not an opportunity
        self.assertEqual(t.reselect_opportunities.sum(), 0)

    def test_episodes_break_runs_and_merging_adds(self):
        a, b = SelectionTelemetry(FakeSpace()), SelectionTelemetry(FakeSpace())
        for t in (a, b):
            t.new_episode()
            for i in (5, 5):
                t.record(FakeResolution(CommitmentTests.ALL), i)
        a.new_episode()                                                                  # a new episode: the next selection starts a new run
        a.record(FakeResolution(CommitmentTests.ALL), 5)
        m = SelectionTelemetry.merged([a, b]).summary()
        self.assertEqual(m["steps"], 5)
        self.assertEqual(m["commitment"]["skill_runs"], 3)
        self.assertEqual(m["commitment"]["max_run_length"], 2)
        self.assertEqual(a.summary()["commitment"]["skill_runs"], 2)                   # summaries do not mutate: asking twice gives the same answer
        self.assertEqual(a.summary()["commitment"]["skill_runs"], 2)


class HybridReplayTests(unittest.TestCase):
    """One hybrid replay format (shared with the browser activity log): telemetry.decisions, telemetry.action_mask, telemetry.hybrid."""
    HYB = {"n_primitive": 5, "steps_per_selection": 1, "manifest_hash": "h", "action_map": ["noop", "up", "down", "left", "right", "s1", "s2"],
           "skills": [{"index": 5, "skill_id": "s1", "version": 1, "name": "a", "sha256": "x"}, {"index": 6, "skill_id": "s2", "version": 1, "name": "b", "sha256": "y"}]}
    ALL = 2 ** 7 - 1

    def episode(self, decisions, mask=None):
        tel = {"decisions": decisions, "action_mask": mask if mask is not None else [self.ALL] * 3, "hybrid": self.HYB}
        return rp.build(0, [0, 1, 2], {"run": "t"}, telemetry=tel)

    @needs_native
    def test_replay_keeps_selections_beside_the_executed_primitives(self):
        replay = self.episode([0, 5, 2])
        self.assertEqual(replay["actions"], [0, 1, 2])
        self.assertEqual(replay["telemetry"]["decisions"], [0, 5, 2])
        self.assertNotIn("hybrid", replay)                                                 # no second, top-level hybrid block
        self.assertEqual(rp.hard_problems(rp.verify(replay)), [])

    @needs_native
    def test_inconsistent_hybrid_records_are_reported(self):
        self.assertTrue(any("primitive decision" in p for p in rp.verify(self.episode([0, 3, 2]))))     # chose primitive 3, executed 1
        unavailable = [self.ALL, self.ALL & ~(1 << 5), self.ALL]                                        # skill 5 masked out at step 1
        self.assertTrue(any("masked out" in p for p in rp.verify(self.episode([0, 5, 2], unavailable))))
        self.assertTrue(any("2 entries for 3 actions" in p for p in rp.verify(self.episode([0, 5]))))

    @needs_native
    def test_replays_in_the_earlier_top_level_format_still_verify(self):
        replay = rp.build(0, [0, 1, 2], {"run": "t"})
        replay["hybrid"] = {"selected": [0, 5, 2], "available": [[True] * 7] * 3, "manifest_hash": "h", "action_map": []}
        self.assertEqual(rp.hard_problems(rp.verify(replay)), [])
        replay["hybrid"]["available"] = [[True] * 7, [True] * 5 + [False, True], [True] * 7]
        self.assertTrue(any("unavailable" in p for p in rp.verify(replay)))


@needs_native
class HybridEnvRecordingTests(unittest.TestCase):
    def test_info_carries_selection_executed_action_and_availability(self):
        from skillforge.envs import make_env
        from skillforge.skills.hybrid_env import collect_telemetry, reset_telemetry
        from stable_baselines3.common.vec_env import DummyVecEnv
        with tempfile.TemporaryDirectory() as d:
            lib, manifest = build_diagnostic_library(os.path.join(d, "lib"), [("always_up", "diagnostic control", "def skill(state):\n    return UP\n")])
            path = os.path.join(d, "manifest.json")
            import json
            json.dump(manifest, open(path, "w"))
            cfg = C.load_config(None, ["mask.mode=\"stationary\"", "reward.objective=\"speedrun\"", f"hybrid.manifest={json.dumps(path)}", f"hybrid.library={json.dumps(lib.root)}",
                                       "hybrid.allow_non_production=true"])
            venv = DummyVecEnv([lambda: make_env(cfg, noop_max=0)])
            reset_telemetry(venv)
            obs = venv.reset()
            seen_skill = False
            for _ in range(60):
                mask = venv.envs[0].action_masks()
                self.assertEqual(len(mask), 6)
                action = 5 if mask[5] else int(np.nonzero(mask[:5])[0][0])
                obs, _, dones, infos = venv.step(np.array([action]))
                info = infos[0]
                self.assertEqual(info["hybrid_action"], action)
                self.assertEqual(len(info["hybrid_available"]), 6)
                if action == 5:
                    seen_skill = True
                    self.assertEqual(info["primitive_action"], 1)                          # the skill executed UP
                else:
                    self.assertEqual(info["primitive_action"], action)
            tele = collect_telemetry(venv)
            self.assertEqual(tele["steps"], 60)
            self.assertEqual(tele["primitive_steps_spent"], 60)
            self.assertTrue(seen_skill)
            self.assertGreaterEqual(tele["commitment"]["mean_run_length"] or 0, 1.0)
            venv.close()


class DiagnosticLibraryTests(unittest.TestCase):
    def test_diagnostic_skills_are_never_production_and_the_library_is_written_once(self):
        with tempfile.TemporaryDirectory() as d:
            lib, manifest = build_diagnostic_library(os.path.join(d, "lib"), [("a", "diagnostic", FLEE)])
            self.assertFalse(manifest["production"])
            self.assertEqual(manifest["skills"][0]["origin"], "diagnostic")
            record, _ = lib.get("diag_001")
            self.assertEqual(record["status"], "diagnostic")
            self.assertTrue(record["provenance"]["diagnostic"])
            with self.assertRaises(ValueError):
                HybridActionSpace.from_manifest(manifest, lib)                              # production loading refuses it
            self.assertEqual(HybridActionSpace.from_manifest(manifest, lib, allow_non_production=True).size, 6)
            with self.assertRaises(FileExistsError):
                build_diagnostic_library(os.path.join(d, "lib"), [("a", "diagnostic", FLEE)])


@unittest.skipUnless(os.path.exists(os.path.join(ROOT, "runs", "speedrun_1M_maskstationary_seed2", "config.json")), "reference speedrun run not in runs/")
class MatchedArmsTests(unittest.TestCase):
    def test_four_arms_differ_only_in_hybrid_and_timer_settings_and_use_the_speedrun_reward(self):
        from diagnostics import hybrid_pilot as hp
        base = hp.reference_overrides()
        cfgs = {arm: hp.resolve(arm, "m.json", "lib", 1000, 1, base)[0] for arm in hp.ARMS}
        differing = hp.verify_matched(cfgs)
        self.assertEqual(set(differing), {"features.timers", "hybrid.allow_non_production", "hybrid.library", "hybrid.manifest"})
        for c in cfgs.values():
            self.assertEqual(c["reward"]["objective"], "speedrun")
            self.assertEqual(c["mask"]["mode"], "stationary")
        self.assertEqual(cfgs["A_standard"]["ppo"], cfgs["D_hybrid_timers"]["ppo"])
        self.assertTrue(cfgs["C_standard_timers"]["features"]["timers"] and not cfgs["B_hybrid"]["features"]["timers"])
        cfgs["B_hybrid"]["ppo"]["ent_coef"] = 0.5
        with self.assertRaises(SystemExit):
            hp.verify_matched(cfgs)


if __name__ == "__main__":
    unittest.main()

