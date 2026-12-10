"""Predictive capabilities: the scoring-function language, bounded simulation, reference capabilities, the predictive library tier,
hybrid integration and the predictive discovery pathway (mocked)."""
import json
import os
import tempfile
import unittest

import numpy as np

from tests.helpers import needs_native, synthetic_raw

SCORE = '''\
def score(state, outcome):
    if outcome.life_lost:
        return None
    return outcome.pellets_eaten
'''


class LanguageTests(unittest.TestCase):
    def test_compose_adds_marker_defaults_and_skeleton_and_is_idempotent(self):
        from skillforge.predictive.language import compose, is_predictive, scoring_part
        src = compose(SCORE)
        self.assertTrue(is_predictive(src))
        self.assertIn("HORIZON = 20", src)
        self.assertIn('CONTINUATION = "controller"', src)
        self.assertIn("def skill(state):", src)
        self.assertEqual(compose(src), src)
        self.assertNotIn("def skill", scoring_part(src))
        self.assertIn("def score", scoring_part(src))

    def test_compose_rejects_what_is_not_a_scoring_function(self):
        from skillforge.predictive.language import ComposeError, compose
        for bad in ("def skill(state):\n    return 0\n", "def score(outcome):\n    return 1\n", "HORIZON = 500\n" + SCORE,
                    'CONTINUATION = "ppo"\n' + SCORE, "def predict(s, h, c):\n    return ()\n" + SCORE):
            with self.assertRaises(ComposeError, msg=bad):
                compose(bad)

    def test_a_skill_written_by_the_author_is_replaced_by_the_skeleton(self):
        from skillforge.predictive.language import WRAPPER, compose
        src = compose(SCORE + "\ndef skill(state):\n    return 3\n")
        self.assertIn(WRAPPER.strip(), src)
        self.assertNotIn("return 3", src)

    def test_reactive_skills_cannot_call_predict(self):
        from skillforge.skills.runtime import SkillValidationError, compile_skill
        with self.assertRaises(SkillValidationError):
            compile_skill("def skill(state):\n    return predict(state, 10, 'controller')[0].action\n")
        self.assertEqual(compile_skill("def skill(state):\n    return None\n").kind, "reactive")

    def test_without_a_simulator_a_predictive_capability_is_unavailable(self):
        from skillforge.predictive.language import compose
        from skillforge.skills.api import build_state
        from skillforge.skills.runtime import compile_skill
        sk = compile_skill(compose(SCORE))
        r = sk.run(build_state(synthetic_raw()))
        self.assertEqual(r.error_kind, "no_simulator")
        self.assertFalse(r.usable)


@needs_native
class SimulatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from pacman_gym import PacmanEnv
        from skillforge.predictive.simulator import Simulator
        cls.env, cls.sim = PacmanEnv(), Simulator()
        cls.env.reset()
        rng = np.random.default_rng(1)
        for _ in range(180):
            cls.env.step(cls.env.baseline_action() if rng.random() > 0.2 else int(rng.integers(0, 5)))

    @classmethod
    def tearDownClass(cls):
        cls.env.close()
        cls.sim.close()

    def ctx(self):
        from skillforge.predictive.simulator import SimContext
        return SimContext(self.sim, live=self.env)

    def test_one_outcome_per_legal_action_deterministic_and_live_env_untouched(self):
        from skillforge.envs import raw_observation  # noqa: F401  (import check only)
        from skillforge.masking import action_mask
        h = self.env.state_hash(full=True)
        obs = self.env._get_obs()
        a, b = self.ctx().outcomes(20, "controller"), self.ctx().outcomes(20, "controller")
        self.assertEqual(a, b)
        self.assertEqual([o["action"] for o in a], [int(x) for x in np.flatnonzero(action_mask(obs, "stationary"))])
        self.assertEqual(self.env.state_hash(full=True), h)
        for cont in ("keep", "hunt"):
            self.ctx().outcomes(12, cont)
        self.assertEqual(self.env.state_hash(full=True), h)

    def test_shared_heading_rollout_equals_a_direct_branch(self):
        from skillforge.skills.api import DIR_TO_ACTION
        heading = DIR_TO_ACTION[int(self.env._obs.pacman[2])]
        outs = {o["action"]: o for o in self.ctx().outcomes(25, "controller")}
        direct = self.sim.branch(self.env.save_state(), heading, 25, "controller")
        self.assertEqual(outs[heading], direct)

    def test_outcome_pellets_match_an_independent_replay(self):
        snap = self.env.save_state()
        o = self.sim.branch(snap, 3, 30, "controller")
        f = self.env.fork()
        try:
            dots0 = f._obs.dots_eaten
            f.step(3)
            for _ in range(o["steps"] - 1):
                f.step(f.baseline_action())
            self.assertEqual(f._obs.dots_eaten - dots0, o["pellets_eaten"])
        finally:
            f.close()

    def test_cache_is_shared_and_budget_is_enforced(self):
        from skillforge.predictive.simulator import SimContext, SimulationBudgetExceeded, Simulator
        ctx = self.ctx()
        hits = self.sim.stats["cache_hits"]
        ctx.outcomes(20, "controller")
        ctx.outcomes(20, "controller")
        self.assertEqual(self.sim.stats["cache_hits"], hits + 1)
        small = Simulator(max_sim_steps=60)
        try:
            c = SimContext(small, snapshot=self.env.save_state())
            c.outcomes(10, "controller")
            with self.assertRaises(SimulationBudgetExceeded):
                c.outcomes(20, "keep")
        finally:
            small.close()

    def test_reference_capabilities_run_legally_within_budget(self):
        from skillforge.predictive.reference import all_composed
        from skillforge.skills.api import build_state
        from skillforge.skills.runtime import compile_skill
        skills = {n: compile_skill(s) for n, s in all_composed().items()}
        env = self.env.fork()
        rng = np.random.default_rng(5)
        acted = {n: 0 for n in skills}
        try:
            obs, info = env._get_obs(), env._get_info()
            for _ in range(250):
                st = build_state(obs, info["ticks"], "stationary", timers=env.timers(), sim=self.ctx_for(env))
                for n, sk in skills.items():
                    r = sk.run(st, 20000)
                    self.assertIsNone(r.error_kind, (n, r.error))
                    if r.applicable:
                        self.assertIn(r.action, st.get("legal_actions"))
                        acted[n] += 1
                obs, _, done, _, info = env.step(env.baseline_action() if rng.random() > 0.3 else int(rng.integers(0, 5)))
                if done:
                    obs, info = env.reset()
        finally:
            env.close()
        self.assertTrue(all(v > 0 for v in acted.values()), acted)

    def ctx_for(self, env):
        from skillforge.predictive.simulator import SimContext
        return SimContext(self.sim, live=env)


@needs_native
class LibraryAndHybridTests(unittest.TestCase):
    def test_reference_library_manifest_and_hybrid_space(self):
        from pacman_gym import PacmanEnv
        from skillforge.predictive.library import build_reference_library
        from skillforge.predictive.simulator import SimContext, Simulator
        from skillforge.skills.hybrid import HybridActionSpace
        from skillforge.skills.library import Library, load_manifest
        with tempfile.TemporaryDirectory() as d:
            lib, manifest, path = build_reference_library(d)
            self.assertFalse(manifest["production"])
            self.assertEqual([r["origin"] for r in manifest["skills"]], ["human_reference"] * 3)
            self.assertEqual({lib.get(r["skill_id"])[0]["origin_class"] for r in manifest["skills"]}, {"human_reference"})
            with self.assertRaises(ValueError):
                HybridActionSpace.from_manifest(load_manifest(path), Library(d))                  # non-production: refused by default
            space = HybridActionSpace.from_manifest(load_manifest(path), Library(d), allow_non_production=True)
            self.assertTrue(space.needs_simulation)
            self.assertEqual(len(space.training_metadata()["predictive"]["skills"]), 3)
            env, sim = PacmanEnv(), Simulator()
            try:
                obs, info = env.reset()
                for _ in range(120):
                    obs, _, _, _, info = env.step(env.baseline_action())
                h = env.state_hash(full=True)
                res = space.resolve(obs, info["ticks"], env.timers(), sim=SimContext(sim, live=env))
                self.assertEqual(env.state_hash(full=True), h)
                self.assertEqual(len(res.mask), 8)
                for i, r in enumerate(res.results):
                    if r.usable:
                        self.assertTrue(res.mask[5 + i])
                        self.assertTrue(res.mask[r.action])
                blind = space.resolve(obs, info["ticks"], env.timers())                              # no simulator: every capability unavailable
                self.assertFalse(blind.mask[5:].any())
            finally:
                env.close()
                sim.close()

    def test_production_library_refuses_predictive_reports_and_origins(self):
        from skillforge.predictive.language import compose
        from skillforge.predictive.library import PredictiveLibrary
        from skillforge.skills.library import Library, RegistrationError
        from skillforge.skills.runtime import source_hash
        src = compose(SCORE)
        report = {"accepted": True, "status": "accepted", "failed_requirements": [], "source_sha256": source_hash(src), "protocol": {"mode": "predictive_dev"}}
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(RegistrationError):
                Library(d).register(src, "x", "d", {"situation": "any", "metric": "m"}, "a", report, {"provider": "ollama"}, "llm")
            plib = PredictiveLibrary(os.path.join(d, "p"))
            with self.assertRaises(RegistrationError):
                plib.register(src, "x", "d", {"situation": "any", "metric": "m"}, "a", report, {"provider": "mock"}, "llm")   # llm origin needs a real provider
            rec = plib.register(src, "x", "d", {"situation": "any", "metric": "m"}, "a", report, {"provider": "mock"}, "mock")
            self.assertEqual((rec["origin"], rec["tier"]), ("mock_predictive", "predictive"))
            with self.assertRaises(RegistrationError):
                plib.register(src, "x", "d", {"situation": "any", "metric": "m"}, "a", dict(report, protocol={"mode": "global"}), {}, "mock")


@needs_native
class DiscoveryPathwayTests(unittest.TestCase):
    def test_mocked_predictive_discovery_registers_with_provenance(self):
        from skillforge.discovery.cli import main
        with tempfile.TemporaryDirectory() as d:
            code = main(["demo-predictive", "--library", d, "--set", "predictive.gameplay.max_steps=400",
                         "--set", "predictive.advice_max_states=20"])
            self.assertEqual(code, 0)
            idx = json.load(open(os.path.join(d, "library.json")))
            self.assertEqual(len(idx["skills"]), 1)
            rec = json.load(open(os.path.join(d, "skills", idx["skills"][0]["skill_id"], "v1", "record.json")))
            self.assertEqual(rec["origin"], "mock_predictive")
            self.assertEqual(rec["acceptance"]["mode"], "predictive_dev")
            self.assertEqual(rec["provenance"]["origin"], "mock")
            run = os.path.join(d, "discovery", os.listdir(os.path.join(d, "discovery"))[0])
            cands = sorted(os.listdir(os.path.join(run, "candidates")))
            first = json.load(open(os.path.join(run, "candidates", cands[0], "candidate.json")))
            self.assertEqual(first["format_retries_used"], 1)                     # the reply without score() was repaired, not evaluated

    def test_library_cli_keeps_origins_apart(self):
        import contextlib
        import io
        from skillforge.discovery.cli import main
        from skillforge.predictive.library import build_reference_library
        cfg = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "discovery_predictive.toml")
        with tempfile.TemporaryDirectory() as d:
            build_reference_library(d)
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                self.assertEqual(main(["library", "snapshot", "--config", cfg, "--library", d]), 2)                 # no origin given: refused
            self.assertIn("--origin", err.getvalue())
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(main(["library", "snapshot", "--origin", "llm_predictive", "--config", cfg, "--library", d]), 2)  # none of that origin
                self.assertEqual(main(["library", "show", "pred_001", "--config", cfg, "--library", d]), 0)
                self.assertEqual(main(["library", "snapshot", "--origin", "human_reference", "--config", cfg, "--library", d]), 0)
            self.assertIn("human_reference", out.getvalue())

    def test_reactive_pathway_is_unchanged_by_default(self):
        from skillforge.discovery import config as dcfg
        cfg = dcfg.resolve({})
        self.assertEqual(cfg["discovery"]["capability_kind"], "reactive")
        with self.assertRaises(dcfg.DiscoveryConfigError):
            dcfg.resolve({"discovery": {"capability_kind": "predictive"}})          # K0 would ask for skill(state)


if __name__ == "__main__":
    unittest.main()
