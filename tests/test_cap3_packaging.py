"""Targeted compatibility and behavioural tests for Capability 3 (abstain_escape_h40) packaging,
3-capability mixed-tier manifest, 7->8 hybrid warm-start, 3-capability marginal ablation, and saved configs."""
import argparse
import json
import os
import tempfile
import unittest

import numpy as np
import torch

from diagnostics.cap3_prototypes import EXISTING_API_SOURCES
from diagnostics.gameplay_eval import ablation_conditions, capability_info, play, summarize
from skillforge import config as C
from skillforge.envs import make_env, make_vec_env, raw_observation
from skillforge.evaluate import load_model, policy_act, run_config
from skillforge.predictive.simulator import SimContext, Simulator
from skillforge.predictive.ties import policy_of
from skillforge.skills.api import build_state
from skillforge.skills.hybrid_env import build_space, find_hybrid
from skillforge.skills.library import Library, MixedLibrary, load_manifest, normalize_source, resolve_path, source_hash
from skillforge.skills.runtime import compile_skill
from skillforge.train import load_experiment
from tests.cap3_fixtures import stage_config, tiny_two_capability_run
from tests.helpers import require_historical_artifacts

LIB_CAP3 = "runs/scratch/abstain_escape_h40_library"
MANIFEST_3CAP = "runs/scratch/exp001_h60_abstain_escape_h40_mixed/mixed_manifest.json"
WARMSTART_8ACT = "runs/scratch/bcft_exp001_h60_to_8act_warmstart"
SRC_2CAP_RUN = "runs/bcft_exp001_safe_looping_h60_600k_200k_s1"


class _FakeSimContext:
    """Deterministic stub SimContext to unit-test tie-abstain-v2, scoring terms, and death_step fallback directly."""

    def __init__(self, outs, groups):
        self._outs = tuple(outs)
        self._groups = dict(groups)
        self.simulator = type("_Sim", (), {"max_horizon": 60})()

    def outcomes(self, horizon, continuation):
        assert horizon == 40 and continuation == "controller"
        return self._outs

    def future_groups(self, horizon, continuation):
        assert horizon == 40 and continuation == "controller"
        return self._groups


def _outcome(action, *, life_lost=False, game_over=False, death_step=-1, level_cleared=False,
             pellets_eaten=0, end_safe_tiles=20, end_pellet_distance=5,
             power_pellets_eaten=0, ghosts_eaten=0, dangerous_near_power_pellet=0):
    return {
        "action": int(action), "horizon": 40, "continuation": "controller", "steps": 40,
        "life_lost": bool(life_lost), "death_step": int(death_step), "game_over": bool(game_over),
        "level_cleared": bool(level_cleared), "pellets_eaten": int(pellets_eaten),
        "first_pellet_step": 1 if pellets_eaten else -1, "power_pellets_eaten": int(power_pellets_eaten),
        "first_power_pellet_step": 1 if power_pellets_eaten else -1,
        "dangerous_near_power_pellet": int(dangerous_near_power_pellet),
        "ghosts_eaten": int(ghosts_eaten), "score_gain": 10 * int(pellets_eaten),
        "min_ghost_distance": 3, "first_tile": (14, 23), "end_tile": (14, 23),
        "end_danger_distance": 5, "end_pellet_distance": int(end_pellet_distance),
        "end_safe_tiles": int(end_safe_tiles), "end_power_pellet_distance": -1,
        "end_pellets_remaining": 100, "end_isolated_pellets": 0, "isolated_pellets_start": 0,
        "frightened_ghosts_end": 0, "frightened_ticks_left_end": 0,
    }


def _danger_raw(env):
    """Advance until a dangerous ghost is within 8 maze tiles (or place one deterministically in raw obs)."""
    obs, info = env.reset(seed=101)
    raw = raw_observation(env)
    # Build a synthetic copy with ghost 0 dangerous right near Pac-Man so applies(state) == True
    r = {k: np.array(v, copy=True) for k, v in raw.items()}
    px, py = int(r["pacman"][0]), int(r["pacman"][1])
    r["ghosts"][0][0] = px + 16   # 2 tiles right
    r["ghosts"][0][1] = py
    r["ghosts"][0][3] = 1         # chase (dangerous)
    return r, info


class TestCap3BehaviouralParity(unittest.TestCase):
    def test_packaged_source_matches_screened_prototype_and_provenance(self):
        lib = Library(resolve_path(LIB_CAP3))
        rec, src = lib.get("pred_002", 1)
        expected_src = normalize_source(EXISTING_API_SOURCES["p1_abstain_escape_h40"])
        self.assertEqual(src, expected_src)
        self.assertEqual(rec["sha256"], source_hash(expected_src))
        self.assertEqual(rec["origin"], "human_reference")
        self.assertEqual(rec["acceptance"]["mode"], "human_reference")
        self.assertEqual(rec["tier"], "predictive")
        self.assertEqual(rec["name"], "abstain_escape_h40")
        self.assertEqual(policy_of(src), "abstain_v2")

    def test_tie_abstention_survival_scoring_and_death_step_fallback(self):
        _, src = Library(resolve_path(LIB_CAP3)).get("pred_002", 1)
        packaged = compile_skill(src)
        prototype = compile_skill(EXISTING_API_SOURCES["p1_abstain_escape_h40"])

        cfg = C.load_config(None, ['mask.mode="stationary"'])
        env = make_env(cfg, noop_max=0)
        try:
            raw_danger, info = _danger_raw(env)

            # 1. Distinct futures tied for best -> tie-abstain-v2 MUST return None
            outs_tied = [
                _outcome(0, pellets_eaten=2, end_safe_tiles=20, end_pellet_distance=4),
                _outcome(3, pellets_eaten=2, end_safe_tiles=20, end_pellet_distance=4),
                _outcome(4, life_lost=True, death_step=10),
            ]
            ctx_tied = _FakeSimContext(outs_tied, {0: 0, 1: 1, 2: 2, 3: 3, 4: 4})
            st_tied = build_state(raw_danger, int(info["ticks"]), "stationary", sim=ctx_tied)
            r_pkg = packaged.run(st_tied, 20000)
            r_pro = prototype.run(st_tied, 20000)
            self.assertIsNone(r_pkg.error_kind)
            self.assertIsNone(r_pkg.action)
            self.assertEqual(r_pkg.action, r_pro.action)

            # 2. Equivalent futures (NOOP=0 and heading=3 in same future_group) tied for best -> MUST NOT abstain!
            ctx_equiv = _FakeSimContext(outs_tied, {0: 0, 1: 1, 2: 2, 3: 0, 4: 4})
            st_equiv = build_state(raw_danger, int(info["ticks"]), "stationary", sim=ctx_equiv)
            r_pkg = packaged.run(st_equiv, 20000)
            r_pro = prototype.run(st_equiv, 20000)
            self.assertEqual(r_pkg.action, 0)
            self.assertEqual(r_pkg.action, r_pro.action)

            # 3. Wasted power pellet penalty (-40) + escape room (end_safe_tiles) preference
            outs_score = [
                _outcome(0, pellets_eaten=3, end_safe_tiles=10, power_pellets_eaten=1, ghosts_eaten=0, dangerous_near_power_pellet=0),  # 30+20-5-40 = 5
                _outcome(3, pellets_eaten=1, end_safe_tiles=30, end_pellet_distance=3),                                                # 10+60-3 = 67
            ]
            ctx_score = _FakeSimContext(outs_score, {0: 0, 1: 1, 2: 2, 3: 3, 4: 4})
            st_score = build_state(raw_danger, int(info["ticks"]), "stationary", sim=ctx_score)
            r_pkg = packaged.run(st_score, 20000)
            r_pro = prototype.run(st_score, 20000)
            self.assertEqual(r_pkg.action, 3)
            self.assertEqual(r_pkg.action, r_pro.action)

            # 4. death_step fallback: ALL legal actions lose a life -> MUST pick strictly latest death_step (not None!)
            outs_all_die = [
                _outcome(0, life_lost=True, death_step=6),
                _outcome(3, life_lost=True, death_step=24),
                _outcome(4, life_lost=True, death_step=12),
            ]
            ctx_die = _FakeSimContext(outs_all_die, {0: 0, 1: 1, 2: 2, 3: 3, 4: 4})
            st_die = build_state(raw_danger, int(info["ticks"]), "stationary", sim=ctx_die)
            r_pkg = packaged.run(st_die, 20000)
            r_pro = prototype.run(st_die, 20000)
            self.assertEqual(r_pkg.action, 3)
            self.assertEqual(r_pkg.action, r_pro.action)

            # 5. Live simulator parity over 40 real env steps
            sim = Simulator(mask_mode="stationary")
            try:
                env.reset(seed=202)
                for _ in range(40):
                    raw = raw_observation(env)
                    pe = env.unwrapped
                    s1 = build_state(raw, int(pe._obs.ticks), "stationary", timers=pe.timers(), sim=SimContext(sim, live=pe))
                    s2 = build_state(raw, int(pe._obs.ticks), "stationary", timers=pe.timers(), sim=SimContext(sim, live=pe))
                    a1 = packaged.run(s1, 20000)
                    a2 = prototype.run(s2, 20000)
                    self.assertEqual((a1.action, a1.usable, a1.error_kind), (a2.action, a2.usable, a2.error_kind))
                    _, _, term, trunc, _ = env.step(int(pe.baseline_action()))
                    if term or trunc:
                        break
            finally:
                sim.close()
        finally:
            env.close()


class TestCap3ManifestWarmstartAndAblation(unittest.TestCase):
    def _fixture_models(self, directory):
        from diagnostics import hybrid_warmstart as hw
        source = os.path.join(directory, "source")
        output = os.path.join(directory, "expanded")
        tiny_two_capability_run(source)
        hw.main(argparse.Namespace(run=source, out=output, capabilities=3, checkpoint=None,
                 manifest=resolve_path(MANIFEST_3CAP), init_prob=0.02, bias=None, sample_steps=12))
        return source, output

    def test_three_cap_mixed_manifest_and_warmstart_preserve_weights_and_policy(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._check_warmstart(*self._fixture_models(tmp))

    def test_historical_three_cap_warmstart_preserves_weights_and_policy(self):
        require_historical_artifacts(self, os.path.join(SRC_2CAP_RUN, "config.json"), os.path.join(SRC_2CAP_RUN, "meta.json"), os.path.join(SRC_2CAP_RUN, "model.zip"),
                                     os.path.join(WARMSTART_8ACT, "model.zip"))
        self._check_warmstart(SRC_2CAP_RUN, WARMSTART_8ACT)

    def _check_warmstart(self, source_run, warmstart):
        manifest = load_manifest(MANIFEST_3CAP)
        self.assertEqual(manifest["tier"], "mixed")
        self.assertEqual(manifest["action_space_size"], 8)
        self.assertFalse(manifest["production"])
        self.assertEqual([s["action_index"] for s in manifest["skills"]], [5, 6, 7])
        self.assertEqual([s["skill_id"] for s in manifest["skills"]], ["exp_001", "pred_001", "pred_002"])
        self.assertEqual([s["origin"] for s in manifest["skills"]], ["llm_experimental", "human_reference", "human_reference"])

        # Rows 5 and 6 match the 2-cap source run exactly
        with open(os.path.join(source_run, "meta.json"), encoding="utf-8") as f:
            src_meta = json.load(f)
        for i in range(2):
            s = src_meta["hybrid"]["skills"][i]
            t = manifest["skills"][i]
            self.assertEqual((s["skill_id"], s["version"], s["sha256"]), (t["skill_id"], t["version"], t["sha256"]))

        # MixedLibrary loads all 3 skills cleanly
        sources = MixedLibrary().load_sources(manifest)
        self.assertEqual(len(sources), 3)

        # Warm-start model preserves ALL weights and rows 0..6 bit-identically, zero weight on row 7
        from sb3_contrib import MaskablePPO
        src_model = load_model(source_run)
        ws_model = MaskablePPO.load(os.path.join(warmstart, "model.zip"), device="cpu")
        self.assertEqual(int(src_model.action_space.n), 7)
        self.assertEqual(int(ws_model.action_space.n), 8)
        sd_s, sd_w = src_model.policy.state_dict(), ws_model.policy.state_dict()
        for k, v in sd_s.items():
            if not k.startswith("action_net"):
                self.assertTrue(torch.equal(v, sd_w[k]), f"weight mismatch in {k}")
        self.assertTrue(torch.equal(sd_s["action_net.weight"], sd_w["action_net.weight"][:7]))
        self.assertTrue(torch.equal(sd_s["action_net.bias"], sd_w["action_net.bias"][:7]))
        self.assertTrue(torch.equal(sd_w["action_net.weight"][7], torch.zeros_like(sd_w["action_net.weight"][7])))

        # Masking action 7 in the 8-action env reproduces the 7-action source policy's distribution
        exp = load_experiment("bcft_3cap_abstain_escape_h40_200k")
        cfg8 = C.load_config(None, C.cli_sets(exp["sets"], exp["objective"], exp["timesteps"], exp["seed"], None, None))
        env8 = make_env(cfg8, noop_max=0)
        try:
            obs, _ = env8.reset(seed=17)
            h = find_hybrid(env8)
            self.assertEqual(h.action_space.n, 8)
            h.disabled_actions = {7}
            m8 = h.action_masks()
            self.assertFalse(bool(m8[7]))
            with torch.no_grad():
                o7 = src_model.policy.obs_to_tensor(obs)[0]
                o8 = ws_model.policy.obs_to_tensor(obs)[0]
                p7 = src_model.policy.get_distribution(o7, action_masks=m8[:7][None]).distribution.probs.cpu().numpy()[0]
                p8 = ws_model.policy.get_distribution(o8, action_masks=m8[None]).distribution.probs.cpu().numpy()[0]
            self.assertAlmostEqual(float(p8[7]), 0.0, places=7)
            self.assertLess(float(np.max(np.abs(p7 - p8[:7]))), 1e-6)
        finally:
            env8.close()

    def test_three_cap_ablation_conditions_and_without7_execution(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._check_ablation(*self._fixture_models(tmp))

    def test_historical_three_cap_ablation_conditions_and_without7_execution(self):
        require_historical_artifacts(self, os.path.join(SRC_2CAP_RUN, "config.json"), os.path.join(WARMSTART_8ACT, "model.zip"))
        self._check_ablation(SRC_2CAP_RUN, WARMSTART_8ACT)

    def _check_ablation(self, source_run, warmstart):
        exp = load_experiment("bcft_3cap_abstain_escape_h40_200k")
        cfg8 = C.load_config(None, C.cli_sets(exp["sets"], exp["objective"], exp["timesteps"], exp["seed"], None, None))
        cfg8["env"]["max_episode_steps"] = 25

        # Full ablation: available + 3 marginal leave-one-out + 3 solo + removed = 8 conditions
        full = ablation_conditions(cfg8, ablate_capabilities=True)
        self.assertEqual(
            [m for m, _, _ in full],
            [
                "available",
                "without_5_ra_safe_pellet_0_s1",
                "without_6_safe_looping_h60",
                "without_7_abstain_escape_h40",
                "only_5_ra_safe_pellet_0_s1",
                "only_6_safe_looping_h60",
                "only_7_abstain_escape_h40",
                "removed",
            ],
        )
        self.assertEqual(full[3], ("without_7_abstain_escape_h40", False, {7}))
        self.assertEqual(full[6], ("only_7_abstain_escape_h40", False, {5, 6}))

        # Marginal-only ablation: available + 3 leave-one-out + removed = 5 conditions
        marg = ablation_conditions(cfg8, ablate_marginal=True)
        self.assertEqual(
            [m for m, _, _ in marg],
            [
                "available",
                "without_5_ra_safe_pellet_0_s1",
                "without_6_safe_looping_h60",
                "without_7_abstain_escape_h40",
                "removed",
            ],
        )

        # 2-cap backward compatibility check
        cfg7 = run_config(source_run)
        c7 = ablation_conditions(cfg7, ablate_capabilities=True)
        self.assertEqual(len(c7), 4)
        self.assertEqual([m for m, _, _ in c7], ["available", "only_5_ra_safe_pellet_0_s1", "only_6_safe_looping_h60", "removed"])

        # Live execution of without_7 condition reports per_capability for 5, 6, 7 with 7 disabled
        from sb3_contrib import MaskablePPO
        ws_model = MaskablePPO.load(os.path.join(warmstart, "model.zip"), device="cpu")
        caps = capability_info(cfg8)
        venv = make_vec_env(cfg8, 1, noop_max=0)
        try:
            h = find_hybrid(venv.envs[0])
            h.disabled_actions = {7}
            games = play(venv, policy_act(ws_model, cfg8, venv, True), 1, 10000, disabled_actions={7})
            s = summarize(games, capabilities=caps, disabled_actions={7})
            pc = s["capability"]["per_capability"]
            self.assertEqual(sorted(pc.keys()), ["5", "6", "7"])
            self.assertTrue(pc["5"]["enabled"])
            self.assertTrue(pc["6"]["enabled"])
            self.assertFalse(pc["7"]["enabled"])
            self.assertEqual(pc["7"]["selections"], 0)
        finally:
            venv.close()

    def test_saved_experiment_configs_cleanly_separate_stability_tuning(self):
        self._check_stability(stage_config("bcft_2cap_exp001_h60_200k"))

    def test_historical_saved_run_config_matches_stability_comparison(self):
        require_historical_artifacts(self, os.path.join(SRC_2CAP_RUN, "config.json"))
        self._check_stability(run_config(SRC_2CAP_RUN))

    def _check_stability(self, c_2cap):
        e_base = load_experiment("bcft_3cap_abstain_escape_h40_200k")
        e_stab = load_experiment("bcft_3cap_abstain_escape_h40_stable_200k")
        c_base = C.load_config(None, C.cli_sets(e_base["sets"], e_base["objective"], e_base["timesteps"], e_base["seed"], None, None))
        c_stab = C.load_config(None, C.cli_sets(e_stab["sets"], e_stab["objective"], e_stab["timesteps"], e_stab["seed"], None, None))

        # Reward weights, mask, features, and observation setup unchanged from 2-cap run
        self.assertEqual(c_base["reward"], c_2cap["reward"])
        self.assertEqual(c_stab["reward"], c_2cap["reward"])
        self.assertEqual(c_base["mask"], c_2cap["mask"])
        self.assertEqual(c_base["features"], c_2cap["features"])
        self.assertEqual(c_base["eval"]["freq"], 250000)
        self.assertEqual(c_stab["eval"]["freq"], 250000)

        # Base config matches 2-cap PPO hyperparameters exactly
        self.assertEqual(c_base["ppo"], c_2cap["ppo"])
        # Stability config differs ONLY in learning_rate, clip_range, and ent_coef
        self.assertAlmostEqual(c_stab["ppo"]["learning_rate"], 5e-5)
        self.assertAlmostEqual(c_stab["ppo"]["clip_range"], 0.1)
        self.assertAlmostEqual(c_stab["ppo"]["ent_coef"], 0.005)
        for k in ("n_steps", "batch_size", "n_epochs", "gamma", "gae_lambda", "vf_coef", "max_grad_norm"):
            self.assertEqual(c_stab["ppo"][k], c_base["ppo"][k])


if __name__ == "__main__":
    unittest.main()
