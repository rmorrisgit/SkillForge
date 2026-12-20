"""Targeted tests for pre-training capability-selection initialization (bias sweep & frozen-trunk row-7 BC)."""
import os
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch
from sb3_contrib import MaskablePPO

from diagnostics.cap3_init_sweep import (
    SRC_2CAP_RUN,
    build_8act_model,
    export_init_model,
    fit_row7_calibrated,
    fit_row7_teacher_bc,
    gradient_health_stats,
)
from skillforge import config as C
from skillforge.envs import make_env
from skillforge.evaluate import load_model
from skillforge.skills.hybrid_env import find_hybrid
from skillforge.train import load_experiment
from skillforge.skills.library import resolve_path
from tests.cap3_fixtures import stage_config, tiny_two_capability_run
from tests.helpers import require_historical_artifacts

WS_BIAS55 = "runs/scratch/bcft_exp001_h60_to_8act_bias5p5"
WS_BC_P80 = "runs/scratch/bcft_exp001_h60_to_8act_bc_p80"


class TestCap3InitSweep(unittest.TestCase):
    def test_row7_fitters_and_gradient_health(self):
        rng = np.random.default_rng(0)
        n, d = 200, 16
        X = rng.normal(size=(n, d)).astype(np.float32)
        true_w = rng.normal(scale=0.3, size=d).astype(np.float32)
        logS = (X @ true_w + 3.0 + rng.normal(scale=0.1, size=n)).astype(np.float32)
        maxL = (logS - 0.25).astype(np.float32)
        y_teacher = (rng.uniform(size=n) < 0.3).astype(np.float32)
        data = {"X": X, "logS": logS, "maxL": maxL, "y_teacher": y_teacher}

        w_cal, b_cal = fit_row7_calibrated(data, target_prob=0.80, l2=1.0)
        gh = gradient_health_stats(data, w_cal, b_cal)
        self.assertGreater(gh["p7_mean"], 0.72)
        self.assertLess(gh["p7_mean"], 0.88)
        self.assertGreater(gh["det_win_rate_a7"], 0.95)
        self.assertEqual(gh["pct_saturated_gt99"], 0.0)

        w_t, b_t = fit_row7_teacher_bc(data, l2=1e-2, steps=100, lr=5e-2, pos_weight=1.5)
        self.assertEqual(w_t.shape, (d,))
        self.assertTrue(np.isfinite(b_t))

    def test_exported_bias5p5_and_bc_p80_preserve_all_existing_weights_and_masked_policy(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = os.path.join(tmp, "source")
            tiny_two_capability_run(source)
            src = load_model(source)
            cfg8 = stage_config("bcft_3cap_abstain_escape_h40_bc_p80_200k")
            env = make_env(cfg8, noop_max=0)
            try:
                obs, _ = env.reset(seed=23)
                mask = find_hybrid(env).action_masks()[:7]
            finally:
                env.close()
            # A deterministic synthetic calibration dataset exercises the real export and fitters.
            rng = np.random.default_rng(12)
            X = rng.normal(size=(64, src.policy.action_net.weight.shape[1])).astype(np.float32)
            logS = (3 + X[:, 0]).astype(np.float32)
            data = {"X": X, "logS": logS, "maxL": logS - 0.25, "obs_sample": [obs],
                    "masks7": np.tile(mask, (len(X), 1))}
            bias_dir, bc_dir = os.path.join(tmp, "bias"), os.path.join(tmp, "calibrated")
            manifest = resolve_path(cfg8["hybrid"]["manifest"])
            with mock.patch("diagnostics.cap3_init_sweep.collect_bc_dataset", return_value=data):
                export_init_model("constant_bias", bias_dir, bias=5.5, source_run=source, manifest_path=manifest)
                export_init_model("bc_row7_calibrated", bc_dir, target_prob=0.8, source_run=source, manifest_path=manifest)
            self._check_exports(src, cfg8, bias_dir, bc_dir)

    def test_historical_exported_bias5p5_and_bc_p80_preserve_weights_and_policy(self):
        require_historical_artifacts(self, os.path.join(SRC_2CAP_RUN, "model.zip"), os.path.join(SRC_2CAP_RUN, "config.json"),
                                     os.path.join(WS_BIAS55, "model.zip"), os.path.join(WS_BC_P80, "model.zip"))
        self._check_exports(load_model(SRC_2CAP_RUN), stage_config("bcft_3cap_abstain_escape_h40_bc_p80_200k"), WS_BIAS55, WS_BC_P80)

    def _check_exports(self, src, cfg8, bias_dir, bc_dir):
        env8 = make_env(cfg8, noop_max=0)
        try:
            obs, _ = env8.reset(seed=23)
            h = find_hybrid(env8)
            h.disabled_actions = {7}
            m8_off = h.action_masks()
            self.assertFalse(bool(m8_off[7]))
            for ws_dir, expect_zero_w7 in ((bias_dir, True), (bc_dir, False)):
                m8 = MaskablePPO.load(os.path.join(ws_dir, "model.zip"), device="cpu")
                self.assertEqual(int(m8.action_space.n), 8)
                sd_s, sd_m = src.policy.state_dict(), m8.policy.state_dict()
                for k, v in sd_s.items():
                    if not k.startswith("action_net"):
                        self.assertTrue(torch.equal(v, sd_m[k]), f"{ws_dir}: mismatch in {k}")
                self.assertTrue(torch.equal(sd_s["action_net.weight"], sd_m["action_net.weight"][:7]))
                self.assertTrue(torch.equal(sd_s["action_net.bias"], sd_m["action_net.bias"][:7]))
                if expect_zero_w7:
                    self.assertTrue(torch.equal(sd_m["action_net.weight"][7], torch.zeros_like(sd_m["action_net.weight"][7])))
                    self.assertAlmostEqual(float(sd_m["action_net.bias"][7]), 5.5, places=5)
                else:
                    self.assertGreater(float(sd_m["action_net.weight"][7].norm()), 0.1)

                with torch.no_grad():
                    o7 = src.policy.obs_to_tensor(obs)[0]
                    o8 = m8.policy.obs_to_tensor(obs)[0]
                    p7 = src.policy.get_distribution(o7, action_masks=m8_off[:7][None]).distribution.probs.cpu().numpy()[0]
                    p8 = m8.policy.get_distribution(o8, action_masks=m8_off[None]).distribution.probs.cpu().numpy()[0]
                    v7 = float(src.policy.predict_values(o7).cpu().numpy()[0, 0])
                    v8 = float(m8.policy.predict_values(o8).cpu().numpy()[0, 0])
                self.assertAlmostEqual(float(p8[7]), 0.0, places=7)
                self.assertLess(float(np.max(np.abs(p7 - p8[:7]))), 1e-6)
                self.assertEqual(int(np.argmax(p7)), int(np.argmax(p8[:7])))
                self.assertEqual(v7, v8)
        finally:
            env8.close()

    def test_new_experiment_configs_stay_separate_from_previous(self):
        e_prev = load_experiment("bcft_3cap_abstain_escape_h40_200k")
        e_bc = load_experiment("bcft_3cap_abstain_escape_h40_bc_p80_200k")
        e_b55 = load_experiment("bcft_3cap_abstain_escape_h40_bias5p5_200k")
        c_prev = C.load_config(None, C.cli_sets(e_prev["sets"], e_prev["objective"], e_prev["timesteps"], e_prev["seed"], None, None))
        c_bc = C.load_config(None, C.cli_sets(e_bc["sets"], e_bc["objective"], e_bc["timesteps"], e_bc["seed"], None, None))
        c_b55 = C.load_config(None, C.cli_sets(e_b55["sets"], e_b55["objective"], e_b55["timesteps"], e_b55["seed"], None, None))
        self.assertIn("bcft_exp001_h60_to_8act_warmstart", c_prev["train"]["init_model"])
        self.assertIn("bcft_exp001_h60_to_8act_bc_p80", c_bc["train"]["init_model"])
        self.assertIn("bcft_exp001_h60_to_8act_bias5p5", c_b55["train"]["init_model"])
        self.assertEqual(c_bc["reward"], c_prev["reward"])
        self.assertEqual(c_b55["reward"], c_prev["reward"])


if __name__ == "__main__":
    unittest.main()
