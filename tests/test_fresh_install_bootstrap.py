"""Targeted regression tests for bootstrap.py (legacy + strict native and WASM engine builds).

    .\\.venv\\Scripts\\python -W ignore -m unittest tests.test_fresh_install_bootstrap -v
"""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import bootstrap as BS


class TestBootstrapStrictAndLegacyTargets(unittest.TestCase):
    def test_bootstrap_defines_all_four_engine_targets(self):
        self.assertTrue(BS.NATIVE_LIB.endswith("pacman_core.dll" if os.name == "nt" else "pacman_core.so"))
        self.assertTrue(BS.NATIVE_STRICT_LIB.endswith("pacman_core_strict.dll" if os.name == "nt" else "pacman_core_strict.so"))
        self.assertTrue(BS.WASM_LIB.endswith(os.path.join("web", "pacman_core.wasm")))
        self.assertTrue(BS.WASM_STRICT_LIB.endswith(os.path.join("web", "pacman_core_strict.wasm")))

    def test_build_inputs_track_strict_and_legacy_sources_separately(self):
        leg_nat = [os.path.basename(p) for p in BS.build_inputs(wasm=False, strict=False)]
        str_nat = [os.path.basename(p) for p in BS.build_inputs(wasm=False, strict=True)]
        leg_wasm = [os.path.basename(p) for p in BS.build_inputs(wasm=True, strict=False)]
        str_wasm = [os.path.basename(p) for p in BS.build_inputs(wasm=True, strict=True)]

        self.assertIn("pacman_core.c", leg_nat)
        self.assertNotIn("pacman_core_strict.c", leg_nat)
        self.assertIn("pacman_core_strict.c", str_nat)
        self.assertNotIn("pacman_core.c", str_nat)
        self.assertIn("pacman_wasm.c", leg_wasm)
        self.assertNotIn("pacman_wasm_strict.c", leg_wasm)
        self.assertIn("pacman_wasm_strict.c", str_wasm)
        self.assertNotIn("pacman_wasm.c", str_wasm)

    def test_all_four_compiled_binaries_exist_and_load(self):
        for path in (BS.NATIVE_LIB, BS.NATIVE_STRICT_LIB, BS.WASM_LIB, BS.WASM_STRICT_LIB):
            self.assertTrue(os.path.isfile(path), f"Missing compiled binary: {path}")
            self.assertGreater(os.path.getsize(path), 1000, f"Suspiciously small binary: {path}")
        from pacman_gym.env import PacmanEnv
        for cm in ("legacy", "strict"):
            env = PacmanEnv(collision_mode=cm)
            obs, _ = env.reset(seed=1)
            self.assertIsNotNone(obs)
            env.step(0)
            env.close()


if __name__ == "__main__":
    unittest.main()
