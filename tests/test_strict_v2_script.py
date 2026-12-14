"""diagnostics/strict_v2_collect_and_train.py (the recovered producer of the strict joint BC models): portable root, and an explicit error
instead of a silent fallback when the mixed-75k variant's legacy demos are missing. Nothing is trained."""
import os
import sys
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


class StrictV2ScriptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cwd = os.getcwd()
        from diagnostics import strict_v2_collect_and_train as S          # importing chdirs to the repository root
        os.chdir(cwd)
        cls.S = S

    def test_root_is_this_checkout(self):
        self.assertEqual(os.path.normcase(os.path.abspath(self.S.ROOT)), os.path.normcase(ROOT))
        src = open(os.path.join(ROOT, "diagnostics", "strict_v2_collect_and_train.py"), encoding="utf-8").read()
        self.assertNotIn("Users\\", src)

    def test_missing_75k_demos_stop_the_mixed_variant(self):
        with mock.patch.object(self.S, "SRC_PRIM_DEMOS", os.path.join(ROOT, "runs", "does_not_exist", "demos.npz")):
            with self.assertRaisesRegex(FileNotFoundError, "mix_prim75k"):
                self.S.train_strict_approach2("x", None, {}, mix_prim75k=True)

    def test_recorded_settings_of_the_used_variant(self):
        import inspect
        src = inspect.getsource(self.S.main)
        self.assertIn('train_strict_approach2("S2_joint_auxprim_15k", d, dmeta, epochs=12, aux_prim_coef=0.5, label_smooth=0.08, seed=1)', src)
        self.assertIn("pairs=15000, segment=1000, explore=0.10, fresh_share=0.40, seed=9980", src)
        defaults = inspect.signature(self.S.train_strict_approach2).parameters
        self.assertEqual((defaults["batch"].default, defaults["lr"].default, defaults["mix_prim75k"].default), (512, 1e-3, False))


if __name__ == "__main__":
    unittest.main()
