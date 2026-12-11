"""The four PPO policy variants (Standard, Skill-aware, Single-step Hybrid, Multi-step Hybrid): classification from the resolved configuration,
the Training form's checks (lab.server.build_run with spec["variant"]), and the real action and observation spaces of each variant.
Uses temporary fixtures only; nothing trains, discovers or contacts an LLM."""
import json
import os
import re
import shutil
import tempfile
import unittest

from lab import model_class as MC
from lab import server as S
from skillforge import config as C
from tests.helpers import needs_native

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATIC = os.path.join(ROOT, "lab", "static")
IDS = ["standard", "skill_aware", "hybrid_single_step", "hybrid_multi_step"]


class Classification(unittest.TestCase):
    def test_four_variants_are_declared_once_and_match_the_pages(self):
        self.assertEqual(list(MC.VARIANT_IDS), IDS)
        common = open(os.path.join(STATIC, "common.js"), encoding="utf-8").read()
        self.assertEqual(re.findall(r'\{ id: "(\w+)", label: "([^"]+)"', common), [
            ("standard", "Standard PPO"), ("skill_aware", "Skill-aware PPO"), ("hybrid_single_step", "Single-step Hybrid PPO"), ("hybrid_multi_step", "Multi-step Hybrid PPO")])
        for v in IDS:
            self.assertEqual(MC.variant_label(v), next(l for i, l in re.findall(r'\{ id: "(\w+)", label: "([^"]+)"', common) if i == v))

    def test_each_variant_from_the_resolved_configuration(self):
        hy = {"manifest": "m.json", "library": "lib"}
        cases = {
            "standard": ({"hybrid": {"manifest": ""}}, ("none", False, None, "primitive")),
            "skill_aware": ({"hybrid": dict(hy, availability_only=True)}, ("none", True, None, "primitive")),
            "hybrid_single_step": ({"hybrid": dict(hy)}, ("single_step", False, 1, "primitive+capabilities")),
            "hybrid_multi_step": ({"hybrid": dict(hy, max_option_steps=20)}, ("multi_step", False, 20, "primitive+capabilities")),
        }
        for want, (cfg, (execution, observes, steps, space)) in cases.items():
            c = MC.classify(cfg, {"algorithm": "MaskablePPO"})
            self.assertEqual((c["variant"], c["execution"], c["observations"]["capabilities"], c["max_option_steps"], c["action_space"]),
                             (want, execution, observes, steps, space), want)

    def test_hybrid_with_capability_observations_is_not_skill_aware(self):
        for extra, level in (({"skill_obs": True}, "skill"), ({"skill_obs": True, "skill_obs_outcomes": True}, "outcomes")):
            for steps, want in ((1, "hybrid_single_step"), (10, "hybrid_multi_step")):
                c = MC.classify({"hybrid": dict({"manifest": "m.json", "max_option_steps": steps}, **extra)}, None)
                self.assertEqual((c["variant"], c["observations"]["level"], c["observations"]["capabilities"]), (want, level, True))
        # the same holds when only meta.json is left: a hybrid checkpoint (meta.hybrid) with a skill_obs record
        c = MC.classify({}, {"hybrid": {"manifest_hash": "ab"}, "skill_obs": {"outcomes": False}})
        self.assertEqual((c["variant"], c["observations"]["level"]), ("hybrid_single_step", "skill"))

    def test_skill_aware_from_meta_alone_and_with_richer_observations(self):
        c = MC.classify(None, {"algorithm": "MaskablePPO", "skill_availability_features": {"manifest": "runs/lib/manifests/m.json"}})
        self.assertEqual((c["variant"], c["label"], c["observations"]["level"], c["capability_set"]["manifest"]), ("skill_aware", "Skill-aware PPO", "availability", "runs/lib/manifests/m.json"))
        c = MC.classify({"hybrid": {"manifest": "m.json", "availability_only": True, "skill_obs": True}}, {"skill_availability_features": {}, "skill_obs": {"outcomes": False}})
        self.assertEqual((c["variant"], c["observations"]["level"]), ("skill_aware", "skill"))

    def test_names_never_matter_and_an_empty_set_is_standard(self):
        c = MC.classify({"hybrid": {"manifest": ""}, "name": "skill_aware_hybrid_multi"}, {"algorithm": "PPO"})
        self.assertEqual(c["variant"], "standard")
        self.assertEqual(MC.classify({"hybrid": {"availability_only": True}}, None)["variant"], "standard")     # no capability set, nothing to observe


class TrainingForm(unittest.TestCase):
    def setUp(self):
        self.runs = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.runs, True)
        lib = os.path.join(self.runs, "lib")
        os.makedirs(os.path.join(lib, "skills"))
        os.makedirs(os.path.join(lib, "manifests"))
        with open(os.path.join(lib, "library.json"), "w") as f:
            json.dump({"skills": {}}, f)
        self.hash = "cd" * 32
        with open(os.path.join(lib, "manifests", f"nonproduction_{self.hash}.json"), "w") as f:
            json.dump({"manifest_hash": self.hash, "production": False, "skills": [{"skill_id": "s1", "version": 1, "name": "flee"}]}, f)
        self.orig = S.RUNS_DIR
        S.RUNS_DIR = self.runs
        self.addCleanup(lambda: setattr(S, "RUNS_DIR", self.orig))
        self.man = S.manifest_choices()[0]["id"]

    def spec(self, variant, extra="", hybrid=True, **kw):
        s = {"objective": "speedrun", "timesteps": "100000", "seed": "2", "name": "pv_test", "weights": {}, "advanced": {}, "variant": variant, "extra_sets": extra}
        if hybrid:
            s["hybrid"] = {"manifest": self.man, "allow_non_production": True}
        return dict(s, **kw)

    def plan(self, *a, **kw):
        return S.build_run(self.spec(*a, **kw))

    def test_standard(self):
        p = self.plan("standard", hybrid=False)
        self.assertTrue(p["ok"], p["errors"])
        self.assertEqual((p["variant"], p["classification"]["label"]), ("standard", "Standard PPO"))
        self.assertFalse(any(s.startswith("hybrid.") for s in p["sets"]))
        self.assertFalse(self.plan("standard")["ok"])                       # a capability set contradicts Standard PPO

    def test_skill_aware_generates_the_availability_only_configuration(self):
        p = self.plan("skill_aware")
        self.assertTrue(p["ok"], p["errors"])
        self.assertIn("hybrid.availability_only=true", p["sets"])
        cfg = p["_config"]
        self.assertTrue(cfg["hybrid"]["availability_only"] and cfg["hybrid"]["manifest"])
        self.assertNotIn("max_option_steps", cfg["hybrid"])                  # no option duration is written
        self.assertEqual((p["variant"], p["classification"]["variant"], p["classification"]["action_space"]), ("skill_aware", "skill_aware", "primitive"))
        self.assertEqual(p["classification"]["observations"]["level"], "availability")
        # the explicit line is not duplicated, richer observations are optional, and the variant stays Skill-aware
        p2 = self.plan("skill_aware", "hybrid.availability_only=true\nhybrid.skill_obs=true")
        self.assertTrue(p2["ok"], p2["errors"])
        self.assertEqual(sum(s == "hybrid.availability_only=true" for s in p2["sets"]), 1)
        self.assertEqual((p2["variant"], p2["classification"]["observations"]["level"]), ("skill_aware", "skill"))

    def test_skill_aware_rejects_a_capability_set_gap_and_an_option_duration(self):
        no_set = self.plan("skill_aware", hybrid=False)
        self.assertFalse(no_set["ok"])
        self.assertTrue(any("needs a capability set" in e for e in no_set["errors"]), no_set["errors"])
        dur = self.plan("skill_aware", "hybrid.max_option_steps=5")
        self.assertFalse(dur["ok"])
        self.assertTrue(any("option duration" in e for e in dur["errors"]), dur["errors"])
        off = self.plan("skill_aware", "hybrid.availability_only=false")
        self.assertFalse(off["ok"])
        # the Training page appends its own "=true" switch line after the typed lines: a typed "=false" is still reported, not overridden
        both = self.plan("skill_aware", "hybrid.availability_only=false\nhybrid.availability_only=true")
        self.assertFalse(both["ok"])
        self.assertTrue(any("availability_only = true" in e for e in both["errors"]), both["errors"])

    def test_single_and_multi_step(self):
        s = self.plan("hybrid_single_step")
        self.assertTrue(s["ok"], s["errors"])
        self.assertEqual((s["classification"]["variant"], s["classification"]["max_option_steps"]), ("hybrid_single_step", 1))
        self.assertFalse(any("availability_only" in x or "max_option_steps" in x for x in s["sets"]))
        self.assertFalse(self.plan("hybrid_single_step", "hybrid.availability_only=true")["ok"])
        self.assertFalse(self.plan("hybrid_single_step", "hybrid.max_option_steps=5")["ok"])
        m = self.plan("hybrid_multi_step", "hybrid.max_option_steps=20")
        self.assertTrue(m["ok"], m["errors"])
        self.assertEqual((m["classification"]["variant"], m["classification"]["max_option_steps"]), ("hybrid_multi_step", 20))
        self.assertFalse(self.plan("hybrid_multi_step")["ok"])                                  # a multi-step run needs a duration of 2 or more
        self.assertFalse(self.plan("hybrid_multi_step", "hybrid.max_option_steps=1")["ok"])
        self.assertFalse(self.plan("hybrid_multi_step", "hybrid.max_option_steps=5\nhybrid.availability_only=true")["ok"])

    def test_hybrid_with_observations_stays_hybrid(self):
        p = self.plan("hybrid_single_step", "hybrid.skill_obs=true\nhybrid.skill_obs_outcomes=true")
        self.assertTrue(p["ok"], p["errors"])
        self.assertEqual((p["classification"]["variant"], p["classification"]["observations"]["level"]), ("hybrid_single_step", "outcomes"))

    def test_unknown_variant_and_older_callers(self):
        self.assertFalse(self.plan("skill_awre")["ok"])
        old = S.build_run(dict(self.spec(None), variant=None))                                  # no variant named: the earlier behaviour, classified from the settings
        self.assertTrue(old["ok"], old["errors"])
        self.assertEqual(old["classification"]["variant"], "hybrid_single_step")

    def test_saved_configurations_remember_and_reload_their_variant(self):
        saved = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, saved, True)
        orig = S.SAVED_DIR
        S.SAVED_DIR = saved
        self.addCleanup(lambda: setattr(S, "SAVED_DIR", orig))
        for variant, extra in (("skill_aware", ""), ("hybrid_multi_step", "hybrid.max_option_steps=20")):
            spec = self.spec(variant, extra)
            doc = S.save_config({"name": f"v_{variant}", "spec": spec})["config"]
            self.assertEqual(doc["policy_variant"], variant)
            loaded = S.load_saved(f"v_{variant}")["spec"]
            again = S.build_run(dict(loaded, name="pv_again", variant=variant))
            self.assertTrue(again["ok"], again["errors"])
            self.assertEqual(again["training_hash"], S.build_run(dict(spec, name="pv_again"))["training_hash"])
        rows = {r["name"]: r["policy_variant"] for r in S.saved_configs()}
        self.assertEqual(rows, {"v_skill_aware": "skill_aware", "v_hybrid_multi_step": "hybrid_multi_step"})
        # an older saved file without the field is classified from its --set lines
        self.assertEqual(S.saved_variant({"experiment_type": "hybrid_ppo", "sets": ["hybrid.availability_only=true"]}), "skill_aware")
        self.assertEqual(S.saved_variant({"experiment_type": "hybrid_ppo", "sets": ["hybrid.max_option_steps=10"]}), "hybrid_multi_step")
        self.assertEqual(S.saved_variant({"experiment_type": "standard_ppo", "sets": []}), "standard")

    def test_the_page_offers_all_four_variants(self):
        html = open(os.path.join(STATIC, "experiments.html"), encoding="utf-8").read()
        self.assertEqual(re.findall(r'name="ppo-type" value="(\w+)"', html), IDS)
        self.assertIn("variants", S.bootstrap_info())
        self.assertEqual([v["id"] for v in S.bootstrap_info()["variants"]], IDS)


@needs_native
class Spaces(unittest.TestCase):
    """The real environments of the four variants: action space and observation space, built from the generated configurations."""

    def test_action_and_observation_spaces(self):
        from skillforge.envs import make_env
        from skillforge.skills.experimental import ExperimentalLibrary
        from skillforge.skills.hybrid_env import SKILL_OBS_KEY
        from tests.test_capability import PROVENANCE, SRC_ENV, qualified_record
        with tempfile.TemporaryDirectory() as d:
            lib = ExperimentalLibrary(os.path.join(d, "lib"))
            lib.register_experimental(SRC_ENV, "a", "d", {}, qualified_record(SRC_ENV), PROVENANCE)
            path = os.path.join(d, "m.json")
            with open(path, "w") as f:
                json.dump(lib.snapshot(), f)
            base = ['mask.mode="stationary"', 'reward.objective="speedrun"', f"hybrid.manifest={json.dumps(path)}", f"hybrid.library={json.dumps(lib.root)}",
                    "hybrid.allow_non_production=true", "hybrid.allow_experimental=true"]
            cfgs = {
                "standard": C.load_config(None, ['mask.mode="stationary"', 'reward.objective="speedrun"']),
                "skill_aware": C.load_config(None, base + ["hybrid.availability_only=true"]),
                "skill_aware+obs": C.load_config(None, base + ["hybrid.availability_only=true", "hybrid.skill_obs=true"]),
                "hybrid_single_step": C.load_config(None, base),
                "hybrid_single_step+obs": C.load_config(None, base + ["hybrid.skill_obs=true"]),
                "hybrid_multi_step": C.load_config(None, base + ["hybrid.max_option_steps=5"]),
            }
            want = {  # action space size, capability observation keys in the observation space, classified variant
                "standard": (5, set(), "standard"),
                "skill_aware": (5, {"skill_availability"}, "skill_aware"),
                "skill_aware+obs": (5, {"skill_availability", SKILL_OBS_KEY}, "skill_aware"),
                "hybrid_single_step": (6, set(), "hybrid_single_step"),
                "hybrid_single_step+obs": (6, {SKILL_OBS_KEY}, "hybrid_single_step"),
                "hybrid_multi_step": (6, set(), "hybrid_multi_step"),
            }
            for name, cfg in cfgs.items():
                env = make_env(cfg, noop_max=0)
                try:
                    n, keys, variant = want[name]
                    self.assertEqual(env.action_space.n, n, name)
                    self.assertEqual({k for k in env.observation_space.spaces if k in ("skill_availability", SKILL_OBS_KEY)}, keys, name)
                    self.assertEqual(MC.classify(cfg, None)["variant"], variant, name)
                    obs, _ = env.reset()
                    self.assertEqual({k for k in obs if k in ("skill_availability", SKILL_OBS_KEY)}, keys, name)      # the observation really carries it
                    if "skill_availability" in keys:
                        self.assertEqual(env.observation_space["skill_availability"].shape, (1,))
                        self.assertEqual(obs["skill_availability"].shape, (1,))
                finally:
                    env.close()


if __name__ == "__main__":
    unittest.main()
