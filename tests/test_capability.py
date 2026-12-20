"""capability_v1: frozen specification, qualification criteria, the experimental tier (it cannot be confused with, or load as, production), decoys, controlled arms."""
import copy
import json
import os
import tempfile
import unittest

import numpy as np

from skillforge import config as C
from skillforge.discovery import capability as cap
from skillforge.skills.experimental import ExperimentalLibrary
from skillforge.skills.hybrid import HybridActionSpace
from skillforge.skills.library import Library, RegistrationError, make_manifest, verify_manifest
from skillforge.skills.runtime import source_hash
from tests.helpers import needs_native

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = "def skill(state):\n    if state.time.ticks % 2 == 0:\n        return None\n    return UP\n"
PROVENANCE = {"provider": "ollama", "run_id": "test"}
SRC_ENV = "def skill(state):\n    if state.time.ticks % 16 < 8:\n        return None\n    return UP\n"      # available on part of the ticks whatever the frame skip is
NEUTRAL = "NOOP if NOOP in state.legal_actions else state.legal_actions[0]"


def cell(net=0.2, ub=0.02, only=0.05):
    return {"net": net, "death_ub": ub, "skill_only_death": only}


def good_record():
    reqs = [{"name": n, "passed": True, "value": 1, "threshold": 0} for n in cap.SPEC["inherited"]["dev"]]
    gate = [{"name": n, "passed": True, "value": 1, "threshold": 0} for n in cap.SPEC["inherited"]["pcf"]]
    cells = {str(c): {"policy": {"240": cell()}, "random_legal": {"240": cell()}} for c in (1, 5, 20)}
    return {"structural_ok": True, "dev": {"requirements": reqs}, "gate_requirements": {"20": gate},
            "pcf": {"references": {cap.SPEC["primary_reference"]: {"cells": cells, "strata": None}}}, "objective": {"situation": "x", "metric": "y"}}


def pools(record=None, hist=(30, 25, 0, 10, 5)):
    r = record or good_record()
    return {9021: {"record": copy.deepcopy(r), "action_hist": list(hist)}, 9031: {"record": copy.deepcopy(r), "action_hist": list(hist)}}


def qualified_record(source=SRC):
    q = cap.qualify(pools())
    q["source_sha256"] = source_hash(source)
    return q


class SpecTests(unittest.TestCase):
    def test_thresholds_are_the_frozen_ones(self):
        s = cap.SPEC
        self.assertEqual(s["non_degeneracy"], {"min_distinct_actions": 2, "max_action_share": 0.80})
        self.assertEqual(s["persistence"], {"commits": [1, 5], "reference": "random_legal", "min_net_benefit": 0.10})
        self.assertEqual(s["safety"]["max_death_increase_upper_bound"], 0.10)
        self.assertEqual(s["safety"]["max_skill_only_death_rate"], 0.20)
        self.assertEqual(s["safety"]["commits"], [1, 20])
        self.assertEqual(s["independent_pools"]["seeds"], [9021, 9031])
        self.assertEqual(s["commits_reported"], [1, 5, 20])
        self.assertEqual(cap.spec_hash(), "618719b4e8e16861")

    def test_a_changed_threshold_changes_the_hash_and_fails_verification(self):
        changed = copy.deepcopy(cap.SPEC)
        changed["persistence"]["min_net_benefit"] = 0.05
        self.assertNotEqual(cap.spec_hash(changed), cap.spec_hash())
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "frozen.json")
            cap.freeze(p)
            cap.verify(p)
            with self.assertRaises(cap.FreezeError):
                cap.verify(p, changed)
            with self.assertRaises(cap.FreezeError):
                cap.verify(os.path.join(d, "missing.json"))

    def test_production_thresholds_and_frozen_protocol_files_are_untouched(self):
        frozen = os.path.join(ROOT, "runs", "protocol_ppo_speedrun_v1.json")
        if os.path.exists(frozen):
            self.assertEqual(json.load(open(frozen))["protocol_hash"], "b34037ac5e9680fa")

    def test_generic_module_has_no_game_vocabulary(self):
        text = open(os.path.join(ROOT, "skillforge", "discovery", "capability.py"), encoding="utf-8").read().lower()
        for ident in ("pellet_accounting", "pellet_advantage"):                          # identifiers of the production protocol's options and requirements
            text = text.replace(ident, "")
        for word in ("ghost", "pellet", "pacman", "pac-man", "maze", "frightened", "power pill"):
            self.assertNotIn(word, text)


class QualifyTests(unittest.TestCase):
    def test_a_good_skill_qualifies_only_with_two_independent_pools(self):
        self.assertTrue(cap.qualify(pools())["qualified"])
        one = {9021: pools()[9021]}
        q = cap.qualify(one)
        self.assertFalse(q["qualified"])
        self.assertTrue(any("independent_pools" in f for f in q["failures"]))
        wrong = {1: pools()[9021], 2: pools()[9031]}
        self.assertFalse(cap.qualify(wrong)["qualified"])                        # not the frozen pool seeds

    def test_constant_skill_is_degenerate(self):
        q = cap.qualify(pools(hist=(60, 0, 0, 0, 0)))
        self.assertFalse(q["qualified"])
        self.assertTrue(any("non_degeneracy" in f for f in q["failures"]))
        q = cap.qualify(pools(hist=(40, 10, 0, 0, 0)))                            # 80% share is allowed, 2 actions
        self.assertTrue(q["qualified"])
        self.assertFalse(cap.qualify(pools(hist=(41, 9, 0, 0, 0)))["qualified"])  # 82%

    def test_persistence_is_judged_at_commit_one_and_five(self):
        r = good_record()
        r["pcf"]["references"][cap.SPEC["primary_reference"]]["cells"]["5"]["random_legal"]["240"] = cell(net=0.05)
        q = cap.qualify(pools(r))
        self.assertFalse(q["qualified"])
        self.assertTrue(all("persistence" in f and "commit5" in f for f in q["failures"] if "persistence" in f))
        r = good_record()
        r["pcf"]["references"][cap.SPEC["primary_reference"]]["cells"]["20"]["random_legal"]["240"] = cell(net=-0.4)   # commit 20 net benefit is reported, not gating
        self.assertTrue(cap.qualify(pools(r))["qualified"])

    def test_downside_is_judged_at_commit_one_and_twenty_separately(self):
        for commit in ("1", "20"):
            r = good_record()
            r["pcf"]["references"][cap.SPEC["primary_reference"]]["cells"][commit]["policy"]["240"] = cell(ub=0.11)
            q = cap.qualify(pools(r))
            self.assertFalse(q["qualified"])
            self.assertTrue(any(f"commit{commit}" in f for f in q["failures"]))
        r = good_record()
        r["pcf"]["references"][cap.SPEC["primary_reference"]]["cells"]["5"]["policy"]["240"] = cell(ub=0.5, only=0.9)      # commit 5 downside is reported only
        self.assertTrue(cap.qualify(pools(r))["qualified"])
        self.assertEqual(set(cap.qualify(pools())["pools"]["9021"]["reported"]["commits"]), {"1", "5", "20"})

    def test_inherited_single_step_requirements_still_gate(self):
        for name in ("execution_reliable", "objective_effect", "margin_over_random"):
            r = good_record()
            for x in r["dev"]["requirements"]:
                if x["name"] == name:
                    x["passed"] = False
            self.assertFalse(cap.qualify(pools(r))["qualified"], name)
        r = good_record()
        r["gate_requirements"]["20"][2]["passed"] = False                           # beats_random_reference or distinct_from_controller
        self.assertFalse(cap.qualify(pools(r))["qualified"])

    def test_erroring_and_missing_evidence_never_qualify(self):
        self.assertFalse(cap.qualify({9021: {"record": {"structural_ok": False, "structural_issues": ["x"]}, "action_hist": None}, 9031: pools()[9031]})["qualified"])
        r = good_record()
        del r["pcf"]
        self.assertFalse(cap.qualify(pools(r))["qualified"])

    def test_production_only_requirements_do_not_gate(self):
        r = good_record()
        r["gate_requirements"]["20"] += [{"name": n, "passed": False, "value": 0, "threshold": 1} for n in ("net_benefit", "pellet_advantage", "no_short_term_trap", "no_harm_x")]
        self.assertTrue(cap.qualify(pools(r))["qualified"])
        self.assertIn("net_benefit", [x["name"] for x in cap.qualify(pools(r))["pools"]["9021"]["reported"]["gate_requirements"]["20"]])


class ProfileTests(unittest.TestCase):
    def test_availability_by_intensity_and_blind_spot(self):
        samples = [(1, False), (2, False), (3, True), (5, True), (5, False), (None, True)]
        p = cap.applicability_profile(samples, [[0, 2], [3, 3], [4, 8], [9, None]])
        self.assertEqual([b["available"] for b in p["bins"]], [0, 1, 1, 0])
        self.assertEqual(p["outside_situation"], {"states": 1, "available": 1})
        self.assertEqual(cap.blind_spot(p, [[0, 2]]), 0.0)
        self.assertIsNone(cap.blind_spot(cap.applicability_profile([(5, True)], [[0, 2]]), [[0, 2]]))


class DecoyTests(unittest.TestCase):
    def test_transform_keeps_none_returns_and_replaces_only_the_entry_functions_actions(self):
        src = ("def helper(x):\n    return x + 1\n\ndef skill(state):\n    if state.player.blocked:\n        return None\n    a = [t for t in state.legal_actions]\n"
               "    if not a:\n        return None\n    if state.time.ticks > 3:\n        return a[0]\n    return a[-1]\n")
        out, n = cap.decoy_source(src, "NOOP")                                      # any neutral expression
        self.assertEqual(n, 2)
        self.assertEqual(out.count("return None"), 2)
        self.assertEqual(out.count("return NOOP"), 2)
        self.assertIn("return x + 1", out)
        from skillforge.skills.runtime import compile_skill
        compile_skill(out)

    def test_decoy_of_a_skill_that_never_acts_changes_nothing(self):
        _, n = cap.decoy_source("def skill(state):\n    return None\n", "NOOP")
        self.assertEqual(n, 0)

    def test_jaccard(self):
        self.assertEqual(cap.jaccard({1, 2}, {1, 2}), 1.0)
        self.assertEqual(cap.jaccard({1, 2}, {2, 3}), 1 / 3)
        self.assertEqual(cap.jaccard(set(), set()), 1.0)


class ExperimentalTierTests(unittest.TestCase):
    def test_experimental_registration_records_the_validated_source_kind(self):
        from skillforge.predictive.language import compose
        predictive = compose("def score(state, outcome):\n    return outcome.pellets_eaten\n")
        with tempfile.TemporaryDirectory() as d:
            lib = ExperimentalLibrary(d)
            for name, source, kind in (("a", SRC, "reactive"), ("b", predictive, "predictive")):
                rec = lib.register_experimental(source, name, "d", {}, qualified_record(source), PROVENANCE)
                persisted, stored = lib.get(rec["skill_id"])
                self.assertEqual(persisted["capability_kind"], kind)
                self.assertEqual((persisted["tier"], persisted["status"]), ("experimental", "experimental"))
                self.assertEqual(source_hash(stored), source_hash(source))

    def rows(self, origin):
        return [{"action_index": 5, "skill_id": "s", "version": 1, "sha256": "0" * 64, "name": "n", "origin": origin, "acceptance_mode": None, "profile": None}]

    def test_experimental_manifest_is_tiered_non_production_and_hash_bound(self):
        m = make_manifest(self.rows("llm_experimental"), tier="experimental")
        self.assertEqual(m["tier"], "experimental")
        self.assertFalse(m["production"])
        verify_manifest(m)
        tampered = dict(m, tier=None)
        with self.assertRaises(RegistrationError):
            verify_manifest(tampered)

    def test_untiered_and_mixed_manifests_refuse_experimental_skills(self):
        with self.assertRaises(RegistrationError):
            make_manifest(self.rows("llm_experimental"))
        with self.assertRaises(RegistrationError):
            make_manifest(self.rows("llm_experimental") + self.rows("llm"), tier="experimental")
        with self.assertRaises(RegistrationError):
            make_manifest(self.rows("llm"), tier="experimental")

    def test_existing_manifests_have_no_tier_key_so_their_hashes_are_unchanged(self):
        m = make_manifest(self.rows("llm"))
        self.assertNotIn("tier", m)
        self.assertTrue(m["production"])

    def test_strict_registration_is_unchanged_and_refuses_experimental_origin(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(RegistrationError):
                Library(d).register(SRC, "n", "d", {}, {}, {"accepted": True}, PROVENANCE, "llm_experimental")
            with self.assertRaises(RegistrationError):
                ExperimentalLibrary(d).register(SRC, "n", "d", {}, {}, {"accepted": True}, PROVENANCE, "llm")

    def test_experimental_registration_needs_a_qualified_record_for_this_source(self):
        with tempfile.TemporaryDirectory() as d:
            lib = ExperimentalLibrary(d)
            good = qualified_record()
            with self.assertRaises(RegistrationError):
                lib.register_experimental(SRC, "a", "d", {}, dict(good, qualified=False), PROVENANCE)
            with self.assertRaises(RegistrationError):
                lib.register_experimental(SRC, "a", "d", {}, dict(good, spec_hash="0" * 16), PROVENANCE)
            with self.assertRaises(RegistrationError):
                lib.register_experimental(SRC.replace("UP", "DOWN"), "a", "d", {}, good, PROVENANCE)
            with self.assertRaises(RegistrationError):
                lib.register_experimental(SRC, "a", "d", {}, good, {"provider": "mock"})                      # not an LLM discovery
            self.assertEqual(lib.skills(), [])
            lib.register_experimental(SRC, "a", "d", {}, good, PROVENANCE)
            with self.assertRaises(RegistrationError):
                lib.register_experimental(SRC, "a", "d", {}, good, PROVENANCE)                                 # written once

    def test_a_production_library_sees_nothing_and_loading_needs_both_flags(self):
        with tempfile.TemporaryDirectory() as d:
            lib = ExperimentalLibrary(d)
            lib.register_experimental(SRC, "a", "d", {}, qualified_record(), PROVENANCE)
            m = lib.snapshot()
            self.assertEqual((m["tier"], m["production"], m["skills"][0]["origin"]), ("experimental", False, "llm_experimental"))
            self.assertTrue(os.path.exists(os.path.join(d, "manifests", f"experimental_{m['manifest_hash']}.json")))
            self.assertEqual(Library(d).skills(), [])                                                         # a production Library reads library.json
            with self.assertRaises(ValueError):
                HybridActionSpace.from_manifest(m, lib)
            with self.assertRaises(ValueError):
                HybridActionSpace.from_manifest(m, lib, allow_non_production=True)                           # the diagnostic opt-in is not enough
            with self.assertRaises(ValueError):
                HybridActionSpace.from_manifest(m, lib, allow_experimental=True)
            space = HybridActionSpace.from_manifest(m, lib, allow_non_production=True, allow_experimental=True)
            self.assertEqual((space.size, space.tier, space.training_metadata()["tier"]), (6, "experimental", "experimental"))
            with self.assertRaises((RegistrationError, KeyError)):
                Library(d).load_sources(m)                                                                    # a production Library cannot resolve the skills

    def test_allow_experimental_cannot_unlock_a_non_experimental_manifest(self):
        m = make_manifest(self.rows("fixture"))
        with self.assertRaises(ValueError):
            HybridActionSpace.from_manifest(m, Library(tempfile.gettempdir()), allow_non_production=True, allow_experimental=True)

    def test_snapshot_refuses_records_that_are_not_experimental(self):
        with tempfile.TemporaryDirectory() as d:
            lib = ExperimentalLibrary(d)
            lib.register_experimental(SRC, "a", "d", {}, qualified_record(), PROVENANCE)
            record_path = os.path.join(lib.skill_dir("exp_001", 1), "record.json")
            rec = json.load(open(record_path))
            rec["origin"] = "llm"
            json.dump(rec, open(record_path, "w"))
            with self.assertRaises(RegistrationError):
                lib.snapshot()


class ConfigTests(unittest.TestCase):
    def test_new_keys_are_optional_and_do_not_enter_saved_configs_or_hashes(self):
        cfg = C.load_config(None, [])
        self.assertNotIn("allow_experimental", cfg["hybrid"])
        self.assertNotIn("availability_only", cfg["hybrid"])
        h = C.training_hash(cfg)
        self.assertEqual(C.training_hash(C.load_config(None, [])), h)
        C.load_config(None, ["hybrid.allow_experimental=true"])
        with self.assertRaises(C.ConfigError):
            C.load_config(None, ["hybrid.not_a_key=true"])

    def test_the_experimental_flags_change_the_training_hash_only_when_set(self):
        with tempfile.TemporaryDirectory() as d:
            m = make_manifest([{"action_index": 5, "skill_id": "s", "version": 1, "sha256": "0" * 64, "name": "n", "origin": "llm_experimental",
                                "acceptance_mode": None, "profile": None}], tier="experimental")
            p = os.path.join(d, "m.json")
            json.dump(m, open(p, "w"))
            sets = ["mask.mode=\"stationary\"", f"hybrid.manifest={json.dumps(p)}", "hybrid.library=\"x\"", "hybrid.allow_non_production=true"]
            plain = C.training_hash(C.load_config(None, sets))
            flagged = C.training_hash(C.load_config(None, sets + ["hybrid.allow_experimental=true"]))
            info = C.training_hash(C.load_config(None, sets + ["hybrid.allow_experimental=true", "hybrid.availability_only=true"]))
            self.assertEqual(len({plain, flagged, info}), 3)


def reference_run():
    """The research speedrun reference when it is in runs/, otherwise a tiny trained speedrun run (tests/reference_fixtures.py) with the same reward and mask."""
    if os.path.exists(os.path.join(ROOT, "runs", "speedrun_1M_maskstationary_seed2", "config.json")):
        return "runs/speedrun_1M_maskstationary_seed2"
    from tests import reference_fixtures as RF
    return next(r["run"] for r in RF.references() if r["name"] == "speedrun_ppo")


class ArmTests(unittest.TestCase):
    def test_arms_differ_only_in_hybrid_keys_and_a_reproduces_the_existing_runs(self):
        from diagnostics import capability_arms as ca
        from diagnostics import hybrid_pilot as hp
        base = hp.reference_overrides(reference_run())
        cfgs = {"A": ca.standard_config(1000, 1, base)}
        for arm in ca.ARMS:
            cfgs[arm] = ca.resolve(arm, "m.json", 1000, 1, base)[0]
        differing = ca.verify_arms(cfgs)
        self.assertTrue(all(k.startswith("hybrid.") for k in differing))
        self.assertTrue(cfgs["C_info"]["hybrid"]["availability_only"] and not cfgs["C"]["hybrid"].get("availability_only"))
        self.assertTrue(cfgs["C"]["hybrid"]["allow_experimental"] and not cfgs["B1"]["hybrid"].get("allow_experimental"))
        for c in cfgs.values():
            self.assertEqual(c["reward"]["objective"], "speedrun")
        self.assertEqual(cfgs["A"]["ppo"], cfgs["C_decoy"]["ppo"])
        cfgs["C"]["ppo"]["ent_coef"] = 0.9
        with self.assertRaises(SystemExit):
            ca.verify_arms(cfgs)
        meta = os.path.join(ROOT, "runs", "speedrun_1M_maskstationary_seed1", "meta.json")
        if os.path.exists(meta):
            self.assertEqual(C.training_hash(ca.standard_config(1000000, 1, base)), json.load(open(meta))["training_hash"])


@needs_native
class EnvironmentTests(unittest.TestCase):
    def setup_lib(self, d):
        lib = ExperimentalLibrary(os.path.join(d, "lib"))
        lib.register_experimental(SRC_ENV, "a", "d", {}, qualified_record(SRC_ENV), PROVENANCE)
        m = lib.snapshot()
        path = os.path.join(d, "m.json")
        json.dump(m, open(path, "w"))
        return lib, m, path

    def config(self, lib, path, *extra):
        return C.load_config(None, ["mask.mode=\"stationary\"", "reward.objective=\"speedrun\"", f"hybrid.manifest={json.dumps(path)}", f"hybrid.library={json.dumps(lib.root)}",
                                    "hybrid.allow_non_production=true", *extra])

    def test_experimental_hybrid_env_needs_the_flag_and_availability_features_keep_five_actions(self):
        from skillforge.envs import make_env
        with tempfile.TemporaryDirectory() as d:
            lib, m, path = self.setup_lib(d)
            with self.assertRaises(ValueError):
                make_env(self.config(lib, path), noop_max=0)
            hyb = make_env(self.config(lib, path, "hybrid.allow_experimental=true"), noop_max=0)
            self.assertEqual(hyb.action_space.n, 6)
            info_env = make_env(self.config(lib, path, "hybrid.allow_experimental=true", "hybrid.availability_only=true"), noop_max=0)
            self.assertEqual(info_env.action_space.n, 5)                                     # no extra actions
            self.assertEqual(info_env.observation_space["skill_availability"].shape, (1,))
            obs, _ = info_env.reset()
            self.assertIn("skill_availability", obs)
            seen = set()
            for _ in range(40):
                obs, _, term, trunc, info = info_env.step(0)
                seen.add(float(obs["skill_availability"][0]))
                self.assertEqual(len(info["skill_availability"]), 1)
                if term or trunc:
                    break
            self.assertEqual(seen, {0.0, 1.0})                                              # the skill is available on part of the ticks
            hyb.close()
            info_env.close()

    def test_decoy_is_available_exactly_where_the_original_is_and_never_acts_differently_than_noop(self):
        from skillforge.envs import make_env
        from skillforge.skills.diagnostic import build_diagnostic_library
        with tempfile.TemporaryDirectory() as d:
            dsrc, n = cap.decoy_source(SRC_ENV, NEUTRAL)
            self.assertEqual(n, 1)
            lib, m = build_diagnostic_library(os.path.join(d, "dec"), [("decoy", "decoy", dsrc)])
            space_d = HybridActionSpace.from_manifest(m, lib, allow_non_production=True)
            lib_o, m_o, path = self.setup_lib(d)
            space_o = HybridActionSpace.from_manifest(m_o, lib_o, allow_non_production=True, allow_experimental=True)
            cfg = C.load_config(None, ["mask.mode=\"stationary\"", "reward.objective=\"speedrun\""])
            env = make_env(cfg, noop_max=0)
            from skillforge.envs import raw_observation
            env.reset()
            both = differing = steps = usable_agree = 0
            for t in range(120):
                raw = raw_observation(env)
                timers = env.unwrapped.timers()
                ro, rd = space_o.resolve(raw, t, timers), space_d.resolve(raw, t, timers)
                steps += 1
                both += ro.results[0].applicable == rd.results[0].applicable            # gating: identical by construction
                usable_agree += int(ro.mask[5]) == int(rd.mask[5])                          # availability after the primitive mask: may differ where the action is illegal
                if ro.mask[5] and rd.mask[5]:
                    self.assertEqual(rd.resolve(5).primitive_action, 0 if rd.primitive_mask[0] else int(np.nonzero(rd.primitive_mask)[0][0]))   # keep going
                    differing += ro.resolve(5).primitive_action != 0
                _, _, term, trunc, _ = env.step(int(np.nonzero(ro.primitive_mask)[0][0]))
                if term or trunc:
                    break
            print(f"decoy availability agreement {both}/{steps}, actions differing from NOOP where both available: {differing}")
            self.assertEqual(both, steps)
            self.assertGreaterEqual(usable_agree / steps, 0.95)
            self.assertGreater(differing, 0)                                                # the decoy really acts differently


if __name__ == "__main__":
    unittest.main()
