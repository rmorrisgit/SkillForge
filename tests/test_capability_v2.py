"""capability_v2: separate version, retained and diagnostic-only criteria, protocol validation, verified pool independence, exact-availability decoys, tier separation."""
import copy
import json
import os
import tempfile
import unittest

import numpy as np

from skillforge import config as C
from skillforge.discovery import capability as cap1
from skillforge.discovery import capability_v2 as cap
from skillforge.skills.experimental import ExperimentalLibrary
from skillforge.skills.hybrid import HybridActionSpace
from skillforge.skills.library import RegistrationError
from skillforge.skills.runtime import compile_skill, source_hash
from tests.helpers import needs_native
from tests.test_capability import PROVENANCE, SRC, good_record

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROLES = {"random": "rand", "constant": "const", "positive": "pos"}
PASS_IND = {"passed": True, "violations": []}


def rec(effect=0.8):
    r = good_record()
    r["dev"]["mean_effect"] = effect
    return r


def failing(r, name):
    for x in r["dev"]["requirements"]:
        if x["name"] == name:
            x["passed"] = False
    return r


def pool(cand=None, hist=(30, 25, 0, 10, 5)):
    return {"cand": {"record": cand or rec(), "action_hist": list(hist)},
            "rand": {"record": failing(rec(0.08), "objective_effect"), "action_hist": [9, 9, 9, 12, 13]},
            "const": {"record": failing(failing(rec(0.26), "objective_effect"), "margin_over_random"), "action_hist": [50, 0, 0, 0, 0]},
            "pos": {"record": rec(0.875), "action_hist": [0, 10, 5, 6, 3]}}


def pools(**kw):
    return {9061: pool(**kw), 9071: pool(**kw)}


def verdict(p, ind=PASS_IND):
    return cap.qualify(p, ROLES, ind)


class SpecTests(unittest.TestCase):
    def test_v2_is_a_separate_frozen_version_and_v1_is_unchanged(self):
        self.assertEqual(cap.spec_hash(), "cf106521b536308e")
        self.assertEqual(cap1.spec_hash(), "618719b4e8e16861")
        self.assertEqual(cap.NAME, "capability_v2")
        self.assertNotEqual(cap.SPEC["independent_pools"]["seeds"], cap1.SPEC["independent_pools"]["seeds"])
        self.assertFalse(set(cap.SPEC["independent_pools"]["seeds"]) & {9021, 9031, 9032, 9011})
        self.assertIn("v1", cap.SPEC["designed_after"]["note"])
        self.assertEqual(cap.SPEC["designed_after"]["v1_spec_hash"], cap1.spec_hash())

    def test_freeze_and_verify_refuse_a_changed_threshold(self):
        changed = copy.deepcopy(cap.SPEC)
        changed["specialist"]["min_effect_margin_over_control"] = 0.1
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "f.json")
            cap.freeze(p)
            cap.verify(p)
            with self.assertRaises(cap1.FreezeError):
                cap.verify(p, changed)

    def test_no_game_vocabulary(self):
        text = open(os.path.join(ROOT, "skillforge", "discovery", "capability_v2.py"), encoding="utf-8").read().lower()
        for ident in ("pellet_accounting", "pellet_advantage"):
            text = text.replace(ident, "")
        for word in ("ghost", "pellet", "pacman", "pac-man", "maze", "frightened", "power pill"):
            self.assertNotIn(word, text)


class GatingTests(unittest.TestCase):
    def test_a_good_skill_qualifies_and_controls_validate_the_protocol(self):
        v = verdict(pools())
        self.assertTrue(v["protocol"]["valid"])
        self.assertTrue(v["verdicts"]["cand"]["qualified"])
        self.assertFalse(v["verdicts"]["rand"]["qualified"])
        self.assertFalse(v["verdicts"]["const"]["qualified"])

    def test_persistence_and_strategic_benefit_are_diagnostic_only(self):
        r = rec()
        for c in ("1", "5", "20"):
            for ref in ("policy", "random_legal"):
                r["pcf"]["references"][cap.SPEC["primary_reference"]]["cells"][c][ref]["240"] = {"net": -0.5, "death_ub": 0.05 if c != "5" else 0.9, "skill_only_death": 0.05 if c != "5" else 0.9}
        v = verdict(pools(cand=r))
        self.assertTrue(v["verdicts"]["cand"]["qualified"])                                  # commit-5 death and every net benefit are not gates
        rep = v["verdicts"]["cand"]["pools"]["9061"]["reported"]
        self.assertEqual(set(rep["commits"]), {"1", "5", "20"})
        self.assertEqual(rep["commits"]["1"]["policy"]["net"], -0.5)
        self.assertFalse(rep["persistence_v1_rule_would_pass"])

    def test_retained_requirements_still_gate(self):
        for name in ("execution_reliable", "legal_actions", "deterministic", "bounded_cost", "sufficient_evidence", "coverage", "objective_effect", "margin_over_random", "success_fraction"):
            self.assertFalse(verdict(pools(cand=failing(rec(), name)))["verdicts"]["cand"]["qualified"], name)
        r = rec()
        r["gate_requirements"]["20"][0]["passed"] = False
        self.assertFalse(verdict(pools(cand=r))["verdicts"]["cand"]["qualified"])

    def test_non_degeneracy_gates(self):
        self.assertFalse(verdict(pools(hist=(60, 0, 0, 0, 0)))["verdicts"]["cand"]["qualified"])
        self.assertFalse(verdict(pools(hist=(41, 9, 0, 0, 0)))["verdicts"]["cand"]["qualified"])
        self.assertTrue(verdict(pools(hist=(40, 10, 0, 0, 0)))["verdicts"]["cand"]["qualified"])

    def test_catastrophic_downside_gates_at_commit_one_and_twenty_not_five(self):
        for commit, expect in (("1", False), ("20", False), ("5", True)):
            r = rec()
            r["pcf"]["references"][cap.SPEC["primary_reference"]]["cells"][commit]["policy"]["240"] = {"net": 0.2, "death_ub": 0.11, "skill_only_death": 0.05}
            self.assertEqual(verdict(pools(cand=r))["verdicts"]["cand"]["qualified"], expect, commit)
        r = rec()
        r["pcf"]["references"][cap.SPEC["primary_reference"]]["cells"]["20"]["policy"]["240"] = {"net": 0.2, "death_ub": 0.05, "skill_only_death": 0.21}
        self.assertFalse(verdict(pools(cand=r))["verdicts"]["cand"]["qualified"])

    def test_margin_over_the_constant_control_is_required(self):
        self.assertFalse(verdict(pools(cand=rec(0.40)))["verdicts"]["cand"]["qualified"])      # 0.40 - 0.26 < 0.20
        self.assertTrue(verdict(pools(cand=rec(0.47)))["verdicts"]["cand"]["qualified"])

    def test_both_frozen_pools_are_required(self):
        p = pools()
        one = {9061: p[9061]}
        self.assertFalse(verdict(one)["verdicts"]["cand"]["qualified"])
        self.assertFalse(verdict({9021: p[9061], 9031: p[9071]})["verdicts"]["cand"]["qualified"])     # v1's pool seeds are not v2's
        weak = pools()
        weak[9071]["cand"]["record"] = failing(rec(), "coverage")
        self.assertFalse(verdict(weak)["verdicts"]["cand"]["qualified"])                       # one failing pool is enough to reject

    def test_an_invalid_protocol_voids_every_verdict(self):
        p = pools()
        p[9061]["rand"]["record"] = rec(0.9)                                                    # the random control is not rejected
        v = verdict(p)
        self.assertFalse(v["protocol"]["valid"])
        self.assertFalse(v["verdicts"]["cand"]["qualified"])
        p = pools()
        p[9071]["pos"]["record"] = failing(rec(0.875), "coverage")                              # the positive control is rejected
        self.assertFalse(verdict(p)["verdicts"]["cand"]["qualified"])

    def test_independence_is_verified_not_assumed(self):
        self.assertFalse(verdict(pools(), None)["verdicts"]["cand"]["qualified"])
        self.assertFalse(verdict(pools(), {"passed": False, "violations": ["x"]})["verdicts"]["cand"]["qualified"])
        stats = [{"kind": "reference_points", "a": 9061, "b": 9021, "shared_state_share": 0.05, "shared_game_prefix_share": 0.0}]
        self.assertTrue(cap.check_independence(stats)["passed"])
        stats.append({"kind": "single_step_scenarios", "a": 9061, "b": 505, "shared_state_share": 0.2, "shared_game_prefix_share": None})
        self.assertFalse(cap.check_independence(stats)["passed"])
        stats = [{"kind": "reference_points", "a": 9061, "b": 9021, "shared_state_share": 0.0, "shared_game_prefix_share": 0.03}]
        self.assertFalse(cap.check_independence(stats)["passed"])
        self.assertFalse(cap.check_independence([])["passed"])


class DecoyTests(unittest.TestCase):
    KEEP = "NOOP if NOOP in STATE.legal_actions else STATE.legal_actions[0]"

    def test_replacement_happens_only_where_the_original_action_is_legal(self):
        src = "def skill(state):\n    if state.player.blocked:\n        return None\n    return UP\n"
        out, n = cap.decoy_source(src, self.KEEP)
        self.assertEqual(n, 1)
        self.assertIn("UP in state.legal_actions", out)
        self.assertIn("return None", out)
        compile_skill(out)

    def test_parameter_name_is_followed_and_helpers_untouched(self):
        src = "def helper(x):\n    return x\n\ndef skill(s):\n    return helper(UP)\n"
        out, n = cap.decoy_source(src, self.KEEP)
        self.assertEqual(n, 1)
        self.assertIn("s.legal_actions", out)
        self.assertIn("return x", out)
        compile_skill(out)

    @needs_native
    def test_availability_is_identical_state_by_state_including_where_the_action_is_illegal(self):
        from skillforge.envs import make_env, raw_observation
        from skillforge.skills.api import build_state
        orig_src = "def skill(state):\n    return UP\n"                                       # UP is illegal in some states: the original is masked there
        for template in (self.KEEP, "STATE.legal_actions[(STATE.time.ticks * 31 + STATE.player.tile[0] * 7 + STATE.player.tile[1] * 13) % len(STATE.legal_actions)]"):
            dsrc, _ = cap.decoy_source(orig_src, template)
            orig, decoy = compile_skill(orig_src), compile_skill(dsrc)
            env = make_env(C.load_config(None, ["mask.mode=\"stationary\"", "reward.objective=\"speedrun\""]), noop_max=0)
            env.reset()
            masked_somewhere = acted = 0
            for t in range(300):
                st = build_state(raw_observation(env), t, "stationary", timers=env.unwrapped.timers())
                a, b = orig.run(st, 400), decoy.run(st, 400)
                self.assertEqual((a.applicable, a.usable), (b.applicable, b.usable))
                masked_somewhere += a.applicable and not a.usable
                acted += a.usable and b.action != a.action
                _, _, term, trunc, _ = env.step(int(np.random.default_rng(t).integers(0, 5)))
                if term or trunc:
                    env.reset()
            self.assertGreater(masked_somewhere, 0)                                          # the illegal-action case was actually exercised
            self.assertGreater(acted, 0)                                                      # and the decoy really acts differently elsewhere
            env.close()


class TierTests(unittest.TestCase):
    def test_a_v2_qualification_registers_in_the_experimental_library_only(self):
        with tempfile.TemporaryDirectory() as d:
            q = verdict(pools())["verdicts"]["cand"]
            q["source_sha256"] = source_hash(SRC)
            lib = ExperimentalLibrary(d)
            lib.register_experimental(SRC, "v2_a", "d", {}, q, PROVENANCE)
            m = lib.snapshot()
            self.assertEqual(m["skills"][0]["acceptance_mode"], "capability_v2")
            self.assertEqual((m["tier"], m["production"]), ("experimental", False))
            with self.assertRaises(ValueError):
                HybridActionSpace.from_manifest(m, lib, allow_non_production=True)
            HybridActionSpace.from_manifest(m, lib, allow_non_production=True, allow_experimental=True)

    def test_unqualified_or_unfrozen_records_are_refused(self):
        with tempfile.TemporaryDirectory() as d:
            lib = ExperimentalLibrary(d)
            q = verdict(pools(cand=failing(rec(), "coverage")))["verdicts"]["cand"]
            q["source_sha256"] = source_hash(SRC)
            with self.assertRaises(RegistrationError):
                lib.register_experimental(SRC, "x", "d", {}, q, PROVENANCE)
            good = verdict(pools())["verdicts"]["cand"]
            good["source_sha256"] = source_hash(SRC)
            with self.assertRaises(RegistrationError):
                lib.register_experimental(SRC, "x", "d", {}, dict(good, spec_hash="0" * 16), PROVENANCE)
            with self.assertRaises(RegistrationError):
                lib.register_experimental(SRC, "x", "d", {}, dict(good, spec="capability_v3"), PROVENANCE)
            self.assertEqual(lib.skills(), [])


class V1UnchangedTests(unittest.TestCase):
    def test_v1_qualification_still_gates_on_persistence(self):
        from tests.test_capability import pools as p1
        r = good_record()
        r["pcf"]["references"][cap1.SPEC["primary_reference"]]["cells"]["1"]["random_legal"]["240"] = {"net": 0.05, "death_ub": 0.02, "skill_only_death": 0.05}
        self.assertFalse(cap1.qualify(p1(r))["qualified"])
        self.assertTrue(cap1.qualify(p1())["qualified"])


if __name__ == "__main__":
    unittest.main()
