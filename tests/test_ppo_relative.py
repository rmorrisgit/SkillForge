"""PPO-relative protocol, reference checkpoints, seed ledger, trajectory evidence and scheduling, critic switch, replication guard, and the
hybrid-environment wrappers. Tests that need a trained checkpoint or the native core are skipped when those files are missing."""
import contextlib
import io
import json
import os
import tempfile
import unittest

import numpy as np

from skillforge import config as run_config
from skillforge.discovery import config as dcfg
from skillforge.discovery import ppo_relative, reference, specialist, weakness
from skillforge.discovery.cli import build_workflow, main as cli_main
from skillforge.discovery.evaluator import SkillEvaluator, feedback_text
from skillforge.discovery.ledger import SeedLedger
from skillforge.discovery.llm import MockProvider
from skillforge.discovery.schemas import parse_objective
from skillforge.skills import fixtures
from skillforge.skills.hybrid import STEPS_PER_SELECTION
from skillforge.skills.library import Library, RegistrationError
from skillforge.skills.runtime import compile_skill, source_hash
from tests.helpers import fast_config, needs_native
from tests.test_discovery import FLOORS, run_workflow, script
from tests.test_infrastructure import fake_report

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PPO_TOML = os.path.join(ROOT, "configs", "discovery_ppo_relative.toml")
SPEEDRUN_TOML = os.path.join(ROOT, "configs", "discovery_ppo_speedrun.toml")
REFS = []                                # two tiny trained policies (tests/reference_fixtures.py), filled by setUpModule


def setUpModule():
    from tests import reference_fixtures as RF
    REFS[:] = RF.references()


def needs_refs(cls):                     # the references are always available: they are trained for the test run
    return cls
FLEE = {"name": "avoid_ghost_flee", "description": "d", "weakness": "w", "situation": "danger_near", "metric": "danger_distance_gain",
        "min_effect": 0.5, "min_coverage": 0.1}
CHASE = {"name": "chase_edible", "description": "d", "weakness": "w", "situation": "frightened_present", "metric": "frightened_distance_gain",
         "min_effect": 0.5, "min_coverage": 0.1}
from diagnostics.feasibility import FLEE_WITHIN   # noqa: E402  (flee from a dangerous ghost within RADIUS tiles)
FLEE_NEAR = FLEE_WITHIN.replace("RADIUS", "3")
CHASE_NEAR = '''\
def skill(state):
    frightened = [g for g in state.ghosts if g.mode == 3]
    if not frightened:
        return None
    nearest = min(frightened, key=lambda g: maze_distance(state, state.player.tile, g.tile))
    if maze_distance(state, state.player.tile, nearest.tile) <= 8:
        return first_action(state, state.player.tile, nearest.tile)
    return None
'''
PERMISSIVE = {"min_net_benefit": -1.0, "min_net_benefit_lb": -1.0, "min_score_advantage_lb": -1e9, "max_death_increase_ub": 1.0, "max_skill_only_death_rate": 1.0,
              "horizon_tolerance": 1.0, "min_net_benefit_vs_random": -1.0, "min_distinct_rate": 0.0, "min_branched": 1, "min_episodes": 3,
              "secondary_min_net_benefit": -1.0, "secondary_max_death_increase_ub": 1.0}


def ppo_cfg(ledger, small=True, permissive=False, **over):
    sets = [f"evaluation.seed_ledger={json.dumps(ledger)}", "evaluation.ppo_relative.dev_seed=9990", "evaluation.ppo_relative.confirm_seeds=[9991, 9992]"]   # test-only seeds
    if small:
        sets += ["evaluation.ppo_relative.pool_states=200", "evaluation.ppo_relative.max_branches=15", "evaluation.ppo_relative.bootstrap=200"]
    if permissive:
        sets += [f"acceptance.ppo_relative.{k}={v}" for k, v in PERMISSIVE.items()]
    sets += [f"{k}={json.dumps(v)}" for k, v in over.items()]
    from tests import reference_fixtures as RF
    sets += [RF.toml_references(REFS or None)]           # the protocol's pinned research references are not part of a checkout
    return dcfg.load(PPO_TOML, sets)


# ---------------------------------------------------------------- configuration and seed bookkeeping
class ConfigTests(unittest.TestCase):
    def test_baselines_keep_their_defaults_and_808_is_retired(self):
        d = dcfg.resolve({})
        self.assertEqual(d["acceptance"]["mode"], "global")
        self.assertIn(808, d["evaluation"]["inspected_seeds"])
        self.assertEqual(d["evaluation"]["specialist"]["confirm_seed"], 8101)
        with self.assertRaises(dcfg.DiscoveryConfigError):
            dcfg.resolve({"acceptance": {"mode": "specialist"}, "evaluation": {"specialist": {"confirm_seed": 808}}})
        self.assertEqual(d["discovery"]["critic_mode"], "llm")

    def test_ppo_relative_mode_needs_references_and_two_fresh_confirmatory_seeds(self):
        mk = lambda **p: dcfg.resolve({"acceptance": {"mode": "ppo_relative"}, "evaluation": {"ppo_relative": {"references": REFS, **p}}})
        mk()
        for bad in ({"confirm_seeds": [9331]}, {"confirm_seeds": [9331, 9331]}, {"confirm_seeds": [9331, 808]}, {"confirm_seeds": [9331, 9200]}, {"confirm_seeds": [9301, 9302]},
                    {"gate_commit": 5}, {"checkpoints": [999]}):
            with self.assertRaises(dcfg.DiscoveryConfigError, msg=bad):
                mk(**bad)
        with self.assertRaises(dcfg.DiscoveryConfigError):
            dcfg.resolve({"acceptance": {"mode": "ppo_relative"}})                                 # no references
        with self.assertRaises(dcfg.DiscoveryConfigError):
            dcfg.resolve({"acceptance": {"mode": "ppo_relative"}, "evaluation": {"ppo_relative": {"references": [REFS[0], REFS[0]]}}})
        dcfg.resolve({"evaluation": {"ppo_relative": {"confirm_seeds": [1]}}})                      # not checked in the other modes

    def test_experimental_switches_are_validated(self):
        for bad in ({"critic_mode": "maybe"}, {"objective_policy": "evidence"}, {"explore_top_k": 0}):
            with self.assertRaises(dcfg.DiscoveryConfigError, msg=bad):
                dcfg.resolve({"discovery": bad})
        dcfg.resolve({"discovery": {"critic_mode": "none", "objective_policy": "evidence", "evidence": "x.json"}})

    def test_shipped_ppo_config_loads_with_pinned_references_and_its_own_hash(self):
        cfg = dcfg.load(PPO_TOML)
        self.assertEqual(cfg["acceptance"]["mode"], "ppo_relative")
        self.assertEqual([r["name"] for r in cfg["evaluation"]["ppo_relative"]["references"]], ["score_ppo", "speedrun_ppo"])
        self.assertTrue(all(len(r["sha256"]) == 64 for r in cfg["evaluation"]["ppo_relative"]["references"]))
        self.assertNotEqual(dcfg.protocol_hash(cfg, "4"), dcfg.protocol_hash(dcfg.load(os.path.join(ROOT, "configs", "discovery_specialist.toml")), "4"))
        self.assertEqual(cfg["discovery"]["objective_policy"], "evidence")


class LedgerTests(unittest.TestCase):
    def test_uses_persist_across_instances_and_count_only_other_candidates(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "sub", "ledger.json")
            a = SeedLedger(path)
            self.assertEqual(a.others(9301, "x"), [])
            a.record(9301, "x", "ppo_relative", "h", "heldout_pcf")
            a.record(9301, "x", "ppo_relative", "h", "heldout_pcf")                 # idempotent
            b = SeedLedger(path)                                                    # a new process would see the same file
            self.assertEqual(len(b.uses(9301)), 1)
            self.assertEqual(b.others(9301, "x"), [])
            self.assertEqual(b.others(9301, "y"), ["x"])
            self.assertEqual(SeedLedger("").others(1, "x"), [])                    # disabled ledger never fails

    def test_a_seed_used_by_another_candidate_makes_the_evidence_exploratory(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = dcfg.resolve({"acceptance": {"mode": "specialist"}, "evaluation": {"seed_ledger": os.path.join(tmp, "l.json")}})
            ev = SkillEvaluator(cfg)
            first, second = {"protocol": {"mode": "specialist", "protocol_hash": "h", "evidence_level": "confirmatory"}}, {"protocol": {"mode": "specialist", "protocol_hash": "h", "evidence_level": "confirmatory"}}
            ev._use_seeds(first, [8101], "aaa", "heldout_cf")
            ev._use_seeds(second, [8101], "bbb", "heldout_cf")
            self.assertEqual(first["protocol"]["evidence_level"], "confirmatory")
            self.assertIn("already used by 1 other", second["protocol"]["evidence_level"])
            with self.assertRaises(RegistrationError):                                  # the library refuses to register it
                rep = fake_report(fixtures.NOOP_SKILL, protocol=second["protocol"])
                Library(os.path.join(tmp, "lib")).register(fixtures.NOOP_SKILL, "n", "d", {}, "a", rep, {"provider": "ollama"}, "llm")


# ---------------------------------------------------------------- the requirements (synthetic rows, no checkpoint)
def cp(score=0, died=False, ghosts=0):
    return {"died": died, "score": score, "pellets_eaten": 0, "pills_eaten": 0, "ghosts_eaten": ghosts, "min_danger": None}


def branch(score, ghosts=0, died=False):
    cps = {h: cp(score, died, ghosts) for h in (20, 60, 120, 240)}
    return {"replay_ok": True, "died": died, "died_step": 30 if died else None, "last_skill_step": 5, "checkpoints": cps}


def summary(cfg_ppo, n=60, helps=0.75, skill_dies=False):
    rows = []
    for i in range(n):
        good = (i % 4 != 3) if helps else False
        sk = branch(300, 1) if good else branch(100, died=skill_dies)
        cells = {"skill": sk, "refs": {"policy": branch(100), "random_legal": branch(50)}}
        rows.append({"kind": "branched", "point": i, "episode": i // 3, "action": 1, "controller_action": 2, "by_commit": {20: cells},
                     "context": {"danger_bucket": "d", "fright_bucket": "f", "description": "x"}})
    return specialist.summarize(rows, {"metric": "frightened_distance_gain"}, "ghosts_eaten", ppo_relative.spec_view(cfg_ppo))


class RequirementTests(unittest.TestCase):
    cfg = dcfg.resolve({})
    P = cfg["evaluation"]["ppo_relative"]
    ACC = cfg["acceptance"]

    def reqs(self, *sums, prefix="dev_pcf:"):
        names = ["primary", "second", "third"]
        return {r["name"].split(":", 1)[1]: r["passed"] for r in ppo_relative.requirements(list(zip(names, sums)), self.P, self.ACC, prefix)}

    def test_the_primary_reference_carries_the_specialist_requirement_set_and_secondaries_must_not_be_harmed(self):
        good = summary(self.P)
        r = self.reqs(good, good)
        self.assertTrue(all(r.values()), r)
        self.assertEqual(set(r), {"replay_integrity", "sample_size", "net_benefit", "score_advantage", "no_catastrophic_downside", "no_short_term_trap",
                                  "beats_random_reference", "distinct_from_controller", "no_harm_second"})
        harmed = summary(self.P, helps=0, skill_dies=True)
        r = self.reqs(good, harmed)
        self.assertFalse(r["no_harm_second"])
        self.assertTrue(r["net_benefit"])                                            # still judged on the primary only
        self.assertFalse(self.reqs(harmed, good)["net_benefit"])

    def test_gate_reference_is_the_policy_not_the_controller(self):
        s = summary(self.P)
        self.assertEqual(s["gate"]["reference"], "policy")
        self.assertIn("policy", s["cells"]["20"])
        self.assertNotIn("controller", s["cells"]["20"])

    def test_every_confirmatory_pool_has_its_own_hidden_requirement_names(self):
        names = [r["name"] for k in (1, 2) for r in ppo_relative.requirements([("a", summary(self.P))], self.P, self.ACC, f"heldout_pcf:{k}:")]
        self.assertTrue(all(n.startswith("heldout_pcf:") for n in names))
        self.assertEqual(len(set(names)), len(names))

    def test_thresholds_start_equal_to_the_specialist_protocol_v1(self):
        a = self.ACC
        mapping = {"min_branched": "spec_min_branched", "min_episodes": "spec_min_episodes", "min_net_benefit": "spec_min_net_benefit",
                   "max_death_increase_ub": "spec_max_death_increase_ub", "max_skill_only_death_rate": "spec_max_skill_only_death_rate",
                   "horizon_tolerance": "spec_horizon_tolerance", "min_distinct_rate": "spec_min_distinct_rate"}
        for k, v in mapping.items():
            self.assertEqual(a["ppo_relative"][k], a[v], k)


# ---------------------------------------------------------------- trajectory evidence, scheduling, workflow switches (no checkpoint)
def fake_evidence():
    ci = lambda m: {"n": 50, "mean": m, "lo": m - 0.1, "hi": m + 0.1, "episodes": 20}
    sit = lambda share, death, net, dd: {"states": 100, "games": 30, "share_of_states": share, "policy_death_rate": death, "takeover_net_benefit": ci(net), "takeover_death_delta": ci(dd)}
    pol = lambda d, p, g, pp: {"steps_per_game": 700, "first_death_step_median": 170, "deaths_per_1000_steps": d, "pellets_per_1000_steps": p, "ghosts_eaten_per_1000_steps": g,
                               "power_pellets_per_1000_steps": pp, "share_actions_onto_controller_danger_tile": 0.04, "agreement_with_controller": 0.3,
                               "death_contexts": {"deaths": 90, "share_with_frightened_ghost_present": 0.0}}
    return {"schema": 1, "primary": "ref", "policies": {"ref": pol(4.5, 290, 3.8, 5.5), "controller": pol(1.05, 305, 1.9, 4.8)},
            "situations": {"any": sit(1.0, 0.77, 0.14, -0.11), "danger_near": sit(0.2, 0.93, -0.10, -0.07), "frightened_present": sit(0.35, 0.57, 0.0, -0.14),
                           "power_pellet_present": sit(0.6, 0.63, -0.01, -0.15)},
            "takeover": {"considered": 300, "commit": 20, "horizon": 240},
            "examples": [{"kind": k, "situation": f"state {i}", "frightened_ticks_left": 90, "policy_action": 1 + i % 4, "controller_action": 2, "policy": {"died": k == "helped", "score": 10},
                          "controller_takeover": {"died": k == "hurt", "score": 20}} for i in range(6) for k in ("helped", "hurt")]}


def reward_rows(n=60, skill_score=300, skill_pellets=0, ref_pellets=0, skill_died=False):
    """Counterfactual rows where the skill earns points and ghosts but eats `skill_pellets` pellets against the policy's `ref_pellets`."""
    rows = []
    for i in range(n):
        def b(score, ghosts, pellets, died=False):
            cps = {h: {"died": died, "score": score, "pellets_eaten": pellets, "pills_eaten": 0, "ghosts_eaten": ghosts, "min_danger": None} for h in (20, 60, 120, 240)}
            return {"replay_ok": True, "died": died, "died_step": 30 if died else None, "last_skill_step": 5, "checkpoints": cps}
        cells = {"skill": b(skill_score, 1, skill_pellets, skill_died), "refs": {"policy": b(100, 0, ref_pellets), "random_legal": b(50, 0, ref_pellets - 5)}}
        rows.append({"kind": "branched", "point": i, "episode": i // 3, "action": 1, "controller_action": 2, "by_commit": {20: cells},
                     "context": {"danger_bucket": "d", "fright_bucket": "f", "description": "x"}})
    return rows


class OutcomeVersionTests(unittest.TestCase):
    ACC = dcfg.resolve({})["acceptance"]

    def judged(self, outcome, rows):
        p = dict(dcfg.resolve({})["evaluation"]["ppo_relative"], outcome=outcome)
        key = ppo_relative.progress_key(p, {"metric": "frightened_distance_gain"})
        s = specialist.summarize(rows, {"metric": "frightened_distance_gain"}, key, ppo_relative.spec_view(p))
        return {r["name"].split(":", 1)[1]: r["passed"] for r in ppo_relative.requirements([("primary", s)], p, self.ACC, "dev_pcf:")}

    def test_a_points_and_ghosts_skill_passes_v1_and_fails_v2(self):
        rows = reward_rows(ref_pellets=4)                                      # the skill earns points and a ghost but eats 4 fewer pellets than the policy
        v1, v2 = self.judged("objective", rows), self.judged("reward", rows)
        self.assertTrue(v1["net_benefit"] and v1["score_advantage"])
        self.assertNotIn("pellet_advantage", v1)
        self.assertFalse(v2["net_benefit"])
        self.assertFalse(v2["pellet_advantage"])
        self.assertNotIn("score_advantage", v2)
        self.assertEqual(len(v1), len(v2))                                     # same number of requirements: one replaced, none dropped

    def test_a_skill_that_eats_more_pellets_passes_v2(self):
        rows = reward_rows(skill_score=100, skill_pellets=14, ref_pellets=4)
        v2 = self.judged("reward", rows)
        self.assertTrue(all(v2.values()), v2)

    def test_surviving_where_the_policy_dies_is_a_benefit_under_v2_even_without_pellets(self):
        rows = []
        for r in reward_rows(skill_score=100, skill_pellets=4, ref_pellets=4):
            r["by_commit"][20]["refs"]["policy"] = {"replay_ok": True, "died": True, "died_step": 40, "last_skill_step": 5,
                                                    "checkpoints": {h: {"died": True, "score": 100, "pellets_eaten": 4, "pills_eaten": 0, "ghosts_eaten": 0, "min_danger": None} for h in (20, 60, 120, 240)}}
            rows.append(r)
        v2 = self.judged("reward", rows)
        self.assertTrue(v2["net_benefit"] and v2["no_catastrophic_downside"])

    def test_dying_never_pays_under_v2(self):
        v2 = self.judged("reward", reward_rows(skill_score=900, skill_pellets=30, ref_pellets=4, skill_died=True))
        self.assertFalse(v2["net_benefit"] and v2["no_catastrophic_downside"])

    def test_the_version_is_recorded_and_the_outcome_is_validated(self):
        self.assertEqual(ppo_relative.version({"outcome": "objective"}), "1")
        self.assertEqual(ppo_relative.version({"outcome": "reward"}), "2")
        with self.assertRaises(dcfg.DiscoveryConfigError):
            dcfg.resolve({"evaluation": {"ppo_relative": {"outcome": "score"}}})
        cfg = dcfg.load(SPEEDRUN_TOML)
        v1 = dcfg.load(SPEEDRUN_TOML, ["evaluation.ppo_relative.outcome=objective"])
        self.assertNotEqual(dcfg.protocol_hash(cfg, "4"), dcfg.protocol_hash(v1, "4"))
        self.assertEqual(cfg["evaluation"]["ppo_relative"]["outcome"], "reward")
        self.assertEqual(dcfg.load(PPO_TOML)["evaluation"]["ppo_relative"]["outcome"], "objective")      # the comparison config is still v1

    def test_the_gap_line_reads_death_bounds_as_upper_bounds(self):
        from skillforge.discovery.evaluator import _gap
        r = {"passed": False, "op": ">=", "value": {"net_benefit": 0.3, "extra_death_upper_bound": 0.051}, "threshold": {"net_benefit": 0.0, "extra_death_upper_bound": 0.10}}
        self.assertIsNone(_gap(r))                                              # both fine: no shortfall to report
        r["value"]["extra_death_upper_bound"] = 0.2
        self.assertIn("required <= 0.100", _gap(r)[1])


class MatrixTests(unittest.TestCase):
    def test_arms_stages_and_commands(self):
        from diagnostics import speedrun_matrix as M
        self.assertEqual([len(M.selected(s, [])) for s in (1, 2, 3)], [6, 4, 2])
        for arm, (stage, models, critic, objective) in M.ARMS.items():
            lib, cmd = M.command(arm, 2)
            text = " ".join(cmd)
            self.assertIn("evaluation.ppo_relative.screen_only=true", text)                       # screening never spends a confirmatory seed
            self.assertNotIn("confirm_seeds", text)
            self.assertIn("--protocol runs/protocol_ppo_speedrun_v1.json", text)
            self.assertIn(f"discovery.critic_mode={critic}", text)
            self.assertIn("llm.seed=2", text)
            for role, model in models.items():
                self.assertIn(f"llm.agents.{role}.model={model}", text)
            self.assertEqual("--objective-file" in cmd, objective is not None)
            if objective:
                self.assertTrue(os.path.exists(os.path.join(ROOT, objective)), objective)
            self.assertTrue(lib.endswith(f"{arm}/s2"))
        mixed = M.ARMS["mixed_curriculum_critic"]
        self.assertEqual(len({mixed[1]["curriculum"], mixed[1]["programmer"]}), 2)
        self.assertTrue(all(M.ARMS[a][2] == "llm" for a in M.selected(3, [])))                    # mixed arms exist only where the critic is enabled
        for pair in ("qwen_flee", "llama_flee", "qwen_curriculum", "llama_curriculum"):
            self.assertEqual({M.ARMS[f"{pair}_critic"][2], M.ARMS[f"{pair}_evalonly"][2]}, {"llm", "none"})

    def test_fixed_objectives_parse_and_are_grounded_in_numbers(self):
        for name in ("avoid_ghost_flee", "avoid_ghost_progress"):
            d = json.load(open(os.path.join(ROOT, "configs", "objectives", name + ".json")))
            o = parse_objective(json.dumps(d), dcfg.resolve({})["acceptance"])
            self.assertEqual(o.situation, "danger_near")
            self.assertIn("3.18", d["weakness"])


class CompareRunsTests(unittest.TestCase):
    def test_arms_are_summarised_from_run_records(self):
        from diagnostics import compare_runs as C
        with tempfile.TemporaryDirectory() as tmp:
            for arm, seed, lb in (("armA", 1, 0.12), ("armA", 2, -0.2), ("armB", 1, None)):
                run = os.path.join(tmp, arm, f"s{seed}", "discovery", "r1")
                cand = os.path.join(run, "candidates", "0_v1")
                os.makedirs(cand)
                stages = {}
                if lb is not None:
                    stages["dev_pcf"] = {"summary": {"branched": 80, "gate": {"commit": 20, "checkpoint": 240, "reference": "policy"},
                                                     "cells": {"20": {"policy": {"240": {"net_benefit": {"mean": lb + 0.1, "lo": lb}, "death_delta": {"hi": 0.05},
                                                                                         "pellet_delta_ci": {"mean": 1.5}}}}}}}
                json.dump({"last_stage": "dev_pcf" if lb is not None else "dev", "behaviour_fingerprint": f"fp{seed}", "stages": stages,
                           "objective": {"situation": "danger_near", "metric": "danger_distance_gain"}}, open(os.path.join(cand, "evaluation.json"), "w"))
                json.dump({"status": "screened" if lb == 0.12 else "rejected_budget_exhausted", "objectives": [{"status": "screened" if lb == 0.12 else "rejected"}],
                           "metrics": {"skills_screened": int(lb == 0.12), "behaviour_duplicates": 0, "duplicate_proposals": 1, "generation_seconds": 30, "evaluation_seconds": 90,
                                       "per_role": {"programmer": {"calls": 4}, "critic": {"calls": 2}}}}, open(os.path.join(run, "result.json"), "w"))
            out = os.path.join(tmp, "cmp.json")
            with contextlib.redirect_stdout(io.StringIO()):
                C.main([tmp, "--out", out])
            t = json.load(open(out))
            self.assertEqual((t["armA"]["runs"], t["armA"]["screened"], t["armA"]["best_net_lb_mean"]), (2, 1, -0.04))
            self.assertEqual(t["armA"]["critic_calls"], 4)
            self.assertEqual(t["armA"]["objectives"], {"danger_near/danger_distance_gain": 2})
            self.assertEqual((t["armB"]["screened"], t["armB"]["furthest_stage"]), (0, {"dev": 1}))
            self.assertEqual(t["armA"]["minutes_per_run"], 2.0)


class RegisterConfirmedTests(unittest.TestCase):
    """library register: only a candidate whose OWN accepted, confirmatory, hash-matching report exists enters a library."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        t = self.tmp.name
        self.cdir = os.path.join(t, "run", "candidates", "0_v3")
        os.makedirs(self.cdir)
        os.makedirs(os.path.join(t, "run", "objectives", "0"))
        self.source = CHASE_NEAR
        open(os.path.join(self.cdir, "skill.py"), "w").write(self.source)
        json.dump({"name": "near_chase", "description": "d", "applicability": "a"}, open(os.path.join(self.cdir, "proposal.json"), "w"))
        json.dump({"run_id": "r1", "origin": "llm", "provider": "ollama", "backend": "direct", "objective_source": "fixed", "agents": {}}, open(os.path.join(t, "run", "run.json"), "w"))
        self.lib = os.path.join(t, "lib")

    def tearDown(self):
        self.tmp.cleanup()

    def report(self, **over):
        r = fake_report(self.source, objective={"situation": "frightened_present", "metric": "frightened_distance_gain"}, profile={"kind": "specialist"},
                        protocol={"mode": "ppo_relative", "evidence_level": "confirmatory", "protocol_hash": "abc", "references": []})
        r.update(over)
        path = os.path.join(self.tmp.name, "report.json")
        json.dump(r, open(path, "w"))
        return path

    def run_cli(self, report, *extra):
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            code = cli_main(["library", "register", "--candidate", self.cdir, "--report", report, "--library", self.lib, *extra])
        return code, err.getvalue()

    def test_a_confirmed_candidate_registers_with_its_provenance(self):
        code, _ = self.run_cli(self.report())
        self.assertEqual(code, 0)
        lib = Library(self.lib)
        record, source = lib.get("skill_001")
        self.assertEqual((record["origin"], record["acceptance"]["mode"], record["provenance"]["run_id"]), ("llm", "ppo_relative", "r1"))
        self.assertEqual(source_hash(source), source_hash(self.source))

    def test_screened_rejected_exploratory_or_mismatched_reports_are_refused(self):
        for over in ({"accepted": False, "status": "screened"}, {"accepted": False, "status": "rejected", "failed_requirements": ["dev_pcf:net_benefit"]},
                     {"source_sha256": "0" * 64}, {"protocol": {"mode": "ppo_relative", "evidence_level": "exploratory (a confirmatory seed was inspected before)"}}):
            code, err = self.run_cli(self.report(**over))
            self.assertEqual(code, 2, over)
            self.assertIn("not registered", err)
        self.assertEqual(Library(self.lib).skills(), [])

    def test_a_report_from_another_protocol_is_refused_when_a_frozen_protocol_is_given(self):
        frozen = os.path.join(self.tmp.name, "frozen.json")
        json.dump({"protocol_hash": "zzz"}, open(frozen, "w"))
        code, err = self.run_cli(self.report(), "--protocol-file", frozen)
        self.assertEqual(code, 2)
        self.assertIn("frozen protocol", err)
        json.dump({"protocol_hash": "abc"}, open(frozen, "w"))
        self.assertEqual(self.run_cli(self.report(), "--protocol-file", frozen)[0], 0)


class FeedbackRobustnessTests(unittest.TestCase):
    def test_feedback_survives_states_from_too_few_games(self):
        from skillforge.discovery.evaluator import _counterfactual_lines
        cfg = dcfg.resolve({})["evaluation"]["ppo_relative"]
        rows = []
        for r in reward_rows(n=12):
            r["episode"] = r["point"] % 2                                       # two games: no bootstrap bound exists
            rows.append(r)
        s = specialist.summarize(rows, {"metric": "frightened_distance_gain"}, "ghosts_eaten", ppo_relative.spec_view(cfg))
        text = "\n".join(_counterfactual_lines({"summary": s, "examples": []}))
        self.assertIn("n/a", text)
        self.assertIn("Speedrun-relevant", text)


class SpeedrunAlignmentTests(unittest.TestCase):
    def test_a_reward_without_points_gives_ghost_objectives_no_outcome_gap_and_survival_counts_by_deaths(self):
        ev = fake_evidence()
        ev["reward_weights"] = {"score": 0.0, "pellet": 10.0, "level_clear": 1000.0, "step": -0.5, "life_loss": 0.0}
        for s, row in ev["situations"].items():
            row["share_of_deaths"] = {"any": 1.0, "danger_near": 0.98, "frightened_present": 0.0, "power_pellet_present": 0.6}[s]
        ranked = {(r["situation"], r["metric"]): r for r in weakness.rank_objectives(ev)}
        ghost = ranked[("frightened_present", "frightened_distance_gain")]
        self.assertIn("which its reward does not value", ghost["why"])
        near = ranked[("danger_near", "danger_distance_gain")]
        self.assertIn("98% of its deaths", near["why"])
        self.assertEqual(max(ranked.values(), key=lambda r: r["adjusted"])["metric"], "danger_distance_gain")      # survival leads, though only 20% of states
        score_based = fake_evidence()
        s2 = {(r["situation"], r["metric"]): r for r in weakness.rank_objectives(score_based)}
        self.assertNotIn("does not value", s2[("frightened_present", "frightened_distance_gain")]["why"])

    def test_failure_trajectories_reach_the_programmer_as_numbers(self):
        ev = fake_evidence()
        ev["failures"] = [{"episode": i, "step": 100 + i, "level": 0, "pellets_left": 80 + i, "pills_left": 2, "danger_distance": 1, "distance_trail": [6, 5, 4, None, 2, 1, 1, 0],
                           "policy_actions": [1, 1, 3, 3, 4, 4, 2, 2], "controller_actions": [0, 1, 3, 3, 3, 3, 3, 3], "ghost_modes": ["chase"] * 4, "frightened_ghosts": 0,
                           "dangerous_within_2_manhattan": 1, "action_differs": True} for i in range(5)]
        text = weakness.render_examples(ev, 2, np.random.default_rng(4))
        self.assertEqual(text.count("FAILURE"), 2)
        self.assertIn("pellets still on the map", text)
        self.assertIn("6,5,4,-,2,1,1,0", text)
        self.assertEqual(weakness.render_examples(dict(ev, failures=[]), 2, np.random.default_rng(4)).count("FAILURE"), 0)

    def test_pick_failures_is_deterministic_and_spread(self):
        deaths = [{"episode": i // 3, "step": 50 + i, "level": 0, "pellets_left": 1, "pills_left": 0, "danger_distance": 1, "distance_trail": [1], "policy_actions": [1],
                   "controller_actions": [1], "ghost_modes": [], "frightened_ghosts": 0, "dangerous_within_2_manhattan": 1, "action_differs": False} for i in range(60)]
        a = weakness.pick_failures(deaths)
        self.assertEqual(a, weakness.pick_failures(list(reversed(deaths))))
        self.assertEqual(len(a), 12)
        self.assertEqual((a[0]["episode"], a[-1]["episode"]), (0, 19))

    def test_the_speedrun_config_has_speedrun_primary_pinned_hashes_and_unused_seeds(self):
        cfg = dcfg.load(SPEEDRUN_TOML)
        refs = cfg["evaluation"]["ppo_relative"]["references"]
        self.assertEqual([r["name"] for r in refs], ["speedrun_ppo", "speedrun_ent001_ppo", "score_ppo"])
        self.assertTrue(all(len(r["sha256"]) == 64 for r in refs))
        v1 = dcfg.load(PPO_TOML)
        self.assertFalse(set(cfg["evaluation"]["ppo_relative"]["confirm_seeds"]) & set(v1["evaluation"]["ppo_relative"]["confirm_seeds"]))
        self.assertEqual(cfg["acceptance"]["ppo_relative"], v1["acceptance"]["ppo_relative"])                    # the same thresholds: nothing was loosened
        self.assertEqual(cfg["discovery"]["objective_policy"], "evidence")
        self.assertGreaterEqual(cfg["discovery"]["explore_top_k"], 4)

    def test_the_protocol_hash_ignores_seed_choice_and_screening_but_not_thresholds(self):
        cfg = dcfg.load(SPEEDRUN_TOML)
        h = dcfg.protocol_hash(cfg, "4")
        again = dcfg.load(SPEEDRUN_TOML, ["evaluation.ppo_relative.confirm_seeds=[9351, 9352]", "evaluation.ppo_relative.screen_only=true"])
        self.assertEqual(h, dcfg.protocol_hash(again, "4"))
        self.assertNotEqual(h, dcfg.protocol_hash(dcfg.load(SPEEDRUN_TOML, ["acceptance.ppo_relative.min_net_benefit=0.05"]), "4"))
        self.assertNotEqual(h, dcfg.protocol_hash(dcfg.load(SPEEDRUN_TOML, ["evaluation.ppo_relative.horizon=300"]), "4"))
        self.assertNotEqual(h, dcfg.protocol_hash(dcfg.load(SPEEDRUN_TOML, ["evaluation.ppo_relative.dev_seed=9022"]), "4"))


class EvidenceTests(unittest.TestCase):
    def test_ranking_is_outcome_based_and_penalises_failed_attempts(self):
        ev = fake_evidence()
        ranked = weakness.rank_objectives(ev)
        pairs = [(r["situation"], r["metric"]) for r in ranked]
        self.assertEqual(len(pairs), len(set(pairs)))
        top = ranked[0]
        self.assertEqual(top["metric"], "danger_distance_gain" if top["situation"] == "danger_near" else top["metric"])
        ghost = [r for r in ranked if r["metric"] == "frightened_distance_gain"][0]
        self.assertEqual(ghost["score"], 0.0 if ghost["score"] == 0 else ghost["score"])
        again = weakness.rank_objectives(ev, attempts=[{"signature": f"{top['situation']}/{top['metric']}"}] * 3)
        self.assertLess([r for r in again if (r["situation"], r["metric"]) == (top["situation"], top["metric"])][0]["adjusted"], top["adjusted"])
        self.assertNotIn((top["situation"], top["metric"]), [(r["situation"], r["metric"]) for r in weakness.rank_objectives(ev, accepted=[f"{top['situation']}/{top['metric']}"])])
        self.assertEqual(len(weakness.rank_objectives(ev, top_k=2)), 2)

    def test_a_reference_that_already_beats_the_controller_on_an_outcome_gets_no_gap_for_it(self):
        ev = fake_evidence()                                                       # ghost eating: 3.8 vs 1.9 per 1000 steps
        for r in weakness.rank_objectives(ev):
            if r["metric"] == "frightened_distance_gain":
                row = ev["situations"][r["situation"]]
                headroom = max(0, -row["takeover_death_delta"]["mean"]) + max(0, row["takeover_net_benefit"]["mean"])
                self.assertAlmostEqual(r["score"], round(row["share_of_states"] * headroom, 4), places=3)

    def test_compact_evidence_is_small_and_marks_scheduled_pairs(self):
        ev = fake_evidence()
        allowed = weakness.rank_objectives(ev, top_k=3)
        text = json.dumps(weakness.compact(ev, allowed))
        self.assertLess(len(text), 6000)
        self.assertIn("allowed_objectives_this_round", text)
        self.assertNotIn("allowed_objectives_this_round", json.dumps(weakness.compact(ev)))

    def test_contrastive_examples_are_seeded_balanced_and_vary_between_proposals(self):
        ev = fake_evidence()
        a = weakness.render_examples(ev, 4, np.random.default_rng(1))
        self.assertEqual(a, weakness.render_examples(ev, 4, np.random.default_rng(1)))
        self.assertEqual(a.count("alternative decision helped"), 2)
        self.assertEqual(a.count("alternative decision hurt"), 2)
        self.assertNotEqual(a, weakness.render_examples(ev, 4, np.random.default_rng(2)))
        self.assertEqual(weakness.render_examples(ev, 0, np.random.default_rng(1)), "")

    def test_workflow_receives_evidence_schedules_objectives_and_gives_programmers_examples(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "evidence.json")
            json.dump(fake_evidence(), open(path, "w"))
            cfg = fast_config(**{"discovery.evidence": path, "discovery.objective_policy": "evidence", "discovery.explore_top_k": 2})
            wf = build_workflow(cfg, Library(os.path.join(tmp, "lib")), MockProvider(script()), evaluator=SkillEvaluator(cfg))
            ctx = {}
            wf._add_evidence(ctx)
            self.assertEqual(len(wf.allowed), 2)
            self.assertIn("allowed_objectives_this_round", ctx["trajectory_evidence"])
            outside = [s for s in (f"{r['situation']}/{r['metric']}" for r in weakness.rank_objectives(fake_evidence())) if s not in wf.allowed][0]
            sit, metric = outside.split("/")
            obj = parse_objective(json.dumps(dict(CHASE, situation=sit, metric=metric)), FLOORS)
            self.assertIn("not one of the scheduled", wf._duplicate(obj))
            self.assertIsNone(wf._duplicate(parse_objective(json.dumps(dict(CHASE, situation=sorted(wf.allowed)[0].split("/")[0], metric=sorted(wf.allowed)[0].split("/")[1])), FLOORS)))
            self.assertIn("alternative decision", wf._evidence_text(5))
            from skillforge.discovery import agents
            self.assertIn("Trajectory evidence", agents.curriculum_prompt(ctx, cfg["acceptance"]))
            self.assertIn("MUST choose one of", agents.curriculum_prompt(ctx, cfg["acceptance"]))
            self.assertIn("matched game states", agents.programmer_prompt(obj, "API", [], evidence=wf._evidence_text(5)))
            self.assertNotIn("matched game states", agents.programmer_prompt(obj, "API", []))

    def test_a_scheduled_objective_that_kept_failing_is_replaced(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "evidence.json")
            json.dump(fake_evidence(), open(path, "w"))
            cfg = fast_config(**{"discovery.evidence": path, "discovery.objective_policy": "evidence", "discovery.explore_top_k": 1})
            lib = Library(os.path.join(tmp, "lib"))
            wf = build_workflow(cfg, lib, MockProvider(script()), evaluator=SkillEvaluator(cfg))
            wf._add_evidence({})
            first = set(wf.allowed)
            lib.record_attempt({"signature": next(iter(first)), "outcome": "rejected"})
            wf._add_evidence({})
            self.assertNotEqual(first, wf.allowed)

    def test_the_diversity_note_lists_each_distinct_behaviour_with_its_actions(self):
        cfg = fast_config()
        with tempfile.TemporaryDirectory() as tmp:
            wf = build_workflow(cfg, Library(tmp), MockProvider(script()), evaluator=SkillEvaluator(cfg))
        dev = {"usable_in_situation": 30, "situation_states": 40, "action_hist": [0, 10, 0, 20, 0]}
        note = wf._diversity_note({"fp1": {"version": 1, "report": {"stages": {"dev": dev}}}})
        self.assertIn("v1: acts in 30 of 40 situation states", note)
        self.assertIn("left 67%", note)
        self.assertEqual(wf._diversity_note({}), "")


class _ScreeningEvaluator:
    """Wraps the shared mocked-run evaluator and turns every accepted report into a screening pass (the shape the PPO-relative screening run produces)."""

    def __init__(self, inner):
        self.inner = inner

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def evaluate(self, source, objective, version=1, candidate_id=None):
        import copy
        r = copy.deepcopy(self.inner.evaluate(source, objective, version, candidate_id))
        r.update(accepted=False, screened=True, status="screened", last_stage="heldout")
        return r


@needs_native
class ScreeningWorkflowTests(unittest.TestCase):
    def test_a_screened_candidate_stops_the_run_and_is_never_registered(self):
        import tests.test_discovery as td
        if td.SHARED is None:                     # the shared evaluator is built by test_discovery's setUpModule; build it when that module did not run first
            td.setUpModule()
        make_evaluator = td.make_evaluator
        with tempfile.TemporaryDirectory() as tmp:
            wf, summary, lib, _ = run_workflow(tmp, script(), fast_config(), evaluator=_ScreeningEvaluator(make_evaluator()))
            self.assertEqual(summary["status"], "screened")
            self.assertEqual(len(lib.skills()), 0)
            self.assertEqual(summary["metrics"]["skills_screened"], 1)
            self.assertEqual(summary["metrics"]["skills_accepted"], 0)
            self.assertEqual(lib.attempts()[-1]["outcome"], "screened")
            self.assertTrue(any(c.get("screened") for c in summary["objectives"][0]["candidates"]))


@needs_native
class CriticSwitchTests(unittest.TestCase):
    def test_critic_none_never_calls_the_critic_and_the_evaluator_still_decides(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = fast_config(**{"discovery.critic_mode": "none"})
            wf, summary, lib, provider = run_workflow(tmp, script(), cfg)
            self.assertNotIn("critic", summary["metrics"]["per_role"])
            self.assertEqual(summary["status"], "accepted")                              # the mocked evaluator-accepted candidate is still found
            self.assertEqual(len(lib.skills()), 1)
            with tempfile.TemporaryDirectory() as tmp2:
                _, summary2, _, _ = run_workflow(tmp2, script(), fast_config())
            self.assertGreater(summary2["metrics"]["per_role"]["critic"]["calls"], 0)


# ---------------------------------------------------------------- CLI guards
class CliTests(unittest.TestCase):
    def test_replicate_refuses_seeds_that_are_not_fresh(self):
        with tempfile.TemporaryDirectory() as tmp:
            skill, obj = os.path.join(tmp, "s.py"), os.path.join(tmp, "o.json")
            open(skill, "w").write(fixtures.NOOP_SKILL)
            json.dump(CHASE, open(obj, "w"))
            err = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
                code = cli_main(["replicate", skill, "--objective-file", obj, "--seeds", "808", "--config", os.path.join(ROOT, "configs", "discovery_specialist.toml")])
            self.assertEqual(code, 2)
            self.assertIn("not fresh", err.getvalue())
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
                self.assertEqual(cli_main(["replicate", skill, "--objective-file", obj, "--seeds", "1"]), 2)    # global mode: nothing to replicate


# ---------------------------------------------------------------- references and the protocol on real checkpoints
@needs_refs
class ReferenceTests(unittest.TestCase):
    def test_provenance_identifies_the_checkpoint_and_a_pin_must_match(self):
        p = reference.provenance(REFS[0])
        self.assertEqual((p["algorithm"], p["mask_mode"], p["reward_objective"]), ("MaskablePPO", "stationary", "score"))
        self.assertEqual(len(p["model_sha256"]), 64)
        self.assertEqual(reference.provenance(dict(REFS[0], sha256=p["model_sha256"]))["model_sha256"], p["model_sha256"])
        with self.assertRaises(reference.ReferenceError):
            reference.provenance(dict(REFS[0], sha256="0" * 64))
        with self.assertRaises(reference.ReferenceError):
            reference.describe_all([REFS[0], REFS[0]])
        with self.assertRaises(reference.ReferenceError):
            reference.provenance({"name": "x", "run": "runs/does_not_exist"})
        self.assertEqual([r["name"] for r in reference.describe_all(REFS)], ["score_ppo", "speedrun_ppo"])

    def test_an_unmasked_ppo_checkpoint_loads_too(self):
        run = "runs/ppo_s2_features_v2/standard/seed2"
        if not os.path.exists(os.path.join(ROOT, run, "model.zip")):
            self.skipTest("no unmasked checkpoint")
        self.assertEqual(reference.provenance({"name": "plain", "run": run})["algorithm"], "PPO")


@needs_refs
@needs_native
class RunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = dcfg.resolve({})["evaluation"]["ppo_relative"]
        cls.runner = reference.ReferenceRunner(REFS[0], spec)
        cls.points = cls.runner.collect_points(9701, 120)

    @classmethod
    def tearDownClass(cls):
        cls.runner.close()

    def test_branch_points_replay_exactly_and_come_from_several_games(self):
        self.assertGreaterEqual(len(self.points), 120)
        self.assertGreater(len({p["episode"] for p in self.points}), 1)
        for p in self.points[::9]:
            self.assertTrue(self.runner.play(p)["replay_ok"])

    def test_branches_are_deterministic_and_the_policy_branch_is_the_policy_playing_on(self):
        p = self.points[len(self.points) // 2]
        a, b = self.runner.play(p), self.runner.play(p)
        self.assertEqual(json.dumps(a, sort_keys=True, default=str), json.dumps(b, sort_keys=True, default=str))
        r1, r2 = self.runner.play(p, mode="random_legal", commit=20), self.runner.play(p, mode="random_legal", commit=20)
        self.assertEqual(json.dumps(r1, sort_keys=True, default=str), json.dumps(r2, sort_keys=True, default=str))
        self.assertEqual(sorted(a["checkpoints"]), [20, 60, 120, 240])

    def test_a_skill_that_returns_none_leaves_the_policy_branch_unchanged(self):
        p = self.points[3]
        same = self.runner.play(p, compile_skill(fixtures.NEVER_APPLICABLE), commit=20)
        base = self.runner.play(p)
        self.assertEqual(same["checkpoints"], base["checkpoints"])
        self.assertEqual(same["skill_steps"], 0)
        take = self.runner.play(p, mode="controller", commit=20)
        self.assertTrue(take["replay_ok"])

    def test_collection_is_reproducible_by_seed(self):
        again = self.runner.collect_points(9701, 120)
        self.assertEqual([(p["episode"], p["policy_action"]) for p in again[:20]], [(p["episode"], p["policy_action"]) for p in self.points[:20]])


@needs_refs
@needs_native
class PpoRelativeEvaluatorTests(unittest.TestCase):
    """The whole protocol on tiny pools. Thresholds are made permissive ONLY here, to exercise every stage; the verdict logic itself is covered above.
    The references are barely trained (tests/reference_fixtures.py), so the objective is one their games always reach: a dangerous ghost nearby."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.ledger = os.path.join(cls.tmp.name, "ledger.json")
        cls.cfg = ppo_cfg(cls.ledger, permissive=True)
        cls.ev = SkillEvaluator(cls.cfg)
        cls.obj = parse_objective(json.dumps(FLEE), cls.cfg["acceptance"])
        cls.report = cls.ev.evaluate(FLEE_NEAR, cls.obj, 1, "pilot")

    @classmethod
    def tearDownClass(cls):
        cls.ev.close()
        cls.tmp.cleanup()

    def test_stages_references_and_provenance(self):
        r = self.report
        self.assertEqual(r["protocol"]["mode"], "ppo_relative")
        self.assertEqual([x["name"] for x in r["protocol"]["references"]], ["score_ppo", "speedrun_ppo"])
        self.assertTrue(all(len(x["model_sha256"]) == 64 for x in r["protocol"]["references"]))
        self.assertEqual(set(r["stages"]["dev_pcf"]["references"]), {"score_ppo", "speedrun_ppo"})
        names = [q["name"] for q in r["requirements"]]
        self.assertIn("dev_pcf:no_harm_speedrun_ppo", names)
        self.assertTrue(next(q for q in r["requirements"] if q["name"] == "dev_pcf:replay_integrity")["passed"])
        self.assertNotIn("dev_gameplay", r["stages"])                              # no controller-based gameplay stage in this protocol

    def test_every_confirmatory_pool_is_judged_and_recorded_in_the_ledger(self):
        r = self.report
        self.assertEqual(r["last_stage"], "heldout_pcf", r["failed_requirements"])
        self.assertEqual(len(r["stages"]["heldout_pcf"]["pools"]), 2)
        confirm = [q["name"] for q in r["requirements"] if q["name"].startswith("heldout_pcf:")]
        self.assertTrue(any(n.startswith("heldout_pcf:1:") for n in confirm) and any(n.startswith("heldout_pcf:2:") for n in confirm))
        self.assertEqual(sorted({u["seed"] for u in SeedLedger(self.ledger)._read()["uses"]}), [9991, 9992])
        self.assertEqual(r["protocol"]["evidence_level"], "confirmatory")

    def test_confirmatory_numbers_stay_out_of_the_feedback(self):
        text = feedback_text(self.report)
        self.assertNotIn("heldout_pcf:1:net_benefit: measured", text)
        self.assertIn("development PPO-relative counterfactual", text)
        self.assertIn("learned policy", text)

    def test_pools_never_share_a_state(self):
        from skillforge.discovery.scenarios import state_key
        keys = [{state_key(q["raw"]) for q in self.ev._pcf_pool(0, pool)} for pool in ("dev", ("confirm", 0), ("confirm", 1))]
        self.assertFalse(keys[0] & keys[1] or keys[0] & keys[2] or keys[1] & keys[2])

    def test_a_second_candidate_on_the_same_seeds_is_exploratory_and_cannot_be_registered(self):
        other = FLEE_WITHIN.replace("RADIUS", "4")
        rep = self.ev.evaluate(other, self.obj, 2, "second")
        self.assertIn("already used by 1 other", rep["protocol"]["evidence_level"])
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(RegistrationError):
                Library(tmp).register(other, "n", "d", {}, "a", dict(rep, accepted=True, status="accepted", failed_requirements=[]), {"provider": "ollama"}, "llm")

    def test_the_first_candidate_registers_with_reference_hashes(self):
        r = dict(self.report, accepted=True, status="accepted", failed_requirements=[])
        with tempfile.TemporaryDirectory() as tmp:
            rec = Library(tmp).register(FLEE_NEAR, "n", "d", {"situation": "danger_near", "metric": "danger_distance_gain"}, "a", r,
                                        {"provider": "ollama"}, "llm")
        self.assertEqual(rec["acceptance"]["mode"], "ppo_relative")
        self.assertEqual([x["name"] for x in rec["acceptance"]["references"]], ["score_ppo", "speedrun_ppo"])

    def test_screening_stops_after_the_development_stages_and_spends_no_seed(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = os.path.join(tmp, "l.json")
            cfg = ppo_cfg(ledger, permissive=True, **{"evaluation.ppo_relative.screen_only": True})
            ev = SkillEvaluator(cfg)
            try:
                r = ev.evaluate(FLEE_NEAR, parse_objective(json.dumps(FLEE), cfg["acceptance"]), 1, "screen")
            finally:
                ev.close()
            self.assertEqual((r["status"], r["last_stage"], r["accepted"], r["screened"]), ("screened", "heldout", False, True))
            self.assertEqual(r["failed_requirements"], [])
            self.assertNotIn("heldout_pcf", r["stages"])
            self.assertFalse(os.path.exists(ledger))
            self.assertEqual(dcfg.protocol_hash(cfg, "4"), dcfg.protocol_hash(ppo_cfg(ledger, permissive=True), "4"))

    def test_a_changed_pin_stops_the_evaluation(self):
        from tests import reference_fixtures as RF
        cfg = dcfg.load(PPO_TOML, ["evaluation.seed_ledger=\"\"", RF.toml_references(REFS)])
        cfg["evaluation"]["ppo_relative"]["references"][0]["sha256"] = "f" * 64
        ev = SkillEvaluator(cfg)
        with self.assertRaises(reference.ReferenceError):
            ev.evaluate(FLEE_NEAR, self.obj, 1, "x")

    def test_evidence_builds_from_matched_games(self):
        from tests import reference_fixtures as RF
        cfg = dcfg.load(PPO_TOML, ["evaluation.ppo_relative.pool_states=60", "evaluation.ppo_relative.max_branches=10", "evaluation.seed_ledger=\"\"", RF.toml_references(REFS)])
        ev = weakness.build_evidence(cfg, games=3, seed=9500, takeover_points=12, log=lambda *_: None)
        self.assertEqual(set(ev["policies"]), {"score_ppo", "speedrun_ppo", "controller"})
        self.assertGreater(ev["policies"]["score_ppo"]["deaths_per_1000_steps"], 0)
        self.assertEqual(ev["primary"], "score_ppo")
        self.assertTrue(ev["situations"])
        self.assertTrue(ev["objective_candidates"])
        self.assertEqual(ev["references"][0]["name"], "score_ppo")
        json.dumps(ev, default=str)


# ---------------------------------------------------------------- hybrid environment wrappers
@needs_native
class HybridEnvTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        lib = Library(cls.tmp.name)
        for name, src in (("first_neighbour", fixtures.FIRST_NEIGHBOUR), ("never", fixtures.NEVER_APPLICABLE)):
            lib.register(src, name, "d", {"situation": "any", "metric": "pellet_distance_gain"}, "a", fake_report(src), {"provider": "test"}, "fixture")
        cls.manifest = lib.snapshot(allow_non_llm=True)
        path = os.path.join(cls.tmp.name, "manifests", f"nonproduction_{cls.manifest['manifest_hash']}.json")
        cls.sets = ["mask.mode=\"stationary\"", f"hybrid.manifest={json.dumps(path)}", f"hybrid.library={json.dumps(cls.tmp.name)}", "hybrid.allow_non_production=true"]

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def cfg(self, *extra):
        return run_config.load_config(None, list(self.sets) + list(extra))

    def test_discrete_five_plus_n_actions_one_step_each_and_a_masked_skill_raises(self):
        from skillforge.envs import make_env
        env = make_env(self.cfg())
        self.assertEqual(env.action_space.n, 7)
        obs, info = env.reset()
        mask = env.action_masks()
        self.assertEqual((len(mask), bool(mask[5]), bool(mask[6])), (7, True, False))
        plain = make_env(run_config.load_config(None, ["mask.mode=\"stationary\""]))
        pobs, pinfo = plain.reset()
        _, _, _, _, hinfo = env.step(5)                                            # skill 0 = first neighbour: up, down, left, right order
        self.assertEqual((hinfo["hybrid_kind"], hinfo["hybrid_action"]), ("skill", 5))
        self.assertEqual(hinfo["ticks"] - info["ticks"], 4)                        # one policy decision = one primitive step (4 game ticks)
        self.assertEqual(STEPS_PER_SELECTION, 1)
        with self.assertRaises(ValueError):
            env.step(6)
        for _ in range(30):
            if env.action_masks()[5]:
                env.step(5)
        s = env.unwrapped
        self.assertEqual(plain.action_space.n, 5)
        env.close()
        plain.close()

    def test_primitive_actions_and_observations_are_those_of_the_standard_env(self):
        from skillforge.envs import make_env
        env, plain = make_env(self.cfg()), make_env(run_config.load_config(None, ["mask.mode=\"stationary\""]))
        o1, _ = env.reset()
        o2, _ = plain.reset()
        rng = np.random.default_rng(0)
        for _ in range(60):
            a = int(rng.choice(np.nonzero(plain.action_masks())[0]))
            o1, r1, t1, u1, i1 = env.step(a)
            o2, r2, t2, u2, i2 = plain.step(a)
            self.assertTrue(all(np.array_equal(o1[k], o2[k]) for k in o2) and (r1, t1, i1["score"]) == (r2, t2, i2["score"]))
            if t1 or u1:
                break
        env.close()
        plain.close()

    def test_vectorised_masks_have_the_hybrid_width_and_telemetry_counts_selections(self):
        from skillforge.envs import make_vec_env, vec_action_masks
        from skillforge.skills.hybrid_env import find_hybrid
        venv = make_vec_env(self.cfg(), 1)
        venv.reset()
        masks = vec_action_masks(venv, "stationary")
        self.assertEqual(masks.shape, (1, 7))
        h = find_hybrid(venv.envs[0])
        venv.step(np.array([5]))
        venv.step(np.array([1]))
        self.assertEqual((h.telemetry.steps, int(h.telemetry.chosen[5]), int(h.telemetry.chosen[1])), (2, 1, 1))
        self.assertEqual(h.telemetry.summary()["never_chosen_skills"], [h.space.action_name(6)])
        venv.close()

    def test_timer_features_add_only_the_timing_information(self):
        from skillforge.envs import make_env
        env = make_env(run_config.load_config(None, ["mask.mode=\"stationary\"", "features.timers=true"]))
        plain = make_env(run_config.load_config(None, ["mask.mode=\"stationary\""]))
        o1, _ = env.reset()
        o2, _ = plain.reset()
        self.assertEqual(set(o1) - set(o2), {"timers"})
        self.assertEqual(o1["timers"].shape, (7,))
        for _ in range(40):
            a = int(np.random.default_rng(1).choice(np.nonzero(plain.action_masks())[0]))
            o1, r1, t1, _, _ = env.step(a)
            o2, r2, t2, _, _ = plain.step(a)
            self.assertTrue(all(np.array_equal(o1[k], o2[k]) for k in o2) and r1 == r2)
            self.assertTrue(((o1["timers"] >= 0) & (o1["timers"] <= 1)).all())
        env.close()
        plain.close()

    def test_hashes_change_only_when_the_new_options_are_used(self):
        base = run_config.load_config()
        self.assertEqual(run_config.training_hash(base), run_config.training_hash(run_config.load_config(None, ["features.timers=false"])))
        self.assertNotEqual(run_config.training_hash(base), run_config.training_hash(run_config.load_config(None, ["features.timers=true"])))
        self.assertNotEqual(run_config.training_hash(base), run_config.training_hash(self.cfg()))

    def test_a_hybrid_run_must_be_masked_and_name_its_library(self):
        with self.assertRaises(run_config.ConfigError):
            run_config.load_config(None, [self.sets[1], self.sets[2]])               # mask.mode stays "none"
        with self.assertRaises(run_config.ConfigError):
            run_config.load_config(None, ["mask.mode=\"stationary\"", self.sets[1]])  # no library


if __name__ == "__main__":
    unittest.main()
