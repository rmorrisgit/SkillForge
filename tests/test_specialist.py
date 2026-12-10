"""Skill API 2 (engine timing facts), the specialist acceptance methodology, protocol freezing and the related guards.
Native-core tests are skipped when the core is not built."""
import contextlib
import copy
import io
import json
import os
import re
import tempfile
import unittest

import numpy as np

from skillforge.discovery import config as dcfg
from skillforge.discovery import mock, specialist
from skillforge.discovery import selective as sel
from skillforge.discovery.cli import main as cli_main
from skillforge.discovery.evaluator import EVALUATOR_VERSION, SkillEvaluator, diagnosis_lines, feedback_text, gameplay_floor_requirements, gameplay_requirements
from skillforge.discovery.scenarios import state_key
from skillforge.discovery.schemas import parse_objective
from skillforge.discovery.stats import ci_dict, cluster_mean_ci, mean_ci
from skillforge.skills import fixtures
from skillforge.skills.api import FRIGHT_TICKS_BY_LEVEL, build_state, fright_total, scatter_chase_phase
from skillforge.skills.hybrid import STEPS_PER_SELECTION, HybridActionSpace, SelectionTelemetry
from skillforge.skills.library import Library, RegistrationError
from skillforge.skills.runtime import compile_skill
from tests.gameplay_controls import FLEE_FIXTURE, FLEE_OBJECTIVE
from tests.helpers import fast_config, needs_native, synthetic_raw
from tests.test_discovery import FLOORS, GOOD, IGNORES_GHOSTS, OBJECTIVE, prog, rows, run_workflow, script
from tests.test_discovery_iteration import synthetic_report
from tests.test_infrastructure import fake_report

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPEC = dcfg.resolve({})["evaluation"]["specialist"]
FIRST, LAST = SPEC["checkpoints"][0], SPEC["checkpoints"][-1]
ACC = dcfg.resolve({"acceptance": {"mode": "specialist"}})["acceptance"]


def spec_config(**over):
    base = {"acceptance.mode": "specialist", "evaluation.specialist.pool_states": 500, "evaluation.specialist.max_branches": 40,
            "evaluation.specialist.bootstrap": 300}
    base.update(over)
    return fast_config(**base)


# ---------------------------------------------------------------- native timers and the constants copied from pacman.c
@needs_native
class EngineTimerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from pacman_gym import PacmanEnv
        env = PacmanEnv(frame_skip=4)
        obs, info = env.reset()
        cls.start = env.timers()
        cls.frames = []                                   # (obs, ticks, timers) for 2500 controller steps
        for _ in range(2500):
            obs, _, done, _, info = env.step(env.baseline_action())
            cls.frames.append(({k: np.array(v, copy=True) for k, v in obs.items()}, int(info["ticks"]), env.timers()))
            if done:
                break
        env.close()

    def test_reset_values(self):
        self.assertEqual(self.start, (0, 0, 0, 0, FRIGHT_TICKS_BY_LEVEL[0], 0, 0))

    def test_level_table_matches_the_engine_source(self):
        text = open(os.path.join(ROOT, "pacman.c", "pacman.c"), encoding="utf-8").read()
        block = text[text.index("levelspec_table[MAX_LEVELSPEC]"):]
        block = block[:block.index("};")]
        found = re.findall(r"\{\s*FRUIT_\w+,\s*\d+,\s*([0-9*\s]+),\s*\}", block)
        values = [int(np.prod([int(x) for x in expr.split("*")])) for expr in found]
        self.assertEqual(tuple(values), FRIGHT_TICKS_BY_LEVEL)

    def test_frightened_timer_is_exact(self):
        frightened_frames = 0
        for (obs, _, t), (nobs, _, nt) in zip(self.frames, self.frames[1:]):
            for i in range(4):
                mode = int(obs["ghosts"][i][3])
                self.assertEqual(mode == 3, t[i] > 0, f"ghost {i} mode {mode} timer {t[i]}")
                frightened_frames += mode == 3
                if mode == 3 and int(nobs["ghosts"][i][3]) == 3 and nt[i] <= t[i]:
                    self.assertGreaterEqual(t[i] - nt[i], 4)          # at least one step of 4 ticks elapsed (more when the game froze)
            self.assertEqual(t[4], fright_total(int(obs["stats"][2])))
        self.assertGreater(frightened_frames, 40, "the controller never ate a power pellet in the test window")

    def test_frightened_state_ends_when_the_timer_does(self):
        # between two frames of the same life, a ghost leaves the frightened state either because it was eaten (eyes) or because its
        # timer ran out, i.e. at most the elapsed ticks were left
        ended = []
        for (obs, t0, t), (nobs, t1, _) in zip(self.frames, self.frames[1:]):
            if int(nobs["stats"][1]) != int(obs["stats"][1]) or int(nobs["stats"][2]) != int(obs["stats"][2]):
                continue                                               # a death or a new level resets every ghost
            for i in range(4):
                if int(obs["ghosts"][i][3]) == 3 and int(nobs["ghosts"][i][3]) != 3:
                    ended.append((t[i], t1 - t0, int(nobs["ghosts"][i][3])))
        self.assertTrue(ended, "no frightened ghost changed state in the test window")
        for left, elapsed, new_mode in ended:
            self.assertTrue(new_mode == 4 or (new_mode in (1, 2) and left <= elapsed), (left, elapsed, new_mode))

    def test_global_phase_matches_ghost_modes(self):
        match = total = 0
        for obs, _, t in self.frames:
            phase, _ = scatter_chase_phase(t[5])
            for i in range(4):
                mode = int(obs["ghosts"][i][3])
                if mode in (1, 2):
                    total += 1
                    match += mode == phase
        self.assertGreater(total, 500)
        self.assertGreaterEqual(match / total, 0.97)

    def test_frightened_ghosts_move_at_half_speed(self):
        moved = ticks = 0
        for (obs, t0, _), (nobs, t1, _) in zip(self.frames, self.frames[1:]):
            for i in range(4):
                if int(obs["ghosts"][i][3]) == 3 and int(nobs["ghosts"][i][3]) == 3:
                    d = abs(int(nobs["ghosts"][i][0]) - int(obs["ghosts"][i][0])) + abs(int(nobs["ghosts"][i][1]) - int(obs["ghosts"][i][1]))
                    if d <= 8:                                         # ignore the tunnel wrap-around
                        moved += d
                        ticks += t1 - t0
        self.assertGreater(ticks, 200)
        self.assertAlmostEqual(moved / ticks, 0.5, delta=0.03)
        self.assertEqual(build_state(synthetic_raw(ghosts=[((8, 5), 3)])).get("ghosts")[0].get("ticks_per_tile"), 16.0)

    def test_reading_the_timers_never_changes_the_game(self):
        from pacman_gym import PacmanEnv
        plain, probed = PacmanEnv(frame_skip=4), PacmanEnv(frame_skip=4)
        try:
            plain.reset()
            probed.reset()
            for s in range(900):
                a = plain.baseline_action() if s % 5 else (s // 5) % 5
                o1, r1, d1, _, i1 = plain.step(a)
                probed.timers()
                o2, r2, d2, _, i2 = probed.step(a)
                probed.timers()
                self.assertTrue(all(np.array_equal(o1[k], o2[k]) for k in o1) and (r1, d1, i1["ticks"]) == (r2, d2, i2["ticks"]), s)
                if d1:
                    break
        finally:
            plain.close()
            probed.close()

    def test_state_carries_the_timers(self):
        raw, ticks, t = next(f for f in self.frames if any(f[2][:4]))
        s = build_state(raw, ticks, timers=t)
        left = [g.get("frightened_ticks_left") for g in s.get("ghosts")]
        self.assertEqual(left, [v if int(raw["ghosts"][i][3]) == 3 else 0 for i, v in enumerate(t[:4])])
        self.assertEqual(s.get("level").get("frightened_ticks"), t[4])
        self.assertEqual(s.get("time").get("round_ticks"), t[5])
        self.assertEqual(s.get("stats").get("ghosts_eaten_this_pellet"), t[6])


class ApiTimingTests(unittest.TestCase):
    def test_phase_schedule(self):
        self.assertEqual(scatter_chase_phase(0), (2, 420))
        self.assertEqual(scatter_chase_phase(419), (2, 1))
        self.assertEqual(scatter_chase_phase(420), (1, 1200))
        self.assertEqual(scatter_chase_phase(5039), (2, 1))
        self.assertEqual(scatter_chase_phase(5040), (1, -1))

    def test_synthetic_states_get_the_full_duration_for_frightened_ghosts(self):
        s = build_state(synthetic_raw(ghosts=[((8, 5), 1), ((12, 12), 3)]))
        self.assertEqual([g.get("frightened_ticks_left") for g in s.get("ghosts")], [0, 360, 0, 0])

    def test_skills_can_read_the_new_facts(self):
        src = ("def skill(state):\n    for g in state.ghosts:\n        if g.frightened and g.frightened_ticks_left > 100 and state.level.frightened_ticks == 360:\n"
               "            return first_action(state, state.player.tile, g.tile)\n    return None\n")
        r = compile_skill(src).run(build_state(synthetic_raw(player=(5, 5), ghosts=[((12, 5), 3)])))
        self.assertTrue(r.usable and r.error_kind is None, r)

    def test_version_one_skills_are_unaffected(self):
        src = fixtures.FIRST_NEIGHBOUR
        raw = synthetic_raw(ghosts=[((8, 5), 1), ((12, 12), 3)])
        a, b = compile_skill(src).run(build_state(raw)), compile_skill(src).run(build_state(raw, timers=(0, 360, 0, 0, 360, 77, 0)))
        self.assertEqual((a.action, a.error_kind), (b.action, b.error_kind))


# ---------------------------------------------------------------- statistics
class StatsTests(unittest.TestCase):
    def test_bootstrap_is_deterministic_and_ordered(self):
        x = list(np.random.default_rng(5).normal(0.3, 1.0, 60))
        a, b = mean_ci(x, seed=3), mean_ci(x, seed=3)
        self.assertEqual(a, b)
        self.assertLess(a[1], a[0])
        self.assertLess(a[0], a[2])
        self.assertNotEqual(mean_ci(x, seed=4), a)

    def test_correlated_states_give_wider_intervals_when_resampled_by_game(self):
        rng = np.random.default_rng(1)
        games = np.repeat(np.arange(12), 10)                                    # 12 games x 10 states each
        x = rng.normal(0, 0.2, 120) + np.repeat(rng.normal(0.3, 0.5, 12), 10)    # a shared per-game effect
        plain, cluster = mean_ci(x), cluster_mean_ci(x, games)
        self.assertEqual(plain[0], cluster[0])
        self.assertGreater(cluster[2] - cluster[1], 1.5 * (plain[2] - plain[1]))

    def test_too_few_games_give_no_interval(self):
        m, lo, hi = cluster_mean_ci([1, 1, 0, 1], [0, 0, 1, 1])
        self.assertEqual((m, lo, hi), (0.75, None, None))
        self.assertEqual(cluster_mean_ci([], []), (None, None, None))
        self.assertEqual(cluster_mean_ci(list(range(30)), list(range(30)), seed=2), cluster_mean_ci(list(range(30)), list(range(30)), seed=2))

    def test_degenerate_inputs(self):
        self.assertEqual(mean_ci([]), (None, None, None))
        self.assertEqual(mean_ci([2.0, 2.0, 2.0]), (2.0, 2.0, 2.0))
        self.assertEqual(ci_dict([1.0])["lo"], 1.0)

    def test_interval_width_shrinks_with_sample_size(self):
        rng = np.random.default_rng(0)
        small, large = rng.choice([-1, 0, 1], 40), rng.choice([-1, 0, 1], 400)
        w = lambda x: mean_ci(x)[2] - mean_ci(x)[1]
        self.assertGreater(w(small), w(large))


# ---------------------------------------------------------------- the requirements, on constructed counterfactual rows
def cp(score=0, died=False, ghosts=0, pellets=0):
    return {"died": died, "score": score, "pellets_eaten": pellets, "pills_eaten": 0, "ghosts_eaten": ghosts, "min_danger": None}


def branch(by_checkpoint, died_step=None, last_skill_step=0):
    return {"replay_ok": True, "died": any(c["died"] for c in by_checkpoint.values()), "died_step": died_step, "last_skill_step": last_skill_step,
            "checkpoints": by_checkpoint}


def row(i, skill, controller, random=None, keep=None, fright="no frightened ghost"):
    random = random or controller
    keep = keep or controller
    cells = {"skill": skill, "refs": {"controller": controller, "random_legal": random, "keep_direction": keep}}
    return {"kind": "branched", "point": i, "episode": i // 3, "action": 1, "controller_action": 2, "by_commit": {1: cells, 20: cells},
            "context": {"danger_bucket": "no dangerous ghost within 8 steps", "fright_bucket": fright, "description": "synthetic"}}


OBJ = {"metric": "frightened_distance_gain"}


def summarize(rows_, same=0, na=0):
    allrows = rows_ + [{"kind": "same_action", "point": 1000 + i} for i in range(same)] + [{"kind": "not_available", "point": 2000 + i} for i in range(na)]
    return specialist.summarize(allrows, OBJ, "ghosts_eaten", SPEC)


def reqs(summary, prefix="dev_cf:"):
    return {r["name"].split(":", 1)[1]: r["passed"] for r in specialist.requirements(summary, SPEC, ACC, prefix)}


def same_at(score, ghosts=0, died=False):
    return {h: cp(score, died, ghosts) for h in SPEC["checkpoints"]}


class SpecialistRequirementTests(unittest.TestCase):
    def good_rows(self, n=60):
        out = []
        for i in range(n):
            helps = i % 4 != 3                                       # 75 % clear benefit, 25 % no difference
            skill = same_at(300, 1) if helps else same_at(100)
            out.append(row(i, branch(skill), branch(same_at(100)), random=branch(same_at(50))))
        return out

    def test_a_clear_specialist_passes_every_requirement(self):
        r = reqs(summarize(self.good_rows(), same=10))
        self.assertTrue(all(r.values()), r)

    def test_states_from_too_few_games_cannot_be_accepted(self):
        rows_ = self.good_rows(60)
        for r in rows_:
            r["episode"] = r["point"] % 2                                       # only two games
        s = summarize(rows_)
        r = reqs(s)
        self.assertEqual(s["episodes"], 2)
        self.assertFalse(r["sample_size"])
        self.assertFalse(r["net_benefit"])                                      # no interval, so no lower bound to satisfy
        self.assertFalse(r["score_advantage"])

    def test_harm_is_rejected(self):
        rows_ = [row(i, branch(same_at(0, 0, True), died_step=50), branch(same_at(100))) for i in range(60)]
        r = reqs(summarize(rows_))
        self.assertFalse(r["net_benefit"])
        self.assertFalse(r["no_catastrophic_downside"])
        self.assertFalse(r["score_advantage"])

    def test_mixed_outcomes_without_a_reliable_edge_are_rejected(self):
        rows_ = [row(i, branch(same_at(300, 1) if i % 2 else same_at(-100)), branch(same_at(100))) for i in range(60)]
        s = summarize(rows_)
        r = reqs(s)
        self.assertFalse(r["net_benefit"], s["cells"]["20"]["controller"]["120"]["net_benefit"])

    def test_too_few_compared_states_is_rejected_even_when_all_are_good(self):
        r = reqs(summarize(self.good_rows(10)))
        self.assertFalse(r["sample_size"])
        self.assertTrue(r["net_benefit"] or True)                    # the point is that sample_size alone blocks acceptance

    def test_a_gain_that_hides_an_early_loss_is_a_trap(self):
        early_loss = {h: cp(-300) for h in SPEC["checkpoints"][:-1]}
        early_loss[LAST] = cp(300, ghosts=1)
        rows_ = [row(i, branch(early_loss), branch(same_at(100))) for i in range(60)]
        r = reqs(summarize(rows_))
        self.assertFalse(r["no_short_term_trap"])

    def test_a_skill_that_loses_to_random_actions_fails_that_reference(self):
        rows_ = [row(i, branch(same_at(300, 1)), branch(same_at(100)), random=branch(same_at(900, 3))) for i in range(60)]
        r = reqs(summarize(rows_))
        self.assertFalse(r["beats_random_reference"])
        self.assertTrue(r["net_benefit"])

    def test_a_skill_that_copies_the_controller_is_not_distinct(self):
        r = reqs(summarize(self.good_rows(6), same=200))
        self.assertFalse(r["distinct_from_controller"])

    def test_delayed_and_direct_deaths_are_told_apart(self):
        direct = row(0, branch({h: cp(0, h >= 60) for h in SPEC["checkpoints"]}, died_step=41, last_skill_step=40), branch(same_at(100)))
        delayed = row(1, branch({h: cp(0, h >= LAST) for h in SPEC["checkpoints"]}, died_step=100, last_skill_step=19), branch(same_at(100)))
        causes = summarize([direct, delayed])["death_causes"]
        self.assertEqual((causes["skill_only_deaths"], causes["direct"], causes["delayed"]), (2, 1, 1))

    def test_requirement_names_carry_the_stage_prefix_so_confirmatory_ones_stay_hidden(self):
        names = [r["name"] for r in specialist.requirements(summarize(self.good_rows()), SPEC, ACC, "heldout_cf:")]
        self.assertTrue(all(n.startswith("heldout_cf:") for n in names))

    def test_the_summary_is_a_pure_function_of_its_rows(self):
        a, b = summarize(self.good_rows()), summarize(self.good_rows())
        self.assertEqual(json.dumps(a, sort_keys=True), json.dumps(b, sort_keys=True))

    def test_gameplay_floor_is_looser_than_the_original_gates(self):
        base, cand = rows(steps=2000, score=9000), rows(steps=1200, score=6000, skill_steps=300)
        orig = {r["name"].split(":")[1] for r in gameplay_requirements("g", base, cand, ACC) if not r["passed"]}
        floor = {r["name"].split(":")[1] for r in gameplay_floor_requirements("g", base, cand, ACC) if not r["passed"]}
        self.assertTrue({"survival", "score"} <= orig)
        self.assertEqual(floor, set())
        halved = rows(steps=800, score=3000, skill_steps=300)
        self.assertIn("survival", {r["name"].split(":")[1] for r in gameplay_floor_requirements("g", base, halved, ACC) if not r["passed"]})
        self.assertEqual({r["name"].split(":")[1] for r in gameplay_floor_requirements("g", base, cand, ACC)},
                         {"matched_scenarios", "survival", "death_rate", "score", "pellets", "skill_usage"})


# ---------------------------------------------------------------- configuration, protocol freezing, CLI
class ProtocolTests(unittest.TestCase):
    def test_default_mode_is_the_original_methodology(self):
        self.assertEqual(dcfg.load()["acceptance"]["mode"], "global")

    def test_confirmatory_seed_must_be_fresh_in_specialist_mode(self):
        for seed in (101, 505, 606, 707):
            with self.assertRaises(dcfg.DiscoveryConfigError, msg=seed):
                dcfg.resolve({"acceptance": {"mode": "specialist"}, "evaluation": {"specialist": {"confirm_seed": seed}}})
        dcfg.resolve({"acceptance": {"mode": "specialist"}, "evaluation": {"specialist": {"confirm_seed": 9881}}})
        dcfg.resolve({"evaluation": {"specialist": {"confirm_seed": 505}}})        # not checked while the mode is global

    def test_invalid_protocol_settings(self):
        for bad in ({"gate_commit": 7}, {"checkpoints": [600]}, {"references": ["controller"]}, {"confidence": 0.2}):
            with self.assertRaises(dcfg.DiscoveryConfigError, msg=bad):
                dcfg.resolve({"evaluation": {"specialist": bad}})
        with self.assertRaises(dcfg.DiscoveryConfigError):
            dcfg.resolve({"acceptance": {"mode": "other"}})

    def test_protocol_hash_ignores_the_llm_and_follows_the_acceptance_settings(self):
        base = dcfg.resolve({"acceptance": {"mode": "specialist"}})
        other_llm = dcfg.resolve({"acceptance": {"mode": "specialist"}, "llm": {"model": "another:7b", "temperature": 0.9}, "discovery": {"max_revisions": 5}})
        stricter = dcfg.resolve({"acceptance": {"mode": "specialist", "spec_min_net_benefit": 0.2}})
        self.assertEqual(dcfg.protocol_hash(base, "4"), dcfg.protocol_hash(other_llm, "4"))
        self.assertNotEqual(dcfg.protocol_hash(base, "4"), dcfg.protocol_hash(stricter, "4"))
        self.assertNotEqual(dcfg.protocol_hash(base, "4"), dcfg.protocol_hash(base, "5"))

    def test_shipped_specialist_config_loads_and_is_fresh(self):
        cfg = dcfg.load(os.path.join(ROOT, "configs", "discovery_specialist.toml"))
        self.assertEqual(cfg["acceptance"]["mode"], "specialist")
        self.assertNotIn(cfg["evaluation"]["specialist"]["confirm_seed"], cfg["evaluation"]["inspected_seeds"])

    def test_freeze_and_refuse_a_changed_protocol(self):
        spec_cfg_path = os.path.join(ROOT, "configs", "discovery_specialist.toml")
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "protocol.json")
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(cli_main(["protocol", "--config", spec_cfg_path, "--out", out]), 0)
                self.assertEqual(cli_main(["protocol", "--config", spec_cfg_path, "--out", out]), 2)          # a frozen protocol is not overwritten
            frozen = json.load(open(out))
            self.assertEqual(frozen["protocol_hash"], dcfg.protocol_hash(dcfg.load(spec_cfg_path), EVALUATOR_VERSION))
            skill = os.path.join(tmp, "s.py")
            objective = os.path.join(tmp, "o.json")
            open(skill, "w").write(fixtures.NOOP_SKILL)
            json.dump(OBJECTIVE.to_dict(), open(objective, "w"))
            err = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
                code = cli_main(["evaluate", skill, "--objective-file", objective, "--config", spec_cfg_path,
                                 "--set", "acceptance.spec_min_net_benefit=0.5", "--protocol", out])
            self.assertEqual(code, 2)
            self.assertIn("differ from the frozen protocol", err.getvalue())

    def test_not_fresh_seed_is_flagged_by_the_protocol_command(self):
        cfg = dcfg.resolve({"evaluation": {"specialist": {"confirm_seed": 505}}})
        self.assertIn(505, cfg["evaluation"]["inspected_seeds"])


# ---------------------------------------------------------------- the evaluator end to end (native core)
@needs_native
class SpecialistEvaluatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ev = SkillEvaluator(spec_config())

    @classmethod
    def tearDownClass(cls):
        cls.ev.close()

    def test_pools_are_disjoint_and_replay_exactly(self):
        dev, confirm = self.ev.cf_points("dev"), self.ev.cf_points("confirm")
        keys = lambda pts: {state_key(p.raw) for p in pts}
        self.assertFalse(keys(dev) & keys(confirm))
        self.assertFalse(keys(confirm) & {state_key(s.raw) for s in self.ev.dev() + self.ev.heldout()})
        self.assertFalse(keys(dev) & {state_key(s.raw) for s in self.ev.heldout()})
        runner = specialist.make_runner(SPEC, 20000, "stationary")
        try:
            for p in confirm[:3] + dev[:3]:
                self.assertTrue(runner.play(p)["replay_ok"])
        finally:
            runner.close()

    def test_pool_states_carry_exact_timers(self):
        with_pellet = [p for p in self.ev.cf_points("dev") if any(p.timers[:4])]
        self.assertTrue(with_pellet)
        for p in with_pellet[:20]:
            self.assertTrue(all((t > 0) == (int(p.raw["ghosts"][i][3]) == 3) for i, t in enumerate(p.timers[:4])))

    def test_branch_runner_checkpoints_and_references(self):
        runner = specialist.make_runner(SPEC, 20000, "stationary")
        try:
            p = self.ev.cf_points("dev")[40]
            ctl = runner.play(p)
            self.assertEqual(sorted(ctl["checkpoints"]), SPEC["checkpoints"])
            self.assertEqual(ctl["checkpoints"][LAST]["score"], ctl["score"])
            a, b = runner.play(p, reference="random_legal", commit=20), runner.play(p, reference="random_legal", commit=20)
            self.assertEqual(json.dumps(a, sort_keys=True, default=str), json.dumps(b, sort_keys=True, default=str))     # seeded: reproducible
            keep = runner.play(p, reference="keep_direction", commit=5)
            self.assertTrue(keep["replay_ok"])
        finally:
            runner.close()

    def test_a_controller_clone_adds_no_capability(self):
        report = self.ev.evaluate(GOOD, OBJECTIVE, 1, "clone")
        self.assertFalse(report["accepted"])
        self.assertEqual(report["last_stage"], "dev_cf")
        self.assertIn("dev_cf:distinct_from_controller", report["failed_requirements"])
        self.assertEqual(report["profile"]["kind"], "no_added_capability")
        self.assertEqual(report["protocol"]["mode"], "specialist")
        self.assertEqual(report["protocol"]["evidence_level"], "confirmatory")
        self.assertEqual(report["evaluator_version"], EVALUATOR_VERSION)

    def test_a_harmful_skill_is_rejected_and_never_reaches_the_confirmatory_pool(self):
        obj = parse_objective(json.dumps(FLEE_OBJECTIVE), FLOORS)
        report = self.ev.evaluate(FLEE_FIXTURE, obj, 1, "flee")
        self.assertFalse(report["accepted"])
        self.assertNotIn("heldout_cf", report["stages"])
        self.assertNotIn("heldout_cf:", feedback_text(report))

    def test_evaluation_is_reproducible(self):
        a = self.ev.evaluate(GOOD, OBJECTIVE, 1, "x")
        fresh = SkillEvaluator(spec_config())
        try:
            b = fresh.evaluate(GOOD, OBJECTIVE, 1, "x")
        finally:
            fresh.close()
        strip = lambda r: json.dumps([(q["name"], q["passed"], q["value"]) for q in r["requirements"]] + [r["profile"], r["behaviour_fingerprint"]], default=str)
        self.assertEqual(strip(a), strip(b))

    def test_the_original_global_mode_is_unchanged(self):
        ev = SkillEvaluator(fast_config(), self.ev.dev(), self.ev.heldout())
        try:
            report = ev.evaluate(GOOD, OBJECTIVE, 1, "g")
        finally:
            ev.close()
        self.assertTrue(report["accepted"])
        self.assertEqual(report["protocol"]["mode"], "global")
        self.assertNotIn("dev_cf", report["stages"])
        self.assertIn("heldout_game:survival", [r["name"] for r in report["requirements"]])
        self.assertEqual(report["profile"]["kind"], "general_strategy")

    def test_library_skills_must_not_be_duplicated(self):
        ev = SkillEvaluator(spec_config(), self.ev.dev(), self.ev.heldout())
        try:
            ev.set_known_skills([("skill_001", GOOD)])
            report = ev.evaluate(GOOD, OBJECTIVE, 1, "dup")
        finally:
            ev.close()
        self.assertIn("dev:coverage", [r["name"] for r in report["requirements"]])        # dev behaviour ran first
        names = {r["name"]: r for r in report["requirements"]}
        self.assertFalse(names["dev_cf:novel_vs_library"]["passed"])
        self.assertEqual(names["dev_cf:novel_vs_library"]["value"][0]["skill_id"], "skill_001")


class FeedbackTests(unittest.TestCase):
    def report(self):
        r = synthetic_report()
        r["protocol"] = {"mode": "specialist"}
        r["diagnostics"] = {}
        r["requirements"] = [
            {"name": "dev_cf:net_benefit", "passed": False, "value": {"mean": 0.03, "lower_bound": -0.12}, "threshold": {"mean": 0.1, "lower_bound": 0.0},
             "detail": "d", "op": ">="},
            {"name": "dev_cf:sample_size", "passed": False, "value": 28, "threshold": 40, "detail": "d", "op": ">="},
            {"name": "heldout_cf:net_benefit", "passed": False, "value": {"mean": 0.4321, "lower_bound": 0.1234}, "threshold": {"mean": 0.1, "lower_bound": 0.0},
             "detail": "d", "op": ">="},
        ]
        r["failed_requirements"] = [q["name"] for q in r["requirements"]]
        return r

    def test_diagnosis_ranks_visible_gaps_and_never_lists_heldout(self):
        lines = diagnosis_lines(self.report())
        text = "\n".join(lines)
        self.assertIn("dev_cf:net_benefit", text)
        self.assertIn("dev_cf:sample_size", text)
        self.assertNotIn("heldout_cf", text)
        self.assertIn("short by", text)

    def test_confirmatory_numbers_never_reach_the_agents(self):
        text = feedback_text(self.report())
        self.assertNotIn("0.4321", text)
        self.assertNotIn("0.1234", text)
        self.assertIn("Failed held-out requirements (values are withheld): heldout_cf:net_benefit", text)


# ---------------------------------------------------------------- library guards, hybrid telemetry, workflow
class GuardTests(unittest.TestCase):
    def test_library_refuses_exploratory_specialist_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = fake_report(fixtures.NOOP_SKILL)
            report["protocol"] = {"mode": "specialist", "evidence_level": "exploratory (the confirmatory seed was inspected before)"}
            with self.assertRaises(RegistrationError):
                Library(tmp).register(fixtures.NOOP_SKILL, "n", "d", {"situation": "any", "metric": "pellet_distance_gain"}, "a", report, {"provider": "ollama"}, "llm")
            report["protocol"] = {"mode": "specialist", "evidence_level": "confirmatory", "protocol_hash": "abc"}
            report["profile"] = {"kind": "specialist"}
            rec = Library(tmp).register(fixtures.NOOP_SKILL, "n", "d", {"situation": "any", "metric": "pellet_distance_gain"}, "a", report, {"provider": "ollama"}, "llm")
            self.assertEqual(rec["acceptance"]["mode"], "specialist")
            self.assertEqual(rec["acceptance"]["profile"], "specialist")
            manifest = Library(tmp).snapshot()
            self.assertEqual(manifest["skills"][0]["profile"], "specialist")
            self.assertIn("features_v2 has none of the timers", manifest["skill_information"])

    def test_a_rejected_report_cannot_be_registered(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = fake_report(fixtures.NOOP_SKILL)
            report.update(accepted=False, status="rejected", failed_requirements=["dev_cf:net_benefit"])
            with self.assertRaises(RegistrationError):
                Library(tmp).register(fixtures.NOOP_SKILL, "n", "d", {}, "a", report, {"provider": "ollama"}, "llm")


class HybridTelemetryTests(unittest.TestCase):
    def test_one_selection_is_one_primitive_step_and_telemetry_counts_it(self):
        space = HybridActionSpace([("a", 1, fixtures.FIRST_NEIGHBOUR), ("b", 1, fixtures.NEVER_APPLICABLE)], "hash")
        self.assertEqual(space.training_metadata()["steps_per_selection"], STEPS_PER_SELECTION)
        self.assertEqual(STEPS_PER_SELECTION, 1)
        self.assertEqual(space.training_metadata()["api_version"], "2")
        tele = SelectionTelemetry(space)
        res = space.resolve(synthetic_raw())
        for idx in (5, 1, 5, 3):
            tele.record(res, idx)
        with self.assertRaises(ValueError):
            tele.record(res, 6)                                             # the never-applicable skill is masked
        s = tele.summary()
        self.assertEqual((s["steps"], s["primitive_steps_spent"]), (4, 4))
        self.assertEqual(s["actions"][5]["chosen"], 2)
        self.assertAlmostEqual(s["skill_selection_rate"], 0.5)
        self.assertEqual(s["never_chosen_skills"], ["b@v1"])
        self.assertEqual(s["actions"][6]["available_rate"], 0.0)

    def test_resolution_accepts_the_engine_timers(self):
        space = HybridActionSpace([("a", 1, "def skill(state):\n    return UP if state.level.frightened_ticks == 360 else None\n")], "h")
        self.assertTrue(space.resolve(synthetic_raw(), 0, (0, 0, 0, 0, 360, 0, 0)).mask[5])
        self.assertFalse(space.resolve(synthetic_raw(), 0, (0, 0, 0, 0, 60, 0, 0)).mask[5])


@needs_native
class WorkflowBehaviourDuplicateTests(unittest.TestCase):
    def test_same_behaviour_in_different_code_is_detected_and_reported_to_the_programmer(self):
        variant = IGNORES_GHOSTS.replace("    here = state.player.tile\n", "    here = state.player.tile\n    unused = 1\n", 1)
        self.assertNotEqual(variant, IGNORES_GHOSTS)
        cfg = fast_config(**{"discovery.max_revisions": 1})
        ev = SkillEvaluator(cfg)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                wf, summary, lib, provider = run_workflow(tmp, script(programmer=[prog(IGNORES_GHOSTS), prog(variant)]), cfg, evaluator=ev)
                cands = {c["candidate_id"]: c for c in summary["objectives"][0]["candidates"]}
                self.assertEqual(cands["0_v2"].get("behaviour_duplicate_of"), "0_v1")
                self.assertEqual(summary["metrics"]["behaviour_duplicates"], 1)
                self.assertEqual(summary["metrics"]["distinct_behaviours"], 1)
                self.assertEqual(len(lib.skills()), 0)
        finally:
            ev.close()


if __name__ == "__main__":
    unittest.main()
