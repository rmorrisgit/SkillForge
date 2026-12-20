"""Independent, deterministic skill validation, evaluation and acceptance. No LLM is involved anywhere in this file.

Stages (a candidate must pass them in order; later stages are skipped once an earlier one fails):
  1. structural      restricted-language validation and a smoke run
  2. dev behaviour   skill-specific measurement on development states (reliability, legality, determinism, cost, coverage,
                     effect on the objective's metric vs a random-legal-action reference and the pathfinding baseline)
  3. dev gameplay    full episodes on matched starts: skill where usable, pathfinding baseline elsewhere, against the baseline
                     alone (survival, deaths per step played, score, pellets, level completion, game-over rate, skill usage)
  4. held-out        the behavioural requirements on a disjoint set of states (decides, only pass/fail reaches the agents)
  5. held-out gameplay  the gameplay requirements on a different seed's starts (decides, only pass/fail reaches the agents)
  (6. downstream hybrid-PPO evaluation is future work and is not done here.)
acceptance.mode = "specialist" inserts a paired counterfactual stage after each behaviour stage (dev_cf on a development pool, heldout_cf on a
confirmatory pool, skillforge.discovery.specialist) and turns the gameplay stages into a catastrophe floor; see docs/METHODOLOGY.md.

Acceptance criteria are fixed by config["acceptance"] and by the objective's own thresholds (clamped to config floors);
the report lists every requirement with its measured value. The critic's opinion never enters the decision. Feedback shown
to agents contains development-set numbers and failure examples only; held-out requirements appear as pass/fail. A report is
`accepted` only when every requirement of every stage passed and all stages ran, including held-out gameplay. The report's
`evidence` block gives the number of states each behavioural verdict rests on.
"""
import copy
import hashlib
import json
import statistics
import time

from skillforge.discovery import selective as sel
from skillforge.discovery import ppo_relative as ppo_mod
from skillforge.discovery import reference as ref_mod
from skillforge.discovery import specialist as spec_mod
from skillforge.discovery.ledger import SeedLedger
from skillforge.discovery.config import config_hash, protocol_hash
from skillforge.discovery.scenarios import StateFacts, collect_scenarios, state_key
from skillforge.skills.api import DIR_TO_ACTION, GHOST_MODE_NAMES, build_state, ghost_tile, player_tile
from skillforge.skills.lang import SkillValidationError
from skillforge.skills.maze import blocked_bytes, graph_for, to_index
from skillforge.skills.runtime import compile_skill, source_hash

EVALUATOR_VERSION = "4"      # 4 = skill API 2 (timing facts), acceptance.mode = specialist, behaviour fingerprints, report protocol block
MAX_EXAMPLES = 5
STAGE_ORDER = ("structural", "dev", "dev_cf", "dev_pcf", "dev_gameplay", "heldout", "heldout_gameplay", "heldout_cf", "heldout_pcf")
OVERRIDE_NOTE = ("How the skill is used: wherever skill(state) returns an action, that action is played INSTEAD of the pathfinding "
                 "controller's action. The controller walks to the nearest dot or power pellet and never steps onto a tile within "
                 "Manhattan distance 2 of a chasing or scattering ghost (danger_tiles(state)). Everywhere skill(state) returns None, "
                 "the controller plays.")


# What a baseline measurement does and does not say, per metric. The curriculum agent repeatedly read a low controller value on a
# metric the controller does not pursue as a weakness of the controller; that is its design, and the game benefit is not measured here.
CONTROLLER_READING = {
    "pellet_distance_gain": "The controller pursues the nearest dot or power pellet itself, so a high value means it already does this well; "
                            "little is gained by a skill that only pursues pellets.",
    "power_pellet_distance_gain": "The controller does not pursue power pellets specifically (it walks to the nearest dot or power pellet), so a low value "
                                  "is its design. It says nothing about whether eating a power pellet earlier or later helps the game; this table does not measure that.",
    "frightened_distance_gain": "The controller ignores frightened ghosts, so a negative value is its design. It says nothing about whether chasing them pays: "
                                "that depends on the time left and the distance, which this table does not measure.",
    "danger_distance_gain": "The controller avoids tiles within 2 of a dangerous ghost but does not flee; this is how often its action moves away from danger.",
}


PPO_NOTE = ("How the skill is used in THIS evaluation: a learned policy (a frozen PPO checkpoint) normally chooses every action. To measure the skill, "
            "wherever skill(state) returns an action that action is applied instead of the learned policy's action, for a short run of steps, after which the "
            "learned policy plays on; everywhere skill(state) returns None, the learned policy plays. The evaluator compares this with the learned policy alone "
            "from the identical game state. (In a hybrid agent the policy itself decides whether to select an available skill.)")


def _mean(xs):
    return statistics.fmean(xs) if xs else None


def _req(name, passed, value, threshold, detail="", op=None):
    """One requirement. `op` says how value is compared with threshold (">=", "<=", "==") when the threshold is a number or
    a dict of numbers; string thresholds describe the rule themselves."""
    return {"name": name, "passed": bool(passed), "value": value, "threshold": threshold, "detail": detail, "op": op}


class SkillEvaluator:
    def __init__(self, cfg, dev=None, heldout=None):
        """dev/held-out scenario lists may be injected (tests); otherwise they are collected from the real env."""
        self.cfg, self.ev, self.acc = cfg, cfg["evaluation"], cfg["acceptance"]
        self._dev, self._heldout = dev, heldout
        self._facts, self._baseline_gameplay, self._memo = {}, {}, {}
        self._sel_points, self._sel_facts, self._sel_base, self._runner = {}, {"dev": {}, "heldout": {}}, {"dev": {}, "heldout": {}}, None
        # specialist (paired counterfactual) pools, reference branches and the library skills a candidate must differ from
        self._cf_points, self._cf_facts, self._cf_cache, self._cf_runner = {}, {"dev": {}, "confirm": {}}, {"dev": {}, "confirm": {}}, None
        self._cf_looks = {"dev": 0, "confirm": 0}
        self.known_skills, self._known_outputs = [], {}
        # PPO-relative protocol: one runner per pinned reference, pools and reference branches per (reference, pool)
        self._runners, self._ref_prov, self._pcf_points, self._pcf_facts, self._pcf_cache = None, None, {}, {}, {}
        self.ledger = SeedLedger(self.ev.get("seed_ledger", ""))
        self._session_seed_users = {}

    def set_known_skills(self, skills):
        """[(skill_id, source)] of the accepted library skills; a specialist candidate must not duplicate their behaviour."""
        self.known_skills = list(skills)

    # -- specialist pools: development numbers may be shown to agents, the confirmatory pool never is
    def cf_points(self, label):
        """Counterfactual branch points. The development pool never contains a held-out behaviour state; the confirmatory pool
        contains no state of any other pool (behaviour, selective or counterfactual development)."""
        if label not in self._cf_points:
            spec = self.ev["specialist"]
            if label == "dev":
                exclude = {state_key(x.raw) for x in self.heldout()}
            else:
                exclude = ({state_key(x.raw) for x in self.dev()} | {state_key(x.raw) for x in self.heldout()}
                           | {state_key(p.raw) for p in self.cf_points("dev")})
            self._cf_points[label] = spec_mod.pool(spec, label, exclude)
        return self._cf_points[label]

    def _counterfactual(self, skill, obj, label):
        spec = self.ev["specialist"]
        if self._cf_runner is None:
            self._cf_runner = spec_mod.make_runner(spec, self.ev["step_budget"], self.ev["mask_mode"])
        self._cf_looks[label] += 1
        summary, examples = spec_mod.evaluate_counterfactual(skill, obj, self.cf_points(label), self._cf_runner, sel.make_facts(self._cf_facts[label]),
                                                             self._cf_cache[label], spec, self.ev["step_budget"], self.ev["mask_mode"],
                                                             collect_examples=(label == "dev"))
        seed = spec["dev_seed" if label == "dev" else "confirm_seed"]
        return {"label": label, "seed": seed, "summary": summary, "examples": examples,
                "protocol": {k: spec[k] for k in ("horizon", "checkpoints", "commits", "gate_commit", "references", "pool_states", "stride",
                                                   "max_branches", "confidence", "bootstrap", "ci_seed", "reference_seed")}}

    def _library_requirement(self, skill_outputs, prefix="dev_cf:"):
        """Behavioural novelty against the accepted library skills: on dev states where both act, how often they choose the same action."""
        if not self.known_skills:
            return None
        rows, worst = [], None
        for sid, src in self.known_skills:
            if sid not in self._known_outputs:
                other = compile_skill(src)
                self._known_outputs[sid] = [(lambda r: r.action if r.usable else None)(other.run(self._state(s), self.ev["step_budget"])) for s in self.dev()]
            theirs = self._known_outputs[sid]
            both = [(a, b) for (a, err), b in zip(skill_outputs, theirs) if a is not None and err is None and b is not None]
            if len(both) < self.acc["spec_min_library_states"]:
                continue
            agree = sum(a == b for a, b in both) / len(both)
            rows.append({"skill_id": sid, "states_in_common": len(both), "agreement": round(agree, 3)})
            worst = agree if worst is None else max(worst, agree)
        return _req(prefix + "novel_vs_library", worst is None or worst <= self.acc["spec_max_library_agreement"],
                    rows or "no library skill shares enough states", self.acc["spec_max_library_agreement"],
                    "share of common states where the candidate picks the same action as an accepted library skill (a duplicate adds no capability)", "<=")

    # -- selective-use branch points (development pool may be shown to agents; held-out pool never is)
    def selective_points(self, label):
        """Replayable branch points. The development pool never contains a held-out behaviour state (agents may see its
        examples); the held-out pool contains no development state of either kind."""
        if label not in self._sel_points:
            s = self.ev["selective"]
            if label == "dev":
                exclude = {state_key(x.raw) for x in self.heldout()}
                self._sel_points[label] = sel.collect_branch_points(s["dev_seed"], s["pool_states"], s["stride"], s["noop_max"], exclude=exclude)
            else:
                exclude = {state_key(x.raw) for x in self.dev()} | {state_key(p.raw) for p in self.selective_points("dev")}
                self._sel_points[label] = sel.collect_branch_points(s["heldout_seed"], s["pool_states"], s["stride"], s["noop_max"], exclude=exclude)
        return self._sel_points[label]

    def _selective(self, skill, obj, label):
        s = self.ev["selective"]
        if self._runner is None:
            self._runner = sel.BranchRunner(s["horizon"], s["skill_steps"], self.ev["step_budget"], self.ev["mask_mode"])
        summary, examples = sel.evaluate_selective(skill, obj, self.selective_points(label), self._runner, sel.make_facts(self._sel_facts[label]),
                                                   self._sel_base[label], s["max_branches"], self.ev["step_budget"], self.ev["mask_mode"],
                                                   collect_examples=(label == "dev"), score_band=s["neutral_score_band"],
                                                   pellet_band=s["neutral_pellet_band"])
        return {"label": label, "protocol": {k: s[k] for k in ("horizon", "skill_steps", "max_branches", "pool_states", "stride",
                                                               "neutral_score_band", "neutral_pellet_band")},
                "seed": s[label + "_seed"], "summary": summary, "examples": examples,
                "note": "diagnostic only; not an acceptance requirement"}

    def close(self):
        if self._runner is not None:
            self._runner.close()
            self._runner = None
        if self._cf_runner is not None:
            self._cf_runner.close()
            self._cf_runner = None
        for r in self._runners or []:
            r.close()
        self._runners = None

    # -- scenario sets
    def dev(self):
        if self._dev is None:
            self._dev = collect_scenarios(self.ev["dev_seed"], self.ev["states_per_set"], self.ev["stride"], self.ev["noop_max"])
        return self._dev

    def heldout(self):
        if self._heldout is None:
            seen = {state_key(s.raw) for s in self.dev()}            # held-out states never equal a development state
            self._heldout = collect_scenarios(self.ev["heldout_seed"], self.ev["states_per_set"], self.ev["stride"], self.ev["noop_max"], exclude=seen)
        return self._heldout

    def facts(self, scenario):
        key = id(scenario)
        if key not in self._facts:
            self._facts[key] = StateFacts(scenario.raw)
        return self._facts[key]

    def _state(self, scenario):
        return build_state(scenario.raw, scenario.ticks, self.ev["mask_mode"], timers=scenario.timers)

    def _live_state(self, env, raw):
        """The skill state of the live gameplay env `env` (its raw observation `raw`). A hook for the predictive evaluator, which attaches a simulator."""
        return build_state(raw, env._obs.ticks, self.ev["mask_mode"], timers=env.timers())

    # -- context for the curriculum agent
    def baseline_report(self):
        """Measured weaknesses of the pathfinding baseline: per (situation, metric), how many dev states and the mean
        effect of the baseline's own action and of a random legal action. Negative baseline effect in a situation
        where the objective matters is a measurable weakness."""
        from skillforge.discovery.schemas import COMPATIBLE, SITUATIONS
        rows, scen = [], self.dev()
        for metric, sits in COMPATIBLE.items():
            for sit in sits:
                states = [(s, self.facts(s)) for s in scen if self.facts(s).situation(sit)]
                base, rand, best = [], [], []
                for s, f in states:
                    e = f.effect(metric, s.baseline_action)
                    if e is None:
                        continue
                    base.append(e)
                    legal = self._state(s).get("legal_actions")
                    effects = [f.effect(metric, a) for a in legal if f.effect(metric, a) is not None]
                    rand.append(_mean(effects))
                    best.append(max(effects))
                if len(base) >= self.acc["min_measured_states"]:
                    rows.append({"situation": sit, "metric": metric, "states": len(base),
                                 "baseline_mean_effect": round(_mean(base), 3), "random_legal_mean_effect": round(_mean(rand), 3),
                                 "baseline_improves_fraction": round(sum(e > 0 for e in base) / len(base), 3),
                                 "best_one_step_mean_effect": round(_mean(best), 3),
                                 "headroom_in_metric": round(_mean(best) - _mean(base), 3),
                                 "reading": CONTROLLER_READING[metric]})
        return {"scenario_states": len(scen),
                "situation_counts": {sit: sum(self.facts(s).situation(sit) for s in scen) for sit in SITUATIONS},
                "baseline_effects": rows}

    # -- stages
    def evaluate(self, source, objective, version=1, candidate_id=None):
        """Full evaluation of one candidate. Returns the structured report (a JSON-ready dict). Evaluation is a pure function
        of (source, objective, config, scenario seeds), so a repeated request is answered from a memo."""
        obj_key = json.dumps(objective.to_dict() if hasattr(objective, "to_dict") else dict(objective), sort_keys=True)
        key = (source_hash(source) if isinstance(source, str) else None, obj_key)
        if key in self._memo:
            return dict(copy.deepcopy(self._memo[key]), version=version, candidate_id=candidate_id)
        report = self._evaluate(source, objective, version, candidate_id)
        self._memo[key] = copy.deepcopy(report)
        return report

    # -- development-only entry points for search (no held-out set, no confirmatory pool, no ledger entry)
    def _obj_dict(self, objective):
        return objective.to_dict() if hasattr(objective, "to_dict") else dict(objective)

    RUNTIME_PROBE_STATES = 60

    def runtime_probe(self, source):
        """The first runtime error of `source` on the first development states (structural problems included), or None. A cheap check that decides
        nothing about acceptance; the discovery workflow uses it to ask for a repair (discovery.runtime_repair)."""
        try:
            skill = compile_skill(source)
        except SkillValidationError as e:
            return "structural: " + "; ".join(e.issues[:2])
        seen, first_state = {}, None
        states = self.dev()[:self.RUNTIME_PROBE_STATES]
        for s in states:
            r = skill.run(self._state(s), self.ev["step_budget"])
            if r.error_kind:
                msg = f"{r.error_kind}: {r.error}"
                seen[msg] = seen.get(msg, 0) + 1
                if first_state is None:
                    first_state = s
        if not seen:
            return None
        parts = [f"{m} [in {c} of the first {len(states)} development states]" for m, c in list(seen.items())[:2]]
        return "; ".join(parts) + f"; first failing state: {self.facts(first_state).describe()}"

    def screen_cheap(self, source, objective):
        """Structure and development behaviour only (about 0.1 s). Used to filter and deduplicate candidates before the expensive stages."""
        obj = self._obj_dict(objective)
        key = ("cheap", source_hash(source), json.dumps(obj, sort_keys=True))
        if key in self._memo:
            return copy.deepcopy(self._memo[key])
        t0 = time.perf_counter()
        out = {"sha256": source_hash(source), "structural_ok": False, "issues": [], "runtime_clean": False, "dev_passed": False, "requirements_met": 0, "requirements_total": 0,
               "failed": [], "fingerprint": None, "effect": None, "effect_random": None, "coverage": 0.0, "usable_in_situation": 0, "situation_states": 0}
        try:
            skill = compile_skill(source)
        except SkillValidationError as e:
            out["issues"] = e.issues[:3]
            out["seconds"] = round(time.perf_counter() - t0, 4)
            return out
        dev = self._measure(skill, obj, self.dev(), "dev", collect_examples=False)
        dev.pop("outputs")
        reqs = self._behaviour_requirements(dev, obj, "dev")
        sit = dev["situation_states"]
        out.update(structural_ok=True, runtime_clean=dev["errors"] == 0 and dev["masked_actions"] == 0, dev_passed=all(r["passed"] for r in reqs),
                   requirements_met=sum(r["passed"] for r in reqs), requirements_total=len(reqs), failed=[r["name"].split(":", 1)[1] for r in reqs if not r["passed"]],
                   fingerprint=dev["fingerprint"], effect=dev["mean_effect"], effect_random=dev["mean_effect_random_legal"], coverage=round(dev["usable_in_situation"] / sit, 4) if sit else 0.0,
                   usable_in_situation=dev["usable_in_situation"], situation_states=sit, errors=dev["errors"], masked=dev["masked_actions"],
                   # additive: what failed and where, kept for the candidate record (the screen used to measure these and drop them)
                   error_counts=dev["error_counts"][:3], error_examples=dev["error_examples"][:3], mean_steps=dev["mean_steps"], max_steps=dev["max_steps"],
                   requirements=[{k: r[k] for k in ("name", "passed", "value", "threshold")} for r in reqs])
        if dev.get("navigation"):
            out["navigation"] = dev["navigation"]
        if dev.get("action_hist") is not None:                  # additive (predictive measures): actions returned per id, read by discovery.degeneracy_repair
            out["action_hist"] = list(dev["action_hist"])
        if dev["error_examples"]:
            s = next((x for x in self.dev() if x.index == dev["error_examples"][0]["state"]), None)
            if s is not None:
                out["first_failing_state"] = {"state": s.index, "situation": self.facts(s).describe()}
        out["seconds"] = round(time.perf_counter() - t0, 4)
        self._memo[key] = copy.deepcopy(out)
        return out

    def development_fitness(self, source, objective):
        """Everything the protocol decides on DEVELOPMENT evidence: structure, development behaviour and, when that passes, the development counterfactual of the
        configured mode (ppo_relative: dev_pcf; specialist: dev_cf). Stops there: no held-out behaviour, no gameplay, no confirmatory pool, no seed ledger entry. This is
        the fitness of the parameter optimiser; acceptance is decided later by `evaluate` on the frozen source."""
        obj = self._obj_dict(objective)
        key = ("devfit", source_hash(source), json.dumps(obj, sort_keys=True))
        if key in self._memo:
            return copy.deepcopy(self._memo[key])
        cheap = self.screen_cheap(source, obj)
        out = {"sha256": cheap["sha256"], "fingerprint": cheap["fingerprint"], "structural_ok": cheap["structural_ok"], "behaviour_passed": cheap["dev_passed"],
               "requirements_met": cheap["requirements_met"], "requirements_total": cheap["requirements_total"], "failed": list(cheap["failed"]),
               "net": None, "net_lb": None, "counterfactual_ran": False, "all_passed": False, "seconds": cheap.get("seconds", 0.0)}
        mode = self.acc["mode"]
        if cheap["structural_ok"] and cheap["dev_passed"] and mode in ("ppo_relative", "specialist"):
            t0 = time.perf_counter()
            skill = compile_skill(source)
            if mode == "ppo_relative":
                stage = self._ppo_counterfactual(skill, obj, "dev")
                reqs = ppo_mod.requirements(list(stage["references"].items()), self.ev["ppo_relative"], self.acc, "dev_pcf:")
            else:
                stage = self._counterfactual(skill, obj, "dev")
                reqs = spec_mod.requirements(stage["summary"], self.ev["specialist"], self.acc, "dev_cf:")
            s = stage["summary"]
            g = s["gate"]
            c = (s["cells"].get(str(g["commit"]), {}).get(g["reference"], {})).get(str(g["checkpoint"]))
            out.update(counterfactual_ran=True, requirements_met=out["requirements_met"] + sum(r["passed"] for r in reqs), requirements_total=out["requirements_total"] + len(reqs),
                       failed=out["failed"] + [r["name"].split(":", 1)[1] for r in reqs if not r["passed"]], net=c["net_benefit"]["mean"] if c else None,
                       net_lb=c["net_benefit"]["lo"] if c else None, branched=s["branched"], episodes=s["episodes"])
            out["seconds"] = round(out["seconds"] + time.perf_counter() - t0, 3)
        out["all_passed"] = cheap["structural_ok"] and not out["failed"] and (out["counterfactual_ran"] or mode not in ("ppo_relative", "specialist"))
        self._memo[key] = copy.deepcopy(out)
        return out

    def _evaluate(self, source, objective, version, candidate_id):
        report = {
            "evaluator_version": EVALUATOR_VERSION, "candidate_id": candidate_id, "version": version,
            "source_sha256": source_hash(source) if isinstance(source, str) else None,
            "objective": objective.to_dict() if hasattr(objective, "to_dict") else dict(objective),
            "config": {"config_hash": config_hash(self.cfg), "evaluation": self.ev, "acceptance": self.acc},
            "scenarios": {"dev_seed": self.ev["dev_seed"], "heldout_seed": self.ev["heldout_seed"],
                          "states_per_set": self.ev["states_per_set"], "stride": self.ev["stride"], "mask_mode": self.ev["mask_mode"]},
            "stages": {}, "diagnostics": {}, "requirements": [], "failed_requirements": [], "failure_examples": [], "status": "rejected",
            "accepted": False, "feedback": "",
        }
        obj = objective if isinstance(objective, dict) else objective.to_dict()
        report["protocol"] = self._protocol(source_sha256=report["source_sha256"])
        try:
            skill = compile_skill(source)
        except SkillValidationError as e:
            report["stages"]["structural"] = {"passed": False, "issues": e.issues}
            return self._finish(report, [_req("structural_validation", False, e.issues[:5], "no issues")], "structural")
        reqs = [_req("structural_validation", True, 0, "no issues")]
        report["stages"]["structural"] = {"passed": True}

        dev = self._measure(skill, obj, self.dev(), "dev", collect_examples=True)
        outputs = dev.pop("outputs")
        report["stages"]["dev"] = dev
        report["behaviour_fingerprint"] = dev["fingerprint"]
        reqs += self._behaviour_requirements(dev, obj, "dev")
        report["failure_examples"] = dev["examples"]
        report["evidence"] = {"dev": self._evidence(dev)}
        report["diagnostics"] = {}
        specialist = self.acc["mode"] == "specialist"
        sel_cfg = self.ev["selective"]
        if self.acc["mode"] == "global" and sel_cfg["enabled"] and dev["usable_in_situation"] > 0:
            # informational: runs whether or not the behavioural requirements pass, never changes the verdict
            report["diagnostics"]["selective_dev"] = self._selective(skill, obj, "dev")
            if all(r["passed"] for r in reqs):
                report["diagnostics"]["selective_heldout"] = self._selective(skill, obj, "heldout")   # stored only, never shown
        if not all(r["passed"] for r in reqs):
            report["stages"]["heldout"] = {"skipped": "development requirements failed"}
            return self._finish(report, reqs, "dev")

        if self.acc["mode"] == "ppo_relative":
            return self._ppo_tail(report, skill, obj, reqs, outputs)

        if specialist:
            cf = self._counterfactual(skill, obj, "dev")
            report["stages"]["dev_cf"] = cf
            reqs += spec_mod.requirements(cf["summary"], self.ev["specialist"], self.acc, "dev_cf:")
            lib = self._library_requirement(outputs)
            if lib is not None:
                reqs.append(lib)
            if not all(r["passed"] for r in reqs):
                report["stages"]["heldout"] = {"skipped": "development counterfactual requirements failed"}
                return self._finish(report, reqs, "dev_cf")

        gp = self.ev["gameplay"]
        if not gp["enabled"]:
            report["stages"]["dev_gameplay"] = {"skipped": "disabled in config (evaluation.gameplay.enabled = false)"}
            reqs.append(_req("gameplay_evaluated", False, False, True, "acceptance requires the gameplay stage"))
            return self._finish(report, reqs, "dev")
        game = self._gameplay(skill, "dev_game", gp["dev_seed"])
        reqs += game.pop("requirements")
        report.setdefault("original_gameplay", {})["dev_game"] = game.pop("original_passed")
        report["stages"]["dev_gameplay"] = game
        if not all(r["passed"] for r in reqs):
            report["stages"]["heldout"] = {"skipped": "development gameplay requirements failed"}
            return self._finish(report, reqs, "dev_gameplay")

        held = self._measure(skill, obj, self.heldout(), "heldout", collect_examples=False)
        held.pop("outputs")
        report["stages"]["heldout"] = held
        report["evidence"]["heldout"] = self._evidence(held)
        reqs += self._behaviour_requirements(held, obj, "heldout")
        if not all(r["passed"] for r in reqs):
            return self._finish(report, reqs, "heldout")

        game = self._gameplay(skill, "heldout_game", gp["heldout_seed"])
        reqs += game.pop("requirements")
        report["original_gameplay"]["heldout_game"] = game.pop("original_passed")
        report["stages"]["heldout_gameplay"] = game
        if not specialist or not all(r["passed"] for r in reqs):
            return self._finish(report, reqs, "heldout_gameplay")

        self._use_seeds(report, [self.ev["specialist"]["confirm_seed"]], report["source_sha256"], "heldout_cf")
        cf = self._counterfactual(skill, obj, "confirm")
        cf["examples"] = []                                                      # confirmatory examples are never stored
        report["stages"]["heldout_cf"] = cf
        report["protocol"]["confirm_looks"] = self._cf_looks["confirm"]
        reqs += spec_mod.requirements(cf["summary"], self.ev["specialist"], self.acc, "heldout_cf:")
        return self._finish(report, reqs, "heldout_cf")

    def _seed_freshness(self, seeds, source_sha256=None):
        """Check whether every seed in `seeds` is fresh across both static `inspected_seeds` and the persistent ledger."""
        inspected = {int(x) for x in self.ev["inspected_seeds"]}
        inspected_hits = [int(s) for s in seeds if int(s) in inspected]
        prior_other = {}
        for s in seeds:
            si = int(s)
            others = set(self.ledger.others(si, sha256=source_sha256))
            sess = self._session_seed_users.get(si, set())
            others |= {u for u in sess if source_sha256 is None or u != source_sha256}
            prior_other[str(si)] = len(others)
        reused_hits = [int(s) for s in seeds if prior_other[str(int(s))] > 0]
        fresh = (not inspected_hits) and (not reused_hits)
        return fresh, inspected_hits, prior_other, reused_hits

    def _protocol(self, source_sha256=None):
        """What a reader needs to judge how strong the evidence is: the methodology, the seeds, and whether the confirmatory seed was fresh."""
        spec = self.ev["specialist"]
        specialist = self.acc["mode"] == "specialist"
        if self.acc["mode"] == "ppo_relative":
            p = self.ev["ppo_relative"]
            fresh, inspected_hits, prior_other, reused_hits = self._seed_freshness(p["confirm_seeds"], source_sha256=source_sha256)
            if fresh:
                ev_level = "confirmatory"
            elif inspected_hits:
                ev_level = "exploratory (a confirmatory seed was inspected before)"
            else:
                s0 = reused_hits[0]
                ev_level = f"exploratory (confirmatory seed {s0} was already used by {prior_other[str(s0)]} other candidate(s))"
            return {"mode": "ppo_relative", "evaluator_version": EVALUATOR_VERSION, "ppo_relative_protocol": ppo_mod.version(p), "outcome": p["outcome"], "confirm_seeds": list(p["confirm_seeds"]),
                    "confirm_seeds_fresh": fresh, "inspected_seeds": list(self.ev["inspected_seeds"]), "seed_ledger": self.ev.get("seed_ledger") or None,
                    "seed_prior_candidates": prior_other, "config_hash": config_hash(self.cfg),
                    "protocol_hash": protocol_hash(self.cfg, EVALUATOR_VERSION), "references": self.references(),
                    "evidence_level": ev_level}
        fresh, inspected_hits, prior_other, reused_hits = (
            self._seed_freshness([spec["confirm_seed"]], source_sha256=source_sha256) if specialist else (None, [], {}, [])
        )
        if not specialist:
            ev_level = "baseline (original gates)"
        elif fresh:
            ev_level = "confirmatory"
        elif inspected_hits:
            ev_level = "exploratory (the confirmatory seed was inspected before)"
        else:
            s0 = reused_hits[0]
            ev_level = f"exploratory (confirmatory seed {s0} was already used by {prior_other[str(s0)]} other candidate(s))"
        return {"mode": self.acc["mode"], "evaluator_version": EVALUATOR_VERSION, "specialist_protocol": spec_mod.PROTOCOL_VERSION if specialist else None,
                "confirm_seed": spec["confirm_seed"] if specialist else None, "confirm_seed_fresh": fresh if specialist else None,
                "inspected_seeds": list(self.ev["inspected_seeds"]),
                **({"seed_ledger": self.ev.get("seed_ledger") or None, "seed_prior_candidates": prior_other} if specialist else {}),
                "config_hash": config_hash(self.cfg),
                "protocol_hash": protocol_hash(self.cfg, EVALUATOR_VERSION),
                "evidence_level": ev_level}

    # -- PPO-relative protocol
    def references(self):
        """Provenance of the pinned references (hashes checked against any pin in the config)."""
        if self._ref_prov is None:
            self._ref_prov = ref_mod.describe_all(self.ev["ppo_relative"]["references"])
        return self._ref_prov

    def _reference_runners(self):
        if self._runners is None:
            p = self.ev["ppo_relative"]
            self.references()
            self._runners = [ref_mod.ReferenceRunner(r, p, self.ev["step_budget"], self.ev["mask_mode"]) for r in p["references"]]
        return self._runners

    def _pcf_pool(self, i, pool):
        """Branch points of reference i for pool "dev" or ("confirm", k): games the reference plays, a different seed per pool, no state in two pools."""
        key = (i, pool)
        if key not in self._pcf_points:
            p = self.ev["ppo_relative"]
            seed = p["dev_seed"] if pool == "dev" else p["confirm_seeds"][pool[1]]
            exclude = {state_key(q["raw"]) for (j, other), pts in self._pcf_points.items() if j == i for q in pts}
            runner = self._reference_runners()[i]
            # a different game stream per reference; predictive capabilities (PredictiveEvaluator) need each point's native snapshot for their simulator
            self._pcf_points[key] = runner.collect_points(seed + 1000 * i, p["pool_states"], exclude,
                                                          capture_native=bool(getattr(self, "pcf_capture_native", False)))
            self._pcf_facts[key], self._pcf_cache[key] = {}, {}
        return self._pcf_points[key]

    def _ppo_counterfactual(self, skill, obj, pool):
        p = self.ev["ppo_relative"]
        by_ref, examples = {}, []
        for i, runner in enumerate(self._reference_runners()):
            pts = self._pcf_pool(i, pool)
            summary, ex = ppo_mod.evaluate_pool(skill, obj, runner, pts, self._pcf_facts[(i, pool)], self._pcf_cache[(i, pool)], p, self.ev["mask_mode"],
                                                 collect_examples=(pool == "dev" and i == 0))
            by_ref[runner.name] = summary
            if i == 0:
                examples = ex
        names = [r.name for r in self._runners]
        return {"label": "dev" if pool == "dev" else f"confirm{pool[1] + 1}", "seed": p["dev_seed"] if pool == "dev" else p["confirm_seeds"][pool[1]],
                "references": by_ref, "primary": names[0], "summary": by_ref[names[0]], "examples": examples}

    def _use_seeds(self, report, seeds, sha, stage):
        """Persist confirmatory seed allocation and usage; any previously inspected or reused seed forces exploratory evidence."""
        proto = report["protocol"]
        prior = proto.setdefault("seed_prior_candidates", {})
        inspected = {int(x) for x in self.ev["inspected_seeds"]}
        self.ledger.allocate(seeds, owner=sha, protocol=proto["mode"], protocol_hash=proto["protocol_hash"], stage=stage)
        for s in seeds:
            si = int(s)
            others = set(self.ledger.others(si, sha))
            others |= {u for u in self._session_seed_users.get(si, set()) if u != sha}
            prior[str(si)] = len(others)
            self.ledger.record(si, sha, proto["mode"], proto["protocol_hash"], stage)
            self._session_seed_users.setdefault(si, set()).add(sha)
            if si in inspected:
                if "confirm_seeds_fresh" in proto:
                    proto["confirm_seeds_fresh"] = False
                if "confirm_seed_fresh" in proto:
                    proto["confirm_seed_fresh"] = False
                proto["evidence_level"] = f"exploratory (confirmatory seed {si} was inspected before)"
            elif others:
                if "confirm_seeds_fresh" in proto:
                    proto["confirm_seeds_fresh"] = False
                if "confirm_seed_fresh" in proto:
                    proto["confirm_seed_fresh"] = False
                proto["evidence_level"] = f"exploratory (confirmatory seed {si} was already used by {len(others)} other candidate(s))"

    def _ppo_tail(self, report, skill, obj, reqs, outputs):
        """dev_pcf, held-out behaviour, then every confirmatory pool (heldout_pcf). Returns the finished report."""
        p, acc = self.ev["ppo_relative"], self.acc
        cf = self._ppo_counterfactual(skill, obj, "dev")
        report["stages"]["dev_pcf"] = cf
        reqs += ppo_mod.requirements([(n, s) for n, s in cf["references"].items()], p, acc, "dev_pcf:")
        lib = self._library_requirement(outputs, "dev_pcf:")
        if lib is not None:
            reqs.append(lib)
        if not all(r["passed"] for r in reqs):
            report["stages"]["heldout"] = {"skipped": "development PPO-relative requirements failed"}
            return self._finish(report, reqs, "dev_pcf")
        held = self._measure(skill, obj, self.heldout(), "heldout", collect_examples=False)
        held.pop("outputs")
        report["stages"]["heldout"] = held
        report["evidence"]["heldout"] = self._evidence(held)
        reqs += self._behaviour_requirements(held, obj, "heldout")
        if not all(r["passed"] for r in reqs):
            return self._finish(report, reqs, "heldout")
        if p["screen_only"]:                                   # screening: every development stage passed; confirmation (and its seeds) is a separate, deliberate step
            report["screened"] = True
            return self._finish(report, reqs, "heldout")
        self._use_seeds(report, p["confirm_seeds"], report["source_sha256"], "heldout_pcf")
        pools = []
        for k in range(len(p["confirm_seeds"])):
            c = self._ppo_counterfactual(skill, obj, ("confirm", k))
            pools.append({"label": c["label"], "seed": c["seed"], "references": c["references"], "primary": c["primary"]})
            reqs += ppo_mod.requirements([(n, s) for n, s in c["references"].items()], p, acc, f"heldout_pcf:{k + 1}:")
        report["stages"]["heldout_pcf"] = {"pools": pools}
        return self._finish(report, reqs, "heldout_pcf")

    @staticmethod
    def _evidence(m):
        """How many states the verdict rests on (reported, and required by `sufficient_evidence`)."""
        return {"states": m["states"], "situation_states": m["situation_states"],
                "applicable_in_situation": m["usable_in_situation"], "measured_states": m["measured_states"]}

    def _finish(self, report, reqs, last_stage):
        report["requirements"] = reqs
        report["failed_requirements"] = [r["name"] for r in reqs if not r["passed"]]
        report["last_stage"] = last_stage
        final = {"specialist": "heldout_cf", "ppo_relative": "heldout_pcf"}.get(self.acc["mode"], "heldout_gameplay")
        report["accepted"] = not report["failed_requirements"] and last_stage == final
        report["status"] = "accepted" if report["accepted"] else ("screened" if report.get("screened") and not report["failed_requirements"] else "rejected")
        report["profile"] = spec_mod.profile_of(report)
        if report["accepted"] and self.acc["mode"] == "global":
            report["profile"] = {"kind": "general_strategy", "basis": "passed the original forced-activation gameplay gates (acceptance.mode = global)"}
        report["feedback"] = self._make_feedback(report)
        return report

    def _measure(self, skill, obj, scenarios, label, collect_examples):
        """Run the skill over `scenarios`; returns counts and metric means. Also checks determinism (second pass in reverse
        order with freshly built states, so hidden state between calls would show up as a difference)."""
        n = len(scenarios)
        errors, masked, applicable, steps, outputs = [], 0, 0, [], []
        in_sit = in_sit_usable = 0
        hist = [0] * 5                                   # actions returned in the declared situation (a coarse behaviour descriptor)
        eff_skill, eff_rand, eff_base, examples = [], [], [], []
        for s in scenarios:
            st = self._state(s)
            r = skill.run(st, self.ev["step_budget"])
            outputs.append((r.action, r.error_kind))
            steps.append(r.steps)
            if r.error_kind:
                errors.append({"state": s.index, "error": f"{r.error_kind}: {r.error}"})
            applicable += r.applicable
            masked += bool(r.applicable and r.masked)
            f = self.facts(s)
            if f.situation(obj["situation"]):
                in_sit += 1
                if r.usable:
                    in_sit_usable += 1
                    hist[r.action] += 1
                    e = f.effect(obj["metric"], r.action)
                    if e is not None:
                        eff_skill.append(e)
                        legal = st.get("legal_actions")
                        eff_rand.append(_mean([x for x in (f.effect(obj["metric"], a) for a in legal) if x is not None]))
                        b = f.effect(obj["metric"], s.baseline_action)
                        eff_base.append(0.0 if b is None else b)
                        if collect_examples and e <= 0:
                            examples.append({"state": s.index, "situation": f.describe(), "action": r.action, "effect": e})
        det = self.ev["determinism_states"]
        probe = scenarios[:det]
        rerun = [(lambda r: (r.action, r.error_kind))(skill.run(self._state(s), self.ev["step_budget"])) for s in reversed(probe)][::-1]
        mismatches = sum(a != b for a, b in zip(outputs[:det], rerun))
        examples.sort(key=lambda e: e["effect"])
        return {
            "label": label, "states": n, "errors": len(errors), "error_examples": errors[:MAX_EXAMPLES], "error_counts": _count_errors(errors),
            "applicable": applicable, "masked_actions": masked, "mean_steps": _mean(steps), "max_steps": max(steps) if steps else 0,
            "situation_states": in_sit, "usable_in_situation": in_sit_usable,
            "coverage": (in_sit_usable / in_sit) if in_sit else None, "measured_states": len(eff_skill),
            "mean_effect": _mean(eff_skill), "mean_effect_random_legal": _mean(eff_rand), "mean_effect_baseline": _mean(eff_base),
            "success_fraction": (sum(e > 0 for e in eff_skill) / len(eff_skill)) if eff_skill else None,
            "determinism_checked": len(probe), "determinism_mismatches": mismatches, "examples": examples[:MAX_EXAMPLES],
            "outputs": outputs, "fingerprint": behaviour_fingerprint(outputs), "action_hist": hist,
        }

    def _behaviour_requirements(self, m, obj, label):
        a, p = self.acc, f"{label}:"
        margin = None if m["mean_effect"] is None else m["mean_effect"] - m["mean_effect_random_legal"]
        enough = m["situation_states"] >= a["min_situation_states"] and m["measured_states"] >= a["min_measured_states"]
        return [
            _req(p + "execution_reliable", m["errors"] / m["states"] <= a["max_error_rate"], m["errors"], f"error rate <= {a['max_error_rate']}",
                 "; ".join(e["error"] for e in m["error_counts"][:2])),
            _req(p + "legal_actions", m["masked_actions"] / m["states"] <= a["max_masked_rate"], m["masked_actions"],
                 f"masked-action rate <= {a['max_masked_rate']}", "returned an action the primitive action mask forbids"),
            _req(p + "deterministic", m["determinism_mismatches"] == 0, m["determinism_mismatches"], 0, "same state gave different results", "=="),
            _req(p + "bounded_cost", m["mean_steps"] <= a["max_mean_steps"], round(m["mean_steps"], 1), f"mean interpreter steps <= {a['max_mean_steps']}"),
            _req(p + "sufficient_evidence", enough, {"situation_states": m["situation_states"], "measured": m["measured_states"]},
                 {"situation_states": a["min_situation_states"], "measured": a["min_measured_states"]},
                 "too few states in the declared situation (or too few where the skill applied) to judge the objective", ">="),
            _req(p + "coverage", m["coverage"] is not None and m["coverage"] >= obj["min_coverage"], m["coverage"], obj["min_coverage"],
                 "share of states in the declared situation where the skill returned a usable action", ">="),
            _req(p + "objective_effect", m["mean_effect"] is not None and m["mean_effect"] >= obj["min_effect"], m["mean_effect"],
                 obj["min_effect"], f"mean {obj['metric']} where the skill applies", ">="),
            _req(p + "margin_over_random", margin is not None and margin >= a["min_margin_over_random"], margin, a["min_margin_over_random"],
                 "improvement over a uniformly random legal action in the same states", ">="),
            _req(p + "success_fraction", m["success_fraction"] is not None and m["success_fraction"] >= a["min_success_fraction"],
                 m["success_fraction"], a["min_success_fraction"], "fraction of applications that improve the metric", ">="),
        ]

    # -- gameplay stages (development seed: numbers go to the agents; held-out seed: decides, only pass/fail goes to the agents)
    def _rollouts(self, skill, seed):
        """Play gp['episodes'] episodes from seeded no-op starts. The skill (when given) acts wherever it returns a usable
        action; the pathfinding baseline acts everywhere else. Reference runs (skill=None) use the baseline throughout.
        The same seed gives the same starts to both, so episode i is a matched pair."""
        from skillforge import config as config_mod
        from skillforge.envs import base_env, make_vec_env, raw_observation
        from skillforge.evaluate import run_episodes
        gp = self.ev["gameplay"]
        cfg = config_mod.load_config(None, [f"env.max_episode_steps={gp['max_steps']}"])
        venv = make_vec_env(cfg, 1, noop_max=gp["noop_max"])
        flags = []                                   # per step: 0 baseline acted, 1 skill acted, 2 skill applied but masked
        trace = []                                   # per step, the observation the action was chosen in (compact)
        graph = [None]
        try:
            env, inner = base_env(venv), venv.envs[0]

            def act(obs):
                raw = raw_observation(inner)
                if graph[0] is None:
                    graph[0] = graph_for(blocked_bytes(raw["tiles"]))
                base = env.baseline_action()
                action, flag = base, 0
                if skill is not None:
                    r = skill.run(self._live_state(env, raw), self.ev["step_budget"])
                    if r.usable:
                        action, flag = r.action, 1
                    else:
                        flag = 2 if r.applicable and r.masked else 0
                flags.append(flag)
                t = raw["tiles"]
                trace.append((int(raw["stats"][1]), int(raw["stats"][2]), int(raw["stats"][0]), tuple(int(v) for v in raw["pacman"]),
                              tuple(tuple(int(v) for v in g) for g in raw["ghosts"]), flag, int(action), int(base),
                              int(((t == 2) | (t == 3)).sum())))
                return [action]
            eps = run_episodes(venv, act, gp["episodes"], seed)
        finally:
            venv.close()
        rows, deaths, pos = [], [], 0
        safety = {"skill": [0, 0], "controller": [0, 0]}      # [actions heading onto a controller-danger tile, actions]
        for i, e in enumerate(eps):
            f = flags[pos:pos + e["steps"]]
            seg = trace[pos:pos + e["steps"]]
            pos += e["steps"]
            rows.append({"noop_start": e["noop_start"], "steps": e["steps"], "deaths": e["deaths"], "score": e["score"],
                         "pellets": sum(e["pellets_per_level"]), "levels": e["levels_cleared"], "game_over": bool(e["terminated"]),
                         "truncated": bool(e["truncated"]), "stationary_pct": e["stationary_pct"],
                         "skill_steps": f.count(1), "masked_steps": f.count(2)})
            if graph[0] is not None:
                deaths += _death_contexts(graph[0], seg, i, e, gp["death_context_steps"])
                _action_safety(graph[0], seg, safety)
        return {"seed": seed, "episodes": rows, "summary": summarize_games(rows), "deaths": deaths,
                "action_safety": {k: {"onto_danger": v[0], "actions": v[1]} for k, v in safety.items()}}

    def _gameplay(self, skill, label, seed):
        gp = self.ev["gameplay"]
        key = (seed, gp["episodes"], gp["max_steps"], gp["noop_max"])
        if key not in self._baseline_gameplay:
            self._baseline_gameplay[key] = self._rollouts(None, seed)
        base, cand = self._baseline_gameplay[key], self._rollouts(skill, seed)
        steps = lambda r: sum(e["steps"] for e in r["episodes"])
        return {"seed": seed, "baseline": base["summary"], "with_skill": cand["summary"],
                "per_episode": {"baseline": base["episodes"], "with_skill": cand["episodes"]},
                "deaths": {"baseline": base["deaths"], "with_skill": cand["deaths"]},
                "death_summary": {"baseline": death_summary(base["deaths"], len(base["episodes"]), steps(base)),
                                  "with_skill": death_summary(cand["deaths"], len(cand["episodes"]), steps(cand))},
                # skill-chosen steps in the skill games vs controller-chosen steps in the controller-only reference games
                "action_safety": {"skill": cand["action_safety"]["skill"], "controller": base["action_safety"]["controller"]},
                "protocol": "matched starts; skill where usable, pathfinding baseline elsewhere vs baseline alone",
                "requirements": (gameplay_floor_requirements if self.acc["mode"] == "specialist" else gameplay_requirements)(
                    label, base["episodes"], cand["episodes"], self.acc),
                "original_passed": all(r["passed"] for r in gameplay_requirements(label, base["episodes"], cand["episodes"], self.acc))}

    # -- feedback text for the critic and programmer. Development numbers only: held-out requirements appear as pass/fail.
    @staticmethod
    def _feedback(report):
        return feedback_text(report)

    def _make_feedback(self, report):
        """K0 keeps the historical text byte for byte; the K1/K2 bundles use the compact one."""
        if (self.cfg.get("discovery") or {}).get("knowledge", "K0") != "K0":
            return feedback_text_compact(report)
        return feedback_text(report)


def _fmt(v):
    if v is None:
        return "n/a"
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, float):
        return f"{v:.3f}"
    if isinstance(v, dict):
        return "{" + ", ".join(f"{k}: {_fmt(x)}" for k, x in v.items()) + "}"
    if isinstance(v, list):
        return "[" + "; ".join(_fmt(x) for x in v[:3]) + ("; ..." if len(v) > 3 else "") + "]"
    return str(v)


def _requirement_line(r):
    status = "PASS" if r["passed"] else "FAIL"
    t = r["threshold"]
    rule = f"required {r['op']} {_fmt(t)}" if r.get("op") else f"required: {_fmt(t)}"
    detail = f" ({r['detail']})" if r.get("detail") and not r["passed"] else ""
    return f"  {status} {r['name']}: measured {_fmt(r['value'])}; {rule}{detail}"


def _stage_line(report):
    reqs = report["requirements"]
    parts = []
    mode = (report.get("protocol") or {}).get("mode")
    specialist = mode == "specialist"
    stages = [("structural", "structural", "structural validation"), ("dev", "dev:", "development behaviour")]
    if mode == "ppo_relative":
        stages += [("dev_pcf", "dev_pcf:", "development PPO-relative counterfactual"), ("heldout", "heldout:", "held-out behaviour"),
                   ("heldout_pcf", "heldout_pcf:", "confirmatory PPO-relative counterfactual (every pool)")]
    elif specialist:
        stages.append(("dev_cf", "dev_cf:", "development counterfactual (paired, vs the controller)"))
    if mode != "ppo_relative":
        stages += [("dev_gameplay", "dev_game:", "development gameplay" + (" (catastrophe floor)" if specialist else "")),
                   ("heldout", "heldout:", "held-out behaviour"), ("heldout_gameplay", "heldout_game:", "held-out gameplay" + (" (catastrophe floor)" if specialist else ""))]
    if specialist:
        stages.append(("heldout_cf", "heldout_cf:", "held-out counterfactual"))
    for stage, prefix, label in stages:
        rs = [r for r in reqs if r["name"].startswith(prefix)]
        if not rs:
            parts.append(f"{label} NOT RUN")
            continue
        bad = sum(not r["passed"] for r in rs)
        parts.append(f"{label} {'PASSED' if not bad else 'FAILED'} ({len(rs) - bad}/{len(rs)} requirements met)")
    return "Stages: " + "; ".join(parts) + "."


def _death_lines(game):
    lines = []
    ds, db = game["death_summary"]["with_skill"], game["death_summary"]["baseline"]
    lines.append(f"Deaths with the skill: {ds['deaths']} in {ds['episodes']} episodes ({ds['steps']} steps); controller alone: {db['deaths']} "
                 f"({db['steps']} steps). The skill chose the action at the death step in {ds['skill_chose_last_action']} of {ds['deaths']} deaths "
                 f"and acted within the preceding steps in {ds['skill_acted_in_window']}. Median maze distance to the nearest dangerous ghost "
                 f"at death: {_fmt(ds['median_danger_distance_at_death'])}.")
    sa = game.get("action_safety") or {}
    s, c = sa.get("skill", {}), sa.get("controller", {})
    if s.get("actions"):
        lines.append(f"Skill actions that moved onto a tile the controller treats as dangerous (Manhattan <= 2 of a chasing or scattering "
                     f"ghost): {s['onto_danger']} of {s['actions']} ({s['onto_danger'] / s['actions']:.1%}); the controller's actions in the "
                     f"controller-only games: {c.get('onto_danger', 0)} of {c.get('actions', 0)} "
                     f"({(c.get('onto_danger', 0) / c['actions']) if c.get('actions') else 0:.1%}).")
    shown = [d for d in game["deaths"]["with_skill"] if d["skill_steps_in_window"] > 0][:3] or game["deaths"]["with_skill"][:2]
    for d in shown:
        lines.append(f"Death example (development episode {d['episode']}, step {d['step']}, level {d['level']}, {d['pellets_left']} pellets left): "
                     f"{'the skill' if d['skill_acted_at_death_step'] else 'the controller'} chose action {d['action']} "
                     f"({'the controller had no safe path here (its action 0)' if d['controller_action'] == 0 else 'controller would choose ' + str(d['controller_action'])}); "
                     f"skill acted on {d['skill_steps_in_window']} of the last {d['window']} steps; "
                     f"nearest dangerous ghost {_fmt(d['danger_distance'])} maze steps away (closest in that window {_fmt(d['min_danger_distance_in_window'])}); "
                     f"ghost modes {', '.join(d['ghost_modes'])}.")
    return lines


def _selective_lines(diag):
    s = diag["summary"]
    o = s["overall"]
    pr = diag["protocol"]
    if not s["branched"]:
        return [f"Selective-use diagnostic (development states; informational, not an acceptance requirement): of {s['situation_states']} sampled "
                f"situation states the skill was unavailable in {s['not_available']} and chose the controller's own action in {s['same_as_controller']}, "
                "so there was nothing to compare."]
    lines = [f"Selective-use diagnostic (development states; informational, not an acceptance requirement): in {s['branched']} sampled situation "
             f"states where the skill's action differed from the controller's, the skill's action (then the controller) was compared with the "
             f"controller alone from the identical state for {pr['horizon']} steps. Lost a life: skill branch {o['skill_death_rate']:.0%}, controller "
             f"{o['controller_death_rate']:.0%}. Mean change: score {o['mean_score_delta']:+.1f}, {s['progress_description']} {o['mean_progress_delta']:+.2f}. "
             f"Benefit in {s['benefit_states']}, harm in {s['harm_states']}, no clear difference in {s['neutral_states']}. "
             f"(Unavailable in {s['not_available']} situation states; same action as the controller in {s['same_as_controller']}.)"]
    groups = list(s["by_danger"].items()) + list(s["by_frightened"].items())
    if groups:
        lines.append("By circumstance: " + "; ".join(
            f"{name}: {g['states']} states, benefit {g['benefit_rate']:.0%}, harm {g['harm_rate']:.0%}, lost a life {g['skill_death_rate']:.0%} vs "
            f"{g['controller_death_rate']:.0%}" for name, g in groups) + ".")
    for ex in diag.get("examples", [])[:4]:
        lines.append(f"Selective {ex['outcome']} example (dev point {ex['point']}): {ex['situation']}; skill action {ex['skill_action']} vs controller "
                     f"{ex['controller_action']}; lost a life: skill {ex['skill_died']}, controller {ex['controller_died']}; score {ex['score_delta']:+d}, "
                     f"progress {ex['progress_delta']:+}.")
    return lines


def feedback_text(report):
    """What the programmer and critic read. Development numbers only; held-out requirements appear by name and pass/fail,
    held-out diagnostics not at all."""
    note = OVERRIDE_NOTE if (report.get("protocol") or {}).get("mode") != "ppo_relative" else PPO_NOTE
    if (report.get("protocol") or {}).get("outcome") == "reward":
        note += (" Better or worse is judged by survival first and then by pellets eaten (what a speedrun reward values); game score and ghosts eaten do not "
                 "make a skill better, so a skill that only earns points does not pass.")
    lines = [f"Evaluator status: {report['status']} (last stage run: {report['last_stage']}).", _stage_line(report), note]
    st = report["stages"].get("structural", {})
    if st.get("issues"):
        lines.append("Structural issues (unsupported or invalid skill-language constructs, not a behaviour problem; fix them using only the "
                     "documented language): " + " | ".join(st["issues"][:6]))
    visible = [r for r in report["requirements"] if not r["name"].startswith("heldout")]
    lines.append("Requirements (PASS/FAIL; measured value against the required value):")
    lines += [_requirement_line(r) for r in visible]
    dev = report["stages"].get("dev")
    if dev and "states" in dev:
        lines.append(f"Development behaviour details: {dev['states']} states, {dev['situation_states']} in the declared situation, skill usable in "
                     f"{dev['usable_in_situation']}; mean effect {_fmt(dev['mean_effect'])} (random legal action {_fmt(dev['mean_effect_random_legal'])}, "
                     f"controller {_fmt(dev['mean_effect_baseline'])}); errors {dev['errors']}; masked {dev['masked_actions']}.")
        if dev["error_counts"]:
            lines.append("Runtime errors (a call failed while the skill ran; each distinct message with the number of development states that raised it): "
                         + " | ".join(f"{e['error']} [x{e['count']}, first at state {e['first_state']}]" for e in dev["error_counts"][:3]))
        for ex in dev["examples"][:3]:
            lines.append(f"Failure example (dev state {ex['state']}): {ex['situation']}; skill returned action {ex['action']} with effect {ex['effect']:+.1f}.")
    game = report["stages"].get("dev_gameplay")
    if game and "with_skill" in game:
        s, b = game["with_skill"], game["baseline"]
        lines.append(f"Gameplay on development starts, skill+controller vs controller alone ({s['episodes']} matched episodes): survival steps "
                     f"{s['steps_mean']:.0f} vs {b['steps_mean']:.0f}; deaths per 1000 steps {s['deaths_per_1000_steps']:.2f} vs {b['deaths_per_1000_steps']:.2f}; "
                     f"score {s['score_mean']:.0f} vs {b['score_mean']:.0f}; pellets {s['pellets_mean']:.0f} vs {b['pellets_mean']:.0f}; first-level completion "
                     f"{s['completion_rate']:.2f} vs {b['completion_rate']:.2f}; game over {s['game_over_rate']:.2f} vs {b['game_over_rate']:.2f}; skill acted on "
                     f"{s['skill_usage']:.1%} of steps in {s['usage_episode_fraction']:.0%} of episodes.")
        if "death_summary" in game:
            lines += _death_lines(game)
    diag = (report.get("diagnostics") or {}).get("selective_dev")
    if diag:
        lines += _selective_lines(diag)
    cf = report["stages"].get("dev_cf") or report["stages"].get("dev_pcf")
    if cf and "summary" in cf:
        lines += _counterfactual_lines(cf, (report.get("protocol") or {}).get("outcome") == "reward")
    lines += diagnosis_lines(report)
    prof = report.get("profile")
    if prof and prof.get("kind") not in (None, "inconclusive"):
        lines.append(f"Skill profile so far (deterministic classification, not the verdict): {prof['kind']}: {prof['basis']}.")
    held = [r for r in report["requirements"] if r["name"].startswith("heldout")]
    hidden = [r["name"] for r in held if not r["passed"]]
    if hidden:
        lines.append("Failed held-out requirements (values are withheld): " + ", ".join(hidden))
    elif held:
        lines.append("Held-out requirements: all passed (" + ", ".join(r["name"].split(":", 1)[1] for r in held) + ").")
    else:
        lines.append("Held-out stages were not run.")
    return "\n".join(lines)


def _pass_summary(passed):
    """PASS requirements in one line: numeric ones with value and threshold, the rest by name."""
    nums, names = [], []
    for r in passed:
        v, t = r["value"], r["threshold"]
        short = r["name"]
        if isinstance(v, (int, float)) and not isinstance(v, bool) and isinstance(t, (int, float)) and r.get("op"):
            nums.append(f"{short} {_fmt(v)} {r['op']} {_fmt(t)}")
        else:
            names.append(short)
    return nums, names


def feedback_text_compact(report):
    """Feedback for the K1/K2 knowledge bundles: the same measurements as feedback_text, without the repeated usage note and the duplicate
    gap list. FAIL requirements first and in full (with what each means); PASS requirements as one line of value and threshold. Held-out
    requirements still appear by name and pass/fail only."""
    protocol = report.get("protocol") or {}
    lines = [f"Evaluator status: {report['status']} (last stage run: {report['last_stage']}).", _stage_line(report)]
    st = report["stages"].get("structural", {})
    if st.get("issues"):
        lines.append("Structural issues (invalid skill-language constructs; fix using only the documented language): " + " | ".join(st["issues"][:6]))
    visible = [r for r in report["requirements"] if not r["name"].startswith("heldout")]
    failed = [r for r in visible if not r["passed"]]
    passed = [r for r in visible if r["passed"]]
    if failed:
        lines.append("FAILED requirements (these decide; value measured against the required value, with what each means):")
        for r in failed:
            key = r["name"].split(":", 1)[-1]
            key = "no_harm" if key.startswith("no_harm_") else key
            hint = HINTS.get(key)
            g = _gap(r)
            lines.append(_requirement_line(r) + (f" [short by {g[0]:.3f}]" if g else "") + (f" Meaning: {hint}." if hint else ""))
    nums, names = _pass_summary(passed)
    if nums or names:
        lines.append("PASSED requirements (keep them passing): " + "; ".join(nums) + (("; also passed: " + ", ".join(names)) if names else "") + ".")
    dev = report["stages"].get("dev")
    if dev and "states" in dev:
        lines.append(f"Development behaviour: {dev['states']} states, {dev['situation_states']} in the declared situation, skill usable in {dev['usable_in_situation']}; "
                     f"mean effect {_fmt(dev['mean_effect'])} (random legal action {_fmt(dev['mean_effect_random_legal'])}, controller {_fmt(dev['mean_effect_baseline'])}); "
                     f"errors {dev['errors']}; masked {dev['masked_actions']}.")
        if dev["error_counts"]:
            lines.append("Runtime errors (message, number of development states, first state): "
                         + " | ".join(f"{e['error']} [x{e['count']}, first at state {e['first_state']}]" for e in dev["error_counts"][:3]))
        for ex in dev["examples"][:2]:
            lines.append(f"Failure example (dev state {ex['state']}): {ex['situation']}; skill returned action {ex['action']} with effect {ex['effect']:+.1f}.")
    game = report["stages"].get("dev_gameplay")
    if game and "with_skill" in game:
        s, b = game["with_skill"], game["baseline"]
        lines.append(f"Gameplay on development starts, skill vs reference alone ({s['episodes']} matched episodes): survival steps "
                     f"{s['steps_mean']:.0f} vs {b['steps_mean']:.0f}; deaths per 1000 steps {s['deaths_per_1000_steps']:.2f} vs {b['deaths_per_1000_steps']:.2f}; "
                     f"pellets {s['pellets_mean']:.0f} vs {b['pellets_mean']:.0f}; level completion {s['completion_rate']:.2f} vs {b['completion_rate']:.2f}; "
                     f"skill acted on {s['skill_usage']:.1%} of steps.")
        if "death_summary" in game:
            lines += _death_lines(game)[:2]
    diag = (report.get("diagnostics") or {}).get("selective_dev")
    if diag:
        lines += _selective_lines(diag)[:2]
    cf = report["stages"].get("dev_cf") or report["stages"].get("dev_pcf")
    if cf and "summary" in cf:
        lines += _counterfactual_lines(cf, protocol.get("outcome") == "reward")
    held = [r for r in report["requirements"] if r["name"].startswith("heldout")]
    hidden = [r["name"] for r in held if not r["passed"]]
    if hidden:
        lines.append("Failed held-out requirements (values are withheld): " + ", ".join(hidden))
    elif held:
        lines.append("Held-out requirements: all passed (" + ", ".join(r["name"].split(":", 1)[1] for r in held) + ").")
    else:
        lines.append("Held-out stages were not run.")
    return "\n".join(lines)


HINTS = {
    "execution_reliable": "the skill raised runtime errors; fix the API misuse named in the runtime errors",
    "legal_actions": "the skill returned actions the primitive action mask forbids; check state.legal_actions before returning",
    "deterministic": "the skill gave different answers for the same state; remove any dependence on anything but `state`",
    "bounded_cost": "the skill is too expensive to run: the MEAN cost per decision must stay at most 8000 interpreter steps (and every decision at most "
                    "20000); maze-search helpers charge one step per tile visited, predict() charges 4 x horizon x legal actions, and score() runs once per "
                    "legal action, so a search inside score() costs up to 5 times; compute such values once per decision",
    "non_degenerate": "the capability returns (almost) always the same action; with predictive scoring, equal scores go to the lowest action id (NOOP)",
    "objective_vs_random": "executed as an option, the capability does not achieve the objective's outcome better than random actions of the same length",
    "option_safety": "the capability's futures lose lives more often than the controller's; return None where it cannot act safely",
    "decisive_evidence": "too few states where the capability's future differs from a random option's to judge it",
    "sufficient_evidence": "too few states of the declared situation were available to judge the skill",
    "coverage": "the skill returns None in too many states of its declared situation",
    "objective_effect": "where it acts, the skill does not move toward the objective's target often enough",
    "margin_over_random": "the skill is barely better than a random legal action at its own objective",
    "success_fraction": "too few of the skill's actions improve the objective's metric",
    "survival": "with the skill acting, Pac-Man survives fewer steps; the skill takes over safety wherever it returns an action, so return None where it cannot act safely",
    "death_rate": "with the skill acting, lives are lost more often; look at the death examples for what was nearby",
    "score": "with the skill acting, the game score is lower",
    "pellets": "with the skill acting, fewer pellets are eaten (opportunity cost of the detour)",
    "level_completion": "with the skill acting, fewer games clear the first level",
    "net_benefit": "from the same state, acting beats the controller less often than it loses to it; act only where the benefit is clear, "
                   "using the timing facts the API exposes (frightened time left, speeds, scatter/chase clock)",
    "score_advantage": "from the same state, the skill gains fewer game points than the controller would",
    "pellet_advantage": "from the same state, the skill does not eat more pellets than the learned policy would; a skill must save time or lives to help a speedrun",
    "no_catastrophic_downside": "the skill causes lives to be lost that the controller would not have lost from the same state",
    "no_short_term_trap": "the skill is worse than the controller at an earlier checkpoint even if it recovers later",
    "beats_random_reference": "the skill is not better than a random action sequence of the same length from the same states",
    "distinct_from_controller": "the skill mostly chooses the controller's own action, so it adds nothing to compare",
    "novel_vs_library": "the skill behaves like a skill that is already accepted",
    "no_harm": "the skill leaves a secondary reference policy worse off; a skill must not help one checkpoint at the expense of another",
}


def _gap(r):
    """(absolute shortfall, text) of a failed numeric requirement, or None when it has no numeric comparison."""
    if r["passed"] or r.get("op") not in (">=", "<="):
        return None
    pairs = []
    v, t = r["value"], r["threshold"]
    if isinstance(v, dict) and isinstance(t, dict):
        pairs = [(k, v.get(k), t.get(k)) for k in t]
    elif isinstance(v, (int, float)) and not isinstance(v, bool) and isinstance(t, (int, float)):
        pairs = [(None, v, t)]
    best = None
    for k, a, b in pairs:
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            op = "<=" if (k and "death" in k and r["op"] == ">=") else r["op"]          # a death bound inside a >= requirement (no_harm) is an upper bound
            short = (b - a) if op == ">=" else (a - b)
            if short > 0 and (best is None or short > best[0]):
                best = (short, f"{k + ': ' if k else ''}measured {_fmt(a)}, required {op} {_fmt(b)}, short by {short:.3f}")
    return best


def diagnosis_lines(report, limit=3):
    """Deterministic summary of what blocks acceptance, for agents that misread long reports: the failed development requirements with
    the largest relative shortfall first, each with what the requirement means. Held-out requirements are never listed."""
    rows = []
    for r in report["requirements"]:
        if r["name"].startswith("heldout") or r["passed"]:
            continue
        g = _gap(r)
        key = r["name"].split(":", 1)[-1]
        key = "no_harm" if key.startswith("no_harm_") else key
        rel = (g[0] / (abs(r["threshold"]) + 0.05)) if g and isinstance(r["threshold"], (int, float)) else (g[0] if g else 0.0)
        rows.append((rel, r["name"], g[1] if g else "failed", HINTS.get(key, "")))
    if not rows:
        return []
    rows.sort(key=lambda x: -x[0])
    out = ["Largest remaining gaps (deterministic; PASS/FAIL above is authoritative):"]
    out += [f"  {i + 1}. {name}: {gap}" + (f". Meaning: {hint}." if hint else "") for i, (_, name, gap, hint) in enumerate(rows[:limit])]
    return out


def _counterfactual_lines(cf, reward_outcome=False):
    s = cf["summary"]
    g = s["gate"]
    ref = g["reference"]
    who = "the controller" if ref == "controller" else "the reference policy"
    cell = (s["cells"].get(str(g["commit"])) or {})
    ctl = (cell.get(ref) or {}).get(str(g["checkpoint"]))
    if not ctl:
        return [f"Counterfactual diagnostic (development pool): {s['situation_states']} situation states, the skill was unavailable in {s['not_available']} and "
                f"chose {who}'s own action in {s['same_as_controller']}; nothing to compare."]
    f = lambda v: "n/a" if v is None else f"{v:+.2f}"
    f1 = lambda v: "n/a" if v is None else f"{v:+.1f}"                       # bounds are None when the states come from fewer than 3 games
    f3 = lambda v: "n/a" if v is None else f"{v:+.3f}"
    lines = [f"Paired counterfactual (development pool): in {s['branched']} states where the skill acted differently from the controller, the skill acted "
             f"(up to {g['commit']} consecutive steps while applicable) and then {who} played, compared with {who} alone from the identical "
             f"state, after {g['checkpoint']} steps. Better in {ctl['benefit']}, worse in {ctl['harm']}, no clear difference in {ctl['neutral']}; "
             f"net benefit {f(ctl['net_benefit']['mean'])} (lower bound {f(ctl['net_benefit']['lo'])}); mean score change {ctl['score_delta']['mean']:+.1f} "
             f"(lower bound {f1(ctl['score_delta']['lo'])}); extra lives lost per state {f3(ctl['death_delta']['mean'])} (upper bound {f3(ctl['death_delta']['hi'])})."]
    short = [(h, c["net_benefit"]["mean"]) for h, c in (cell.get(ref) or {}).items()]
    lines.append("Net benefit by checkpoint (steps): " + ", ".join(f"{h}: {f(v)}" for h, v in short) + ".")
    if ref != "controller" and ctl.get("pellet_delta_ci"):
        pc = ctl["pellet_delta_ci"]
        lines.append(f"Speedrun-relevant ({'a requirement here' if reward_outcome else 'reported, not a requirement'}): pellets eaten {pc['mean']:+.1f} per state over {g['checkpoint']} steps (lower bound "
                     f"{'n/a' if pc['lo'] is None else format(pc['lo'], '+.1f')}); the speedrun reward changes by 10 per pellet.")
    rnd = (cell.get("random_legal") or {}).get(str(g["checkpoint"]))
    if rnd:
        lines.append(f"Against a random legal action sequence of the same length: net benefit {f(rnd['net_benefit']['mean'])}.")
    single = (s["cells"].get("1") or {}).get(ref, {}).get(str(g["checkpoint"]))
    if single and str(g["commit"]) != "1":
        lines.append(f"A single skill action followed by the controller: net benefit {f(single['net_benefit']['mean'])} ({single['benefit']} better, {single['harm']} worse).")
    dc = s.get("death_causes")
    if dc and dc["skill_only_deaths"]:
        lines.append(f"Lives lost only in the skill branch: {dc['skill_only_deaths']} ({dc['direct']} direct, {dc['delayed']} delayed).")
    strata = s.get("strata") or {}
    parts = [f"{n}: {x['states']} states, net {x['net_benefit']:+.2f}" for grp in ("danger", "frightened_time") for n, x in (strata.get(grp) or {}).items() if x]
    if parts:
        lines.append("Where it helps (descriptive, small groups): " + "; ".join(parts) + ".")
    for ex in cf.get("examples", [])[:3]:
        lines.append(f"Counterfactual {ex['outcome']} example (dev point {ex['point']}): {ex['situation']}; skill action {ex['skill_action']} vs controller "
                     f"{ex['controller_action']}; lost a life: skill {ex['skill_died']}, controller {ex['controller_died']}; score {ex['score_delta']:+d}.")
    return lines


def summary_metrics(report):
    """A compact, agent-visible summary of one report (development numbers and pass/fail only), used to compare versions."""
    visible = [r for r in report["requirements"] if not r["name"].startswith("heldout")]
    dev = report["stages"].get("dev") or {}
    game = report["stages"].get("dev_gameplay") or {}
    g = lambda name: next((r["value"] for r in visible if r["name"] == name), None)
    sel_dev = ((report.get("diagnostics") or {}).get("selective_dev") or {}).get("summary") or {}
    o = sel_dev.get("overall") or {}
    cf_sum = (report["stages"].get("dev_cf") or report["stages"].get("dev_pcf") or {}).get("summary") or {}
    cf_nb = ((cf_sum.get("cells") or {}).get(str((cf_sum.get("gate") or {}).get("commit")), {}).get((cf_sum.get("gate") or {}).get("reference", "controller"), {})
             .get(str((cf_sum.get("gate") or {}).get("checkpoint")), {}) or {}).get("net_benefit") or {}
    return {"last_stage": report["last_stage"], "accepted": report["accepted"], "screened": bool(report.get("screened")),
            "requirements_met": sum(r["passed"] for r in visible), "requirements_checked": len(visible),
            "failed": [r["name"] for r in report["requirements"] if not r["passed"]],
            "dev_coverage": dev.get("coverage"), "dev_mean_effect": dev.get("mean_effect"), "dev_errors": dev.get("errors"),
            "gameplay_survival_ratio": g("dev_game:survival"), "gameplay_score_ratio": g("dev_game:score"),
            "gameplay_deaths_per_1000": g("dev_game:death_rate"),
            "gameplay_skill_usage": ((game.get("with_skill") or {}).get("skill_usage")),
            "selective_benefit_states": sel_dev.get("benefit_states"), "selective_harm_states": sel_dev.get("harm_states"),
            "selective_branched": sel_dev.get("branched"), "selective_mean_score_delta": o.get("mean_score_delta"),
            "cf_branched": cf_sum.get("branched"), "cf_net_benefit": cf_nb.get("mean"), "cf_net_benefit_lb": cf_nb.get("lo"),
            "profile": (report.get("profile") or {}).get("kind"), "behaviour_fingerprint": report.get("behaviour_fingerprint")}


def rank_key(report):
    """Order of candidates by evaluation progress (higher is better), from agent-visible information only: accepted first,
    then the furthest stage reached, then the number of development requirements met, then gameplay survival, then the
    development effect. Used to keep the best candidate, never to accept one."""
    m = summary_metrics(report)
    stage = STAGE_ORDER.index(report["last_stage"]) if report["last_stage"] in STAGE_ORDER else -1
    num = lambda v: v if isinstance(v, (int, float)) and not isinstance(v, bool) else float("-inf")
    return (bool(report["accepted"]), bool(report.get("screened")), stage, m["requirements_met"], num(m["cf_net_benefit_lb"]), num(m["gameplay_survival_ratio"]), num(m["dev_mean_effect"]))


def _count_errors(errors):
    """Identical runtime errors collapsed to {error, count, first_state}, in order of first occurrence."""
    out = {}
    for e in errors:
        entry = out.setdefault(e["error"], {"error": e["error"], "count": 0, "first_state": e["state"]})
        entry["count"] += 1
    return list(out.values())


def _tiles_of(pac, ghosts):
    raw = {"pacman": pac, "ghosts": ghosts}
    return player_tile(raw), [(ghost_tile(raw, i), ghosts[i][3]) for i in range(4)]


def _heading(graph, pidx, pdir, action):
    if action == 0:
        action = DIR_TO_ACTION[pdir]
    for a, n in graph.moves[pidx]:
        if a == action:
            return n
    return pidx


def _action_safety(graph, seg, safety):
    """Count actions whose next tile is one the controller treats as dangerous (Manhattan distance <= 2 of a chasing or
    scattering ghost), separately for skill-chosen and controller-chosen steps."""
    for lives, level, score, pac, ghosts, flag, action, base, pellets in seg:
        pt, gh = _tiles_of(pac, ghosts)
        n = _heading(graph, to_index(pt), pac[2], action)
        hx, hy = n % 28, n // 28
        unsafe = any(mode in (1, 2) and abs(gx - hx) + abs(gy - hy) <= 2 for (gx, gy), mode in gh)
        bucket = safety["skill" if flag == 1 else "controller"]
        bucket[0] += unsafe
        bucket[1] += 1


def _danger_distance(graph, pt, gh):
    dangerous = [to_index(t) for t, mode in gh if mode in (1, 2)]
    if not dangerous:
        return None
    dist = graph.bfs([to_index(pt)])[0]
    ds = [dist[g] for g in dangerous if dist[g] >= 0]
    return min(ds) if ds else None


def _death_contexts(graph, seg, episode, e, window):
    """The circumstances of each life lost in one episode: the last observation before the death and the `window` steps
    leading to it. A death shows as a drop in lives at the next step; the final death of a game-over episode is its last step."""
    idx = [j for j in range(len(seg) - 1) if seg[j + 1][0] < seg[j][0]]
    if e["terminated"] and seg and (not idx or idx[-1] != len(seg) - 1):
        idx.append(len(seg) - 1)
    out = []
    for d in idx:
        lives, level, score, pac, ghosts, flag, action, base, pellets = seg[d]
        pt, gh = _tiles_of(pac, ghosts)
        win = seg[max(0, d - window + 1):d + 1]
        win_d = [x for x in (_danger_distance(graph, *_tiles_of(w[3], w[4])) for w in win) if x is not None]
        out.append({"episode": episode, "noop_start": e["noop_start"], "step": d, "level": level, "score": score, "lives_before": lives,
                    "pellets_left": pellets, "skill_acted_at_death_step": flag == 1, "skill_steps_in_window": sum(1 for w in win if w[5] == 1),
                    "window": len(win), "action": action, "controller_action": base, "action_differs": action != base,
                    "danger_distance": _danger_distance(graph, pt, gh), "min_danger_distance_in_window": min(win_d) if win_d else None,
                    "ghost_modes": [GHOST_MODE_NAMES[m] if 0 <= m < len(GHOST_MODE_NAMES) else str(m) for _, m in gh],
                    "frightened_ghosts": sum(1 for _, m in gh if m == 3),
                    "dangerous_within_2_manhattan": sum(1 for t, m in gh if m in (1, 2) and abs(t[0] - pt[0]) + abs(t[1] - pt[1]) <= 2)})
    return out


def death_summary(deaths, episodes, steps):
    """Aggregates of _death_contexts rows."""
    n = len(deaths)
    by_skill = sum(d["skill_acted_at_death_step"] for d in deaths)
    recent = sum(d["skill_steps_in_window"] > 0 for d in deaths)
    near = [d["danger_distance"] for d in deaths if d["danger_distance"] is not None]
    return {"deaths": n, "episodes": episodes, "steps": steps, "skill_chose_last_action": by_skill, "skill_acted_in_window": recent,
            "median_danger_distance_at_death": statistics.median(near) if near else None}


def summarize_games(rows):
    """Aggregate matched-episode rows. Deaths are normalised by the steps actually played, because a game ends after three."""
    n, steps = len(rows), max(sum(r["steps"] for r in rows), 1)
    mean = lambda key: _mean([float(r[key]) for r in rows]) if rows else 0.0
    return {"episodes": n, "steps_mean": mean("steps"), "deaths_per_1000_steps": 1000 * sum(r["deaths"] for r in rows) / steps,
            "score_mean": mean("score"), "pellets_mean": mean("pellets"), "completion_rate": (sum(r["levels"] >= 1 for r in rows) / n) if n else 0.0,
            "game_over_rate": mean("game_over"), "truncated_rate": mean("truncated"), "stationary_pct_mean": mean("stationary_pct"),
            "skill_usage": sum(r["skill_steps"] for r in rows) / steps, "skill_masked_rate": sum(r["masked_steps"] for r in rows) / steps,
            "usage_episode_fraction": (sum(r["skill_steps"] > 0 for r in rows) / n) if n else 0.0}


def behaviour_fingerprint(outputs):
    """Hash of what a skill returned on every development state (action or error kind). Two candidates with the same fingerprint behave
    identically on all of those states however different their code looks, so they are the same candidate for refinement purposes."""
    return hashlib.sha256(json.dumps([[a, e] for a, e in outputs]).encode()).hexdigest()[:16]


def _ratio(x, y):
    return x / y if y else (1.0 if x >= 0 else 0.0)


FLOOR_NAMES = ("matched_scenarios", "survival", "death_rate", "score", "pellets", "skill_usage")


def gameplay_floor_requirements(label, base_rows, cand_rows, acc):
    """Specialist mode: forced-activation gameplay as a catastrophe floor. The same measurements as gameplay_requirements, with the
    floor_* thresholds (a skill that is only played where it chooses to act may cost something against the controller playing alone,
    because a policy chooses when to use it) and without the completion, game-over and stationary checks. Pure function of its inputs."""
    floors = dict(acc, min_survival_ratio=acc["floor_min_survival_ratio"], max_death_rate_ratio=acc["floor_max_death_rate_ratio"],
                  min_score_ratio=acc["floor_min_score_ratio"], min_pellet_ratio=acc["floor_min_pellet_ratio"])
    out = []
    for r in gameplay_requirements(label, base_rows, cand_rows, floors):
        if r["name"].split(":", 1)[1] in FLOOR_NAMES:
            out.append(dict(r, detail=("catastrophe floor; " + r["detail"]).strip("; ")))
    return out


def gameplay_requirements(label, base_rows, cand_rows, acc):
    """Non-inferiority of skill+baseline against the baseline alone on matched episodes, plus proof that the skill acted.
    Predetermined by config["acceptance"]; a pure function of the two episode lists. Deaths are compared per step played
    (not per episode: three lives cap them), survival and progress (score, pellets, level completion) must not drop, and
    the skill must actually have acted on enough steps and in enough episodes, so a skill cannot pass by staying idle."""
    b, c, p = summarize_games(base_rows), summarize_games(cand_rows), label + ":"
    starts_b, starts_c = [r["noop_start"] for r in base_rows], [r["noop_start"] for r in cand_rows]
    survival, score, pellets = _ratio(c["steps_mean"], b["steps_mean"]), _ratio(c["score_mean"], b["score_mean"]), _ratio(c["pellets_mean"], b["pellets_mean"])
    death_limit = b["deaths_per_1000_steps"] * acc["max_death_rate_ratio"] + acc["death_rate_slack"]
    r3 = lambda v: round(v, 3)
    return [
        _req(p + "matched_scenarios", starts_b == starts_c and len(cand_rows) >= acc["min_gameplay_episodes"], {"episodes": len(cand_rows), "same_starts": starts_b == starts_c},
             {"episodes": acc["min_gameplay_episodes"], "same_starts": True}, "candidate and reference must play the same starts, enough of them", ">="),
        _req(p + "survival", survival >= acc["min_survival_ratio"], r3(survival), acc["min_survival_ratio"],
             f"mean steps survived {c['steps_mean']:.0f} vs {b['steps_mean']:.0f} (truncated: {c['truncated_rate']:.2f} vs {b['truncated_rate']:.2f})", ">="),
        _req(p + "death_rate", c["deaths_per_1000_steps"] <= death_limit, r3(c["deaths_per_1000_steps"]), r3(death_limit),
             f"deaths per 1000 steps vs {b['deaths_per_1000_steps']:.2f} baseline", "<="),
        _req(p + "game_over_rate", c["game_over_rate"] - b["game_over_rate"] <= acc["max_extra_game_over_rate"], r3(c["game_over_rate"] - b["game_over_rate"]),
             acc["max_extra_game_over_rate"], "extra episodes that ended in game over before the time limit", "<="),
        _req(p + "score", score >= acc["min_score_ratio"], r3(score), acc["min_score_ratio"], f"mean game score {c['score_mean']:.0f} vs {b['score_mean']:.0f}", ">="),
        _req(p + "pellets", pellets >= acc["min_pellet_ratio"], r3(pellets), acc["min_pellet_ratio"], f"mean pellets eaten {c['pellets_mean']:.0f} vs {b['pellets_mean']:.0f}", ">="),
        _req(p + "level_completion", b["completion_rate"] - c["completion_rate"] <= acc["max_completion_drop"], r3(b["completion_rate"] - c["completion_rate"]),
             acc["max_completion_drop"], f"drop in first-level completion ({c['completion_rate']:.2f} vs {b['completion_rate']:.2f})", "<="),
        _req(p + "stationary", c["stationary_pct_mean"] - b["stationary_pct_mean"] <= acc["max_stationary_increase_pct"],
             r3(c["stationary_pct_mean"] - b["stationary_pct_mean"]), acc["max_stationary_increase_pct"], "extra % of steps standing still against a wall", "<="),
        _req(p + "skill_usage", c["skill_usage"] >= acc["min_skill_usage"] and c["usage_episode_fraction"] >= acc["min_usage_episode_fraction"],
             {"steps": r3(c["skill_usage"]), "episodes": r3(c["usage_episode_fraction"])},
             {"steps": acc["min_skill_usage"], "episodes": acc["min_usage_episode_fraction"]}, "share of steps the skill acted, and of episodes in which it acted", ">="),
    ]
