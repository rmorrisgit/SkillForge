"""Development evaluation of predictive capabilities (the predictive tier's acceptance; never a production acceptance). No LLM is involved.

PredictiveEvaluator is a SkillEvaluator whose development scenarios carry native snapshots, so a predictive capability can simulate from
every state, and whose gameplay states carry a simulator of the live game. It answers the interface the discovery workflow and the
independent-sampling search use (screen_cheap, development_fitness, evaluate, baseline_report), so the LLM pathway, deduplication,
parameter optimisation and provenance are reused unchanged. Stages (development evidence only; no held-out pool, no confirmatory seed):

  structural      the composed source compiles (restricted language, predictive builtins)
  dev             the existing behaviour requirements of the objective on snapshot-carrying development states (reliability, legality,
                  determinism, bounded cost, evidence, coverage, effect, margin over random, success fraction), plus non-degeneracy
  dev_advice      DIAGNOSTIC: where the capability acts and differs from the pathfinding controller, both first actions are branched from
                  the same snapshot and the controller plays `advice_horizon` steps; benefit / harm by (life lost, then pellets)
  dev_gameplay    the existing gameplay non-inferiority requirements (evaluator.gameplay_requirements, thresholds of [acceptance]
                  unchanged): matched starts, capability where usable, controller elsewhere, vs the controller alone

accepted = every requirement passed through dev_gameplay. The report says protocol.mode = "predictive_dev" and evidence_level = "development";
only skillforge.predictive.library.PredictiveLibrary takes such a report (skills.library.Library.register refuses it).

predictive.protocol selects how the capability is judged after the dev stage; the protocols are separate and none changes another:
  "original"         the stages above (controller-relative)
  "strategic"        dev measured on simulated futures (skillforge.predictive.strategic), then dev_gameplay (controller-relative)
  "ppo_single_step"  dev as "original" (one-step metrics), then the PPO-relative counterfactual of skillforge.discovery.ppo_relative with the
                     execution semantics of hybrid training: at a branch state of games a frozen PPO policy plays, the capability's action is used
                     for ONE step (commits = [1]) and the policy plays on; compared with the policy alone from the same state. dev_pcf on
                     development pools, then heldout_pcf on every confirmatory pool (fresh seeds, ledger), unless evaluation.ppo_relative.screen_only.
                     The capability gets the simulator view of the branch state exactly as in a hybrid environment. Report mode
                     "predictive_ppo_relative"; evidence level "confirmatory" when every confirmatory seed was fresh.
  "ppo_option"       as "ppo_single_step", but at a branch state the capability is executed as an OPTION (skillforge/skills/options.py, with
                     evaluation.ppo_relative.execution = "option"): it keeps control while it returns a usable action, for at most each of `commits`
                     steps (the gate is gate_commit), then the policy plays on; the random reference acts for the same number of steps. With
                     commits = [1] it is the single-step protocol. Report mode "predictive_ppo_option"; PPO-relative protocol version 4."""
import copy
import hashlib
import json

from skillforge.discovery import ppo_relative as ppo_mod
from skillforge.discovery.config import config_hash
from skillforge.discovery.evaluator import EVALUATOR_VERSION, SkillEvaluator, _req
from skillforge.discovery.scenarios import collect_scenarios
from skillforge.predictive import navigation as nav_mod
from skillforge.predictive import strategic as strategic_mod
from skillforge.predictive.simulator import SimContext, Simulator
from skillforge.skills.api import DIR_TO_ACTION, build_state
from skillforge.skills import options as options_mod
from skillforge.skills.lang import SkillValidationError
from skillforge.skills.runtime import compile_skill, source_hash

PREDICTIVE_EVALUATOR_VERSION = "p1"
PPO_SINGLE_STEP = "ppo_single_step"
PPO_OPTION = "ppo_option"             # the same PPO-relative tail with evaluation.ppo_relative.execution = "option" (skillforge/skills/options.py)
PPO_OPTION_MODE = "predictive_ppo_option"
PPO_MODE = "predictive_ppo_relative"
OPTION_NAV = "option_nav"             # dev stage measured with option execution on navigation outcomes (skillforge/predictive/navigation.py), then the option tail
OPTION_NAV_MODE = "predictive_option_nav"
# The three claims an evaluation can support, never to be conflated (recorded in every PPO-relative report):
CLAIMS = {"forced_execution": "improvement when the capability is executed wherever it is usable in the evaluated states (this evaluation)",
          "selective_use": "potential improvement if a policy selected it only in favourable states (diagnostic contexts; not decided here)",
          "trained_hybrid": "improvement after Hybrid PPO has learned when to select it (only a training comparison can show this)"}
DEFAULTS = {"max_sim_steps": 1200, "max_horizon": 60, "states_per_set": 300, "advice_horizon": 60, "advice_max_states": 120,
            "gameplay": {"episodes": 8, "max_steps": 3000, "seed": 303, "noop_max": 30},
            "min_distinct_actions": 2, "max_action_share": 0.9, "library": "runs/predictive_library"}


_DELAYED = ("ghosts_eaten", "power_pellets_eaten", "dangerous_near_power_pellet", "end_safe_tiles",
            "end_pellets_remaining", "end_isolated_pellets", "level_cleared")


def settings(cfg):
    p = copy.deepcopy(DEFAULTS)
    for k, v in (cfg.get("predictive") or {}).items():
        if isinstance(v, dict) and isinstance(p.get(k), dict):
            p[k].update(v)
        else:
            p[k] = v
    return p


def spec_hash(p):
    keys = ("states_per_set", "advice_horizon", "advice_max_states", "gameplay", "min_distinct_actions", "max_action_share", "max_sim_steps", "max_horizon")
    return hashlib.sha256(json.dumps({k: p[k] for k in keys}, sort_keys=True).encode()).hexdigest()[:16]


def same_move(a, b, raw):
    """True when two primitive actions are the same input to the engine in this state (NOOP equals the current heading while Pac-Man moves)."""
    if a == b:
        return True
    from skillforge.masking import is_stopped
    if is_stopped(raw):
        return False
    heading = DIR_TO_ACTION[int(raw["pacman"][2])]
    return {a, b} == {0, heading}


class PredictiveEvaluator(SkillEvaluator):
    def __init__(self, cfg, dev=None):
        self.p = settings(cfg)
        cfg = copy.deepcopy(cfg)
        cfg["acceptance"]["mode"] = "global"                                  # the predictive tier has its own stages (above); no counterfactual protocol runs
        g = self.p["gameplay"]
        cfg["evaluation"]["gameplay"].update(episodes=g["episodes"], max_steps=g["max_steps"], dev_seed=g["seed"], noop_max=g["noop_max"])
        cfg["evaluation"]["states_per_set"] = self.p["states_per_set"]
        super().__init__(cfg, dev=dev, heldout=[])
        self.sim = Simulator(self.p["max_sim_steps"], self.p["max_horizon"], self.ev["mask_mode"])
        self._sim_inner, self._strategic_cache = None, {}
        self.pcf_capture_native = self.ppo_single_step          # PPO-relative branch points carry native snapshots for the capability's simulator

    def close(self):
        super().close()
        if getattr(self, "_ra", None) is not None:              # the reward-aligned tail's runner (tail = reward_aligned_v2)
            self._ra[0].close()
            self._ra = None
        for name in ("sim", "_sim_inner"):
            s = getattr(self, name, None)
            if s is not None:
                s.close()
                setattr(self, name, None)

    # -- strategic protocol (predictive.protocol = "strategic"; skillforge.predictive.strategic). Off by default: the original stages are unchanged.
    @property
    def strategic(self):
        return self.p.get("protocol", "original") == strategic_mod.PROTOCOL

    @property
    def ppo_single_step(self):
        """True for both PPO-relative predictive protocols (single step, and option execution): they share the development stage and the PPO-relative
        tail; option execution differs only in how the capability acts at a branch state (evaluation.ppo_relative.execution)."""
        return self.p.get("protocol", "original") in (PPO_SINGLE_STEP, PPO_OPTION, OPTION_NAV)

    @property
    def nav(self):
        """predictive.protocol = "option_nav": navigation objectives measured with option execution in the dev stage (nav-v1), then the option tail."""
        return self.p.get("protocol", "original") == OPTION_NAV

    @property
    def option(self):
        return self.p.get("protocol", "original") in (PPO_OPTION, OPTION_NAV)

    def _vocabulary_of(self, metric):
        return "navigation" if nav_mod.is_nav_metric(metric) else "strategic" if strategic_mod.is_strategic_metric(metric) else "original"

    def _protocol_vocabulary(self):
        return "navigation" if self.nav else "strategic" if self.strategic else "original"

    def _reward_aligned_tail(self, report, skill, reqs):
        """evaluation.ppo_relative.tail = reward_aligned_v2: the development comparison with the primary PPO reference is reward-aligned-v2
        (skillforge/discovery/reward_aligned.py, thresholds unchanged), scored with the evaluation reward (the reference run's reward plus
        evaluation_reward overrides). Development evidence only (screen_only is required by the config)."""
        from skillforge.discovery import reward_aligned as RA
        p = self.ev["ppo_relative"]
        if getattr(self, "_ra", None) is None:
            spec = dict(p, horizon=RA.V2["settings"]["horizon"], pellet_accounting=RA.V2["settings"]["pellet_accounting"], stride=RA.V2["settings"]["stride"])
            runner = RA.custom_reward_runner(p["references"][0], spec, p.get("evaluation_reward") or {})
            self._ra = (runner, runner.collect_points(p["dev_seed"], RA.V2["settings"]["pool_states"], capture_native=True), {}, {})
        runner, points, pc, rc = self._ra
        rep, _ = RA.evaluate(skill, runner, points, runner.eval_mask_mode, pc, rc, RA.V2)
        report["stages"]["dev_reward_aligned"] = {k: rep[k] for k in ("version", "reliability", "branches", "games", "summary", "requirements", "evidence_level")}
        report["protocol"]["reward_aligned"] = {"version": RA.V2["version"], "spec_hash": RA.spec_hash(RA.V2), "reference": p["references"][0]["name"],
                                                "evaluation_reward": runner.evaluation_reward, "reference_trained_reward": runner.trained_reward,
                                                "dev_seed": p["dev_seed"], "pool_states": len(points)}
        reqs += [_req("dev_ra:" + r["name"], r["passed"], r["value"], "reward-aligned-v2 threshold") for r in rep["requirements"]]
        if all(r["passed"] for r in reqs):
            report["screened"] = True
        return self._finish(report, reqs, "dev_reward_aligned")

    def _ppo_single_step_tail(self, report, skill, obj, reqs):
        """dev_pcf (development pools of the pinned PPO references), then every confirmatory pool (heldout_pcf): the reactive PPO-relative
        machinery, with commits = [1] (validated in config), so the capability acts for one step as when a hybrid policy selects it."""
        if self.ev["ppo_relative"].get("tail", "ppo_relative") == "reward_aligned_v2":
            return self._reward_aligned_tail(report, skill, reqs)
        p, acc = self.ev["ppo_relative"], self.acc
        obj = self._tail_objective(obj, p, report)
        cf = self._ppo_counterfactual(skill, obj, "dev")
        report["stages"]["dev_pcf"] = cf
        reqs += ppo_mod.requirements(list(cf["references"].items()), p, acc, "dev_pcf:")
        if not all(r["passed"] for r in reqs):
            report["stages"]["heldout_pcf"] = {"skipped": "development PPO-relative requirements failed"}
            return self._finish(report, reqs, "dev_pcf")
        if p["screen_only"]:                                   # screening: confirmation (and its seeds) is a separate, deliberate step
            report["screened"] = True
            return self._finish(report, reqs, "dev_pcf")
        self._use_seeds(report, p["confirm_seeds"], report["source_sha256"], "heldout_pcf")
        pools = []
        for k in range(len(p["confirm_seeds"])):
            c = self._ppo_counterfactual(skill, obj, ("confirm", k))
            pools.append({"label": c["label"], "seed": c["seed"], "references": c["references"], "primary": c["primary"]})
            reqs += ppo_mod.requirements(list(c["references"].items()), p, acc, f"heldout_pcf:{k + 1}:")
        report["stages"]["heldout_pcf"] = {"pools": pools}
        return self._finish(report, reqs, "heldout_pcf")

    @staticmethod
    def _tail_objective(obj, p, report):
        """tail-alias-v1. The PPO-relative tail (frozen ppo_relative.py / specialist.py) looks up a progress DESCRIPTION for the objective's metric in
        selective.OBJECTIVE_PROGRESS, which has only the four one-step metrics, so a nav-v1 metric raised KeyError before any branch was played. Under
        outcome = "reward" better/worse is survival then pellets eaten for every metric (ppo_relative.progress_key), so the tail is given the same
        objective with metric "pellet_distance_gain" (progress: pellets eaten); the situation, and therefore the branch states, are unchanged
        (StateFacts.situation knows the nav-v1 situations). The alias is recorded in the report. Other outcomes keep the original objective."""
        if not nav_mod.is_nav_metric(obj["metric"]) or p.get("outcome") != "reward":
            return obj
        report.setdefault("protocol", {})["ppo_tail_metric_alias"] = {"version": "tail-alias-v1", "metric": obj["metric"], "tail_metric": "pellet_distance_gain",
                                                                     "reason": "outcome = reward: progress is pellets eaten for every metric"}
        return dict(obj, metric="pellet_distance_gain")

    def _in_situation(self, s, obj):
        if strategic_mod.is_strategic_metric(obj["metric"]):
            return strategic_mod.situation(obj["situation"], s, self.facts(s))
        if nav_mod.is_nav_metric(obj["metric"]):
            return nav_mod.situation(obj["situation"], self.facts(s))
        return self.facts(s).situation(obj["situation"])

    def _ref_branch(self, s, first, metric):
        """Candidate-independent branch: `first` then the metric's continuation (cached per state, action and metric settings)."""
        m = strategic_mod.metric_settings(metric)
        key = (id(s), int(first), m["horizon"], m["continuation"])
        if key not in self._strategic_cache:
            self._strategic_cache[key] = self.sim.branch(s.snapshot, int(first), m["horizon"], m["continuation"])
        return self._strategic_cache[key]

    def _cap_branch(self, s, skill, first, metric):
        """The capability plays while it returns a usable action (first = its action in the state itself), up to `commit` steps, then the continuation.
        Its own predictions inside the branch use a second simulator (the branch's private env is only snapshotted by them, never stepped)."""
        m = strategic_mod.metric_settings(metric)
        if self._sim_inner is None:
            self._sim_inner = Simulator(self.p["max_sim_steps"], self.p["max_horizon"], self.ev["mask_mode"])
        calls, errors = [0], [0]

        def lead(env):
            calls[0] += 1
            if calls[0] == 1:
                return int(first)
            st = build_state(env._get_obs(), int(env._obs.ticks), self.ev["mask_mode"], timers=env.timers(), sim=SimContext(self._sim_inner, live=env))
            r = skill.run(st, self.ev["step_budget"])
            if r.error_kind:
                errors[0] += 1
            return int(r.action) if r.usable else None
        out = self.sim.branch(s.snapshot, int(first), m["horizon"], m["continuation"], lead=lead, lead_steps=m["commit"])
        return out, errors[0]

    def _measure(self, skill, obj, scenarios, label, collect_examples):
        if nav_mod.is_nav_metric(obj["metric"]):
            return self._measure_nav(skill, obj, scenarios, label, collect_examples)
        if not strategic_mod.is_strategic_metric(obj["metric"]):
            return super()._measure(skill, obj, scenarios, label, collect_examples)
        return self._measure_strategic(skill, obj, scenarios, label, collect_examples)

    # -- option-navigation measurement (nav-v1, skillforge/predictive/navigation.py)
    def _legal_of(self, env):
        from skillforge.masking import action_mask
        mask = action_mask(env._get_obs(), self.ev["mask_mode"])
        return [a for a in range(5) if mask[a]]

    def _nav_option(self, s, skill, first, horizon, k):
        """(a): the capability executed as an option of at most k steps (option-v1 terminations), then the controller to `horizon` (traced)."""
        if self._sim_inner is None:
            self._sim_inner = Simulator(self.p["max_sim_steps"], self.p["max_horizon"], self.ev["mask_mode"])
        ex = options_mod.OptionExecution(k)
        calls, errors = [0], []

        def lead(env):
            calls[0] += 1
            if calls[0] > 1:
                ex.record(0.0)                     # the previous decided action was executed (a lost life, level clear or game end stops the rollout itself)
            if not ex.active:
                return None
            if calls[0] == 1:
                return int(first)                  # usable in the decision state (that is why the option was started)
            st = build_state(env._get_obs(), int(env._obs.ticks), self.ev["mask_mode"], timers=env.timers(), sim=SimContext(self._sim_inner, live=env))
            r = skill.run(st, self.ev["step_budget"])
            if r.error_kind:
                errors.append(f"{r.error_kind}: {r.error}")
            return ex.decide(r)
        out = self.sim.branch(s.snapshot, int(first), horizon, "controller", lead=lead, lead_steps=k, trace=True)
        reason = ("life_lost" if out["life_lost"] else "level_clear" if out["level_cleared"] else "episode_end" if out["game_over"]
                  else ex.reason or "max_steps")
        return out, {"steps": int(out.get("lead_steps_used", 0)), "reason": reason, "errors": errors}

    def _nav_reference(self, s, horizon):
        key = ("nav_ctrl", id(s), horizon)
        if key not in self._strategic_cache:
            self._strategic_cache[key] = self.sim.branch(s.snapshot, int(s.baseline_action), horizon, "controller", trace=True)
        return self._strategic_cache[key]

    def _nav_random(self, s, tau, horizon):
        key = ("nav_rand", id(s), tau, horizon)
        if key not in self._strategic_cache:
            lead = nav_mod.random_lead(tau, s.index * 1000003 + tau * 101 + horizon, self.ev["mask_mode"], self._legal_of)
            self._strategic_cache[key] = self.sim.branch(s.snapshot, int(s.baseline_action), horizon, "controller", lead=lead, lead_steps=tau, trace=True)
        return self._strategic_cache[key]

    def _measure_nav(self, skill, obj, scenarios, label, collect_examples):
        """The base _measure's counts and keys; the objective is measured on option-executed futures (navigation.py module docstring). The full evaluation
        (collect_examples) measures every configured duration on up to MAX_MEASURED_STATES states; the cheap screen only the gate duration on SCREEN_STATES."""
        from skillforge.discovery.evaluator import _count_errors, behaviour_fingerprint
        metric = obj["metric"]
        H = nav_mod.metric_settings(metric)["horizon"]
        pp = self.ev["ppo_relative"]
        gate = int(pp["gate_commit"])
        durations = sorted(set(int(c) for c in pp["commits"])) if collect_examples else [gate]
        limit = nav_mod.MAX_MEASURED_STATES if collect_examples else nav_mod.SCREEN_STATES
        n = len(scenarios)
        errors, masked, applicable, steps, outputs = [], 0, 0, [], []
        in_sit = in_sit_usable = measured = 0
        hist, examples = [0] * 5, []
        per_k = {k: {"vs_random": [], "vs_controller": [], "life_capability": 0, "life_controller": 0, "life_random": 0, "option_steps": [], "terminations": {}}
                 for k in durations}
        lead_errors = []
        for s in scenarios:
            st = self._state(s)
            r = skill.run(st, self.ev["step_budget"])
            outputs.append((r.action, r.error_kind))
            steps.append(r.steps)
            if r.error_kind:
                errors.append({"state": s.index, "error": f"{r.error_kind}: {r.error}"})
            applicable += r.applicable
            masked += bool(r.applicable and r.masked)
            if not self._in_situation(s, obj):
                continue
            in_sit += 1
            if not r.usable:
                continue
            in_sit_usable += 1
            hist[r.action] += 1
            if measured >= limit:
                continue
            measured += 1
            ref = self._nav_reference(s, H)
            for k in durations:
                cap, info = self._nav_option(s, skill, r.action, H, k)
                lead_errors += [{"state": s.index, "error": e + f" (during the option, {k}-step duration)"} for e in info["errors"][:1]]
                rnd = self._nav_random(s, max(info["steps"], 1), H)
                c = per_k[k]
                c["vs_random"].append(nav_mod.value(metric, cap, rnd))
                c["vs_controller"].append(nav_mod.value(metric, cap, ref))
                c["life_capability"] += bool(cap["life_lost"])
                c["life_controller"] += bool(ref["life_lost"])
                c["life_random"] += bool(rnd["life_lost"])
                c["option_steps"].append(info["steps"])
                c["terminations"][info["reason"]] = c["terminations"].get(info["reason"], 0) + 1
                if collect_examples and k == gate and c["vs_random"][-1] < 0 and len(examples) < 20:
                    examples.append({"state": s.index, "situation": self.facts(s).describe(), "action": r.action, "effect": c["vs_random"][-1],
                                     "option": info, "capability_future": {x: cap[x] for x in ("life_lost", "pellets_eaten", "first_pellet_step", "steps")},
                                     "random_future": {x: rnd[x] for x in ("life_lost", "pellets_eaten", "first_pellet_step", "steps")}})
        mean = lambda xs: (sum(xs) / len(xs)) if xs else None
        table = {}
        for k, c in per_k.items():
            m = len(c["vs_random"])
            dec = [v for v in c["vs_random"] if v != 0]
            table[str(k)] = {"measured": m, "mean_vs_random": mean(c["vs_random"]), "mean_vs_controller": mean(c["vs_controller"]),
                             "decisive_states": len(dec), "success_fraction": (sum(v > 0 for v in dec) / len(dec)) if dec else None,
                             "life_loss_rate": {"capability": c["life_capability"] / m if m else None, "controller": c["life_controller"] / m if m else None,
                                                "random": c["life_random"] / m if m else None},
                             "mean_option_steps": mean(c["option_steps"]), "terminations": c["terminations"]}
        g = table[str(gate)]
        all_errors = errors + lead_errors
        det = self.ev["determinism_states"]
        probe = scenarios[:det]
        rerun = [(lambda r: (r.action, r.error_kind))(skill.run(self._state(s), self.ev["step_budget"])) for s in reversed(probe)][::-1]
        mismatches = sum(a != b for a, b in zip(outputs[:det], rerun))
        examples.sort(key=lambda e: e["effect"])
        return {
            "label": label, "states": n, "errors": len(all_errors), "error_examples": all_errors[:5], "error_counts": _count_errors(all_errors),
            "decision_errors": len(errors), "option_errors": len(lead_errors),
            "applicable": applicable, "masked_actions": masked, "mean_steps": mean(steps), "max_steps": max(steps) if steps else 0,
            "situation_states": in_sit, "usable_in_situation": in_sit_usable,
            "coverage": (in_sit_usable / in_sit) if in_sit else None, "measured_states": g["measured"],
            "mean_effect": g["mean_vs_random"], "mean_effect_random_legal": 0.0, "mean_effect_baseline": g["mean_vs_controller"],
            "success_fraction": g["success_fraction"], "decisive_states": g["decisive_states"],
            "navigation": {"gate_duration": gate, "durations": table, "horizon": H, "metric": metric, "version": nav_mod.NAV_VERSION,
                           "reference": "matched-duration random option (the effect); controller (safety, and the reported gap)"},
            "determinism_checked": len(probe), "determinism_mismatches": mismatches, "examples": examples[:5],
            "outputs": outputs, "fingerprint": behaviour_fingerprint(outputs), "action_hist": hist,
        }

    def _measure_strategic(self, skill, obj, scenarios, label, collect_examples):
        """The base _measure's counts and keys, with the metric measured on simulated futures (module docstring of skillforge.predictive.strategic)."""
        metric = obj["metric"]
        n = len(scenarios)
        errors, masked, applicable, steps, outputs = [], 0, 0, [], []
        in_sit = in_sit_usable = 0
        hist = [0] * 5
        eff_skill, eff_rand, eff_base, examples, lead_errors, lead_steps = [], [], [], [], 0, []
        for s in scenarios:
            st = self._state(s)
            r = skill.run(st, self.ev["step_budget"])
            outputs.append((r.action, r.error_kind))
            steps.append(r.steps)
            if r.error_kind:
                errors.append({"state": s.index, "error": f"{r.error_kind}: {r.error}"})
            applicable += r.applicable
            masked += bool(r.applicable and r.masked)
            if not self._in_situation(s, obj):
                continue
            in_sit += 1
            if not r.usable:
                continue
            in_sit_usable += 1
            hist[r.action] += 1
            if len(eff_skill) >= strategic_mod.MAX_MEASURED_STATES:
                continue
            ref = self._ref_branch(s, s.baseline_action, metric)
            cap, lerr = self._cap_branch(s, skill, r.action, metric)
            lead_errors += lerr
            lead_steps.append(cap.get("lead_steps_used", 0))
            e = strategic_mod.value(metric, cap, ref)
            if e is None:
                continue
            eff_skill.append(e)
            legal = st.get("legal_actions")
            rand = [strategic_mod.value(metric, self._ref_branch(s, a, metric), ref) for a in legal]
            rand = [x for x in rand if x is not None]
            eff_rand.append(sum(rand) / len(rand) if rand else 0.0)
            eff_base.append(0.0)
            if collect_examples and e < 0:
                examples.append({"state": s.index, "situation": self.facts(s).describe(), "action": r.action, "effect": e,
                                 "capability_future": {k: cap[k] for k in ("life_lost", "pellets_eaten", "ghosts_eaten", "end_safe_tiles", "lead_steps_used")},
                                 "controller_future": {k: ref[k] for k in ("life_lost", "pellets_eaten", "ghosts_eaten", "end_safe_tiles")}})
        det = self.ev["determinism_states"]
        probe = scenarios[:det]
        rerun = [(lambda r: (r.action, r.error_kind))(skill.run(self._state(s), self.ev["step_budget"])) for s in reversed(probe)][::-1]
        mismatches = sum(a != b for a, b in zip(outputs[:det], rerun))
        examples.sort(key=lambda e: e["effect"])
        decisive = [e for e in eff_skill if e != 0]
        mean = lambda xs: (sum(xs) / len(xs)) if xs else None
        from skillforge.discovery.evaluator import _count_errors, behaviour_fingerprint
        return {
            "label": label, "states": n, "errors": len(errors), "error_examples": errors[:5], "error_counts": _count_errors(errors),
            "applicable": applicable, "masked_actions": masked, "mean_steps": mean(steps), "max_steps": max(steps) if steps else 0,
            "situation_states": in_sit, "usable_in_situation": in_sit_usable,
            "coverage": (in_sit_usable / in_sit) if in_sit else None, "measured_states": len(eff_skill),
            "mean_effect": mean(eff_skill), "mean_effect_random_legal": mean(eff_rand), "mean_effect_baseline": mean(eff_base),
            "success_fraction": (sum(e > 0 for e in decisive) / len(decisive)) if decisive else None,
            "decisive_states": len(decisive), "better_states": sum(e > 0 for e in decisive), "worse_states": sum(e < 0 for e in decisive),
            "lead_errors": lead_errors, "mean_lead_steps": mean(lead_steps),
            "measurement": dict(strategic_mod.metric_settings(metric), metric=metric, max_measured_states=strategic_mod.MAX_MEASURED_STATES,
                                success_fraction_over="decisive states"),
            "determinism_checked": len(probe), "determinism_mismatches": mismatches, "examples": examples[:5],
            "outputs": outputs, "fingerprint": behaviour_fingerprint(outputs), "action_hist": hist,
        }

    def _behaviour_requirements(self, m, obj, label):
        reqs = super()._behaviour_requirements(m, obj, label)
        if nav_mod.is_nav_metric(obj["metric"]):
            return self._nav_requirements(reqs, m, obj, label)
        if not strategic_mod.is_strategic_metric(obj["metric"]):
            return reqs
        floors = strategic_mod.metric_settings(obj["metric"])
        margin = None if m["mean_effect"] is None else m["mean_effect"] - m["mean_effect_random_legal"]
        p = f"{label}:"
        out = []
        for r in reqs:
            if r["name"] == p + "margin_over_random":          # the metric's own units: its own margin floor
                r = _req(p + "margin_over_random", margin is not None and margin >= floors["margin_floor"], margin, floors["margin_floor"],
                         f"improvement over a random legal first action (then the same continuation), in {obj['metric']} units", ">=")
            elif r["name"] == p + "success_fraction":
                r = _req(p + "success_fraction", m["success_fraction"] is not None and m["success_fraction"] >= self.acc["min_success_fraction"],
                         m["success_fraction"], self.acc["min_success_fraction"],
                         "of the states where the capability's simulated future differs from the controller's, the share where it is better", ">=")
            out.append(r)
        need = strategic_mod.MIN_DECISIVE_STATES
        out.append(_req(p + "decisive_evidence", m["decisive_states"] >= need, m["decisive_states"], need,
                        "states where the two simulated futures differ (identical futures carry no evidence either way)", ">="))
        return out

    def _nav_requirements(self, reqs, m, obj, label):
        """Reliability, legality, determinism, cost, evidence and coverage as for every capability; the objective, success and safety on option-executed
        futures at the gate duration (navigation.py). No one-step proxy metric is asked for."""
        p = f"{label}:"
        keep = {p + k for k in ("execution_reliable", "legal_actions", "deterministic", "bounded_cost", "sufficient_evidence", "coverage")}
        out = [r for r in reqs if r["name"] in keep]
        nv = m.get("navigation") or {}
        g = (nv.get("durations") or {}).get(str(nv.get("gate_duration"))) or {}
        life = g.get("life_loss_rate") or {}
        k = nv.get("gate_duration")
        out.append(_req(p + "objective_vs_random", m["mean_effect"] is not None and m["mean_effect"] >= obj["min_effect"], m["mean_effect"], obj["min_effect"],
                        f"mean {obj['metric']} of the capability executed as an option (at most {k} steps) over a random option of the same duration", ">="))
        out.append(_req(p + "success_fraction", m["success_fraction"] is not None and m["success_fraction"] >= self.acc["min_success_fraction"],
                        m["success_fraction"], self.acc["min_success_fraction"], "of the states where the two futures differ, the share where the capability's is better", ">="))
        out.append(_req(p + "decisive_evidence", (m.get("decisive_states") or 0) >= nav_mod.MIN_DECISIVE_STATES, m.get("decisive_states"), nav_mod.MIN_DECISIVE_STATES,
                        "states where the capability's future and the random option's differ", ">="))
        gap = None if life.get("capability") is None else life["capability"] - life["controller"]
        out.append(_req(p + "option_safety", gap is not None and gap <= nav_mod.SAFETY_SLACK, None if gap is None else round(gap, 4), nav_mod.SAFETY_SLACK,
                        "life-loss rate of the capability's futures minus the controller's, at the gate duration", "<="))
        return out

    def baseline_report(self):
        if not self.strategic:
            return super().baseline_report()
        return self._strategic_baseline()

    def _strategic_baseline(self):
        """What the controller's own futures look like per strategic situation (the reference every capability is compared with)."""
        rows, scen = [], self.dev()
        for sit in strategic_mod.STRATEGIC_SITUATIONS:
            states = [s for s in scen if strategic_mod.situation(sit, s, self.facts(s))]
            row = {"situation": sit, "states": len(states)}
            sample = states[:strategic_mod.BASELINE_STATES]
            for metric, sits in strategic_mod.STRATEGIC_COMPATIBLE.items():
                if sit not in sits or not sample:
                    continue
                m = strategic_mod.metric_settings(metric)
                outs = [self._ref_branch(s, s.baseline_action, metric) for s in sample]
                tag = f"controller_{m['horizon']}_steps_{m['continuation']}"
                if metric in ("survival_gain", "safe_pellet_gain"):
                    row[f"{tag}_life_lost_share"] = round(sum(bool(o["life_lost"]) for o in outs) / len(outs), 3)
                    row[f"{tag}_pellets_mean"] = round(sum(o["pellets_eaten"] for o in outs) / len(outs), 2)
                elif metric == "ghost_eat_gain":
                    row[f"{tag}_ghosts_eaten_mean"] = round(sum(o["ghosts_eaten"] for o in outs) / len(outs), 3)
                elif metric == "escape_room_gain":
                    row[f"{tag}_escape_room_mean"] = round(sum(o["end_safe_tiles"] for o in outs) / len(outs), 2)
                elif metric == "stranded_pellet_reduction":
                    vals = [o["end_isolated_pellets"] for o in outs if o["end_isolated_pellets"] >= 0]
                    row[f"{tag}_stranded_pellets_mean"] = round(sum(vals) / len(vals), 2) if vals else None
            rows.append(row)
        return {"scenario_states": len(scen), "protocol": "strategic", "per_situation": rows,
                "note": f"controller futures measured on up to {strategic_mod.BASELINE_STATES} development states per situation"}

    # -- states with a simulator
    def dev(self):
        if self._dev is None:
            self._dev = collect_scenarios(self.ev["dev_seed"], self.ev["states_per_set"], self.ev["stride"], self.ev["noop_max"], with_snapshots=True)
        return self._dev

    def _state(self, scenario):
        sim = SimContext(self.sim, snapshot=scenario.snapshot) if scenario.snapshot is not None else None
        return build_state(scenario.raw, scenario.ticks, self.ev["mask_mode"], timers=scenario.timers, sim=sim)

    def _live_state(self, env, raw):
        return build_state(raw, env._obs.ticks, self.ev["mask_mode"], timers=env.timers(), sim=SimContext(self.sim, live=env))

    # -- protocol
    def _protocol(self, source_sha256=None):
        out = {"mode": "predictive_dev", "evaluator_version": EVALUATOR_VERSION, "predictive_evaluator_version": PREDICTIVE_EVALUATOR_VERSION,
               "spec": {k: self.p[k] for k in ("states_per_set", "advice_horizon", "gameplay", "min_distinct_actions", "max_action_share")},
               "protocol_hash": spec_hash(self.p), "config_hash": config_hash(self.cfg), "evidence_level": "development",
               "seeds": {"scenarios": self.ev["dev_seed"], "gameplay": self.p["gameplay"]["seed"]},
               "note": "development pools only; no held-out pool and no confirmatory seed is used"}
        if self.strategic:                       # only strategic reports carry these keys and a different hash; original reports are unchanged
            sp = strategic_mod.spec()
            out["strategic"] = sp
            out["protocol_hash"] = hashlib.sha256(json.dumps({"original": spec_hash(self.p), "strategic": sp}, sort_keys=True).encode()).hexdigest()[:16]
            out["note"] += "; strategic metrics are measured on simulated futures (skillforge/predictive/strategic.py)"
        if self.ppo_single_step:                 # only single-step PPO-relative reports carry these keys (a separate protocol and hash)
            p = self.ev["ppo_relative"]
            # as protocol_hash: the seeds are recorded, not hashed; `execution` only when it is not the original window, so single-step hashes are unchanged
            decides = {k: v for k, v in p.items() if k not in ("screen_only", "confirm_seeds") and not (k == "execution" and v == "commit")}
            fresh, inspected_hits, prior_other, reused_hits = self._seed_freshness(p["confirm_seeds"], source_sha256=source_sha256)
            option = self.option
            if p["screen_only"]:
                ev_level = "development (screening; confirmatory pools not run)"
            elif fresh:
                ev_level = "confirmatory"
            elif inspected_hits:
                ev_level = "exploratory (a confirmatory seed was inspected before)"
            else:
                s0 = reused_hits[0]
                ev_level = f"exploratory (confirmatory seed {s0} was already used by {prior_other[str(s0)]} other candidate(s))"
            out.update(mode=OPTION_NAV_MODE if self.nav else PPO_OPTION_MODE if option else PPO_MODE, ppo_relative_protocol=ppo_mod.version(p), outcome=p["outcome"],
                       commits=list(p["commits"]),
                       confirm_seeds=list(p["confirm_seeds"]), confirm_seeds_fresh=fresh, inspected_seeds=list(self.ev["inspected_seeds"]),
                       seed_ledger=self.ev.get("seed_ledger") or None, seed_prior_candidates=prior_other,
                       references=self.references(),
                       execution=(f"option ({options_mod.VERSION}): the capability keeps control from the branch state while it returns a usable action, for at most "
                                  f"{list(p['commits'])} steps (gate {p['gate_commit']}); its first unusable result, a lost life or a level clear ends it; then the PPO "
                                  "policy plays on. The random reference acts for the same number of steps." if option else
                                  "single step: the capability's action at the branch state, then the PPO policy (as a hybrid selection)"),
                       evidence_level=ev_level,
                       protocol_hash=hashlib.sha256(json.dumps({"original": spec_hash(self.p), ("ppo_option" if option else "ppo_single_step"): decides,
                                                                "acceptance": self.acc["ppo_relative"], **({"navigation": nav_mod.spec()} if self.nav else {})},
                                                               sort_keys=True, default=str).encode()).hexdigest()[:16],
                       note="development behaviour states, then PPO-relative counterfactual pools of games a frozen PPO policy plays (development, then confirmatory)")
            if self.nav:                         # only option-navigation reports carry these keys (their own protocol and hash)
                out["navigation"] = nav_mod.spec()
                out["note"] = ("development states: the objective measured on option-executed futures (navigation.py, nav-v1); then PPO-relative counterfactual "
                               "pools of games frozen PPO policies play, with the same option execution (development, then confirmatory)")
                out["claims"] = {"this_evaluation": "forced_execution", "definitions": CLAIMS}
        return out

    def _advice(self, skill, obj):
        """Diagnostic: capability's first action vs the controller's, branched from the same snapshot, controller afterwards."""
        H, rows = self.p["advice_horizon"], {"benefit": 0, "harm": 0, "neutral": 0, "same_as_controller": 0}
        dl, dp, n = 0, 0, 0
        extra = {k: 0.0 for k in _DELAYED}
        for s in self.dev():
            if n >= self.p["advice_max_states"]:
                break
            if not self._in_situation(s, obj):
                continue
            r = skill.run(self._state(s), self.ev["step_budget"])
            if not r.usable:
                continue
            if same_move(r.action, s.baseline_action, s.raw):
                rows["same_as_controller"] += 1
                continue
            a = self.sim.branch(s.snapshot, r.action, H)
            b = self.sim.branch(s.snapshot, s.baseline_action, H)
            n += 1
            key = lambda o: (not o["life_lost"], o["pellets_eaten"])
            ka, kb = key(a), key(b)
            if ka[0] != kb[0] or abs(ka[1] - kb[1]) >= 3:
                rows["benefit" if ka > kb else "harm"] += 1
            else:
                rows["neutral"] += 1
            dl += int(a["life_lost"]) - int(b["life_lost"])
            dp += a["pellets_eaten"] - b["pellets_eaten"]
            for k in _DELAYED:
                extra[k] += float(a.get(k) or 0) - float(b.get(k) or 0)
        # delayed-outcome deltas (capability minus controller, same horizon); diagnostic only, never used for acceptance
        rows["delayed_deltas"] = {k: (round(v / n, 3) if n else None) for k, v in extra.items()}
        rows.update(branched=n, horizon=H, continuation="controller", life_lost_delta=round(dl / n, 3) if n else None,
                    pellets_delta=round(dp / n, 3) if n else None, note="diagnostic only; the capability's planner also simulates the controller, "
                                                                        "so this is not independent evidence")
        return rows

    def _evaluate(self, source, objective, version, candidate_id):
        obj = objective if isinstance(objective, dict) else objective.to_dict()
        report = {"evaluator_version": EVALUATOR_VERSION, "candidate_id": candidate_id, "version": version,
                  "source_sha256": source_hash(source) if isinstance(source, str) else None, "objective": obj,
                  "config": {"config_hash": config_hash(self.cfg), "predictive": self.p, "acceptance": self.acc},
                  "scenarios": {"dev_seed": self.ev["dev_seed"], "states_per_set": self.ev["states_per_set"], "stride": self.ev["stride"], "mask_mode": self.ev["mask_mode"]},
                  "stages": {}, "diagnostics": {}, "requirements": [], "failed_requirements": [], "failure_examples": [], "status": "rejected",
                  "accepted": False, "feedback": "", "protocol": self._protocol(source_sha256=source_hash(source) if isinstance(source, str) else None), "tier": "predictive"}
        try:
            skill = compile_skill(source)
        except SkillValidationError as e:
            report["stages"]["structural"] = {"passed": False, "issues": e.issues}
            return self._finish(report, [_req("structural_validation", False, e.issues[:5], "no issues")], "structural")
        if getattr(skill, "kind", "") != "predictive" and not self.nav:          # option navigation also judges reactive skills (no simulator needed to act)
            report["stages"]["structural"] = {"passed": False, "issues": ["not a predictive capability"]}
            return self._finish(report, [_req("structural_validation", False, "not predictive", 'CAPABILITY_KIND = "predictive"')], "structural")
        if self._vocabulary_of(obj["metric"]) != self._protocol_vocabulary():
            report["stages"]["structural"] = {"passed": False, "issues": ["objective vocabulary does not match predictive.protocol"]}
            return self._finish(report, [_req("protocol_vocabulary", False, obj["metric"], f"a metric of the {self.p.get('protocol', 'original')} protocol")],
                                "structural")
        reqs = [_req("structural_validation", True, 0, "no issues")]
        report["stages"]["structural"] = {"passed": True, "simulation": getattr(skill, "settings", None)}
        from skillforge.predictive import ties
        if isinstance(source, str) and ties.uses_abstain(source):             # additive: only tie-abstain sources carry the key (feedback wording)
            policy = ties.policy_of(source)                                    # v1 reports are unchanged: {"tie_policy": "abstain", "version": "tie-abstain-v1"}
            report["skeleton"] = {"tie_policy": policy, "version": ties.VERSIONS[policy]}
        dev = self._measure(skill, obj, self.dev(), "dev", collect_examples=True)
        dev.pop("outputs")
        report["stages"]["dev"] = dev
        report["behaviour_fingerprint"] = dev["fingerprint"]
        report["failure_examples"] = dev["examples"]
        report["evidence"] = {"dev": self._evidence(dev)}
        reqs += self._behaviour_requirements(dev, obj, "dev")
        hist = dev["action_hist"]
        used = sum(hist)
        share = max(hist) / used if used else 1.0
        reqs.append(_req("dev:non_degenerate", sum(1 for h in hist if h) >= self.p["min_distinct_actions"] and share <= self.p["max_action_share"],
                         {"distinct_actions": sum(1 for h in hist if h), "largest_share": round(share, 3)},
                         {"distinct_actions": self.p["min_distinct_actions"], "largest_share": self.p["max_action_share"]},
                         "a capability that (nearly) always returns one action is a primitive behind a gate"))
        report["diagnostics"]["dev_advice"] = self._advice(skill, obj)
        if not all(r["passed"] for r in reqs):
            return self._finish(report, reqs, "dev")
        if self.ppo_single_step:
            return self._ppo_single_step_tail(report, skill, obj, reqs)
        game = self._gameplay(skill, "dev_game", self.p["gameplay"]["seed"])
        reqs += game.pop("requirements")
        game.pop("original_passed")
        report["stages"]["dev_gameplay"] = game
        report["simulator"] = dict(self.sim.stats)
        return self._finish(report, reqs, "dev_gameplay")

    def _finish(self, report, reqs, last_stage):
        report["requirements"] = reqs
        report["failed_requirements"] = [r["name"] for r in reqs if not r["passed"]]
        report["last_stage"] = last_stage
        final = "heldout_pcf" if self.ppo_single_step else "dev_gameplay"
        report["accepted"] = not report["failed_requirements"] and last_stage == final
        if self.nav:                       # nav-v1 is a development-screening vocabulary: it never accepts, whatever the configuration says
            report["accepted"] = False
            report["screened"] = bool(report.get("screened"))
        report["status"] = "accepted" if report["accepted"] else ("screened" if report.get("screened") and not report["failed_requirements"] else "rejected")
        if report["accepted"] and self.ppo_single_step:
            how = "option-execution" if self.option else "single-step"
            report["profile"] = {"kind": "predictive_ppo_relative", "basis": f"{how} PPO-relative counterfactual ({report['protocol']['evidence_level']})"}
        else:
            report["profile"] = {"kind": "predictive_development", "basis": "predictive tier, development evidence only"} if report["accepted"] else None
        report["feedback"] = feedback(report)
        return report


def feedback(report):
    """Development numbers for the programmer and critic (everything here is development evidence)."""
    f = lambda v: "n/a" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))
    mode = (report.get("protocol") or {}).get("mode")
    ppo = mode in (PPO_MODE, PPO_OPTION_MODE, OPTION_NAV_MODE)
    verdict = ("ACCEPTED into the predictive tier (" + str(report["protocol"].get("evidence_level")) + ")." if ppo else
               "ACCEPTED into the predictive tier (development evidence).") if report["accepted"] else \
              ("Screened: every development stage passed; confirmatory pools are a separate step." if report.get("status") == "screened" else "Rejected.")
    lines = [f"Stage reached: {report['last_stage']}. " + verdict]
    for r in report["requirements"]:
        if r["name"].startswith("heldout"):                  # confirmatory pools: pass/fail only, never the numbers (they must not be fitted)
            lines.append(f"- {'PASS' if r['passed'] else 'FAIL'} {r['name']}")
            continue
        lines.append(f"- {'PASS' if r['passed'] else 'FAIL'} {r['name']}: value {r['value']} (threshold {r['op'] or ''} {r['threshold']}) {r['detail']}".rstrip())
    if ppo and mode == PPO_MODE:
        lines.append("How the capability is judged here: at branch states of games a frozen PPO policy plays, its action is used for ONE step (as when a hybrid "
                     "policy selects it), then the PPO policy plays on; this is compared with the PPO policy alone from the same state. In a hybrid agent the "
                     "policy decides whether to select the capability at all.")
    elif ppo:
        commits = (report.get("protocol") or {}).get("commits")
        lines.append(f"How the capability is judged here: it is executed as an OPTION, as a hybrid policy executes a selected capability: it keeps control while it "
                     f"returns a usable action, for at most {commits} steps; returning None, a masked action, a lost life or a cleared level ends it. At branch "
                     "states of games a frozen PPO policy plays this is compared with the PPO policy alone from the same state. In a hybrid agent the policy "
                     "decides whether to select the capability at all.")
    nav = ((report.get("stages") or {}).get("dev") or {}).get("navigation")
    if nav:
        for k, row in nav["durations"].items():
            life = row["life_loss_rate"]
            lines.append(f"Option-executed {nav['metric']} (horizon {nav['horizon']}, at most {k} steps; mean option length {f(row['mean_option_steps'])}, "
                         f"endings {row['terminations']}): mean {f(row['mean_vs_random'])} over a random option of the same length, {f(row['mean_vs_controller'])} "
                         f"against the controller; decisive states {row['decisive_states']}, better in {f(row['success_fraction'])} of them; life-loss rate "
                         f"{f(life['capability'])} (controller {f(life['controller'])}, random {f(life['random'])}).")
    failed = set(report.get("failed_requirements") or [])
    if "dev:non_degenerate" in failed and (report.get("skeleton") or {}).get("tie_policy") in ("abstain", "abstain_v2"):
        # discovery.tie_policy = abstain (skillforge/predictive/ties.py): ties already abstain, so the one action is a unique best score almost everywhere
        lines.append("Degenerate behaviour: one action was returned in almost every state. Ties already make this capability return None (tie policy: "
                     "abstain), so score() gives that one action the single highest value in almost every state where it applies. Make score() "
                     "distinguish the actions' futures, or return None where no action is better.")
    elif "dev:non_degenerate" in failed:
        lines.append("Degenerate behaviour: one action was returned in almost every state. In a predictive capability the legal action with the highest score is "
                     "played and TIES go to the lowest action id, so NOOP (0, which keeps the current heading while Pac-Man moves) wins whenever score() gives "
                     "the same value to several actions. Make score() distinguish the actions' futures, or return None where no action is better.")
    st = report["stages"].get("structural") or {}
    if st.get("issues"):
        lines.append("Structural issues: " + "; ".join(str(i) for i in st["issues"][:5]))
    dev = report["stages"].get("dev") or {}
    if dev:
        lines.append(f"Development states {dev['states']}, in situation {dev['situation_states']}, the capability acted in {dev['usable_in_situation']}; "
                     f"mean interpreter steps {f(dev['mean_steps'])}; errors {dev['errors']}" +
                     (f" (first: {dev['error_counts'][0]['error']})" if dev.get("error_counts") else ""))
    if dev.get("measurement"):
        ms = dev["measurement"]
        lines.append(f"Strategic measurement of {ms['metric']}: capability plays up to {ms['commit']} steps (mean {f(dev.get('mean_lead_steps'))} used), then "
                     f"'{ms['continuation']}' to {ms['horizon']} steps, vs the controller's own move then the same continuation. Measured states "
                     f"{dev['measured_states']}: better {dev.get('better_states')}, worse {dev.get('worse_states')}, identical futures "
                     f"{dev['measured_states'] - dev.get('decisive_states', 0)}; mean {f(dev['mean_effect'])} vs random first action {f(dev['mean_effect_random_legal'])}.")
    adv = (report.get("diagnostics") or {}).get("dev_advice")
    if adv:
        lines.append(f"Advice diagnostic ({adv['horizon']} steps, controller afterwards) on {adv['branched']} states where it differs from the controller: "
                     f"benefit {adv['benefit']}, harm {adv['harm']}, neutral {adv['neutral']}; mean life-lost change {f(adv['life_lost_delta'])}, "
                     f"pellet change {f(adv['pellets_delta'])}; same action as the controller in {adv['same_as_controller']} states.")
    g = report["stages"].get("dev_gameplay") or {}
    if g:
        b, c = g["baseline"], g["with_skill"]
        lines.append(f"Gameplay ({len(g['per_episode']['with_skill'])} matched episodes): steps {c['steps_mean']:.0f} vs controller {b['steps_mean']:.0f}, "
                     f"score {c['score_mean']:.0f} vs {b['score_mean']:.0f}, pellets {c['pellets_mean']:.0f} vs {b['pellets_mean']:.0f}, "
                     f"capability acted on {f(c.get('skill_usage'))} of steps.")
    for e in report.get("failure_examples", [])[:3]:
        lines.append(f"Example (state {e['state']}): {e['situation']}; action {e['action']}, metric effect {e['effect']}"
                     + (f"; capability future {e['capability_future']}, controller future {e['controller_future']}" if "controller_future" in e else
                        f"; capability future {e['capability_future']}, random-option future {e['random_future']}" if "random_future" in e else ""))
    return "\n".join(lines)
