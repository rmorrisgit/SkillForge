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
only skillforge.predictive.library.PredictiveLibrary takes such a report (skills.library.Library.register refuses it)."""
import copy
import hashlib
import json

from skillforge.discovery.config import config_hash
from skillforge.discovery.evaluator import EVALUATOR_VERSION, SkillEvaluator, _req
from skillforge.discovery.scenarios import collect_scenarios
from skillforge.predictive.simulator import SimContext, Simulator
from skillforge.skills.api import DIR_TO_ACTION, build_state
from skillforge.skills.lang import SkillValidationError
from skillforge.skills.runtime import compile_skill, source_hash

PREDICTIVE_EVALUATOR_VERSION = "p1"
DEFAULTS = {"max_sim_steps": 1200, "max_horizon": 60, "states_per_set": 300, "advice_horizon": 60, "advice_max_states": 120,
            "gameplay": {"episodes": 8, "max_steps": 3000, "seed": 303, "noop_max": 30},
            "min_distinct_actions": 2, "max_action_share": 0.9, "library": "runs/predictive_library"}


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

    def close(self):
        super().close()
        if self.sim is not None:
            self.sim.close()
            self.sim = None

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
    def _protocol(self):
        return {"mode": "predictive_dev", "evaluator_version": EVALUATOR_VERSION, "predictive_evaluator_version": PREDICTIVE_EVALUATOR_VERSION,
                "spec": {k: self.p[k] for k in ("states_per_set", "advice_horizon", "gameplay", "min_distinct_actions", "max_action_share")},
                "protocol_hash": spec_hash(self.p), "config_hash": config_hash(self.cfg), "evidence_level": "development",
                "seeds": {"scenarios": self.ev["dev_seed"], "gameplay": self.p["gameplay"]["seed"]},
                "note": "development pools only; no held-out pool and no confirmatory seed is used"}

    def _advice(self, skill, obj):
        """Diagnostic: capability's first action vs the controller's, branched from the same snapshot, controller afterwards."""
        H, rows = self.p["advice_horizon"], {"benefit": 0, "harm": 0, "neutral": 0, "same_as_controller": 0}
        dl, dp, n = 0, 0, 0
        for s in self.dev():
            if n >= self.p["advice_max_states"]:
                break
            if not self.facts(s).situation(obj["situation"]):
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
                  "accepted": False, "feedback": "", "protocol": self._protocol(), "tier": "predictive"}
        try:
            skill = compile_skill(source)
        except SkillValidationError as e:
            report["stages"]["structural"] = {"passed": False, "issues": e.issues}
            return self._finish(report, [_req("structural_validation", False, e.issues[:5], "no issues")], "structural")
        if getattr(skill, "kind", "") != "predictive":
            report["stages"]["structural"] = {"passed": False, "issues": ["not a predictive capability"]}
            return self._finish(report, [_req("structural_validation", False, "not predictive", 'CAPABILITY_KIND = "predictive"')], "structural")
        reqs = [_req("structural_validation", True, 0, "no issues")]
        report["stages"]["structural"] = {"passed": True, "simulation": skill.settings}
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
        report["accepted"] = not report["failed_requirements"] and last_stage == "dev_gameplay"
        report["status"] = "accepted" if report["accepted"] else "rejected"
        report["profile"] = {"kind": "predictive_development", "basis": "predictive tier, development evidence only"} if report["accepted"] else None
        report["feedback"] = feedback(report)
        return report


def feedback(report):
    """Development numbers for the programmer and critic (everything here is development evidence)."""
    f = lambda v: "n/a" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))
    lines = [f"Stage reached: {report['last_stage']}. " + ("ACCEPTED into the predictive tier (development evidence)." if report["accepted"] else "Rejected.")]
    for r in report["requirements"]:
        lines.append(f"- {'PASS' if r['passed'] else 'FAIL'} {r['name']}: value {r['value']} (threshold {r['op'] or ''} {r['threshold']}) {r['detail']}".rstrip())
    st = report["stages"].get("structural") or {}
    if st.get("issues"):
        lines.append("Structural issues: " + "; ".join(str(i) for i in st["issues"][:5]))
    dev = report["stages"].get("dev") or {}
    if dev:
        lines.append(f"Development states {dev['states']}, in situation {dev['situation_states']}, the capability acted in {dev['usable_in_situation']}; "
                     f"mean interpreter steps {f(dev['mean_steps'])}; errors {dev['errors']}" +
                     (f" (first: {dev['error_counts'][0]['error']})" if dev.get("error_counts") else ""))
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
        lines.append(f"Example (state {e['state']}): {e['situation']}; action {e['action']}, metric effect {e['effect']}")
    return "\n".join(lines)
