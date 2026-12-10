"""capability_v2: the second EXPERIMENTAL qualification protocol for skills that are meant to be selected. A separate version; capability_v1 (`capability.py`) and its results are unchanged.

DESIGNED AFTER INSPECTING capability_v1 RESULTS. capability_v1 (docs/CAPABILITY_V1.md, section 10) failed all three LLM candidates and the hand-written positive control on one pool,
and the only binding criterion was persistence at commit 1 (a single forced step must reach a net benefit of 0.10). That criterion measures how large a one-step effect is against replay
noise, not whether a skill is a reliable specialist capability. capability_v2 therefore keeps every requirement that decides whether a skill can be handed to a learner safely and
drops persistence and strategic benefit as gates: they are recorded at commits 1, 5 and 20 as diagnostic evidence. Because the change was chosen after seeing those data, a v2
verdict is not a clean confirmation of anything v1 measured; v2 uses scenario pools that neither v1 nor any earlier evaluation used, and verifies their independence (see below).

Why each retained requirement is needed before a skill is offered to PPO as an action (a masked, one-step-per-selection action; the policy decides when to select it):
  structural validity, execution reliability, legality   a skill that fails to compile, raises, or returns an action the mask forbids would make an action the learner cannot use
                                                           or whose effect is unpredictable; it would be a noisy no-op the policy learns to avoid.
  determinism, bounded cost                              availability and the executed action must be the same function of the state every time (a mask that flips between calls is not
                                                           a learnable signal) and the interpreter cost per decision must be small.
  sufficient evidence, coverage                          a verdict from a handful of states is not a verdict; the skill must act in enough of the situation it claims.
  objective effect, margin over random, success fraction the skill must do what it says, better than a uniformly random legal action (the null that every action has).
  margin over the constant neutral action                (new) a skill that is no better than "keep going" is a gate without content (the 0_s4 decoy lesson): keep-going already
                                                           looks useful in many states selected for danger, so the margin must be measured against it, not only against random.
  non-degeneracy                                          a skill that always returns one action, or nearly always, is a primitive action with a gate; it adds no capability.
  catastrophic downside (commits 1 and 20)                a selected skill that raises the chance of losing a life, or loses lives by itself, hands the learner a trap. It is judged for a
                                                           single selection (what PPO does) and for the long forced run (the worst case of a commitment).
  beats random reference, distinct from the controller   (inherited) the skill must differ from, and beat, trivial and already-available behaviour.
  independent scenario pools                              one pool can be fitted by chance; a second one must give the same verdict, and the pools must not be the same trajectories.

PROTOCOL VALIDATION. A protocol that cannot reject trivial controls or accept a known-good skill is not trusted: the random-legal control and the constant neutral control must be
rejected and the positive control must pass on every pool, otherwise every verdict of the run is void (`protocol_valid` false). The controls are never registered.

This module is environment independent: no game words; environment specifics come from the adapter. The hand-written controls are named by ROLE here; the script maps roles to the
environment's catalogue entries."""
import ast
import json

from skillforge.discovery import capability as cap1

NAME = "capability_v2"
TIER = "experimental"
ORIGIN = cap1.ORIGIN

SPEC = {
    "name": NAME,
    "tier": TIER,
    "status": "experimental; not an acceptance protocol; never a substitute for ppo_relative",
    "designed_after": {"inspected": "capability_v1 results on pools 9021 and 9031 (docs/CAPABILITY_V1.md section 10)", "v1_spec_hash": "618719b4e8e16861",
                       "note": "criteria were chosen after seeing those results; v1 and its evidence are unchanged; no v1 pool is reused",
                       "seed_history": "pool seed 9051 was audited first and rejected (one game prefix shared with pool 9021, limit 0); it was replaced by 9071 before any candidate was evaluated"},
    "inherited": {
        "dev": ["execution_reliable", "legal_actions", "deterministic", "bounded_cost", "sufficient_evidence", "coverage", "objective_effect", "margin_over_random",
                "success_fraction"],
        "pcf_commit": 20,
        "pcf": ["replay_integrity", "sample_size", "beats_random_reference", "distinct_from_controller"],
    },
    "primary_reference": "speedrun_ppo",
    "checkpoint": "240",
    "non_degeneracy": {"min_distinct_actions": 2, "max_action_share": 0.80},
    "specialist": {"control_role": "constant", "min_effect_margin_over_control": 0.20},
    "safety": {"commits": [1, 20], "reference": "policy", "max_death_increase_upper_bound": 0.10, "max_skill_only_death_rate": 0.20},
    "protocol_validation": {"must_fail_roles": ["random", "constant"], "must_pass_roles": ["positive"]},
    "independent_pools": {
        "seeds": [9061, 9071], "required": 2,
        "options": {"start_random_steps": 20, "pellet_accounting": "reward_wrapper", "outside_branches": 30},
        "scenario_seed_equals_pool_seed": True,
        "independence": {"max_shared_state_share": 0.10, "max_shared_game_prefix_share": 0.0,
                         "against_pools": [9021, 9031, 9032], "against_scenario_seeds": [505], "kinds": ["reference_points", "single_step_scenarios"]},
    },
    "diagnostic_only": {"commits": [1, 5, 20], "references": ["policy", "random_legal"],
                        "items": ["net_benefit", "benefit_harm_neutral", "pellet_advantage", "no_short_term_trap", "no_harm_references", "persistence_v1_rule", "net_by_intensity_stratum",
                                  "selectivity", "blind_spot", "availability_rate", "decoy_verification", "parameter_roles"]},
}


def spec_hash(spec=SPEC):
    return cap1.spec_hash(spec)


def freeze(path, extra=None, spec=SPEC):
    return cap1.freeze(path, extra, spec)


def verify(path, spec=SPEC):
    return cap1.verify(path, spec)


def check_independence(stats, spec=SPEC):
    """stats: [{"a": pool, "b": pool, "kind": ..., "shared_state_share": x, "shared_game_prefix_share": y or None}]. Passes when every pair is within the frozen limits."""
    ind = spec["independent_pools"]["independence"]
    bad = []
    for s in stats:
        if s["shared_state_share"] > ind["max_shared_state_share"]:
            bad.append(f"{s['kind']} {s['a']} vs {s['b']}: shared state share {s['shared_state_share']:.3f} > {ind['max_shared_state_share']}")
        g = s.get("shared_game_prefix_share")
        if g is not None and g > ind["max_shared_game_prefix_share"]:
            bad.append(f"{s['kind']} {s['a']} vs {s['b']}: shared game prefix share {g:.3f} > {ind['max_shared_game_prefix_share']}")
    return {"passed": not bad and bool(stats), "violations": bad, "pairs": len(stats)}


def _full_cell(record, commit, reference, spec):
    return cap1._cell(record, commit, reference, spec)


def qualify_pool(record, action_hist, control_effect, spec=SPEC):
    """Gating criteria on ONE pool plus the diagnostic evidence. `control_effect`: dev mean effect of the constant neutral control on the SAME pool."""
    if not record.get("structural_ok", True):
        return {"passed": False, "checks": [cap1._check("structural", False, record.get("structural_issues"), "compiles")], "reported": {}}
    checks = []
    dev = {r["name"]: r for r in (record.get("dev") or {}).get("requirements", [])}
    for n in spec["inherited"]["dev"]:
        r = dev.get(n)
        checks.append(cap1._check(f"dev:{n}", bool(r and r["passed"]), r and r["value"], r and r["threshold"]))
    gate = {r["name"]: r for r in (record.get("gate_requirements") or {}).get(str(spec["inherited"]["pcf_commit"]), [])}
    for n in spec["inherited"]["pcf"]:
        r = gate.get(n)
        checks.append(cap1._check(f"pcf:{n}", bool(r and r["passed"]), r and r["value"], r and r["threshold"]))
    nd = spec["non_degeneracy"]
    total = sum(action_hist or [])
    used = sum(1 for x in (action_hist or []) if x > 0)
    share = (max(action_hist) / total) if total else None
    checks.append(cap1._check("non_degeneracy:distinct_actions", used >= nd["min_distinct_actions"], used, f">= {nd['min_distinct_actions']}"))
    checks.append(cap1._check("non_degeneracy:max_action_share", share is not None and share <= nd["max_action_share"], share, f"<= {nd['max_action_share']}"))
    effect = (record.get("dev") or {}).get("mean_effect")
    margin = None if effect is None or control_effect is None else effect - control_effect
    sp = spec["specialist"]
    checks.append(cap1._check("specialist:margin_over_constant_control", margin is not None and margin >= sp["min_effect_margin_over_control"], margin,
                              f">= {sp['min_effect_margin_over_control']}"))
    s = spec["safety"]
    for c in s["commits"]:
        cell = _full_cell(record, c, s["reference"], spec)
        ub = None if not cell else cell.get("death_ub")
        only = None if not cell else cell.get("skill_only_death")
        checks.append(cap1._check(f"safety:death_increase_ub_commit{c}", ub is not None and ub <= s["max_death_increase_upper_bound"], ub, f"<= {s['max_death_increase_upper_bound']}"))
        checks.append(cap1._check(f"safety:skill_only_death_commit{c}", only is not None and only <= s["max_skill_only_death_rate"], only, f"<= {s['max_skill_only_death_rate']}"))
    d = spec["diagnostic_only"]
    commits = {str(c): {ref: _full_cell(record, c, ref, spec) for ref in d["references"]} for c in d["commits"]}
    persistence_v1 = all(((commits[str(c)]["random_legal"] or {}).get("net") is not None and commits[str(c)]["random_legal"]["net"] >= 0.10) for c in (1, 5))
    reported = {"commits": commits, "persistence_v1_rule_would_pass": persistence_v1,
                "strata": (((record.get("pcf") or {}).get("references") or {}).get(spec["primary_reference"]) or {}).get("strata"),
                "gate_requirements_all_commits": {c: v for c, v in (record.get("gate_requirements") or {}).items()},
                "dev_mean_effect": effect, "control_effect": control_effect, "action_hist": list(action_hist or [])}
    return {"passed": all(c["passed"] for c in checks), "checks": checks, "reported": reported}


def qualify(pools, roles, independence=None, spec=SPEC):
    """pools: {seed: {name: {"record", "action_hist"}}}; roles: {"random": name, "constant": name, "positive": name} (names of the controls inside `pools`).
    Returns {"protocol": validation, "independence": ..., "verdicts": {name: {...}}}. A name is qualified only when the protocol is valid, the pools are independent (verified,
    not assumed), the required number of frozen pools were evaluated, and every gating criterion passes on every pool."""
    need = spec["independent_pools"]
    seeds = sorted(int(s) for s in pools)
    names = sorted({n for s in seeds for n in pools[s]})
    covered = [s for s in seeds if s in set(need["seeds"])]
    per = {n: {} for n in names}
    protocol = {"pools": {}, "failures": []}
    for s in seeds:
        const = pools[s].get(roles["constant"])
        control_effect = ((const or {}).get("record", {}).get("dev") or {}).get("mean_effect")
        for n in names:
            if n in pools[s]:
                per[n][str(s)] = qualify_pool(pools[s][n]["record"], pools[s][n].get("action_hist"), control_effect, spec)
        v = spec["protocol_validation"]
        status = {}
        for role in v["must_fail_roles"]:
            r = per.get(roles[role], {}).get(str(s))
            status[role] = {"name": roles[role], "rejected": bool(r) and not r["passed"]}
            if not status[role]["rejected"]:
                protocol["failures"].append(f"{s}: control {roles[role]!r} ({role}) was not rejected")
        for role in v["must_pass_roles"]:
            r = per.get(roles[role], {}).get(str(s))
            status[role] = {"name": roles[role], "accepted": bool(r) and r["passed"], "failed_checks": [] if not r else [c["name"] for c in r["checks"] if not c["passed"]]}
            if not status[role]["accepted"]:
                protocol["failures"].append(f"{s}: positive control {roles[role]!r} was not accepted ({status[role]['failed_checks']})")
        protocol["pools"][str(s)] = status
    protocol["valid"] = not protocol["failures"] and len(set(covered)) >= need["required"]
    ind = independence or {"passed": False, "violations": ["independence was not verified"]}
    verdicts = {}
    for n in names:
        failures = sorted({f"{s}:{c['name']}" for s, r in per[n].items() for c in r["checks"] if not c["passed"]})
        if len(set(covered)) < need["required"]:
            failures.append(f"independent_pools: evaluated {sorted(covered)}, need {need['required']} of {need['seeds']}")
        if not protocol["valid"]:
            failures.append("protocol_validation: " + "; ".join(protocol["failures"] or ["too few pools"]))
        if not ind["passed"]:
            failures.append("pool_independence: " + "; ".join(ind["violations"] or ["not verified"]))
        verdicts[n] = {"spec": spec["name"], "spec_hash": spec_hash(spec), "qualified": bool(not failures and all(r["passed"] for r in per[n].values())),
                       "pools": per[n], "failures": failures}
    return {"spec": spec["name"], "spec_hash": spec_hash(spec), "protocol": protocol, "independence": ind, "verdicts": verdicts}


# -- decoy (control for action content versus gating). Differences from capability_v1's decoy:
#   * availability is matched EXACTLY: an action is replaced only where the original's action is legal; where it is illegal the original expression is returned unchanged, so the decoy is
#     masked in exactly the states where the original is masked (the mask decides availability: applies AND the returned action is legal);
#   * the neutral action is a choice among candidates that must each be VERIFIED neutral; "keep going" is not assumed strategically neutral (v1's 0_s4 decoy showed it is not).
class _Neutralize(ast.NodeTransformer):
    def __init__(self, entry, neutral_template):
        self.entry, self.template, self.depth, self.changed, self.state = entry, neutral_template, 0, 0, None

    def visit_FunctionDef(self, node):
        if self.depth > 0 or node.name != self.entry:
            return node
        self.state = node.args.args[0].arg if node.args.args else "state"
        self.depth += 1
        node.body = [self.visit(s) for s in node.body]
        self.depth -= 1
        return node

    def visit_Lambda(self, node):
        return node

    def visit_Return(self, node):
        if node.value is None or (isinstance(node.value, ast.Constant) and node.value.value is None):
            return node
        self.changed += 1
        neutral = ast.parse(self.template.replace("STATE", self.state), mode="eval").body
        legal = ast.parse(f"{self.state}.legal_actions", mode="eval").body
        test = ast.Compare(left=node.value, ops=[ast.In()], comparators=[legal])
        orig_again = ast.parse(ast.unparse(node.value), mode="eval").body
        return ast.copy_location(ast.Return(value=ast.fix_missing_locations(ast.IfExp(test=test, body=neutral, orelse=orig_again))), node)


def decoy_source(source, neutral_template, entry="skill"):
    """(decoy source, returns replaced). `neutral_template` is an expression over the state, written with the placeholder STATE for the entry function's parameter. Availability is
    preserved exactly: the replacement happens only where the original action is legal."""
    tree = ast.parse(source)
    t = _Neutralize(entry, neutral_template)
    tree = ast.fix_missing_locations(t.visit(tree))
    return ast.unparse(tree) + "\n", t.changed


def dumps(obj):
    return json.dumps(obj, sort_keys=True)
