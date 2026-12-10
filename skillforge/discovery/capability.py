"""capability_v1: an EXPERIMENTAL qualification tier for skills that are capabilities to be selected, not overrides.

The strict production acceptance (ppo_relative, docs/METHODOLOGY.md) asks whether a skill beats a reference policy when it is forced to act wherever it applies. That is
the wrong question for a skill whose job is to be chosen by a learned policy. capability_v1 keeps every single-step requirement and replaces the forced-override
requirements by non-degeneracy, persistence, a downside bound at two commit lengths, and replication on two independent development pools.

This module is environment independent. It contains no game words: environment specifics (what the intensity of a situation is, which action is neutral) come from the
environment adapter (skillforge/adapters/base.py). It never reads or changes the production thresholds, the frozen protocol files or the strict library; the production
evaluator is only called by diagnostics/qualify_capability.py. Spec and thresholds are frozen with a hash BEFORE any candidate is evaluated (`freeze`).
"""
import ast
import hashlib
import json
import os

NAME = "capability_v1"
TIER = "experimental"
ORIGIN = "llm_experimental"            # never "llm": a manifest of origin "llm" skills is a PRODUCTION manifest (skills/library.py make_manifest)

SPEC = {
    "name": NAME,
    "tier": TIER,
    "status": "experimental; not an acceptance protocol; never a substitute for ppo_relative",
    # Requirements of the production evaluator that are kept UNCHANGED (names as in diagnostics/feasibility.py records), applied on every pool.
    "inherited": {
        "dev": ["execution_reliable", "legal_actions", "deterministic", "bounded_cost", "sufficient_evidence", "coverage", "objective_effect", "margin_over_random",
                "success_fraction"],
        "pcf_commit": 20,
        "pcf": ["replay_integrity", "sample_size", "beats_random_reference", "distinct_from_controller"],
    },
    # Production requirements deliberately NOT gating here (reported only): net_benefit, pellet_advantage, no_short_term_trap, no_harm_<reference>, no_catastrophic_downside
    # (the last is replaced by `safety`, which is measured at two commit lengths).
    "primary_reference": "speedrun_ppo",
    "checkpoint": "240",
    "commits_reported": [1, 5, 20],
    "non_degeneracy": {"min_distinct_actions": 2, "max_action_share": 0.80},
    "persistence": {"commits": [1, 5], "reference": "random_legal", "min_net_benefit": 0.10},
    "safety": {"commits": [1, 20], "reference": "policy", "max_death_increase_upper_bound": 0.10, "max_skill_only_death_rate": 0.20},
    "independent_pools": {"seeds": [9021, 9031], "required": 2,
                          "options": {"start_random_steps": 20, "pellet_accounting": "reward_wrapper", "outside_branches": 30}},
    "reported_only": ["net_benefit", "pellet_advantage", "no_short_term_trap", "no_harm_references", "net_by_intensity_stratum", "selectivity", "blind_spot",
                      "availability_rate", "parameter_roles"],
}


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def spec_hash(spec=SPEC):
    return hashlib.sha256(canonical(spec).encode()).hexdigest()[:16]


class FreezeError(RuntimeError):
    pass


def freeze(path, extra=None, spec=SPEC):
    """Write the frozen spec once. Refuses to overwrite a different frozen spec."""
    body = {"name": spec["name"], "spec_hash": spec_hash(spec), "spec": spec, "context": extra or {}}
    if os.path.exists(path):
        verify(path, spec)
        return json.load(open(path, encoding="utf-8"))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(body, f, indent=1, sort_keys=True)
    return body


def verify(path, spec=SPEC):
    """The code's spec must equal the frozen file; evaluation refuses to run otherwise."""
    if not os.path.exists(path):
        raise FreezeError(f"{path} does not exist: freeze the methodology before evaluating candidates")
    frozen = json.load(open(path, encoding="utf-8"))
    if canonical(frozen["spec"]) != canonical(spec) or frozen["spec_hash"] != spec_hash(spec):
        raise FreezeError(f"capability spec differs from the frozen {frozen.get('spec_hash')} (code: {spec_hash(spec)}); thresholds cannot change after freezing")
    return frozen


def _check(name, passed, value, threshold):
    return {"name": name, "passed": bool(passed), "value": value, "threshold": threshold}


def _cell(record, commit, reference, spec):
    refs = ((record.get("pcf") or {}).get("references") or {})
    cells = ((refs.get(spec["primary_reference"]) or {}).get("cells") or {}).get(str(commit)) or {}
    return (cells.get(reference) or {}).get(spec["checkpoint"])


def qualify_pool(record, action_hist, spec=SPEC):
    """Criteria on ONE pool. `record` is a diagnostics.feasibility.evaluate_one record; `action_hist` the actions returned in the declared situation (evaluator _measure)."""
    checks = []
    if not record.get("structural_ok", True):
        return {"passed": False, "checks": [_check("structural", False, record.get("structural_issues"), "compiles")], "reported": {}}
    dev = {r["name"]: r for r in (record.get("dev") or {}).get("requirements", [])}
    for n in spec["inherited"]["dev"]:
        r = dev.get(n)
        checks.append(_check(f"dev:{n}", bool(r and r["passed"]), r and r["value"], r and r["threshold"]))
    gate = {r["name"]: r for r in (record.get("gate_requirements") or {}).get(str(spec["inherited"]["pcf_commit"]), [])}
    for n in spec["inherited"]["pcf"]:
        r = gate.get(n)
        checks.append(_check(f"pcf:{n}", bool(r and r["passed"]), r and r["value"], r and r["threshold"]))
    nd = spec["non_degeneracy"]
    total = sum(action_hist or [])
    used = sum(1 for x in (action_hist or []) if x > 0)
    share = (max(action_hist) / total) if total else None
    checks.append(_check("non_degeneracy:distinct_actions", used >= nd["min_distinct_actions"], used, f">= {nd['min_distinct_actions']}"))
    checks.append(_check("non_degeneracy:max_action_share", share is not None and share <= nd["max_action_share"], share, f"<= {nd['max_action_share']}"))
    p = spec["persistence"]
    for c in p["commits"]:
        cell = _cell(record, c, p["reference"], spec)
        net = None if not cell else cell.get("net")
        checks.append(_check(f"persistence:net_benefit_commit{c}", net is not None and net >= p["min_net_benefit"], net, f">= {p['min_net_benefit']}"))
    s = spec["safety"]
    for c in s["commits"]:
        cell = _cell(record, c, s["reference"], spec)
        ub = None if not cell else cell.get("death_ub")
        only = None if not cell else cell.get("skill_only_death")
        checks.append(_check(f"safety:death_increase_ub_commit{c}", ub is not None and ub <= s["max_death_increase_upper_bound"], ub, f"<= {s['max_death_increase_upper_bound']}"))
        checks.append(_check(f"safety:skill_only_death_commit{c}", only is not None and only <= s["max_skill_only_death_rate"], only, f"<= {s['max_skill_only_death_rate']}"))
    reported = {"commits": {}}
    for c in spec["commits_reported"]:
        reported["commits"][str(c)] = {ref: _cell(record, c, ref, spec) for ref in ("policy", "random_legal")}
    reported["strata"] = (((record.get("pcf") or {}).get("references") or {}).get(spec["primary_reference"]) or {}).get("strata")
    reported["gate_requirements"] = {c: [r for r in v if r["name"] not in spec["inherited"]["pcf"]] for c, v in (record.get("gate_requirements") or {}).items()}
    reported["action_hist"] = list(action_hist or [])
    return {"passed": all(c["passed"] for c in checks), "checks": checks, "reported": reported}


def qualify(pools, spec=SPEC):
    """`pools`: {seed: {"record": ..., "action_hist": [...]}}. Qualified only when the required number of DISTINCT, frozen pools each pass every gating criterion."""
    need = spec["independent_pools"]
    seeds = sorted(int(s) for s in pools)
    per = {str(s): qualify_pool(pools[s]["record"], pools[s].get("action_hist"), spec) for s in seeds}
    frozen_seeds = set(need["seeds"])
    covered = [s for s in seeds if s in frozen_seeds]
    pools_ok = len(set(covered)) >= need["required"]
    failures = sorted({f"{s}:{c['name']}" for s, r in per.items() for c in r["checks"] if not c["passed"]})
    if not pools_ok:
        failures.append(f"independent_pools: evaluated {sorted(covered)}, need {need['required']} of {need['seeds']}")
    return {"spec": spec["name"], "spec_hash": spec_hash(spec), "qualified": bool(pools_ok and all(r["passed"] for r in per.values())),
            "pools": per, "failures": failures}


# -- applicability profile (environment independent: the adapter supplies the intensity of a situation)
def applicability_profile(samples, bins):
    """samples: [(intensity or None, usable)] over development states; bins: [[lo, hi], ...] on the intensity value (None = open end).
    Returns per bin counts and the availability rate, plus the rate outside any situation."""
    def inside(v, lo, hi):
        return (lo is None or v >= lo) and (hi is None or v <= hi)
    out = []
    for lo, hi in bins:
        sel = [u for v, u in samples if v is not None and inside(v, lo, hi)]
        out.append({"bin": [lo, hi], "states": len(sel), "available": int(sum(bool(u) for u in sel)), "rate": (sum(bool(u) for u in sel) / len(sel)) if sel else None})
    outside = [u for v, u in samples if v is None]
    return {"bins": out, "outside_situation": {"states": len(outside), "available": int(sum(bool(u) for u in outside))}}


def blind_spot(profile, severe_bins):
    """Availability in the most severe bins (the states where the capability matters most). None when no state falls there."""
    sel = [b for b in profile["bins"] if b["bin"] in [list(x) for x in severe_bins]]
    n = sum(b["states"] for b in sel)
    return None if not n else sum(b["available"] for b in sel) / n


# -- decoy: same availability, neutral action (control for action content versus gating, docs/CAPABILITY_V1.md)
class _Neutralize(ast.NodeTransformer):
    """Replace `return <value>` by `return <neutral>` in the entry function only (not in nested functions); `return None` and bare returns are kept."""
    def __init__(self, entry, neutral):
        self.entry, self.neutral, self.depth, self.changed = entry, ast.parse(neutral, mode="eval").body, 0, 0

    def visit_FunctionDef(self, node):
        if self.depth == 0 and node.name != self.entry:
            return node                                # helper functions keep their returns (they return distances, lists, ...)
        if self.depth > 0:
            return node                                # nested functions are not the skill's decisions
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
        return ast.copy_location(ast.Return(value=ast.fix_missing_locations(ast.parse(ast.unparse(self.neutral), mode="eval").body)), node)


def decoy_source(source, neutral_expression, entry="skill"):
    """(source, number of returns replaced). The decoy has the same control flow, hence the same availability, but always returns the neutral action."""
    tree = ast.parse(source)
    t = _Neutralize(entry, neutral_expression)
    tree = ast.fix_missing_locations(t.visit(tree))
    return ast.unparse(tree) + "\n", t.changed


def jaccard(a, b):
    a, b = set(a), set(b)
    return 1.0 if not (a | b) else len(a & b) / len(a | b)
