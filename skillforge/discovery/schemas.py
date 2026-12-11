"""Structured outputs of the three LLM agents, and the checks that turn raw model text into validated records.

Models answer in plain text. Curriculum and critic reply with one JSON object; the programmer replies with a JSON
metadata object plus one ```python block (code inside JSON strings is escape-prone for small local models). Anything
that does not match these schemas raises SchemaError with a list of problems, which is fed back to the model once
per allowed format retry and otherwise recorded as a failed step. Nothing in a reply can change acceptance criteria:
objectives choose a situation, a metric and thresholds from fixed menus, and thresholds are clamped to config floors."""
import copy
import json
import re
from dataclasses import asdict, dataclass, field

SITUATIONS = {
    "any": "every state",
    "danger_near": "a chasing or scattering ghost is within 6 maze steps of Pac-Man",
    "frightened_present": "at least one frightened (edible) ghost is reachable",
    "power_pellet_present": "at least one power pellet remains and is reachable",
}
METRICS = {
    "danger_distance_gain": "maze distance to the nearest dangerous ghost AFTER the action minus BEFORE. Positive = Pac-Man moved AWAY from "
                            "danger (fleeing); negative = it moved toward danger",
    "pellet_distance_gain": "maze distance to the nearest dot or power pellet BEFORE the action minus AFTER. Positive = Pac-Man moved CLOSER to a pellet",
    "frightened_distance_gain": "maze distance to the nearest frightened (edible) ghost BEFORE the action minus AFTER. Positive = Pac-Man moved CLOSER "
                                "to an edible ghost (pursuit); moving away gives negative values and never counts as improvement. This metric rewards "
                                "chasing edible ghosts, not avoiding them",
    "power_pellet_distance_gain": "maze distance to the nearest power pellet BEFORE the action minus AFTER. Positive = Pac-Man moved CLOSER to a power pellet",
}# Which situations make each metric meaningful: the metric is only defined where its entity exists, and a pair outside this
# table (for example fleeing "in every state" or chasing frightened ghosts while none exist) measures nothing useful.
COMPATIBLE = {
    "danger_distance_gain": ("danger_near",),
    "pellet_distance_gain": ("any", "danger_near", "frightened_present"),
    "frightened_distance_gain": ("frightened_present",),
    "power_pellet_distance_gain": ("power_pellet_present", "danger_near"),
}
VERDICTS = ("revise", "acceptable", "abandon")


class SchemaError(ValueError):
    def __init__(self, problems):
        super().__init__("; ".join(problems))
        self.problems = list(problems)


def extract_json(text):
    """The first JSON object in `text`: a fenced ```json block, else the first balanced {...}. Raises SchemaError."""
    if not isinstance(text, str) or not text.strip():
        raise SchemaError(["empty response"])
    for m in re.finditer(r"```(?:json)?\s*\n(.*?)```", text, re.S | re.I):
        body = m.group(1).strip()
        if body.startswith("{"):
            return _loads(body)
    start = text.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            c = text[i]
            if in_str:
                esc = (c == "\\") and not esc
                if c == '"' and not esc:
                    in_str = False
            elif c == '"':
                in_str = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return _loads(text[start:i + 1])
                    except SchemaError:
                        break
        start = text.find("{", start + 1)
    raise SchemaError(["no JSON object found; reply with one JSON object"])


def _loads(s):
    try:
        v = json.loads(s)
    except json.JSONDecodeError as e:
        raise SchemaError([f"invalid JSON: {e.msg} at line {e.lineno}"])
    if not isinstance(v, dict):
        raise SchemaError(["the JSON value must be an object"])
    return v


NO_PYTHON_BLOCK = "no ```python code block found"
NO_SOURCE = "no Python source found: the reply has no ```python code block and no non-empty 'source' string"


def extract_python(text):
    blocks = re.findall(r"```(?:python|py)\s*\n(.*?)```", text or "", re.S | re.I)
    if not blocks:
        raise SchemaError([NO_PYTHON_BLOCK])
    if len(blocks) > 1:
        raise SchemaError(["more than one ```python block; give exactly one"])
    return blocks[0].strip("\n") + "\n"


def _str(d, key, problems, max_len=600, required=True):
    v = d.get(key)
    if not isinstance(v, str) or (required and not v.strip()):
        problems.append(f"'{key}' must be a non-empty string" if required else f"'{key}' must be a string")
        return ""
    return v.strip()[:max_len]


def _num(d, key, problems, lo, hi):
    v = d.get(key)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not (lo <= v <= hi):
        problems.append(f"'{key}' must be a number between {lo} and {hi}")
        return float(lo)
    return float(v)


@dataclass
class Objective:
    name: str
    description: str
    weakness: str
    situation: str
    metric: str
    min_effect: float
    min_coverage: float
    rationale: str = ""
    adjustments: list = field(default_factory=list)

    @property
    def signature(self):
        return f"{self.situation}/{self.metric}"

    def to_dict(self):
        return asdict(self)


def strategic_vocabulary():
    """The strategic protocol's menus (skillforge.predictive.strategic): situations, metric definitions, allowed pairs and per-metric effect floors."""
    from skillforge.predictive import strategic as st
    return {"name": st.PROTOCOL, "situations": dict(st.STRATEGIC_SITUATIONS), "metrics": st.public_metrics(),
            "compatible": {k: tuple(v) for k, v in st.STRATEGIC_COMPATIBLE.items()},
            "effect_floors": {k: st.metric_settings(k)["min_effect_floor"] for k in st.STRATEGIC_METRICS}}


def all_metric_names():
    """Every objective metric name of every vocabulary (the static check reports reading one of them as a record field)."""
    from skillforge.predictive import navigation as nav
    from skillforge.predictive import strategic as st
    return set(METRICS) | set(st.STRATEGIC_METRICS) | set(nav.NAV_METRICS)


def navigation_vocabulary():
    """The option-navigation protocol's menus (skillforge.predictive.navigation): situations, metric definitions, allowed pairs, per-metric floors."""
    from skillforge.predictive import navigation as nav
    return {"name": nav.PROTOCOL, "situations": dict(nav.NAV_SITUATIONS), "metrics": nav.public_metrics(),
            "compatible": {k: tuple(v) for k, v in nav.NAV_COMPATIBLE.items()},
            "effect_floors": {k: nav.metric_settings(k)["min_effect_floor"] for k in nav.NAV_METRICS}}


def vocabulary_for(cfg):
    """The objective vocabulary of a discovery config: the strategic one for predictive.protocol = "strategic", otherwise None (the original tables)."""
    if (cfg.get("discovery") or {}).get("capability_kind") == "predictive" and (cfg.get("predictive") or {}).get("protocol", "original") == "strategic":
        return strategic_vocabulary()
    if (cfg.get("discovery") or {}).get("capability_kind") == "predictive" and (cfg.get("predictive") or {}).get("protocol") == "option_nav":
        return navigation_vocabulary()
    return None


def parse_objective(text, acceptance, vocabulary=None):
    """Validate the curriculum agent's reply. Thresholds below the configured floors are raised to them (recorded).
    vocabulary=None: the original SITUATIONS/METRICS/COMPATIBLE (unchanged behaviour). A strategic vocabulary (strategic_vocabulary()) validates
    against its own tables, and min_effect is in the metric's own units with the metric's own floor."""
    if vocabulary is not None:
        return _parse_objective_vocab(text, acceptance, vocabulary)
    d = extract_json(text)
    problems = []
    name = re.sub(r"[^a-z0-9_]+", "_", _str(d, "name", problems, 60).lower()).strip("_")[:40]
    if d.get("name") and not name:
        problems.append("'name' needs letters or digits")
    if d.get("situation") not in SITUATIONS:
        problems.append(f"'situation' must be one of {sorted(SITUATIONS)}")
    if d.get("metric") not in METRICS:
        problems.append(f"'metric' must be one of {sorted(METRICS)}")
    if d.get("situation") in SITUATIONS and d.get("metric") in METRICS and d["situation"] not in COMPATIBLE[d["metric"]]:
        problems.append(f"metric {d['metric']!r} is only meaningful with situation {' or '.join(COMPATIBLE[d['metric']])}, not {d['situation']!r}")
    desc = _str(d, "description", problems, 500)
    weakness = _str(d, "weakness", problems, 500)
    effect = _num(d, "min_effect", problems, 0.0, 2.0)
    coverage = _num(d, "min_coverage", problems, 0.0, 1.0)
    if problems:
        raise SchemaError(problems)
    adjustments = []
    if effect < acceptance["min_effect_floor"]:
        adjustments.append(f"min_effect raised from {effect} to the floor {acceptance['min_effect_floor']}")
        effect = acceptance["min_effect_floor"]
    if coverage < acceptance["min_coverage_floor"]:
        adjustments.append(f"min_coverage raised from {coverage} to the floor {acceptance['min_coverage_floor']}")
        coverage = acceptance["min_coverage_floor"]
    return Objective(name, desc, weakness, d["situation"], d["metric"], effect, coverage,
                     str(d.get("rationale", ""))[:500], adjustments)


# Phrases that state the OPPOSITE of what a strategic metric rewards (a curriculum reply that pairs "chase dangerous ghosts" with a survival metric
# is rejected with a targeted message and asked again). Deliberately narrow: only explicit reversals of the metric's direction.
_REVERSALS = {
    "survival_gain": (r"\b(chase|approach|toward|towards|closer to|move to)\s+(the\s+)?(nearest\s+)?(dangerous|chasing|scattering)\s+ghosts?\b",),
    "escape_room_gain": (r"\b(chase|approach|toward|towards|closer to)\s+(the\s+)?(nearest\s+)?(dangerous|chasing|scattering)\s+ghosts?\b",
                         r"\b(reduce|less|fewer|narrow)\w*\s+(escape|safe)\s+(room|tiles|routes?)\b"),
    "ghost_eat_gain": (r"\b(avoid|away from|flee|escape)\w*\s+(the\s+)?(frightened|edible)\s+ghosts?\b", r"\bnot eat(ing)?\s+(the\s+)?ghosts?\b"),
    "safe_pellet_gain": (r"\b(avoid|skip|fewer)\s+(eating\s+)?(pellets|dots)\b",),
    "stranded_pellet_reduction": (r"\b(more|leave|leaving)\s+(stranded|isolated)\s+pellets\b",),
}


def _contradicts(metric, text):
    for pattern in _REVERSALS.get(metric, ()):
        m = re.search(pattern, text or "", re.I)
        if m:
            return m.group(0)
    return None


def _parse_objective_vocab(text, acceptance, vocab):
    d = extract_json(text)
    problems = []
    sits, mets, comp = vocab["situations"], vocab["metrics"], vocab["compatible"]
    name = re.sub(r"[^a-z0-9_]+", "_", _str(d, "name", problems, 60).lower()).strip("_")[:40]
    if d.get("name") and not name:
        problems.append("'name' needs letters or digits")
    if d.get("situation") not in sits:
        problems.append(f"'situation' must be one of {sorted(sits)}")
    if d.get("metric") not in mets:
        problems.append(f"'metric' must be one of {sorted(mets)} (the {vocab['name']} protocol's metrics)")
    if d.get("situation") in sits and d.get("metric") in mets and d["situation"] not in comp[d["metric"]]:
        problems.append(f"metric {d['metric']!r} is only meaningful with situation {' or '.join(comp[d['metric']])}, not {d['situation']!r}")
    desc = _str(d, "description", problems, 500)
    weakness = _str(d, "weakness", problems, 500)
    effect = _num(d, "min_effect", problems, 0.0, 50.0)
    coverage = _num(d, "min_coverage", problems, 0.0, 1.0)
    if problems:
        raise SchemaError(problems)
    contradiction = _contradicts(d["metric"], " ".join(str(d.get(k, "")) for k in ("name", "description", "rationale")))
    if contradiction:
        raise SchemaError([f"the description contradicts metric {d['metric']!r}: it says {contradiction!r}, but the metric rewards "
                           f"{vocab['metrics'][d['metric']][:160]}... Describe what the metric measures."])
    adjustments, floor = [], vocab["effect_floors"][d["metric"]]
    if effect < floor:
        adjustments.append(f"min_effect raised from {effect} to the {d['metric']} floor {floor}")
        effect = floor
    if coverage < acceptance["min_coverage_floor"]:
        adjustments.append(f"min_coverage raised from {coverage} to the floor {acceptance['min_coverage_floor']}")
        coverage = acceptance["min_coverage_floor"]
    return Objective(name, desc, weakness, d["situation"], d["metric"], effect, coverage, str(d.get("rationale", ""))[:500], adjustments)


@dataclass
class Proposal:
    name: str
    description: str
    applicability: str
    source: str
    notes: str = ""


def _strip_fence(code):
    """Models sometimes wrap the `source` string in a Markdown fence; the code itself is what counts."""
    m = re.fullmatch(r"\s*```(?:python|py)?\s*\n(.*?)\n?```\s*", code, re.S | re.I)
    return m.group(1) if m else code


def parse_proposal(text):
    """Metadata plus source. Accepts the structured form (one JSON object with a `source` string, what Ollama's
    schema-constrained output produces) and the Markdown form (a JSON object plus exactly one ```python block)."""
    problems = []
    try:
        meta = extract_json(text)
    except SchemaError as e:
        meta, problems = {}, e.problems
    if isinstance(meta.get("source"), str) and meta["source"].strip():
        source = _strip_fence(meta["source"]).strip("\n") + "\n"
    else:
        try:
            source = extract_python(text)
        except SchemaError as e:
            source, problems = "", problems + [NO_SOURCE if e.problems == [NO_PYTHON_BLOCK] else e.problems[0]]
    if meta:
        name = re.sub(r"[^a-z0-9_]+", "_", _str(meta, "name", problems, 60).lower()).strip("_")[:40]
        desc = _str(meta, "description", problems, 500)
        appl = _str(meta, "applicability", problems, 500)
    if problems:
        raise SchemaError(problems)
    return Proposal(name or "unnamed", desc, appl, source, str(meta.get("notes", ""))[:500])


@dataclass
class Critique:
    verdict: str
    summary: str
    issues: list
    instructions: list

    def to_dict(self):
        return asdict(self)


def parse_critique(text):
    d = extract_json(text)
    problems = []
    verdict = d.get("verdict")
    if verdict not in VERDICTS:
        problems.append(f"'verdict' must be one of {list(VERDICTS)}")
    summary = _str(d, "summary", problems, 800)
    issues = d.get("issues", [])
    instructions = d.get("instructions", [])
    if not isinstance(issues, list) or not all(isinstance(i, (str, dict)) for i in issues):
        problems.append("'issues' must be a list of strings or objects")
    if not isinstance(instructions, list) or not all(isinstance(i, str) for i in instructions):
        problems.append("'instructions' must be a list of strings")
    if problems:
        raise SchemaError(problems)
    return Critique(verdict, summary, [i if isinstance(i, str) else str(i)[:300] for i in issues[:8]],
                    [i[:400] for i in instructions[:8]])


def objective_semantics(objective):
    """What an objective's metric and situation mean, taken from METRICS and SITUATIONS (the one authoritative place), plus the
    pass condition. Every agent prompt that mentions an objective includes this so free-text descriptions cannot redefine it."""
    o = objective.to_dict() if hasattr(objective, "to_dict") else dict(objective)
    if o.get("metric") not in METRICS:
        from skillforge.predictive import navigation as nav
        from skillforge.predictive import strategic as st
        if st.is_strategic_metric(o.get("metric")):
            return _strategic_semantics(o, st)
        if nav.is_nav_metric(o.get("metric")):
            return nav.semantics(o)
    return {
        "metric": o.get("metric"), "metric_definition": METRICS.get(o.get("metric"), "unknown metric"),
        "situation": o.get("situation"), "situation_definition": SITUATIONS.get(o.get("situation"), "unknown situation"),
        "pass_condition": f"on states in the situation where skill() returns an action, the mean of the metric must be at least {o.get('min_effect')}, "
                          f"the skill must return an action on at least {o.get('min_coverage')} of the situation's states, and it must beat a random legal action",
        "authority": "The metric definition above is authoritative. If the objective's free-text description or rationale disagrees "
                     "with it (for example about moving closer or farther), follow the metric definition.",
    }


def _strategic_semantics(o, st):
    m = st.metric_settings(o["metric"])
    return {
        "metric": o["metric"], "metric_definition": st.public_metrics()[o["metric"]],
        "situation": o.get("situation"), "situation_definition": st.STRATEGIC_SITUATIONS.get(o.get("situation"), "unknown situation"),
        "how_it_is_measured": (f"On each development state in the situation where the capability acts, two futures are simulated from the same exact snapshot: "
                               f"(a) the capability plays while it returns an action, for up to {m['commit']} steps, then the '{m['continuation']}' continuation "
                               f"plays, {m['horizon']} steps in total; (b) the pathfinding controller's own action, then the same continuation. "
                               "The metric is the definition above applied to (a) and (b). A random legal first action followed by the same continuation is the "
                               "random reference."),
        "pass_condition": (f"mean metric at least {o.get('min_effect')} where the capability acts, the capability acts on at least {o.get('min_coverage')} of the "
                           f"situation's states, it beats the random reference by at least {m['margin_floor']}, and on the states where (a) and (b) differ at least "
                           "the configured success fraction must favour (a); then matched gameplay games must be no worse than the controller's"),
        "authority": "The metric definition above is authoritative. If the objective's free-text description or rationale disagrees "
                     "with it, follow the metric definition.",
    }


def strategic_objective_schema(vocabulary=None):
    """OBJECTIVE_SCHEMA with a vocabulary's enums (structured output of the curriculum agent); default the strategic protocol's."""
    v = vocabulary or strategic_vocabulary()
    s = copy.deepcopy(OBJECTIVE_SCHEMA)
    s["properties"]["situation"]["enum"] = sorted(v["situations"])
    s["properties"]["metric"]["enum"] = sorted(v["metrics"])
    return s


# JSON schemas for Ollama's constrained ("structured") output. The enums come from the tables above, not a second copy.
_STR = {"type": "string"}
OBJECTIVE_SCHEMA = {
    "type": "object",
    "properties": {"name": _STR, "description": _STR, "weakness": _STR, "situation": {"type": "string", "enum": sorted(SITUATIONS)},
                   "metric": {"type": "string", "enum": sorted(METRICS)}, "min_effect": {"type": "number"},
                   "min_coverage": {"type": "number"}, "rationale": _STR},
    "required": ["name", "description", "weakness", "situation", "metric", "min_effect", "min_coverage", "rationale"],
}
PROPOSAL_SCHEMA = {
    "type": "object",
    "properties": {"name": _STR, "description": _STR, "applicability": _STR, "notes": _STR, "source": _STR},
    "required": ["name", "description", "applicability", "source"],
}
CRITIQUE_SCHEMA = {
    "type": "object",
    "properties": {"verdict": {"type": "string", "enum": list(VERDICTS)}, "summary": _STR,
                   "issues": {"type": "array", "items": _STR}, "instructions": {"type": "array", "items": _STR}},
    "required": ["verdict", "summary", "issues", "instructions"],
}
SOURCE_ONLY_SCHEMA = {"type": "object", "properties": {"source": _STR}, "required": ["source"]}      # targeted repair of a missing `source`
OUTPUT_SCHEMAS = {"curriculum": OBJECTIVE_SCHEMA, "programmer": PROPOSAL_SCHEMA, "critic": CRITIQUE_SCHEMA}
