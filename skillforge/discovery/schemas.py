"""Structured outputs of the three LLM agents, and the checks that turn raw model text into validated records.

Models answer in plain text. Curriculum and critic reply with one JSON object; the programmer replies with a JSON
metadata object plus one ```python block (code inside JSON strings is escape-prone for small local models). Anything
that does not match these schemas raises SchemaError with a list of problems, which is fed back to the model once
per allowed format retry and otherwise recorded as a failed step. Nothing in a reply can change acceptance criteria:
objectives choose a situation, a metric and thresholds from fixed menus, and thresholds are clamped to config floors."""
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


def parse_objective(text, acceptance):
    """Validate the curriculum agent's reply. Thresholds below the configured floors are raised to them (recorded)."""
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
    return {
        "metric": o.get("metric"), "metric_definition": METRICS.get(o.get("metric"), "unknown metric"),
        "situation": o.get("situation"), "situation_definition": SITUATIONS.get(o.get("situation"), "unknown situation"),
        "pass_condition": f"on states in the situation where skill() returns an action, the mean of the metric must be at least {o.get('min_effect')}, "
                          f"the skill must return an action on at least {o.get('min_coverage')} of the situation's states, and it must beat a random legal action",
        "authority": "The metric definition above is authoritative. If the objective's free-text description or rationale disagrees "
                     "with it (for example about moving closer or farther), follow the metric definition.",
    }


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
