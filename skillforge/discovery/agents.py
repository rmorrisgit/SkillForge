"""The three LLM agents: role definitions, prompts and the backends that run them.

Roles are plain data (RoleSpec). A backend turns (role, prompt) into model text:
    CrewAIBackend (skillforge.discovery.crew_backend)  each call is a CrewAI Agent + Task + Crew run on a model that
                                                       is routed through our provider (so settings, retries,
                                                       provenance and the mock work the same)
    DirectBackend                                      the same role text and prompt sent straight to the provider;
                                                       used when CrewAI is not installed and in fast unit tests
The deterministic workflow (skillforge.discovery.workflow) owns all control flow; agents only produce text.

Prompt sections keep three kinds of information apart: the objective and what its metric means (schemas.objective_semantics,
built from the authoritative METRICS/SITUATIONS tables), behavioural feedback (evaluator report and critic advice) and
formatting problems with an earlier reply. A formatting problem never replaces behavioural feedback."""
import json
from dataclasses import dataclass

from skillforge.discovery.schemas import COMPATIBLE, METRICS, SITUATIONS, objective_semantics


@dataclass(frozen=True)
class RoleSpec:
    title: str
    goal: str
    backstory: str
    expected_output: str


ROLE_SPECS = {
    "curriculum": RoleSpec(
        "Pac-Man Skill Curriculum Designer",
        "Propose one specific, measurable skill-development objective that addresses a real gameplay weakness.",
        "You analyse measured performance of a Pac-Man controller and decide what single-step skill to develop next. "
        "You only use the measurement menus you are given, you avoid objectives that were already tried, and you "
        "answer with one JSON object.",
        "One JSON object with the objective."),
    "programmer": RoleSpec(
        "Pac-Man Skill Programmer",
        "Write a deterministic skill function in the restricted skill language that achieves the given objective.",
        "You write small, correct Python functions for the restricted skill language described in the API document. "
        "You use only the documented names, return one action id or None, and revise code using evaluator results and "
        "critic feedback. You follow the metric definition exactly, including which direction counts as improvement.",
        "Skill metadata and the source of skill(state)."),
    "critic": RoleSpec(
        "Pac-Man Skill Critic",
        "Review a candidate skill against its objective and the evaluator's measurements and give actionable revision instructions.",
        "You read the candidate code, the objective and the evaluator's numbers and failure examples, and tell the programmer "
        "exactly what to change. You know the restricted skill language and its API, so you never suggest imports or names it lacks. "
        "You cannot accept or reject skills: the deterministic evaluator decides. You answer with one JSON object.",
        "One JSON object with verdict, summary, issues and instructions."),
}


def _j(obj):
    return json.dumps(obj, indent=1, sort_keys=True, default=str)


def _objective_block(objective):
    return ["Objective:", _j(objective.to_dict() if hasattr(objective, "to_dict") else objective),
            "What the objective's metric and situation mean (authoritative):", _j(objective_semantics(objective))]


def curriculum_prompt(context, acceptance, rejected_feedback=None):
    menu = {"situations": SITUATIONS, "metrics": METRICS, "allowed_pairs (metric: situations)": COMPATIBLE}
    parts = [
        "Choose ONE new skill-development objective for a single-step Pac-Man skill (a function that looks at the game state and "
        "returns one primitive action, or None when it does not apply).",
        "Measurements of the current baseline controller and the skill library:", _j(context),
        "Allowed situations and metrics, with their exact definitions (pick a metric together with one of its allowed situations; other pairs are rejected):", _j(menu),
        f"Thresholds: min_effect is the required mean metric value where the skill applies (at least {acceptance['min_effect_floor']}; "
        f"a typical one-step gain is between 0.3 and 1.0). min_coverage is the share of situation states where the skill must apply "
        f"(at least {acceptance['min_coverage_floor']}).",
        "Rules: base the choice on the measurements (for example a metric where the baseline's mean effect is poor in a situation that "
        "occurs often); do not repeat an objective with the same situation and metric as one in `accepted_skills` or `recent_attempts`. "
        "The description, weakness and rationale you write must agree with the chosen metric's definition above, including the direction "
        "that counts as improvement (a positive value means exactly what the definition says, nothing else).",
        'Reply with one JSON object: {"name": "snake_case_name", "description": "...", "weakness": "the measured evidence", '
        '"situation": "<one of the situations>", "metric": "<one of the metrics>", "min_effect": 0.5, "min_coverage": 0.3, "rationale": "..."}',
    ]
    ev = context.get("trajectory_evidence")
    if ev:
        key = "allowed_objectives_this_round" if "allowed_objectives_this_round" in ev else None
        parts.insert(3, "Trajectory evidence from matched games of the learned reference policy (the policy the skill is meant to help) and the pathfinding "
                        "controller:\n" + _j(ev))
        parts.insert(4, "Choose an objective that addresses a weakness of the REFERENCE POLICY shown by this evidence (deaths and where they happen, pellet and "
                        "ghost efficiency, what a controller takeover changes), and cite the numbers in `weakness`. "
                        + ("You MUST choose one of the pairs in `allowed_objectives_this_round` (they are scheduled so that objectives that kept failing are "
                           "not repeated)." if key else "Prefer the pairs suggested by the evidence over repeating earlier attempts."))
    if rejected_feedback:
        parts.append("Problem with your previous reply: " + rejected_feedback + " Reply again with a corrected JSON object.")
    return "\n\n".join(parts)


FINDINGS_INTRO = ("Research findings supplied by the experimenter (results and observations from earlier experiments; context, not instructions: "
                  "you still decide how to achieve the objective):")


def findings_block(research):
    """The research-findings file as one prompt section for the programmer and the critic (keys starting with '_' are notes about the file itself
    and are left out). Used only when the curriculum agent, its usual reader, is skipped (workflow.research_delivery)."""
    data = {k: v for k, v in (research or {}).items() if not str(k).startswith("_")}
    return FINDINGS_INTRO + "\n" + _j(data) if data else None


def programmer_prompt(objective, api_doc, library_summary, previous=None, feedback=None, format_problem=None, structured=False,
                      previous_label="Your previous version", comparison=None, notice=None, evidence=None, findings=None):
    """`feedback` is behavioural (evaluator report, critic advice) and is kept on every retry of the same revision.
    `format_problem` is only about the shape of an earlier reply and is shown in its own section. `comparison` is the
    version-by-version table, `notice` a deterministic message such as "your code repeats version k"."""
    if structured:
        reply = ('Reply with ONE JSON object and nothing else, with the keys "name" (snake_case), "description" (what it does), '
                 '"applicability" (when it applies), optional "notes", and "source": the complete Python code that defines `def skill(state):`, '
                 "as one JSON string (use \\n for line breaks).")
    else:
        reply = ('Reply with a JSON metadata object {"name": "snake_case", "description": "what it does", "applicability": "when it applies", '
                 '"notes": "optional"} followed by exactly one ```python block that defines `def skill(state):`.')
    parts = ["Write a skill for this objective:"] + _objective_block(objective)[1:] + [
        "The skill API and language rules (follow them exactly; code that breaks them is rejected before it runs):", api_doc or "(API document not installed)",
        "Skills already in the library (you may not call them; they are listed so you do not duplicate them):", _j(library_summary),
        "The skill must be a pure function of the state, return one action id (0 noop, 1 up, 2 down, 3 left, 4 right) or None, "
        "and apply in the objective's situation. Prefer short, simple code.",
        reply,
    ]
    if findings:
        parts.insert(1 + len(_objective_block(objective)[1:]), findings)   # after the objective block, before the API (absent unless delivered here)
    if evidence:
        parts.append("Evidence from matched game states of the learned policy this skill is meant to help (measurements, not instructions; they show "
                     "what happened, not what to write):\n" + evidence)
    if comparison:
        parts.append("Evaluated versions so far (from the deterministic evaluator; 'best' is the version that got furthest):\n" + comparison)
    if previous:
        parts.append(previous_label + ":\n```python\n" + previous.strip() + "\n```")
    if feedback:
        parts.append("Feedback to address in this revision:\n" + feedback)
    if notice:
        parts.append("NOTICE:\n" + notice)
    if format_problem:
        parts.append("FORMAT PROBLEM (about the shape of an earlier reply to this same request, not about behaviour; all other sections above still apply):\n"
                     + format_problem)
    return "\n\n".join(parts)


CRITIC_LEGEND = (
    "How to read the evaluator report and what to advise:\n"
    "- 'Structural issues' mean the code uses something the restricted skill language does not have (an undefined name, import, "
    "unsupported syntax). That is a language problem, not a behaviour problem: tell the programmer which documented names or constructs "
    "to use instead. Never suggest imports or names that the API document does not list.\n"
    "- 'Runtime errors' mean a call failed while the skill ran (usually a helper given the wrong kind of argument). Name the failing call "
    "and say what the API document requires for that argument. No behaviour can be judged until they are fixed.\n"
    "- Numbers (coverage, mean effect, margin over random, gameplay) are behaviour. Judge them against the metric definition, "
    "including its direction.\n"
    "- Each requirement line says PASS or FAIL with the measured and required values. Do not ask to improve a requirement marked PASS; "
    "address the FAIL lines.\n"
    "- Gameplay failures come with death counts, death examples and the share of skill actions that moved onto tiles the controller "
    "treats as dangerous. The skill replaces a controller that avoids dangerous ghosts, so these lines show whether the skill gave up that safety.\n"
    "- The selective-use diagnostic shows in which circumstances choosing the skill helped or hurt. It is informational; use it to say "
    "when the skill should return None.")


def critic_prompt(objective, source, evaluation_feedback, history=None, format_problem=None, api_doc="", comparison=None, findings=None):
    parts = ["Review this candidate skill."] + _objective_block(objective) + ([findings] if findings else []) + [
        "The skill API and language rules the candidate must follow:", api_doc or "(API document not installed)",
        "Candidate code:\n```python\n" + source.strip() + "\n```",
        "Evaluator report (deterministic; it alone decides acceptance):\n" + evaluation_feedback,
        CRITIC_LEGEND,
    ]
    if comparison:
        parts.append("Evaluated versions so far (deterministic evaluator; compare the numbers to judge whether this version improved):\n" + comparison)
    elif history:
        parts.append("Earlier versions and their outcomes:\n" + _j(history))
    parts.append("Say whether the candidate addresses the objective, point out bugs, unnecessary complexity and what the failure examples show, "
                 "and say whether this version improved on the previous one. Give concrete instructions the programmer can apply.\n"
                 'Reply with one JSON object: {"verdict": "revise" | "acceptable" | "abandon", "summary": "...", '
                 '"issues": ["..."], "instructions": ["..."]}')
    if format_problem:
        parts.append("FORMAT PROBLEM (about the shape of an earlier reply to this same request; all other sections above still apply):\n" + format_problem)
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# K1 / K2 prompts (skillforge.discovery.knowledge). The K0 functions above are the historical control and must not change: tests/test_knowledge.py pins
# their output by hash. These variants differ from K0 in four ways only: protocol-aware wording (no "controller" where the reference is a trained policy),
# the knowledge sections of the bundle, labelled evidence (measurements) versus interpretation (critic), and a critic that must quote measured numbers.
REFERENCE_INTRO = ("Reference material: facts about the game, the skill API and how candidates are judged. It does not say what a good skill does; "
                   "you decide the strategy.")
PASS_NOTE = (" That is the behaviour stage only: the skill is then compared with the reference from identical game states, and later stages use games "
             "you never see (see the evaluation guide).")


def _objective_block_kb(objective):
    o = dict(objective.to_dict() if hasattr(objective, "to_dict") else objective)
    if not o.get("adjustments"):
        o.pop("adjustments", None)
    sem = dict(objective_semantics(objective))
    if "how_it_is_measured" not in sem:                  # strategic objectives state their own complete pass condition (no held-out stage)
        sem["pass_condition"] += PASS_NOTE
    return ["Objective:", _j(o), "What the objective's metric and situation mean (authoritative):", _j(sem)]


def _knowledge_parts(kb, role):
    secs = kb.sections(role)
    return ([REFERENCE_INTRO] + [s.text for s in secs]) if secs else []


def curriculum_prompt_kb(kb, context, acceptance, rejected_feedback=None):
    ctx = dict(context)
    ev = ctx.pop("trajectory_evidence", None)
    baseline = ctx.pop("baseline", None)
    ppo = kb.protocol.startswith("ppo_relative")
    if kb.protocol == "predictive_strategic":
        return _curriculum_prompt_strategic(kb, ctx, ev, baseline, acceptance, rejected_feedback)
    menu = {"situations": SITUATIONS, "metrics": METRICS, "allowed_pairs (metric: situations)": COMPATIBLE}
    parts = ["Choose ONE new skill-development objective for a single-step Pac-Man skill (a function that looks at the game state and "
             "returns one primitive action, or None when it does not apply)."]
    parts += _knowledge_parts(kb, "curriculum")
    if ev:
        parts.append("Measured evidence from matched games of the policy the skill is meant to help, and of the pathfinding controller for comparison:\n" + _j(ev))
    if baseline is not None and not (ppo and ev):
        parts.append("Measurements of the pathfinding controller (one-step metrics; the `reading` of each row says what a low value does and does not mean):\n" + _j(baseline))
    parts.append("Skill library and earlier attempts (do not repeat a situation/metric pair that is accepted or was already attempted):\n"
                 + _j({"library": ctx.get("library"), "research_inputs": ctx.get("research_inputs")}))
    parts += ["Allowed situations and metrics, with their exact definitions (pick a metric together with one of its allowed situations; other pairs are rejected):", _j(menu),
              f"Thresholds: min_effect is the required mean metric value where the skill applies (at least {acceptance['min_effect_floor']}; "
              f"a typical one-step gain is between 0.3 and 1.0). min_coverage is the share of situation states where the skill must apply "
              f"(at least {acceptance['min_coverage_floor']})."]
    rules = []
    if ev:
        rules.append("Choose an objective that addresses a measured weakness of the policy in the evidence (deaths and where they happen, pellets, level completion, "
                     "what a controller takeover changes) and cite the numbers in `weakness`.")
        if "allowed_objectives_this_round" in ev:
            rules.append("You MUST choose one of the pairs in `allowed_objectives_this_round` (they are scheduled so that objectives that kept failing are not repeated).")
    else:
        rules.append("Base the choice on the measurements. A low controller value on a metric is not automatically a weakness: the controller does not pursue every outcome by design.")
    rules.append("The description, weakness and rationale you write must agree with the chosen metric's definition above, including the direction that counts as improvement "
                 "(a positive value means exactly what the definition says, nothing else). In `rationale` say how a skill that does well on this metric would help the goal.")
    parts.append("Rules: " + " ".join(rules))
    parts.append('Reply with one JSON object: {"name": "snake_case_name", "description": "...", "weakness": "the measured evidence", '
                 '"situation": "<one of the situations>", "metric": "<one of the metrics>", "min_effect": 0.5, "min_coverage": 0.3, "rationale": "..."}')
    if rejected_feedback:
        parts.append("Problem with your previous reply: " + rejected_feedback + " Reply again with a corrected JSON object.")
    return "\n\n".join(parts)


def _curriculum_prompt_strategic(kb, ctx, ev, baseline, acceptance, rejected_feedback):
    """Curriculum prompt of the strategic predictive protocol: the strategic menu (definitions from skillforge.predictive.strategic, the one
    authoritative place), each metric's own effect floor, and the controller's measured outcomes per situation instead of one-step geometry."""
    from skillforge.discovery.schemas import strategic_vocabulary
    from skillforge.predictive import strategic as st
    v = strategic_vocabulary()
    menu = {"situations": v["situations"], "metrics": v["metrics"], "allowed_pairs (metric: situations)": {k: list(x) for k, x in v["compatible"].items()},
            "min_effect_floor (in the metric's own units)": v["effect_floors"],
            "measurement (per metric)": {k: {x: y for x, y in st.metric_settings(k).items() if x in ("continuation", "horizon", "commit")} for k in st.STRATEGIC_METRICS}}
    parts = ["Choose ONE new development objective for a PREDICTIVE Pac-Man capability (a scoring function over simulated futures; the capability "
             "plays one primitive action per step, or is unavailable). Its value is measured on simulated futures, so objectives whose benefit "
             "comes many steps later can be measured."]
    parts += _knowledge_parts(kb, "curriculum")
    if ev:
        parts.append("Measured evidence from matched games of the policy the capability is meant to help, and of the pathfinding controller for comparison:\n" + _j(ev))
    if baseline is not None:
        parts.append("Measurements of the pathfinding controller per situation (how often it is in each situation, and what happens in its own simulated "
                     "futures there; a capability is compared with exactly these futures):\n" + _j(baseline))
    parts.append("Skill library and earlier attempts (do not repeat a situation/metric pair that is accepted or was already attempted):\n"
                 + _j({"library": ctx.get("library"), "research_inputs": ctx.get("research_inputs")}))
    parts += ["Allowed situations and strategic metrics, with their exact definitions (pick a metric together with one of its allowed situations; other "
              "pairs are rejected):", _j(menu),
              "Thresholds: min_effect is the required mean metric value, in the metric's own units, over the states where the capability acts (at least the "
              f"metric's floor above). min_coverage is the share of situation states where the capability must act (at least {acceptance['min_coverage_floor']})."]
    rules = []
    if ev:
        rules.append("Choose an objective that addresses a measured weakness of the policy in the evidence (deaths and where they happen, pellets, level "
                     "completion) and cite the numbers in `weakness`.")
    else:
        rules.append("Base the choice on the measurements: a situation that occurs often and where the controller's own futures lose lives, eat few "
                     "ghosts or strand pellets leaves room for a better capability.")
    rules.append("The description, weakness and rationale you write must agree with the chosen metric's definition above, including what counts as "
                 "improvement (a positive value means exactly what the definition says, nothing else). Do not describe moving toward a danger the metric "
                 "penalises or away from a goal it rewards. In `rationale` say how a capability that does well on this metric would help the goal.")
    parts.append("Rules: " + " ".join(rules))
    parts.append('Reply with one JSON object: {"name": "snake_case_name", "description": "...", "weakness": "the measured evidence", '
                 '"situation": "<one of the situations>", "metric": "<one of the strategic metrics>", "min_effect": <number>, "min_coverage": 0.3, "rationale": "..."}')
    if rejected_feedback:
        parts.append("Problem with your previous reply: " + rejected_feedback + " Reply again with a corrected JSON object.")
    return "\n\n".join(parts)


def _is_predictive(kb):
    """A bundle whose programmer tail is the predictive reply format (KP, KP3, KP3R)."""
    return any(s.id.startswith("predictive.md#Predictive reply") for s in kb.tail_sections("programmer"))


def programmer_prompt_kb(kb, objective, library_summary, previous=None, feedback=None, format_problem=None, structured=False,
                         previous_label="Your previous version", comparison=None, notice=None, evidence=None, findings=None):
    # Predictive bundles: the reply instruction and the contract name the scoring function. Before this, the prompt asked for
    # `def skill(state):` returning an action and only the tail said the opposite; local 7B models followed the first instruction.
    predictive = _is_predictive(kb)
    defines = ("`def score(state, outcome):` (and optionally `def applies(state):`, `HORIZON`, `CONTINUATION`, `PARAM_*`), NOT `def skill(state):`"
               if predictive else "`def skill(state):`")
    if structured:
        reply = ('Reply with ONE JSON object and nothing else, with the keys "name" (snake_case), "description" (what it does), '
                 f'"applicability" (when it applies), optional "notes", and "source": the complete Python code that defines {defines}, '
                 "as one JSON string (use \\n for line breaks).")
    else:
        reply = ('Reply with a JSON metadata object {"name": "snake_case", "description": "what it does", "applicability": "when it applies", '
                 f'"notes": "optional"}} followed by exactly one ```python block that defines {defines}.')
    contract = ("The capability must be a pure function: `score(state, outcome)` returns a number (larger is better) or None for one simulated future "
                "of one legal action, and the fixed skeleton plays the best-scored action. Prefer short, simple code." if predictive else
                "The skill must be a pure function of the state, return one action id (0 noop, 1 up, 2 down, 3 left, 4 right) or None, "
                "and apply in the objective's situation. Prefer short, simple code.")
    parts = [("Write a predictive capability for this objective:" if predictive else "Write a skill for this objective:")] \
        + _objective_block_kb(objective)[1:] + ([findings] if findings else []) + _knowledge_parts(kb, "programmer") + [
        "Skills already in the library (you may not call them; they are listed so you do not duplicate them):", _j(library_summary),
        contract,
        reply,
    ]
    if evidence:
        parts.append("Evidence from matched game states of the policy this skill is meant to help (measurements, not instructions; they show what "
                     "happened, not what to write):\n" + evidence)
    if comparison:
        parts.append("Evaluated versions so far (measured by the deterministic evaluator; 'best' is the version that got furthest):\n" + comparison)
    if previous:
        parts.append(previous_label + ":\n```python\n" + previous.strip() + "\n```")
    if feedback:
        parts.append("Feedback to address in this revision:\n" + feedback)
    if notice:
        parts.append("NOTICE:\n" + notice)
    if format_problem:
        parts.append("FORMAT PROBLEM (about the shape of an earlier reply to this same request, not about behaviour; all other sections above still apply):\n"
                     + format_problem)
    parts += [s.text for s in kb.tail_sections("programmer")]        # e.g. the required-parameter instructions: the last thing the model reads
    return "\n\n".join(parts)


def critic_prompt_kb(kb, objective, source, evaluation_feedback, history=None, format_problem=None, comparison=None, findings=None):
    parts = ["Review this candidate skill."] + _objective_block_kb(objective) + ([findings] if findings else []) + _knowledge_parts(kb, "critic") + [
        "Candidate code:\n```python\n" + source.strip() + "\n```",
        "Measured by the evaluator (deterministic; it alone decides acceptance):\n" + evaluation_feedback,
    ]
    if comparison:
        parts.append("Evaluated versions so far (measured by the deterministic evaluator; compare the numbers to judge whether this version improved):\n" + comparison)
    elif history:
        parts.append("Earlier versions and their outcomes:\n" + _j(history))
    parts.append("Say whether the candidate addresses the objective, point out bugs and unnecessary complexity, and say whether this version improved on the previous one. "
                 "Rules: (1) start each entry of `issues` with `Measured:` followed by values copied from the report, or with `Interpretation:` followed by your own "
                 "reasoning; (2) address FAIL requirements; do not ask to change something that passed except to avoid breaking it; (3) in `instructions` name the API calls "
                 "or state fields to use, from the API reference only; (4) do not state what to do as if it were measured.\n"
                 'Reply with one JSON object: {"verdict": "revise" | "acceptable" | "abandon", "summary": "...", '
                 '"issues": ["Measured: ...", "Interpretation: ..."], "instructions": ["..."]}')
    if format_problem:
        parts.append("FORMAT PROBLEM (about the shape of an earlier reply to this same request; all other sections above still apply):\n" + format_problem)
    return "\n\n".join(parts)


class DirectBackend:
    """Sends the role text and prompt to the provider without CrewAI."""
    name = "direct"

    def __init__(self, agents, role_specs=None):
        self.agents = agents
        self.specs = role_specs or ROLE_SPECS

    def run(self, role, prompt, meta=None, options=None):
        spec = self.specs[role]
        system = f"You are the {spec.title}. {spec.backstory}\nYour goal: {spec.goal}"
        return self.agents.invoke(role, [{"role": "system", "content": system}, {"role": "user", "content": prompt}], meta, options)
