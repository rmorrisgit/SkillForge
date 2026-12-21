"""Discovery page of the Lab: builds `python -m skillforge.discovery ...` commands from the form and reads the records those commands write.

Nothing here discovers, evaluates or accepts a skill. The options, defaults and validation come from skillforge.discovery (config.DEFAULTS and
a configs/discovery*.toml preset through config.load, knowledge bundles, the objective schema), so the page and the command line accept exactly the
same runs. A run starts from one preset file (`--config`, omitted for configs/discovery.toml) and the form adds only the settings that differ from
it as `--set` lines.

Capability types are discovery.capability_kind: "reactive" (skill(state), the production tier) or "predictive" (score(state, outcome) over simulated
futures, skillforge.predictive, its own library tier with development evidence only; needs the KP bundle and a native core with snapshots).

Modes are named ways of filling the existing discovery settings:
  autonomous  the curriculum agent chooses its own objective from the knowledge bundle (mechanics and API only). No evidence, research findings or
              human objective reaches the agents; the server refuses those inputs in this mode.
  failure     failure-driven: a trajectory evidence file (`discovery evidence`, from a trained PPO run) is given to the agents and
              discovery.objective_policy = "evidence" restricts the curriculum to the top-ranked measured failures.
  knowledge   knowledge-guided: a research-findings file (`run --research`) is given to the curriculum agent in addition to the bundle.
  human       human-directed: a fixed objective (`run --objective-file`); the curriculum agent is skipped.
  catalogue   objective catalogue: the human objective statements of a configs/objectives folder, pursued in file order
              (discovery.objective_policy = "catalogue"); exhausted objectives are skipped and the curriculum agent is not asked.
  combined    a fixed human objective together with a research bundle (K3R, KP3R) and/or a research-findings file.
MODES below is the authoritative list of these six methodologies.
"""
import functools
import glob
import json
import os
import re
import time

from lab import library as L

ROOT = L.ROOT
RUN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")              # same rule as the Lab's training run names
OBJECTIVE_DIR = os.path.join("configs", "objectives")
LAB_OBJECTIVE_DIR = os.path.join("runs", "_lab", "objectives")          # objectives written from the form (runs/ is git-ignored)
MODES = {
    "autonomous": {"label": "Fully autonomous",
                   "help": "The curriculum agent chooses the objective from the knowledge bundle (game mechanics and the skill API). "
                           "No evidence, research findings or human objective is given to the agents."},
    "failure": {"label": "Failure-driven",
                "help": "The agents receive a trajectory evidence file measured from a trained PPO policy; the curriculum is restricted to the "
                        "highest-ranked measured failures (discovery.objective_policy = \"evidence\")."},
    "knowledge": {"label": "Knowledge-guided",
                  "help": "The curriculum agent receives a research-findings file (run --research) in addition to the knowledge bundle."},
    "human": {"label": "Human-directed objective",
              "help": "You fix the objective (run --objective-file); the curriculum agent is skipped and the programmer works on that objective."},
    "catalogue": {"label": "Objective catalogue",
                  "help": "The run pursues the human objective statements of a catalogue folder in file order (discovery.objective_policy = \"catalogue\", "
                          "up to the number of objectives), skipping objectives the library has already exhausted; the curriculum agent is not asked."},
    "combined": {"label": "Combined (human objective + research)",
                 "help": "A fixed human objective together with human gameplay research: a research bundle (K3R, KP3R) and/or a research-findings file."},
}
# what each approach gives the agents (the run's recorded input_class follows from it; docs/KNOWLEDGE.md)
MODE_INPUTS = {"autonomous": set(), "failure": {"evidence"}, "knowledge": {"research"}, "human": {"objective"}, "catalogue": {"catalogue"},
               "combined": {"objective", "research"}}
RESEARCH_MODES = ("knowledge", "combined")                             # the only approaches that may carry human research
OBJECTIVE_MODES = ("autonomous", "failure", "knowledge", "catalogue")  # approaches that may pursue several objectives in one run
# knowledge bundles (knowledge/pacman/bundles.toml): capability type, whether they carry human research, one line on what they add
KNOWLEDGE_INFO = {
    "K0": ("reactive", False, "The original prompts and API text: a frozen control condition."),
    "K1": ("reactive", False, "Corrected instructions, the skill API and the evaluation guide."),
    "K1P": ("reactive", False, "K1 plus tunable PARAM_* constants (use with parameter optimisation)."),
    "K1R": ("reactive", False, "K1 with required parameter declarations (discovery.parameter_declarations = required)."),
    "K2": ("reactive", False, "K1 plus a recorded subset of verified game mechanics."),
    "K3": ("reactive", False, "K1 plus the complete verified mechanics of this engine; no strategy."),
    "K3R": ("reactive", True, "K3 plus human gameplay research (research-guided input)."),
    "KP": ("predictive", False, "The predictive reply format (score(state, outcome)) and outcome facts."),
    "KP3": ("predictive", False, "KP plus the complete mechanics and plain outcome fields; no strategy."),
    "KP3R": ("predictive", True, "KP3 plus human gameplay research and the full outcome table (research-guided input)."),
    "KP4": ("predictive", False, "KP3 plus the reliability facts (fields vs metrics, None and empty collections, cost limits, ties); no strategy."),
    "KP4R": ("predictive", True, "KP3R plus the reliability facts (research-guided input)."),
    "KP5": ("predictive", False, "Compact predictive knowledge (predictive-compact-v1): predictive-only roles, evaluation guide, format with one tie rule, "
                                 "reliability facts, the mechanics that bear on simulated futures and a predictive API copy; no reactive text, no strategy."),
    "KP4C": ("predictive", False, "Concise: the predictive format, the reliability facts, the evaluation guide and the API, without mechanics or research."),
}
# configuration files: what each one is for (the first comment line of the reactive presets is the same template line)
PRESET_INFO = {
    "configs/discovery.toml": "Global acceptance protocol: development and held-out behaviour and gameplay over the whole game.",
    "configs/discovery_specialist.toml": "Specialist protocol: paired counterfactuals where the skill acts, against the pathfinding controller.",
    "configs/discovery_ppo_relative.toml": "PPO-relative protocol v1: paired counterfactuals at states a trained PPO policy plays (score PPO primary).",
    "configs/discovery_ppo_speedrun.toml": "PPO-relative protocol v2 (survival, then pellets) with speedrun PPO as the primary reference.",
    "configs/discovery_predictive.toml": "Predictive tier, original protocol: one-step behaviour metrics against the controller (development evidence).",
    "configs/discovery_predictive_ppo.toml": "Predictive tier, single-step PPO-relative protocol: one step of the capability inside games a frozen PPO plays.",
    "configs/discovery_predictive_ppo_option.toml": "Predictive tier, PPO-relative option protocol: the capability keeps control for up to 1, 5 or 20 steps inside games a frozen PPO plays.",
    "configs/discovery_predictive_option_nav.toml": "Option navigation (nav-v1): navigation objectives measured with option execution (1, 5, 20 steps), then against trained PPO; development screening only.",
    "configs/discovery_predictive_strategic.toml": "Predictive tier, strategic protocol: simulated futures against the controller's own; strategic objective vocabulary.",
}
CAPABILITY_TYPES = {
    "reactive": {"label": "Reactive",
                 "help": "A skill function of the current game state, evaluated by the configured acceptance protocol (docs/DISCOVERY.md)."},
    "predictive": {"label": "Predictive",
                   "help": "A scoring function over simulated futures from native snapshots, evaluated by the predictive development evaluation and "
                           "registered in a predictive library (development evidence only, never production; docs/PREDICTIVE_CAPABILITY_DEVELOPMENT.md)."},
}
PRESET_GLOB = "configs/discovery*.toml"
DEFAULT_PRESET = {"reactive": "configs/discovery.toml", "predictive": "configs/discovery_predictive.toml"}

# Search budgets the form can set (skillforge/discovery/config.py DEFAULTS). `minimum` is the bound resolve() enforces (or, for llm.max_tokens, which
# resolve() leaves open, Ollama's own range: num_predict -1 = no limit, -2 = fill the context); there are no upper bounds. `applies`: when build() reads
# the field (independent | refine search, optimize = parameter optimisation on, curriculum = the approach asks the curriculum agent, failure = failure-driven,
# all). `required` fields were on the form before the others and are read as before; the others are read only when the form sends them, so a job queued
# without them keeps its command. The [evaluation] and [acceptance] sizes are the protocol (part of its hash) and are not budgets of the search.
CURRICULUM_MODES = ("autonomous", "failure", "knowledge")             # approaches whose objective comes from the curriculum agent
BUDGET_FIELDS = [
    {"key": "sampling_budget", "path": "discovery.sampling_budget", "label": "candidate budget", "minimum": 1, "kind": "int", "applies": "independent",
     "group": "generation", "required": True, "help": "programmer calls per objective, repairs included"},
    {"key": "shortlist", "path": "discovery.shortlist", "label": "evaluation budget", "minimum": 1, "kind": "int", "applies": "independent",
     "group": "generation", "required": True, "help": "distinct candidates that get the full evaluation"},
    {"key": "max_revisions", "path": "discovery.max_revisions", "label": "revision rounds", "minimum": 0, "kind": "int", "applies": "refine",
     "group": "refinement", "required": True, "help": "rounds after the first (1 + this many rounds)"},
    {"key": "proposals_per_revision", "path": "discovery.proposals_per_revision", "label": "proposals per round", "minimum": 1, "kind": "int", "applies": "refine",
     "group": "refinement", "required": True, "help": "independent programmer proposals in each round"},
    {"key": "duplicate_retries", "path": "discovery.duplicate_retries", "label": "duplicate retries", "minimum": 0, "kind": "int", "applies": "refine",
     "group": "refinement", "help": "re-asks per proposal whose code repeats an evaluated candidate"},
    {"key": "max_programmer_calls", "path": "discovery.max_programmer_calls", "label": "programmer call cap", "minimum": 0, "kind": "int", "applies": "refine",
     "group": "refinement", "help": "hard cap per objective; 0 = only the product of the limits"},
    {"key": "format_retries", "path": "discovery.format_retries", "label": "format retries", "minimum": 0, "kind": "int", "applies": "all",
     "group": "repair", "help": "targeted repair requests per unreadable reply"},
    {"key": "objective_retries", "path": "discovery.objective_retries", "label": "objective retries", "minimum": 0, "kind": "int", "applies": "curriculum",
     "group": "repair", "help": "curriculum re-asks after a malformed or duplicate objective"},
    {"key": "critic_mode", "path": "discovery.critic_mode", "label": "critic reviews", "kind": "choice", "choices": ["llm", "none"], "applies": "all",
     "group": "critic", "help": "llm: the critic reviews (refinement: each round; independent: the best candidate); none: evaluator feedback only"},
    {"key": "critic_reviews_accepted", "path": "discovery.critic_reviews_accepted", "label": "critic review of accepted candidates", "kind": "bool", "applies": "all",
     "group": "critic", "help": "one advisory critic call when a candidate is accepted"},
    {"key": "optimizer_total_evaluations", "path": "discovery.optimizer_total_evaluations", "label": "optimisation budget", "minimum": 1, "kind": "int",
     "applies": "optimize", "group": "optimisation", "required": True, "help": "development evaluations across all shortlisted candidates"},
    {"key": "optimizer_max_evaluations", "path": "discovery.optimizer_max_evaluations", "label": "per-candidate optimisation limit", "minimum": 1, "kind": "int",
     "applies": "optimize", "group": "optimisation", "help": "development evaluations per candidate"},
    {"key": "optimizer_grid", "path": "discovery.optimizer_grid", "label": "optimisation grid", "minimum": 1, "kind": "int", "applies": "optimize",
     "group": "optimisation", "help": "values tried per parameter"},
    {"key": "explore_top_k", "path": "discovery.explore_top_k", "label": "ranked weaknesses offered", "minimum": 1, "kind": "int", "applies": "failure",
     "group": "exploration", "help": "failure-driven: the curriculum may choose among this many top-ranked, not yet exhausted weaknesses"},
    {"key": "static_check", "path": "discovery.static_check", "label": "static check", "kind": "choice", "choices": ["off", "report", "repair"], "applies": "all",
     "group": "repair", "help": "API check before evaluation (static-check-v1): report records it; repair asks for a targeted fix inside the candidate budget"},
    {"key": "tie_policy", "path": "discovery.tie_policy", "label": "tie policy", "kind": "choice", "choices": ["lowest_id", "abstain", "abstain_v2"], "applies": "all",
     "group": "generation", "help": "predictive capabilities: lowest_id plays the lower action id when scores tie (NOOP first); abstain returns None so the "
                                    "policy keeps control (tie-abstain-v1); abstain_v2 abstains only between different simulated futures, counting inputs "
                                    "with verified identical futures as one (tie-abstain-v2). Recorded per candidate; the knowledge bundle's tie text follows it"},
    {"key": "max_tokens", "path": "llm.max_tokens", "label": "reply token limit", "minimum": -2, "kind": "int", "applies": "all",
     "group": "generation", "help": "output tokens per reply (Ollama num_predict; -1 = no limit)"},
    {"key": "num_ctx", "path": "llm.num_ctx", "label": "context length", "minimum": 1, "kind": "int", "applies": "all",
     "group": "generation", "help": "prompt plus reply tokens per call (Ollama num_ctx)"},
]
# Quick / Extended / Deep: the search-size keys only (repairs, critic, token limits and the protocol stay as configured). Extended is the discovery
# package's own default (config.py DEFAULTS); Quick is what the predictive presets use; Deep doubles the search.
BUDGET_PRESETS = {
    "quick": {"label": "Quick", "independent": {"sampling_budget": 6, "shortlist": 2, "optimizer_total_evaluations": 8, "optimizer_max_evaluations": 4},
              "refine": {"max_revisions": 1, "proposals_per_revision": 1, "duplicate_retries": 1, "max_programmer_calls": 0}},
    "extended": {"label": "Extended", "independent": {"sampling_budget": 16, "shortlist": 3, "optimizer_total_evaluations": 24, "optimizer_max_evaluations": 8},
                 "refine": {"max_revisions": 3, "proposals_per_revision": 1, "duplicate_retries": 1, "max_programmer_calls": 0}},
    "deep": {"label": "Deep", "independent": {"sampling_budget": 32, "shortlist": 5, "optimizer_total_evaluations": 48, "optimizer_max_evaluations": 12},
             "refine": {"max_revisions": 6, "proposals_per_revision": 2, "duplicate_retries": 2, "max_programmer_calls": 0}},
}


def _cfg_value(cfg, path):
    section, _, name = path.partition(".")
    cur = cfg[section]
    for part in name.split("."):
        cur = cur.get(part) if isinstance(cur, dict) else None
    return cur


def _field_applies(f, search, optimize, mode):
    a = f["applies"]
    return (a == "all" or a == search or (a == "optimize" and optimize and search == "independent")
            or (a == "curriculum" and mode in CURRICULUM_MODES) or (a == "failure" and mode == "failure"))


def budget_estimate(cfg, mode, catalogue_size=None):
    """Upper bounds of what a run with this resolved configuration may spend, by the loops of skillforge/discovery/workflow.py (_refine, _objective, _ask)
    and sampling.py (run_independent). Every figure is a maximum: a run stops early at its first accepted (or screened) candidate."""
    d, llm = cfg["discovery"], cfg["llm"]
    per_reply = 1 + d["format_retries"]                                  # _ask: at most 1 + format_retries calls per step
    fixed = mode in ("human", "combined")
    objectives = 1 if fixed else d["max_objectives"]
    if mode == "catalogue" and catalogue_size is not None:
        objectives = max(1, min(objectives, catalogue_size))           # exhausted catalogue objectives are skipped, so this is an upper bound
    curriculum = d["objective_retries"] + 1 if mode in CURRICULUM_MODES else 0
    critic_on = d["critic_mode"] == "llm"
    if d["search"] == "independent":
        programmer = d["sampling_budget"]                               # sampling_budget counts calls, repairs included
        candidates = d["sampling_budget"]                               # each sample takes at least one call
        full = min(d["shortlist"], d["sampling_budget"])
        optimizer = min(d["optimizer_total_evaluations"], full * d["optimizer_max_evaluations"]) if d["optimize_parameters"] else 0
        critic = per_reply if critic_on and d["critic_reviews_accepted"] else 0     # one advisory review of the best candidate
        rounds, per_round = 1, None
    else:
        rounds, per_round = 1 + d["max_revisions"], d["proposals_per_revision"]
        bound = rounds * per_round * (1 + d["duplicate_retries"]) * per_reply
        programmer = min(bound, d["max_programmer_calls"]) if d["max_programmer_calls"] else bound
        candidates = min(rounds * per_round * (1 + d["duplicate_retries"]), programmer)   # proposals, duplicates included
        full = min(rounds * per_round, programmer)                     # a duplicate or unreadable proposal is never evaluated
        optimizer = 0
        # a review after every round but the last, plus one advisory review when a candidate is accepted
        critic = (rounds - 1 + (1 if d["critic_reviews_accepted"] else 0)) * per_reply if critic_on else 0
    per_objective = {"curriculum_calls": curriculum, "programmer_calls": programmer, "critic_calls": critic,
                     "llm_calls": curriculum + programmer + critic, "candidates": candidates, "full_evaluations": full, "optimizer_evaluations": optimizer}
    return {"search": d["search"], "objectives": objectives, "objectives_note": "fixed objective" if fixed else
            ("catalogue objectives not yet exhausted, at most" if mode == "catalogue" else "chosen by the curriculum agent"),
            "revision_rounds": rounds, "proposals_per_round": per_round, "shortlist": d["shortlist"] if d["search"] == "independent" else None,
            "repairs": {"format_retries": d["format_retries"], "duplicate_retries": d["duplicate_retries"] if d["search"] == "refine" else None,
                        "objective_retries": d["objective_retries"] if curriculum else None,
                        "runtime_repair": bool(d.get("runtime_repair")) and d["search"] == "independent"},
            "per_objective": per_objective, "total": {k: v * objectives for k, v in per_objective.items()},
            "max_tokens": llm["max_tokens"], "num_ctx": llm["num_ctx"],
            "note": "upper bounds: the search stops at the first accepted candidate; repairs come out of these call budgets"}

# What each methodology gives which agent (skillforge/discovery/workflow.py and agents.py). Every approach gives every agent the knowledge
# bundle's sections for its role; this lists what comes on top, what is withheld, and who decides the objective. The LLM always designs the
# strategy and writes the capability: a human objective says what to achieve, never how.
MODE_AGENTS = {
    "autonomous": {"objective": "The curriculum agent chooses it.",
                   "curriculum": "Knowledge bundle, the pathfinding controller's measured baseline, the library's earlier attempts.",
                   "programmer": "The chosen objective, the bundle and the capability API.",
                   "critic": "The objective, the candidate's code, the evaluator's measurements and the bundle.",
                   "withheld": "Failure evidence, research findings and human objectives."},
    "failure": {"objective": "The curriculum agent chooses it from the policy's measured weaknesses.",
                "curriculum": "As autonomous, plus the compact failure evidence of a trained PPO policy (gameplay statistics, death circumstances, the "
                              "situation table and a ranked list of objective pairs; with the original vocabulary it may only pick the top-ranked pairs not yet exhausted).",
                "programmer": "As autonomous, plus a few contrastive examples from the evidence (states where a controller takeover helped or hurt the policy), "
                              "framed as measurements, not instructions.",
                "critic": "As autonomous (the critic does not see the evidence).",
                "withheld": "Research findings and human objectives."},
    "knowledge": {"objective": "The curriculum agent chooses it.",
                  "curriculum": "As autonomous, plus the research-findings file (as context, not a list of permitted objectives); a research bundle (K3R, KP3R) adds its research sections.",
                  "programmer": "The objective and the bundle (research sections only with a research bundle; the findings file is not shown to the programmer).",
                  "critic": "As the programmer.",
                  "withheld": "Failure evidence and human objectives."},
    "human": {"objective": "Yours: name, description of what to achieve, the weakness it addresses, a situation and an outcome metric. Pursued once.",
              "curriculum": "Not asked.",
              "programmer": "Your objective statement, the bundle and the capability API: it designs the strategy and writes the capability itself.",
              "critic": "As autonomous.",
              "withheld": "Failure evidence and research."},
    "catalogue": {"objective": "The catalogue's human objective statements, one after the other in file order (skipping ones the library already exhausted).",
                  "curriculum": "Not asked.",
                  "programmer": "Each objective statement (with its description and weakness text), the bundle and the API.",
                  "critic": "As autonomous.",
                  "withheld": "Failure evidence and research."},
    "combined": {"objective": "Yours, as in human-directed discovery.",
                 "curriculum": "Not asked (the objective is fixed).",
                 "programmer": "Your objective plus the research sections of a research bundle (K3R, KP3R) and, when given, the research-findings file "
                               "(runs before research_delivery rule findings-v1 did not pass the file to any agent).",
                 "critic": "The research bundle's sections and the findings file as well, when the critic is called (critic_mode = llm).",
                 "withheld": "Failure evidence."},
}

# The acceptance protocols, by what they measure, against what, and how the candidate acts during evaluation. Hybrid PPO executes a selected
# capability for exactly one step (skillforge/skills/hybrid.py STEPS_PER_SELECTION = 1); a protocol that lets the candidate act for several steps
# judges something a hybrid policy never does, and says so.
PROTOCOLS = {
    "global": {"label": "Controller-relative (global)", "family": "controller-relative",
               "measures": "One-step behaviour metrics on development and held-out scenario sets, then whole-game gameplay with the skill acting wherever it returns an action.",
               "baseline": "The pathfinding controller (and a random reference for the margin).",
               "execution": "Forced activation: in gameplay the skill acts in every state where it returns an action; the controller plays elsewhere."},
    "specialist": {"label": "Specialist (paired counterfactuals)", "family": "specialist",
                   "measures": "Paired counterfactual branches at states where the skill applies: net benefit, score advantage and death changes, with bootstrap bounds and a fresh confirmatory seed.",
                   "baseline": "The pathfinding controller playing on from the same state (also random-legal and keep-direction references).",
                   "execution": "Multi-step: the skill acts while applicable for up to {commit} steps, then the controller plays on."},
    "ppo_relative": {"label": "PPO-relative", "family": "ppo-relative",
                     "measures": "Paired counterfactuals at branch points from games a frozen trained PPO policy plays; every confirmatory pool must pass ({outcome}).",
                     "baseline": "The frozen PPO reference itself, continuing from the identical state (secondary references must not be harmed).",
                     "execution": "Multi-step: the skill acts for up to {commit} steps while applicable, then the PPO policy plays on to the horizon."},
    "predictive_original": {"label": "Predictive, controller-relative", "family": "controller-relative",
                            "measures": "One-step behaviour metrics of the scoring function's chosen action on development evidence (predictive tier, never production).",
                            "baseline": "The pathfinding controller.",
                            "execution": "Single step: the capability's action is judged one step at a time."},
    "predictive_ppo_single_step": {"label": "Predictive, PPO-relative single step", "family": "ppo-relative",
                                   "measures": "The PPO-relative counterfactual (survival, then pellets) with one step of the capability inside games a frozen PPO plays.",
                                   "baseline": "The frozen PPO reference continuing from the identical state.",
                                   "execution": "Single step: the capability's action for one step, then the policy plays on, exactly as when a hybrid policy selects it."},
    "predictive_ppo_option": {"label": "Predictive, PPO-relative option execution", "family": "ppo-relative",
                              "measures": "The PPO-relative counterfactual (survival, then pellets) with the capability executed as an option inside games a frozen PPO plays.",
                              "baseline": "The frozen PPO reference continuing from the identical state; random legal actions for the same number of steps.",
                              "execution": "Multi-step option: the capability keeps control while it returns a usable action, for at most {commit} steps; its first None, "
                                           "a lost life or a level clear ends it, then the policy plays on (skillforge/skills/options.py, the same termination rules "
                                           "as option-executing Hybrid PPO, hybrid.max_option_steps)."},
    "predictive_option_nav": {"label": "Option navigation (nav-v1), then PPO-relative option execution", "family": "ppo-relative",
                              "measures": "Development: the navigation objective's own outcome (steps to food, time in cleared areas, corridor progress, oscillation, "
                                          "pellets) on futures where the capability is executed as an option, against a random option of the same length; no one-step proxy. "
                                          "Then the PPO-relative counterfactual (survival, then pellets) with the same option execution.",
                              "baseline": "Development: a matched-duration random option (effect) and the controller (safety). Then the frozen PPO references from identical states.",
                              "execution": "Multi-step option: the capability keeps control while it returns a usable action, for at most {commit} steps (each configured "
                                           "duration is measured), with option-v1 terminations (skillforge/skills/options.py), as option-executing Hybrid PPO."},
    "predictive_strategic": {"label": "Strategic (simulated futures)", "family": "strategic",
                             "measures": "From each state's native snapshot, the capability's simulated future against the controller's own future, by a strategic outcome metric "
                                         "(survival, escape room, ghosts eaten, safe pellets, stranded pellets) over the metric's horizon.",
                             "baseline": "The controller's own action from the same snapshot, followed by the same continuation (and a random first action).",
                             "execution": "Multi-step: the capability plays while it returns a usable action for up to the metric's commit (20-30 steps), then the metric's continuation policy."},
}

# The strategies the strategic protocol is meant to make measurable (skillforge/predictive/strategic.py STRATEGY_PAIRS), with an honest reading of
# what the metric establishes. "measured": the metric is the intended outcome; "proxy": it measures a consequence, not the behaviour itself
# (a capability can pass without showing the named behaviour); "missing": no objective statement or metric exists yet.
STRATEGIES = [
    ("Strategic stalling", "strategic_stalling", ["13_strategic_stalling.json"], "proxy",
     "Survival while a ghost is in the ghost house; whether Pac-Man actually waits or delays is not measured."),
    ("Ghost grouping", "ghost_grouping_and_baiting", [], "missing",
     "No objective statement. The closest pair (power pellet close to danger / ghosts eaten) measures ghosts eaten, not whether ghosts were grouped."),
    ("Ghost baiting", "ghost_grouping_and_baiting", ["03_power_pellet_baiting.json"], "proxy",
     "Shares the power-pellet pair: more ghosts eaten after the pellet. Luring ghosts first is not checked."),
    ("Ambush avoidance", "ambush_avoidance", ["02_ambush_avoidance.json"], "measured",
     "Escape room (tiles reachable before any dangerous ghost) near danger; survival is the alternative pair."),
    ("Predictive escape", "predictive_escape", ["01_predictive_escape.json"], "measured", "Lives not lost within 60 steps near a dangerous ghost."),
    ("Power pellet baiting", "power_pellet_baiting", ["03_power_pellet_baiting.json"], "measured",
     "Frightened ghosts eaten within 90 steps when a power pellet and a ghost are both close."),
    ("Scatter exploitation", "scatter_and_reversal_exploitation", ["05_scatter_exploitation.json"], "proxy",
     "Safe pellets during scatter phases; using the scatter targets specifically is not checked."),
    ("Ghost reversal exploitation", "scatter_and_reversal_exploitation", ["06_reversal_exploitation.json"], "proxy",
     "Survival when a mode change (and so a ghost reversal) is near; exploiting the reversal is not checked."),
    ("Tunnel exploitation", "tunnel_exploitation", ["07_tunnel_exploitation.json"], "proxy",
     "Survival near a tunnel entrance; the ghosts' tunnel slowdown being used is not checked."),
    ("Safe looping", "safe_looping", ["08_safe_looping.json"], "proxy",
     "Safe pellets (pellets minus 30 per life lost) near danger; looping itself is not checked."),
    ("Escape route preservation", "escape_route_preservation", ["09_escape_route_preservation.json"], "measured",
     "Escape room at the end of the branch (the catalogue file uses the near-tunnel situation; danger_near is the other pair)."),
    ("Frightened-time management", "frightened_time_management", ["04_frightened_time_management.json"], "measured",
     "Ghosts eaten while ghosts are frightened (frightened_ending is the other pair)."),
    ("Strategic pellet clearing", "strategic_pellet_clearing", ["10_strategic_pellet_clearing.json"], "measured",
     "Fewer isolated pellets left behind after 60 steps."),
    ("Endgame cleanup", "endgame_cleanup", ["11_endgame_cleanup.json"], "proxy",
     "Safe pellets in the endgame over 60 steps; the time to clear the level is not measured."),
    ("Ghost-house timing", "ghost_house_timing", ["12_ghost_house_timing.json"], "proxy",
     "Safe pellets while a ghost is in or leaving the house; timing against the release is not checked."),
]
STRATEGIC_CATALOGUE = "configs/objectives/catalogue_strategic"
STRATEGY_REQUIRES = ("Every strategic metric needs the predictive capability type with configs/discovery_predictive_strategic.toml (the strategic protocol): "
                     "reactive capabilities and the original one-step metrics cannot measure delayed outcomes. The strategic protocol lets the capability act for "
                     "20-30 steps, while Hybrid PPO executes a selected capability for one step at a time.")

# What a knowledge-bundle entry provides (knowledge/pacman/bundles.toml include lines -> categories)
KNOWLEDGE_CATEGORIES = [("mechanics.md#Maze", "Maze information"), ("mechanics.md", "Game mechanics"), ("api:", "Capability API"),
                        ("evaluation.md", "Evaluation requirements"), ("research.md", "Research findings"), ("predictive.md", "Predictive simulation"),
                        ("parameters.md", "Tunable parameters"), ("objective.md", "Research goal")]


class DiscoveryError(L.LibraryError):
    def __init__(self, message, status=400):
        super().__init__(message, status)


def _dcfg():
    from skillforge.discovery import config as dcfg          # imported lazily: the Lab starts without the discovery stack
    return dcfg


def rel(path):
    return os.path.relpath(path, ROOT).replace(os.sep, "/")


def repo_file(text, what, must_exist=True, under=None):
    """A repository-relative path typed or picked on the page -> (relative posix path, absolute path). Refuses paths outside the checkout."""
    text = str(text or "").strip().replace("\\", "/")
    if not text:
        raise DiscoveryError(f"{what} is required")
    p = os.path.abspath(os.path.join(ROOT, text))
    base = os.path.abspath(os.path.join(ROOT, under)) if under else ROOT
    if os.path.commonpath([p, base]) != base:
        raise DiscoveryError(f"{what} must be inside {rel(base) if under else 'the repository'}: {text!r}")
    if must_exist and not os.path.isfile(p):
        raise DiscoveryError(f"{what} {text!r} does not exist")
    return rel(p), p


def _json_files(patterns):
    out = []
    for pat in patterns:
        for p in sorted(glob.glob(os.path.join(ROOT, pat))):
            if os.path.isfile(p) and rel(p) not in out:
                out.append(rel(p))
    return out


def evidence_files():
    rows = []
    for f in _json_files(["runs/evidence*.json", "runs/*/evidence*.json", "runs/_lab/evidence/*.json"]):
        d = L.cached(os.path.join(ROOT, f), L.read_json) or {}
        refs = d.get("references") if isinstance(d.get("references"), list) else []
        # additive: the evidence source policy (the first reference: the run folder name and checkpoint), so the Model Library can list a model's evidence
        r0 = next((r for r in refs if isinstance(r, dict)), {})
        src_run = str(r0.get("run") or "").replace("\\", "/")
        rows.append({"file": f, "primary": d.get("primary"), "games": d.get("games"), "seed": d.get("seed"),
                     "references": [r.get("run") or r.get("name") for r in refs if isinstance(r, dict)],
                     "ranked": bool(d.get("objective_candidates")),
                     "source": {"run": src_run[len("runs/"):] if src_run.startswith("runs/") else src_run or None,
                                "checkpoint": r0.get("checkpoint")} if r0 else None})
    return rows


def objective_files():
    """Objective catalogue: configs/objectives/*.json (catalogue "standard"), configs/objectives/<catalogue>/*.json (optional further catalogues)
    and the objectives written from this page (runs/_lab/objectives, catalogue "lab")."""
    rows = []
    for f in _json_files([os.path.join(OBJECTIVE_DIR, "*.json"), os.path.join(OBJECTIVE_DIR, "*", "*.json"), os.path.join(LAB_OBJECTIVE_DIR, "*.json")]):
        d = L.cached(os.path.join(ROOT, f), L.read_json) or {}
        parts = f.split("/")
        catalogue = "lab" if f.startswith(LAB_OBJECTIVE_DIR.replace(os.sep, "/")) else (parts[2] if len(parts) > 3 else "standard")
        meta = d.get("catalogue") if isinstance(d.get("catalogue"), dict) else {}
        fits = [s for s in STRATEGIES if f.startswith(STRATEGIC_CATALOGUE + "/") and os.path.basename(f) in s[2]]
        strat = next((s for s in fits if s[1] == d.get("name")), fits[0] if fits else None)     # one file can express two strategies: prefer its own name
        rows.append({"file": f, "catalogue": catalogue, "name": d.get("name"), "situation": d.get("situation"), "metric": d.get("metric"),
                     "description": d.get("description"), "vocabulary": objective_vocabulary(d),
                     # additive: the whole statement, for the readable catalogue on the Discovery page
                     "weakness": d.get("weakness"), "rationale": d.get("rationale"), "min_effect": d.get("min_effect"), "min_coverage": d.get("min_coverage"),
                     "catalogue_meta": {k: meta.get(k) for k in ("id", "title", "sources", "statement")} if meta else None,
                     "strategy": {"name": strat[0], "grade": strat[3], "reading": strat[4]} if strat else None})
    return rows


def strategies():
    """The advanced strategies as discovery objectives: which objective statement and metric express each, and what the metric establishes."""
    from skillforge.predictive import strategic as S
    out = []
    for name, key, files, grade, reading in STRATEGIES:
        pairs = [{"situation": s, "metric": m} for s, m in S.STRATEGY_PAIRS.get(key, [])]
        out.append({"name": name, "key": key, "files": [f"{STRATEGIC_CATALOGUE}/{n}" for n in files if os.path.isfile(os.path.join(ROOT, STRATEGIC_CATALOGUE, n))],
                    "pairs": pairs, "grade": grade, "reading": reading,
                    "settings": [{"metric": p["metric"], **S.metric_settings(p["metric"])} for p in pairs[:1]]})
    return {"strategies": out, "requires": STRATEGY_REQUIRES,
            "metrics": {k: {"definition": v, **S.metric_settings(k)} for k, v in S.public_metrics().items()},
            "situations": dict(S.STRATEGIC_SITUATIONS)}


def knowledge_detail(name):
    """What a knowledge bundle gives each agent role: its include lines, token budget and the kinds of information they carry. Read from
    bundles.toml; the bundle's identifier and versioned contents are untouched."""
    import tomllib
    path = os.path.join(ROOT, "knowledge", "pacman", "bundles.toml")
    with open(path, "rb") as f:
        doc = tomllib.load(f)
    if name not in doc or name == "api":
        raise DiscoveryError(f"no knowledge bundle {name!r} in {rel(path)}", 404)
    b = doc[name]
    roles = {}
    for role in ("curriculum", "programmer", "critic"):
        r = b.get(role) or {}
        entries = list(r.get("include") or []) + list(r.get("tail") or [])
        cats = []
        for e in entries:
            c = next((label for prefix, label in KNOWLEDGE_CATEGORIES if e.startswith(prefix)), None)
            if c and c not in cats:
                cats.append(c)
        roles[role] = {"entries": entries, "budget_tokens": r.get("budget_tokens"), "provides": cats}
    info = KNOWLEDGE_INFO.get(name)
    return {"name": name, "legacy": bool(b.get("legacy")), "api_doc": b.get("api_doc") or (doc.get("api") or {}).get("doc"), "roles": roles,
            "capability_kind": info[0] if info else None, "research": bool(info and info[1]), "help": info[2] if info else "",
            "needs_large_context": name in ("K3", "K3R", "KP3", "KP3R"), "file": rel(path),
            "note": "K0 is the original prompts in skillforge/discovery/agents.py (frozen control): no bundle sections." if b.get("legacy") else None}


def _listed(file, rows, what):
    f = str(file or "").strip().replace("\\", "/")
    if f not in rows:
        raise DiscoveryError(f"{f!r} is not one of the {what} the Lab lists", 404)
    return os.path.join(ROOT, *f.split("/"))


def evidence_summary(file):
    """A readable digest of a failure-evidence file (skillforge.discovery.weakness): which policy, its weaknesses, and the ranked objectives."""
    d = L.read_json(_listed(file, [e["file"] for e in evidence_files()], "evidence files")) or {}
    pol = d.get("policies") or {}
    keep = ("games", "steps_per_game", "deaths_per_1000_steps", "pellets_per_1000_steps", "ghosts_eaten_per_1000_steps", "level_completion_rate",
            "first_death_step_median", "share_actions_onto_controller_danger_tile", "agreement_with_controller")
    return {"file": file, "primary": d.get("primary"), "games": d.get("games"), "seed": d.get("seed"), "references": d.get("references") or [],
            "policies": {n: {k: p.get(k) for k in keep} | {"death_contexts": p.get("death_contexts")} for n, p in pol.items()},
            "situations": d.get("situations") or {}, "death_shares": d.get("death_shares") or {}, "takeover": d.get("takeover"),
            "objective_candidates": (d.get("objective_candidates") or [])[:10], "examples": len(d.get("examples") or []),
            "note": "Measured from matched games; evidence never changes an acceptance requirement and is not an input to the evaluator."}


def research_view(file):
    """The contents of a research-findings file, as the curriculum agent receives it."""
    path = _listed(file, _json_files(["configs/research*.json", "runs/_lab/research/*.json"]), "research files")
    return {"file": file, "content": L.read_json(path)}


def objective_vocabulary(obj):
    """"original" (situation + metric tables), "strategic" (the strategic protocol's tables) or None: which configurations can pursue it."""
    from skillforge.discovery.schemas import SchemaError, navigation_vocabulary, parse_objective, strategic_vocabulary
    acc = {"min_effect_floor": 0.0, "min_coverage_floor": 0.0}
    for name, vocab in (("original", None), ("strategic", strategic_vocabulary), ("navigation", navigation_vocabulary)):
        try:
            parse_objective(json.dumps(obj), acc, vocab() if vocab else None)
            return name
        except (SchemaError, TypeError, ValueError, KeyError):
            continue
    return None


def navigation_measures():
    """Per navigation metric: horizon, floor, what it measures (behaviour or outcome proxy) and the shortcuts it guards against (the objective catalogue's help)."""
    from skillforge.predictive import navigation as nav
    return {k: {"horizon": v["horizon"], "floor": v["floor"], "measures": v["measures"], "shortcuts": v["shortcuts"],
                "situations": list(nav.NAV_COMPATIBLE[k])} for k, v in nav.NAV_METRICS.items()}


def objective_catalogues():
    """Folders of objective statements under configs/objectives (objective_policy = "catalogue"), each with its vocabulary."""
    out = []
    base = os.path.join(ROOT, OBJECTIVE_DIR)
    for n in sorted(os.listdir(base)) if os.path.isdir(base) else []:
        d = os.path.join(base, n)
        files = sorted(f for f in os.listdir(d) if f.endswith(".json")) if os.path.isdir(d) else []
        if not files:
            continue
        vocabs = {objective_vocabulary(L.cached(os.path.join(d, f), L.read_json) or {}) for f in files}
        out.append({"dir": rel(d), "files": len(files), "vocabulary": vocabs.pop() if len(vocabs) == 1 else "mixed"})
    return out


def protocol_info(cfg):
    """What a configuration's acceptance protocol measures, against what, how the candidate acts during evaluation, how that compares with
    Hybrid PPO's one-step execution, and which trained PPO policies it pins as references. Read from the resolved configuration."""
    kind = cfg["discovery"]["capability_kind"]
    key = "predictive_" + (cfg["predictive"].get("protocol") or "original") if kind == "predictive" else cfg["acceptance"]["mode"]
    p = dict(PROTOCOLS.get(key) or {"label": key, "family": "unknown", "measures": "", "baseline": "", "execution": ""})
    ev = cfg["evaluation"]
    if key == "specialist":
        commit = ev["specialist"]["gate_commit"]
    elif key in ("ppo_relative", "predictive_ppo_single_step", "predictive_ppo_option", "predictive_option_nav"):
        commit = ev["ppo_relative"]["gate_commit"]
    elif key == "predictive_strategic":
        commit = "20-30 (per metric)"
    elif key == "global":
        commit = "every applicable state"
    else:
        commit = 1
    outcome = {"objective": "protocol v1: game score and the objective's own progress", "reward": "protocol v2: survival, then pellets eaten"}.get(ev["ppo_relative"]["outcome"], "")
    p["execution"] = p["execution"].format(commit=commit)
    p["measures"] = p["measures"].format(outcome=outcome)
    p.update(key=key, commit=commit, single_step=commit == 1,
             hybrid_note=("Matches Hybrid PPO: one step per selection." if commit == 1 else
                          "Differs from Hybrid PPO, which executes a selected capability for one step at a time: an accepted capability's measured benefit "
                          "comes from a longer activation than a hybrid policy uses."))
    if key in ("predictive_ppo_option", "predictive_option_nav"):
        p["hybrid_note"] = (f"Option execution with durations {list(ev['ppo_relative']['commits'])} (gate {commit}): the execution of option-executing Hybrid PPO "
                            "(hybrid.max_option_steps > 1, the same option-v1 termination rules). A Hybrid PPO run must set its option length to the duration it "
                            "is meant to use; this evaluation shows forced execution, not what a trained policy will select.")
        p["single_step"] = False
    if key == "predictive_option_nav":
        p["measured_durations"] = list(ev["ppo_relative"]["commits"])
        p["screen_only"] = bool(ev["ppo_relative"].get("screen_only"))
    if key in ("ppo_relative", "predictive_ppo_single_step", "predictive_ppo_option", "predictive_option_nav"):
        p["references"] = [{k: r.get(k) for k in ("name", "run", "checkpoint", "sha256")} for r in ev["ppo_relative"]["references"]]
        p["references_note"] = ("The comparison policies are pinned in the configuration file (run, optional checkpoint, model sha256) and are part of its "
                                "protocol hash; another reference policy is a different protocol (a new configs/discovery_*.toml).")
    return p


# ---- prerequisites: what a configuration needs that is not part of the checkout -----------------------------------------------------------------

REFERENCE_PROTOCOLS = ("ppo_relative", "predictive_ppo_single_step", "predictive_ppo_option", "predictive_option_nav")
PREREQ_LINKS = {"train": ["Train a PPO model", "/experiments.html"], "runs": ["Trained runs", "/runs.html"], "models": ["Model Library", "/library.html"],
                "evidence": ["Generate failure evidence (Model Library: select a trained model, Analyze weaknesses)", "/library.html"],
                "research": ["configs/research_findings.example.json (the format)", "/discovery.html#evidence"]}
HOW_REFERENCE = ("This configuration compares every candidate with trained PPO reference policies, pinned by path{pinned}. Train the policy first "
                 "(Training), or import the model package it came from with its weights (Model Library). To use your own models instead, create a "
                 "configuration from this template under Reference configurations below: it is a new file with its own protocol hash, so this "
                 "file and its frozen protocols stay unchanged.")
PREREQ_LINKS["refconfigs"] = ["Create a configuration from your own models", "/discovery.html#refcfg"]


@functools.lru_cache(maxsize=64)
def _file_sha256(path, size, mtime):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def reference_status(ref):
    """One pinned PPO reference of a configuration: present, missing, or present with a different model file (never substituted)."""
    run = str(ref.get("run") or "")
    d = run if os.path.isabs(run) else os.path.join(ROOT, run)
    ck = ref.get("checkpoint")
    model = os.path.join(d, "model.zip") if ck is None else os.path.join(d, "checkpoints", f"model_{ck}_steps.zip")
    out = {"kind": "reference_model", "name": ref.get("name"), "path": run + (f" @ checkpoint {ck}" if ck is not None else ""), "pinned": bool(ref.get("sha256"))}
    if not os.path.isfile(model) or not os.path.isfile(os.path.join(d, "config.json")):
        missing = rel(model) if not os.path.isfile(model) else rel(os.path.join(d, "config.json"))
        return {**out, "ok": False, "status": "missing", "text": f"{missing} is not on this machine"}
    if ref.get("sha256"):
        st = os.stat(model)
        if _file_sha256(model, st.st_size, st.st_mtime) != ref["sha256"]:
            return {**out, "ok": False, "status": "mismatch",
                    "text": f"{rel(model)} is a different model from the one this configuration pins (sha256 {ref['sha256'][:12]}…); it is never used in its place"}
    return {**out, "ok": True, "status": "present", "text": f"{rel(model)} present" + (" and matches its pinned sha256" if ref.get("sha256") else "")}


def prerequisites(cfg):
    """What a resolved discovery configuration needs beyond the checkout itself. Mode-specific inputs (failure evidence, research findings,
    a human objective, a frozen protocol file) are checked by build() for the chosen approach."""
    kind = cfg["discovery"]["capability_kind"]
    key = "predictive_" + (cfg["predictive"].get("protocol") or "original") if kind == "predictive" else cfg["acceptance"]["mode"]
    items = []
    if key in REFERENCE_PROTOCOLS:
        refs = [r for r in cfg["evaluation"]["ppo_relative"]["references"] if isinstance(r, dict)]
        items = [reference_status(r) for r in refs]
    missing = [i for i in items if not i["ok"]]
    pinned = any(i["pinned"] for i in items)
    if not items:
        status, label = "ready", "Ready to run: needs only a local LLM"
    elif not missing:
        status, label = "ready", "Ready to run: its PPO reference models are present"
    elif pinned:
        status, label = "legacy", "Research protocol: its pinned PPO reference models are not on this machine"
    else:
        status, label = "needs_reference", "Needs trained PPO reference models"
    return {"status": status, "ready": not missing, "label": label, "protocol": key, "items": items,
            "how": HOW_REFERENCE.format(pinned=" and model sha256" if pinned else "") if missing else None,
            "links": [PREREQ_LINKS["refconfigs"], PREREQ_LINKS["train"], PREREQ_LINKS["models"]] if missing else [],
            "mode_inputs": {"failure": {"needs": "a failure-evidence file measured from a trained PPO run", "link": PREREQ_LINKS["evidence"]},
                            "knowledge": {"needs": "a research-findings file", "link": PREREQ_LINKS["research"]},
                            "combined": {"needs": "a research bundle (K3R, KP3R, KP4R) or a research-findings file", "link": PREREQ_LINKS["research"]}}}


def presets():
    """The discovery configuration files (configs/discovery*.toml), each with the defaults the form shows for it."""
    dcfg = _dcfg()
    out = []
    for f in _json_files([PRESET_GLOB]):
        try:
            cfg = dcfg.load(os.path.join(ROOT, f), [])
        except (dcfg.DiscoveryConfigError, ValueError, OSError) as e:
            out.append({"file": f, "error": f"{type(e).__name__}: {e}"})
            continue
        d = cfg["discovery"]
        with open(os.path.join(ROOT, f), encoding="utf-8") as fh:
            first = next((ln.lstrip("# ").strip() for ln in fh if ln.startswith("#")), "")
        kind = d["capability_kind"]
        from skillforge.discovery.schemas import vocabulary_for
        out.append({"file": f, "label": first[:160], "capability_kind": kind, "error": None, "description": PRESET_INFO.get(f) or first[:160],
                    "acceptance": "predictive_" + (cfg["predictive"].get("protocol") or "original") if kind == "predictive" else cfg["acceptance"]["mode"],
                    "strategic_vocabulary": (vocabulary_for(cfg) or {}).get("name") == "strategic",
                    "vocabulary": {"strategic": "strategic", "option_nav": "navigation"}.get((vocabulary_for(cfg) or {}).get("name"), "original"),
                    "protocol": protocol_info(cfg), "prerequisites": prerequisites(cfg), "defaults": {
            "model": cfg["llm"]["model"], "knowledge": d["knowledge"], "search": d["search"], "sampling_budget": d["sampling_budget"],
            "shortlist": d["shortlist"], "max_revisions": d["max_revisions"], "proposals_per_revision": d["proposals_per_revision"],
            "optimize_parameters": d["optimize_parameters"], "optimizer_total_evaluations": d["optimizer_total_evaluations"],
            "library": cfg["predictive"]["library"] if kind == "predictive" else d["library"], "backend": d["backend"],
            "max_objectives": d["max_objectives"], "runtime_repair": bool(d.get("runtime_repair")), "objective_catalogue": d.get("objective_catalogue"),
            "acceptance_mode": "predictive_dev" if kind == "predictive" else cfg["acceptance"]["mode"],
            "min_effect_floor": cfg["acceptance"]["min_effect_floor"], "min_coverage_floor": cfg["acceptance"]["min_coverage_floor"],
            **{f["key"]: _cfg_value(cfg, f["path"]) for f in BUDGET_FIELDS}}})
    return out


def crewai_available():
    """Whether the optional CrewAI backend can be imported (not cached: installing it while the Lab runs takes effect)."""
    import importlib.util
    return importlib.util.find_spec("crewai") is not None


@functools.lru_cache(maxsize=1)
def native_snapshots():
    """Whether this checkout's native core exports the snapshot functions predictive runs need (read without starting a game)."""
    try:
        from pacman_gym import env as pgenv
        lib, path, tmpdir = pgenv._load_lib()
        ok = bool(getattr(lib, "has_snapshots", False))
        pgenv._release(lib._handle, path, tmpdir)
        return ok
    except Exception:
        return False


def models(cfg):
    """Installed Ollama models ({available, models, error}); read only, nothing is pulled or loaded."""
    from skillforge.discovery.llm import OllamaProvider
    try:
        names = OllamaProvider().models(_dcfg().agent_settings(cfg, "programmer"))
        return {"available": True, "endpoint": cfg["llm"]["endpoint"], "models": sorted(names), "error": None}
    except (OSError, ValueError) as e:
        return {"available": False, "endpoint": cfg["llm"]["endpoint"], "models": [], "error": f"{type(e).__name__}: {e}"}


def llm_status():
    """Whether the configured Ollama endpoint answers and has the configured model (for the Lab's status bar). Read only, like models()."""
    cfg = _dcfg().load(None, [])
    m = models(cfg)
    want = _dcfg().agent_settings(cfg, "programmer")["model"]      # the model discovery's programmer agent uses (the one models() asks with)
    installed = bool(want) and (want in m["models"] or f"{want}:latest" in m["models"])
    # an empty model is normal: configs/discovery.toml leaves it to the Discovery form, which picks one of the installed models
    return {"available": m["available"], "endpoint": m["endpoint"], "model": want or None, "model_installed": installed,
            "installed_models": len(m["models"]), "error": m["error"]}


def options(check_models=True):
    """Everything the form offers, from the discovery package itself."""
    dcfg = _dcfg()
    from skillforge.discovery import knowledge, schemas
    cfg = dcfg.load(None, [])
    d = cfg["discovery"]
    snaps = native_snapshots()
    types = [{"key": k, **v, "available": k != "predictive" or snaps,
              "unavailable_reason": None if k != "predictive" or snaps else "this checkout's native core has no snapshot support: python pacman_gym/build.py"}
             for k, v in CAPABILITY_TYPES.items()]
    names = knowledge.bundle_names(d["knowledge_dir"])
    sv = schemas.strategic_vocabulary()
    return {
        "modes": [{"key": k, **v, "inputs": sorted(MODE_INPUTS[k]), "research": k in RESEARCH_MODES, "several_objectives": k in OBJECTIVE_MODES,
                   "agents": MODE_AGENTS[k]} for k, v in MODES.items()],
        "strategies": strategies(),
        "capability_types": types,
        "knowledge": names, "search": ["independent", "refine"], "backends": ["direct", "crewai"],
        "backend_available": {"direct": True, "crewai": crewai_available()},
        "knowledge_info": {k: {"capability_kind": KNOWLEDGE_INFO[k][0], "research": KNOWLEDGE_INFO[k][1], "help": KNOWLEDGE_INFO[k][2]} if k in KNOWLEDGE_INFO
                           else {"capability_kind": None, "research": False, "help": ""} for k in names},
        "catalogues": objective_catalogues(), "protocol_files": _json_files(["runs/protocol_*.json"]),
        "search_help": {"independent": "Independent samples from one prompt, the best few fully evaluated (candidate and evaluation budgets).",
                        "refine": "Critic refinement: each round revises the best candidate after evaluator and critic feedback."},
        "backend_help": {"direct": "Direct calls to Ollama (fastest, fewest moving parts).", "crewai": "The CrewAI agent framework around the same models."},
        "strategic": {"situations": sv["situations"], "metrics": sv["metrics"], "compatible": {k: list(v) for k, v in sv["compatible"].items()}},
        "navigation": (lambda nv: {"situations": nv["situations"], "metrics": nv["metrics"], "compatible": {k: list(v) for k, v in nv["compatible"].items()},
                                   "measures": navigation_measures()})(schemas.navigation_vocabulary()),
        "situations": schemas.SITUATIONS, "metrics": schemas.METRICS, "compatible": schemas.COMPATIBLE,
        "presets": presets(), "default_preset": DEFAULT_PRESET,
        "budget_fields": [{k: v for k, v in f.items() if k != "path"} | {"setting": f["path"]} for f in BUDGET_FIELDS],
        "budget_presets": BUDGET_PRESETS, "curriculum_modes": list(CURRICULUM_MODES),
        "evidence": evidence_files(), "objectives": objective_files(),
        "research": _json_files(["configs/research*.json", "runs/_lab/research/*.json"]),
        "llm": models(cfg) if check_models else None,
        "config_file": rel(dcfg.DEFAULT_PATH),
    }


@functools.lru_cache(maxsize=64)
def _bundle_content_cached(knowledge, mtime):
    import tomllib
    with open(os.path.join(ROOT, "knowledge", "pacman", "bundles.toml"), "rb") as f:
        b = tomllib.load(f).get(knowledge)
    if not isinstance(b, dict) or b.get("legacy"):
        return {}
    prog = b.get("programmer") or {}
    entries = list(prog.get("include") or []) + list(prog.get("tail") or [])
    return {"predictive_reply": any(e.startswith("predictive.md#Predictive reply") for e in entries),
            "predictive_format": any(e.startswith("predictive.md#Predictive capabilities") for e in entries),
            "parameters": any(e.startswith("parameters.md#") for e in entries),
            "reliability": any(e.startswith("reliability.md#") for e in entries),
            "research": any(e.startswith("research.md#") for e in entries + list((b.get("curriculum") or {}).get("include") or [])),
            "mechanics": any(e.startswith("mechanics.md#") for e in entries)}


def bundle_content(knowledge):
    """What a knowledge bundle's programmer prompt contains (from bundles.toml): the basis of the form's bundle warnings."""
    try:
        return _bundle_content_cached(str(knowledge), os.path.getmtime(os.path.join(ROOT, "knowledge", "pacman", "bundles.toml")))
    except OSError:
        return {}


def _toml(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    return json.dumps(str(v))


def _int(spec, key, label, minimum, errors):
    try:
        v = int(str(spec.get(key, "")).strip())
    except ValueError:
        errors.append(f"{label} must be a whole number >= {minimum}")
        return None
    if v < minimum:
        errors.append(f"{label} must be >= {minimum}")
        return None
    return v


def human_objective(spec, acceptance, vocabulary=None):
    """The objective typed on the page, validated by the same parser the curriculum agent's replies go through (with the configuration's
    objective vocabulary). Returns (dict, problems)."""
    from skillforge.discovery.schemas import SchemaError, parse_objective
    o = spec.get("objective") or {}
    data = {k: o.get(k) for k in ("name", "description", "weakness", "situation", "metric", "rationale")}
    for k in ("min_effect", "min_coverage"):
        try:
            data[k] = float(o.get(k))
        except (TypeError, ValueError):
            data[k] = None
    data["rationale"] = data["rationale"] or "Human-directed objective entered in the SkillForge Lab."
    try:
        parse_objective(json.dumps(data), acceptance, vocabulary)
    except SchemaError as e:
        return data, list(e.problems)
    return data, []


def build(spec):
    """Form -> discovery command. Returns {ok, errors, warnings, args, command, sets, mode, ...}; never writes anything."""
    dcfg = _dcfg()
    errors, warnings, sets, extra = [], [], [], []
    mode = str(spec.get("mode", ""))
    if mode not in MODES:
        return {"ok": False, "errors": [f"mode must be one of {', '.join(MODES)}"], "warnings": []}
    kind = str(spec.get("capability_type") or "reactive")
    if kind not in CAPABILITY_TYPES:
        return {"ok": False, "errors": [f"capability type must be one of {', '.join(CAPABILITY_TYPES)}"], "warnings": []}
    try:
        preset_rel, preset_abs = repo_file(spec.get("config") or DEFAULT_PRESET[kind], "configuration file", under="configs")
    except DiscoveryError as e:
        return {"ok": False, "errors": [str(e)], "warnings": []}
    if not re.fullmatch(r"configs/discovery[A-Za-z0-9_-]*\.toml", preset_rel):
        return {"ok": False, "errors": [f"the configuration must be one of the {PRESET_GLOB} files, not {preset_rel}"], "warnings": []}
    try:
        base = dcfg.load(preset_abs, [])
    except (dcfg.DiscoveryConfigError, ValueError) as e:
        return {"ok": False, "errors": [f"ConfigError in {preset_rel}: {e}"], "warnings": []}
    bd = base["discovery"]

    def put(key, value):
        section, _, name = key.partition(".")
        cur = base[section]
        for part in name.split("."):
            cur = cur.get(part) if isinstance(cur, dict) else None
        if cur != value:
            sets.append(f"{key}={_toml(value)}")

    put("discovery.capability_kind", kind)
    model = str(spec.get("model", "")).strip()
    if not model:
        errors.append("choose an LLM model (llm.model)")
    elif not re.fullmatch(r"[A-Za-z0-9._:/-]{1,120}", model):
        errors.append("the model name may use letters, digits and . _ : / - only")
    else:
        put("llm.model", model)
    knowledge = str(spec.get("knowledge") or bd["knowledge"])
    put("discovery.knowledge", knowledge)
    search = str(spec.get("search") or bd["search"])
    put("discovery.search", search)
    if search == "independent":
        v = _int(spec, "sampling_budget", "candidate budget", 1, errors)
        if v is not None:
            put("discovery.sampling_budget", v)
        v = _int(spec, "shortlist", "evaluation budget", 1, errors)
        if v is not None:
            put("discovery.shortlist", v)
    else:
        v = _int(spec, "max_revisions", "revision rounds", 0, errors)
        if v is not None:
            put("discovery.max_revisions", v)
        v = _int(spec, "proposals_per_revision", "proposals per round", 1, errors)
        if v is not None:
            put("discovery.proposals_per_revision", v)
    optimize = bool(spec.get("optimize_parameters"))
    put("discovery.optimize_parameters", optimize)
    if optimize:
        if search != "independent":
            errors.append("parameter optimisation is part of independent sampling (discovery.search = independent)")
        v = _int(spec, "optimizer_total_evaluations", "optimisation budget", 1, errors)
        if v is not None:
            put("discovery.optimizer_total_evaluations", v)
    # the other budgets (BUDGET_FIELDS): read only when the form sends them and they apply to this search and approach; otherwise the preset's value stands
    for f in BUDGET_FIELDS:
        raw = spec.get(f["key"])
        if f.get("required") or f["key"] not in spec or raw is None or str(raw).strip() == "" or not _field_applies(f, search, optimize, mode):
            continue
        if f["kind"] == "int":
            v = _int(spec, f["key"], f["label"], f["minimum"], errors)
            if v is not None:
                put(f["path"], v)
        elif f["kind"] == "bool":
            if isinstance(raw, bool) or str(raw).strip().lower() in ("true", "false"):
                put(f["path"], raw if isinstance(raw, bool) else str(raw).strip().lower() == "true")
            else:
                errors.append(f"{f['label']} must be true or false")
        elif str(raw) in f["choices"]:
            put(f["path"], str(raw))
        else:
            errors.append(f"{f['label']} must be one of {', '.join(f['choices'])}")
    backend = str(spec.get("backend") or bd["backend"])
    if backend == "crewai" and not crewai_available():           # the optional dependency (requirements-discovery.txt) is not installed
        if spec.get("backend"):
            errors.append("the CrewAI backend is not installed here (pip install -r requirements-discovery.txt); choose the direct backend "
                          "(same prompts, same provider)")
        else:
            backend = "direct"
            warnings.append(f"{preset_rel} uses the CrewAI backend, which is not installed here: the run uses the direct backend "
                            "(same prompts, same provider)")
    put("discovery.backend", backend)
    lib_key = "predictive.library" if kind == "predictive" else "discovery.library"
    library = str(spec.get("library") or (base["predictive"]["library"] if kind == "predictive" else bd["library"])).strip().replace("\\", "/")
    try:
        lib_rel, lib_abs = repo_file(library, "target library", must_exist=False, under="runs")
        put(lib_key, lib_rel)
        index = L.cached(os.path.join(lib_abs, "library.json"), L.read_json)
        origins = {s.get("origin") for s in (index or {}).get("skills") or [] if isinstance(s, dict)}
        hand_written = origins & {"human_reference", "diagnostic"}
        if hand_written:                          # origins never share a directory (skillforge/predictive/library.py, skillforge/skills/diagnostic.py)
            errors.append(f"{lib_rel} holds hand-written capabilities ({', '.join(sorted(hand_written))}); discovered capabilities go to a library of their own")
        elif kind == "reactive" and origins & {"llm_predictive", "mock_predictive"}:
            errors.append(f"{lib_rel} is a predictive library; reactive skills go to a reactive library")
    except DiscoveryError as e:
        errors.append(str(e))
        lib_rel = None

    evidence = str(spec.get("evidence", "")).strip()
    research = str(spec.get("research", "")).strip()
    objective_file = str(spec.get("objective_file", "")).strip()
    catalogue = str(spec.get("objective_catalogue", "")).strip().replace("\\", "/")
    wants = MODE_INPUTS[mode]
    inline = "objective" in wants and not objective_file and bool(spec.get("objective"))
    # inputs that do not belong to the mode are refused, not ignored: a human strategy must never reach an autonomous run
    stray = {"evidence": evidence and "evidence" not in wants, "research findings": research and "research" not in wants,
             "objective": (objective_file or spec.get("objective")) and "objective" not in wants,
             "an objective catalogue": catalogue and "catalogue" not in wants}
    for what, bad in stray.items():
        if bad:
            errors.append(f"{MODES[mode]['label']} discovery does not take {what}; clear it or choose another mode")
    info = KNOWLEDGE_INFO.get(knowledge)
    if info is not None:
        if info[0] != kind:
            errors.append(f"knowledge bundle {knowledge} is for {info[0]} capabilities; choose a "
                          f"{'KP, KP3 or KP3R' if kind == 'predictive' else 'K0-K3R'} bundle for {kind} capabilities")
        if info[1] and mode not in RESEARCH_MODES:
            errors.append(f"knowledge bundle {knowledge} carries human gameplay research; use it with the knowledge-guided or combined approach "
                          f"(or choose {knowledge[:-1]}): {MODES[mode]['label']} discovery must not receive research")
    if mode == "combined" and not research and not (info and info[1]):
        errors.append("combined discovery needs human research: a research bundle (K3R, KP3R) and/or a research-findings file")
    if mode in OBJECTIVE_MODES and str(spec.get("max_objectives") or "").strip():
        v = _int(spec, "max_objectives", "objectives per run", 1, errors)
        if v is not None:
            put("discovery.max_objectives", v)
    if "runtime_repair" in spec:
        if spec.get("runtime_repair") and search != "independent":
            errors.append("runtime repair is part of independent sampling (discovery.search = independent)")
        put("discovery.runtime_repair", bool(spec.get("runtime_repair")))
    from skillforge.discovery.schemas import vocabulary_for as _vocab_for
    strategic_preset = _vocab_for(base) is not None
    if mode != "failure" and (bd.get("evidence") or bd.get("objective_policy") == "evidence"):
        # a preset written for failure-driven runs (the PPO-relative ones name an evidence file) must not give evidence to another approach:
        # the agents get exactly what the chosen methodology says
        put("discovery.evidence", "")
        if mode != "catalogue":
            put("discovery.objective_policy", "free")
        warnings.append(f"{preset_rel} names failure evidence for failure-driven runs; {MODES[mode]['label']} discovery does not receive it, so the "
                        "command clears discovery.evidence" + ("" if mode == "catalogue" else " and sets objective_policy = free"))
    if mode == "failure":
        try:
            ev_rel, _ = repo_file(evidence, "evidence file")
            put("discovery.evidence", ev_rel)
            # the evidence ranking covers the original one-step metrics only; with the strategic protocol the curriculum receives the evidence
            # and chooses freely (skillforge.discovery.config: "use free (with discovery.evidence for failure-driven runs)")
            put("discovery.objective_policy", "free" if strategic_preset else "evidence")
            if strategic_preset:
                warnings.append("strategic protocol: the curriculum agent receives the failure evidence but is not restricted to its ranked objectives "
                                "(the ranking covers the original one-step metrics only)")
        except DiscoveryError as e:
            errors.append(str(e) + " (generate one with Analyze weaknesses in the Model Library)")
    if mode == "knowledge" or (mode == "combined" and research):
        try:
            r_rel, _ = repo_file(research, "research-findings file")
            extra += ["--research", r_rel]
        except DiscoveryError as e:
            errors.append(str(e))
    from skillforge.discovery.schemas import SchemaError, parse_objective, vocabulary_for
    try:
        vocab = vocabulary_for(dcfg.load(preset_abs, sets))
    except (dcfg.DiscoveryConfigError, ValueError, KeyError):
        vocab = None
    vocab_name = "strategic" if vocab is not None else "original (situation + metric)"

    def check_objective(obj, where):
        try:
            parse_objective(json.dumps(obj), base["acceptance"], vocab)
            return True
        except (SchemaError, TypeError, ValueError) as e:
            errors.append(f"{where} does not fit this configuration's {vocab_name} objective vocabulary: " + "; ".join(getattr(e, "problems", [str(e)])[:3]))
            return False

    catalogue_size = None
    if mode == "catalogue":
        try:
            if not catalogue:
                raise DiscoveryError("choose an objective catalogue (a folder under configs/objectives)")
            c_abs = os.path.abspath(os.path.join(ROOT, catalogue))
            base_dir = os.path.abspath(os.path.join(ROOT, OBJECTIVE_DIR))
            if os.path.commonpath([c_abs, base_dir]) != base_dir or not os.path.isdir(c_abs):
                raise DiscoveryError(f"the objective catalogue must be a folder under {OBJECTIVE_DIR.replace(os.sep, '/')}: {catalogue!r}")
            files = sorted(n for n in os.listdir(c_abs) if n.endswith(".json"))
            catalogue_size = len(files)
            if not files:
                raise DiscoveryError(f"{rel(c_abs)} holds no objective files")
            bad = []
            for n in files:
                o = L.cached(os.path.join(c_abs, n), L.read_json)
                try:
                    parse_objective(json.dumps(o), base["acceptance"], vocab)
                except (SchemaError, TypeError, ValueError):
                    bad.append(n)
            if bad:
                errors.append(f"{len(bad)} of {len(files)} objectives in {rel(c_abs)} do not fit this configuration's {vocab_name} vocabulary "
                              f"({', '.join(bad[:4])}{' …' if len(bad) > 4 else ''}); choose a matching catalogue or configuration")
            put("discovery.objective_policy", "catalogue")
            put("discovery.objective_catalogue", rel(c_abs))
        except DiscoveryError as e:
            errors.append(str(e))
    protocol_file = str(spec.get("protocol_file", "")).strip()
    if protocol_file:
        if kind == "predictive":
            errors.append("a frozen protocol file applies to reactive acceptance protocols; predictive tiers record their own protocol")
        else:
            try:
                p_rel, p_abs = repo_file(protocol_file, "frozen protocol file", under="runs")
                frozen = L.cached(p_abs, L.read_json) or {}
                from skillforge.discovery.evaluator import EVALUATOR_VERSION
                now = dcfg.protocol_hash(dcfg.load(preset_abs, sets), EVALUATOR_VERSION)
                if frozen.get("protocol_hash") != now:
                    errors.append(f"{p_rel} freezes protocol {frozen.get('protocol_hash')}, but these settings give {now}: the run would be refused; "
                                  "choose the configuration it was frozen from")
                else:
                    extra += ["--protocol", p_rel]
            except DiscoveryError as e:
                errors.append(str(e))
            except (dcfg.DiscoveryConfigError, ValueError, KeyError):
                pass                                                 # reported by the final validation below
    objective = None
    if mode in ("human", "combined"):
        if objective_file:
            try:
                o_rel, o_abs = repo_file(objective_file, "objective file")
                extra += ["--objective-file", o_rel]
                objective = L.cached(o_abs, L.read_json)
                check_objective(objective, o_rel)
            except DiscoveryError as e:
                errors.append(str(e))
        elif inline:
            objective, problems = human_objective(spec, base["acceptance"], vocab)
            errors += [f"objective: {p}" for p in problems]
            if objective.get("name") and not problems:
                extra += ["--objective-file", objective_path(objective["name"])]
        else:
            errors.append("a human-directed run needs an objective: pick a file or fill in the objective")

    budget = prereq = None
    try:
        resolved = dcfg.load(preset_abs, sets)                      # the discovery package's own validation of every key
        budget = budget_estimate(resolved, mode, catalogue_size)    # from the configuration the run itself will load
        prereq = prerequisites(resolved)
        for i in prereq["items"]:
            if not i["ok"]:                                         # a run would stop at its first evaluation: never report it as ready
                errors.append(f"PPO reference {i['name']} ({i['path']}): {i['text']}. Train or import it first, or use a configuration that "
                              "names your own reference (see Prerequisites)")
    except (dcfg.DiscoveryConfigError, ValueError, KeyError) as e:
        errors.insert(0, f"ConfigError: {e}")
    # bundle warnings from what the bundle CONTAINS (knowledge/pacman/bundles.toml), not from its name
    content = bundle_content(knowledge)
    if optimize and not content.get("parameters"):
        warnings.append(f"parameter optimisation only changes candidates that declare PARAM_* constants; {knowledge} does not describe them "
                        "(bundles with parameters.md#Tunable parameters or the required declaration do)")
    if kind == "predictive" and content and not content.get("predictive_reply"):
        warnings.append(f"{knowledge} does not describe the predictive reply format (predictive.md#Predictive reply); a KP bundle does "
                        "(docs/PREDICTIVE_CAPABILITY_DEVELOPMENT.md)")
    if kind == "predictive" and not native_snapshots():
        errors.append("predictive runs need a native core with snapshot support; build this checkout's core: python pacman_gym/build.py")
    args = ["-m", "skillforge.discovery", "run"] + (["--config", preset_rel] if preset_rel != DEFAULT_PRESET["reactive"] else [])
    for s in sets:
        args += ["--set", s]
    args += extra
    name = f"{kind}_{mode}_{knowledge}_{time.strftime('%Y%m%d-%H%M%S')}"
    return {"ok": not errors, "errors": errors, "warnings": warnings, "sets": sets, "args": args, "mode": mode, "name": name,
            "capability_kind": kind, "config": preset_rel, "library": lib_rel, "objective": objective, "objective_to_write": objective if inline and not errors else None,
            "budget": budget, "prerequisites": prereq}


def objective_path(name):
    return f"{LAB_OBJECTIVE_DIR.replace(os.sep, '/')}/{name}.json"


def write_objective(objective):
    """Write a form objective under runs/_lab/objectives/ (never overwrites a different objective of the same name)."""
    path = os.path.join(ROOT, *objective_path(objective["name"]).split("/"))
    if os.path.exists(path):
        if L.cached(path, L.read_json) == objective:
            return path
        raise DiscoveryError(f"{rel(path)} already holds a different objective; choose another objective name", 409)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(objective, f, indent=1, sort_keys=True)
    return path


def evidence_plan(spec):
    """Form -> `discovery evidence` command: measured failures of a trained PPO run (plays games; no LLM)."""
    run = str(spec.get("run", "")).strip()
    if not RUN_RE.match(run):
        raise DiscoveryError(f"{run!r} is not a run name (a folder directly under runs/)")
    cfg = L.read_json(os.path.join(L.RUNS_DIR, run, "config.json")) if os.path.isfile(os.path.join(L.RUNS_DIR, run, "config.json")) else None
    if isinstance(cfg, dict) and (cfg.get("hybrid") or {}).get("manifest"):
        raise DiscoveryError(f"runs/{run} is a Hybrid PPO run; failure evidence is measured from a Standard PPO policy (five actions)")
    ck = spec.get("checkpoint")
    ck = None if ck in (None, "", "final") else str(ck).strip()
    if ck is not None:
        if not ck.isdigit() or not os.path.isfile(os.path.join(L.RUNS_DIR, run, "checkpoints", f"model_{int(ck)}_steps.zip")):
            raise DiscoveryError(f"runs/{run} has no checkpoint at {ck} steps")
        ck = int(ck)
    elif not os.path.isfile(os.path.join(L.RUNS_DIR, run, "model.zip")):
        raise DiscoveryError(f"runs/{run}/model.zip does not exist; choose a finished PPO run or one of its checkpoints")
    out = str(spec.get("out") or f"runs/_lab/evidence/evidence_{run}{f'_{ck}' if ck is not None else ''}.json").strip()
    out_rel, out_abs = repo_file(out, "evidence output", must_exist=False, under="runs")
    if os.path.exists(out_abs):
        raise DiscoveryError(f"{out_rel} exists and is never overwritten; choose another output name", 409)
    try:
        games = int(spec.get("games") or 40)
    except ValueError:
        raise DiscoveryError("games must be a whole number")
    if not 1 <= games <= 1000:
        raise DiscoveryError("games must be between 1 and 1000")
    ref = f'[{{name = "ppo", run = "runs/{run}"' + (f", checkpoint = {ck}" if ck is not None else "") + "}]"
    args = ["-m", "skillforge.discovery", "evidence", "--set", f"evaluation.ppo_relative.references={ref}",
            "--out", out_rel, "--games", str(games)]
    dcfg = _dcfg()
    try:
        dcfg.load(None, [f"evaluation.ppo_relative.references={ref}"])
    except (dcfg.DiscoveryConfigError, ValueError) as e:
        raise DiscoveryError(f"ConfigError: {e}")
    return {"tool": "evidence", "run": run, "checkpoint": ck, "out": out_rel, "args": args, "games": games, "name": run,
            "role": "failure evidence: the policy plays matched games with the controller; its deaths, weaknesses and a ranked list of objectives "
                    "are written for failure-driven discovery (no LLM, no acceptance decision)"}


def _library_origins(lib_abs):
    index = L.cached(os.path.join(lib_abs, "library.json"), L.read_json)
    return {s.get("origin") for s in (index or {}).get("skills") or [] if isinstance(s, dict)} - {None}


def references_plan(spec):
    """Form -> `discovery predictive-references`: the hand-written predictive reference capabilities and their manifest, written into a
    predictive library of their own (no LLM, no games played)."""
    from skillforge.predictive import reference
    lib_rel, lib_abs = repo_file(spec.get("library") or "runs/predictive_library", "reference library", must_exist=False, under="runs")
    if _library_origins(lib_abs) - {"human_reference"}:
        raise DiscoveryError(f"{lib_rel} already holds capabilities of another origin; human references need a library of their own")
    names = [str(n) for n in spec.get("names") or []]
    bad = [n for n in names if n not in reference.SOURCES]
    if bad:
        raise DiscoveryError(f"unknown reference capabilities {bad}; choose from {sorted(reference.SOURCES)}")
    args = ["-m", "skillforge.discovery", "predictive-references", "--library", lib_rel] + (["--names", *names] if names else [])
    return {"tool": "references", "library": lib_rel, "args": args, "name": os.path.basename(lib_rel), "out": lib_rel}


def manifest_plan(spec):
    """Form -> `discovery library snapshot`: freeze a manifest of a library's capabilities for hybrid PPO. A predictive manifest holds one
    origin only (the CLI refuses a mix); a reactive one is the library's production snapshot."""
    lib_rel, lib_abs = repo_file(spec.get("library"), "library", must_exist=False, under="runs")
    if not os.path.isfile(os.path.join(lib_abs, "library.json")):
        raise DiscoveryError(f"{lib_rel} is not a skill library (no library.json)")
    origins = _library_origins(lib_abs)
    predictive = bool(origins & {"human_reference", "llm_predictive", "mock_predictive"})
    args = ["-m", "skillforge.discovery", "library", "snapshot", "--library", lib_rel]
    if predictive:
        origin = str(spec.get("origin") or (next(iter(origins)) if len(origins) == 1 else ""))
        if origin not in origins:
            raise DiscoveryError(f"{lib_rel} holds capabilities of {sorted(origins)}; choose one origin for the manifest")
        args = args[:3] + ["--config", DEFAULT_PRESET["predictive"]] + args[3:] + ["--origin", origin]
    elif not origins:
        raise DiscoveryError(f"{lib_rel} has no capabilities to freeze")
    return {"tool": "manifest", "library": lib_rel, "args": args, "name": os.path.basename(lib_rel), "out": f"{lib_rel}/manifests",
            "capability_kind": "predictive" if predictive else "reactive"}


TOOLS = {"evidence": evidence_plan, "references": references_plan, "manifest": manifest_plan}


def tool_plan(spec):
    tool = str(spec.get("tool") or "evidence")
    if tool not in TOOLS:
        raise DiscoveryError(f"tool must be one of {', '.join(TOOLS)}")
    return TOOLS[tool](spec)


def libraries(runs_dir=None):
    """Skill libraries under runs/ (reactive and predictive), for the manifest form."""
    from lab import skills as skills_mod
    out = []
    for d in skills_mod.Catalogue(runs_dir=runs_dir).scan()["libraries"]:
        origins = sorted(_library_origins(d))
        out.append({"library": rel(d), "origins": origins, "bundled": os.path.relpath(d, ROOT).replace(os.sep, "/").startswith("capabilities/"),   # bundled = tracked and read-only: never a target

                    "capability_kind": "predictive" if set(origins) & {"human_reference", "llm_predictive", "mock_predictive"} else "reactive"})
    return out


# ---- progress and results, read from the records a discovery run writes --------------------------------------------------------------------------

STAGES = [("starting", "Starting"), ("objective", "Objective"), ("generating", "Generating candidates"), ("evaluating", "Evaluating"),
          ("shortlist", "Full evaluation of the shortlist"), ("optimising", "Parameter optimisation"), ("finished", "Finished")]
STAGE_OF = {"objective": "objective", "duplicate_objective": "objective", "malformed_response": "generating", "duplicate_candidate": "generating",
            "unreadable_sample": "generating", "behaviour_duplicate": "evaluating", "evaluated": "evaluating", "shortlisted": "shortlist",
            "parameters_chosen": "optimising", "finished": "finished"}


def read_events(path, limit=5000):
    out = []
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    out.append(json.loads(line))
                except ValueError:
                    continue
                if len(out) >= limit:
                    break
    except OSError:
        pass
    return out


def methodology_of(run, cfg):
    """Which of the six methodologies a recorded run used, from what it recorded (objective source, input class, evidence)."""
    d = cfg.get("discovery") or {}
    src, ic = run.get("objective_source"), str(run.get("input_class") or "")
    research = "research" in ic or bool(run.get("research_inputs"))
    if src == "catalogue":
        return "catalogue"
    if src == "fixed":
        return "combined" if research else "human"
    if d.get("evidence"):
        return "failure"
    return "knowledge" if research else "autonomous" if src else None


def run_summary(run, cfg):
    """Methodology, protocol and reference policies of a recorded run (additive fields for the run list and detail)."""
    kind = (cfg.get("discovery") or {}).get("capability_kind") or "reactive"
    key = ("predictive_" + ((cfg.get("predictive") or {}).get("protocol") or "original")) if kind == "predictive" else (cfg.get("acceptance") or {}).get("mode")
    refs = (((cfg.get("evaluation") or {}).get("ppo_relative") or {}).get("references") or []) if key in ("ppo_relative", "predictive_ppo_single_step", "predictive_ppo_option") else []
    m = methodology_of(run, cfg)
    return {"methodology": m, "methodology_label": MODES.get(m, {}).get("label") if m else None, "input_class": run.get("input_class"),
            "protocol": key, "protocol_label": (PROTOCOLS.get(key) or {}).get("label") or key,
            "reference_policies": [f"{r.get('name')} ({r.get('run')}{', checkpoint ' + str(r['checkpoint']) if r.get('checkpoint') else ''})" for r in refs if isinstance(r, dict)],
            "research_inputs": bool(run.get("research_inputs")), "knowledge_sources": run.get("knowledge_sources") or []}


def candidate_rows(run_dir, runs_dir=None, limit=400):
    """Every candidate directory of a run with its outcome, the stage it reached, failed requirements and the Skills-catalogue id that opens
    its source, evaluation and refinement history (cand:<run under runs/>:<candidate>)."""
    from lab import skills as skills_mod
    base = os.path.abspath(runs_dir or L.RUNS_DIR)
    run_rel = os.path.relpath(run_dir, base).replace(os.sep, "/")
    run = L.cached(os.path.join(run_dir, "run.json"), L.read_json) or {}
    run_kind = ((run.get("config") or {}).get("discovery") or {}).get("capability_kind") or "reactive"
    rows = []
    catalogue = None
    cdir = os.path.join(run_dir, "candidates")
    try:
        names = sorted(os.listdir(cdir))
    except OSError:
        return rows
    for n in names[:limit]:
        c = L.cached(os.path.join(cdir, n, "candidate.json"), L.read_json)
        if not isinstance(c, dict):
            continue
        failed = c.get("failed_requirements") or []
        scr, st = c.get("screen") or {}, c.get("static_check") or {}
        entry_id = f"cand:{run_rel}:{n}"
        source_path = os.path.join(cdir, n, "skill.py")
        has_source = os.path.isfile(source_path)
        kind = skills_mod.capability_kind_at(source_path, c.get("capability_kind") or run_kind)
        if c.get("outcome") == "accepted" or (not has_source and c.get("sha256")):
            if catalogue is None:
                catalogue = skills_mod.Catalogue(runs_dir=base)
            entry = catalogue.discovery_entry(run_dir, n)
            if entry:
                entry_id, has_source = entry["id"], entry["has"]["source"]
                kind = entry.get("capability_kind")
        rows.append({"candidate": n, "outcome": c.get("outcome"), "last_stage": c.get("last_stage"), "failed": failed,
                     # additive: why it failed, in separate categories, with the evidence the records keep
                     "failure_category": c.get("failure_category"), "repair_attempts": c.get("repair_attempts", c.get("format_retries_used")),
                     "static_errors": [e.get("message") for e in (st.get("errors") or [])][:3], "static_risks": len(st.get("risks") or []),
                     "runtime_errors": [{"error": e.get("error"), "count": e.get("count")} for e in (scr.get("error_counts") or [])][:3],
                     "mean_steps": scr.get("mean_steps"), "problems": (c.get("problems") or [])[:3],
                     "normalized": bool(c.get("source_normalization")),
                     "tie_policy": (c.get("tie_policy") or {}).get("policy"),
                     "runtime_problem": any(("execution" in f or "runtime" in f or "error" in f) for f in failed),
                     "objective_index": c.get("objective_index"), "proposal": c.get("proposal"), "revision": c.get("revision"),
                     "base": c.get("base_candidate"), "duplicate_of": c.get("duplicate_of") or c.get("behaviour_duplicate_of"),
                     "skill_id": c.get("skill_id"), "version": c.get("version"), "sha256": (c.get("sha256") or "")[:12],
                     "requirements": [c.get("dev_requirements_met"), c.get("dev_requirements_total")],
                     "capability_kind": kind, "has_source": has_source, "has_evaluation": os.path.isfile(os.path.join(cdir, n, "evaluation.json")),
                     "entry_id": entry_id})
    return rows


def llm_call_summary(run_dir):
    """Calls, seconds and tokens per agent role from llm_calls.json or incremental llm_calls.jsonl (generation cost; local models have no monetary cost)."""
    from skillforge.llm_calls import load_calls
    calls = load_calls(run_dir)
    if not calls:
        raw = L.cached(os.path.join(run_dir, "llm_calls.json"), L.read_json)
        calls = raw.get("calls") if isinstance(raw, dict) else raw
    if not isinstance(calls, list) or not calls:
        return None
    out = {}
    for c in calls:
        if not isinstance(c, dict):
            continue
        r = out.setdefault(c.get("role") or "?", {"calls": 0, "failed": 0, "seconds": 0.0, "prompt_tokens": 0, "reply_tokens": 0})
        r["calls"] += 1
        r["failed"] += not c.get("ok", True)
        r["seconds"] += float(c.get("duration_s") or 0)
        r["prompt_tokens"] += int(c.get("prompt_tokens") or 0)                # skillforge.discovery.llm CallRecorder fields
        r["reply_tokens"] += int(c.get("completion_tokens") or 0)
    for r in out.values():
        r["seconds"] = round(r["seconds"], 1)
    return out


def run_progress(run_dir, runs_dir=None, candidates=False):
    """Stage, counts and failures of one discovery run directory, from events.jsonl and (when finished) result.json."""
    events = read_events(os.path.join(run_dir, "events.jsonl"))
    run = L.cached(os.path.join(run_dir, "run.json"), L.read_json) or {}
    result = L.cached(os.path.join(run_dir, "result.json"), L.read_json)          # None while the run is in progress
    counts = {}
    for e in events:
        counts[e.get("kind")] = counts.get(e.get("kind"), 0) + 1
    stage = STAGE_OF.get(events[-1].get("kind"), "generating") if events else "starting"
    objectives = [{k: e.get(k) for k in ("index", "name", "situation", "metric", "description", "source", "min_effect", "min_coverage")}
                  for e in events if e.get("kind") == "objective"]
    rejected = [{"candidate": e.get("candidate"), "status": e.get("status"), "stage": e.get("last_stage"), "failed": e.get("failed") or []}
                for e in events if e.get("kind") == "evaluated" and e.get("status") != "accepted"]
    malformed = [{"candidate": e.get("candidate"), "problems": e.get("problems") or []}
                 for e in events if e.get("kind") in ("malformed_response", "unreadable_sample")]
    cfg = run.get("config") or {}
    d = cfg.get("discovery") or {}
    out = {"run_id": run.get("run_id") or os.path.basename(run_dir), "dir": rel(run_dir), "stage": stage,
           "imported": os.path.isfile(os.path.join(run_dir, "import.json")) and "/_library/discovery/" in "/" + rel(run_dir),
           "stage_label": dict(STAGES)[stage], "elapsed": events[-1].get("t") if events else None,
           "objectives": objectives,
           "counts": {"evaluated": counts.get("evaluated", 0), "accepted": sum(1 for e in events if e.get("kind") == "evaluated" and e.get("status") == "accepted"),
                      "rejected": len(rejected), "code_duplicates": counts.get("duplicate_candidate", 0),
                      "behaviour_duplicates": counts.get("behaviour_duplicate", 0), "unreadable": len(malformed),
                      "shortlisted": counts.get("shortlisted", 0), "optimised": counts.get("parameters_chosen", 0)},
           "rejected": rejected[-50:], "malformed": malformed[-20:],
           "settings": {"model": ((run.get("agents") or {}).get("programmer") or {}).get("model"), "knowledge": (run.get("knowledge") or {}).get("name") or d.get("knowledge"),
                        "search": d.get("search"), "evidence": d.get("evidence") or None, "objective_policy": d.get("objective_policy"),
                        "objective_source": run.get("objective_source"), "origin": run.get("origin"),
                        "capability_kind": d.get("capability_kind") or "reactive", "started": run.get("started"), "author": run.get("author"),
                        "acceptance_mode": "predictive_dev" if d.get("capability_kind") == "predictive" else (cfg.get("acceptance") or {}).get("mode")},
           "status": None, "finished": result is not None, "metrics": None, "accepted": []}
    out["settings"].update(run_summary(run, cfg))
    if d.get("capability_kind") == "predictive":
        out["predictive"] = predictive_evaluations(run_dir)
    if candidates:
        out["candidates"] = candidate_rows(run_dir, runs_dir)
        out["llm_calls"] = llm_call_summary(run_dir)
    if isinstance(result, dict):
        m = result.get("metrics") or {}
        out["status"] = result.get("status")
        out["note"] = result.get("note")
        out["metrics"] = {k: m.get(k) for k in ("candidates_total", "candidates_evaluated", "malformed_responses", "duplicate_proposals", "behaviour_duplicates",
                                                 "distinct_behaviours", "generation_seconds", "evaluation_seconds", "discovery_rate")}
        out["accepted"] = [{"objective": (o.get("objective") or {}).get("name"), "skill_id": o.get("skill_id"), "reason": o.get("reason")}
                           for o in result.get("objectives") or [] if o.get("skill_id")]
        out["objective_results"] = [{"objective": (o.get("objective") or {}).get("name"), "status": o.get("status"), "reason": o.get("reason")}
                                    for o in result.get("objectives") or []]
    return out


def predictive_evaluations(run_dir, limit=40):
    """Per evaluated candidate of a predictive run: status, failed requirements and the branched-advice diagnostic, read from
    candidates/<id>/evaluation.json (development evidence only; nothing is recomputed). Missing fields stay None."""
    rows = []
    cdir = os.path.join(run_dir, "candidates")
    try:
        names = sorted(os.listdir(cdir))
    except OSError:
        return rows
    for n in names:
        ev = L.cached(os.path.join(cdir, n, "evaluation.json"), L.read_json)
        if not isinstance(ev, dict) or ev.get("tier") != "predictive":
            continue
        adv = (ev.get("diagnostics") or {}).get("dev_advice") or {}
        sim = ((ev.get("stages") or {}).get("structural") or {}).get("simulation") or {}
        rows.append({"candidate": n, "status": ev.get("status"), "accepted": ev.get("accepted"), "failed": ev.get("failed_requirements") or [],
                     "advice": {k: adv.get(k) for k in ("branched", "benefit", "harm", "neutral", "same_as_controller", "life_lost_delta", "pellets_delta", "horizon")}
                     if adv else None, "simulation": sim or None})
        if len(rows) >= limit:
            break
    return rows


def discovery_runs(runs_dir=None, limit=60):
    """Discovery run directories under runs/ (newest first), light rows for the run list. Found by the Skills catalogue's scan."""
    from lab import skills as skills_mod
    rows = []
    for d in skills_mod.Catalogue(runs_dir=runs_dir).scan()["runs"]:
        try:
            mtime = os.stat(os.path.join(d, "events.jsonl")).st_mtime
        except OSError:
            mtime = os.stat(os.path.join(d, "run.json")).st_mtime
        rows.append((mtime, d))
    out = []
    for mtime, d in sorted(rows, reverse=True)[:limit]:
        run = L.cached(os.path.join(d, "run.json"), L.read_json) or {}
        result = L.cached(os.path.join(d, "result.json"), L.read_json)
        cfg = run.get("config") or {}
        m = (result or {}).get("metrics") or {}
        objs = [((o.get("objective") or {}).get("name")) for o in (result or {}).get("objectives") or []]
        out.append({"dir": rel(d), "run_id": run.get("run_id") or os.path.basename(d), "updated": mtime,
                    "status": (result or {}).get("status") or "running or interrupted",
                    "model": ((run.get("agents") or {}).get("programmer") or {}).get("model"),
                    "knowledge": (run.get("knowledge") or {}).get("name"), "search": (cfg.get("discovery") or {}).get("search"),
                    "objective_source": run.get("objective_source"), "origin": run.get("origin"),
                    "capability_kind": (cfg.get("discovery") or {}).get("capability_kind") or "reactive",
                    # additive: what the run tried and what came of it (from result.json; None while it runs)
                    **run_summary(run, cfg), "objectives": [o for o in objs if o],
                    "candidates": m.get("candidates_total"), "evaluated": m.get("candidates_evaluated"), "invalid": m.get("malformed_responses"),
                    "accepted": sum(1 for o in (result or {}).get("objectives") or [] if o.get("skill_id")) if result else None,
                    "generation_seconds": m.get("generation_seconds"), "evaluation_seconds": m.get("evaluation_seconds")})
    return out


def newest_run_dir(library_rel, since):
    """The discovery run a Lab job started: the newest directory under <library>/discovery created after the job started."""
    base = os.path.join(ROOT, *library_rel.split("/"), "discovery")
    best = None
    for p in glob.glob(os.path.join(base, "*", "run.json")):
        t = os.stat(p).st_mtime
        if t >= since - 1 and (best is None or t > best[0]):
            best = (t, os.path.dirname(p))
    return best[1] if best else None


def resolve_run_dir(text, runs_dir=None):
    runs = os.path.abspath(runs_dir or L.RUNS_DIR)
    p = os.path.abspath(os.path.join(ROOT, str(text or "").replace("\\", "/")))
    if os.path.commonpath([p, runs]) != runs or not os.path.isfile(os.path.join(p, "run.json")):
        raise DiscoveryError(f"{text!r} is not a discovery run directory under runs/", 404)
    return p
