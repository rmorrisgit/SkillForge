"""Discovery configuration: configs/discovery.toml (optional; every key has a default) plus `--set section.key=value`.

    [llm]                  endpoint, model (default for all three agents), temperature, num_ctx, max_tokens, seed,
                           timeout_s, max_retries, retry_backoff_s, keep_alive
    [llm.agents.<role>]    optional per-agent overrides of any [llm] key, role = curriculum | programmer | critic
    [discovery]            provider (ollama | mock), backend (crewai | direct), budgets and loop limits
    [evaluation]           scenario sets, step budget, mask mode, gameplay check
    [acceptance]           the fixed acceptance criteria; agents can never change these. acceptance.mode selects the methodology:
                           "global" (the original forced-activation gameplay gates, kept as the research baseline),
                           "specialist" (paired counterfactual gates against the pathfinding controller, docs/METHODOLOGY.md) or
                           "ppo_relative" (paired counterfactual gates against pinned PPO checkpoints, docs/PPO_RELATIVE.md)

The resolved config, with each agent's effective LLM settings, is saved with every discovery run."""
import copy
import hashlib
import json
import os
import re
import tomllib

ROLES = ("curriculum", "programmer", "critic")
# execution: "commit" (the original window: the skill acts while applicable for `commit` steps, the policy fills the gaps) or "option" (the skill runs as an
# option of at most `commit` steps and its first unusable result ends it; skillforge/skills/options.py; protocol version 4)
ADDITIVE_PPO_DEFAULTS = {"start_random_steps": 0, "pellet_accounting": "legacy", "outside_branches": 0, "outside_min_net_benefit_lb": None, "execution": "commit",
                         # tail: "ppo_relative" (default, every frozen protocol) | "reward_aligned_v2" (predictive capabilities: the development comparison with
                         # PPO is reward-aligned-v2, skillforge/discovery/reward_aligned.py, its thresholds unchanged; screen_only). evaluation_reward: weight
                         # overrides of the reference run's own reward used to SCORE branches (an evaluation reward: the reference policy was not trained on it).
                         "tail": "ppo_relative", "evaluation_reward": {}}
# discovery keys added after runs were recorded: left out of config_hash while at their default, so an unchanged configuration keeps its hash
# runtime_repair (independent search): a sample is run on the first development states right after it is read; a runtime error is shown to the programmer
# once as a targeted repair request within the same call budget (like an unreadable reply). Acceptance is unchanged: the repaired code is evaluated in full.
# refine_from ("<skill_id>" or "<skill_id>@v<N>" of the run's library): an accepted capability of this run is registered as that capability's next
# version (lineage: parent version, derivation "refined") instead of a new capability; without --objective-file the parent's objective is pursued.
# none_guard: generated code that orders the result of danger_distance / maze_distance (None when nothing is reachable) gets that comparison's own
# answer for an unreachable target instead of a runtime error (skillforge/discovery/none_guard.py); decisions where the code ran are unchanged.
# static_check (skillforge/skills/static_check.py, static-check-v1): "off" (default, as before) | "report" (every candidate's static report is recorded)
# | "repair" (also: a reply with a static ERROR, such as a field that does not exist, gets a targeted repair request within the same call budget as an
# unreadable reply; risks are recorded and shown in repair messages, never a rejection). Acceptance is unchanged: repaired code is evaluated in full.
ADDITIVE_DISCOVERY_DEFAULTS = {"objective_catalogue": "configs/objectives/catalogue", "require_input_class": "", "runtime_repair": False, "refine_from": "",
                               "none_guard": False, "static_check": "off",
                               # degeneracy_repair (independent search): a readable, reliable sample whose development screen fails ONLY because it returns one
                               # action almost everywhere (non_degenerate) gets one targeted repair carrying the evaluator's own degeneracy message, inside the
                               # same call budget. Acceptance is unchanged: the repaired code is evaluated in full. Off by default (earlier runs unchanged).
                               "degeneracy_repair": False,
                               # tie_policy (predictive capabilities; skillforge/predictive/ties.py, tie-abstain-v1): "lowest_id" (default, the standard
                               # skeleton: the best-scoring legal action, ties to the lower action id) | "abstain" (return None when two or more actions share
                               # the best score, so the policy keeps control) | "abstain_v2" (tie-abstain-v2: abstain only when two or more DIFFERENT
                               # simulated futures share the best score; inputs with verified identical futures count as one). Applied to every composed candidate, recorded per candidate and in the
                               # registered provenance; the knowledge bundle's tie text follows it (bundles.toml [variants.tie_policy]). Not part of any
                               # protocol hash: acceptance is unchanged; a transformed source has its own hash.
                               "tie_policy": "lowest_id"}
# predictive keys added after runs were recorded (same rule). protocol: "original" (one-step behaviour metrics) | "strategic" (skillforge.predictive.strategic)
ADDITIVE_PREDICTIVE_DEFAULTS = {"protocol": "original"}
# what the agents were given (docs/KNOWLEDGE.md, "Research knowledge and origin classes"): human objective? human research text? (provenance input_class)
INPUT_CLASSES = ("autonomous", "human_objective", "research_guided", "human_objective_research_guided")
LLM_KEYS = ("endpoint", "model", "temperature", "num_ctx", "max_tokens", "seed", "timeout_s", "max_retries",
            "retry_backoff_s", "keep_alive")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_PATH = os.path.join(ROOT, "configs", "discovery.toml")

DEFAULTS = {
    "llm": {
        "endpoint": "http://127.0.0.1:11434", "model": "", "temperature": 0.2, "num_ctx": 8192, "max_tokens": 2048,
        "seed": 1, "timeout_s": 300.0, "max_retries": 2, "retry_backoff_s": 2.0,
        # "" = automatic: unload the model after each call when the agents use different models (so only one is
        # resident on a consumer GPU), keep it loaded for 10 minutes when all three share one model
        "keep_alive": "",
        "agents": {},
    },
    "discovery": {
        # Budgets per objective (all hard limits):
        #   max_revisions           revision rounds after the first round (1 + max_revisions rounds)
        #   proposals_per_revision  independent programmer proposals per round (each with its own seed); all are evaluated
        #   duplicate_retries       extra requests per proposal whose code matches an already evaluated candidate
        #   format_retries          extra requests per unreadable reply (targeted repair)
        #   max_programmer_calls    overall cap on programmer calls (0 = only the product of the limits above)
        "provider": "ollama", "backend": "crewai", "max_objectives": 1, "max_revisions": 3, "format_retries": 2,
        "proposals_per_revision": 1, "duplicate_retries": 1, "max_programmer_calls": 0,
        # structured_output: ask Ollama for schema-constrained JSON (the programmer's reply carries the code in a `source` string).
        # format_retries: extra calls per step when a reply cannot be read (targeted repair, new seed each); they never use up max_revisions.
        "structured_output": True,
        # critic_mode: "llm" (the critic reviews each round and its advice feeds the next revision) or "none" (evaluator feedback only; an
        # ablation switch, the evaluator decides acceptance in both cases).
        # evidence: path of a trajectory evidence file (python -m skillforge.discovery evidence). When set, the curriculum agent receives it and
        # the programmer receives contrastive examples from it. objective_policy "evidence" additionally restricts the curriculum to the
        # top explore_top_k not-yet-exhausted objectives of the evidence ranking (scheduling), "free" leaves the choice open.
        "critic_mode": "llm", "evidence": "", "objective_policy": "free", "explore_top_k": 3, "evidence_examples": 4,
        # knowledge: which prompt/knowledge bundle the agents get (knowledge/<game>/bundles.toml). K0 = the original prompts (frozen control),
        # K1 = corrected instructions + API docs + evaluation guide, K2 = K1 + verified game mechanics. knowledge_dir: where the bundles live.
        "knowledge": "K0", "knowledge_dir": "knowledge/pacman",
        # search: "refine" = the iterative critic/refinement workflow (the original); "independent" = independent batch sampling (docs/SEARCH.md): `sampling_budget` first-round
        # programmer calls without previous code, deduplication, cheap development screening, the best `shortlist` distinct candidates get the full evaluation.
        # optimize_parameters: candidates that declare PARAM_<NAME>(_MIN/_MAX) constants get a bounded deterministic parameter search on DEVELOPMENT evidence only
        # (at most optimizer_max_evaluations expensive development evaluations per candidate, optimizer_total_evaluations in all, optimizer_grid values per parameter).
        # environment: the registered adapter (skillforge.adapters) that supplies the skill API document, runtime and knowledge directory
        "environment": "pacman",
        # parameter_declarations: "optional" (the instructions of K1P, a skill may or may not declare PARAM_* constants) or "required" (independent sampling only; the reply must
        # declare 1 to 3 valid parameters that the code uses, otherwise the sample is repaired within the generation budget: `sampling_budget` counts programmer CALLS,
        # repairs included). Required mode needs a knowledge bundle that states the requirement (K1R).
        "parameter_declarations": "optional",
        "search": "refine", "sampling_budget": 16, "shortlist": 3, "optimize_parameters": False,
        "optimizer_max_evaluations": 8, "optimizer_total_evaluations": 24, "optimizer_grid": 5,
        "critic_reviews_accepted": True, "max_attempts_per_signature": 1, "objective_retries": 3,
        "library": "runs/skill_library", "runs_dir": "",
        # objective_catalogue: directory of human objective statements (configs/objectives/catalogue/*.json: what to improve, never how). With
        # objective_policy = "catalogue" the run pursues them in file-name order (up to max_objectives), skipping objectives whose signature the
        # library has already exhausted; the curriculum agent is not asked. require_input_class: refuse to start unless the run's input class
        # (autonomous | human_objective | research_guided | human_objective_research_guided) is this one ("" = any): the firewall of an experiment arm.
        **ADDITIVE_DISCOVERY_DEFAULTS,
        # capability_kind: "reactive" (the original pathway: the programmer writes skill(state)) or "predictive" (the programmer writes score(state, outcome) over
        # simulated outcomes, skillforge/predictive; evaluated by the predictive development evaluation and registered in the predictive library tier).
        # Predictive runs need a knowledge bundle that explains the format (KP).
        "capability_kind": "reactive",
    },
    # predictive tier (skillforge.predictive.evaluator; used only when discovery.capability_kind = "predictive"). Not part of protocol_hash: it is its own tier.
    "predictive": {
        "max_sim_steps": 1200, "max_horizon": 60, "states_per_set": 300, "advice_horizon": 60, "advice_max_states": 120,
        "gameplay": {"episodes": 8, "max_steps": 3000, "seed": 303, "noop_max": 30},
        "min_distinct_actions": 2, "max_action_share": 0.9, "library": "runs/predictive_library",
        **ADDITIVE_PREDICTIVE_DEFAULTS,
    },
    "evaluation": {
        "mask_mode": "stationary", "step_budget": 20000, "states_per_set": 400, "stride": 3, "dev_seed": 101,
        "heldout_seed": 202, "noop_max": 30, "determinism_states": 120,
        "gameplay": {"enabled": True, "episodes": 16, "max_steps": 5000, "dev_seed": 303, "heldout_seed": 404, "noop_max": 30,
                     "death_context_steps": 8},
        # selective-use diagnostic (skillforge.discovery.selective): informational, never an acceptance requirement
        "selective": {"enabled": True, "dev_seed": 505, "heldout_seed": 606, "pool_states": 600, "stride": 5, "noop_max": 30,
                      "max_branches": 60, "horizon": 40, "skill_steps": 1,
                      # differences treated as no difference: score points, and pellets for the pellet objective
                      "neutral_score_band": 50, "neutral_pellet_band": 3},
        # Seeds whose states or results someone has already looked at (every seed used in earlier experiments). A confirmatory
        # pool must use a seed that is not in this list, and the report says whether it did.
        # (808 and the probe seeds were used by diagnostics and pilots; 9100, 9200, 9201 seeded the PPO diagnostics.)
        "inspected_seeds": [101, 202, 303, 404, 505, 606, 707, 808, 7071, 7072, 7073, 8081, 8082, 8083, 9100, 9200, 9201] + list(range(7101, 7111))
        # 9001/9301/9302: the first PPO-relative config's dev and confirmatory seeds, run by tests and smoke checks; 9400-9801: diagnostics and replication smoke
        + [9001, 9301, 9302, 9400, 9500, 9600, 9650, 9701, 9801],
        # JSON file recording which candidate used which confirmatory seed, across processes ("" = not recorded)
        "seed_ledger": "runs/seed_ledger.json",
        # specialist (paired counterfactual) protocol, used when acceptance.mode = "specialist" (skillforge.discovery.specialist)
        "specialist": {
            "dev_seed": 707, "confirm_seed": 8101, "pool_states": 2400, "stride": 30, "noop_max": 30, "max_branches": 300,
            "horizon": 480, "checkpoints": [20, 60, 120, 240, 480], "commits": [1, 20], "gate_commit": 20,
            "references": ["controller", "random_legal", "keep_direction"], "reference_seed": 31,
            "bootstrap": 2000, "ci_seed": 1, "confidence": 0.95, "direct_death_window": 2,
            "neutral_score_band": 50, "neutral_pellet_band": 3,
        },
        # PPO-relative protocol v1 (skillforge.discovery.ppo_relative). references: [{"name", "run", optional "checkpoint", optional "sha256"}]; the
        # first is primary. Pools come from games the references play; every confirmatory pool must pass (built-in replication).
        "ppo_relative": {
            "references": [], "dev_seed": 9011, "confirm_seeds": [9331, 9332], "pool_states": 1500, "stride": 15, "noop_max": 30, "max_games": 200,
            "max_steps_per_game": 3000, "max_branches": 150, "horizon": 240, "checkpoints": [20, 60, 120, 240], "commits": [20], "gate_commit": 20,
            "reference_seed": 31, "bootstrap": 2000, "ci_seed": 1, "confidence": 0.95, "direct_death_window": 2,
            "neutral_score_band": 50, "neutral_pellet_band": 3,
            # screen_only: stop after the development stages (status "screened") without touching any confirmatory seed. A screened candidate is then confirmed
            # on its OWN fresh seed pair (--set evaluation.ppo_relative.confirm_seeds=[a,b]); the protocol hash ignores both keys.
            "screen_only": False,
            # outcome: "objective" = protocol v1 (better/worse by game score and the objective's own progress); "reward" = protocol v2 (by survival, then pellets eaten,
            # which is what a speedrun reward values; the score requirement becomes a pellet requirement). See docs/PPO_RELATIVE.md.
            "outcome": "objective",
            # Evaluation-integrity options (docs/EVALUATION_INTEGRITY.md). All default to the behaviour of protocols v1 and v2, are left out of the protocol hash while they
            # keep their default, and any non-default value makes the protocol version "3" (ppo_relative.version).
            #   start_random_steps  after the no-op prefix a game takes k seeded random primitive actions, k in 0..start_random_steps (0 = off). The reference policy is
            #                       deterministic, so with no-op starts alone only noop_max + 1 distinct games exist whatever the seed; this makes games seed-dependent.
            #   pellet_accounting   "legacy": pellets eaten = decrease of tiles that hold a pellet (loses the pellet eaten in the step that refills the maze);
            #                       "reward_wrapper": dots_eaten delta plus 244 per level, exactly as the PPO reward wrapper (skillforge.envs.RewardObjective) counts.
            #   outside_branches    up to this many branch points OUTSIDE the declared situation, where the skill is usable and differs from the policy, are branched too
            #                       (reported as stage summary "outside"); 0 = only the situation-independent availability diagnostic.
            #   outside_min_net_benefit_lb  when not None (and outside_branches > 0) the requirement no_harm_outside_situation: lower bound of the net benefit outside
            #                       the situation at least this (hybrid PPO can select a skill wherever it returns an action).
            "start_random_steps": 0, "pellet_accounting": "legacy", "outside_branches": 0, "outside_min_net_benefit_lb": None,
            # execution: "commit" (default, protocols 1-3) or "option" (protocol 4): see ADDITIVE_PPO_DEFAULTS
            "execution": "commit",
            # tail and evaluation_reward: see ADDITIVE_PPO_DEFAULTS (defaults leave every hash unchanged)
            "tail": "ppo_relative", "evaluation_reward": {},
        },
    },
    "acceptance": {
        # floors the curriculum's own thresholds cannot go below
        "min_effect_floor": 0.3, "min_coverage_floor": 0.1,
        "max_error_rate": 0.0, "max_masked_rate": 0.0, "max_mean_steps": 8000,
        "min_situation_states": 20, "min_measured_states": 15,
        "min_margin_over_random": 0.2, "min_success_fraction": 0.6,
        # gameplay: skill+baseline vs the baseline alone on matched starts (see evaluator.gameplay_requirements)
        "min_gameplay_episodes": 8, "min_survival_ratio": 0.9, "max_death_rate_ratio": 1.25, "death_rate_slack": 0.1,
        "max_extra_game_over_rate": 0.25, "min_score_ratio": 0.9, "min_pellet_ratio": 0.9, "max_completion_drop": 0.15,
        "max_stationary_increase_pct": 5.0, "min_skill_usage": 0.01, "min_usage_episode_fraction": 0.5,
        "mode": "global",
        # specialist mode: paired counterfactual requirements (all fixed before any confirmatory run; see docs/METHODOLOGY.md)
        "spec_min_branched": 60, "spec_min_episodes": 12, "spec_min_net_benefit": 0.10, "spec_min_net_benefit_lb": 0.0, "spec_min_score_advantage_lb": 0.0,
        "spec_max_death_increase_ub": 0.10, "spec_max_skill_only_death_rate": 0.20, "spec_horizon_tolerance": 0.10,
        "spec_min_net_benefit_vs_random": 0.0, "spec_min_distinct_rate": 0.10, "spec_max_library_agreement": 0.95,
        "spec_min_library_states": 30,
        # ppo_relative mode (same numbers as the specialist protocol v1, deliberately not tuned on PPO data)
        "ppo_relative": {"min_branched": 60, "min_episodes": 12, "min_net_benefit": 0.10, "min_net_benefit_lb": 0.0, "min_score_advantage_lb": 0.0,
                         "max_death_increase_ub": 0.10, "max_skill_only_death_rate": 0.20, "horizon_tolerance": 0.10, "min_net_benefit_vs_random": 0.0,
                         "min_pellet_advantage_lb": 0.0, "min_distinct_rate": 0.10, "secondary_min_net_benefit": 0.0, "secondary_max_death_increase_ub": 0.10},
        # specialist mode: forced-activation gameplay is a catastrophe floor, not a quality bar (a policy will not force the skill)
        "floor_min_survival_ratio": 0.5, "floor_max_death_rate_ratio": 3.0, "floor_min_score_ratio": 0.5, "floor_min_pellet_ratio": 0.5,
    },
}


class DiscoveryConfigError(ValueError):
    pass


def _merge(base, over, path=""):
    out = copy.deepcopy(base)
    for k, v in over.items():
        if path == "llm.agents.":
            out[k] = v                                  # per-agent tables are validated separately
        elif path == "evaluation.ppo_relative." and k == "evaluation_reward":
            out[k] = v                                  # reward-term weights, validated in resolve()
        elif k not in out:
            raise DiscoveryConfigError(f"unknown config key {path + k!r}")
        elif isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = _merge(out[k], v, f"{path}{k}.")
        else:
            out[k] = v
    return out


def resolve(raw):
    cfg = _merge(DEFAULTS, raw or {})
    agents = cfg["llm"]["agents"]
    for role, over in agents.items():
        if role not in ROLES:
            raise DiscoveryConfigError(f"llm.agents.{role}: unknown role (roles: {ROLES})")
        bad = set(over) - set(LLM_KEYS)
        if bad:
            raise DiscoveryConfigError(f"llm.agents.{role}: unknown keys {sorted(bad)} (keys: {LLM_KEYS})")
    d = cfg["discovery"]
    if d["provider"] not in ("ollama", "mock") or d["backend"] not in ("crewai", "direct"):
        raise DiscoveryConfigError("discovery.provider is ollama|mock and discovery.backend is crewai|direct")
    if d["max_revisions"] < 0 or d["max_objectives"] < 1 or d["format_retries"] < 0 or d["objective_retries"] < 0 \
            or d["duplicate_retries"] < 0 or d["max_programmer_calls"] < 0 or d["proposals_per_revision"] < 1:
        raise DiscoveryConfigError("discovery budgets must be non-negative (max_objectives >= 1, proposals_per_revision >= 1)")
    s = cfg["evaluation"]["selective"]
    if min(s["pool_states"], s["stride"], s["max_branches"], s["horizon"], s["skill_steps"]) < 1:
        raise DiscoveryConfigError("evaluation.selective sizes must be >= 1")
    if cfg["evaluation"]["mask_mode"] not in ("none", "stationary"):
        raise DiscoveryConfigError("evaluation.mask_mode must be none or stationary")
    if cfg["acceptance"]["mode"] not in ("global", "specialist", "ppo_relative"):
        raise DiscoveryConfigError("acceptance.mode is global|specialist|ppo_relative")
    if d["critic_mode"] not in ("llm", "none") or d["objective_policy"] not in ("free", "evidence", "catalogue"):
        raise DiscoveryConfigError("discovery.critic_mode is llm|none and discovery.objective_policy is free|evidence|catalogue")
    if not isinstance(d.get("none_guard", False), bool):
        raise DiscoveryConfigError("discovery.none_guard must be true or false")
    if d.get("static_check", "off") not in ("off", "report", "repair"):
        raise DiscoveryConfigError("discovery.static_check is off|report|repair")
    if d["objective_policy"] == "catalogue":
        cat = d["objective_catalogue"] if os.path.isabs(d["objective_catalogue"]) else os.path.join(ROOT, d["objective_catalogue"])
        if not os.path.isdir(cat) or not any(n.endswith(".json") for n in os.listdir(cat)):
            raise DiscoveryConfigError(f"discovery.objective_policy = catalogue needs objective files in discovery.objective_catalogue ({d['objective_catalogue']})")
    if d["refine_from"] and not re.fullmatch(r"[A-Za-z0-9_.-]{1,80}(@v\d{1,6})?", str(d["refine_from"])):
        raise DiscoveryConfigError("discovery.refine_from is a skill id or <skill_id>@v<N> of the run's library")
    if d["require_input_class"] not in ("",) + INPUT_CLASSES:
        raise DiscoveryConfigError(f"discovery.require_input_class is one of {INPUT_CLASSES} or empty")
    if d["objective_policy"] == "evidence" and not d["evidence"]:
        raise DiscoveryConfigError("discovery.objective_policy = evidence needs discovery.evidence (a file made by the `evidence` command)")
    from . import knowledge as _kn
    if d["knowledge"] not in _kn.bundle_names(d["knowledge_dir"]):
        raise DiscoveryConfigError(f"discovery.knowledge must be one of {_kn.bundle_names(d['knowledge_dir'])} (see {d['knowledge_dir']}/bundles.toml)")
    from skillforge import adapters as _adapters
    if d["environment"] not in _adapters.names():
        raise DiscoveryConfigError(f"discovery.environment must be one of {_adapters.names()}")
    if d["parameter_declarations"] not in ("optional", "required"):
        raise DiscoveryConfigError("discovery.parameter_declarations is optional|required")
    if d["parameter_declarations"] == "required" and d["search"] != "independent":
        raise DiscoveryConfigError("discovery.parameter_declarations = required needs discovery.search = independent")
    if d["search"] not in ("refine", "independent"):
        raise DiscoveryConfigError("discovery.search is refine|independent")
    if d["capability_kind"] not in ("reactive", "predictive"):
        raise DiscoveryConfigError("discovery.capability_kind is reactive|predictive")
    from skillforge.predictive import ties as _ties
    if d["tie_policy"] not in _ties.POLICIES:
        raise DiscoveryConfigError(f"discovery.tie_policy is {'|'.join(_ties.POLICIES)}")
    if d["tie_policy"] != _ties.DEFAULT_POLICY and d["capability_kind"] != "predictive":
        raise DiscoveryConfigError(f"discovery.tie_policy = {d['tie_policy']} applies to predictive capabilities (the skeleton that breaks ties); "
                                   "a reactive skill(state) chooses its own action")
    if d["capability_kind"] == "predictive":
        if d["knowledge"] == "K0":
            raise DiscoveryConfigError("discovery.capability_kind = predictive needs a knowledge bundle that explains predictive capabilities (KP); "
                                       "K0 would ask the model for skill(state)")
        if cfg["acceptance"]["mode"] != "global":
            raise DiscoveryConfigError("discovery.capability_kind = predictive uses the predictive development evaluation; leave acceptance.mode = global")
        pr = cfg["predictive"]
        if min(pr["states_per_set"], pr["advice_horizon"], pr["max_sim_steps"], pr["gameplay"]["episodes"], pr["gameplay"]["max_steps"]) < 1:
            raise DiscoveryConfigError("predictive sizes must be >= 1")
        if pr["protocol"] not in ("original", "strategic", "ppo_single_step", "ppo_option", "option_nav"):
            raise DiscoveryConfigError("predictive.protocol is original|strategic|ppo_single_step|ppo_option|option_nav")
        if pr["protocol"] == "option_nav" and cfg["evaluation"]["ppo_relative"]["execution"] != "option":
            raise DiscoveryConfigError("predictive.protocol = option_nav measures navigation objectives with option execution (skillforge/predictive/navigation.py): "
                                       "set evaluation.ppo_relative.execution = \"option\"; commits are the evaluated maximum durations")
        ra = cfg["evaluation"]["ppo_relative"]
        if ra.get("tail", "ppo_relative") not in ("ppo_relative", "reward_aligned_v2"):
            raise DiscoveryConfigError("evaluation.ppo_relative.tail is ppo_relative|reward_aligned_v2")
        if ra.get("tail") == "reward_aligned_v2" and not (pr["protocol"] in ("ppo_option", "option_nav") and ra["screen_only"]):
            raise DiscoveryConfigError("evaluation.ppo_relative.tail = reward_aligned_v2 needs an option-execution predictive protocol (ppo_option or option_nav) "
                                       "and screen_only = true: reward-aligned-v2 is development evidence only")
        from skillforge.config import ALL_REWARD_TERMS as _terms
        ew = ra.get("evaluation_reward") or {}
        if not isinstance(ew, dict) or set(ew) - set(_terms) or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in ew.values()):
            raise DiscoveryConfigError(f"evaluation.ppo_relative.evaluation_reward is a table of numeric weights over {_terms}")
        if ew and ra.get("tail") != "reward_aligned_v2":
            raise DiscoveryConfigError("evaluation.ppo_relative.evaluation_reward is used only by tail = reward_aligned_v2 (the frozen tails judge lives, then pellets)")
        if pr["protocol"] == "option_nav" and not cfg["evaluation"]["ppo_relative"]["screen_only"]:
            raise DiscoveryConfigError("predictive.protocol = option_nav is a development-screening protocol: set evaluation.ppo_relative.screen_only = true. A screened "
                                       "capability is confirmed under a separate objective-aligned PPO-relative protocol (it is never registered by this one)")
        if pr["protocol"] == "ppo_single_step":
            p = cfg["evaluation"]["ppo_relative"]
            if list(p["commits"]) != [1] or p["gate_commit"] != 1 or p["execution"] != "commit":
                raise DiscoveryConfigError("predictive.protocol = ppo_single_step judges a capability as a hybrid policy uses it (one step per selection): "
                                           "set evaluation.ppo_relative.commits = [1] and gate_commit = 1 (execution = commit)")
        if pr["protocol"] == "ppo_option" and cfg["evaluation"]["ppo_relative"]["execution"] != "option":
            raise DiscoveryConfigError("predictive.protocol = ppo_option executes the capability as an option (skillforge/skills/options.py): "
                                       "set evaluation.ppo_relative.execution = \"option\"; commits are the maximum durations")
        if pr["protocol"] == "strategic" and d["objective_policy"] == "evidence":
            raise DiscoveryConfigError("predictive.protocol = strategic: objective_policy = evidence ranks only the original one-step metrics; "
                                       "use free (with discovery.evidence for failure-driven runs) or catalogue")
    elif cfg["predictive"]["protocol"] != "original":
        raise DiscoveryConfigError(f"predictive.protocol = {cfg['predictive']['protocol']} needs discovery.capability_kind = predictive")
    if min(d["sampling_budget"], d["shortlist"], d["optimizer_max_evaluations"], d["optimizer_total_evaluations"], d["optimizer_grid"]) < 1:
        raise DiscoveryConfigError("discovery.sampling_budget, shortlist, optimizer_max_evaluations, optimizer_total_evaluations and optimizer_grid must be >= 1")
    if d["explore_top_k"] < 1 or d["evidence_examples"] < 0:
        raise DiscoveryConfigError("discovery.explore_top_k must be >= 1 and evidence_examples >= 0")
    _check_specialist(cfg)
    _check_ppo_relative(cfg)
    return cfg


def _check_specialist(cfg):
    """Validate evaluation.specialist; in specialist mode also that the confirmatory seed is fresh (never inspected, not reused)."""
    s, ev = cfg["evaluation"]["specialist"], cfg["evaluation"]
    problems = []
    if min(s["pool_states"], s["stride"], s["max_branches"], s["horizon"], s["bootstrap"], s["direct_death_window"]) < 1:
        problems.append("sizes (pool_states, stride, max_branches, horizon, bootstrap, direct_death_window) must be >= 1")
    if not s["commits"] or min(s["commits"]) < 1 or s["gate_commit"] not in s["commits"]:
        problems.append("commits must be positive integers and contain gate_commit")
    if not s["checkpoints"] or min(s["checkpoints"]) < 1 or max(s["checkpoints"]) > s["horizon"]:
        problems.append("checkpoints must be positive and not exceed horizon")
    if sorted(s["checkpoints"]) != list(s["checkpoints"]):
        problems.append("checkpoints must be increasing")
    if not {"controller", "random_legal"} <= set(s["references"]) or set(s["references"]) - {"controller", "random_legal", "keep_direction"}:
        problems.append("references must include controller and random_legal and may add keep_direction")
    if not 0.5 < s["confidence"] < 1:
        problems.append("confidence must be between 0.5 and 1")
    if cfg["acceptance"]["mode"] == "specialist":
        others = {ev["dev_seed"], ev["heldout_seed"], ev["gameplay"]["dev_seed"], ev["gameplay"]["heldout_seed"],
                  ev["selective"]["dev_seed"], ev["selective"]["heldout_seed"], s["dev_seed"]}
        if s["confirm_seed"] in set(ev["inspected_seeds"]) | others:
            problems.append(f"evaluation.specialist.confirm_seed {s['confirm_seed']} is not fresh: it is in inspected_seeds or used by another stage "
                            "(confirmatory evidence needs a seed nobody has looked at)")
        if s["dev_seed"] == s["confirm_seed"]:
            problems.append("evaluation.specialist.dev_seed and confirm_seed must differ")
    if problems:
        raise DiscoveryConfigError("evaluation.specialist: " + "; ".join(problems))


def _check_ppo_relative(cfg):
    """Validate evaluation.ppo_relative; in ppo_relative mode also the references and that every confirmatory seed is fresh and distinct."""
    p, ev = cfg["evaluation"]["ppo_relative"], cfg["evaluation"]
    problems = []
    if min(p["pool_states"], p["stride"], p["max_games"], p["max_steps_per_game"], p["max_branches"], p["horizon"], p["bootstrap"]) < 1:
        problems.append("sizes must be >= 1")
    if not p["commits"] or min(p["commits"]) < 1 or p["gate_commit"] not in p["commits"]:
        problems.append("commits must be positive and contain gate_commit")
    if not p["checkpoints"] or min(p["checkpoints"]) < 1 or max(p["checkpoints"]) > p["horizon"] or sorted(p["checkpoints"]) != list(p["checkpoints"]):
        problems.append("checkpoints must be increasing, positive and not exceed horizon")
    if not 0.5 < p["confidence"] < 1:
        problems.append("confidence must be between 0.5 and 1")
    if p["pellet_accounting"] not in ("legacy", "reward_wrapper"):
        problems.append("pellet_accounting must be legacy or reward_wrapper")
    if p["start_random_steps"] < 0 or p["outside_branches"] < 0:
        problems.append("start_random_steps and outside_branches must be >= 0")
    if p["outside_min_net_benefit_lb"] is not None and p["outside_branches"] < 1:
        problems.append("outside_min_net_benefit_lb needs outside_branches >= 1")
    if p["outcome"] not in ("objective", "reward"):
        problems.append("outcome must be objective (protocol v1) or reward (protocol v2)")
    if p["execution"] not in ("commit", "option"):
        problems.append("execution must be commit (the original window) or option (skillforge/skills/options.py)")
    predictive_ppo = (cfg.get("discovery") or {}).get("capability_kind") == "predictive" and \
        (cfg.get("predictive") or {}).get("protocol") in ("ppo_single_step", "ppo_option", "option_nav")
    if cfg["acceptance"]["mode"] == "ppo_relative" or predictive_ppo:
        refs = p["references"]
        if not refs or not all(isinstance(r, dict) and r.get("name") and r.get("run") for r in refs):
            problems.append("references must be a non-empty list of {name, run[, checkpoint, sha256]}")
        elif len({r["name"] for r in refs}) != len(refs):
            problems.append("reference names must be unique")
        if len(p["confirm_seeds"]) < 2 or len(set(p["confirm_seeds"])) != len(p["confirm_seeds"]):
            problems.append("confirm_seeds needs at least two distinct seeds (every confirmatory pool must pass: replication)")
        taken = set(ev["inspected_seeds"]) | {ev["dev_seed"], ev["heldout_seed"], ev["gameplay"]["dev_seed"], ev["gameplay"]["heldout_seed"],
                                               ev["selective"]["dev_seed"], ev["selective"]["heldout_seed"], p["dev_seed"]}
        bad = [s for s in p["confirm_seeds"] if s in taken]
        if bad:
            problems.append(f"confirm_seeds {bad} are not fresh (inspected before, or used by another stage)")
    if problems:
        raise DiscoveryConfigError("evaluation.ppo_relative: " + "; ".join(problems))


def load(path=None, sets=()):
    """Load TOML (default configs/discovery.toml when present), apply --set overrides, validate."""
    from skillforge.config import parse_set
    raw = {}
    path = path or (DEFAULT_PATH if os.path.exists(DEFAULT_PATH) else None)
    if path:
        with open(path, "rb") as f:
            raw = tomllib.load(f)
    for item in sets:                                   # sections are created on demand, e.g. llm.agents.programmer.model=...
        keys, value = parse_set(item)
        node = raw
        for k in keys[:-1]:
            node = node.setdefault(k, {})
        node[keys[-1]] = value
    return resolve(raw)


def agent_settings(cfg, role):
    """Effective LLM settings of one agent: [llm] defaults overlaid with [llm.agents.<role>]."""
    if role not in ROLES:
        raise KeyError(role)
    s = {k: cfg["llm"][k] for k in LLM_KEYS}
    s.update(cfg["llm"]["agents"].get(role, {}))
    s["role"] = role
    if not s["keep_alive"]:
        models = {agent_model(cfg, r) for r in ROLES}
        s["keep_alive"] = "0" if len(models) > 1 else "10m"
    return s


def agent_model(cfg, role):
    return cfg["llm"]["agents"].get(role, {}).get("model") or cfg["llm"]["model"]


def config_hash(cfg):
    body = copy.deepcopy(cfg)
    for k, default in ADDITIVE_DISCOVERY_DEFAULTS.items():             # additive keys keep earlier hashes while at their default
        if (body.get("discovery") or {}).get(k, default) == default:
            (body.get("discovery") or {}).pop(k, None)
    for k, default in ADDITIVE_PREDICTIVE_DEFAULTS.items():
        if (body.get("predictive") or {}).get(k, default) == default:
            (body.get("predictive") or {}).pop(k, None)
    ppo = (body.get("evaluation") or {}).get("ppo_relative") or {}
    for k in ("tail", "evaluation_reward"):                              # added after runs were recorded: hashed only when set
        if ppo.get(k, ADDITIVE_PPO_DEFAULTS[k]) == ADDITIVE_PPO_DEFAULTS[k]:
            ppo.pop(k, None)
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:16]


def protocol_hash(cfg, evaluator_version):
    """Hash of everything that decides acceptance: the [acceptance] and [evaluation] sections and the evaluator version. The LLM and
    discovery-budget settings are left out on purpose, so one frozen protocol can be applied to different models and compared. Which fresh
    confirmatory seeds a candidate uses, and whether a run only screens, do not change the procedure or its thresholds, so they are left out too
    (seed freshness and use are checked by the config validation and recorded by the seed ledger and the report)."""
    evaluation = copy.deepcopy(cfg["evaluation"])
    for k in ("confirm_seeds", "screen_only"):
        evaluation["ppo_relative"].pop(k, None)
    for k, default in ADDITIVE_PPO_DEFAULTS.items():                  # additive options keep every earlier frozen hash valid while they are at their default
        if evaluation["ppo_relative"].get(k) == default:
            evaluation["ppo_relative"].pop(k, None)
    body = {"acceptance": cfg["acceptance"], "evaluation": evaluation, "evaluator_version": evaluator_version}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:16]
