# Capability evidence levels

A capability's evidence level says what it may be used for. The three levels are separate claims; a higher level is never inferred from a lower one.

| level | what it requires | what it permits | where it is recorded |
|---|---|---|---|
| **training-ready (experimental)** | `reliable` of reward-aligned-v1 on the development pool: no runtime error, no masked (illegal) action, deterministic on a reverse-order rerun, mean interpreter steps ≤ 8000, usable in ≥ 1% of states | EXPLORATORY hybrid PPO training only, from `runs/stage3_experimental_library` (`ExperimentalLibrary`, origin `llm_experimental`, tier `experimental`, never production). Results are exploratory. | `runs/reward_aligned_v1/<name>.json` (`evidence_level`), the library record's `acceptance.evidence_level = training_ready_experimental` |
| **development-screened** | every reward-aligned-v1 requirement on the development pool (below) | selecting candidates for confirmation; it is still development evidence | `runs/reward_aligned_v1/<name>.json` |
| **production-accepted** | the existing confirmatory protocols, unchanged (fresh confirmatory seeds, every pool passing) | production manifests | the production library (`Library.register`), unchanged |

Training-ready is deliberately weak: it says the capability can be executed safely by the training code. It says nothing about whether the
capability helps. Experimental training does not need production acceptance; it needs reliable, legal, bounded execution.

## reward-aligned-v1 (`skillforge/discovery/reward_aligned.py`, record `runs/protocol_reward_aligned_v1.json`)

The quantity is what hybrid PPO optimises: the discounted training-objective return (the reference run's speedrun reward and gamma 0.99) over 240
steps after a branch state. The comparison is the capability executed as an option, then the frozen policy, against the policy alone. Survival and
safety stay separate checks, so a return gain cannot hide extra deaths.

| requirement | rule (gate duration K = 20; K = 1 reported) |
|---|---|
| reliable | as above |
| sample | ≥ 60 branches from ≥ 12 games |
| return_gain | one-sided 95% cluster-bootstrap lower bound of (option − policy) discounted return > 0 |
| beats_random | the same against a random legal option of the same duration > 0 (separates content from "doing something different") |
| safety | upper bound of extra lives lost per branch ≤ 0.10 |
| distinct | ≥ 10% of branches start with an action different from the policy's |

Branch sampling is game-stratified (game-stratified-v1). Usable states are grouped by game and spread within each game. Branches are then taken
round-robin across games, up to 150. The frozen PPO-relative tails take states in pool order, so they spend the budget on the first games.

The thresholds are Stage 0's pre-registered H1 criterion (lower bound > 0) and the existing safety and distinctness numbers. They were not tuned on
any result of this protocol. This is development evidence only. The frozen protocols (`runs/protocol_*.json`) are unchanged and still decide
acceptance.

## tie-abstain-v1 (`skillforge/predictive/ties.py`)

The standard predictive skeleton plays the best-scoring legal action and breaks ties toward the lower action id, so NOOP (keep the current heading)
wins every tie. Keeping the heading is not wrong in itself. The variant abstains (returns None, so PPO keeps control) only when two or more actions
share the best score, that is, when no action has a measurable advantage. A unique best action, NOOP included, is still played. The variant is a new
implementation (new hash), applied by SkillForge, and it is labelled as such. It is not a default.

## reward-aligned-v2 (same module, `reward_aligned.V2`; protocol hash `f89a6d195fc4a642`, frozen in the research workspace as `runs/protocol_reward_aligned_v2.json`)

v2 changes only the safety measure. The safety requirement becomes the extra probability of losing the FIRST life within the horizon, the measure
the frozen PPO-relative protocols use; the threshold stays 0.10. Total lives lost is still reported as a diagnostic (`total_lives_lost_diagnostic`).
v2 also asks for a 3,000-state pool and up to 300 branches. v1 is unchanged and keeps its hashes (`ada34d2f60c3a510` spec, `6faa892411b6a48f`
protocol); records made under v1 stay v1.

Limitation found when v2 was first run: the development pool of `configs/discovery_predictive_ppo_option.toml` has no random start actions, so
the deterministic reference policy plays only 31 distinct games (no-op starts 0 to 30). The pool therefore saturates at 1,869 states. More
independent games need random starts, which would change the pool definition and so needs a new version.
