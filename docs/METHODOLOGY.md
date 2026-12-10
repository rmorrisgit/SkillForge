# Methodology: what counts as a useful skill, and how the evaluator decides

This document explains the second acceptance methodology (`acceptance.mode = "specialist"`), why it exists, and exactly what it
requires. The first methodology (`acceptance.mode = "global"`, the default in code and in `configs/discovery.toml`) is unchanged
and remains the research baseline. Commands and module layout are in [DISCOVERY.md](DISCOVERY.md); the skill API is in
[SKILL_API.md](SKILL_API.md).

## 1. The problem with judging every skill as a replacement policy

The original gameplay gates play a skill in every state where it returns an action and require the game to be no worse than the
pathfinding controller playing alone (survival, deaths per step, score, pellets, completion). That question fits a complete
gameplay strategy. It does not fit what hybrid PPO does with a skill: the policy chooses a skill in some states and a primitive
action in others. Three consequences were visible in the recorded runs:

* A specialist that helps in some situations and hurts in others fails forced activation although a selective policy could profit.
  The first ghost-chasing skill is the example: it was rejected on gameplay, while the multi-step selective diagnostic found
  benefit in more states than harm.
* A skill can pass forced activation by being close to the controller, i.e. by adding nothing. The old gates had no measure of
  added capability.
* The gates used one reference (the controller), one horizon and point estimates. With 16 episodes per seed, differences in survival
  of one or two lives are noise.

Evidence from `runs/disc_v4_chase_t05` (Qwen2.5-Coder 7B, ghost chasing, dev gameplay): with the skill acting on about 19 to 21 % of
steps, mean steps survived were 1941 and 1331 against 2794 for the controller. The one-step selective diagnostic of the same
candidates showed 55 of 60 neutral branches, and the multi-step diagnostic (`skill_steps = 20`) showed benefit and harm in
similar numbers. So the unit of evaluation (one action or a short run of actions) changes the conclusion, and the skill API did not
let a skill see the one fact that separates good from bad ghost chases: how long a ghost stays frightened.

## 2. Taxonomy used by the evaluator

`report["profile"]` classifies a candidate deterministically from the stages that ran. It is a description, never the verdict.

| profile | meaning |
|---|---|
| `general_strategy` | passes the paired counterfactual gates and the original forced-activation gates |
| `specialist` | passes the counterfactual gates where it acts, fails the original gates |
| `locally_effective_globally_harmful` | meets its own objective metric, but from the same states the controller does as well or better, or the skill causes lost lives |
| `no_added_capability` | beats nothing it should: not better than a random action sequence, or mostly the controller's own action, or a copy of an accepted skill |
| `misses_objective` | fails the objective's own behavioural requirements |
| `invalid` | fails structural validation |
| `inconclusive` | none of the above |

"Appears useful only because of weaknesses in the evaluator" is handled by requirements, not by a label: the random-action
reference, the same-action rate, the behavioural-duplicate check against the library, the replay integrity check and the use of a
pool that agents never see.

## 3. The specialist protocol

Implemented in `skillforge/discovery/specialist.py` (statistics in `stats.py`). Stages, in order; a later stage runs only when
the earlier ones passed:

1. `structural`: restricted-language validation and smoke run (unchanged).
2. `dev` behaviour: the objective's own metric on development states (unchanged: reliability, legality, determinism, cost, evidence,
   coverage, effect, margin over random, success fraction).
3. `dev_cf`: paired counterfactual evaluation on a development pool (seed 707). Numbers and examples are shown to the agents.
4. `dev_gameplay`: forced activation as a **catastrophe floor** (section 3.3).
5. `heldout` behaviour (unchanged) and `heldout_gameplay` floor.
6. `heldout_cf`: the same counterfactual requirements on a **confirmatory** pool (seed 8101; seed 808 was spent by a pilot and is retired,
   see `evaluation.inspected_seeds` and the seed ledger). Only pass/fail reaches the agents.

A candidate is accepted only when every requirement of every stage passed. No LLM output enters any of them.

### 3.1 The paired counterfactual

Branch points are replayable states from seeded exploration episodes, taken 30 steps apart so that a pool of 2400 states comes from
about 60 separate games (the game is deterministic; each branch is replayed from reset and checked against the stored state). Among the states in the objective's situation where the skill acts and its first action
differs from the controller's, two branches start from the identical state and run for `horizon` = 480 steps (32 seconds of play):

* skill branch: the skill acts and keeps acting while it stays applicable for up to `commit` steps, then the controller plays;
* reference branch: the reference acts for the same number of steps, then the controller plays.

References: `controller` (primary), `random_legal` (seeded random legal actions of the same length) and `keep_direction`
(NOOP of the same length). Commitments evaluated: 1 (one selection followed by the controller) and 20 (the gate). The outcome
is recorded at the checkpoints 20, 60, 120, 240 and 480 steps (the last decides): lost a life, score gained, pellets, power pellets, ghosts eaten, and
the objective's own progress. Per state the outcome is `benefit`, `harm` or `neutral` (differences within the noise bands of
50 points, and 3 pellets for the pellet objective, count as none; losing or avoiding a life dominates).

`commit` is an evaluation device standing in for a policy that keeps choosing the skill. It does not change the action space: in
the hybrid action space one selection is one primitive step (`hybrid.STEPS_PER_SELECTION = 1`).

### 3.2 Requirements (config keys in `[acceptance]`, thresholds in `configs/discovery_specialist.toml`)

Applied to the gate cell (commit 20, final checkpoint, reference controller) unless stated. Bounds are one-sided 95 % seeded percentile
bootstrap bounds over the paired per-state differences, resampling whole games (not states) because states of one game are correlated.

| requirement (`dev_cf:` and `heldout_cf:`) | rule |
|---|---|
| `replay_integrity` | no replayed branch point differs from its stored state |
| `sample_size` | at least `spec_min_branched` = 60 compared states from at least `spec_min_episodes` = 12 separate games |
| `net_benefit` | (share better) minus (share worse) is at least 0.10, and its lower bound at least 0 |
| `score_advantage` | lower bound of the mean game-point gain over the controller is at least 0 |
| `no_catastrophic_downside` | upper bound of extra lives lost per state is at most 0.10, and the share of states where only the skill branch lost a life is at most 0.20 |
| `no_short_term_trap` | net benefit at no checkpoint is below -0.10 (a final gain must not hide an earlier loss) |
| `beats_random_reference` | net benefit against the random-legal sequence is at least 0 |
| `distinct_from_controller` | at least 10 % of the skill's applications differ from the controller's action |
| `dev_cf:novel_vs_library` | when accepted skills exist: agreement of actions on common applicable development states is at most 0.95 for each of them |

Reported with every cell and never gating: net benefit by checkpoint and commitment, the single-step result, benefit and harm
rates, pellet and progress change, strata (distance to the nearest dangerous ghost; frightened time left), and the cause of
skill-only deaths (`direct` = within 2 steps of the skill's last action, `delayed` = later, after the controller resumed).
Strata are descriptive: groups are small and were not chosen to test a hypothesis.

### 3.3 Forced activation as a floor

`dev_game:` and `heldout_game:` keep `matched_scenarios`, `survival`, `death_rate`, `score`, `pellets` and `skill_usage`, with
the `floor_*` thresholds (survival 0.5, deaths per step at most 3 times the controller's plus the slack, score and pellets 0.5). They guard
against a skill that is catastrophic when over-selected or inert; they are not a quality bar. Completion, game-over and stationary
checks are dropped. The report still records whether the original gates would have passed (`original_gameplay`), which separates
`general_strategy` from `specialist`.

### 3.4 Confirmatory evidence

* The confirmatory seed must not be in `evaluation.inspected_seeds` (default: every seed used in earlier experiments:
  101, 202, 303, 404, 505, 606) and must differ from every other seed. In specialist mode the configuration is rejected otherwise.
* The confirmatory pool excludes every state of every other pool.
* `python -m skillforge.discovery protocol` freezes a hash of everything that decides acceptance (`[acceptance]`, `[evaluation]`,
  evaluator version, not the LLM settings). `run` and `evaluate` accept `--protocol FILE` and refuse to run when it differs.
* The report's `protocol` block states the mode, hashes, the confirmatory seed, whether it was fresh and `confirm_looks` (how many
  candidates were evaluated on that pool by this evaluator; each look weakens the evidence, so a final claim should be re-tested on
  a new seed).
* The library refuses a specialist acceptance that is not `confirmatory`.
* A rejected candidate is never promoted: registration happens only inside the discovery workflow, only for a report accepted in that
  run, with the source hash matching.

### 3.5 Statistical limits

States of one game are correlated, so the bootstrap resamples games; with fewer than 3 games no bound exists and the requirements on it
fail. An earlier draft took states 5 steps apart, which put 800 states into 3 games and used state-level intervals; it accepted a control
that the final version rejects. With about 300 compared states from about 60 games the lower bound of the net benefit sits about 0.12
below its point estimate, so net benefits below roughly 0.12 cannot be established (the first calibration pool, 1200 states and 30 games, gave 0.15). Several candidates per objective inspect the same development pool and, through `confirm_looks`,
the confirmatory one: repeated looks inflate the chance that a weak skill passes, so the confirmatory seed is for one confirmation
per final candidate, not for search.

## 4. What the skill API exposes (version 2)

Added: `ghost.frightened_ticks_left` (exact), `ghost.ticks_per_tile`, `player.ticks_per_tile`, `state.level.frightened_ticks`,
`state.time.round_ticks / phase / phase_ticks_left`, `state.stats.ghosts_eaten_this_pellet`. They come from a new read-only native
accessor (`pm_get_timers`, `PacmanEnv.timers()`); the observation structure, game mechanics, rewards and `features_v2` are unchanged,
and so is the WebAssembly build. Already available: maze topology and path distances (`distance_map`, `shortest_path`, tunnel-aware),
danger tiles, ghost direction and mode, pellet and power-pellet tiles. No strategy is implemented for the LLM.

Not exposed: ghost targets and AI internals, future states. Escape routes can be computed from `distance_map` (Pac-Man's distance
against each ghost's) and `neighbors`; no dedicated helper was added because none was needed to express them.

**Information asymmetry.** The PPO observation has none of the timers or the clock. A skill returning `None` when the frightened time is
too short therefore hands the policy timing information through the action mask. A hybrid agent can gain from this without
learning to read a timer; standard PPO cannot. Any hybrid-versus-standard result must state this (every manifest carries
`skill_information`). A control that closes the gap is to give standard PPO the same timers as extra features (not done here: `features_v2` is
unchanged by design).

## 5. Refinement

Changes that address the observed failures:

* **Deterministic diagnosis.** The feedback ends with the largest remaining gaps (measured, required, shortfall, plain meaning),
  because the critic misread PASS/FAIL lines. The PASS/FAIL lines stay authoritative.
* **Behavioural duplicates.** Every report carries a fingerprint of the skill's answers on all development states. A candidate with a
  fingerprint already seen is told so ("change what the skill decides, not how it is written"). Runs report `distinct_behaviours` and
  `behaviour_duplicates`. Evidence: many different implementations produced identical gameplay.
* **Baseline table.** Each row now carries the best achievable one-step effect, the headroom and a fixed reading of what a low
  controller value means (the controller does not pursue power pellets or frightened ghosts by design; a low value is not a weakness
  of the game policy). This targets the repeated power-pellet objective choice.
* **Ranking.** Candidates are ranked by furthest stage, requirements met, then the counterfactual net-benefit lower bound, so a promising candidate is kept.
* **Not changed (no evidence for or against):** prompt length, model choice and CrewAI versus direct orchestration. The
  prompts and the evaluator are independent of the model, and the frozen protocol hash excludes LLM settings, so models can be compared under one protocol.

## 6. Hybrid PPO integration

The architecture already satisfies the stated constraints and tests pin them: fixed frozen manifest per run, one evaluation per skill
per state for both mask and action, deterministic resolution, no LLM at training time. Added: `STEPS_PER_SELECTION = 1` in the training
metadata (a skill is one primitive step, so primitive-step budgets of standard and hybrid runs are matched), `SelectionTelemetry`
(selection and availability rates, never-chosen skills, interpreter cost) and `skill_information` in manifests. Multi-step actions
were deliberately not introduced; `commit` exists only in the evaluator.

## 7. Relation to published work (what was adapted, what was not)

* **Voyager** (Wang et al., 2023): an automatic curriculum, an executable skill library and iterative prompting with environment
  feedback and execution errors. Adopted. Not adopted: Voyager lets the LLM verify its own task success (a self-verification step); here
  the critic is advisory and a deterministic evaluator decides. Voyager's skills are retrieved by description for a planner LLM; here the
  policy selects skills and no LLM runs during play.
* **Eureka** (Ma et al., 2023): LLM-written reward code, many samples per iteration and selection by fitness measured by actually
  training an RL agent, with textual "reward reflection" of training statistics. Adapted: sampling several proposals per round,
  performance-driven selection and refinement from numeric evidence. Not adopted: fitness from full RL training, which is excluded
  here (no PPO runs); the evaluator's counterfactual rollouts are a cheap stand-in and do not measure what PPO will learn.
* **Options** (Sutton, Precup and Singh, 1999): a skill is a policy plus an initiation set. Returning `None` is the initiation set, so judging a
  skill only where it applies is the standard treatment; the forced-activation gate was the departure from it.
* **Affordance-grounded skill selection** (for example SayCan): a skill is chosen where a value or applicability estimate says it can
  succeed. The counterfactual strata and the availability mask play that role here.

## 8. Remaining limitations

* No real LLM has been run under the specialist protocol, and no candidate has passed it (section 9). The effect thresholds (net benefit, score,
  death bounds, floors) are design choices and were not changed after any calibration run. The sampling design (state spacing, resampling
  games instead of states, horizon, pool and minimum sample sizes) was changed after the first calibration run exposed correlated samples
  (section 3.5). A further change would have to be a new protocol version with a new hash and a fresh seed.
* The counterfactual outcome is a proxy for what PPO will learn; the only reference policies are scripted. Comparing against a trained PPO
  checkpoint as reference is possible with the branch runner but not implemented.
* The strata and the frightened-time observations come from small groups (20 to 60 states) and are hypotheses to test on a fresh pool, not findings.
* `commit = 20` assumes a policy that keeps selecting the skill; a policy that does not could realise less than the gate measures.
* Pools come from controller-led play with random exploration noise, not from the states a trained PPO policy reaches, and games are treated
  as independent draws from that one distribution. Selecting scenarios to match PPO's visitation (or stratifying by game phase) is not done.

## 9. Calibration runs under the shipped protocol (probe seeds, not the confirmatory seed)

Run once with `evaluation.specialist.dev_seed = 7073` and `confirm_seed = 8083`, so the shipped seeds then remained unseen (808 was spent later by a pilot; the shipped confirmatory seed is now 8101). Task: the
objective `frightened_present / frightened_distance_gain` (chase edible ghosts). Values are against the controller after 480 steps with
commitment 20; brackets are one-sided 95 % bounds from a bootstrap over games; "games" is the number of separate games behind the states.

| candidate | compared states (games) | better / worse / same | net benefit | score vs controller | extra lives lost per state |
|---|---|---|---|---|---|
| LLM ghost chaser, first version (Qwen2.5-Coder 7B, API 1) | 300 (63) | 125 / 150 / 25 | -0.08 [lower -0.20] | -79 [lower -171] | +0.063 [upper +0.126] |
| LLM ghost chaser, last revision (same run) | 292 (65) | 110 / 162 / 20 | -0.18 [lower -0.29] | -122 [lower -210] | +0.048 [upper +0.107] |
| hand-written, ignores frightened time (control) | 300 (63) | 125 / 149 / 26 | -0.08 [lower -0.19] | -74 [lower -166] | +0.060 [upper +0.122] |
| hand-written, uses frightened time, safety factor 1.0 (control) | 179 (61) | 80 / 86 / 13 | -0.03 [lower -0.17] | -34 [lower -125] | +0.084 [upper +0.157] |
| hand-written, uses frightened time, safety factor 1.5 (control) | 118 (49) | 52 / 56 / 10 | -0.03 [lower -0.17] | -34 [lower -139] | +0.110 [upper +0.180] |
| hand-written, uses frightened time, safety factor 2.0 (control) | 96 (44) | 42 / 45 / 9 | -0.03 [lower -0.18] | -54 [lower -161] | +0.146 [upper +0.227] |

All six are rejected at the development counterfactual stage. The hand-written controls exist only to ask whether the API 2 timing facts
change the outcome; they are not skills of the library, were never registered, and say nothing about what an LLM can discover.
Against the random-action reference the net benefit is +0.00 [lower -0.10] for the first LLM version and -0.06 [lower -0.20] for the
safety-factor 1.5 control.

What this shows and does not show:

* On fresh states, ghost chasing as the controller plays it is not better than the controller, in any variant tried. The retrospective
  benefit of the first ghost chaser (+112.5 points held out; 32 beneficial and 17 harmful states) was not reproduced: the effect is
  indistinguishable from zero or negative.
* A smaller first calibration pool (1200 states, 30 games, seed 7072) showed the safety-factor 1.5 control at +0.14 net benefit, and a
  frightened-time group at +0.36. On the larger fresh pool both vanished (-0.03 and -0.23). That is selection among variants and small
  groups, which is why the strata are descriptive only and why a confirmatory seed is used once per final candidate.
* Every variant loses 0.05 to 0.15 more lives per 480 steps than the controller, and nearly all of those lives are lost after the skill's
  last action (`delayed`), which is consistent with an indirect cost. The controller loses about 0.5 lives per 480 steps.
* Adding the frightened-time facts did not remove that cost. This does not show the timer is useless: the controls use one simple rule. It
  shows that the timer alone does not make ghost chasing a gain over this controller.
* No candidate has passed the protocol, so the gates have not been shown to be attainable and their thresholds have not been tested against
  an accepted skill. The next confirmatory experiment must therefore start with objectives that have more headroom than ghost chasing
  (see the roadmap in the report), and a protocol change after seeing these numbers would have to be a new version with a new hash.
* A forced-activation game with the best-looking control of the first calibration pool (16 matched games) had survival 0.71 of the
  controller's but cleared the first level in every game; the counterfactual does not capture whole-game trade-offs like that, which only a
  hybrid PPO comparison can test.

## 10. Update: the pilot acceptance, and what changed in the baseline

A pilot with the real model (critic arm, seed 2) produced the first candidate accepted under this protocol: a skill that chases the nearest frightened ghost only when it
is within 8 maze steps. It passed `dev_cf` and `heldout_cf` (confirmatory net benefit +0.28, lower bound +0.14), and that single look retired seed 808. On 10 further fresh
pools its net benefit was positive in every one (mean +0.128, sd 0.074) but it passed all requirements in 1 of 10: a small real effect near the protocol's detection limit
and a lucky double pass. It is kept as a diagnostic artifact and was not promoted. The baseline protocol's thresholds did not change. Only seed bookkeeping did: the
confirmatory seed moved to 8101, the inspected-seed list grew, and confirmatory seed use is now recorded in a persistent ledger (so the specialist protocol hash changed).
The downstream-aligned protocol is [PPO_RELATIVE.md](PPO_RELATIVE.md).
