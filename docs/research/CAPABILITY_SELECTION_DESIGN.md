# Capability discovery and learned skill selection: architecture review and experimental design

Status: **review and design only.** Nothing was implemented, trained, discovered, registered, committed or pushed; no frozen protocol, threshold or production rule was touched. Every number below was read from existing artifacts
(`runs/`, the docs on the `skill-discovery` branch) or computed from them read-only; the new analyses are listed in section 12 so they can be reproduced. Evidence tags: **[ours]** measured in this repository,
**[published]** read in the repository's literature review (`docs/research/ARCHITECTURE_REVIEW.md`, `docs/METHODOLOGY.md`), **[recalled]** from memory and not re-read, **[proposal]** this design.

## 0. Verdicts

1. **The strict methodology answers a different question from the research objective.** `ppo_relative` asks whether a skill, forced for up to 20 steps in every state where it acts, beats a fixed reference policy by net benefit >= +0.10
   (lower bound >= 0), eats more pellets, shows no short-term trap and harms two secondary references. That is a *deployment* test of one skill as a standalone override. The objective is to *supply capabilities* to a policy that learns when to use them.
   The strict gate is still the right production standard; it is the wrong gate for deciding which skills PPO may be given in an experiment.
2. **The existing candidates show the mismatch directly.** All three protocol-3 candidates that pass every single-step capability check have the same shape under the strict evaluation: positive net benefit when the ghost is within 3 steps (+0.04, +0.17, +0.08)
   and negative when it is 4 to 8 steps away (-0.11, -0.12, -0.22) [ours, section 3]. A *selector* could use that; an *override* cannot. They fail the strict gate because the skill does not know when to apply itself, which is the part PPO is supposed to learn.
3. **Most of the infrastructure for learned selection exists** (action space, interpreter, masks, manifests, telemetry, reliance probes, fresh evaluation). What is missing is small: an experimental tier between "registered production" and "hand-written diagnostic",
   a capability qualification record, a mask-information control, and a parameter-role audit (section 11).
4. **Challenge to the hypothesis.** In the positive control PPO selected the hand-written restrained flee skill in 0.9% of training decisions and removing it changed one game; it relied entirely on the near-complete controller clone [ours].
   A specialist capability may simply be ignored: skills help mostly where solutions are compressible and mainly through exploration [published, Li et al. 2024]; the flee capability's value is rare events (3 lives lost per game), a hard credit-assignment problem
   for 1M steps at `ent_coef` 0.05. The design therefore includes a hand-written *flee-only* positive control (arm B1) so that a null result for autonomous skills can be read.
5. **Parameter optimization, as run, mostly repaired reliability and moved applicability; it did not improve capability** (section 6).
6. **The 20-step gate and one-step selection differ in magnitude, not in sign for clear cases, and PPO rarely sustains 20 steps** (section 7). Keep the commit length as a separate measurement; do not introduce options.

## 1. What already supports learned skill selection

| Need | Existing component | State |
|---|---|---|
| Action space = primitives + skills, one decision = one environment step | `skills/hybrid.py` `HybridActionSpace`, `skills/hybrid_env.py` `HybridActions`, `STEPS_PER_SELECTION = 1` | complete, tested |
| Skills run in a restricted interpreter, no LLM during training or play | `skills/lang.py`, `skills/runtime.py` | complete |
| Availability masks (skill returns a usable, mask-legal action) | `Resolution.mask`, MaskablePPO | complete; availability = the skill's own applicability |
| Frozen manifests, hashes, loading rules | `skills/library.py` `snapshot`, `nonproduction_<hash>.json`, `hybrid.allow_non_production` | production manifests need accepted LLM skills; non-production only for mock/diagnostic origins |
| Telemetry of selection, availability, commitment | `SelectionTelemetry`, `hybrid_telemetry.json`, `hybrid_eval.jsonl` | complete |
| Matched arms and information controls | `diagnostics/hybrid_pilot.py` (A standard, B hybrid, C timers, D hybrid+timers) | timer control exists; **mask-information control does not** |
| Reliance and circumstance analysis of a trained policy | `diagnostics/hybrid_probe.py`, `hybrid_results.py` (replay, inference-time masking, circumstance tables) | complete for two skills; arbitrary subsets need a loop |
| Independent evaluation trajectories | `diagnostics/fresh_eval.py`, protocol `hybrid_eval_v1` (hash `05337e9445967d07`, seeds 11101/11102 unspent) | complete |
| Candidate generation, dedupe, screening, shortlist | `discovery/sampling.py` independent sampling | complete |
| Capability evidence per candidate | stored `evaluation.json`: `dev:*` single-step requirements, `dev_pcf:*` counterfactual, `no_catastrophic_downside` | exists, but only evaluated in one combination (the strict gate) |
| Display of status, history, parameters, hybrid use | Lab Skill Library | read-only; has no "experimental" tier |

Missing: an **experimental library tier** for LLM skills that did not pass the strict gate (registration refuses any unaccepted candidate by design, and non-production manifests today admit only mock and diagnostic origins);
a **qualification record** with its own version and hash; a **mask-information control**; an **availability-matched decoy**; a **parameter-role audit** and execution-only optimizer mode; **hybrid pilot arms** B1, C, C_info, C_decoy.

## 2. Separating capability from strategy

Three questions, three kinds of evidence, three places they are answered:

| Question | Evidence | Where answered | Status of the answer |
|---|---|---|---|
| Q1 Does it execute reliably? | structural validity, no errors anywhere on sampled states, legal actions, determinism, bounded cost | discovery qualification (single step) | gate |
| Q2 Does it perform its specialist capability? | the intended quantity moves the right way when it acts, better than random legal actions and not a constant or a copy of the controller; multi-step persistence; no catastrophic outcome | discovery qualification (single step, short multi-step, safety) | gate |
| Q3 Does choosing it improve overall performance? | PPO's training and fresh evaluation, with the skill enabled and disabled | hybrid experiment | **measured, never a gate** |

Technical applicability (Q1/Q2: *can the skill produce a sensible action here*) is separate from strategic desirability (Q3: *should it*). In the current format both are written by the LLM in one `if`: for example `0_s7` returns `None` when the ghost is
within 2 steps and acts at 3 or more (a strategic choice that makes it unavailable exactly when the situation is most acute [ours]); `0_s4` acts in 21 of 400 states (5%). Which states a skill is available in is then a strategic prescription written by a 7B model,
and the mask tells PPO about it (section 5). The generic workflow should only require that the skill is *technically* applicable where it can compute a legal action, and measure rather than prescribe the rest.

## 3. Evidence from the existing candidates

### 3.1 What the strict gate rejected, and why

376 candidate records in `runs/`; 70 distinct evaluated sources [ours, read-only]. Failed `dev:*` requirement counts among them: objective_effect 27, success_fraction 26, margin_over_random 25, coverage 19, execution_reliable 18, sufficient_evidence 14, legal_actions 3.
**35 of the 70 pass every single-step requirement** (structural + 9 development requirements); under the strict protocol 3 only 4 of 23 evaluated reach and pass that stage (the others were screened out or failed earlier). Among the 17 policies that ran the strict counterfactual in the feasibility study,
the limiting requirements were `net_benefit` 15, `pellet_advantage` 14, `no_harm_speedrun_ent001_ppo` 13, `no_short_term_trap` 11, `no_catastrophic_downside` 10 [ours, `docs/research/FEASIBILITY_RESULTS.md`]. Only `no_catastrophic_downside` is a safety property; the other four are strategic.
The single-step stage separates degenerate code from working code, not useful from harmful: ten of 16 policies pass it including six with negative net benefit, Pearson correlation of development effect with commit-20 net benefit +0.30 [ours].

Are one-step behavioural metrics sufficient for *capability*? **No, for two reasons.** (i) They are partly tautological: the metric is the change of the quantity the skill computes (maze distance to a ghost), so a trivial chaser scores effect 1.0 with random at -0.01 (older chase candidates [ours]).
They show "does what its description says", not that the behaviour is a competent version of the capability. (ii) A single step cannot show persistence or traps (running into a dead end). They are sufficient for Q1 and partly for Q2; Q2 additionally needs (a) multi-step counterfactual
against a random reference and (b) the catastrophic check, both of which the existing `dev_pcf` stage already computes; neither is a strategy requirement.

### 3.2 The three protocol-3 candidates that qualify on existing evidence

All are the `avoid_ghost_flee` objective, Qwen2.5-Coder 7B, protocol hash `5706baad6327e54e` (protocol 3, development pool 9021, primary reference `speedrun_ppo`). Net benefit is at commit 20, 240 steps.

| Candidate | Source | Sources/behaviour | Available (all / in situation) | Single-step: effect vs random vs controller | Counterfactual vs random ref | Catastrophic: extra-death UB / skill-only death rate | Strict result | Net by ghost distance (within 3 / 4 to 8 steps) |
|---|---|---|---|---|---|---|---|---|
| `0_s16` | `runs/exp_search_p3/independent/s1/.../0_s16` | undeclared; flees to a farther neighbour tile | 301/400 (75%); 50/52 | 0.88 / 0.09 / 0.50 | +0.41 | 0.045 / 0.113 | fails `net_benefit` (-0.05), `pellet_advantage`, `no_short_term_trap`, `no_harm_ent001` | +0.04 (57 states) / -0.11 (93) |
| `0_s7` | `runs/exp_search_p3/independent_opt/s1/.../0_s7` | undeclared; flees to a farther tile, but `return None` at distance <= 2 | 286/400 (72%); 35/52 | 0.83 / 0.05 / 0.34 | +0.43 | 0.092 / 0.153 | same four | +0.17 (23) / -0.12 (127) |
| `0_s4` | `runs/exp_search_p3_decl/independent_opt_required/s1/.../0_s4` | valid declaration (RADIUS, MIN_DISTANCE), optimizer left it unchanged | 21/400 (5%); 21/52 | 0.67 / 0.11 / 0.76 | +0.70 | 0.059 / 0.067 | fails `net_benefit` (-0.04) and `pellet_advantage` only; passes `no_harm_*` and `no_short_term_trap`; on the check pool 9031: net +0.21 (lower bound +0.11), 17 of 19 requirements, failing only the two `no_harm_*` requirements there | +0.08 (64) / -0.22 (41) |

Other protocol-3 candidates that reached the counterfactual and are excluded: Qwen K0 flee `0_v1` (fails `no_catastrophic_downside`, harmful: -0.23 on 9021 [ours]). The older chase and flee runs used the global and specialist protocols and cannot be mixed with these (their reports lack
`action_hist`, so criterion C5 below cannot be checked on them); qualifying them would need re-evaluation under protocol 3. All three qualifying skills are one capability family (escape from a nearby dangerous ghost), so the first arm C tests that family, not a library.
They contain bugs a strict reader would reject (`0_s4` rebinds `distance_map` locally; `0_s7` has the inverted gate); the design deliberately does not repair them, because repairing is LLM or human strategy.

**Pattern:** every qualifying candidate has positive effect within 3 steps and negative effect further out. This is the learned-selection hypothesis in miniature: a tool that is good in a narrow circumstance and bad as an override.

## 4. Is the strict methodology aligned with the objective?

| Aspect | Strict acceptance | Capability objective |
|---|---|---|
| Unit judged | the skill as an override in all states where it acts | the skill as an option PPO may choose or ignore |
| Strategy | skill must be net positive everywhere it acts (net >= 0.10, LB >= 0, pellets, no trap, no harm to 2 references) | strategy is PPO's job |
| Reference | fixed policies, scripted or trained earlier | the policy that is being trained |
| Evidence demanded of a 7B model | the capability *and* its optimal gating | the capability only |
| Result so far | 1 accepted of 376 (older protocol); 0 of 63 under protocol 3 | 3 candidates qualify on existing evidence (one capability family) |
| Right use | production registration, claims about discovered skills that help | selecting what to *train with* in an experiment |

The strict path should stay unchanged as the only route to production and to the claim "autonomously discovered, accepted skills". The experimental path is for the claim "PPO can extract value from an LLM-written capability that is not itself a good strategy",
and its weaker evidence must be labelled everywhere it appears (manifest tier, Lab badge, reports).

## 5. Availability masks: exploration and information

Measured on the saved hybrid runs (replays of the positive control, risk = a life is lost within the next 20 decisions) [ours, section 12]:

| Policy, suite | base risk | ghost within 3 steps (share) | flee available -> risk (not available) | clone silent -> risk (available) |
|---|---|---|---|---|
| hybrid B, `det_noop30` | 3.6% | 5.1% -> 15.8% (otherwise 3.0%) | 15.8% (3.0%) | 13.6% (3.0%) |
| hybrid B, `sto_fixed` | 4.1% | 8.6% -> 19.7% (2.6%) | 19.7% (2.6%) | 27.3% (2.9%) |
| standard A, `det_noop30` | 4.5% | 6.1% -> 17.2% (3.7%) | n/a | n/a |
| standard A, `sto_fixed` | 5.3% | 5.7% -> 30.6% (3.8%) | n/a | n/a |

- **Masks carry risk information.** The flee bit is exactly "a dangerous ghost within 3 maze steps"; the clone going silent marks states with 4 to 9 times the risk of the rest (13.6 to 27.3% against 3%). The observation contains ghost positions and a local wall window, so the information is *derivable*
  by the standard policy (A lives with the same states and the same risk), but a maze-distance and path-existence feature is a computed quantity a flat network learns slowly. Whether the bit helps independently of the action is not separable from the data we have.
- **Masks can also withhold exploration.** A skill available in 5% of states is selectable in 5% of training decisions; `0_s7` cannot be selected at the moment of greatest danger. In the positive control the restrained flee, available 5 to 8% of the time, was chosen 12% of those times and never mattered.
- **Controls (section 9):** `C_info` gives the standard policy the availability bits as observation features with no extra actions (separates the information from the actions), and `C_decoy` gives the skills' exact availability with a neutral action (separates action content from the larger action space and the information).
  A third variant, wide technical availability (skill returns an action wherever it can compute one, with the LLM's strategic gate removed), is **not** in the first experiment: it requires the generator to write `applicable` and `action` separately, a prompt change that belongs to a later study.

Recommendation for the first experiment: keep the skills' availability as written (it is what the existing pipeline produces and what a production skill would have), record availability, and control for its information. Do not let the design claim that PPO "decides when" for a skill whose `None` branch encodes the strategy;
report the availability rate and the share of the capability's situation in which the skill is available (coverage) beside every result.

## 6. Parameter optimization reconsidered

The ablation [ours, `runs/diagnostics/parameter_ablation.json`, protocol 3, search pool 9021, check pool 9031]: 13 candidates with valid declarations, 7 changed by the optimizer, all 7 "better" by the optimizer's own key on both pools, 0 worse, 35 evaluations, 865 s.

| What improved (requirements, before -> after) | Candidates | Parameter move |
|---|---|---|
| 3 -> 4 of 9: `execution_reliable` now passes | 0_s1, 0_s10, 0_s11, 0_s13 | RADIUS 2 -> 1 |
| 3 -> 6 of 9: `execution_reliable`, `sufficient_evidence` and `coverage` now pass | 0_s2, 0_s3 | RADIUS 2 -> 1 |
| 5 -> 6 of 9: `coverage` now passes | 0_s12 | RADIUS 2 -> 3 |
| unchanged | 0_s4, 0_s5, 0_s6, 0_s7, 0_s9, 0_s14 | none |

- In **no** case did `objective_effect`, `margin_over_random` or `success_fraction` start passing, and none reached the counterfactual stage (net benefit is empty for all seven). The optimizer **repaired reliability and widened or narrowed the set of states in which the skill fires**; it did not improve the capability.
- All 13 declared parameters are `PARAM_RADIUS` (13) or `PARAM_MIN_DISTANCE` (3, in 0_s4, 0_s9, 0_s14): thresholds that decide **when** the skill acts (`danger_tiles(state, RADIUS)`, `distance < MIN_DISTANCE`). `0_s12` is a pure gate (`if distance <= PARAM_RADIUS: return opposite(direction)`).
  `0_s2` moves *toward* the furthest dangerous tile (`first_action(state, player_tile, furthest_danger[1])`); at RADIUS 1 its `execution_reliable` failure disappears, most plausibly because fewer states reach the failing call (the error text of the unoptimized variants was not stored, so this is an inference). An optimizer hiding a defect looks exactly like an improvement to its rank key.
- Two kinds of parameter need two policies:

| Kind | Definition (measurable, generic) | Optimizer policy under qualification |
|---|---|---|
| Execution parameter | changing it changes the *action* on states where the skill fires in both settings (action agreement < 95%) but leaves the *availability set* nearly unchanged (Jaccard >= 0.95) | may be optimized for capability quality (effect, margin over random, catastrophic bounds) |
| Gating parameter | changing it changes the availability set (Jaccard < 0.95) and the action on common states little | **frozen at the declared default**; never optimized for fitness. Its range is reported as "applicability profile" and handed to PPO as availability |
| Mixed / reliability-only | changing it flips `execution_reliable` | reported as a defect, not optimized (the candidate does not qualify with an error at the default) |

- The existing optimizer stays as the **comparison arm** (`discovery.optimize_parameters = true`); the new mode (`execution_only`) is additive. The parameter-role audit needs only data the optimizer already produces per evaluated value (availability counts, action histogram, requirement flips)
  plus the per-value applicability set, which the dev stage computes anyway (`applicable`, `usable_in_situation`, `action_hist`); it records them into `parameters.json` (additive fields) or a sidecar.
- The objective used inside optimization should include **applicability non-decrease**: reject a value that shrinks the usable share of the situation by more than 10% relative to the default, so opportunities PPO could exploit are not optimized away.

## 7. Evaluation aligned with execution

| Measurement | Today | Proposed |
|---|---|---|
| Single-step capability | `dev:*` requirements (effect, margin, success fraction) | unchanged; qualification gate Q2 |
| Short multi-step capability | none at the qualification level | counterfactual vs a **random legal reference** at commit 1 and 5 (existing `beats_random_reference` at new commits); gate |
| Strategic multi-step value | commit 20, three references | recorded as the **strategic profile** (net by distance stratum, pellets, trap, harm to references); never a gate in the experimental tier |

Evidence for the mismatch [ours]: commit 1 vs 20 net benefit has Spearman +0.85 and the same sign in 34 of 42 (policy, pool) pairs; magnitude at commit 1 is about 0.4 of commit 20 (mean absolute 0.080 against 0.196); the restrained flee is +0.07 to +0.10 at one step and +0.26 at 20;
it passes the frozen thresholds at commit 1 on 1 of 3 pools (pools overlap 81 to 85%, so even this is one set of openings). Consumption by PPO: 1.5 consecutive selections in training (the clone's 34.9% re-selection is what independent draws at 30.8% would give), 5.6 in deterministic evaluation, with 5.9% of runs
reaching 20 steps [ours, `docs/research/HYBRID_POSITIVE_CONTROL_RESULTS.md`]. A 20-step gate therefore measures a behaviour a high-entropy PPO policy essentially never produces. The mismatch is real in **size** (the benefit a selector can capture one step at a time is about a third to a half of the gated figure) and not in **sign** for the clear cases.
Do not introduce temporally extended skills: the trigger set in `docs/HYBRID_PILOT.md` has not occurred (no result shows value only with commitment). If arm C shows that selection lengthens and performance tracks commitment (reselect rate > 60% with skill benefit), that is the evidence to open an options study.

## 8. Experimental capability qualification (`capability_v1`)

A separate, versioned pathway. The strict protocol, its hashes, thresholds and the production registration rules are not touched; no experimental skill is ever written to a production library or manifest. Name: `acceptance.mode = "capability"`, version `capability_v1`,
with its own protocol hash covering the criteria below, the two evaluation pools and the reference policies.

| ID | Criterion | Source of threshold | Evidence |
|---|---|---|---|
| T1 | structural validity | existing | `structural_validation` |
| T2 | no execution errors on any sampled state, including outside the declared situation | existing (error rate <= 0.0) | `dev:execution_reliable` |
| T3 | only legal actions | existing (masked rate <= 0.0) | `dev:legal_actions` |
| T4 | deterministic (120-state replay) | existing | `dev:deterministic` |
| T5 | bounded cost (mean interpreter steps <= 8000) | existing | `dev:bounded_cost` |
| T6 | sufficient evidence (>= 20 situation states, >= 15 measured) | existing | `dev:sufficient_evidence` |
| C1 | coverage of the declared situation >= `min_coverage` of the objective | existing | `dev:coverage` |
| C2 | objective effect >= `min_effect` | existing | `dev:objective_effect` |
| C3 | margin over a random legal action >= 0.2; success fraction >= 0.6 | existing | `dev:margin_over_random`, `dev:success_fraction` |
| C4 | **not degenerate:** at least 2 distinct actions used and no action in more than 80% of applications | **new** (chosen before looking at pass rates; all 4 protocol-3 candidates have max share 0.33 to 0.43; older reports lack `action_hist`) | `dev.action_hist` |
| C5 | **persistence:** counterfactual net benefit vs the random legal reference >= 0 at commit 1 and at commit 5 (lower bound >= 0 at commit 5) | existing requirement, **new commit values** | `dev_pcf:beats_random_reference` at commits [1, 5] |
| C6 | not a clone of the reference controller (>= 10% of applications differ) | existing | `dev_pcf:distinct_from_controller` |
| S1 | **no catastrophic failure:** extra-death upper bound <= 0.10 and skill-only death rate <= 0.20 at commit 1 and commit 20 vs the primary reference | existing numbers, new commit 1 | `dev_pcf:no_catastrophic_downside` |
| S2 | replayed branches reproduce their stored state; >= 12 episodes and 60 states | existing | `replay_integrity`, `sample_size` |
| S3 | T, C and S hold on **two independent development pools** (protocol 3 starts, different seeds, <= ~5% overlap) | new (EVALUATION_INTEGRITY correction) | pools e.g. 9021 and 9031 |

**Reported, not gating (strategic profile):** net benefit mean and lower bound, pellet advantage, short-term trap, harm to each secondary reference, net by situation stratum, outside-situation firing share (selectivity), blind-spot check (coverage in the most severe situation tercile; `0_s7` would show 0% at distance <= 2),
availability rate, and parameter roles. The blind-spot check is **not** a gate in v1 because a threshold would be tuned on three candidates; it is a pre-registered moderator for arm analysis.

**Not "accept every executable program":** of 376 records, 35 distinct sources pass T and C1 to C3 (older protocols), and under protocol 3 the pass count is 4 of 23 evaluated and 3 after S1. A random-action skill, a constant action, a controller clone, a skill that raises errors anywhere, or one whose
skill-only deaths are high does not qualify. **What it deliberately drops:** `net_benefit`, `pellet_advantage`, `no_short_term_trap`, and `no_harm_<reference>`.

**Labelling:** qualified skills live in a separate library directory (`runs/experimental_library`), records carry `origin = llm`, `tier = experimental`, `status = experimental_qualified`, `qualification = {criteria version, hash, pools, evidence file hashes}` and the strict result (rejected, with reasons).
Manifests are `experimental_<hash>.json` with `production = false`, `tier = experimental`; loading needs `hybrid.allow_non_production = true` (existing), and the manifest builder refuses mixed tiers. The Skill Library page shows a distinct "Experimentally qualified" badge, never "Registered production skill".

## 9. Controlled arms

All arms: speedrun reward, stationary mask, `ent_coef` 0.05, 1,000,000 primitive steps, 8 envs, same network and hyperparameters (the `reference_overrides` of `hybrid_pilot`), seeds 1, 2, 3, training start `noop_max = 0` as before. Evaluate every final model on `hybrid_eval_v1` (100 deterministic + 100 stochastic paired games, fresh seeds 11101/11102).

| Arm | Action space | Skills | Controls what | Exists? |
|---|---|---|---|---|
| **A** standard | 5 | none | baseline | **yes**: `speedrun_1M_maskstationary_seed{1,2,3}` have `training_hash fdc4ee563c7026d5` and `eval_hash 7d0bf23cd2c43538`; `exp_hybrid_A_standard_s1` reproduces seed 1 to the decision (753.8 +/- 152.0 decisions per game in both) [ours] |
| **B** hybrid positive control | 7 | hand-written flee-within-3 + controller clone | pipeline works | seed 1 trained; seeds 2, 3 commands prepared |
| **B1** hand-written specialist only | 6 | flee-within-3 (`diag_001`) only | what a *good* restrained specialist can contribute without the clone; the reference for C | to train |
| **C** autonomous specialists | 5 + k (k = 3) | the qualified flee candidates from section 3.2 (selected by qualification only, never ranked by net benefit); **no clone** | the hypothesis | to train |
| **C_decoy** | 5 + k | same availability as C, action replaced by a neutral legal action | extra action space + availability information + parameters | to build (AST transform, availability equality verified) |
| **C_info** | 5 | none; the k availability bits added to the observation | information in the masks without actions | to build (a `TimerFeatures`-style observation wrapper) |
| **D** strictly accepted | 5 + n | autonomous skills accepted under the strict protocol | production-level | **empty under protocol 3**; the one registered production skill (`chase_edible`, specialist protocol `0fd9204c94866b42`, frightened chase) is a different capability and protocol: a pilot only, never compared as if equal |

Matching: the parameter-count difference is +/-256 weights per extra action (514 for two skills, 0.04% of 1.37M); the control for it is C_decoy. Computational cost is recorded per run (wall, steps per second, interpreter steps per decision) and reported as a result, not matched.
Environment interaction budget is identical in primitive steps (a skill is one step). Seeds are the unit of replication; no pooling of games across runs.

**Preregistered measurements** (fixed before any C run): primary = decisions survived per game and pellets per game on the stochastic fresh suite (all runs lose three lives, so survival is the sensitive quantity; completion is rare for A: 0 of 30); secondary = level-1 completion, ticks to clear, speedrun return,
learning efficiency (first checkpoint at which a run exceeds the A seed-mean survival), compute. Noise to plan with [ours, `exp_hybrid_A_standard_s1`, speedrun seeds 1 to 3]: within-run SD of decisions per game 117 to 193 over those three runs (a 100-game suite gives SE about 12 to 19), run-to-run SD of the mean 52 over the three default-configuration runs (seeds 1 to 3: 754, 694, 798). With 3 seeds per arm the SE of a difference of means is about 42, so a difference of about
120 to 150 decisions (15 to 20%) is the smallest reliably detectable one; smaller effects are not claimed.

**Decision rules (fixed in advance):** C is "better than A" only if every C run exceeds every A run on the primary metric on the fresh stochastic suite and the paired within-run difference is positive with a 95% interval excluding zero in at least 2 of 3 seeds. C versus C_info and C_decoy decides whether the benefit comes from skills; C versus B1 decides whether autonomous skills
match the hand-written specialist. If B1 is null, a null C says nothing about LLM-generated skills (the hypothesis is not testable at this budget with this capability), and the next step is a longer budget or a capability with denser reward, not a conclusion.

### Measuring contribution

| Measurement | Method | Reading |
|---|---|---|
| Skill use | `hybrid_telemetry.json`, `hybrid_eval.jsonl`: selection, availability, chosen when available, run lengths, re-selection, over training | description only; **frequency is not benefit** |
| Circumstance of selection | replay of the saved model (`hybrid_probe`): by ghost distance, level progress, lives | descriptive; shows whether selection is concentrated where the capability helped (the 3.2 table gives the prior: within 3 steps) |
| Inference-time disabling | mask each skill, each pair, all, on fresh paired starts (2^k variants) | reliance, not training counterfactual (out of distribution) |
| Training-time ablation | retrain leave-one-out for skills that matter (C minus skill i) | the causal test; only for retention decisions |
| Learned selection quality | for decision states where a skill was chosen and was available, branch from the same state with the skill vs the policy's best primitive for 240 steps using the existing counterfactual machinery and the trained hybrid policy as the reference | whether PPO selects in beneficial circumstances; expensive, optional (stage 3) |
| Ignored skills | never-chosen skills and skills whose disabling changes nothing | retention candidates for removal |

## 10. Lifecycle (future, not implemented)

| Step | Smallest useful version | Needed |
|---|---|---|
| 1 Train baseline PPO | existing arm A | none |
| 2 Identify weaknesses | `diagnostics/trajectories.py`, evidence file (deaths near ghosts) | exists |
| 3 Generate capabilities | independent sampling (K1 or K1R) | exists |
| 4 Qualify | `capability_v1` | this design |
| 5 Train hybrid PPO | arm C | `hybrid_pilot` arms |
| 6 Measure contribution | section 9 | scripts above |
| 7 Retain or reconsider | rule: keep if disabling lowers the primary metric in >= 2 of 3 seeds; drop if never chosen or disabling changes nothing; re-generate with the evidence of where it was used | a small decision record per skill (`retention.json`) |
| 8 Next capability | repeat from step 2 with the hybrid policy as baseline (the counterfactual reference becomes the trained hybrid policy) | after one iteration shows contribution |

The smallest experimentally useful version is one pass of steps 4 to 6 for one capability family. Nothing here automates the loop.

## 11. Smallest implementation (after approval; none started)

| # | Change | Where | Size |
|---|---|---|---|
| 1 | Qualification checker that reads stored reports and flags T/C/S per candidate, plus a runner for the new counterfactual commits (1, 5) on two pools through the existing evaluator | `diagnostics/qualify_capability.py`, `acceptance.mode = "capability"` (additive config) | ~300 lines + config; reuses `SkillEvaluator` |
| 2 | Experimental library tier and manifest tier flag; registration helper that accepts only a qualification record, never writes the production library | `skills/library.py` (additive), `discovery/cli.py` subcommand | ~200 lines |
| 3 | `parameter_role_audit` and `optimizer = execution_only` | `discovery/params.py`, `sampling.py` (additive options; defaults unchanged) | ~200 lines |
| 4 | Availability features wrapper (C_info) and availability-matched decoy (C_decoy) | `skills/hybrid_env.py`, `diagnostics/make_decoy.py` | ~150 lines |
| 5 | Pilot arms B1, C, C_info, C_decoy in `hybrid_pilot`; subsets loop in `hybrid_probe` | `diagnostics/` | ~150 lines |
| 6 | Lab: "Experimentally qualified" status and qualification view in the Skill Library | `lab/skills.py`, `skills.js` | small |
| 7 | Tests: qualification on frozen reports (accept the three, reject K0 `0_v1`, constant, clone, erroring), manifest-tier refusal, decoy availability equality, execution-only optimizer never changes a gating parameter | `tests/` | ~250 lines |

Not changed: `ppo_relative` (strict), its hash, thresholds, the production registration rules, PPO learning code, rewards, game mechanics, frozen protocols, previous evidence.

### Staged plan and cost

| Stage | Content | Cost on this machine |
|---|---|---|
| 0 No training | items 1 to 4; qualification record for the 3 candidates (commit 1 and 5, two pools: about 12 candidate-pool counterfactuals at ~200 s); decoys; availability audit | about 1 h |
| 1 Pilot, seed 1 | B1, C, C_info, C_decoy (hybrid runs ~28 min, C_info ~10 min); fresh evaluation | about 2.5 h |
| 2 Replication | seeds 2, 3 of B1, C, C_info, C_decoy; B seeds 2, 3 | about 5 h |
| 3 Optional | leave-one-out retraining; branch-based selection value | per skill 28 min per seed |

## 12. Commands

Existing, ready now (nothing launched here). The shared game-core library in the working copy must be rebuilt first (`python pacman_gym\build.py`; the checkout last built it from another branch).

```powershell
# from the repository root
$env:PYTHONPATH='.'
# arm B seeds 2 and 3 (arm A already exists: runs\speedrun_1M_maskstationary_seed{1,2,3})
.\.venv\Scripts\python.exe -m diagnostics.hybrid_pilot --seeds 2 3 | Select-String "B_hybrid"
# fresh, paired evaluation (protocol hybrid_eval_v1), for existing and future runs, after `freeze`
.\.venv\Scripts\python.exe -m diagnostics.fresh_eval freeze
.\.venv\Scripts\python.exe -m diagnostics.fresh_eval evaluate runs\speedrun_1M_maskstationary_seed1 runs\speedrun_1M_maskstationary_seed2 runs\speedrun_1M_maskstationary_seed3 --reference controller --out runs\fresh_eval\A
# replay, reliance and circumstance analysis of a hybrid run
.\.venv\Scripts\python.exe -m diagnostics.hybrid_probe --run-a runs/exp_hybrid_A_standard_s1 --run-b runs/exp_hybrid_B_hybrid_s1 --out runs/diagnostics/hybrid_probe
```

Proposed, to be implemented (names are provisional):

```powershell
# Stage 0: qualification of existing candidates (reads stored reports; new commits need the evaluator)
.\.venv\Scripts\python.exe -m diagnostics.qualify_capability --runs runs\exp_search_p3 runs\exp_search_p3_decl --pools 9021 9031 --commits 1 5 20 --out runs\diagnostics\capability_v1.json
.\.venv\Scripts\python.exe -m diagnostics.qualify_capability --register --from runs\diagnostics\capability_v1.json --library runs\experimental_library
.\.venv\Scripts\python.exe -m skillforge.discovery library snapshot --library runs\experimental_library --tier experimental
.\.venv\Scripts\python.exe -m diagnostics.make_decoy --manifest runs\experimental_library\manifests\experimental_<hash>.json --out runs\decoy_library
# Stage 1: arms (names: A existing; B1 flee-only; C autonomous; C_decoy; C_info)
.\.venv\Scripts\python.exe -m diagnostics.hybrid_pilot --arms B1 C C_decoy C_info --seeds 1 --manifest-c <experimental manifest> --manifest-decoy <decoy manifest>
# Stage 2: evaluation and contribution
.\.venv\Scripts\python.exe -m diagnostics.fresh_eval evaluate <run dirs> --reference controller --out runs\fresh_eval\<arm>
.\.venv\Scripts\python.exe -m diagnostics.hybrid_probe --run-b <run> --variants all_subsets
```

New analyses of this review (read-only, reproducible): the candidate scan (`70 distinct evaluated sources`, requirement tallies, three-candidate table), the parameter-ablation breakdown, the availability-risk table (from `runs/diagnostics/hybrid_probe/*.npz`), the noise estimates (from `evals.jsonl`).

## 13. Transferability

| Concept | Generic (environment-independent) | Supplied by the environment |
|---|---|---|
| Capability objective | name, situation id, metric id, minimum coverage and effect | situation predicates and metric functions (Pac-Man: ghost-distance gain in `danger_near`; Tetris: for example surface-roughness change in `high_stack`) |
| Qualification | T/C/S structure, thresholds, pools, versioning, hashing, record format | reference policies (random legal, scripted controller, a PPO checkpoint), the outcome accounting that defines a catastrophic event (lives lost; topping out) |
| Experimental manifests | tier, hash, action map, `allow_non_production` | primitive action names, skill API and helpers |
| Learned selection | hybrid action space, masks, telemetry, reliance probes, fresh evaluation, retention rules | circumstance bins for analysis, metrics for the primary outcome |
| Contribution measure | disable, leave-one-out, branch value | rendering, replay |

The generic workflow names no gameplay strategy: "ghost avoidance" appears only in the objective menu of the Pac-Man adapter; the qualification code reads `situation`, `metric`, `catastrophic_event` through the adapter. `docs/ARCHITECTURE.md` already lists the adapter seams; the missing one is the outcome accounting
(`catastrophic_event`, per-step `situation intensity` for the blind-spot moderator).

## 14. Literature and positioning

From the repository's review [published unless marked]: **Options** (Sutton, Precup, Singh 1999) [recalled]: a skill is an initiation set plus a policy; our `None` is the initiation set, and `docs/METHODOLOGY.md` already says judging a skill only where it applies is the standard treatment (the forced-activation gate was the departure).
The strict gate keeps the other departure: it judges the skill as a controller, not as an option offered to a high-level policy. **When Do Skills Help RL?** (Li et al., 2024): deterministic skills help exploration more than learning from existing experience and unexpressive macro-actions can hurt; predicts that a narrow flee skill helps little when
the standard policy already explores the dangerous states, and that wide, noisy availability can hurt. **Eureka** (Ma et al., 2023): fitness measured by *actually training RL* per candidate, 16 samples per iteration; our proposal is the same idea at small scale (train with <= 3 pre-qualified candidates) rather than for every candidate, because a 28-minute hybrid run is 10 times a candidate's
evaluation. **Voyager / FunSearch / EoH / LLM-GS**: the LLM proposes, deterministic code scores, selection is algorithmic; consistent with using qualification (deterministic) to select what PPO sees. **SayCan-style affordance** [recalled]: availability as an applicability estimate; our masks play that role and carry information, which is why C_info and C_decoy exist.
Hierarchical RL with learned selection (option-critic, skill-based priors) [recalled, not read in this repository]: the standard result is that the high-level policy often collapses to one or two options; our telemetry already shows that (clone 30 to 45%, flee under 1%), so "ignored skill" is the likely default outcome and must be a pre-registered possibility.

## 15. Risks, limitations and confounds

1. **One capability family, one model, three skills, all buggy.** Arm C tests "PPO with an LLM-written escape tool", not capability libraries; the generalization claim needs other objectives (frightened chase, pellet progress without the controller's planning).
2. **Credit assignment.** Life loss is rare (about 3 per game); a skill available 5 to 75% of the time with delayed benefit may not be learned in 1M steps; B1 is the only guard against reading that as an LLM failure.
3. **Information confound.** Masks carry risk information (5 to 9 times); C_info and C_decoy exist for this and must be run before any claim that skills (rather than their availability) help.
4. **Selection by qualification may still select on noise:** dev pools 9021 and 9031 were used for earlier searches; S3 reduces but does not remove it. The training and fresh evaluation seeds are different, and no candidate is ranked by net benefit, which removes the winner's-curse selection on the strategic metric.
5. **Qualification thresholds C4, C5, S3 and the commit values are new** and are justified, not calibrated; they are frozen before the first C run, and a change is a new version.
6. **Experimental skills could look like production skills.** Mitigation: separate library path, manifest tier, `allow_non_production` requirement, distinct Lab badge, report headers; the strict `register()` is unchanged.
7. **Reference policies in qualification are scripted/older PPOs, not the policy being trained;** the contribution measurement (section 9) is the answer to that.
8. **Power:** 3 seeds detect about a 20% survival difference; smaller effects are reported as not detected. Fresh evaluation fixes the trajectory overlap that made the earlier 83% figure 2 of 6 distinct games.
9. **Determinism and reproducibility:** hybrid runs require the rebuilt game core; training-time library hashes differ from replay builds (the replays reproduced the recorded evaluations exactly).
10. **Compute:** the full plan is about 8 to 9 hours of single-machine training; stages 0 and 1 are 3.5 hours and decide whether stage 2 is worth running.

## Correction after implementation (see docs/CAPABILITY_V1.md)

Wherever this document treats the availability mask as information that leaks into the policy: MaskablePPO does not feed the mask to the network. The mask only restricts which
actions can be sampled. The real confounds are **gating** (the skill's own `None` conditions decide when it can be chosen) and **action-space size**. The planned controls are
therefore C_info (availability bits as observation features, no extra actions: an information upper bound) and C_decoy (same gating, neutral action: separates action content from
gating and action-space size), and the decoy's neutrality is verified rather than assumed. The "lower bound >= 0 at commit 5" persistence condition was dropped as a gate because the
existing requirement records do not contain it; the mean >= 0.10 at commits 1 and 5 is gating.
