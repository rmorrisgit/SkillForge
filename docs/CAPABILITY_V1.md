# capability_v1: experimental qualification of skills that are meant to be selected

Status: **experimental tier.** It is not an acceptance protocol and never replaces `ppo_relative` (docs/METHODOLOGY.md). The production acceptance, its thresholds, the frozen
protocol files (`runs/protocol_*.json`), the production `Library.register` and all historical evidence are unchanged. Design rationale: docs/research/CAPABILITY_SELECTION_DESIGN.md.

Research question this tier serves: the LLM discovers reusable capabilities, and PPO learns **when and whether** to select them. A capability therefore does not have to be
correct in every state where it can act. It has to be technically reliable, non-degenerate, beneficial where it is used, not catastrophic, and the same on an independent pool.

## 1. What is unchanged and what is new

Kept as is (names as in `diagnostics/feasibility.py` records), required on **each** pool:
`dev:` execution_reliable, legal_actions, deterministic, bounded_cost, sufficient_evidence, coverage, objective_effect, margin_over_random, success_fraction;
`dev_pcf` (gate commit 20): replay_integrity, sample_size, beats_random_reference, distinct_from_controller.

Not gating, reported only: net_benefit, pellet_advantage, no_short_term_trap, no_harm_<reference>, no_catastrophic_downside (replaced by the downside bound below), net benefit by
intensity stratum, selectivity, blind spot, availability rate. The strict gate measures a skill forced to act for 20 steps wherever it applies. That measures the skill's
applicability judgement, which PPO is supposed to learn.

## 2. Frozen criteria (frozen with hash `618719b4e8e16861` in `runs/protocol_capability_v1.json` BEFORE any candidate was evaluated)

| id | criterion | threshold | where |
|---|---|---|---|
| C4a | distinct actions returned in the declared situation | >= 2 | dev state set, per pool |
| C4b | largest action share | <= 0.80 | same |
| C5 | persistence: net benefit versus the random-legal replay at checkpoint 240, primary reference | mean >= 0.10 at commit 1 **and** commit 5 | per pool |
| S1a | death increase, upper bound of the interval, versus the primary reference policy, checkpoint 240 | <= 0.10 at commit 1 **and** commit 20 | per pool |
| S1b | skill-only death rate | <= 0.20 at commit 1 **and** commit 20 | per pool |
| S3 | all of the above on two independent development pools | seeds 9021 and 9031, protocol-3 options (start_random_steps 20, reward_wrapper accounting, outside_branches 30) | both |

Primary reference: `speedrun_ppo`. Commits 1, 5 and 20 are always reported separately; none is averaged. 0.10 is the minimum mean net benefit of the strict protocol, reused as the
only existing scale. The design document's "lower bound >= 0 at commit 5" is not computable from the existing requirement records, so it is not gating; the lower bound is stored.
The spec (`skillforge/discovery/capability.py`, `SPEC`) is hashed; `evaluate` refuses to run if the code and the frozen file differ. Changing a number means a new name (`capability_v2`).

Qualification is a development-pool statement. There is no confirmatory evidence tier for it.

## 3. The experimental tier cannot be mistaken for production

| layer | mechanism |
|---|---|
| origin | records and manifest rows carry `llm_experimental`. It is not in `library.ORIGINS`, so `Library.register` rejects it. Origin `llm` would have produced a PRODUCTION manifest (`production = all(origin == "llm")`), which is the hazard this avoids. |
| library | separate directory `runs/experimental_library`, index file `experimental_library.json`. A production `Library` pointed at it sees no skills. `ExperimentalLibrary.register` raises. |
| registration | `register_experimental` needs a *qualified* capability_v1 record for exactly this source hash, the frozen spec hash, and an LLM provenance (`provider == "ollama"`). |
| manifest | body key `tier: "experimental"` (present only for experimental rows, so existing manifest hashes are unchanged), `production: false`, file `experimental_<hash>.json`. `make_manifest` refuses an untiered manifest with experimental rows and a tiered one with other rows. |
| loading | `hybrid.allow_experimental = true` **and** `hybrid.allow_non_production = true`. Either alone raises. `allow_experimental` cannot unlock a non-experimental manifest. |
| records | training metadata carries `tier` (only for experimental runs); the training hash includes the flags only when set. |

## 4. Procedure and commands

```
.\.venv\Scripts\python.exe -m diagnostics.qualify_capability freeze
.\.venv\Scripts\python.exe -m diagnostics.qualify_capability evaluate --native-library .tmp\native\pacman_core.dll
.\.venv\Scripts\python.exe -m diagnostics.qualify_capability qualify
.\.venv\Scripts\python.exe -m diagnostics.qualify_capability register      # only qualified candidates; writes runs/experimental_library
.\.venv\Scripts\python.exe -m diagnostics.make_decoy --pcf
.\.venv\Scripts\python.exe -m diagnostics.capability_arms --prepare-b1 --experimental-manifest <...> --decoy-manifest <...>
```
`evaluate` runs the three LLM candidates (sources exactly as written) and four hand-written controls (random legal, keep going, flee-within-3, flee-all) through the same criteria
on both pools. The controls show that the criteria reject what they should and accept what they should; they are never registered. Evidence: `runs/diagnostics/capability_v1.json`.

## 5. Information and gating controls (arms)

A MaskablePPO does **not** receive the mask as network input; the mask only restricts which actions can be sampled. The earlier design text that called the mask an information
leak is corrected: the confounds are (a) **gating**, because the skill's own `None` conditions decide when it can be chosen, so a policy that learns to choose it when allowed
inherits the LLM's applicability rule, and (b) **action-space size**. Measured correlation only: states where the flee skill is available carry 5-7x the life-loss risk; states where
the controller clone is silent 4.5-9x.

| arm | actions | skills | availability information | what a difference to the next arm means |
|---|---|---|---|---|
| A | 5 | none | none | baseline; existing `runs/speedrun_1M_maskstationary_seed{1,2,3}` are reused, training hash `fdc4ee563c7026d5` is re-derived and checked |
| B1 | 5+1 | hand-written flee-within-3 (diagnostic origin, production false) | through the mask | positive control: can PPO use a clean flee capability at all? |
| C | 5+N | qualified experimental skills | through the mask | the research arm |
| C_info | 5 | none selectable | N bits as observation features | what C could learn from availability alone (information upper bound). C - C_info is the value of being able to *execute* the capability |
| C_decoy | 5+N | decoys: same control flow, every returned action replaced by keep-going | through the mask, identical gating | C - C_decoy is the value of the capability's *action content*; C_decoy - A is gating plus action-space size |

Same reward (speedrun), network, hyperparameters (the reference run's own config), seeds, evaluation suites, one primitive step per selection. `capability_arms.verify_arms` asserts
that arms differ only in `hybrid.*` keys. The controller-clone skill is excluded from every arm. Remaining differences: C/C_decoy have a larger output layer than C_info/A; C_info has
a larger input; the decoy's keep-going is replaced by the first legal action in the few states where keep-going is illegal (about 1% of states).

The decoy is **verified, not assumed neutral** (`diagnostics/make_decoy.py`, required before the decoy library is written): availability Jaccard >= 0.99 with the original on the
development states; the decoy must fail `objective_effect` and `margin_over_random`; its action agreement with the original, action histogram, and (with `--pcf`) its net benefit and
death increase at commits 1 and 20 are reported. Note that availability is "applies AND the action is legal", so equality is exact for applicability (gating) and approximate for
availability where the original's action is illegal and keep-going is not.

## 6. The `0_s7` inverted applicability condition

`0_s7` returns `None` when the nearest dangerous ghost is within 2 steps, the situation where fleeing matters most. Its source is **not edited**. The investigation is
measurement: `profile` in the evidence file gives, per ghost-distance bin and per exact distance, how many development states the skill is available in, plus the blind-spot
availability (availability at distance <= 2). A skill with zero availability in its most severe bin is reported as such; the criteria do not require coverage there, because
the strict evaluator rewards that behaviour in the within-3 stratum and the blind spot is exactly what the learner must work around. Whether it qualifies is decided by the frozen
criteria only.

## 7. Parameter optimizer: unchanged; future comparison

The existing optimizer is untouched. In `runs/diagnostics/parameter_ablation.json` 7 of 13 candidates were changed; none improved `objective_effect` and none reached the
counterfactual stage; the changed parameters are mostly gating thresholds (for example RADIUS 2 -> 1 for execution reliability). Recorded as a future experiment, not run:
separate **execution parameters** (how the skill acts) from **applicability parameters** (when it applies), optimise only the first (`optimizer = execution_only`), and compare
with the current optimizer on the same candidates with a parameter-role audit (Jaccard >= 0.95 on availability sets counts as "gating unchanged").

## 8. Environment independence and Tetris

`skillforge/discovery/capability.py` contains no game words (a test enforces it). The environment supplies, through `EnvironmentAdapter`: `capability_profile()` (intensity name,
which end is severe, bins, severe bins, neutral action expression, catastrophe name) and `situation_intensity(facts)`. Pac-Man implements them (ghost distance, NOOP, life loss).
A Tetris adapter would supply, for example, stack height as the intensity and a drop-neutral action; the criteria, the tiers and the decoy transform are unchanged. The evaluator
(`diagnostics/feasibility.py`, `ppo_relative`) still imports Pac-Man modules directly (docs/ARCHITECTURE.md), so a second environment also needs its evidence collection and counterfactual replay behind the adapter first.

## 9. Limits

- Development-pool evidence only; 2 pools, each 400 states. Qualification does not predict that PPO will select the skill. In the earlier positive control PPO selected the flee skill in 0.9% of decisions.
- Three seeds per arm detect about a 120 to 150 decision (15-20%) difference in decisions per game (run-to-run SD of the mean 52, within-run SD 117-193).
- Hybrid runs take about 28 minutes, standard runs about 10 minutes at 1M steps.
- Fresh evaluation of C_info and of hybrid runs with experimental manifests is prepared (the configs rebuild their environments), but only the environment construction is tested, not a full evaluation.

## 10. Stage-0 results (development pools 9021 and 9031, spec hash `618719b4e8e16861`, no training)

Evidence: `runs/diagnostics/capability_v1.json`. Net benefit is versus the random-legal replay (the gating reference of C5); the policy-reference numbers are in the file.

| candidate | verdict | failed criteria | net vs random, commit 1 / 5 / 20 (pool 9021 ; 9031) | safety (commits 1, 20) | availability, blind spot (distance <= 2) |
|---|---|---|---|---|---|
| `0_s16` | not qualified | C5 commit 1 on both pools | -0.007 / 0.107 / 0.413 ; 0.087 / 0.167 / 0.373 | pass | 75%, 15/15 |
| `0_s7` | not qualified | C5 commit 1 on both pools; commit 5 on 9021 (0.080) | -0.040 / 0.080 / 0.427 ; 0.075 / 0.128 / 0.338 | pass | 72%, **0/15** |
| `0_s4` | not qualified | C5 commit 1 on both pools | -0.038 / 0.238 / 0.705 ; 0.097 / 0.153 / 0.500 | pass | 5%, 7/15 |
| control: random legal | not qualified | single-step capability, C5, S1 at commit 20 | | fail | |
| control: keep going | not qualified | legal_actions, objective_effect, margin, non-degeneracy, C5 commit 1 | | pass | |
| control: flee-all | not qualified | C5 commit 1 (and commit 5 on 9021, S1 commit 20 on 9031) | | | |
| control: flee-within-3 (the B1 skill) | not qualified | C5 commit 1 on 9021 only (0.074); qualifies on 9031 | 0.074 / 0.395 / 0.568 ; 0.100 / 0.283 / 0.500 | pass | 6%, 15/15 |

All three LLM candidates pass every single-step requirement, the non-degeneracy criteria and the downside bound at commits 1 and 20 on both pools. The only binding criterion is
persistence at commit 1: a single forced step has a small effect, and the best candidate stays below 0.10 on at least one pool. The hand-written positive control fails the same
criterion on one pool. That is a statement about the threshold, not only about the candidates: with about 150 branches per pool, a 0.10 net benefit at commit 1 is near what the
clearest flee skill reaches, so the criterion is close to a noise limit for single-step skills. The criteria were NOT adjusted after seeing this; a change would be a new, separately
frozen `capability_v2` and must be stated as chosen after seeing these data.

`0_s7` investigation (source untouched): zero availability at ghost distance <= 2 (0/15 on both pools) and 100% at distance 3. At distance 4 to 8 it is 65/69. The inverted condition
is confirmed as a blind spot in exactly the most severe states. It does not fail a frozen criterion, because blind spot is reported only.

Decoys (`diagnostics/make_decoy.py --candidates ...`, pool 9021, nothing written): availability is identical (Jaccard 1.0) for all three. The `0_s16` and `0_s7` decoys lose the
capability (`objective_effect` and `margin_over_random` both fail). The `0_s4` decoy does **not**: keep-going still beats random-legal by 0.27 in its 21 gated states, so it would not be
a neutral control for `0_s4`. This is why the decoy is verified. The decoy library is written only when every decoy passes.

Readiness: no experimental library or manifest exists, so arms C, C_info and C_decoy cannot be launched. Arm B1 is ready (manifest `06c4a6b7542e`), arm A already exists.

## 11. Addendum (written after capability_v2 was designed; the results above are unchanged)

Auditing pool independence for capability_v2 showed that the "two independent pools" of capability_v1 were independent only in their counterfactual (branch-point) part. The
single-step stage (`dev:*` requirements, action histogram, availability profile) is seeded by `evaluation.dev_seed` (505), which `build_evaluator(dev_seed=...)` does not change, so
both v1 pools used the same 400 scenarios: the identical availability rates (75.2%, 71.5%, 5.2%) and action histograms of the two pools in section 10 are that effect, not a coincidence.
v1's S3 criterion therefore replicated only the counterfactual measurements. v1 is kept as it was; capability_v2 seeds both parts with the pool seed and measures the overlap
(docs/CAPABILITY_V2.md section 4).
