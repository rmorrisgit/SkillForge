# capability_v2: experimental qualification, second version

Status: **experimental tier, separately versioned.** capability_v1 (docs/CAPABILITY_V1.md), its frozen file `runs/protocol_capability_v1.json`, its evidence
`runs/diagnostics/capability_v1.json` and every earlier result are unchanged. The production acceptance (`ppo_relative`), its thresholds, the frozen protocol files and
`Library.register` are unchanged. Experimental skills live in the separate experimental library (docs/CAPABILITY_V1.md section 3); nothing here registers a production skill.

## 1. Provenance: designed after inspecting capability_v1 results

capability_v2 was written **after** reading the capability_v1 results (docs/CAPABILITY_V1.md section 10): all three LLM candidates passed every single-step requirement and the
downside bound, and failed only persistence (net benefit >= 0.10 versus random-legal at commits 1 and 5); the hand-written flee-within-3 positive control failed the same gate on one
pool. The v2 changes are a response to those data. A v2 verdict is therefore not an independent confirmation of the v1 numbers, and nothing in it should be presented as a prediction
made before the data. What v2 does guarantee: its specification (`skillforge/discovery/capability_v2.py`, `SPEC`, hash recorded in `runs/protocol_capability_v2.json`) was frozen
before any candidate was evaluated on its pools, the pools are fresh (no v1 pool or scenario set), and their independence was measured before freezing.

## 2. What changed

| | capability_v1 | capability_v2 |
|---|---|---|
| single-step requirements, legality, determinism, cost, evidence, coverage, effect, margin over random, success fraction | gate | gate (unchanged) |
| replay integrity, sample size, beats random reference, distinct from controller (commit 20) | gate | gate (unchanged) |
| non-degeneracy (>= 2 actions, largest share <= 0.80) | gate | gate (unchanged) |
| catastrophic downside at commits 1 and 20 (death-increase upper bound <= 0.10, skill-only death <= 0.20) | gate | gate (unchanged) |
| persistence (net benefit >= 0.10 at commits 1 and 5) | gate | **diagnostic only** |
| net benefit, pellet advantage, short-term trap, no-harm per reference, strata, at commits 1, 5, 20 | reported | **reported, all three commits, both references** |
| margin over the constant neutral control (dev mean effect >= control + 0.20) | none | **gate (new)** |
| protocol validation by controls (random and constant rejected, positive accepted, on every pool) | informal | **gate: otherwise every verdict is void** |
| scenario pools | seeds 9021, 9031; single-step scenarios shared (seed 505) | **seeds 9061, 9071 for both the branch points and the single-step scenarios; independence measured** |

The margin over the constant control reuses the production acceptance's own scale for margins (0.20, `min_margin_over_random`). It is the one added gate: it follows from the 0_s4
decoy finding that keep-going already looks useful in many states a gate selects, so "better than random" alone cannot tell a capability from a gate.

## 3. Why each retained requirement is necessary before PPO is given the skill as an action

A hybrid policy selects the skill for ONE step, only when the mask allows it, and learns from reward alone. The skill is therefore an input to learning, not a conclusion.

- **Structural validity, execution reliability, legality.** A skill that does not compile, raises, or returns an action the primitive mask forbids is either unusable or unpredictable. The policy would learn to avoid it, and the experiment would measure the bug.
- **Determinism and bounded cost.** Availability and the executed action must be a fixed function of the state: the mask is the policy's only view of the skill, and a mask that changes between calls is noise. The interpreter runs every step during training.
- **Sufficient evidence and coverage.** A verdict from a few states is not a verdict, and a skill that rarely acts in its declared situation cannot be learned from.
- **Objective effect, margin over random, success fraction.** The skill must do what it declares, better than a uniformly random legal action (the null every action has) and in most applications.
- **Margin over the constant neutral control (new).** Distinguishes a capability from a gate that happens to fire in dangerous states, where doing nothing already looks good.
- **Non-degeneracy.** A skill that returns one action (or nearly always one) is a primitive action behind a gate. It adds nothing PPO could not learn with primitives.
- **Catastrophic downside at commits 1 and 20.** Commit 1 is what PPO actually does (one selection); commit 20 is the worst case of a long commitment. A skill that raises the chance of losing a life, or loses lives by itself, is a trap for the learner and would teach it to avoid the skill rather than to use it well.
- **Beats random reference, distinct from the controller.** The skill must differ from, and beat, behaviour that is already available for free.
- **Independent pools and verified independence.** See section 4.
- **Protocol validation.** A protocol that accepts a random control or rejects a known-good skill cannot be trusted on candidates.

Not required, deliberately: persistence and strategic benefit. Whether selecting a skill pays off *strategically* is what PPO is supposed to learn (that is the research question); requiring
it up front would reject exactly the specialist skills that are only useful at the right moment. They are recorded at commits 1, 5 and 20 (`reported.commits`, both references,
with benefit / harm / neutral counts, and `persistence_v1_rule_would_pass` for continuity with v1).

## 4. Pools: fresh, and independence verified

Seeds do not make independent trajectories by themselves. Findings that shaped the audit (`diagnostics/qualify_capability_v2.py audit`, evidence `runs/diagnostics/capability_v2_pool_audit.json`):

1. The reference policy plays deterministic actions; the variation between its games is the number of initial no-op steps (31 possible values) plus, with the protocol-3 option, 20 random actions. Different pool seeds can therefore replay the same game.
2. capability_v1's two pools used one single-step scenario set (seed 505) for both pools (docs/CAPABILITY_V1.md section 11). In v2 the scenario set is seeded with the pool seed.
3. Frozen independence limits (in the spec): no game prefix of a reference pool may equal one of any earlier pool (share 0), and at most 10% of the states of a pool may equal states of any earlier pool or of the other fresh pool, for the reference points and for the single-step scenarios separately. Earlier pools: 9021, 9031, 9032 and scenario seed 505.
4. The first proposed pair (9051, 9061) FAILED the audit: pool 9051 shared one of 66 game prefixes with pool 9021. It was replaced by 9071 before any candidate was evaluated; the rejected audit is kept (`runs/diagnostics/capability_v2_pool_audit_rejected_seed9051.json`). Pools 9061 and 9071: no shared game prefix with any earlier pool; shared states 0% to 6.6% of the reference points (the 6.6% is 9061 versus 9021; the limit is 10%), 0% to 0.5% of the single-step scenarios.

Shared states below the limit remain (positions near the start of a level are naturally similar across games). They are an overlap of inputs, not of trajectories, and they are reported rather than hidden.

## 5. Controls

Roles (the spec names roles; `diagnostics/qualify_capability_v2.py` maps them to catalogue entries of this environment): random = uniformly random legal action; constant = keep going;
positive = hand-written flee-within-3 (the B1 skill). The hand-written flee-all is evaluated and reported but does not gate. All four are evaluated through the same code as the candidates,
on both pools, with their sources unmodified, and are never registered. A Tetris adapter supplies its own controls under the same roles.

## 6. Decoy control (C_decoy): the 0_s4 investigation

capability_v1's decoy replaced every returned action with keep-going and was verified for availability overlap (>= 0.99) and for losing the single-step capability. For `0_s4` it
failed: keep-going still beat random-legal by 0.27 on the 21 states where the skill acts. Findings and fixes (`diagnostics/make_decoy_v2.py`):

- **Keep-going is not strategically neutral** in states chosen by a gate. It is not assumed neutral: each candidate neutral action is verified, in order (keep-going, then a hashed legal action), by availability, capability loss, and strategic neutrality at commit 1 (the net-benefit interval versus the reference policy contains 0 and the death-increase upper bound is within the safety bound), on every fresh pool.
- **Effective availability is matched exactly.** Availability is "the skill applies AND its action is allowed by the primitive mask". v1's decoy changed the returned action everywhere, so in states where the original's action was illegal (masked) the decoy's legal replacement made it available. The v2 transform replaces the action only where the original's action is legal, so the decoy is masked in exactly the states where the original is masked, and applies in exactly the same states. Equality of the usable and applicable state sets (not a 0.99 overlap) is required and tested state by state in a live game.
- **Action-space dimensions are matched by construction:** one decoy per skill, so the hybrid space is 5 + N and the mask has the same length. C_info has N availability bits and 5 actions.
- A decoy library is written (diagnostic origin, production false) only when every registered skill has a verified decoy.

## 7. Arms and commands

Same arms as docs/CAPABILITY_V1.md section 5 (A, B1, C, C_info, C_decoy), matched in everything but `hybrid.*`. Prefix for run names: `capv2`. The controller-clone skill is excluded from every arm.
Run order that answers the research question first: B1 (can PPO learn to use one clean specialist at all?), then C, C_info, C_decoy once qualified skills exist. Commands are generated by
`diagnostics/capability_arms.py` (see section 9 for the printed commands).

## 8. Limits

- Development pools only; the qualification is not confirmatory evidence and v2 was designed after seeing v1.
- Two pools of 1500 reference points (about 150 branches each) and 400 single-step scenarios each; intervals are wide.
- The 0.20 margin over the constant control and the 10% independence limit are reused scales (the acceptance's margin; the overlap seen between earlier pools, 2.5-6%), not tuned optima.
- The environment adapter supplies the intensity bins, neutral actions and control catalogue; the evaluator still imports Pac-Man modules (docs/ARCHITECTURE.md), so a Tetris port needs those seams first.
- Qualification does not predict that PPO will select a skill (in the earlier positive control the flee skill was selected in 0.9% of decisions).

## 9. Results (fresh pools 9061 and 9071; spec hash `cf106521b536308e`; evidence `runs/diagnostics/capability_v2.json`; no training)

**Outcome: the frozen protocol is void and no skill is qualified.** `protocol_valid = false`: the positive control (flee-within-3) failed the new margin-over-constant-control gate on pool
9061 (0.895 - 0.697 = 0.197 against a threshold of 0.20). Every verdict of the run is void by the rule written before evaluation. Nothing was registered; no experimental library or manifest exists.
Independence passed (section 4). The criteria were not changed after seeing this.

Per-pool gating results, as the frozen criteria would have judged them if the protocol had been valid:

| skill | pool 9061 | pool 9071 | diagnostic: net vs policy at commits 1 / 5 / 20 (9061 ; 9071) |
|---|---|---|---|
| `0_s16` | passes every gate | passes every gate | -0.007 / -0.033 / -0.127 ; -0.040 / -0.027 / +0.047 |
| `0_s7` | fails death-increase bound at commit 20 (0.106 > 0.10) | fails it at commit 1 (0.106) | -0.014 / -0.090 / -0.131 ; -0.070 / -0.008 / 0.000 |
| `0_s4` | fails margin over constant control; death-increase bound at commit 1 (0.102) | fails margin over constant control | -0.062 / -0.115 / -0.031 ; +0.069 / +0.081 / +0.195 |
| control: flee-within-3 (positive) | fails margin over constant control (0.197) | passes | +0.013 / +0.063 / +0.089 ; +0.038 / +0.076 / +0.177 |
| control: flee-all | fails death-increase bound at commit 20 | passes | |
| control: random legal | rejected (effect, success fraction, commit-20 downside) | rejected (effect, margin, success, beats-random) | |
| control: keep going | rejected (legal actions, non-degeneracy, margin) | same | |

What the data say, separately from the verdict:

- **The strategic benefit is not stable between pools.** Net benefit versus the reference policy at commit 1 is within about +-0.07 for every skill and control on both pools, with signs that change between pools; within-3 strata of `0_s16` are -0.17 (65 states) on 9061 and +0.16 (70 states) on 9071. This supports treating persistence and strategic benefit as diagnostics: at this sample size they cannot separate skills.
- **The new margin gate is itself noise-dominated.** The constant control's mean effect on the in-situation scenarios is 0.26 (v1's shared set), 0.70 (9061) and 0.53 (9071); in-situation samples are about 40 to 50 states. A gate that takes a difference against a quantity that moves by 0.4 between scenario sets cannot be calibrated at 0.20. v2 would have accepted `0_s16` on both pools and rejected the positive control by 0.003. This is a defect of the v2 design, found by its own protocol validation; a repair would be a new, separately frozen version, not an edit.
- **Availability mask versus capability on fresh scenarios.** `0_s16` is available in 62% and 65% of the 400 scenarios and in 86 to 87% of the most severe states; `0_s4` in 12% and 8.5% (never in the farthest-ghost states); `0_s7` in 59% and 62% with **0 of 14 and 0 of 15** states at ghost distance <= 2.

### `0_s7` inverted applicability, impact (source untouched)

The blind spot reproduces on scenarios no earlier evaluation saw: zero availability at distance <= 2, full availability at distance 3 to 8. Impact on the counterfactual evidence: it branches in 31 of 65 to 70
within-3 states where `0_s16` branches (it is absent from the nearest ones), and its commit-1 and commit-20 death-increase upper bounds (0.106, 0.106) exceed the bound on one pool each, where `0_s16`'s do not. The effect on
net benefit is not consistent (within-3 net -0.26 on 9061 and +0.13 on 9071, against -0.17 and +0.16 for `0_s16`). With these sample sizes the blind spot cannot be tied to the death-bound violations; what it does establish is that PPO would
get no help from this skill in the most dangerous states, which is itself what a selector would have to learn around. Whether selection can recover from it is an experiment (arm C), not a qualification question.

### Decoy investigation (`diagnostics/make_decoy_v2.py --candidates ...`; `runs/exp_capability_v2/decoy_verification.json`; nothing written)

| skill | keep-going | hashed legal action |
|---|---|---|
| `0_s16` | capability not removed (margin over random 0.52 / 0.39) | not removed on 9061 (0.20), and not neutral at commit 1 on 9071 |
| `0_s7` | capability not removed (0.57 / 0.40) | **verified on both pools**: exact availability, capability removed, neutral at commit 1 |
| `0_s4` | capability not removed (0.60 / 0.34) | not removed on 9061 (0.28); removed on 9071 |

1. **Availability is matched exactly** for every decoy on every pool (usable and applicable sets identical), including states where the original's action is masked. This is the effective-mask matching asked for; the live-game test confirms it state by state.
2. **Keep-going is not neutral.** It beats a random legal action by 0.34 to 0.60 in the states each gate selects, on fresh scenarios, for all three skills. In states chosen for danger, "do nothing" is already a good move compared with a random move. A decoy built on it keeps most of the apparent capability and would make C_decoy a poor control.
3. **A hashed legal action is a better, but noisy, neutral.** It is verified for `0_s7`. For `0_s16` and `0_s4`, one verification fails by a few hundredths to a quarter on one pool (0.20 and 0.28 against 0.20); with 25 to 160 gated states, a single deterministic pseudo-random action per state differs from the random-legal reference by sampling noise alone. This does not show that those decoys are non-neutral; it shows that this verification cannot confirm them at this sample size. No decoy library was written because no skill is registered.

## 10. Arm readiness and exact commands

| arm | ready | why |
|---|---|---|
| A | yes | existing `runs/speedrun_1M_maskstationary_seed{1,2,3}` (config reproduces training hash `fdc4ee563c7026d5`) |
| B1 | **yes** | hand-written flee-within-3 manifest `06c4a6b7542e` (diagnostic origin, production false); independent of any qualification verdict |
| C, C_info | no | no qualified experimental manifest |
| C_decoy | no | needs the qualified skills first; a verified decoy exists only for `0_s7` |

B1 answers the question the whole line of work depends on, without any qualification: when a clean specialist capability is available, does PPO learn to select it, and when? Everything
else (qualification complexity) is secondary to that. Training (about 28 minutes per run, one run at a time or in parallel as resources allow; none was started):

```
.\.venv\Scripts\python.exe -m diagnostics.capability_arms --prefix capv2          # prints these commands and re-checks that the arms are matched
.\.venv\Scripts\python.exe -m skillforge.train --name capv2_B1_s1 --set 'mask.mode="stationary"' --set 'train.checkpoint_freq=200000' --set 'reward.objective="speedrun"' --set 'train.total_timesteps=1000000' --set 'train.seed=1' --set 'hybrid.manifest="runs/exp_hybrid/diagnostic_library/manifests/nonproduction_06c4a6b7542eb9131767b3ff5a70ed6bcea555b4de3c73828b6ededce2171ab1.json"' --set 'hybrid.library="runs/exp_hybrid/diagnostic_library"' --set 'hybrid.allow_non_production=true'
(the same with --name capv2_B1_s2 / --set 'train.seed=2', and capv2_B1_s3 / 3)
```
Fresh evaluation (protocol `hybrid_eval_v1`, seeds 11101/11102; add `--native-library PATH` to avoid the shared DLL):
```
.\.venv\Scripts\python.exe -m diagnostics.fresh_eval evaluate runs/speedrun_1M_maskstationary_seed1 runs/speedrun_1M_maskstationary_seed2 runs/speedrun_1M_maskstationary_seed3 runs/capv2_B1_s1 runs/capv2_B1_s2 runs/capv2_B1_s3 --reference controller --out runs/fresh_eval/capv2_B1
.\.venv\Scripts\python.exe -m diagnostics.fresh_eval compare runs/fresh_eval/capv2_B1 --a speedrun_1M_maskstationary --b capv2_B1_s
```
Once skills are qualified (under any later version) and a manifest exists:
```
.\.venv\Scripts\python.exe -m diagnostics.qualify_capability_v2 register
.\.venv\Scripts\python.exe -m diagnostics.make_decoy_v2
.\.venv\Scripts\python.exe -m diagnostics.capability_arms --prefix capv2 --experimental-manifest runs/experimental_library/manifests/experimental_<hash>.json --decoy-manifest runs/exp_capability_v2/decoy_library/manifests/nonproduction_<hash>.json --decoy-library runs/exp_capability_v2/decoy_library
```
which prints the training commands for C, C_info and C_decoy (seeds 1 to 3) and their fresh-evaluation commands.
