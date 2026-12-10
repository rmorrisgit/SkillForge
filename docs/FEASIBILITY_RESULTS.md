# Feasibility and search diagnostics (phases 1 to 3)

> **Erratum (docs/EVALUATION_INTEGRITY.md).** The three development pools used for "replication" (seeds 9021, 9031, 9032) share 81 to 85% of their observations: the reference policies are deterministic and only 31 no-op openings exist, so different seeds replay the same games. The statements below that a policy "passes on all three pools" therefore describe one set of 31 openings. Re-evaluated with seed-dependent starts (about 5% overlap), the restrained flee (radius 3) gives net +0.05 (lower bound -0.05) and +0.25 (+0.13) at commit 20 on two independent pools and does not pass either (`net_benefit` on one, `no_harm_score_ppo` on the other); radius 4 passes one. The separation of harmful, neutral and useful interventions (random legal and keep-going stay negative) and the comparison of search strategies (duplicates, behaviours) are not affected; the claims of passing and of the parameter-sweep rescue need re-measurement under protocol 3.

All results are **exploratory**. They use the frozen speedrun PPO-relative v2 protocol (hash `b34037ac5e9680fa`, checked before every run) and **development pools only**. No confirmatory seed (9341, 9342) was used, no ledger entry was written, no skill was registered, no PPO was trained. Diagnostic policies are hand-written and are **not** discovered skills. LLM candidates are earlier or new screening candidates, not production skills.

Code: `diagnostics/feasibility.py`, `feasibility_report.py`, `feasibility_pools.py`, `gate_sweep.py`, `independent_sampling.py`. Records: `runs/diagnostics/feasibility_phase1.json`, `feasibility_pool9031.json`, `feasibility_pool9032.json`, `gate_sweep_s{4,6,35}.json`, `gate_replic_{9031,9032}.json`, `runs/exp_sampling/*`.

Configuration differences from the frozen protocol, all exploratory: `commits = [1, 5, 20]` (frozen: `[20]`), so every candidate is branched with 1, 5 and 20 consecutive skill steps from identical start states; two extra development pools (seeds 9031, 9032, neither confirmatory nor previously inspected) to replicate. Thresholds, horizon, checkpoints, branch cap, references, outcome definition are unchanged. "PASS at commit c" means every behaviour requirement and every `dev_pcf` requirement (primary reference and both secondary references) passes when commit c is the gate.

## Phase 1: can the evaluator measure usefulness, and can anything pass?

### Candidates and development pool 9021 (primary reference `speedrun_ppo`, 240-step checkpoint, commit 20)

| policy (class) | dev behaviour | net benefit (lower bound) | branched states / games | protocol result |
|---|---|---|---|---|
| no intervention (control) | fail | n/a | 0 | `sample_size` fails by construction: nothing to compare |
| random legal action (control) | fail | -0.54 (-0.61) | 150 / 21 | harmful |
| keep going (control) | fail | -0.05 (-0.16) | 150 / 20 | neutral |
| controller takeover, every state (diagnostic) | PASS | -0.13 (-0.30) | 150 / 5 | fails 6 requirements |
| controller takeover, danger near (diagnostic) | PASS | +0.06 (-0.10) | 119 / 25 | fails `net_benefit`, `no_harm_ent001` |
| greedy flee fixture (diagnostic) | PASS | +0.02 (-0.13) | 150 / 22 | fails `net_benefit`, `pellet_advantage` |
| greedy flee, any distance (diagnostic) | PASS | +0.03 (-0.13) | 150 / 22 | fails 4 |
| **greedy flee only within 3 steps (diagnostic)** | **PASS** | **+0.26 (+0.11)** | 70 / 21 | **passes every requirement** |
| timer-blind frightened chase (diagnostic) | PASS | -0.33 (-0.47) | 150 / 13 | harmful |
| timer-aware chase, margins 1.0 and 1.5 (diagnostic) | PASS | -0.27 and -0.24 | 150 | harmful |
| Qwen K0 flee v1 (LLM) | PASS | -0.23 (-0.36) | 150 / 21 | harmful, passes dev behaviour |
| Qwen K1 flee v1 (LLM) | fail (effect 0.36) | +0.04 (-0.06) | 139 / 25 | neutral |
| Qwen K2 flee v1, `UP` in danger zone (LLM) | fail (coverage, success) | +0.17 (+0.10) | 35 / 15 | `sample_size` and `no_harm_ent001` fail |
| Llama K0 flee v1 (opposite of ghost direction) | fail | -0.36 (-0.51) | 150 / 19 | harmful |
| Llama K1 flee v2 (constant RIGHT) | fail | -0.17 (-0.26) | 150 / 21 | harmful |
| Qwen pilot ghost chaser (LLM, accepted by an older protocol) | PASS | -0.08 (-0.25) | 71 / 25 | fails 4; not helpful under v2 |

Radius sweep of the same greedy-flee rule (commit 20, pool 9021): radius 1 +0.12 (-0.29), 2 +0.35 (+0.22), 3 +0.26 (+0.11), 4 +0.26 (+0.07), 5 +0.05 (-0.14), no radius +0.03 (-0.13).

**Findings**

- **Something feasible passes.** The greedy-flee rule gated to a ghost within 3 steps passes the full development requirement set at commit 20 on all three development pools (net +0.26, +0.21, +0.24; lower bounds +0.11, +0.07, +0.09). Do not read this as a proof that the protocol is satisfiable in general or that confirmation would pass: it is one policy, selected after looking at pool 9021, and replicated on two further development pools that share the behaviour scenario set.
- **The evaluator separates harmful, neutral and useful interventions.** Random legal action is harmful on every pool (-0.54, -0.53, -0.50). Keep-going is neutral (-0.05, -0.10, 0.00; lower bounds below 0). The restrained flee is useful on every pool. The K0 Qwen candidate that passes the behaviour stage is harmful on every pool (-0.23, -0.31, -0.28). Lower-bound intervals are about 0.13 to 0.17 wide at 150 states from about 21 games, so true effects below about +0.15 are not reliably accepted.
- **Limiting requirements** (failures among 17 policies that ran a counterfactual, commit 20): `net_benefit` 15, `pellet_advantage` 14, `no_harm_speedrun_ent001_ppo` 13, `no_short_term_trap` 11, `no_catastrophic_downside` 10, `no_harm_score_ppo` 5, `sample_size` 3, `beats_random_reference` 2, `distinct_from_controller` 1. The secondary reference `speedrun_ent001_ppo` blocks the most near-passers. Radius 4 (net +0.26, lower bound +0.07 vs the primary) fails only because that reference sees net -0.03 to -0.06. Radius 2 (net +0.35, lower bound +0.22) fails `sample_size` (34 states, need 60) and a behaviour `coverage` of 0.288 (need 0.3).
- **The accepted window is narrow.** Of radii 1 to 5, only 3 passes everything, while radii 2 to 4 are all strongly beneficial against the primary reference. Selectivity, which is where the benefit comes from, is bounded by the coverage, sample-size and secondary-reference requirements.
- **Short-term behaviour is a weak predictor of later benefit.** Ten of 16 policies pass the development behaviour stage, including six with negative net benefit. The Pearson correlation between development mean effect and commit-20 net benefit is +0.30. The behaviour stage rejects degenerate code; it does not rank usefulness.
- **Reference policies differ materially.** For example controller takeover in every state is -0.13 against `speedrun_ppo`, +0.23 against `speedrun_ent001_ppo` and +0.11 against `score_ppo`; the greedy flee within 3 is +0.26, +0.20 and +0.03. A candidate can look useful against one reference and neutral against another.
- **Time course.** Net benefit of the harmful controls is present already at 20 steps and stays; the restrained flee rises from +0.14 at 20 steps to +0.26 at 240. Splitting games into halves leaves the signs of all clear cases unchanged (e.g. random -0.51 and -0.58; within3 +0.24 and +0.29), but half-pool values for small effects (controller takeover, any state: -0.21 and +0.04) vary by more than 0.2.

## Phase 2: commit length 1, 5 and 20

Over 42 (policy, pool) pairs with a counterfactual:

| comparison | Spearman | same sign of net benefit | mean absolute net benefit |
|---|---|---|---|
| commit 1 vs 20 | +0.85 | 34 / 42 | 0.080 vs 0.196 |
| commit 1 vs 5 | +0.92 | 33 / 42 | 0.080 vs 0.133 |
| commit 5 vs 20 | +0.90 | 35 / 42 | 0.133 vs 0.196 |

- **Ranking is preserved, size is not.** The 20-step evaluation gives 2.5 times larger effects than the 1-step one, in both directions (random legal -0.11 at 1 step, -0.54 at 20; restrained flee +0.10 and +0.26). The eight sign disagreements are cases where commit 1 is within about 0.04 of zero (noise level at one step), plus the mid-effect cases `controller takeover danger` (-0.02 at 1, +0.07 at 20) and the `UP` zone candidate (+0.00 to +0.03 at 1, +0.17 to +0.19 at 20).
- **Single-step usefulness exists but is small.** The restrained flee has positive net benefit at commit 1 on every pool (+0.10, +0.08, +0.07) with lower bounds +0.02, +0.02 and 0.00. At the frozen thresholds (mean at least +0.10 and a lower bound at least 0, plus `pellet_advantage`) it passes at commit 1 on one pool of three, at commit 5 on two of three, at commit 20 on all three.
- **Pass pattern by gate commit.** Commit 1: `greedy flee within 3` @9021 only. Commit 5: @9021, @9032. Commit 20: all three pools. No other policy passes at any commit.
- **Conclusion for activation semantics.** The 20-step evaluation does not reverse the verdict for clearly harmful or clearly useful policies, but it inflates magnitudes, so a skill accepted at commit 20 has a single-step benefit of roughly a third (here +0.07 to +0.10) and borderline lower bounds. Whether a hybrid PPO policy that selects the skill one step at a time realises the 20-step benefit depends on how consistently it re-selects it; that needs training evidence, not more evaluation.

## Phase 3: independent sampling against refinement (Qwen2.5-Coder 7B, fixed flee objective)

Independent sampling: first-round K1 prompt (evidence examples drawn with each call's seed), **no previous code, no feedback, no critic**, one attempt per call, generation seeds `generation_seed(base, proposal=k)`. Cheap stages for every sample (structure, development behaviour, 0.08 s each). The expensive `dev_pcf` stage (frozen commit 20, three references, development pool only) for the 3 to 6 best distinct runtime-clean candidates per budget prefix, ranked by development fitness (requirements met, effect margin over random, coverage). Prefix budgets are nested draws of one 64-call stream. Refinement: the existing workflow (K1, critic on, 31 revision rounds, one duplicate retry, at most 64 programmer calls), 2 seeds.

| arm | N | structural valid | runtime clean | exact duplicates | behaviour duplicates | distinct behaviours | dev-pass (distinct) | generation s | cheap s | `dev_pcf` s (candidates) |
|---|---|---|---|---|---|---|---|---|---|---|
| independent seed 1, T 0.2 | 8 | 1.00 | 1.00 | 0.12 | 0.12 | 7 | 3 (3) | 34 | 0.9 | 748 (6) |
| | 16 | 1.00 | 0.94 | 0.31 | 0.33 | 10 | 3 (3) | 48 | 1.4 | 748 (6) |
| | 32 | 1.00 | 0.91 | 0.25 | 0.55 | 13 | 9 (4) | 82 | 3.1 | 787 (7) |
| | 64 | 0.94 | 0.87 | 0.34 | 0.67 | 17 | 10 (5) | 140 | 5.1 | 852 (8) |
| independent seed 2, T 0.2 | 8 / 64 | 1.00 / 0.92 | 0.75 / 0.85 | 0.00 / 0.38 | 0.17 / 0.74 | 5 / 13 | 3 (2) / 11 (4) | 28 / 143 | 0.9 / 5.2 | 560 (5) / 867 (9) |
| independent seed 1, T 0.7 | 8 / 64 | 0.75 / 0.86 | 0.67 / 0.58 | 0.00 / 0.02 | 0.00 / 0.41 | 4 / 19 | 1 (1) / 5 (4) | 17 / 135 | 1.1 / 7.1 | 329 (3) |
| **refinement seed 1** | 8 / 32 (63 calls in all) | 1.00 | 1.00 | 0.88 / 0.94 | 0.88 / 0.97 | **1** | **0** | 11 / 55 (113 for 63 calls) | 0 | 0 |
| **refinement seed 2** | 8 / 32 (63 calls in all) | 1.00 | 1.00 | 0.75 / 0.94 | 0.88 / 0.97 | **1** | **0** | 13 / 58 (115 for 63 calls) | 0 | 0 |

Exact and behavioural duplicates here are fractions of samples; behaviour duplicates are over runtime-clean candidates. The refinement runs evaluated 2 candidates in 63 calls (two critic calls); both seeds produced the same first program.

**Findings**

- **Independent sampling beats refinement on search.** At 64 calls: 13 to 19 distinct behaviours against 1, and 5 to 11 development-passing programs (4 to 5 distinct) against 0. Exact duplicates fall from about 94% to 34 to 38% at temperature 0.2 and to 2% at 0.7.
- **Temperature trades diversity for reliability.** At 0.7 runtime reliability drops from 85 to 87% to 58% and structural validity to 86%, without more development passes.
- **Budget scaling.** Distinct behaviours grow sub-linearly (7, 10, 13, 17 at 8, 16, 32, 64) and behaviour duplicates rise from 12% to 67 to 74%. Development-passing distinct programs: 3, 3, 4, 5. Most mass sits on a few strategy families (greedy flee with different gating).
- **Cheap fitness does not find protocol-passers.** None of the 20 distinct shortlisted programs passes `dev_pcf`. Best valid-sample lower bounds were -0.02, -0.08 and -0.10 (seeds 1, 2, 1 at T 0.7). Two near-misses (net +0.38 and +0.17) fail `sample_size` and `no_harm_ent001` like the K2 `UP` candidate. The development behaviour stage cannot tell a restrained, selective flee from an unselective one, which is what decides the outcome (Phase 1).
- **Cost.** Per candidate: generation about 2.2 s, cheap stages 0.08 s, `dev_pcf` about 100 s (range 10 to 400 s depending on branched states). A 64-sample budget with 8 shortlisted costs about 140 s + 5 s + 850 s; the shortlist dominates (85%). Refinement spent 113 s for 63 calls and produced almost nothing to evaluate.
- **Parameter optimisation closes the gap.** Wrapping three LLM-written greedy-flee programs (samples 4, 6, 35, source unchanged) with a deterministic activation radius gives, on pool 9021 at commit 20:

| wrapped sample | radius 2 | radius 3 | radius 4 |
|---|---|---|---|
| 4 | net +0.38, fails `sample_size`, `no_harm_ent001` | **net +0.27 (lb +0.13): passes all** | net +0.27 (lb +0.09), fails `no_harm_ent001` |
| 6 | net +0.38, same failures | **net +0.28 (lb +0.13): passes all** | net +0.27, fails `no_harm_ent001` |
| 35 | net +0.45, fails 3 | net +0.30 (lb +0.17), fails `no_harm_ent001` and `no_harm_score_ppo` | net +0.22, fails `no_harm_ent001` |

  Samples 4 and 6 at radius 3 also pass on pools 9031 and 9032 (net +0.21 and +0.24 for sample 4; +0.21 and +0.25 for sample 6). Unwrapped, the same programs have net +0.06 and +0.07 with negative lower bounds. A one-parameter sweep turned two of five distinct development-passing programs from rejected to protocol-passing. The wrapper is a diagnostic; it was not produced by an LLM and is not a discovered skill.

## What the evidence supports

1. **The protocol can measure usefulness and something can pass it**, so a negative discovery result is informative. The limiting factors are selectivity-related requirements and the secondary reference, not noise alone.
2. **Refinement is the wrong search procedure for a 7B model**: it spends 94% of its calls on duplicates. Independent sampling is strictly better on every measured axis except raw reliability at high temperature.
3. **The decisive degree of freedom is where a skill acts** (the activation radius), and the LLM did not choose it well. A deterministic one-parameter search over LLM-written decision logic found protocol-passers where sampling alone did not.
4. **Development behaviour fitness is not enough for selection.** Use it as a cheap filter (structure, runtime reliability, dedupe) and spend the counterfactual budget on parameter-expanded variants.
5. **Commit length changes magnitudes, not the ranking.** Activation semantics are not the first thing to change.

## Recommendation

Next change, in this order:

1. **Independent batch sampling** replacing the refinement loop (no previous code in the prompt, deduplicate by code and behaviour before anything else, critic off). Evidence: 0 versus 5 to 11 development-passing programs at 64 calls.
2. **Algorithmic parameter optimisation as the second stage**: expand each distinct runtime-clean candidate into a small deterministic grid of activation parameters (an activation radius from 2 to 5 here) and evaluate the grid with the expensive stage. Evidence: two of five distinct candidates pass after a one-parameter sweep. Its fitness must be separated from acceptance: parameters chosen on a development pool are re-checked on fresh pools, and the confirmatory pools are not used for selection. A multiple-comparison correction should be decided before confirmatory use (about 3 radii times several candidates are compared on a noise of about 0.08).
3. **Defer** population-based evolution and a full scoring-function skeleton until step 2 is measured: the evidence shows one dominant missing capability (selectivity), not general code-search failure. A skeleton with an `applies` radius would be the structured form of step 2.
4. **Do not change activation semantics yet.** Add a hybrid-training positive control first.

Protocol observations to decide separately (versioned, not applied here): the sample-size and coverage requirements and the `no_harm_speedrun_ent001_ppo` secondary reference exclude strongly beneficial restrained skills (radius 2 and 4); the 20-step gate gives about 2.5 times the single-step effect; confirmatory pools remain untouched.

## Limits

- One start-state set family per pool; pools 9021, 9031 and 9032 share the behaviour scenario set and the references.
- 17 policies and 20 sampled candidates is a small catalogue; the radius sweep was designed after seeing pool 9021 (replicated on 9031 and 9032).
- Qwen only, one prompt family (K1), one fixed objective; Llama was not rerun here.
- Prefix budgets are nested within one stream; seeds 1 and 2 at T 0.2 are two replicates, not a distribution.
- The shortlist ranking (requirements met, effect margin) is a heuristic; some strong candidates may have been missed.
- Timing was measured while other jobs ran on the same machine (up to three evaluators in parallel), so `dev_pcf` seconds are upper estimates.
