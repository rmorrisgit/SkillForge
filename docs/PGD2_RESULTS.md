# PGD-2 results: held-out replication, LLM discovery pilot, candidate screening

Branch `skill-research`, 2026-12-12. No PPO training, no commit. All evidence is in `runs/` (git-ignored); the code is `diagnostics/planner_replicate.py`, `diagnostics/replicate_pool.py`, `diagnostics/capability_screen.py`, `diagnostics/hybrid_warmstart.py`, `configs/pgd2_reactive.toml`, `configs/pgd2_predictive.toml`, `configs/objectives/pgd2/`.

## 1. Data separation

| Role | Seeds | Where |
|---|---|---|
| PGD-1 objective-generation evidence | 9711 (fresh 9711000, random 97110) | `runs/planner_contrast/pilot_9711` |
| Held-out replication | 9811 (fresh 9811000) and 9812 (later-level supplement, fresh 9812000) | `runs/planner_contrast/replicate_9811`, `replicate_9812_later`, pooled in `replicate_pooled.json` |
| LLM discovery (development) | 9911 (`evaluation.ppo_relative.dev_seed`), `screen_only = true`, no confirmatory seed touched | `runs/pgd2/discovery_{reactive,predictive}` |
| Candidate screening | 9921 (fresh 9921000, random 99210) | `runs/pgd2/screen_9921_main` |
| Reserved, unused | confirmatory 9931, 9932 (and the older 9471/9472/9571/9572) | |

The seed ledger (`runs/seed_ledger.json`) was not written to: no confirmatory pool was evaluated.

## 2. Replication (planner as instrument)

Pre-registered criteria (docstring of `planner_replicate.py`) were evaluated per sample by `analyze`: E1 (escape, no frightened ghosts: 20-step planner lowers first-death rate), E2 (escape, no frightened ghosts: 20-step gain under safe_speedrun and profile_combined has lower bound above 0), L1 (later-level, no frightened ghosts: speedrun gain and pellets lower bounds above 0), D1 (20-step gain above 1-step gain).

| Sample | E1 | E2 | L1 | D1 |
|---|---|---|---|---|
| 9811 (escape n=133, later n=44) | true | true | false | true |
| 9812 supplement (escape n=55, later n=42) | false | true | false | false |

Pooled estimates (`replicate_pooled.json`, bootstrap over games, one-sided 95% bounds):
- Escape, n=188 (57 without frightened ghosts). Planner in control for k steps, gain over PPO alone, discounted return over 240 steps:

| k | speedrun | safe_speedrun | profile_combined | planner minus hold, speedrun |
|---|---|---|---|---|
| 1 | +13.1 [6, 21] | +43.5 [28, 60] | +21.0 [12, 31] | n/a |
| 5 | +12.1 [3, 23] | +65.8 [47, 84] | +26.5 [15, 39] | -5.0 [-12, 0] |
| 10 | +19.9 [8, 34] | +89.1 [68, 111] | +37.9 [25, 54] | -0.8 [-9, 8] |
| 20 | +26.9 [14, 42] | +108.4 [87, 132] | +48.8 [34, 66] | +11.5 [1, 23] |
| 40 | +38.4 [24, 55] | +130.7 [109, 155] | +63.7 [47, 82] | +26.7 [14, 41] |

Without frightened ghosts (n=57): 20 steps +29.2 [7, 55] speedrun, +110.4 [73, 149] safe_speedrun; minus hold +21.6 [8, 38]; 40 steps +48.6 [19, 79], minus hold +44.8 [23, 72]. First-death change at 20 steps about -0.2.
- Later-level collection, n=86 (27 without frightened ghosts): 20 steps +10.4 [2, 20] but 1 step -4.8, 10 steps -1.9, 40 steps +7.6; without frightened ghosts +0.5 [-12, 13]; held direction -10 to -12 speedrun; existing `danger_avoid` -32.8 [-46, -21]. Not replicated.

Reading: persistent control matters; a held direction reproduces the planner up to about 10 steps in escape, and a state-dependent sequence is needed beyond that; the later-level collection signal belongs to states with frightened ghosts (where the planner's rollouts use the true ghost RNG) and is not stable.

## 3. LLM discovery pilot (escape only)

Collection was not piloted: it did not replicate. Same model (`qwen2.5-coder:7b`, temperature 0.4, 3 seeds), 6 programmer calls (repairs included) and shortlist 2 per run, same objective (`01_safe_escape.json`, `danger_near`, `danger_distance_gain`), same PPO references, option execution with `commits = [5, 10, 20]`, same static and runtime repair settings. Differences: knowledge bundle (K3 reactive, KP4 predictive; both carry the same mechanics sections) and capability type.

| Arm | Seed | Readable candidates | Result |
|---|---|---|---|
| reactive | 1 | 3 | 0_s1 passed the development behaviour stage (effect 0.87, coverage 1.0, margin over random 0.79); failed development PPO-relative option stage: net benefit, no-catastrophic-downside, pellet advantage, no-short-term-trap and no-harm to the ent_coef 0.01 reference. 0_s3 failed behaviour. |
| reactive | 2 | 2 | both failed the behaviour stage (evidence, coverage, effect) |
| reactive | 3 | 1 shortlisted | 0_s1 passed the development behaviour stage and failed the same development PPO-relative requirements as seed 1 (net benefit, no-catastrophic-downside, pellet advantage, no-short-term-trap, no-harm to the ent_coef 0.01 reference) |
| predictive | 1 | 0 | no readable reply after 3 attempts for either sample |
| predictive | 2 | 2 | both failed behaviour (objective effect, margin over random) |
| predictive | 3 | 2 | both failed behaviour (objective effect, margin over random, success fraction) |

No candidate was accepted or screened by the discovery protocol. At this budget the 7B model does not produce a persistent escape capability that passes; the predictive arm lost more calls to format and API errors. This is a null result for the pilot, not evidence about the arms' ceilings.

## 4. Candidate screening (seed 9921)

Filled in from `runs/pgd2/screen_9921_main/analysis.txt` (see section 5 of the report).

## 5. Pretrained Hybrid PPO preparation

See `docs/PGD2_HYBRID_PLAN.md`. `diagnostics/hybrid_warmstart.py` is implemented and verified (primitive probabilities identical to 1.2e-7 with capabilities masked, value head unchanged, observation space equal to the hybrid environment's). `diagnostics/controls/keep_direction.py` is the persistence-only control capability for arm E.

## 6. Recommended next experiments (short budgets, nothing launched)

1. **Make the discovery gate match the evidence.** The PGD-2 evidence says a useful escape capability must (a) keep control 20 or more steps, (b) end itself when the threat passes, and (c) beat the matched directional hold of the same duration. Add (c) to the screening gate (already in `capability_screen.py`) and run a second discovery round on the escape objective only, with a larger sampling budget (24 calls, shortlist 4), `KP5` for the predictive arm (the compact bundle the existing exp_001 came from), and the same budgets for both arms. Report generated, readable, behaviour-passing and screen-USEFUL counts per arm.
2. **Complement exp_001.** exp_001 (`ra_safe_pellet`) is usable on about 12% of escape states and has the best life-weighted gains (+133 under safe_speedrun, bounds +76 and +186). Ask for capabilities for the other escape states (objective: same situation, availability on at least 40% of them, no loss against exp_001 where both apply).
3. **Targeted recovery demonstrations (DAgger, escape only).** Label states from PPO's own play inside the escape stratum with a 16-step depth-1 lookahead (it keeps 71% of the 20-step planner's speedrun gain and 83% of the safe_speedrun gain; 3.7 ms vs 1.1 ms per decision) and compare imitation loss added during fine-tuning against plain fine-tuning at equal demonstration counts. This tests whether the imitation erosion measured earlier (completion 20% to 3.3%) is a coverage problem at close calls.
4. **Hybrid arms A to F** (`docs/PGD2_HYBRID_PLAN.md`), only after item 1 or 2 produces a USEFUL capability.
5. **Reward evaluation.** Keep `safe_speedrun` and `profile_combined` as screening rewards (speedrun alone understates the escape effect: +27 vs +108 at 20 steps); keep gameplay columns separate. No evidence yet for or against context-dependent rewards; test only inside a Hybrid arm.
