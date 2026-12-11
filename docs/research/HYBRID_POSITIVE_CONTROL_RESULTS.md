# Hybrid PPO positive control: results of the first matched runs (seed 1)

Runs: `runs/exp_hybrid_A_standard_s1` (standard MaskablePPO) and `runs/exp_hybrid_B_hybrid_s1` (the same agent with two hand-written diagnostic skills added to its action space). One seed per arm, 1,001,472 training steps each, speedrun reward, stationary action mask.

**The two skills are hand-written positive controls** (`origin = diagnostic`, manifest `production = false`): `diag_001` flees a dangerous ghost within 3 maze steps, `diag_002` is a re-implementation of the pathfinding controller. Neither was discovered by an LLM. Everything below measures the **hybrid action architecture**. None of it measures autonomous skill discovery (section 10).

All numbers come from the saved artifacts (`config.json`, `meta.json`, `evals.jsonl`, `eval_history.csv`, `progress.csv`, `monitor/*.csv`, `train_summary.json`, `hybrid_telemetry.json`, `hybrid_eval.jsonl`, `runs/references/7d0bf23cd2c43538/`) and from a **replay of the two saved models** on their own evaluation suites (`diagnostics/hybrid_probe.py`). The replay is not a new experiment: no weights change, no new seed is used, and for both models it reproduces the recorded episodes exactly (score, decisions, ticks, levels, start): the final model on all three suites and the five earlier checkpoints on `det_noop30`. The tables are produced by `python -m diagnostics.hybrid_results` into `runs/diagnostics/hybrid_results/` (`summary.json` holds every number, `tables.md` every table); the charts are in `docs/research/figures/hybrid_positive_control/`.

## 1. Findings

1. **The two runs differ only in the intended hybrid settings** (section 2). The networks differ by construction in the output layer (7 instead of 5 logits, 514 more parameters).
2. **The hybrid agent learned level completion that the standard agent did not, on the start it trained on.** Stochastic evaluation from the training start: 14 of 30 games complete level 1 for B, 0 of 30 for A (exact test p = 1.7e-05). In training, 21.3% of B's episodes clear level 1 against 1.2% of A's, and the first clear comes at about step 32,760 against 178,400.
3. **The reported "83% against 0%" varied-start completion is not 25 independent games.** The 30 `det_noop30` games of B are 6 distinct games (23 of the 25 completions are one game replayed from 12 different no-op starts); A's are 8 distinct games and the controller's 8. Counted by distinct game, B completes 2 of 6 (A 0 of 8, p = 0.16). The 100%/0% `det_fixed` figure is a single game (section 3.2).
4. **The hybrid agent does not beat the skill it was given.** On the same suite the standalone controller completes 7 of 8 distinct games and clears 2.47 levels per game; the controller-clone skill used alone (with the controller as fallback when it is silent) completes 6 of 6 and clears 3.23 levels; B completes 2 of 6 and clears 0.83. B is also slower to clear level 1 (4,775 ticks against 3,855 for the controller).
5. **B depends on the controller-clone skill and hardly on the flee skill.** With the clone's action masked at inference B completes 0 of 30 games; with both skills masked, 0 of 30; with only the flee skill masked, 23 of 30 (1 of 6 distinct games instead of 2 of 6). The policy chooses the clone in 44.6% of final deterministic decisions (29.3% during training) and the flee skill in 0.8% (0.9%).
6. **There is no evidence of a useful combination of primitives and skills.** The primitive actions alone (both skills masked) are as poor as A. Near a dangerous ghost B uses primitives (76% of decisions) and the clone only 8.5%, and the 10 steps before a life is lost contain fewer clone choices and fewer controller-equal actions than other steps in the same circumstance (section 7). That is an association, and part of it is that the clone is silent in 53% of the steps with a ghost within 3 steps.
7. **The cost is 2.7 times the wall-clock time** (1,677 s against 622 s), 3.0 times for training alone (the interpreter runs two skills per decision).
8. **What this supports and what it does not** (sections 10 and 11): the pipeline works (training with availability masks, telemetry, replays, frozen manifests), and PPO learns to use a competent skill. It says nothing yet about discovered skills, which will be narrower, less competent and far less likely to produce effects of this size.

## 2. Configuration check

| key | A standard | B hybrid |
|---|---|---|
| hybrid.allow_non_production | `False` | `True` |
| hybrid.library | `` | `runs/exp_hybrid/diagnostic_library` |
| hybrid.manifest | `` | `runs/exp_hybrid/diagnostic_library/manifests/nonproduction_6b651fc703ffd39a23eb17b35ecc8eff30b3dd99d8d77c51eceb8464b9843350.json` |

Keys compared in `config.json`: 33. Differences in `meta.json` outside the hybrid block: `started` (2026-12-08T16:22:38 vs 2026-12-08T16:44:46), `timer_features` (None vs False), `training_hash` (fdc4ee563c7026d5 vs e8191d373ba1d2a2). Same `eval_hash`: True.

Matched in everything but the hybrid block: seed 1, 1,000,000-step request (both stopped at 1,001,472 = 489 rollouts of 2,048), 8 environments, PPO hyperparameters, `ent_coef = 0.05`, speedrun reward weights, `mask.mode = stationary`, reward normalisation, evaluation protocol (`eval_hash 7d0bf23cd2c43538`), commit `63e915d` (both with a dirty working tree), the same game-core library hash, Python and package versions. `training_hash` differs as designed (it includes the manifest). The observation spaces are identical (`features_v2`, no timers); B adds two actions and their availability mask.

Resolving the arms again with `diagnostics.hybrid_pilot` reproduces both saved `config.json` files exactly and both `training_hash` values (`fdc4ee563c7026d5`, `e8191d373ba1d2a2`), so the seed-2 and seed-3 commands in section 12 are matched to these runs.

Two things the metadata cannot settle: both runs carry `git_dirty = true`, and the game-core library used for training (`3ffeea33...`) no longer exists in this checkout (the file was rebuilt from another branch's source). The replays used a rebuild of the committed source and reproduce both runs exactly, which is the evidence that the game and the code paths are equivalent.

## 3. Performance

### 3.1 Final models

| policy / suite | completed level 1 (95% Wilson interval) | levels cleared | score | level-1 pellet share | pellets per game (all levels) | decisions per game | ticks to first clear | distinct games (completed) |
|---|---|---|---|---|---|---|---|---|
| A standard / det_fixed | 0/1 (0%; 0% to 79%) | 0.00 | 2550 | 0.980 | 239 | 1014 | - | 1 (0) |
| B hybrid / det_fixed | 1/1 (100%; 21% to 100%) | 1.00 | 4340 | 1.000 | 350 | 1240 | 4813 (n=1) | 1 (1) |
| standalone controller / det_fixed | 1/1 (100%; 21% to 100%) | 3.00 | 10560 | - | - | 2836 | 3715 (n=1) | 1 (1) |
| random actions / det_fixed | 0/1 (0%; 0% to 79%) | 0.00 | 370 | - | - | 603 | - | 1 (0) |
| A standard / sto_fixed | 0/30 (0%; 0% to 11%) | 0.00 | 2546 | 0.890 | 217 | 754 | - | 30 (0) |
| B hybrid / sto_fixed | 14/30 (47%; 30% to 64%) | 0.47 | 3109 | 0.911 | 275 | 980 | 4701 (n=14) | 30 (14) |
| standalone controller / sto_fixed | 30/30 (100%; 89% to 100%) | 3.00 | 10560 | - | - | 2836 | 3715 (n=30) | 1 (1) |
| random actions / sto_fixed | 0/30 (0%; 0% to 11%) | 0.00 | 425 | - | - | 580 | - | 30 (0) |
| A standard / det_noop30 | 0/30 (0%; 0% to 11%) | 0.00 | 2649 | 0.946 | 231 | 889 | - | 8 (0) |
| B hybrid / det_noop30 | 25/30 (83%; 66% to 93%) | 0.83 | 3973 | 0.970 | 322 | 1107 | 4775 (n=25) | 6 (2) |
| standalone controller / det_noop30 | 23/30 (77%; 59% to 88%) | 2.47 | 9376 | - | - | 2553 | 3855 (n=23) | 8 (7) |
| random actions / det_noop30 | 0/30 (0%; 0% to 11%) | 0.00 | 463 | - | - | 557 | - | 30 (0) |

Exact two-sided Fisher tests, A against B (completion): det_fixed 0/1 vs 1/1, p = 1; sto_fixed 0/30 vs 14/30, p = 1.7e-05; det_noop30 0/30 vs 25/30, p = 5.5e-12.

The suites: `det_fixed` is one deterministic game from the training start; `sto_fixed` is 30 stochastic games from that same start (independent games); `det_noop30` is 30 deterministic games whose only variation is a no-op count (section 3.2). "Distinct games" counts games with different outcomes (score, ticks, clear times); the number in brackets is how many of those completed level 1. Random actions never complete a level. Every policy, including the controller, loses all three lives in every game (`deaths = 3`): a game ends only at game over, so survival is read from decisions per game.

### 3.2 The varied-start suite has few distinct games

The only variation between the 30 games is a no-op count drawn from 0 to 30 (17 different counts), and the game opens with an automatic run to the left that most actions do not change (replaying the first 40 steps from reset gives the same Pac-Man positions for a no-op and for "left" through step 18). A no-op prefix therefore often changes nothing: for B the counts 1 to 18 give one single game, for A and the controller the counts 1 to 9 give one game and 13 to 18 another. The same issue was found for the discovery pools (docs/EVALUATION_INTEGRITY.md, section 1).

| policy | game | episodes | no-op starts | level 1 completed | levels | score | ticks to first clear |
|---|---|---|---|---|---|---|---|
| A | 1 | 14 | 1,2,3,4,5,6,9 | no | 0 | 2550 | - |
| A | 2 | 7 | 13,16,17,18 | no | 0 | 2710 | - |
| A | 3 | 2 | 12 | no | 0 | 2530 | - |
| A | 4 | 1 | 22 | no | 0 | 2820 | - |
| A | 5 | 2 | 24 | no | 0 | 2620 | - |
| A | 6 | 1 | 28 | no | 0 | 2930 | - |
| A | 7 | 2 | 23 | no | 0 | 3380 | - |
| A | 8 | 1 | 27 | no | 0 | 1980 | - |
| B | 1 | 23 | 1,2,3,4,5,6,9,12,13,16,17,18 | yes | 1 | 4340 | 4813 |
| B | 2 | 1 | 22 | no | 0 | 2230 | - |
| B | 3 | 2 | 24 | no | 0 | 2220 | - |
| B | 4 | 1 | 28 | no | 0 | 2370 | - |
| B | 5 | 2 | 23 | yes | 1 | 3870 | 4335 |
| B | 6 | 1 | 27 | no | 0 | 2590 | - |
| controller | 1 | 14 | 1,2,3,4,5,6,9 | yes | 3 | 10560 | 3715 |
| controller | 2 | 7 | 13,16,17,18 | no | 0 | 3160 | - |
| controller | 3 | 2 | 12 | yes | 1 | 5140 | 4497 |
| controller | 4 | 1 | 22 | yes | 4 | 14290 | 3549 |
| controller | 5 | 2 | 24 | yes | 4 | 14500 | 3825 |
| controller | 6 | 1 | 28 | yes | 6 | 18300 | 3589 |
| controller | 7 | 2 | 23 | yes | 3 | 10480 | 4614 |
| controller | 8 | 1 | 27 | yes | 6 | 18500 | 3645 |

Completed distinct games: A 0/8, B 2/6, controller 7/8. Exact two-sided Fisher on distinct games: A vs B p = 0.16; B vs controller p = 0.091.

Counted by distinct game, the 83% of B is 2 of 6, the controller's 77% is 7 of 8, and the clone skill alone completes 6 of 6. The episode-weighted figures reverse the ranking of B and the controller because one game that B wins is replayed 23 times and one game the controller loses is replayed 7 times. The step in B from 6 of 30 episodes (600k) to 25 of 30 (800k) is three large games turning from lost to won (one game of 17 episodes at 600k, two of 9 episodes at 800k): 4 of 10 distinct games at 600k, 6 of 10 at 800k. The number of distinct games for B also changes between checkpoints (6 to 10), so the unit of analysis is not stable.

The suite is useful for detecting a large change, not for estimating a rate. The stochastic suite does not have this problem for the stochastic policy (30 different games), but it measures one start only.

### 3.3 Learning curves

![completion, sto_fixed](figures/hybrid_positive_control/curve_completion_sto_fixed.svg)
![completion, det_noop30](figures/hybrid_positive_control/curve_completion_det_noop30.svg)
![completion, det_fixed](figures/hybrid_positive_control/curve_completion_det_fixed.svg)
![pellet share, sto_fixed](figures/hybrid_positive_control/curve_fraction_sto_fixed.svg)
![pellet share, det_noop30](figures/hybrid_positive_control/curve_fraction_det_noop30.svg)
![score, det_noop30](figures/hybrid_positive_control/curve_score_det_noop30.svg)

| checkpoint | suite | A completed | B completed | A distinct games completed | B distinct games completed | A score | B score | A pellet share | B pellet share | A decisions/game | B decisions/game | B ticks to clear |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 200000 | det_fixed | 0/1 | 0/1 | 0/1 | 0/1 | 2740 | 2830 | 0.975 | 0.930 | 1138 | 775 | - |
| 200000 | sto_fixed | 0/30 | 6/30 | 0/30 | 6/30 | 2169 | 2757 | 0.772 | 0.871 | 765 | 861 | 4770 |
| 200000 | det_noop30 | 0/30 | 2/30 | 0/5 | 1/7 | 2662 | 2864 | 0.952 | 0.945 | 1051 | 795 | 5047 |
| 400000 | det_fixed | 0/1 | 1/1 | 0/1 | 1/1 | 2600 | 4650 | 0.934 | 1.000 | 735 | 1320 | 4319 |
| 400000 | sto_fixed | 0/30 | 7/30 | 0/30 | 7/30 | 2335 | 2728 | 0.833 | 0.892 | 757 | 922 | 5262 |
| 400000 | det_noop30 | 4/30 | 7/30 | 2/5 | 4/8 | 2842 | 3072 | 0.936 | 0.914 | 802 | 946 | 4507 |
| 600000 | det_fixed | 0/1 | 1/1 | 0/1 | 1/1 | 2920 | 4770 | 0.967 | 1.000 | 939 | 1121 | 4251 |
| 600000 | sto_fixed | 0/30 | 6/30 | 0/30 | 6/30 | 2582 | 2773 | 0.897 | 0.906 | 833 | 900 | 5290 |
| 600000 | det_noop30 | 0/30 | 6/30 | 0/8 | 4/10 | 2613 | 3417 | 0.881 | 0.977 | 842 | 927 | 4316 |
| 800000 | det_fixed | 0/1 | 1/1 | 0/1 | 1/1 | 2780 | 6040 | 0.992 | 1.000 | 874 | 1639 | 4569 |
| 800000 | sto_fixed | 1/30 | 7/30 | 1/30 | 7/30 | 2513 | 2658 | 0.878 | 0.882 | 817 | 880 | 4790 |
| 800000 | det_noop30 | 7/30 | 25/30 | 1/8 | 6/10 | 2890 | 5406 | 0.963 | 0.985 | 904 | 1405 | 4575 |
| 1000000 | det_fixed | 0/1 | 1/1 | 0/1 | 1/1 | 2560 | 6020 | 0.984 | 1.000 | 1143 | 1623 | 4167 |
| 1000000 | sto_fixed | 0/30 | 16/30 | 0/30 | 16/30 | 2432 | 3250 | 0.892 | 0.900 | 787 | 1013 | 4903 |
| 1000000 | det_noop30 | 0/30 | 26/30 | 0/8 | 3/6 | 2606 | 5393 | 0.956 | 0.989 | 954 | 1447 | 4158 |
| final | det_fixed | 0/1 | 1/1 | 0/1 | 1/1 | 2550 | 4340 | 0.980 | 1.000 | 1014 | 1240 | 4813 |
| final | sto_fixed | 0/30 | 14/30 | 0/30 | 14/30 | 2546 | 3109 | 0.890 | 0.911 | 754 | 980 | 4701 |
| final | det_noop30 | 0/30 | 25/30 | 0/8 | 2/6 | 2649 | 3973 | 0.946 | 0.970 | 889 | 1107 | 4775 |

Reading the curves:

- **Stochastic completion** (the robust suite): B 6, 7, 6, 7, 16 and 14 of 30 at 200k, 400k, 600k, 800k, 1M and final; A 0, 0, 0, 1, 0, 0 of 30. B was already ahead at 200k and improved late; A never did.
- **Level-1 pellet share**: both policies collect most pellets of the first level (final models: A 0.89 stochastic and 0.95 varied start, B 0.91 and 0.97). The difference is whether the last pellets are collected before the three lives are gone.
- **Standard A is unstable under deterministic evaluation**: 0, 4, 0, 7, 0 of 30 episodes at 200k to 1M, which are 0, 2, 0, 1, 0 of 5 to 8 distinct games. The policy is nearly uniform (mean entropy 1.18 nats of a possible 1.61; top probability 0.47), so the argmax flips between checkpoints. B is flatter still (1.40 of 1.95, top probability 0.41).
- **Score and decisions per game** of B rise from 2,864 and 795 (200k) to 3,973 and 1,107 (final) on `det_noop30`; A stays between 2,600 and 2,900 points and 800 to 1,050 decisions. The standalone controller scores 9,376 with 2,553 decisions per game because it keeps clearing levels.

### 3.4 Training episodes

![training clear rate](figures/hybrid_positive_control/curve_train_clear_rate.svg)
![training return](figures/hybrid_positive_control/curve_train_mean_return.svg)
![training episode length](figures/hybrid_positive_control/curve_train_mean_length.svg)
![rollout ep_rew_mean](figures/hybrid_positive_control/curve_progress_ep_rew_mean.svg)
![entropy loss](figures/hybrid_positive_control/curve_progress_entropy_loss.svg)
![explained variance](figures/hybrid_positive_control/curve_progress_explained_variance.svg)

| window | A episodes | A clear rate | A return | A length | B episodes | B clear rate | B return | B length | B 2+ levels |
|---|---|---|---|---|---|---|---|---|---|
| 0k-100k | 160 | 0.0% | 791 | 608 | 123 | 4.1% | 1496 | 781 | 0 |
| 100k-200k | 136 | 0.7% | 1477 | 730 | 121 | 9.9% | 1811 | 830 | 0 |
| 200k-300k | 132 | 0.8% | 1604 | 760 | 123 | 11.4% | 1843 | 813 | 0 |
| 300k-400k | 131 | 0.0% | 1690 | 759 | 121 | 17.4% | 2005 | 833 | 0 |
| 400k-500k | 127 | 0.8% | 1728 | 795 | 114 | 16.7% | 2036 | 860 | 0 |
| 500k-600k | 125 | 0.8% | 1756 | 790 | 112 | 19.6% | 2134 | 892 | 0 |
| 600k-700k | 129 | 1.6% | 1757 | 781 | 98 | 32.7% | 2395 | 996 | 0 |
| 700k-800k | 126 | 4.0% | 1791 | 790 | 103 | 43.7% | 2613 | 1012 | 0 |
| 800k-900k | 131 | 3.8% | 1804 | 776 | 103 | 38.8% | 2496 | 974 | 0 |
| 900k-1000k | 133 | 0.0% | 1729 | 750 | 104 | 26.9% | 2298 | 922 | 0 |

Episodes clearing level 1 in training: A 16 of 1330, B 240 of 1125. First recorded clear at about step 178400 (A) and 32760 (B).

B clears level 1 in 4% of episodes in its first 100k steps and in 44% at its best (700k to 800k), then falls to 27% in the last window, so the final model is not B's best training policy (the final evaluation is reported throughout; no checkpoint was selected). No training episode of either run clears two levels. Training return: A plateaus at about 1,800, B reaches 2,000 to 2,600 after 300k steps. The value function of A is well fitted (explained variance 0.97); B's is less steady (0.47 at 200k, 0.93 at the end), consistent with a larger and less stationary action set.

### 3.5 Computational cost

|  | A standard | B hybrid | B / A |
|---|---|---|---|
| wall_seconds | 622.4 | 1676.8 | 2.69 |
| train_seconds | 377.8 | 1122.4 | 2.97 |
| eval_seconds | 244.6 | 554.4 | 2.27 |
| steps_per_second | 1609.1 | 597.3 | 0.37 |
| steps_per_second_excluding_eval | 2651.1 | 892.3 | 0.34 |
| skill interpreter steps per decision | - | 1324 | - |

Policy parameters: A 1,367,046, B 1,367,560; action head A [5, 256], B [7, 256]; observation keys identical: True.

Both runs were trained on the same machine one after the other, so the times are comparable but not isolated benchmarks. The skill interpreter (1,324 interpreter steps per decision for the two skills, which run on every decision) accounts for the difference in throughput; the policy network is the same size within 0.04%.

## 4. What the hybrid policy selects

![selection share, det_noop30](figures/hybrid_positive_control/curve_selection_det_noop30.svg)
![selection share, sto_fixed](figures/hybrid_positive_control/curve_selection_sto_fixed.svg)

**Over training** (stochastic policy, 8 environments, 1,001,472 decisions):

| action | chosen share | available share | chosen share when available |
|---|---|---|---|
| noop | 18.4% | 97.7% | 18.8% |
| up | 13.5% | 98.9% | 13.6% |
| down | 13.8% | 99.0% | 13.9% |
| left | 11.9% | 99.1% | 12.0% |
| right | 12.2% | 99.1% | 12.3% |
| diag_001@v1 | 0.9% | 7.7% | 12.0% |
| diag_002@v1 | 29.3% | 95.2% | 30.8% |

Skills chosen in 30.2% of decisions. Skill runs: 200,050; mean run length 1.51, longest 23; re-selection when still available 34.4%; histogram {'1': 135708, '2-4': 60743, '5-9': 3497, '10-19': 101, '20+': 1}; per skill {"diag_001@v1": {"runs": 7948, "mean_run_length": 1.175, "max_run_length": 7, "reselect_rate_when_available": 0.178}, "diag_002@v1": {"runs": 192102, "mean_run_length": 1.527, "max_run_length": 23, "reselect_rate_when_available": 0.349}}.

**At each evaluation** (`hybrid_eval.jsonl`):

| checkpoint | suite | decisions | primitive | flee | clone | flee available | clone available | mean run | max run | re-select |
|---|---|---|---|---|---|---|---|---|---|---|
| 200000 | det_fixed | 775 | 27.0% | 2.8% | 70.2% | 10.2% | 93.9% | 10.48 | 90 | 92% |
| 200000 | sto_fixed | 25825 | 67.3% | 1.3% | 31.3% | 8.0% | 94.3% | 1.57 | 13 | 37% |
| 200000 | det_noop30 | 23862 | 70.5% | 0.5% | 29.0% | 7.8% | 94.3% | 3.76 | 90 | 74% |
| 400000 | det_fixed | 1320 | 68.3% | 0.4% | 31.4% | 4.9% | 96.7% | 2.91 | 30 | 67% |
| 400000 | sto_fixed | 27650 | 74.0% | 1.1% | 24.9% | 7.9% | 94.7% | 1.37 | 10 | 28% |
| 400000 | det_noop30 | 28375 | 79.4% | 0.7% | 20.0% | 8.8% | 93.2% | 2.46 | 34 | 60% |
| 600000 | det_fixed | 1121 | 59.9% | 0.0% | 40.1% | 5.0% | 97.7% | 4.63 | 49 | 79% |
| 600000 | sto_fixed | 26993 | 71.7% | 0.7% | 27.6% | 7.0% | 95.4% | 1.42 | 11 | 30% |
| 600000 | det_noop30 | 27798 | 59.4% | 0.1% | 40.5% | 7.5% | 95.2% | 4.30 | 53 | 77% |
| 800000 | det_fixed | 1639 | 70.5% | 0.0% | 29.5% | 8.4% | 93.5% | 3.90 | 25 | 76% |
| 800000 | sto_fixed | 26391 | 76.3% | 0.2% | 23.5% | 6.1% | 96.4% | 1.39 | 10 | 28% |
| 800000 | det_noop30 | 42153 | 77.5% | 0.0% | 22.5% | 6.3% | 95.3% | 3.25 | 59 | 70% |
| 1000000 | det_fixed | 1623 | 54.8% | 3.9% | 41.3% | 9.9% | 94.8% | 4.21 | 41 | 79% |
| 1000000 | sto_fixed | 30385 | 67.3% | 1.5% | 31.2% | 8.4% | 95.1% | 1.59 | 14 | 38% |
| 1000000 | det_noop30 | 43397 | 54.6% | 3.5% | 41.9% | 9.7% | 94.6% | 4.37 | 81 | 80% |
| final | det_fixed | 1240 | 55.1% | 0.7% | 44.2% | 5.2% | 93.8% | 5.63 | 41 | 83% |
| final | sto_fixed | 29406 | 65.3% | 1.7% | 33.1% | 8.6% | 95.2% | 1.64 | 17 | 40% |
| final | det_noop30 | 33200 | 54.6% | 0.8% | 44.6% | 5.1% | 94.2% | 5.62 | 60 | 83% |

Reading the tables:

- The skills are chosen in 30.2% of training decisions; the clone alone in 29.3%. No skill is never chosen. The flee skill is available in 7.7% of states and chosen in 12.0% of those.
- During training `noop` is the most used primitive (18.4%). In the final deterministic evaluation it is 0.8% and `right` is 25.3%, so the deterministic policy is not a copy of the stochastic one.
- The clone share in deterministic evaluation moves between 20% and 45% across checkpoints (29.0, 20.0, 40.5, 22.5, 41.9, 44.6) without a monotone trend; in stochastic evaluation it stays between 23% and 33%.
- The share of decisions that are skills does not track completion: at 800k B completes 25 of 30 games with the clone chosen in 22.5% of decisions, at 600k it completes 6 of 30 with 40.5%.

## 5. Selection by circumstance and over training

Circumstance labels come from the replay of the final model on `det_noop30` (33,200 decisions): maze distance to the nearest dangerous ghost, a frightened ghost on the board, the share of the level's pellets already eaten, the level, lives left and the scatter or chase phase.

![by danger](figures/hybrid_positive_control/bars_selection_by_danger.svg)
![by level progress](figures/hybrid_positive_control/bars_selection_by_progress.svg)

**danger**

| bin | steps | share of steps | primitive | flee | clone | executed = controller action |
|---|---|---|---|---|---|---|
| 1: 0-3 | 1698 | 5.1% | 76.0% | 15.5% | 8.5% | 46.8% |
| 2: 4-6 | 3951 | 11.9% | 38.0% | 0.0% | 62.0% | 70.5% |
| 3: 7-10 | 6892 | 20.8% | 47.4% | 0.0% | 52.6% | 63.5% |
| 4: 11+ | 7666 | 23.1% | 51.2% | 0.0% | 48.8% | 70.2% |
| none | 12993 | 39.1% | 62.7% | 0.0% | 37.3% | 78.6% |

**level_progress**

| bin | steps | share of steps | primitive | flee | clone | executed = controller action |
|---|---|---|---|---|---|---|
| 1: 0-25% eaten | 7857 | 23.7% | 82.4% | 0.0% | 17.6% | 69.5% |
| 2: 25-50% | 8131 | 24.5% | 62.7% | 0.1% | 37.2% | 70.4% |
| 3: 50-75% | 8511 | 25.6% | 49.7% | 0.3% | 50.0% | 64.5% |
| 4: 75-100% | 8701 | 26.2% | 26.6% | 2.6% | 70.7% | 79.1% |

**lives**

| bin | steps | share of steps | primitive | flee | clone | executed = controller action |
|---|---|---|---|---|---|---|
| lives 1 | 12956 | 39.0% | 48.2% | 0.2% | 51.6% | 78.8% |
| lives 2 | 15632 | 47.1% | 50.6% | 1.5% | 47.9% | 65.8% |
| lives 3 | 4612 | 13.9% | 85.8% | 0.2% | 14.1% | 66.1% |

**level**

| bin | steps | share of steps | primitive | flee | clone | executed = controller action |
|---|---|---|---|---|---|---|
| level 1 | 26036 | 78.4% | 49.4% | 1.0% | 49.6% | 70.9% |
| level 2+ | 7164 | 21.6% | 73.4% | 0.0% | 26.6% | 71.2% |

**frightened**

| bin | steps | share of steps | primitive | flee | clone | executed = controller action |
|---|---|---|---|---|---|---|
| frightened ghost present | 13055 | 39.3% | 62.8% | 0.0% | 37.2% | 78.7% |
| no frightened ghost | 20145 | 60.7% | 49.2% | 1.3% | 49.5% | 65.9% |

- **Danger.** With a dangerous ghost within 3 steps B picks a primitive in 76.0% of decisions, the flee skill in 15.5% and the clone in 8.5%. At 4 or more steps from the nearest dangerous ghost, or with none on the board, the clone is chosen in 37 to 62% of decisions. Part of the drop is availability: the clone is silent in 53.5% of the steps with a ghost within 3 steps (14.8% at 4 to 6 steps, 3.1% beyond, 0% with none). Chosen when available, the clone is selected in 18% of those near-danger steps.
- **Level progress.** The clone share rises from 17.6% (first quarter of the pellets) to 70.7% (last quarter), the primitive share falls from 82.4% to 26.6%. The policy uses primitives early in a level and the clone to finish it. The same pattern shows in lives (clone 14.1% with three lives, about 50% with one or two) because lives and progress are correlated.
- **Level 2 and later**: clone share 26.6%, primitives 73.4%. B gets to level 2 in few games, and those decisions are mostly its own.
- **Frightened ghosts and phase** change the clone share by 7 to 12 points (37.2% with a frightened ghost against 49.5% without; 41.7% in chase against 48.5% in scatter).

**Training progression** (replays of every checkpoint on `det_noop30`; the recorded and replayed episodes match for every checkpoint):

![agreement with the controller](figures/hybrid_positive_control/curve_agreement_with_controller.svg)
![clone share near danger](figures/hybrid_positive_control/curve_clone_share_near_danger.svg)

| checkpoint | executed = controller | clone chosen | flee chosen | clone chosen, ghost 0-3 steps | clone chosen, no dangerous ghost | primitive = controller |
|---|---|---|---|---|---|---|
| recorded_200000 | 45.7% | 29.0% | 0.5% | 15.0% | 33.3% | 26.7% |
| recorded_400000 | 44.0% | 20.0% | 0.7% | 6.0% | 21.6% | 33.3% |
| recorded_600000 | 55.7% | 40.5% | 0.1% | 20.3% | 43.8% | 31.0% |
| recorded_800000 | 52.5% | 22.5% | 0.0% | 13.7% | 17.3% | 40.7% |
| recorded_1000000 | 63.0% | 41.9% | 3.5% | 23.8% | 33.0% | 37.8% |
| standard_200000 | 31.2% | - | - | - | - | - |
| standard_400000 | 40.5% | - | - | - | - | - |
| standard_600000 | 33.9% | - | - | - | - | - |
| standard_800000 | 45.1% | - | - | - | - | - |
| standard_1000000 | 43.2% | - | - | - | - | - |

The clone share with a ghost within 3 steps is below the share with no dangerous ghost at every checkpoint (15.0 against 33.3, 6.0 against 21.6, 20.3 against 43.8, 13.7 against 17.3, 23.8 against 33.0, final 8.5 against 37.3), so the avoidance of the clone near danger is present from the first checkpoint. The agreement of the executed action with the controller's action rises in B from 45.7% (200k) to 70.9% (final) while A stays between 31% and 45%; the primitives chosen by B agree with the controller more over training (26.7% to 52.0%). B therefore learns to imitate the controller partly with primitive actions, not only by selecting the skill.

## 6. Commitment and re-selection

One selection is one primitive step (`STEPS_PER_SELECTION = 1`); a skill runs for as long as the policy keeps choosing it.

- **Training**: 200,050 skill runs, mean length 1.51, longest 23, 67.8% of runs one step long, 1 run of 20 or more. The re-selection rate of the clone when it is still available is 34.9%, against 30.8% for its overall selection rate when available. That is what independent draws give: the stochastic policy shows **no commitment**.
- **Final deterministic evaluation** (`det_noop30`): 2,682 runs, mean 5.62 (clone 5.71, flee 2.96), longest 60, 5.9% of runs 20 steps or longer and 15.0% 10 steps or longer; re-selection 82.8% (clone 83%, flee 75%). Runs lengthen over training (mean 3.76, 2.46, 4.30, 3.25, 4.37, 5.62).
- **Stochastic evaluation**: mean 1.64, longest 17, re-selection 40%.

The 20-step activation used by the discovery gates assumes a policy that keeps a skill for 20 steps. This policy does so in 6% of its runs when deterministic and almost never when stochastic, so the gate's horizon is longer than the commitment this positive control produces.

## 7. Does the controller clone dominate the policy?

By selection share it does not (clone 29% in training, 45% in the final evaluation). By dependence it does:

| variant / suite | completed | distinct no-op starts | levels | score | decisions per game | ticks to clear | reproduces recorded |
|---|---|---|---|---|---|---|---|
| recorded/det_fixed | 1/1 | 1 | 1.00 | 4340 | 1240 | 4813 | True |
| recorded/sto_fixed | 14/30 | 1 | 0.47 | 3109 | 980 | 4701 | True |
| recorded/det_noop30 | 25/30 | 17 | 0.83 | 3973 | 1107 | 4775 | True |
| no_controller/det_fixed | 0/1 | 1 | 0.00 | 2850 | 1237 | - | - |
| no_controller/det_noop30 | 0/30 | 17 | 0.00 | 2696 | 1119 | - | - |
| no_flee/det_fixed | 1/1 | 1 | 1.00 | 4560 | 1316 | 4734 | - |
| no_flee/det_noop30 | 23/30 | 17 | 0.77 | 4067 | 1156 | 4734 | - |
| no_skills/det_fixed | 0/1 | 1 | 0.00 | 2110 | 688 | - | - |
| no_skills/det_noop30 | 0/30 | 17 | 0.00 | 2112 | 664 | - | - |
| standard/det_fixed | 0/1 | 1 | 0.00 | 2550 | 1014 | - | True |
| standard/sto_fixed | 0/30 | 1 | 0.00 | 2546 | 754 | - | True |
| standard/det_noop30 | 0/30 | 17 | 0.00 | 2649 | 889 | - | True |

Distinct games (completed): recorded/det_fixed 1 (1); recorded/sto_fixed 30 (14); recorded/det_noop30 6 (2); no_controller/det_fixed 1 (0); no_controller/det_noop30 6 (0); no_flee/det_fixed 1 (1); no_flee/det_noop30 6 (1); no_skills/det_fixed 1 (0); no_skills/det_noop30 5 (0); standard/det_fixed 1 (0); standard/sto_fixed 30 (0); standard/det_noop30 8 (0).

- Masking the clone at inference drops completion to 0 of 30 games (0 of 6 distinct games), the same as masking both skills, which is the level of A. Masking the flee skill alone changes 25 to 23 completions (2 to 1 of 6 distinct games), which is one game and not a distinction the suite can resolve. The edit is out of distribution (the policy never saw a skill masked), so this probe shows reliance, not what a retrained policy would do.
- The executed action equals the controller's action in 70.9% of final deterministic decisions (chance with uniform legal moves 20.2%; A 41.8%): 41.8 points through the clone, 0.7 through the flee skill, 28.4 through primitives that happen to coincide. In stochastic evaluation the figure is 52.3%.
- When B chose a primitive and the clone was available, the primitive equalled the clone's action in 55.1% of those steps. The controller's action is a strong prior for B's primitive choices, and the learned part is a modulation of it, not an independent plan.

| replay | steps | executed = controller action | chance (uniform legal) | clone chosen | flee chosen | primitive = controller action | clone = controller (when available) | mean entropy (nats) | top prob > 0.9 |
|---|---|---|---|---|---|---|---|---|---|
| recorded/det_fixed | 1240 | 70.5% | 20.2% | 44.2% | 0.7% | 51.2% | 93.0% | 1.40 | 4% |
| recorded/sto_fixed | 29406 | 52.3% | 20.4% | 33.1% | 1.7% | 32.0% | 92.1% | 1.41 | 2% |
| recorded/det_noop30 | 33200 | 70.9% | 20.2% | 44.6% | 0.8% | 52.0% | 93.1% | 1.40 | 3% |
| standard/det_fixed | 1014 | 37.6% | 20.2% | - | - | - | 94.3% | 1.20 | 4% |
| standard/sto_fixed | 22615 | 35.1% | 20.4% | - | - | - | 92.1% | 1.14 | 6% |
| standard/det_noop30 | 26673 | 41.8% | 20.2% | - | - | - | 94.4% | 1.18 | 5% |

`recorded/det_noop30`: executed action equals the controller's action via {"clone selected": 0.418, "flee selected": 0.007, "primitive chosen": 0.284, "differs from controller": 0.291}. Primitive choices equal the clone's action on 55.1% of the steps where the clone was available.

`recorded/sto_fixed`: executed action equals the controller's action via {"clone selected": 0.304, "flee selected": 0.01, "primitive chosen": 0.209, "differs from controller": 0.477}. Primitive choices equal the clone's action on 32.6% of the steps where the clone was available.

**Deviations are associated with deaths.** Ten decisions before a life is lost (60 of the 90 lives lost in `det_noop30` can be located; the last life of an episode ends it without a following step):

`recorded/det_noop30`: 60 lives lost.

| decisions | steps | primitive | flee | clone | clone available | clone chosen when available | executed = controller action | mean distance to nearest dangerous ghost |
|---|---|---|---|---|---|---|---|---|
| 10 steps before a life is lost | 600 | 68.8% | 2.3% | 28.8% | 57.0% | 50.6% | 35.2% | 4.3 |
| other steps, ghost within 6 | 5201 | 46.7% | 4.8% | 48.5% | 76.3% | 63.6% | 66.7% | 4.5 |
| all steps, ghost within 6 | 5649 | 49.4% | 4.7% | 45.9% | 73.6% | 62.4% | 63.4% | 4.4 |

`recorded/sto_fixed`: 60 lives lost.

| decisions | steps | primitive | flee | clone | clone available | clone chosen when available | executed = controller action | mean distance to nearest dangerous ghost |
|---|---|---|---|---|---|---|---|---|
| 10 steps before a life is lost | 600 | 76.3% | 9.2% | 14.5% | 50.8% | 28.5% | 27.7% | 3.2 |
| other steps, ghost within 6 | 5284 | 60.4% | 8.3% | 31.3% | 81.2% | 38.6% | 50.6% | 3.9 |
| all steps, ghost within 6 | 5806 | 62.0% | 8.5% | 29.5% | 77.8% | 38.0% | 48.2% | 3.8 |

`standard/det_noop30`: 60 lives lost.

| decisions | steps | primitive | flee | clone | clone available | clone chosen when available | executed = controller action | mean distance to nearest dangerous ghost |
|---|---|---|---|---|---|---|---|---|
| 10 steps before a life is lost | 600 | 100.0% | 0.0% | 0.0% | - | - | 14.0% | 4.4 |
| other steps, ghost within 6 | 3628 | 100.0% | 0.0% | 0.0% | - | - | 24.8% | 4.0 |
| all steps, ghost within 6 | 4098 | 100.0% | 0.0% | 0.0% | - | - | 23.2% | 4.0 |

Clone availability by distance to danger (recorded/det_noop30): ghost 0-3 steps 46.5%, ghost 4-6 steps 85.2%, ghost 7+ steps 96.9%, no dangerous ghost 100.0%.

Before a life is lost B uses the clone 28.8% of the time against 48.5% in other steps with a ghost within 6 steps, and the executed action equals the controller's in 35.2% against 66.7%. The clone is available less often there (57.0% against 76.3%), and chosen less often when available (50.6% against 63.6%). This does not say the deviation caused the deaths (the clone's silence marks states where the controller has no safe route), but the policy's own choices in danger are not the better part of the mixture.

**Conclusion.** PPO learned to follow the controller where the controller has an answer, to take over early in a level where it decides on its own, and to improvise near ghosts. The controller does well standing alone; the improvisation does not add survival. The evidence supports "the policy depends on a strong skill and approximates it", and does not support "the policy combines primitives and skills into something better than the skill".

## 8. Comparison with the standalone controller

The standalone controller was evaluated earlier on the same suites with the same evaluation hash (`runs/references/7d0bf23cd2c43538/pathfinding.json`; the replay re-ran it and reproduced the record exactly), so the protocols are identical. The model-free reference policies, replayed on the same suites:

| policy / suite | completed | distinct games completed | levels | score | decisions per game | ticks to first clear | reproduces recorded reference |
|---|---|---|---|---|---|---|---|
| controller/det_fixed | 1/1 (100%) | 1/1 | 3.00 | 10560 | 2836 | 3715 | True |
| controller/det_noop30 | 23/30 (77%) | 7/8 | 2.47 | 9376 | 2553 | 3855 | True |
| clone_fallback/det_fixed | 1/1 (100%) | 1/1 | 2.00 | 7600 | 2046 | 4388 | - |
| clone_fallback/det_noop30 | 30/30 (100%) | 6/6 | 3.23 | 11600 | 3400 | 4492 | - |

- On `det_noop30` the controller completes 7 of 8 distinct games (23 of 30 episodes), the clone with the controller as fallback 6 of 6 (30 of 30), the hybrid policy 2 of 6 (25 of 30).
- The hybrid policy clears 0.83 levels per game against 2.47 and 3.23, and takes 4,775 ticks to clear level 1 against 3,855 (controller) and 4,492 (clone with fallback). On the 9 starts both completed, B is slower in 8.
- On the single training start the controller clears 3 levels deterministically; B completes level 1 in 47% of stochastic games and 1 of 1 deterministic game, with 1.00 levels cleared in that game.
- The clone and the controller are different programs: the clone's action equals the controller's in 93.1% of the steps where the clone speaks, and the clone is silent in 5.9% of steps. The result "the clone does better than the controller on this suite" is on 6 and 8 distinct games and should not be over-read; the point is that the skill is at least as good as the baseline it copies.

## 9. Does the skill availability mask add information?

The skills read maze-distance information that `features_v2` does not contain (shortest walking distance, the first step of a path that avoids ghost rings). Neither skill reads the engine timers, so no timing information reaches the policy (the timer arms C and D of the pilot were not run and are not needed for these skills).

| quantity | share of decisions |
|---|---|
| flee skill available | 5.11% |
| a dangerous ghost within 3 maze steps | 5.11% |
| flee available, given a ghost within 3 steps | 100.00% |
| ghost within 3 steps, given flee available | 100.00% |
| clone skill silent or masked | 5.85% |
| clone silent (returns no action) | 5.85% |
| clone's action masked by the primitive mask | 0.00% |

- **The flee bit is the "a dangerous ghost is within 3 maze steps" indicator**, exactly (100% both ways, 5.1% of steps). The observation contains the ghost positions and an 11 by 11 window of walls and ghosts, so the information is derivable, but a walking distance across walls is not something a feed-forward network gets for free. The bit is a ready-made feature on top of the extra action.
- **The clone bit is information too.** The clone is silent in 5.9% of steps and almost only near danger (silent in 53.5% of steps with a ghost within 3 steps, 14.8% at 4 to 6, 3.1% beyond 6, 0% with no dangerous ghost): it means the controller sees no ghost-free path to a pellet.
- **How much of the improvement it explains is not known.** The reliance probe shows the clone's action is needed (0 of 30 without it), but a policy denied the action could not use the bit alone, so the probe cannot separate the action from the mask. The flee skill, the clearest mask-as-feature case, is chosen in 0.8% of decisions and its removal changes one game, which suggests the mask feature matters little compared with the clone's action. That is an inference; the controlled test is arm R4 in section 11.

## 10. What this does and does not demonstrate

| claim | supported? | basis |
|---|---|---|
| a hybrid action space with availability masks trains with MaskablePPO and logs what it selects | yes | both runs completed; replays reproduce every recorded evaluation |
| PPO can learn to use a competent skill and then complete level 1 within 1M steps on its training start where standard PPO does not | yes, one seed | 14/30 against 0/30 stochastic games, 21.3% against 1.2% of training episodes |
| the hybrid policy improves on the skill it is given | **no** | the clone alone does better on every measure (section 8) |
| the hybrid policy generalises to other starts better than standard PPO | **not established** | 2/6 against 0/8 distinct games, p = 0.16 |
| the improvement comes from combining primitives and skills | **no evidence** | primitives alone are as poor as A; deviations from the controller precede deaths |
| the improvement comes from the action, not only the information in the mask | likely, not tested | arm R4 |
| skills discovered by an LLM would help PPO | **not tested** | the skills are hand-written; the clone is a near-oracle for this task |
| the discovery protocol selects skills that help a hybrid agent | **not tested** | no discovered, accepted skill has been trained with |

The first two rows are claims about the **architecture and the pipeline**. They are what a positive control is for: if a hybrid agent could not use a competent skill the pipeline would be broken, and it is not. They are not claims about **autonomous skill discovery**. A discovered skill will be narrower than a whole controller (the restrained flee diagnostic of `docs/EVALUATION_INTEGRITY.md` has a counterfactual net benefit of +0.05 to +0.25 on independent pools, and a skill like the flee skill here applies in about 5% of states), so an effect of the size seen here is not to be expected, and the appropriate comparison for a discovered skill is a matched no-skill agent and a decoy skill, with the replication design below. Nothing here may be quoted as a discovery result.

## 11. Limitations and controlled ablations

**Limitations of this experiment.**

1. One seed per arm. Run-to-run variation in PPO is large (the three default-configuration speedrun runs completed 2, 4 and 7 of 100 fresh games, docs/research/EXPERIMENTS_SPEEDRUN.md), so a single pair cannot size the effect.
2. The deterministic varied-start suite has 6 to 8 distinct games per policy and the `det_fixed` suite has one. Only the stochastic suite is a sample of independent games, and it covers one start.
3. Training used a single fixed start (`noop_max = 0`), so no run saw a varied start in training, and no suite measures generalisation to independent starts. Section 12 fixes that for the replication.
4. The clone is a near-oracle for the task (it completes every distinct game by itself), and its behaviour is close to the controller's. The result cannot say how much a weaker skill would help.
5. B minus A mixes extra actions, mask information and a larger output layer. The information-control and decoy arms were not run.
6. The policies are almost uniform (ent_coef 0.05; mean entropy 1.4 nats of 1.95 for B), and deterministic evaluation takes the argmax of a flat distribution, which is why the same model completes 0 or 7 games at neighbouring checkpoints.
7. The reliance probe edits the mask of a policy that never trained that way.
8. Both runs recorded `git_dirty = true` and the training-time game-core library is gone; the equivalence rests on the exact replay.
9. 60 of the 90 lives lost can be located in the replay (see section 7).

**Ablations that isolate each skill** (each is a training run with the matched configuration; none was started, and the first four need a new diagnostic library and manifest, which `diagnostics/hybrid_pilot.py` cannot build today because it fixes the library path, so they need a small, separate change):

| arm | change from B | isolates |
|---|---|---|
| R1 clone only | manifest with `diag_002` only | the clone's contribution; the flee skill's marginal value is B minus R1 |
| R2 flee only | manifest with `diag_001` only | whether a restrained skill helps by itself, the case closest to a discovered skill |
| R3 decoy | two skills with no task value (keep direction, a seeded random legal action) | the effect of a larger action space and extra mask bits alone |
| R4 mask information | standard policy with the two availability bits as extra observation features and no extra actions | information from the mask against the skill actions (B minus R4) |
| R5 degraded clone | the clone acts only in a seeded 50% of the states where it speaks | whether PPO tracks skill quality and whether it can exceed a weaker skill |
| R6 timer features | existing `features.timers = true`, arms C and D of the pilot | only worth running with a skill that reads the timers; neither diag skill does |
| R7 reliance probe on every run | `diagnostics.hybrid_probe` variants | cheap and needs no training; run for every hybrid run |

Evaluate every arm with the fresh protocol below and report the standalone controller and the clone with fallback beside it, so that "better than the skill alone" is always visible.

## 12. Matched replication for seeds 2 and 3, and a fresh evaluation

### 12.1 Training (not started)

`diagnostics.hybrid_pilot` prints the commands. They reproduce the seed-1 configuration and training hashes exactly (checked), and differ from run 1 only in `train.seed`. The shared game-core library in this checkout was built from another branch and lacks the timers accessor (`pm_timers_size`), so rebuild it from the committed source first (the file is git-ignored; the replays here used a private build through `--native-library`):

```powershell
# from the repository root
.\.venv\Scripts\python.exe pacman_gym\build.py
$env:PYTHONPATH='.'
# 4 runs: about 10 minutes for each standard run and 28 minutes for each hybrid run on this machine (run one after the other)
.\.venv\Scripts\python.exe -m skillforge.train --name exp_hybrid_A_standard_s2 --set 'mask.mode="stationary"' --set 'train.checkpoint_freq=200000' --set 'reward.objective="speedrun"' --set 'train.total_timesteps=1000000' --set 'train.seed=2'
.\.venv\Scripts\python.exe -m skillforge.train --name exp_hybrid_B_hybrid_s2 --set 'mask.mode="stationary"' --set 'train.checkpoint_freq=200000' --set 'reward.objective="speedrun"' --set 'train.total_timesteps=1000000' --set 'train.seed=2' --set 'hybrid.manifest="runs/exp_hybrid/diagnostic_library/manifests/nonproduction_6b651fc703ffd39a23eb17b35ecc8eff30b3dd99d8d77c51eceb8464b9843350.json"' --set 'hybrid.library="runs/exp_hybrid/diagnostic_library"' --set 'hybrid.allow_non_production=true'
.\.venv\Scripts\python.exe -m skillforge.train --name exp_hybrid_A_standard_s3 --set 'mask.mode="stationary"' --set 'train.checkpoint_freq=200000' --set 'reward.objective="speedrun"' --set 'train.total_timesteps=1000000' --set 'train.seed=3'
.\.venv\Scripts\python.exe -m skillforge.train --name exp_hybrid_B_hybrid_s3 --set 'mask.mode="stationary"' --set 'train.checkpoint_freq=200000' --set 'reward.objective="speedrun"' --set 'train.total_timesteps=1000000' --set 'train.seed=3' --set 'hybrid.manifest="runs/exp_hybrid/diagnostic_library/manifests/nonproduction_6b651fc703ffd39a23eb17b35ecc8eff30b3dd99d8d77c51eceb8464b9843350.json"' --set 'hybrid.library="runs/exp_hybrid/diagnostic_library"' --set 'hybrid.allow_non_production=true'
```

The same diagnostic library (skill hashes `de2800bf...` and `f30b28f4...`) must be used unchanged. Decisions to fix before the runs: the primary comparison is the per-run fresh stochastic completion (section 12.2); "hybrid better than standard" requires every hybrid run above every standard run; seeds 1, 2 and 3 are analysed together as three runs per arm, with no pooling of games across runs.

### 12.2 Fresh evaluation (`diagnostics/fresh_eval.py`, protocol `hybrid_eval_v1`, hash `05337e9445967d07`)

Written and frozen to `runs/protocol_hybrid_eval_v1.json` (it refuses to be overwritten and the code refuses to run if the file and the code disagree). It addresses the overlap problem as follows:

- Each game starts after a seeded number (0 to 20) of **random legal primitive actions**, the same device as protocol 3's `start_random_steps`, so the start differs by more than a no-op count.
- A start is accepted only if its post-prefix **state is new** within the list, so no two games begin in the same state; the start list depends on the seed only, so **every policy plays the same starts** and the comparison is paired (policy-independence is tested, including for a hybrid configuration).
- **100 deterministic and 100 stochastic games**, from fresh seeds 11101 and 11102 that no training, development, confirmatory or earlier evaluation used (a test checks them against the inspected-seed list and the ledger); a second pair, 11201 and 11202, is reserved for a repeat that must not see the first results. Uses are written to `runs/hybrid_eval_ledger.json`.
- The record keeps the model's sha256, protocol hash, manifest hash, commit and game-core hash, and the **share of identical games**; more than 5% identical games is reported as "not measured on independent games".
- Primary metric: first-level completion per run, with Wilson intervals; the unit of replication is the training run. Secondary: levels cleared, decisions per game, level-1 pellet share, ticks to the first clear (completers). Paired within-run differences (bootstrap over games, exact McNemar) are descriptive. The standalone controller is evaluated on the same starts (`--reference controller`).
- With 100 games per policy a rate near 50% has a 95% interval of about plus or minus 10 points; two runs can only be told apart if they differ by more than that. That is why three runs per arm are the unit.

No fresh seed has been spent: the smoke test (`--smoke`) uses the test seed 9990, four games, and writes nothing to the ledger. It ran for the seed-1 models and the controller, played identical starts for all three, and produced no repeated game.

```powershell
# from the repository root
$env:PYTHONPATH='.'
# after all six models exist: the fresh evaluation, one directory per training seed
foreach ($s in 1,2,3) {
  .\.venv\Scripts\python.exe -m diagnostics.fresh_eval evaluate runs\exp_hybrid_A_standard_s$s runs\exp_hybrid_B_hybrid_s$s --reference controller --out runs\fresh_eval\s$s
}
.\.venv\Scripts\python.exe -m diagnostics.fresh_eval compare runs\fresh_eval\s1 runs\fresh_eval\s2 runs\fresh_eval\s3
# the same analysis as this report for each new pair (replays, circumstances, reliance probes, commitment)
foreach ($s in 2,3) {
  .\.venv\Scripts\python.exe -m diagnostics.hybrid_probe --run-a runs/exp_hybrid_A_standard_s$s --run-b runs/exp_hybrid_B_hybrid_s$s --out runs/diagnostics/hybrid_probe_s$s
  .\.venv\Scripts\python.exe -m diagnostics.hybrid_results --run-a runs/exp_hybrid_A_standard_s$s --run-b runs/exp_hybrid_B_hybrid_s$s --probe runs/diagnostics/hybrid_probe_s$s --out runs/diagnostics/hybrid_results_s$s --figures docs/research/figures/hybrid_positive_control_s$s
}
```

Estimated from the replay speed (about 370 decisions per second for a hybrid model on this machine): about 10 minutes per hybrid model and 3 minutes per standard model for the 200 games; the controller needs longer because it keeps clearing levels. The model-free reference policies (`hybrid_probe --variants controller clone_fallback`) do not depend on the training seed and are reused from `runs/diagnostics/hybrid_probe_rules`. Until the shared game-core library is rebuilt, add `--native-library .tmp\native\pacman_core.dll` (the build command is in section 13) to the `fresh_eval`, `hybrid_probe` and replay commands.

## 13. Reproducing this report

```powershell
# from the repository root
New-Item -ItemType Directory -Force .tmp\native | Out-Null
# private build of the committed game core (the shared library in this checkout lacks the timers accessor)
$env:PYTHONPATH=(Resolve-Path bench\.zig).Path; Push-Location pacman_gym; ..\.venv\Scripts\python.exe -m ziglang cc -O2 -shared -fPIC -I..\pacman.c\sokol pacman_core.c -o ..\.tmp\native\pacman_core.dll; Pop-Location; $env:PYTHONPATH='.'
.\.venv\Scripts\python.exe -m diagnostics.hybrid_probe --native-library .tmp\native\pacman_core.dll                                         # about 12 minutes: models, variants, standard
.\.venv\Scripts\python.exe -m diagnostics.hybrid_probe --native-library .tmp\native\pacman_core.dll --variants controller clone_fallback --out runs/diagnostics/hybrid_probe_rules
.\.venv\Scripts\python.exe -m diagnostics.hybrid_probe --native-library .tmp\native\pacman_core.dll --variants recorded --suites none --checkpoints 200000 400000 600000 800000 1000000 --out runs/diagnostics/hybrid_probe_ckpt   # about 15 minutes
.\.venv\Scripts\python.exe -m diagnostics.hybrid_results
```

Files: `diagnostics/hybrid_probe.py` (replay), `diagnostics/hybrid_results.py` (tables, charts), `diagnostics/fresh_eval.py` (fresh evaluation), `tests/test_hybrid_eval.py`. No training code, protocol, threshold or diagnostic skill was changed.
