# Experimental findings: standard PPO (Stages 1 to 2d)

Standard PPO on the Pac-Man environment, before any skills or hybrid policy. All runs use `skillforge` with
frame_skip 4, 8 envs, the three evaluation suites below, and raw game points as score. Configs are indexed in
`configs/experiments/README.md`; reports written at the time are in `results/reports/`; lightweight outputs of every
run are in `results/runs/` (layout below).

**Archive layout** (`results/runs/<run>/<arm>/seed<N>/`, written by `python -m skillforge.archive results`):
`config.json`, `meta.json`, `train_summary.json`, `eval_history.csv` (learning curves), `progress.csv.gz` (SB3 training
log: entropy, KL, losses, throughput), `monitor_summary.json` (training episodes, level completions and their
timesteps), and `evals/episodes.csv.gz` with `evals/index.json`: every episode of every evaluated checkpoint, from
which `skillforge.archive.load_eval` rebuilds the original evaluation records exactly. Full JSON records are kept
for final evaluations, B0's best checkpoints, and the checkpoints behind `results/models.json` and `results/replays/`.
The 100k smoke test is not archived. Checkpoints stay in the local `runs/` directory.

**Evaluation suites** (evaluation hash `7d0bf23cd2c43538`; the original B0 seed 1 was re-evaluated with it afterwards, in `evals_posthoc/`):
`det_fixed` (fixed start, argmax actions, 1 episode), `sto_fixed` (fixed start, sampled actions, 30 episodes),
`det_noop30` (30 seeded random no-op starts, argmax, 30 episodes). The first level has 244 pellets. "Pellet
fraction" is the share of them eaten. Evaluation uses its own RNG state, so it does not change training.

## Summary

- **Baseline for the project: `configs/comparison_v2.toml`.** features_v2 observations, H4 PPO settings, gamma
  0.99, no life-loss penalty, 3M steps, seeds 1 to 3. Seed 1 is the existing run `ppo_x_features_v2_3m`. Seeds 2 and 3 at 3M are not yet run.
- The representation mattered far more than any hyperparameter. Raw observations collapsed. features_v1 reached a
  pellet fraction of about .5 at 1M steps. features_v2 reached about .83 at 1M steps.
- Standard PPO with features_v2 clears level 1 only rarely: 1 of 30 evaluation episodes for the 3M model, and 4 of
  77,798 training episodes. Most of the remaining loss is deaths while pellets are still far away.
- H4 stays provisional (chosen before feature engineering). Nothing was tuned on features_v2 beyond gamma and the life penalty.

## References

| Policy | sto_fixed | det_noop30 | det_fixed |
|---|---|---|---|
| Random | 425 | 463 | 370 |
| Pathfinding (scripted) | 10560, 3 levels | 9376, 2.47 levels, completion .77 | 10560 |

## Stage 1: decline of the raw-observation baseline (B0)

B0 = raw observations, `ent_coef` 0.01, 2M steps, 3 seeds. Final `sto_fixed` scores 325, 273, 367 (mean 322). All seeds
peaked at 200k to 400k, then declined. The decline came with entropy collapse and KL spikes of about 1.0 to 1.3.

2M-step screens from seed 1:

| Run | Change from B0 | sto_fixed score | Note |
|---|---|---|---|
| H2 | `target_kl` 0.02 | 573 | The policy froze |
| S1 | `noop_max` 30 in training | 552 | |
| H4 | `ent_coef` 0.05 | 468 | Seeds 2 and 3: 548, 783 (mean 600); det_noop30 mean 392 |

Decision: H4 as the working setting (stable entropy, no collapse).

## Stage 1b: observation features

O1 (features_v1 + H4, 1M, 3 seeds): `sto_fixed` score mean 1531 against 530 for raw observations; pellet fraction
.519 (sto), .343 (noop), .395 (det_fixed). Raw at 1M reproduces the first 1M steps of the 2M runs, so the comparison is on equal steps.

E1 (features_v1, 5M, seed 1): plateau at about .68 to .69 (sto) and .60 (noop) from about 3M steps. 0 level
completions in 3,111 evaluation episodes. Entropy 1.27, KL .008. The best checkpoints are at 3.1M to 3.7M. More
steps did not help: the observation limits the policy.

## Stage 2: hyperparameter screen (features_v1, 1M steps, seed 1)

Pellet fraction, `sto_fixed` / `det_noop30`. s2_base reproduced O1 exactly.

| Config | sto | noop |
|---|---|---|
| base | .552 | .419 |
| n_epochs 10 (promoted for the next stage; 41% slower) | .621 | .578 |
| ent_coef 0 | .603 | .493 |
| ent_coef 0.005 | .540 | .385 |
| ent_coef 0.01 | .527 | .447 |
| n_steps 1024 | .521 | .427 |
| batch 1024 | .518 | .365 |
| gamma 0.995 | .504 | .376 |
| gae_lambda 0.98 | .444 | .310 |
| lr 1e-4 | .444 | .097 |
| gamma 0.999 | .404 | .071 |

Single seed: differences below about .05 are within seed noise (features_v2 seeds spread .800 to .855).

## Stage 2b: features_v2 and the n_epochs question

| Run | sto | noop | Note |
|---|---|---|---|
| features_v2, seed 1, 1M | .830 | .871 | Best checkpoint 238 pellets |
| n_epochs 10 + ent 0 | .682 | .524 | Entropy fell to .35 (KL max .034): collapse risk |
| n_epochs 10, 2M | .681 | .507 | E1 at 1.8M/2.0M: .622 / .406 |

n_epochs 10 gives more per sample but not per wall-clock second, so H4 (n_epochs 4) stays.

## Stage 2c: features_v2 replication, life penalty

features_v2, 3 seeds, 1M steps: `sto_fixed` .828 (.800 to .855), `det_noop30` .828 (.743 to .871), `det_fixed` .855,
against features_v1 .519 / .343 / .395. Seed 3's best episode ate 243 of 244 pellets. Seed 2's deterministic
episode scored 3083 with 183 pellets and hunted ghosts.

Life-loss penalty of 250: `sto_fixed` .776 against .831, `det_noop30` .826 against .871. Deaths stayed at 3.00 and
episodes were 4% to 7% longer. The penalty did not reduce deaths. The option stays in the code (`env.life_penalty`), default 0.

## Stage 2d: gamma and a longer run

- gamma 0.995 (features_v2, 1M): .824 / .884. Neutral, not adopted.
- features_v2, 3M steps, seed 1 (`ppo_x_features_v2_3m`): `sto_fixed` by 1M-step window .833, .841, .858; final .872. `det_noop30` final .896.
- First level clear: 1 of 30 `sto_fixed` episodes with the final model (score 3350, 5262 game ticks). In training, 4 of the 77,798 training episodes of all archived runs cleared level 1, all in this run, at timesteps 1,337,120, 1,962,848, 2,379,576 and 2,787,896 (scores 5100, 3410, 4850, 5500; from `monitor_summary.json`). The diagnostic report counted 77,956 episodes because it also scanned the 100k smoke test, and gave approximate timesteps.
- Entropy 1.20 to 1.21, KL .008, 2975 steps/s excluding evaluation.
- Deterministic policies follow fixed routes: `det_noop30` score standard deviation 0 at 2.6M steps.

## Diagnostic: why the last pellets are missed

Replay of the 800k features_v2 checkpoints (3 seeds, 183 episodes; every episode identical to its stored
evaluation). Tool: `python -m skillforge.diagnose`.

- About 80% of the pellets left at game over are in the upper half (upper-left 2752, upper-right 2669, lower-right 1279, lower-left 688 summed over episodes). A hot spot at columns 9 to 12, rows 6 to 8 holds pellets in 138 of 183 episodes.
- Deaths happen throughout the level. Pellets remaining at the 1st, 2nd and 3rd death: 90, 60, 40 (mean).
- The nearest dangerous ghost at death is about one tile away, and in 83% of deaths the killer was in chase mode. Likely killers: Blinky 232, Pinky 173, Inky 86, Clyde 57.
- At the final death 22% of the time no remaining pellet was inside the 11x11 window.
- 24% to 36% of moves revisit a tile. Power pills eaten per episode: 3.4 to 4.0. Ghosts eaten per pill: 0 to 0.43.
- In the 243-pellet episode, the last pellet (column 4, row 26) was 24 tiles from Pac-Man.

Reading: the policy plays the local game well. It does not plan routes to far pellets or make full use of power
pills. Those are the gaps skills (route planning, pill hunting, ghost avoidance) are meant to fill. Maze-distance
features, CNN and recurrent policies were considered and deferred.

## Decisions

| Decision | Status |
|---|---|
| features_v2 as the shared PPO observation | Adopted |
| H4 PPO settings (`ent_coef` 0.05, n_epochs 4, [256, 256]) | Adopted, provisional |
| gamma 0.99 | Kept (0.995 neutral) |
| Life-loss penalty | Available, disabled by default |
| n_epochs 10, `target_kl`, `noop_max` 30 in training, lower entropy, larger batch, longer rollouts, gae 0.98, lr 1e-4, gamma 0.999 | Not adopted |
| Maze-distance features, CNN, recurrent PPO, entropy annealing, LR decay, level-completion reward | Deferred |
| Raw and features_v1 observations | Kept, supported |

## Known issue, fixed

The evaluator read per-episode reset information through the VecNormalize wrapper, which holds an empty list, and
fell back on defaults (3 lives, level 0, no-op start 0). Recorded metrics were not affected, because the defaults
equalled the true reset values for the suites in use, but a different start (for example another initial life
count) would have been mislabelled. `skillforge.evaluate.reset_info` now reads the real reset info from the
innermost vector environment, and `skillforge.check env` has a regression test with no-op starts of 0 and 30.

## Not yet done

- comparison_v2 seeds 2 and 3 at 3M steps (`configs/batches/comparison_v2_seeds.toml`; about 25 minutes per seed).
- Hybrid PPO, skills and LLM-generated skills (see `docs/architecture.md`).
