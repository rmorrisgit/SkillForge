# Experiment configs

Every file here changes one factor relative to a base config (checked by `python -m skillforge.check config`).
They are kept as they were run: do not edit a config that has results. To make a new experiment, derive it:

```
python -m skillforge.config derive configs/comparison_v2.toml --set ppo.gamma=0.995 --name ppo_my_test --out configs/experiments/my_test.toml
python -m skillforge.config show configs/experiments/my_test.toml        # hashes
```

Runs are written to `runs/<name>/<arm>/seed<N>` (git-ignored). Findings are in `results/EXPERIMENTS.md`; lightweight
outputs are archived in `results/runs/`. Scores are raw game points. "Pellet fraction" is the share of the first
level's 244 pellets eaten, averaged over evaluation episodes (sto = `sto_fixed`, noop = `det_noop30`). Results are
means over seeds unless one seed is stated.

The shared baseline is `configs/comparison_v2.toml` (the top-level `configs/` directory holds the comparison configs).

| Config | Run name | Question | Base / factor | Result | Decision |
|---|---|---|---|---|---|
| `../comparison_v1.toml` (B0) | `comparison_v1` | Starting point: raw observations, ent 0.01, 2M steps, 3 seeds | none | Peaks at 200-400k, then collapses; final sto score 322. Entropy collapse, KL spikes of 1.0-1.3 | Superseded |
| `h2_target_kl` | `ppo_h2_target_kl` | Does a KL limit stop the decline? | B0 / `target_kl` 0.02 | sto 573 at 2M, but the policy froze | Rejected |
| `s1_noop30` | `ppo_s1_noop30` | Do random no-op starts in training help? | B0 / `noop_max` 30 | sto 552 | Rejected (not better than H4) |
| `h4_ent_coef_005` | `ppo_h4_ent_coef_005` | Does a higher entropy bonus stop the collapse? | B0 / `ent_coef` 0.05 | sto 468, 548, 783 over 3 seeds (mean 600) | Adopted (provisional H4 settings) |
| `o1_features_v1` | `ppo_o1_features_v1` | Do engineered features beat raw observations? | H4 / `policy_obs` features_v1 | 1M steps, 3 seeds: score 1531 vs 530; pellet fraction .519 sto, .343 noop | Adopted features_v1, later superseded by v2 |
| `e1_features_v1_5m` | `ppo_e1_features_v1_5m` | Does features_v1 keep improving with 5M steps? | O1 / 5M steps | Plateau at .68-.69 sto from ~3M; 0 level clears in 3,111 eval episodes | features_v1 is limited by what it sees |
| `s2_base` | `ppo_s2_base` | Stage 2 base for the 1M screen | O1 / `eval.freq`, 1M steps | Reproduces O1 exactly (.552 sto, .419 noop) | Base of the screen |
| `s2_n_epochs_10` | `ppo_s2_n_epochs_10` | More epochs per rollout | S2 / `n_epochs` 10 | .621 sto, .578 noop, 41% slower | Not adopted: per-sample gain, no wall-clock gain |
| `s2_ent_coef_000` | `ppo_s2_ent_coef_000` | No entropy bonus | S2 / `ent_coef` 0 | .603 sto, .493 noop | Not adopted |
| `s2_ent_coef_0005` | `ppo_s2_ent_coef_0005` | Lower entropy bonus | S2 / `ent_coef` 0.005 | .540 / .385 | Not adopted |
| `s2_ent_coef_001` | `ppo_s2_ent_coef_001` | Lower entropy bonus | S2 / `ent_coef` 0.01 | .527 / .447 | Not adopted |
| `s2_n_steps_1024` | `ppo_s2_n_steps_1024` | Longer rollouts | S2 / `n_steps` 1024 | .521 / .427 | Not adopted |
| `s2_batch_1024` | `ppo_s2_batch_1024` | Larger minibatch | S2 / `batch_size` 1024 | .518 / .365 | Not adopted |
| `s2_gamma_0995` | `ppo_s2_gamma_0995` | Longer horizon | S2 / `gamma` 0.995 | .504 / .376 | Not adopted |
| `s2_gamma_0999` | `ppo_s2_gamma_0999` | Much longer horizon | S2 / `gamma` 0.999 | .404 / .071 | Rejected |
| `s2_gae_lambda_098` | `ppo_s2_gae_lambda_098` | Higher GAE lambda | S2 / `gae_lambda` 0.98 | .444 / .310 | Rejected |
| `s2_lr_1e-4` | `ppo_s2_lr_1e_4` | Lower learning rate | S2 / `learning_rate` 1e-4 | .444 / .097 | Rejected |
| `s2_n_epochs_10_ent_coef_000` | `ppo_s2_n_epochs_10_ent_coef_000` | Combine the two best settings | S2 / `n_epochs` 10 and `ent_coef` 0 | .682 / .524; entropy fell to 0.35 | Not adopted (entropy collapse risk) |
| `x_n_epochs_10_2m` | `ppo_x_n_epochs_10_2m` | Is `n_epochs` 10 better at equal samples and time? | S2 n_epochs_10 / 2M steps | .681 / .507 vs E1 .622 / .406 at the same step count | Not adopted: no wall-clock gain |
| `s2_features_v2` | `ppo_s2_features_v2` | Does an 11x11 egocentric window help? | S2 / `policy_obs` features_v2 | 3 seeds at 1M: .828 sto, .828 noop, .855 det_fixed (features_v1: .519 / .343 / .395) | Adopted: preferred representation |
| `s2_features_v2_life_penalty_250` | `ppo_s2_features_v2_life_penalty_250` | Does a life-loss penalty reduce deaths? | S2 v2 / `life_penalty` 250 | sto .776 vs .831; deaths unchanged at 3.0; episodes 4-7% longer | Not adopted; option kept, default 0 |
| `s2_features_v2_gamma_0995` | `ppo_s2_features_v2_gamma_0995` | Does a longer horizon help with v2? | S2 v2 / `gamma` 0.995 | .824 sto, .884 noop (neutral) | Not adopted |
| `x_features_v2_3m` | `ppo_x_features_v2_3m` | How far does features_v2 get in 3M steps? | S2 v2 / 3M steps | sto .872, noop .896 at the end; 1 of 30 sto episodes cleared level 1; 4 clears in 77,798 training episodes (all archived runs) | Basis of `comparison_v2` (it is its seed 1) |

Observation representations (`env.policy_obs`) are all kept: `raw_v1` (the raw game struct), `features_v1`
(egocentric vector features) and `features_v2` (features_v1 plus an 11x11 local window).

`comparison_v2` seeds 2 and 3 at 3M steps are not yet run (`configs/batches/comparison_v2_seeds.toml`).
