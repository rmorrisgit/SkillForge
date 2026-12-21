# reference_runs/

Tracked, curated reference runs: final model weights, configurations, metadata, training summaries, evaluation histories, training lineage, capability telemetry and verified representative replays. Each run uses the same layout as `runs/<name>/` (`config.json`, `meta.json`, `train_summary.json`, `eval_history.csv`, `model.zip`, ...) and is treated as **read-only** by the Lab.

- `runs/` (git-ignored) is where everything generated on this machine goes: training, retraining, discovery, evaluation outputs and newly recorded replays.
- Bundled capabilities are resolved through `capabilities/` (see `capabilities/README.md`), so reference runs require no local `runs/` directory.
- Intermediate PPO checkpoints, demonstration datasets (`demos.npz`), monitor logs and temporary files are excluded.
- `reward_telemetry/<recording-file>.json` contains separately published raw-reward reconstructions for recordings with shaped rewards. Each `skillforge-reward-reconstruction/1` artifact identifies the owning catalogue recording and hashes its original bytes. It includes the resolved reward implementation version, owner metadata, reconstruction source hashes and weighted per-step contributions. These are reconstructions of recorded actions, with historical runtime source verification reported separately. Core-only recordings are reconstructed in the browser.

## Included reference runs

| Run | Policy | Collision mode | PPO steps (current / cumulative) | BC samples | Headline `det_noop30` (30 eps) | Headline `sto_fixed` (30 eps) | Selection reason |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `hybrid_bc_ppo_strict_30k_50k_s1` | 3-capability Hybrid PPO (BC → PPO pipeline) | strict | 51,200 / 51,200 | 30,000 | 25,317 score, 100.0% clear | 18,952 score, 100.0% clear | 30k-BC + 50k-PPO strict-arcade hybrid pipeline (`ent_coef=0.005`), bundled with `bc/model.zip`, `ppo/model_vecnormalize.pkl`, 25k/50k/100k/200k extended evaluations, and 2 representative extended replays (25k `det_noop30`, 200k `det_fixed`) |
| `strict_v2_a2_joint_auxprim_15k_plus100k_s1` | 3-capability Hybrid PPO | strict | 100,352 / 151,552 | 15,000 | 26,789 score, 100.0% clear | 19,581 score, 100.0% clear | Strongest continued strict-arcade 3-capability hybrid model (continued from `strict_v2_a2_joint_auxprim_15k_50k_s1`) |
| `strict_v2_a2_joint_auxprim_15k_50k_s1` | 3-capability Hybrid PPO | strict | 51,200 / 51,200 | 15,000 | 20,997 score, 100.0% clear | 16,405 score, 100.0% clear | 50k strict-arcade 3-capability hybrid milestone (`det_noop30` ep 0 retained; see note below) |
| `strict_pipeline_reference_s1` | 3-capability Hybrid PPO (BC → PPO pipeline) | strict | 51,200 / 51,200 | 15,000 | 22,211 score, 100.0% clear | 15,948 score, 100.0% clear | End-to-end strict-arcade hybrid pipeline reference (`pipeline_config.json`, `pipeline_summary.json`, `demos/meta.json`, `bc/` metadata, `ppo/`) |
| `std_strict_combined_1m_ent010_s1` | Standard PPO (`MaskablePPO`, stationary mask) | strict | 1,001,472 / 1,001,472 | 0 | 3,777 score, 3.3% clear | 3,036 score, 20.0% clear | 1M-step strict-arcade Standard PPO baseline (`profile_combined`, `ent_coef=0.01`) |
| `std_strict_combined_2m_ent010_s1` | Standard PPO (`MaskablePPO`, stationary mask) | strict | 2,000,896 / 2,000,896 | 0 | 3,253 score, 6.7% clear | 3,017 score, 3.3% clear | 2M-step strict-arcade Standard PPO baseline (`profile_combined`, `ent_coef=0.01`) |
| `std_strict_combined_5m_ent010_s1` | Standard PPO (`MaskablePPO`, stationary mask) | strict | 5,001,216 / 5,001,216 | 0 | 4,408 score, 63.3% clear | 3,168 score, 16.7% clear | 5M-step strict-arcade Standard PPO baseline (`profile_combined`, `ent_coef=0.01`) |
| `std_strict_speedrun_1m_ent010_s1` | Standard PPO (`MaskablePPO`, stationary mask) | strict | 1,001,472 / 1,001,472 | 0 | 2,573 score, 3.3% clear | 2,755 score, 6.7% clear | 1M-step strict-arcade Standard PPO baseline on core-only `speedrun` objective (`ent_coef=0.01`) |

## Unbundled ancestor artifacts

Recording inventory note: the 50k hybrid milestone currently contains the `det_noop30` episode 0 recording only. The documented `sto_fixed` episode 0 file is absent. The retained recording says `selected_by: max_score`, but its score is 19,530 while the saved final `det_noop30` evaluation maximum is 25,250. Both historical artifacts are preserved as recorded.

Historical run identities, hashes and lineage in `meta.json` and `config.json` are preserved verbatim without rewriting provenance. The following ancestor artifacts referenced by lineage are intentionally not bundled here:

- `runs/scratch/strict_v2_exp/S2_joint_auxprim_15k/model.zip` — supervised behaviour-cloning initialization weights (15,000 samples, sha256 `fc0e2c0189d0baa0b47364cf7c9f621d3e75c181a68b3e33e59c55070cb2830c`) used to initialize `strict_v2_a2_joint_auxprim_15k_50k_s1` (and transitively `strict_v2_a2_joint_auxprim_15k_plus100k_s1`). Its parent PPO run `strict_v2_a2_joint_auxprim_15k_50k_s1` **is** bundled.
- `runs/strict_pipeline_reference_s1/demos/demos.npz` — demonstration dataset (15,000 samples) for `strict_pipeline_reference_s1`; only `demos/meta.json` is bundled.
- `runs/strict_pipeline_reference_s1/bc/model.zip` — intermediate BC weights (sha256 `492318d5afe7fbf0e3f7b740b4080df46f71190a8b8049a8603801120e101acf`) for `strict_pipeline_reference_s1`; `bc/config.json` and `bc/meta.json` are bundled for provenance, while the final PPO weights live in `ppo/model.zip`.
- `runs/hybrid_bc_ppo_strict_30k_50k_s1/demos/demos.npz` — demonstration dataset (30,000 samples) for `hybrid_bc_ppo_strict_30k_50k_s1`; `demos/meta.json`, `bc/model.zip`, `ppo/model.zip`, `ppo/model_vecnormalize.pkl`, and all standard + extended evaluation JSONs are bundled.
