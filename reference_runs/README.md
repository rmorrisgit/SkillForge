# reference_runs/

Tracked, curated reference runs: final model weights, configurations, metadata, training summaries, evaluation histories, training lineage, capability telemetry and verified representative replays. Each run uses the same layout as `runs/<name>/` (`config.json`, `meta.json`, `train_summary.json`, `eval_history.csv`, `model.zip`, ...) and is treated as **read-only** by the Lab.

- `runs/` (git-ignored) is where everything generated on this machine goes: training, retraining, discovery, evaluation outputs and newly recorded replays.
- Bundled capabilities are resolved through `capabilities/` (see `capabilities/README.md`), so reference runs require no local `runs/` directory.
- Intermediate PPO checkpoints, demonstration datasets (`demos.npz`), monitor logs and temporary files are excluded.

## Included reference runs

| Run | Policy | Collision mode | PPO steps (current / cumulative) | BC samples | Headline `det_noop30` (30 eps) | Headline `sto_fixed` (30 eps) | Selection reason |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `strict_v2_a2_joint_auxprim_15k_plus100k_s1` | 3-capability Hybrid PPO | strict | 100,352 / 151,552 | 15,000 | 26,789 score, 100% clear | 19,581 score, 100% clear | Strongest continued strict-arcade 3-capability hybrid model (continued from `strict_v2_a2_joint_auxprim_15k_50k_s1`) |
| `strict_v2_a2_joint_auxprim_15k_50k_s1` | 3-capability Hybrid PPO | strict | 51,200 / 51,200 | 15,000 | 20,997 score, 100% clear | 16,405 score, 100% clear | 50k strict-arcade 3-capability hybrid milestone with two verified representative replays (`det_noop30` ep 0, `sto_fixed` ep 0) |
| `strict_pipeline_reference_s1` | 3-capability Hybrid PPO (BC → PPO pipeline) | strict | 51,200 / 51,200 | 15,000 | 22,211 score, 100% clear | 15,948 score, 100% clear | End-to-end strict-arcade hybrid pipeline reference (`pipeline_config.json`, `pipeline_summary.json`, `demos/meta.json`, `bc/` metadata, `ppo/`) |
| `std_profile_combined_s1` | Standard PPO (`MaskablePPO`, stationary mask) | legacy | 1,001,472 / 1,001,472 | 0 | 3,862 score, 46.7% clear | 2,629 score, 6.7% clear | Strongest evaluated Standard PPO baseline on comparable 30-episode evaluation suites (`det_fixed` 5,040 / 100% clear, `det_noop30` 3,862 / 46.7% clear) and same `profile_combined` objective |

## Unbundled ancestor artifacts

Historical run identities, hashes and lineage in `meta.json` and `config.json` are preserved verbatim without rewriting provenance. The following ancestor artifacts referenced by lineage are intentionally not bundled here:

- `runs/scratch/strict_v2_exp/S2_joint_auxprim_15k/model.zip` — supervised behaviour-cloning initialization weights (15,000 samples, sha256 `fc0e2c0189d0baa0b47364cf7c9f621d3e75c181a68b3e33e59c55070cb2830c`) used to initialize `strict_v2_a2_joint_auxprim_15k_50k_s1` (and transitively `strict_v2_a2_joint_auxprim_15k_plus100k_s1`). Its parent PPO run `strict_v2_a2_joint_auxprim_15k_50k_s1` **is** bundled.
- `runs/strict_pipeline_reference_s1/demos/demos.npz` — demonstration dataset (15,000 samples) for `strict_pipeline_reference_s1`; only `demos/meta.json` is bundled.
- `runs/strict_pipeline_reference_s1/bc/model.zip` — intermediate BC weights (sha256 `492318d5afe7fbf0e3f7b740b4080df46f71190a8b8049a8603801120e101acf`) for `strict_pipeline_reference_s1`; `bc/config.json` and `bc/meta.json` are bundled for provenance, while the final PPO weights live in `ppo/model.zip`.
