# Hybrid BC → PPO Training Pipeline

`skillforge.hybrid_pipeline` consolidates the two-stage strict hybrid training procedure from `strict_v2_a2_joint_auxprim_15k_50k` (`docs/research/STRICT_V2_A2_REPRODUCTION.md`) into one reusable, configurable command.

It runs four explicit stages in order:

1. **Validate (`validate`)** — checks configuration values, native engine binary (`pacman_core_strict.dll` or `pacman_core.dll`), capability manifest and library integrity (compiling and verifying pinned source hashes), teacher priority resolution, and non-overwrite output paths before starting any training.
2. **Demonstrations (`demos`)** — collects capability-aware hybrid demonstrations using the predictive planner and configurable capability-priority teacher on fresh and curriculum starts. Does **not** require any legacy primitive BC model.
3. **Joint Behaviour Cloning (`bc`)** — trains a single `(5 + N)`-action `MaskablePPO` `MultiInputPolicy` with masked label-smoothed cross-entropy, value-head return regression, and auxiliary 5-way primitive planner cross-entropy. Selects the epoch with lowest unsmoothed validation joint NLL, records per-capability gradient health, and writes a `skillforge-lineage/1` BC artifact.
4. **PPO Fine-Tuning & Evaluation (`ppo`)** — delegates directly to `skillforge.train.train` initialized from `bc/model.zip`, preserving exact PPO training, checkpointing, evaluation suites, hybrid telemetry, and cumulative lineage.

## Quick start (reference strict 3-cap configuration)

Prerequisites on a clean checkout:

```powershell
# Build the strict-collision native core
.\.venv\Scripts\python.exe pacman_gym\build.py --strict
```

The reference 3-capability libraries and mixed manifest are tracked in `capabilities/` (see `capabilities/README.md`). The recorded
`runs/...` locations in the configuration resolve to them automatically when `runs/` does not have a local copy, so nothing is
materialized at install time. `python -m diagnostics.reproduce_3cap setup-libraries` is optional and only re-creates local copies under `runs/`.

Validate dependencies without training:

```powershell
.\.venv\Scripts\python.exe -m skillforge.hybrid_pipeline --dry-run --name strict_hybrid_check
```

Run the full reference procedure (`configs/hybrid_bc_ppo_strict_v2.toml`):

```powershell
.\.venv\Scripts\python.exe -m skillforge.hybrid_pipeline --name strict_v2_repro_s1 --torch-threads 4
```

## Reference hyperparameters (`configs/hybrid_bc_ppo_strict_v2.toml`)

| Stage | Setting | Reference value |
|---|---|---|
| Pipeline | `collision_mode`, `objective`, `mask_mode`, `timers` | `"strict"`, `"profile_combined"`, `"stationary"`, `false` |
| Hybrid | `manifest`, `allow_non_production`, `allow_experimental` | 3-cap mixed manifest, `true`, `true` |
| Demos | `pairs`, `segment`, `explore`, `fresh_share`, `noop_max`, `seed` | `15000`, `1000`, `0.10`, `0.40`, `30`, `9980` |
| Demos | `rollout_policy`, `validation_mod`/`validation_rem` | `"alternating"`, `8` / `7` |
| Demos | `planner` (`depth`, `horizon`, `aggregation`) | `1`, `64`, `"fixed"` |
| Demos | `teacher.strategy`, `teacher.priority` | `"priority"`, `["pred_002@v1", "exp_001@v1", "pred_001@v1"]` |
| BC | `epochs`, `batch_size`, `lr`, `aux_prim_coef`, `label_smooth`, `vf_coef`, `max_grad_norm`, `seed` | `12`, `512`, `1e-3`, `0.5`, `0.08`, `0.5`, `0.5`, `1` |
| PPO | `total_timesteps`, `n_envs`, `learning_rate`, `n_steps`, `batch_size`, `n_epochs`, `clip_range`, `ent_coef`, `seed` | `50000`, `8`, `5e-5`, `256`, `512`, `4`, `0.1`, `0.005`, `1` |

## Customizing runs

Every stage is configurable via a TOML config file (`--config`) or CLI overrides:

```powershell
# Different capability manifest (supports any number of capabilities N -> Discrete(5 + N))
.\.venv\Scripts\python.exe -m skillforge.hybrid_pipeline `
    --manifest runs/my_set/manifest.json `
    --teacher-priority "cap_b@v1,cap_a@v1" `
    --demo-pairs 10000 --bc-epochs 10 --ppo-timesteps 30000 `
    --seed 7 --collision-mode strict --name custom_2cap_s7

# Reuse an existing demonstration dataset (validated against manifest_hash and collision_mode)
.\.venv\Scripts\python.exe -m skillforge.hybrid_pipeline `
    --demos-dir runs/strict_v2_repro_s1/demos `
    --bc-seed 2 --ppo-seed 2 --name strict_v2_repro_s2

# Override any nested TOML key with --set
.\.venv\Scripts\python.exe -m skillforge.hybrid_pipeline `
    --set bc.aux_prim_coef=0.25 --set bc.label_smooth=0.12 --name aux_ablation
```

### Teacher priority formats

`demos.teacher.priority` (or `--teacher-priority`) accepts:
- Ordered capability identifiers: action indices (`7,5,6`), `skill_id@vN` (`pred_002@v1,exp_001@v1,pred_001@v1`), unique `skill_id`, or unique capability `name`.
- `"manifest_order"` (or empty list `[]`): uses capabilities in manifest order (`5, 6, ..., 5 + N - 1`).
- `"reverse_manifest_order"`: uses capabilities in reverse manifest order.
- `--teacher-strategy planner`: disables capability priority and labels with the planner only.

When `--manifest` is overridden on the CLI without `--teacher-priority`, priority defaults to manifest order and `allow_experimental` is auto-detected from the manifest tier.

## Output layout and lineage

All outputs are written to `runs/<name>/` (or `--out-dir`; existing non-empty directories are never overwritten):

```text
runs/<name>/
  pipeline_config.json    # resolved pipeline configuration
  pipeline_summary.json   # stage timings, artifact SHA-256 hashes, BC metrics, PPO final eval, full lineage
  demos/
    demos.npz             # obs_*, mask (N x (5+K)), prim_planner, label_priority, cap_prims, reward, trajectory, validation, start
    meta.json             # manifest_hash, demos_sha256, teacher config, availability/overlap/agreement stats
  bc/
    config.json           # SkillForge config for BC policy construction
    meta.json             # experiment_type=planner_behaviour_cloning, hybrid provenance, BC hyperparameters, gradient health, lineage
    model.zip             # best-validation-NLL joint BC policy
  ppo/
    config.json           # resolved SkillForge PPO config (with train.init_model -> bc/model.zip)
    meta.json             # init_model sha256, hybrid provenance, complete skillforge-lineage/1
    model.zip             # final PPO-fine-tuned model
    checkpoints/          # periodic checkpoints
    evals.jsonl           # evaluation records with lineage
    eval_history.csv
    hybrid_eval.jsonl
    hybrid_telemetry.json
    train_summary.json
```

**Lineage & provenance guarantees:**
- `bc/meta.json` records `current_ppo_steps = 0`, `action_space = 5 + N`, capability provenance (`skill_id`, `version`, `name`, `origin`, `tier`, `sha256`), and `behaviour_cloning.total_samples = pairs`.
- `ppo/meta.json` and `pipeline_summary.json` trace `bc/model.zip` by SHA-256, producing `status = "complete"`, `inherited_ppo_steps = 0`, `current_ppo_steps = actual_ppo_steps`, `cumulative_ppo_steps = actual_ppo_steps`, and `behaviour_cloning.total_samples = pairs` strictly separate from PPO environment steps.
- The resulting `ppo/` directory is a standard SkillForge run compatible with `skillforge.evaluate`, `skillforge.replay`, and `diagnostics.gameplay_eval`.

## Preserved legacy tools

Existing training commands (`python -m skillforge.train`), historical experiment configurations (`configs/experiments/strict_v2_a2_joint_auxprim_15k_50k.json`), and historical research scripts (`diagnostics/strict_v2_collect_and_train.py`) remain unchanged.
