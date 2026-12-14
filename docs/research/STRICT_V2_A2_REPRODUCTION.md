# strict_v2_a2_joint_auxprim_15k_50k_s1: reproduction record and results

Hybrid PPO with three capabilities on the **strict collision engine**, fine-tuned for 50,000 steps from a joint hybrid behaviour-cloning (BC)
model. This page records how every input was produced, which steps are reproducible from tracked files, and the final marginal-ablation
evaluation. Every value below is copied from the run's own `config.json` / `meta.json`, the BC run's `meta.json`, the demo set's `meta.json`,
or `runs/gameplay_eval/strict_v2_a2_50k_marginal.json`. Nothing here was re-run to produce it.

> **Reproducibility status: procedure complete, bitwise identity not verified.** Every stage now has a tracked producer. Stages 3 and 4
> come from the recovered `diagnostics/strict_v2_collect_and_train.py`. Its settings were checked against the stored demo set and BC metadata
> (see "Stages 3-4"), but nothing was re-run, so whether a fresh run reproduces the same `demos.npz` and `model.zip` bytes is untested.
> Stage 3 also needs one ignored input, the legacy primitive BC `runs/planner_bc/bc_d1h64`.

## Pipeline and pinned identities

| # | Stage | Output | Identity | Produced by | Reproducible from a clean checkout |
|---|---|---|---|---|---|
| 1 | Capability sources | `capabilities/libraries/{ra_experimental_library,safe_looping_h60_library,abstain_escape_h40_library}/skills/*/v1/skill.py` | sha256 per capability (table below) | tracked files | yes |
| 2 | Capability libraries + 3-cap mixed manifest | recorded as `runs/ra_experimental_library`, `runs/scratch/safe_looping_h60_library`, `runs/scratch/abstain_escape_h40_library`, `runs/scratch/exp001_h60_abstain_escape_h40_mixed/mixed_manifest.json`; tracked as `capabilities/libraries/...` and `capabilities/manifests/mixed_634496e8….json` (`capabilities/locations.json` maps one to the other) | manifest_hash `634496e87197af70b54e8c553fa678828c559e1727f60026cd3732cbc10aad0a` | tracked files; `python -m diagnostics.reproduce_3cap setup-libraries` optionally re-creates local copies under `runs/` | yes |
| 0 | Legacy primitive planner BC (input to stage 3) | `runs/planner_bc/bc_d1h64/model.zip` | sha256 `da446f75ddfe4d6779248903a4222a9556a3876126efda4b6ef1d2514116ab97` | `diagnostics/planner_bc.py collect` + `clone` (75,000 pairs, lr 1e-3, batch 512, 12 epochs) | yes in procedure; exact collect arguments not re-checked here |
| 3 | Joint hybrid demonstrations (strict) | `runs/scratch/strict_v2_exp/hybrid_demos_strict_15k/{demos.npz,meta.json}` | 15,000 pairs, seed 9980; `demos.npz` sha256 `5402f7b74d7685c0035c94f76d6e92e0bdf0ac3ae5868f2a0d8b241567761b8e` | `diagnostics/strict_v2_collect_and_train.py` | yes (procedure); bitwise untested |
| 4 | Joint hybrid BC | `runs/scratch/strict_v2_exp/S2_joint_auxprim_15k/model.zip` | sha256 `fc0e2c0189d0baa0b47364cf7c9f621d3e75c181a68b3e33e59c55070cb2830c` | `diagnostics/strict_v2_collect_and_train.py` | yes (procedure); bitwise untested |
| 5 | Hybrid PPO, 50k steps | `runs/strict_v2_a2_joint_auxprim_15k_50k_s1/model.zip` | sha256 `53607c04a108a19838d4ec980b5081f35a313c4832558ea2fccfe341e6a5246c`, training_hash `0828d2cb757c732c`, eval_hash `f0c55aeb063dd7cd` | `configs/experiments/strict_v2_a2_joint_auxprim_15k_50k.json` | yes, given stage 4's model |
| 6 | Marginal ablation evaluation | `runs/gameplay_eval/strict_v2_a2_50k_marginal.json` | 5 games x 3 seeds x 2 suites x 5 conditions | `diagnostics/gameplay_eval.py --ablate-marginal` | yes, given stage 5's model |

Lineage: the BC stage now reports 8 actions and its three capabilities (`skillforge/lineage.py` reads the BC run's recorded
`hybrid.action_space_size`; primitive planner BC runs, which record no hybrid action space, still report 5). The run's stored `meta.json`
was written before this fix and still says 5 for that stage; it is left unchanged as a historical record.

The PPO and BC runs both record `git_commit` `c9ae36b01dd5fd94c85c26beb700d6b907546819` with `git_dirty: true`. The working-tree changes
they depended on (strict engine, lineage, `reproduce_3cap.py`, capability sources) are staged on branch `mixed-hybrid-capabilities` and
must be committed together with this page.

Environment recorded at training: Python 3.13.17, torch 2.15.0+cpu, stable-baselines3 / sb3-contrib 2.9.2, gymnasium 1.4.0, numpy 2.5.5,
Windows 11, native library sha256 `c26adc4e5c4bee59dd7736855ed5267173ab933a21aa42d73ed3272632a6fc59`.

### Capabilities (action indices 5-7)

| Action | Capability | Name | Origin / tier | Horizon | sha256 | Library id |
|---|---|---|---|---|---|---|
| 5 | exp_001@v1 | ra_safe_pellet_0_s1 | llm_experimental / experimental (reward-aligned-v1, training_ready_experimental) | 20 | `0eff70928a928c606764fbc362fc27f756b054fadaea8cb5be322ec8965d6f9e` | (experimental library) |
| 6 | pred_001@v1 | safe_looping_h60 | human_reference / predictive | 60 | `412aa139ec6834e185a5d259328f7d1f60fe75fe86d49d35cd43fc993aa80b4f` | lib-3ffd30c20d024828 |
| 7 | pred_002@v1 | abstain_escape_h40 | human_reference / predictive | 40 | `cbfdcc6a83320343223bf63a62d16d3ec26dc4403ca26d41c2b0fa30aae28c52` | lib-ce20eb79905c412f |

All three use the controller continuation and at most 1,200 simulator steps per decision. Action space: 8 (5 primitives + 3 capabilities),
stationary mask, one primitive step per selection (single-step hybrid).

## Reproduction commands (PowerShell, repository root)

```powershell
# 1-2. capability libraries and the frozen 3-cap manifest (refuses to overwrite a skill file with a different hash)
.\.venv\Scripts\python.exe -m diagnostics.reproduce_3cap setup-libraries
.\.venv\Scripts\python.exe -m diagnostics.reproduce_3cap check

# 0. strict native core (bootstrap.py builds only the legacy core) and the legacy primitive planner BC input
.\.venv\Scripts\python.exe pacman_gym\build.py --strict          # pacman_core_strict.dll; recorded sha256 C26ADC4E...FC59
(Get-FileHash runs\planner_bc\bc_d1h64\model.zip -Algorithm SHA256).Hash   # DA446F75...AB97 (or rebuild with diagnostics/planner_bc.py)

# 3-4. strict demos (reused if runs/scratch/strict_v2_exp/hybrid_demos_strict_15k exists) and every strict BC variant, ~130 s recorded.
#      Writes all of runs/scratch/strict_v2_exp/; stage 5 uses only S2_joint_auxprim_15k. No command-line arguments.
.\.venv\Scripts\python.exe diagnostics\strict_v2_collect_and_train.py
(Get-FileHash runs\scratch\strict_v2_exp\S2_joint_auxprim_15k\model.zip -Algorithm SHA256).Hash   # original: FC0E2C01...830C

# 5. hybrid PPO (50,000 requested; 51,200 actual = 25 rollouts of 8 envs x 256 steps)
.\.venv\Scripts\python.exe -m skillforge.train --experiment strict_v2_a2_joint_auxprim_15k_50k --name strict_v2_a2_joint_auxprim_15k_50k_s1

# 6. marginal ablation evaluation (about 750 s recorded)
.\.venv\Scripts\python.exe -m diagnostics.gameplay_eval strict_v2_a2_joint_auxprim_15k_50k_s1 --ablate-marginal --games 5 --seeds 10000 20000 30000 --out runs/gameplay_eval/strict_v2_a2_50k_marginal.json
```

The training command's configuration was checked against the original run without training: building it from the tracked experiment
file gives a configuration identical to the run's `config.json` (no differing keys) and the same training hash (`0828d2cb757c732c`) and
evaluation hash (`f0c55aeb063dd7cd`).

The original commands, recovered from the PowerShell history (`PSReadLine\ConsoleHost_history.txt`), were:

```powershell
.\.venv\Scripts\python.exe -W ignore -m skillforge.train --experiment bcft_3cap_abstain_escape_h40_bc_p80_200k `
    --name strict_v2_a2_joint_auxprim_15k_50k_s1 --timesteps 50000 --set env.collision_mode=strict `
    --set train.init_model=runs/scratch/strict_v2_exp/S2_joint_auxprim_15k/model.zip --torch-threads 4
.\.venv\Scripts\python.exe -W ignore -m diagnostics.gameplay_eval runs/strict_v2_a2_joint_auxprim_15k_50k_s1 --ablate-marginal `
    --games 5 --seeds 10000 20000 30000 --workers 6 --torch-threads 1 --out runs/gameplay_eval/strict_v2_a2_50k_marginal.json
```

The tracked `strict_v2_a2_joint_auxprim_15k_50k` experiment file is that training command folded into one saved configuration (same hashes).
Worker and thread counts do not change results; each (condition, suite, seed) job keeps its own RNG.

### PPO configuration (stage 5)

`env.collision_mode = "strict"`, `frame_skip 4`, `max_episode_steps 10000`, `noop_max 0`; reward `profile_combined` (preset weights, reward-terms-v3,
not customised); MaskablePPO, stationary mask, `normalize.reward = true`; `learning_rate 5e-5`, `n_steps 256`, `batch_size 512`, `n_epochs 4`,
`gamma 0.99`, `gae_lambda 0.95`, `clip_range 0.1`, `ent_coef 0.005`, `vf_coef 0.5`, `max_grad_norm 0.5`; `net_arch [256, 256]`; `n_envs 8`,
`seed 1`, `total_timesteps 50000`, `checkpoint_freq 50000`; `features.timers = false`; eval seed 10000 with suites det_fixed (1 episode),
sto_fixed (30), det_noop30 (30). Init model: stage 4's BC model (sha256 verified at training).

## Stages 3-4: `diagnostics/strict_v2_collect_and_train.py`

Recovered from the agent session that ran it at 17:12-17:13 on 2026-12-13. One run of `main()` writes, under `runs/scratch/strict_v2_exp/`:
the demo set, a strict primitive BC (`S_prim_bc_strict_15k`), four joint BC variants (`S2_joint_auxprim_15k`, `S2_joint_priority_15k`,
`S2_joint_auxprim_soft_15k`, `S2_joint_mixed_prim75k`), four 5-to-8 calibrations (`S3_*`, whose `warmstart.json` files name this tool) and
`train_summary_strict.json`. It is the strict-engine port of the earlier legacy series in `runs/scratch/streamline_part2/`. All values are
fixed in `main()`; the script takes no arguments.

**Demonstration collection** (`collect_strict_hybrid_dataset(pairs=15000, segment=1000, explore=0.10, fresh_share=0.40, seed=9980)`):
- Environments: the 3-capability mixed manifest on `env.collision_mode="strict"`, `profile_combined`, stationary mask, no timer features.
  "fresh" = no curriculum, `noop_max=30`; "curriculum" = `curriculum.enabled`, probability 1.0, `weight_later=2`, `weight_danger=2`,
  `curriculum.seed=9980`. Both are asserted to be strict.
- One `numpy.random.default_rng(9980)` draws each trajectory's kind (fresh with probability 0.40), its reset seed, the exploration coin and
  random actions.
- Each trajectory lasts up to 1,000 decisions, ending early at a game over. Even trajectory ids are driven by the priority label, odd ids by
  the planner.
- Teacher: the planner (`skillforge.planner.Planner`, depth 1, horizon 64, fixed aggregation) gives the primitive label (falling back to the
  first legal primitive if its choice is masked). **Priority label: pred_002 (7) if available, else exp_001 (5), else pred_001 (6), else the
  planner's action.**
- Exploration: with probability 0.10 a uniformly random legal action of the 8 is executed instead. The planner's plan is reset after an
  exploratory step, or after a capability whose action differs from the planner's.
- Validation split: whole trajectories with `id % 8 == 7`.
- Also stored, not used by the joint BC: the legacy primitive BC's (`runs/planner_bc/bc_d1h64`) greedy action, actor latents and logits.
  These feed the 5-to-8 calibrations and agreement statistics.
- An existing `demos.npz` + `meta.json` is reused, not regenerated.

**Joint BC** (`train_strict_approach2("S2_joint_auxprim_15k", epochs=12, batch=512, lr=1e-3, aux_prim_coef=0.5, label_smooth=0.08, mix_prim75k=False, seed=1)`):
- Network: a fresh MaskablePPO `MultiInputPolicy` over the 8-action strict 3-cap environment, `net_arch [256, 256]` (config defaults).
  Built after `torch.manual_seed(1)` with `seed=1`.
- Optimiser: Adam, learning rate 1e-3, its own instance. The SB3 `learning_rate 0.00025` stored in the model is not used for BC.
  Gradient-norm clip 0.5.
- Batches: 512, from `default_rng(1)` permutations of the training pairs; `len // 512` batches per epoch, 12 epochs.
- Loss per batch:
  - 8-way masked cross-entropy on the priority labels, with label smoothing 0.08 spread uniformly over the legal actions;
  - plus `0.5 *` MSE between the value head and discounted returns (gamma 0.99, per trajectory, divided by the training returns' standard deviation);
  - plus `0.5 *` unsmoothed 5-way masked cross-entropy of the first five logits against the planner's primitive label (the auxiliary loss).
- Model selection: the epoch with the lowest unsmoothed validation 8-way NLL (epoch 6 here); its weights are saved.
- The `gradient_health` statistics are the saved policy's probabilities on validation states where each capability is available:
  - `det_win_rate`: share where the capability is the argmax;
  - `p_mean` and the `p_p10` / `p_p50` / `p_p90` percentiles of its probability;
  - `pct_gt99`: share with probability > 0.99;
  - `mean_p1mp`: mean of p(1−p).

**Checked against the stored artifacts (read-only):**

| Setting | Script | Stored | |
|---|---|---|---|
| pairs, trajectories, seed, segment, explore, fresh share | 15000, (16 produced), 9980, 1000, 0.10, 0.40 | `meta.json`: same; `demos.npz`: 15,000 pairs, ids 0-15 | match |
| priority rule 7 > 5 > 6 > planner | as above | recomputed from `mask8` and `prim_planner` for all 15,000 pairs: 0 mismatches; histogram 32, 2587, 2103, 2538, 2482, 589, 805, 3864 | match |
| validation = `id % 8 == 7` | as above | `validation` array identical, 1,427 pairs | match |
| planner, manifest, objective, collision mode | d1/h64/fixed, 3-cap, profile_combined, strict | `meta.json`: same; manifest hash `634496e8...0aad0a` | match |
| BC teacher strings | `strict_joint_hybrid_bc(priority, aux_prim=0.5, smooth=0.08, mix_legacy_prim75k=False)` / `(priority, aux=0.5, eps=0.08)` | BC `meta.json` lineage / `data_meta`: same | match |
| BC aux, smoothing, epochs, pairs, method | 0.5, 0.08, 12, 15,000 (+0 legacy), `S2_joint_auxprim_15k` | BC `meta.json`: same; best epoch 6 | match |
| 8-action lineage, strict tag | stage `action_space` 8, capabilities, `collision_mode` strict | BC `meta.json`: same | match |
| strict native library | built by `pacman_gym/build.py --strict` | on disk `c26adc4e...fc59` = both runs' `native_library_sha256` | match |

The BC learning rate (1e-3), batch size (512), optimiser (Adam) and value-loss weight (0.5) are not written to the BC `meta.json`. They come only
from the script, which is the recovered original.

**Ignored inputs and caveats**
- `runs/planner_bc/bc_d1h64/model.zip` (sha256 `da446f75...ab97`, legacy engine, from `diagnostics/planner_bc.py`, 75,000 pairs) must be present.
  The script loads it unconditionally. It does not influence the demo actions or labels, or the joint BC, but its outputs are stored in
  `demos.npz`, so a missing or different model changes the file's bytes.
  - **Regenerating it** (legacy engine, `diagnostics/planner_bc.py`). The recorded values equal every default of that tool:
    - demos: 75,000 pairs, seed 1, segment 1000, explore 0.1, fresh share 0.4, `profile_combined`, planner d1/h64/fixed; 76 trajectories,
      9,000 validation pairs;
    - clone: 12 epochs, lr 1e-3, batch 512, value coefficient 0.5, entropy 0, seed 1; best epoch 6.

    ```powershell
    .\.venv\Scripts\python.exe -m diagnostics.planner_bc collect --pairs 75000 --seed 1 --out runs/planner_bc/demos_d1h64
    .\.venv\Scripts\python.exe -m diagnostics.planner_bc clone --data runs/planner_bc/demos_d1h64 --epochs 12 --lr 0.001 --batch 512 --seed 1 --out runs/planner_bc/bc_d1h64
    ```

    This model was trained on 2026-12-12 (commit `f002c54`, dirty working tree) with a legacy native library whose sha256 was
    `180d07a6...d46a`. A rebuilt legacy core or a different thread count may give different bytes. Like stages 3-4, its bitwise
    reproduction is unverified. Prefer copying the original `model.zip` (sha256 `da446f75...ab97`) where it is available.
- `runs/planner_bc/demos_d1h64/demos.npz` (from the `collect` command above) is read only by the `S2_joint_mixed_prim75k` variant. The
  original script then trained that variant **silently** without the 75,000 extra pairs when the file was missing. It now stops with a
  `FileNotFoundError` instead. Because `main()` trains that variant after `S2_joint_auxprim_15k` and `S2_joint_priority_15k`, a missing file
  stops the run after those models are written, before the soft and calibration variants and `train_summary_strict.json`. It does not affect
  `S2_joint_auxprim_15k`.
- The strict native core is not built by `bootstrap.py`; run `python pacman_gym/build.py --strict` (needs the zig toolchain from bootstrap).
- Machine-specific paths:
  - The original had `ROOT` hard-coded to the author's checkout directory (an absolute Windows user-profile path). It is now derived from the
    script's location. Besides the missing-75k-demos error below, this is the only change to the file.
  - `make_strict_3cap_cfg` still writes `hybrid.library` as an absolute path. That is why the BC `config.json` contains `<checkout>/runs/scratch/...`
    and why its recorded `training_hash` (`e713eac9f6435cfe`) is specific to that checkout location. It does not change any weights. It is
    kept as-is to preserve the original behaviour.
- Bitwise reproduction is untested. CPU float results can differ with thread count (the BC run recorded 12 torch threads) and library
  versions, so a re-run should be compared on the recorded validation metrics (val_nll8 0.4749, val_acc8 0.8633) as well as on the SHA-256.

## Results: marginal ablation (`runs/gameplay_eval/strict_v2_a2_50k_marginal.json`)

Final model; fresh games only (no curriculum starts); 5 games per suite and seed; seeds 10000, 20000, 30000; `det` = deterministic policy,
`sto` = sampled policy. "without_N" disables one capability while keeping the 8-action space (leave-one-out); "removed" disables all three.
Values are means over the 3 seeds (15 games per row); "no-death" counts games without a lost life.

| Condition | Policy | Levels cleared | Max level | Pellets | Score | Lives lost | No-death games |
|---|---|---|---|---|---|---|---|
| all capabilities | det | **7.47** | 10 | 1949.5 | 22,078 | 2.07 | 1 |
| all capabilities | sto | **5.53** | 8 | 1550.7 | 18,147 | 2.40 | 1 |
| without exp_001 (ra_safe_pellet_0_s1) | det | 7.20 | 9 | 1928.7 | 23,625 | 2.00 | 3 |
| without exp_001 | sto | 4.13 | 8 | 1187.5 | 14,335 | 2.73 | 0 |
| without pred_001 (safe_looping_h60) | det | 5.40 | 8 | 1501.9 | 18,099 | 3.00 | 0 |
| without pred_001 | sto | 2.00 | 6 | 696.7 | 8,121 | 3.00 | 0 |
| without pred_002 (abstain_escape_h40) | det | 5.13 | 8 | 1419.2 | 16,731 | 3.00 | 0 |
| without pred_002 | sto | 0.47 | 3 | 325.7 | 3,791 | 3.00 | 0 |
| all removed | det | 0.00 | 1 | 221.5 | 2,495 | 3.00 | 0 |
| all removed | sto | 0.00 | 1 | 184.0 | 2,029 | 3.00 | 0 |

Per seed, levels cleared with all capabilities: det 7.0 / 8.0 / 7.4, sto 5.8 / 4.8 / 6.0. Every seed and policy cleared level 1 in all
games.

Capability use with all available (det@10000): capabilities chosen on 46.9% of steps; pred_002 is available on 36.4% of steps and chosen
every time it is available; pred_001 available 36.0%, chosen 21.2% of the time; exp_001 available 5.9%, chosen 49.5%.

**Reading.** The policy depends on its capabilities. With all three removed it clears no level and loses every life (games last about 590-860 steps on average per suite).
pred_002 (abstain_escape_h40) has the largest marginal effect (sampled policy: 5.53 → 0.47 levels), then pred_001 (5.53 → 2.00).
Removing exp_001 changes the deterministic policy little (7.47 → 7.20; slightly higher score and more no-death games) but lowers the
sampled policy (5.53 → 4.13). These are 15 games per row on 3 seeds, so differences below about one level should not be over-read.

## Dependencies on ignored or machine-specific files

- `.gitignore` ignores `/runs/` and `.tmp/`. Every artifact above lives under `runs/` and is not committed. The tracked inputs are the
  capability sources, `diagnostics/reproduce_3cap.py`, the experiment JSON and the evaluation script.
- The PPO configuration and the mixed manifest use repository-relative paths only (`runs/...`).
- The BC run's own `config.json` (ignored, not read by PPO training) records `hybrid.library` as an absolute path into the author's checkout,
  written by the stage 3-4 script (see "Ignored inputs and caveats" above). It does not affect the model.
- Stage 3 reads the ignored `runs/planner_bc/bc_d1h64/model.zip`; stage 4's `S2_joint_mixed_prim75k` variant (not used here) reads
  `runs/planner_bc/demos_d1h64/demos.npz`.
- `diagnostics/strict_v2_collect_and_train.py` is currently untracked and must be added with this page.
- `runs/scratch/ref_endgame_h60.py` and `ref_safe_looping_h60.py` (ignored) are the original capability drafts. They are not needed: the tracked
  `.skill.py` files carry the same hashes.
