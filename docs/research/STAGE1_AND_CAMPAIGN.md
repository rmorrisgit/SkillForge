# Stage 1: multi-step hybrid PPO, the controlled experiment, and the foundational discovery campaign

Status: Stage 1 **seed 1 trained and evaluated** (all four arms, section 3a); seeds 2 and 3, the discovery campaign and reward sweeps are **not
started** and wait for review. Stage 0 evidence and its pre-registered
conclusions are unchanged (`runs/protocol_option_confirm_v1.json`, `runs/diagnostics/option_confirm/report.json`).

## 1. What Stage 0 showed

Capability: `route_planner` (human reference, experimental). Executed as an option for K primitive steps at branch states of games two frozen speedrun
PPO policies play; compared over a 240-step horizon with the policy alone from the same state (paired), continuing after a lost life. Two fresh
confirmatory pools (seeds 9471, 9472), 120 branches each from 9 to 10 games. Return = discounted speedrun return (the policies' own reward and gamma).
Values: mean [one-sided 95% lower bound, upper] per branch.

| reference | K | return vs policy | vs duration-matched random | pellets | lives lost | levels |
|---|---|---|---|---|---|---|
| speedrun_ppo, 9471 | 20 | **+17.4** [0.64, 36.0] | +64.1 | +1.13 | +0.067 | +0.042 |
| speedrun_ppo, 9472 | 20 | **+13.5** [0.19, 27.5] | +58.8 | +0.82 | +0.125 | +0.008 |
| speedrun_ppo, 9471 | 1 | +3.9 [-2.8, 13.3] | +3.0 | +0.22 | +0.017 | 0 |
| speedrun_ppo, 9472 | 1 | +7.2 [0.03, 15.5] | +13.6 | +0.67 | +0.033 | +0.017 |
| ent001 (secondary), 9471 | 20 | +11.7 [2.7, 21.6] | +49.0 | +0.49 | +0.017 | +0.017 |
| ent001 (secondary), 9472 | 20 | +3.8 [-7.7, 16.4] | +57.2 | -1.07 | -0.017 | +0.008 |
| ent001 (secondary), 9471 | 1 | -2.7 [-5.0, -0.3] | -3.1 | -0.43 | +0.025 | -0.008 |
| ent001 (secondary), 9472 | 1 | -3.2 [-7.5, 0.6] | +2.3 | -0.64 | -0.008 | -0.008 |

* **H1 passed** (primary reference, K = 20, all states: lower bound > 0 in both pools), but narrowly: 0.64 and 0.19 on a mean of 13 to 17 return units
  (about one or two pellets' worth). Mean execution length 18.5 of 20 steps; 86% of executions ended at the bound, 13% at the capability's own None.
* **K1 versus K20.** One step of route_planner is worth about nothing (primary +3.9 and +7.2 with lower bounds -2.8 and 0.03; secondary negative). Its
  value appears only when it keeps control: the evidence favours multi-step over single-step execution.
* **The two references differ.** Against the entropy-0.01 policy the K20 effect is smaller (+11.7, +3.8) and one pool's bound is below 0; K1 is negative
  in both pools. A stronger or more deterministic policy leaves less room.
* **Contexts (H1b).** ghost_in_house alone failed (bounds -5.2, -1.6); endgame alone failed (12.9 in one pool, -2.3 in the other); the pre-registered
  union ghost_in_house_or_endgame **passed** (3.5, 0.9). Endgame means are the largest (+47.0, +33.1, and +50.5, +34.4 on the secondary) with wide
  intervals (35 to 54 branches). The contexts were fixed before the confirmatory data (`contexts_origin` in the frozen file), so this is not post-hoc.
* **H2 failed** on both pools. At K = 20 against the primary reference: net benefit -0.12 [-0.18] and -0.15 [-0.19], deaths +0.13 (upper bound 0.22) and
  +0.11 (0.14), pellets -2.8 and -3.3. Requirements failed: `sample_size` (4 episodes, 12 required), `net_benefit`, `no_catastrophic_downside`,
  `pellet_advantage`, `no_short_term_trap`, `no_harm_speedrun_ent001_ppo`. Passed: `replay_integrity`, `beats_random_reference` (0.33, 0.25),
  `distinct_from_controller`.
* **Why H2 failed while H1 passed.** (a) The outcome differs. H2 uses protocol v2's lexicographic outcome: a life lost that the policy kept decides
  "worse" before pellets count. The speedrun reward has `life_loss = 0`, so a lost life costs only the reset time. route_planner rejects moves whose
  simulated future loses a life and stops when a ghost comes within 5 steps, yet it raised deaths by 0.07 to 0.13 per branch and still raised the
  return through faster clearing and occasional level clears. (b) The pool differs: the acceptance pool takes its 150 branches from only 4 games, so `sample_size` (12 episodes) could not pass under the
  frozen pool settings whatever the capability did; the H1 pools used 9 to 10 games. (c) The acceptance branches are a different, smaller set of games,
  and there the pellet difference was negative as well. (b) is a protocol-configuration flaw worth fixing in any future acceptance protocol; (a) is a
  real safety cost and a real objective mismatch.
* **Does this justify Stage 1?** Yes, as an architecture test with a positive control: H1 is pre-registered evidence that executing this capability
  for 20 steps raises the reference policy's own training objective, and K1 is evidence that single-step execution would not. It does **not** establish
  that route_planner is safe (deaths rise), that it implements a clearing strategy, or that a trained hybrid policy will beat standard PPO; the effect is
  small relative to its uncertainty. Stage 1 measures the last question directly.

## 2. Multi-step hybrid PPO (implemented)

Setting: `hybrid.max_option_steps = K` (integer 1 to 200; absent or 1 = single-step hybrid PPO, unchanged). Training hash: unchanged for K = 1 and for every
existing run; K > 1 adds `max_option_steps` to the hybrid part of the hash.

* **Execution** (`skillforge/skills/hybrid_env.py`, `HybridActions`): selecting a capability starts it as an option through the shared Stage 0 executor
  `skillforge/skills/options.py` (unchanged; its hash is pinned by the frozen protocol). It is asked again before every primitive step and ends at its
  own None, a masked action, a runtime error, a lost life, a cleared level, the episode end (termination or time-limit truncation) or K steps.
  Primitive actions stay one step. Availability at a decision is the same mask as single-step hybrid PPO, so the first step always executes.
  Evaluation, re-evaluation and Lab evaluation use the same wrapper, so they execute exactly as training does.
* **Reward**: the wrapper returns the undiscounted sum over the executed steps (episode returns, Monitor and evaluation report what was earned) and
  `info["option_discounted_reward"]` = Σ γ^i r_i, `info["option_steps"]` = k.
* **PPO** (`skillforge/skills/option_ppo.py`, `OptionMaskablePPO`, chosen automatically by `skillforge.evaluate.algorithm` when K > 1): SMDP targets.
  The stored decision reward is the discounted option reward (scaled with VecNormalize's current factor when reward normalization is on);
  TD error δ = R + γ^k V(s') − V(s); GAE A = δ + γ^k λ A' (λ per decision); time-limit bootstrap γ^k V(terminal); `num_timesteps` counts primitive
  environment steps, so `train.total_timesteps`, `eval.freq`, checkpoints (`model_<env steps>_steps.zip`) and the learning-rate schedule are in
  environment steps and budgets match standard PPO. Rollouts hold `n_steps` decisions per environment. With every k = 1 it equals MaskablePPO exactly (test).
* **Metrics**: `EpisodeTracker` counts every executed primitive step (steps, stationary steps, stalls); deaths and level clears happen on an option's last
  step by construction.
* **Telemetry**: `hybrid_telemetry.json` / `hybrid_eval.jsonl` gain `options`: decisions, primitive steps, per capability initiations (and per 1000
  steps), share of steps, mean duration, duration histogram and termination reasons; `primitive_steps_spent` is the real count. `meta.json` records
  `hybrid.options` (K, semantics `option-v1`, trainer `option-ppo-v1`, gamma) and `steps_per_selection = "variable"`.
* **No strategic initiation**: no capability reward, no selection bonus, no forced activation, no preference; PPO's masked distribution is the same as in
  single-step hybrid PPO.
* **Lab**: Experiments > Policy and capabilities > "Capability execution" (maximum primitive steps per selection); the variant panel and summary say how
  a capability executes. Reward profiles appear in the objective list automatically.
* **Tests**: `tests/test_option_ppo.py` (16): GAE equals MaskablePPO for k = 1; hand-computed duration-aware GAE; episode boundaries; reward scaling;
  config validation and hashes; algorithm selection; tracker; option execution in the real engine reproduces a plain environment's rewards for the same
  primitive actions; single-step unchanged; a training run counts environment steps and records durations; time-limit truncation bootstraps with
  γ^k V(terminal); replays record every primitive step of an option.
* **Smoke** (`python -m diagnostics.stage1_smoke`, `runs/diagnostics/stage1_smoke.json`; 4,096-step training, no evaluation) and an end-to-end
  `skillforge.train` run (6,766 environment steps, evaluations at 2,056 / 4,100 / 6,165, checkpoints named by environment steps, final evaluation,
  re-evaluation from `model.zip`) both completed.

## 3. Stage 1 controlled experiment (seed 1 complete)

`python -m diagnostics.stage1_prepare --prepare` wrote `runs/stage1_option_library` (route_planner, human_reference; `duration_control`, the control; one
non-production manifest each) and `configs/experiments/stage1_*.json`. Every arm: speedrun reward, stationary mask, the reference run's PPO, network and
evaluation settings, 1,000,000 environment steps, seed 1; the script checks they differ only in `hybrid.*`.

| arm | configuration | training hash |
|---|---|---|
| Standard PPO | `stage1_standard_s1` (same hash as `runs/speedrun_1M_maskstationary_seed1`, but trained fresh, see 3a) | fdc4ee563c7026d5 |
| Single-step hybrid, route_planner | `stage1_route_single_s1` | ac465dad3d203fb4 |
| Multi-step hybrid, route_planner, K = 20 | `stage1_route_multi_k20_s1` | 4e882485e504ca58 |
| Multi-step hybrid, duration-matched control, K = 20 | `stage1_control_multi_k20_s1` | 441257acb9192819 |

The control (`skillforge/predictive/controls.py`) is available exactly where route_planner's applicability holds and plays a legal move chosen by
fixed arithmetic of the tick and action id (blind to pellets, ghosts and maze). In the smoke run its executions matched route_planner's: mean
18.5 versus 18.6 steps, 89% versus 89% ended at the bound. route_planner is a human-reference positive control, never an LLM discovery and never
production-accepted; its manifest says so.

**Measured throughput** (8 environments, training only): standard 1,643 steps/s, single-step route 436, multi-step route 574, multi-step control 935.
**Estimated wall time per seed** (training + 6 evaluations of 61 games): standard about 8 min (reuse the existing run for seed 1), single-step
route about 55 min, multi-step route about 45 min, control about 25 min: **about 2 hours per seed, about 6 hours for seeds 1 to 3.** Other durations
(K = 5, 10) add about 45 min per arm and seed: `--max-option-steps 10`.

What to compare (per seed, then across seeds): level-1 completion, score, speedrun return, pellets, lives lost, learning curve (evaluation every 200k
steps), capability availability and initiation rate, actual durations and termination reasons, selection by context (from `hybrid_eval.jsonl`), and
performance with the capability removed (`python -m diagnostics.stage1_eval runs/<run> --removed final`: every capability masked, primitive
actions only).
A counterfactual advantage of the capability (Stage 0) and a trained hybrid policy beating standard PPO (Stage 1) are different claims and are
reported separately. Three seeds are a screening design.

Start: `.\.venv\Scripts\python -m skillforge.train --experiment stage1_route_multi_k20_s1` (Lab: Experiments > Start from); all four arms in
sequence: `python -m diagnostics.stage1_run` (logs in `runs/stage1_logs/`). Evaluation of every checkpoint: `python -m diagnostics.stage1_eval
runs/<run> --removed final` (writes `runs/<run>/stage1_eval.json`; `--report` prints the table).

## 3a. Seed-1 results (single seed, no confidence intervals)

**Standard arm trained fresh** (`runs/stage1_standard_s1`). The existing `runs/speedrun_1M_maskstationary_seed1` has the same training hash
(fdc4ee563c7026d5) and evaluation hash (7d0bf23cd2c43538), but a different `train.checkpoint_freq` (500,000 versus 200,000), a different native
library build (sha b906378a versus 15184be8) and no optional config sections, so it did not match exactly. The fresh run's `evals.jsonl` is identical
to the old run's at every evaluation point (final: score 2546, pellets 0.89, sto_fixed), so the library change does not affect results.

**Final model, sto_fixed (30 games).** "Removed" = the same trained policy with every capability masked.

| arm | mean score | max score | L1 pellets | L1 cleared | speedrun return | capability step share (selection share) | mean duration |
|---|---|---|---|---|---|---|---|
| standard | 2546 | 3130 | 0.890 | 0.00 | 1794 | n/a | n/a |
| route_single | 3053 | 6010 | 0.927 | 0.17 | 2222 | 0.245 (0.245) | 1 |
| route_single, removed | 2505 | | 0.866 | 0.00 | 1688 | | |
| route_multi K = 20 | 2934 | 4880 | 0.946 | 0.20 | 2253 | 0.84 (0.223) | 18.3 |
| route_multi, removed | 903 | | 0.346 | 0.00 | 522 | | |
| control_multi K = 20 | 2067 | 2730 | 0.758 | 0.00 | 1531 | 0.03 (0.002) | |
| control_multi, removed | 2250 | | 0.820 | | 1652 | | |

Lives lost 3.00 in every arm (every game ends by losing all lives). Highest level: 2 for both route arms, 1 otherwise. Level-1 clear time (ticks):
route_single 5060, route_multi 4779.

**Other evaluation conditions, final model.** det_noop30: standard 2649 / pellets 0.946 / cleared 0.00 / return 1823; route_single 3741 / 0.973 /
0.40 / 2973 (removed 2900, cleared 0.07); route_multi 2744 / 0.963 / 0.03 / 1884 (removed 918); control 2372 / 0.894 / 0.00 (removed 2487).
det_fixed score: standard 2550, route_single 2680, route_multi 2750, control 2370.

**Option executions** (route_multi, final model, 61 games): 2,721 executions, 2,292 ran the full 20 steps; terminations: max_steps 2,292,
capability_none 421, level_clear 7. Control: 109 executions (max_steps 73, capability_none 36).

**During training** (sto_fixed, evaluation every 200k steps): standard pellets 0.772 → 0.890, clears about 0 throughout; route_multi already at
0.920 pellets, 0.17 cleared, return 2180 at 200k, capability step share 0.89 → 0.84; route_single 0.818 → 0.927; control 0.751 → 0.758, capability
use fell to about 0.

**Gradient updates and time** (1,000,000 environment steps each):

| arm | rollouts | gradient epochs (n_updates) | training wall time | evaluation time |
|---|---|---|---|---|
| standard | 489 | 1952 | 762 s | 272 s |
| route_single | 489 | 1952 | 3487 s | 929 s |
| route_multi K = 20 | 99 | 392 | 2215 s | 605 s |
| control_multi K = 20 | 471 | 1880 | 2104 s | 546 s |

The multi-step route arm made about 5× fewer gradient updates for the same environment-step budget (each rollout holds 256 decisions per
environment, and a decision lasts 18 steps on average). Every final "available" evaluation reproduces the run's `evals.jsonl` exactly.

**Reading (seed 1 only).** Both route_planner arms beat standard PPO on pellets, level-1 completion and training-objective return under
sto_fixed. The multi-step policy depends heavily on the capability (removed: score 903, pellets 0.35); the single-step policy depends on it
moderately (removed: close to standard). The duration-matched control was abandoned by PPO and did slightly worse than standard, so the gain is
not explained by committing to multi-step executions alone. Lives lost are unchanged. route_planner is a human-reference positive control; this
is not evidence about LLM-discovered capabilities. Seeds 2 and 3 are needed before any comparison claim.

Lab artefacts: `runs/stage1_route_multi_k20_s1/replays/` (8 run replays) and `heatmaps/final__sto_fixed__30ep.json`; Runs > training detail shows
the Capabilities panel (step share per evaluation, durations, terminations).

## 4. Foundational objectives: what is representable

The PPO-relative option protocol (`predictive.protocol = "ppo_option"`) is the evaluation aligned with hybrid training (option execution against trained
PPO). It accepts only the original one-step vocabulary: situations any, danger_near, frightened_present, power_pellet_present; metrics
danger/pellet/frightened/power-pellet distance gain. Its branch pool filters by those situations, so a new situation cannot be added without changing
the frozen `ppo_relative.py`. The strategic protocol has richer situations (endgame, near_tunnel, ghost_in_house, ...) and metrics (safe_pellet_gain,
stranded_pellet_reduction, ...), but compares with the pathfinding controller, not with PPO.

| objective | existing | PPO-relative option protocol | note |
|---|---|---|---|
| distant pellet navigation | no | proxy: any / pellet_distance_gain | no "pellets far" situation |
| endgame cleanup | yes (strategic STRAT-11, advanced) | proxy: any / pellet_distance_gain | endgame situation only in the strategic protocol; Stage 0's best context |
| corridor traversal | no | proxy | no corridor situation |
| oscillation recovery | no | proxy | a capability sees no history, so it cannot detect an oscillation; as an option it can still commit to a route |
| pellet cluster clearing | yes (strategic STRAT-10) | proxy | stranded_pellet_reduction only in the strategic protocol |
| cleared-area exit | no | proxy | same situation as distant pellets |
| efficient junction selection | no | proxy | |
| safe pellet collection | yes (strategic) | danger_near / pellet_distance_gain | |
| safe junction navigation | no | proxy | |
| emergency power pellet navigation | yes (catalogue CAP-6) | danger_near / power_pellet_distance_gain | |
| escape route preservation | yes (strategic) | danger_near / danger_distance_gain | |
| multi-ghost avoidance | partly | danger_near / danger_distance_gain | no multi-ghost situation |
| dead-end avoidance | no | danger_near / danger_distance_gain | this maze has no dead ends; the target is trap corridors |
| tunnel navigation | yes (strategic) | proxy | near_tunnel only in the strategic protocol |
| frightened ghost interception | yes (human, catalogue) | frightened_present / frightened_distance_gain | |
| power pellet conservation | no | proxy | |

Because the one-step behaviour stage is only a screen, the PPO-relative option evaluation (dev_pcf, against trained PPO, under v2 outcomes) decides.
A future additive change worth making: situations "pellets_far", "in_corridor" and "endgame" for the PPO-relative pool, as a new protocol version
with its own hash.

## 5. The bounded initial campaign (prepared, not started)

* Objectives: `configs/objectives/catalogue_foundational/` (FND-1 to FND-5: distant pellet navigation, corridor traversal, endgame cleanup, oscillation
  recovery, pellet cluster clearing). Each states the desired outcome and the measured weakness of trained PPO (83 to 95% of pellets, 0 to 3%
  completion, three lives lost in 700 to 950 steps); none says how to implement it. All five share the proxy signature any/pellet_distance_gain, so each
  run has its own library.
* Config: `configs/discovery_campaign_foundational.toml` (a copy of the PPO-relative option config, which stays unchanged): independent sampling of
  12 candidates, shortlist 3, parameter optimisation as before, deterministic None guard, option durations 1, 5, 10 and 20 with the gate at 20,
  development pools only (`screen_only`). Acceptance thresholds unchanged. Provider settings live only in `[llm]`.
* Plan: `python -m diagnostics.foundational_campaign` (prints; `--run` executes sequentially). 24 runs: human-directed (KP3) and combined (KP3R) for
  each target with Qwen2.5-Coder 7B and Llama 3.1 8B (20 guided runs), plus fully autonomous and failure-driven (KP3) as separate untargeted
  conditions (4 runs); knowledge-guided (KP3R) is available. Each run sets `discovery.require_input_class`. The catalogue methodology coincides with
  human-directed here (one signature per library).
* Expected cost: about 12 generations (10 to 40 s each with a local 7B to 8B model) plus up to 3 full PPO-relative development evaluations (several
  minutes each with four durations): **roughly 20 to 40 minutes per run, 8 to 16 hours for all 24.** Not measured; a first slice
  (`--targets endgame_cleanup --methods human --models qwen --run`) gives the real figure.
* Earlier evidence to keep in mind: the guided campaign of `runs/diagnostics/guided_campaign/report.md` accepted 1 of 44 objective attempts; half of the
  samples without runtime repair crashed in the 400-state screen. Screened candidates then need a frozen confirmatory protocol before any claim.

## 6. Objective-aligned PPO-relative acceptance (proposal, not implemented)

A separate protocol ("PPO-relative v5, objective-aligned"), with its own hash; v1 to v4 stay as they are and no historical evaluation is re-judged.

1. **Primary**: paired difference in the reference policy's own training return (its reward weights and gamma, read from the reference run), from the
   same branch state and random stream, the capability executed as an option for the gate duration K (the hybrid policy's execution), the policy
   afterwards, over a fixed horizon continuing after a lost life (Stage 0's H1 measure). Requirement: one-sided 95% lower bound > 0 on every pool.
2. **Controls**: the same difference against a duration-matched random reference and against a duration- and availability-matched control
   capability; the capability must beat both (lower bound > 0).
3. **Independent safety**, not traded against reward: extra deaths per branch upper bound ≤ a fixed limit (for example 0.10, the current value), the
   capability-only death rate ≤ 0.20, replay integrity, determinism, bounded cost. Under speedrun Stage 0's route_planner would fail this (0.22, 0.14):
   a reward gain bought with deaths is not accepted.
4. **Gameplay outcomes reported separately**, not required jointly: deaths, pellets, score, level completion.
5. **Claimed strategy**: the behaviour-stage metric of the objective (what the capability says it does) must still pass on development states; a
   reward gain alone does not show that the capability implements its claimed strategy.
6. **Sample design** that can pass: branches spread over at least 12 games (a per-game cap), unlike the frozen v4 pool's 150 branches from 4 games.
7. **Evidence separation**: development pools for search and parameters, held-out pools for screening, fresh confirmatory pools frozen in a protocol
   file before they are played; contexts may be reported, but a context-specific claim needs contexts fixed from development data, as H1b did.
8. **Secondary reference**: no harm in return (lower bound ≥ a small negative tolerance) and the same safety limits.

## 7. What comes after Stage 1

Order of the smallest experiments: (1) Stage 1 with route_planner (does multi-step hybrid PPO exploit a capability with known counterfactual value?);
(2) the first campaign slice, then the rest of the campaign; (3) Stage 1 again with screened LLM capabilities, against the same standard PPO and
control arms; (4) reward profiles (safe_speedrun, survival) as a separate factor; (5) skill-aware / outcome-aware variants and capability
combinations. Human-reference positive controls are reported separately from LLM discoveries throughout.

## 8. Limitations

* Multi-step replays store every primitive step; continuation steps repeat the decision's telemetry (`telemetry.option_step`, `option_end`). The
  live training view samples decisions, not every primitive step.
* VecNormalize's running return estimate is updated per decision with the undiscounted option reward; only the scale estimate is affected.
* Rollouts hold 256 decisions per environment; with long options a multi-step run makes fewer gradient updates per environment step than standard PPO.
  This is inherent to the SMDP formulation and is reported, not corrected.
* Seed-1 results are a single seed with no confidence intervals. Measured wall time for seed 1: about 2.4 hours (training plus all evaluations).
