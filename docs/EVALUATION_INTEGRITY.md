# Evaluation integrity: findings, corrections and protocol 3

An independent repository review raised four issues with the PPO-relative counterfactual evaluation. Each was investigated against the code and the stored development pools; nothing here used a confirmatory pool (the confirmatory seeds contributed only the sequence of no-op counts their seeds would draw, which is a function of the seed and reveals no outcome). Frozen protocols and every historical result are unchanged: all fixes are **options that default to the old behaviour**, are left out of the protocol hash while at their default (the frozen speedrun v2 hash `b34037ac5e9680fa` still verifies), and any non-default value makes the protocol version **3** with its own hash.

| issue | verdict | action |
|---|---|---|
| 1 trajectory independence | confirmed, large | option `start_random_steps` (protocol 3); audit tool; replication claims of the feasibility study corrected |
| 2 applicability outside the declared situation | confirmed | always-on availability diagnostic; optional outside-situation branches and requirement (protocol 3) |
| 3 pellet accounting at level transitions | confirmed, small | option `pellet_accounting = "reward_wrapper"` (protocol 3); regression tests |
| 4 protocol integrity | preserved | versioning rule below |

## 1. Trajectory independence

**Mechanism.** The reference policies play deterministic argmax actions, and the only variation between games is the number of initial no-op steps, drawn from `0..noop_max` (31 values in the frozen protocol). At most 31 distinct games exist whatever the seed. `ReferenceRunner.collect_points` keeps a state once (state key), so a repeated game adds nothing, but a different seed still replays the same openings.

**Measurement** (`diagnostics.pool_independence`, a research script kept only in Git history, see [research/README.md](research/README.md); primary reference, development pools of 1,500 points):

| | frozen protocol 2 | with `start_random_steps = 20` |
|---|---|---|
| games contributing points per pool | 25, 25, 26 | 27, 33, 30 |
| identical observations between pools 9021 / 9031 / 9032 | 81%, 85%, 81% | 2%, 5%, 6% |
| shared game prefixes | 62, 68, 66 | 0, 0, 0 |

Confirmatory seeds 9341 and 9342 draw no-op counts with 20 distinct values in their first 30 draws, 20 to 22 of which also occur in the development pools' first 60 draws. The confirmatory pool excludes states already in the development pool, so it samples **other time points of the same openings**, not new games.

**Consequences.**
- Effective sample size: the 150 branch states of a pool come from about 21 to 25 games, and those games are a large share of the 31 that can exist. The game-clustered bootstrap treats them as independent clusters; within a pool that is right, but across pools they are not independent.
- Pool independence: development pools of different seeds share 81 to 85% of their observations, and a confirmatory pool shares games with the development pool. "Fresh seed" therefore does not mean "new games". Replication across such pools tests the sampling of time points, not generalisation to new trajectories.
- **Correction to docs/research/FEASIBILITY_RESULTS.md.** The statement that the restrained flee passes on three development pools overstated robustness: pools 9021, 9031 and 9032 overlap by about 83%. Re-evaluated under seed-dependent starts (protocol 3 options, pools 9021 and 9031 with about 5% overlap), the same policy gives net benefit +0.05 (lower bound -0.05) and +0.25 (+0.13) at commit 20: it fails `net_benefit` on one pool and, on the other, fails only `no_harm_score_ppo` (net +0.08, secondary reference). Radius 4 passes one of the two. Controls keep their sign (random legal -0.52 and -0.41; keep going -0.13 and -0.04). So the evaluator still separates harmful from neutral policies, but "a feasible policy passes the development protocol" is **not established** under independent pools: the effect (about +0.05 to +0.25) is near the threshold and pool-dependent.

**Fix.** `evaluation.ppo_relative.start_random_steps = k` (default 0): after the no-op prefix a game takes a seeded number (0..k) of random legal primitive actions. The actions are recorded in the replay prefix, so branch replay is unchanged. With the option off no random number is drawn, so protocol 1 and 2 pools are reproduced exactly (tested). A frozen protocol 3 needs fresh development and confirmatory seeds because its pools are different.

## 2. Applicability outside the declared situation

Branches start only in the objective's declared situation, but a hybrid policy can select a skill wherever it returns an action. The report now always carries, per reference, `summary["outside"]`: states outside the situation, how many the skill is usable in, how many of those differ from the policy. With `outside_branches = N` up to N such states (evenly spaced over the pool) are branched like the gate states; with `outside_min_net_benefit_lb = x` the requirement `no_harm_outside_situation` (lower bound of the outside net benefit at least x; vacuously met when the skill never differs outside) is added. The threshold is a deliberate choice of the protocol-3 freezer; no default value is imposed.

Measured (`diagnostics.deployment_check`, a research script kept only in Git history; development pool 9021, primary reference, 40 outside branches):

| skill | usable outside | differs from the policy | net inside | net outside |
|---|---|---|---|---|
| greedy flee, any distance (diagnostic) | 65% | 52% | +0.03 | **-0.30** (lower bound -0.45) |
| greedy flee within 3 steps (diagnostic) | 0% | 0% | +0.26 | none: never applies |
| random legal (control) | 100% | 79% | -0.54 | -0.55 |

A skill that looks neutral inside its situation can be harmful where a policy could select it, and a restrained skill has no unintended applicability. The frozen protocol cannot see this; the always-on diagnostic and the optional requirement can.

## 3. Pellet accounting across level transitions

The PPO reward wrapper counts pellets as `dots_eaten` delta plus 244 per level gained (`RewardObjective`). The counterfactual outcome counted the decrease of pellet tiles per step, never negative. Measured on a controller game across a level clear: the engine eats the last pellet and refills the maze **in the same environment step**, so the tile count rises from 1 to 244 and the decrease is clipped to 0: the legacy count gives 243 for the first level (and 486 against the wrapper's 488 over two), the wrapper count gives 244 per level and equals the reward the wrapper pays. The error is one pellet per level clear, in both branches symmetrically unless exactly one of them clears the level, and a 240-step horizon rarely contains a clear (the speedrun PPO clears the first level in 5 of 40 games). It is small but real, and it undercounts exactly the branch that finishes a level.

Fix: `selective.PelletCounter(mode, raw, info)`, used by `ReferenceRunner.play` (`pellet_accounting = "legacy"` default, `"reward_wrapper"` for protocol 3). Regression tests: `tests/test_integrity.py` (level clear: wrapper 244 equals the paid reward, legacy 243; agreement while no level is cleared). The specialist protocol's `BranchRunner` keeps the legacy count (it does not use pellets as its outcome); power-pellet and ghost counts are unchanged.

## 4. Protocol integrity and the versioning rule

- A correctness fix that changes evaluation semantics is an option with the old behaviour as default, versioned as protocol 3, and frozen with `python -m skillforge.discovery protocol --out runs/protocol_ppo_speedrun_v3.json` before any run uses it. Protocol-3 results are never mixed with protocol-2 results (separate results root, separate protocol hash).
- Acceptance thresholds are unchanged by every option here. The additive outside-situation requirement exists only when a threshold is chosen explicitly.
- Development optimisation, candidate selection and confirmation stay separated: the parameter optimiser and the shortlist use development evidence only (`SkillEvaluator.development_fitness`, `screen_cheap`); `evaluate` touches confirmatory pools once per frozen source, and the ledger records each use.

## What this changes for the research claims

1. Treat results from the frozen protocol 2 as evidence about these 31 openings. Seed freshness is real but weaker than it sounds.
2. The feasibility finding that a restrained flee passes the development gate is withdrawn as a general statement; it holds on overlapping pools only. The corrected statement: the evaluator separates harmful from neutral interventions, and effects of about +0.05 to +0.25 near the thresholds are not reliably accepted.
3. The optimiser's evidence (two of five LLM programs passing after a radius sweep) came from the same overlapping pools and must be re-measured under protocol 3 before it counts. The matrix in docs/SEARCH.md has an `--integrity` mode for this.
