# Reward profiles

The training reward is `RewardObjective` in `skillforge/envs.py`: per primitive environment step, the sum over the terms of weight × term (five core terms,
plus the optional terms below when set). The game itself (score, lives,
observations, every evaluation metric) never changes. Profiles are `[reward.presets.<name>]` tables in `configs/default.toml`; a run saves the chosen
objective and its resolved weights, and the training hash covers exactly those, so adding a preset changes no existing run's hash (checked: the recorded
speedrun, balanced and lifeloss-250 runs recompute to their recorded hashes).

## Core terms (recorded by every run)

| term | per step | notes |
|---|---|---|
| `score` | game points gained | dots 10, power pellets 50, frightened ghosts 200/400/800/1600 per pellet chain, fruit 100 to 5000 |
| `pellet` | dots and power pellets eaten | `dots_eaten` restarts each level; a level clear adds the level's 244 |
| `level_clear` | levels completed | |
| `step` | 1 | a time cost when negative |
| `life_loss` | lives lost | a penalty when negative |

Game over ends the episode, so every profile values survival implicitly through the reward that is no longer collected.

## Optional terms (reward-terms-v2, `skillforge/rewards.py`)

Weight 0 in every preset. A resolved config records an optional term only when its weight is non-zero, so every earlier config, its training hash and
its reward are unchanged (checked: all 15 preset/mask/override combinations and the 34 recorded runs of the research workspace recompute to their
hashes). A term with weight 0 is not computed at all.

| term | per step | overlaps with |
|---|---|---|
| `ghost` | frightened ghosts eaten (count) | `score` already pays 200 to 1600 points each |
| `fruit` | bonus fruits eaten (count) | `score` already pays the fruit's points |
| `power_pellet` | power pellets eaten (count) | `pellet` already counts each one: this is an extra bonus |
| `pellet_progress` | γ·Φ(s′) − Φ(s), Φ(s) = −(maze-path distance from Pac-Man to the nearest dot or power pellet), Φ = 0 after game over | none: potential-based shaping telescopes over an episode, so it adds no net reward for eating and keeps the optimal policy (Ng, Harada & Russell 1999). γ is the run's `ppo.gamma` |

Overlaps are allowed (a profile may want ghosts rewarded twice); the Lab notes them next to the fields. The events come from what the unchanged native
core already reports: power-pellet tiles (on a level clear every remaining one was eaten), the native ghost-chain counter (`PacmanEnv.timers()[6]`,
reset by each power pellet) and the score left after dots, power pellets and ghosts (fruit points are the only other source). Checked over 12,000
controller steps: 42 ghosts and 25 fruits (100 and 300 points), remainder exactly 0 on every other step. Distances use one all-pairs matrix per maze
layout, cached per process. Measured cost on one environment without PPO: 19,000 steps/s with the core terms, 15,600 with the event terms and
12,200 with `pellet_progress` as well, all far above the 400 to 1,600 steps/s training runs reach.

All four PPO variants receive this reward per primitive step: `HybridActions` wraps `RewardObjective`, so an option sums exactly the primitive
rewards a standard policy would get for the same actions, and option PPO discounts them per primitive step. Evaluation and the capability reward
comparison (`skillforge/discovery/reference.py`) play the reference run's own environment, so they use that run's terms; the frozen protocols'
references record none, so they are unchanged.

Set a weight with `--set reward.presets.<objective>.<term>=<value>` or in the Lab: Training > Reward > Advanced reward configuration (saved with Save
configuration). `meta.json` records `reward_configuration`: the preset, the effective weights, the customised terms, the optional terms and their
definitions.

## Gameplay-shaping terms (reward-terms-v3, `rewards.Shaping`)

Nine more optional terms, recorded and computed only when non-zero (every earlier configuration, hash and reward is unchanged; `meta.json` records
`terms_version = reward-terms-v3` when one is active). Each is bounded per primitive step and identical in Standard, skill-aware and both Hybrid
variants (options sum their primitive steps), in snapshots (`RewardObjective.snapshot_state` carries the shaping state) and in reward-aligned
discovery (`evaluation.ppo_relative.evaluation_reward` accepts them).

| term | kind | value per step | intended weight |
|---|---|---|---|
| `stagnation` | event | 1 once no pellet has been eaten for 50 steps | negative |
| `reversal` | event | 1 when Pac-Man turns back with no dangerous ghost within 6 maze tiles | negative |
| `repetition` | event | 1 when Pac-Man enters one of his last 16 tiles without eating | negative |
| `region_clear` | event | maze regions (4 x 4 blocks) emptied this step, 0..16 | positive |
| `pill_timing` | event | frightened ghosts within 10 tiles when a power pellet is eaten, 0..4 | positive |
| `danger_margin` | potential | Phi = -(8 - distance of the nearest dangerous ghost)/8, clipped at 0 | positive |
| `escape_routes` | potential | Phi = share of tiles within 6 steps Pac-Man reaches before every dangerous ghost, minus 1 | positive |
| `isolation` | potential | Phi = -(pellets with no neighbouring pellet, at most 20)/20 | positive |
| `exploration` | potential | Phi = -(distance to the region with most pellets left, at most 40)/40 | positive |

Potential terms pay gamma x Phi(s') - Phi(s) with Phi = 0 after the game ends, so they telescope and cannot change which policy is optimal; they
only make the signal visible earlier. No term pays for standing still, waiting near ghosts or chasing ghosts (`tests/test_reward_shaping.py`).

Reward profiles are the `[reward.presets.*]` tables of `configs/default.toml`: `profile_speedrun`, `profile_survival`, `profile_progress`,
`profile_strategic` and `profile_combined` (experimental, untested) appear in `--objective` and in the Lab's Objective list. Add or edit a table
there, or save a Lab configuration, to make a new profile; no code change is needed.

## Profiles

| profile | score | pellet | level_clear | step | life_loss | status |
|---|---|---|---|---|---|---|
| `score` | 1 | 0 | 0 | 0 | 0 | original (used for all early results) |
| `speedrun` | 0 | 10 | 1000 | -0.5 | 0 | original; the Stage 0 and Stage 1 reward |
| `balanced` | 1 | 0 | 500 | -0.1 | 0 | original |
| `safe_speedrun` | 0 | 10 | 1000 | -0.5 | -250 | **candidate, untested** |
| `survival` | 0 | 10 | 500 | -0.1 | -1000 | **candidate, untested** |

Scales: a level-1 clear is worth 2440 (pellets) + 1000 under speedrun; a typical level-1 game of the trained speedrun policy lasts 700 to 950 steps
(-350 to -475 of step cost). Under speedrun a lost life costs nothing directly: it costs the steps of the reset and, at the third, every reward not yet
collected. So the speedrun return can rise while deaths rise, as it did for route_planner in Stage 0 (docs/research/STAGE1_AND_CAMPAIGN.md). In principle the
step cost can even make an early game over cheaper than a long search for the last few pellets; this has not been measured.

* **safe_speedrun** keeps speedrun's incentives and prices a life at 25 pellets (250). The same weights were used under the name `speedrun` by
  `runs/speedrun_1M_maskstationary_lifeloss250_seed1` (one seed: sto_fixed pellets 0.85 vs 0.89, det_noop30 0.90 vs 0.95, still 3 deaths and no level
  clear at 1M steps). That single run neither supports nor rules out the penalty; a sweep over -100, -250 and -500 is the experiment.
* **survival** rewards only progress (pellets 10, levels 500), so standing still earns nothing and costs 0.1 per step; a life costs 100 pellets.
  The trade-off: a large penalty can make PPO avoid regions with pellets near ghosts, lowering completion; compare with -250 and -500.
* **score** already rewards frightened-ghost consumption strongly (one full chain = 3000 points = 300 dots) and power pellets (50), so a separate
  "strategic score" profile would duplicate it. It has no life or time term: a life costs only the score not yet earned.

None of these is assumed optimal. Reward profiles are a separate experimental variable: the Stage 1 architecture comparison uses `speedrun` only.
Select a profile with `--objective safe_speedrun` (or the Lab's objective list, which reads `configs/default.toml`).
