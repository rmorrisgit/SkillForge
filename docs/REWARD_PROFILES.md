# Reward profiles

The training reward is `RewardObjective` in `skillforge/envs.py`: per agent step, the sum over five terms of weight × term. The game itself (score, lives,
observations, every evaluation metric) never changes. Profiles are `[reward.presets.<name>]` tables in `configs/default.toml`; a run saves the chosen
objective and its resolved weights, and the training hash covers exactly those, so adding a preset changes no existing run's hash (checked: the recorded
speedrun, balanced and lifeloss-250 runs recompute to their recorded hashes).

## Terms (the only ones that exist)

| term | per step | notes |
|---|---|---|
| `score` | game points gained | dots 10, power pellets 50, frightened ghosts 200/400/800/1600 per pellet chain, fruit 100 to 5000 |
| `pellet` | dots and power pellets eaten | `dots_eaten` restarts each level; a level clear adds the level's 244 |
| `level_clear` | levels completed | |
| `step` | 1 | a time cost when negative |
| `life_loss` | lives lost | a penalty when negative |

There is no separate ghost-eaten, power-pellet or fruit term: those reach the reward only through `score`. Game over ends the episode, so every
profile values survival implicitly through the reward that is no longer collected.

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
