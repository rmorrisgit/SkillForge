# Training, evaluation and replays: command-line reference

Everything here can also be done from the Lab (see [lab-interface.md](lab-interface.md)); the Lab runs these same commands. Commands are for Windows PowerShell; on Linux and macOS use `.venv/bin/python` instead of `.\.venv\Scripts\python`.

## Train, evaluate, replay

```
.\.venv\Scripts\python -m skillforge.train                                  # score objective, 1M steps, seed 1 (several minutes on a CPU)
.\.venv\Scripts\python -m skillforge.train --objective speedrun --timesteps 3000000 --seed 2 --noop-max 30
.\.venv\Scripts\python -m skillforge.train --mask stationary                 # MaskablePPO, stationary-only mask
.\.venv\Scripts\python -m skillforge.train --live                            # also feed the Lab's Runs page
.\.venv\Scripts\python -m skillforge.train --experiment <name>               # start from a saved configuration (configs/experiments/<name>.json)
.\.venv\Scripts\python -m skillforge.evaluate runs\score_1M_seed1                       # final model
.\.venv\Scripts\python -m skillforge.evaluate runs\score_1M_seed1 --checkpoint 500000   # a checkpoint
.\.venv\Scripts\python -m skillforge.evaluate --reference pathfinding                   # or random
.\.venv\Scripts\python -m skillforge.replay record runs\score_1M_seed1 --suite sto_fixed --select max_pellets --title "Best episode"
.\.venv\Scripts\python -m skillforge.replay verify <replay>.json                         # any replay files
.\.venv\Scripts\python -m skillforge.heatmap runs\score_1M_seed1                        # gameplay heatmaps, final model
.\.venv\Scripts\python -m skillforge.heatmap runs\score_1M_seed1 --reference pathfinding --episodes 100
.\.venv\Scripts\python -m skillforge.run_replays runs\score_1M_seed1                    # 8 replays for the Runs page
```

Hybrid PPO is trained with the same command and a capability set; see [HYBRID_PILOT.md](HYBRID_PILOT.md) and [capability-workflow.md](capability-workflow.md). For the consolidated two-stage Hybrid BC → PPO pipeline (`python -m skillforge.hybrid_pipeline`), see [HYBRID_BC_PPO_PIPELINE.md](HYBRID_BC_PPO_PIPELINE.md).

Training writes `runs\<objective>_<budget>_seed<N>\` (git-ignored; `--name` chooses another name, existing runs are never overwritten):

| File | Contents |
|---|---|
| `config.json` | resolved settings, including the effective reward weights |
| `meta.json` | git commit, package versions, native library hash, seed, `training_hash`, `eval_hash` |
| `model.zip` | final model |
| `checkpoints\model_<N>_steps.zip` | every 500k steps (every 200k for runs queued from the Lab) |
| `progress.csv` | the Stable-Baselines3 training log |
| `monitor\` | training episodes |
| `evals.jsonl`, `eval_history.csv` | evaluations every 200k steps and of the final model |
| `train_summary.json` | wall time, steps/s with and without evaluation, the first timestep an evaluation cleared a level, training episodes that cleared a level and when, final evaluation |

Resuming training from a checkpoint is not supported; checkpoints can be evaluated and replayed.

`skillforge.run_replays` records replays of a run for the Runs page's Games tab. It plays the `sto_fixed` evaluation with the final model (`--suite`, `--checkpoint`) and keeps 8 games (`--games`) spread from the best to the worst by score (ranks 1, 5, 9, 13, 18, 22, 26 and 30 of 30; `--pick first` keeps the first 8 instead). Each file records the game's rank and is written to `runs\<name>\replays\` in the replay viewer's format. Existing files are never overwritten.

`--live` also writes `live.json` about 10 times a second (`--live-hz` changes the rate) for the Lab's Runs page: the current game of every training env with every move since the previous frame, the policy's action probabilities and value, and per-env episode counters. It reads what training already computed and does not change training: the same seed gives the same model with or without it. A frame that cannot be written (for example while the file is being read) is skipped.

`skillforge.heatmap` plays one evaluation suite of a run (`--suite`, default `sto_fixed`; `--episodes` for more games) exactly as evaluation does, with the final model, a `--checkpoint` or a `--reference` policy (pathfinding or random, on the run's own suite settings so it compares directly). It counts per maze tile: steps spent there, deaths, pellets still uneaten when the game ended, close calls (a dangerous ghost within 2 tiles), turn-backs and stationary steps. It writes `runs\<name>\heatmaps\<policy>__<suite>__<N>ep.json`, which the Lab's Runs page draws under the games.

## Configuration

`configs\default.toml` holds every setting. Common overrides have flags (`--objective`, `--timesteps`, `--seed`, `--noop-max`, `--mask`); any value can be overridden with `--set section.key=value` (repeatable), for example `--set ppo.ent_coef=0.02` or `--set reward.presets.speedrun.pellet=5`, or by passing another TOML file with `--config`.

**Reward objectives.** The training reward per step is a weighted sum of five terms. The game score, observations and all evaluation metrics come from the game itself and do not depend on the objective. `configs\default.toml` defines five profiles (`score`, `speedrun`, `balanced`, `safe_speedrun`, `survival`); all of them, with their status, are described in [REWARD_PROFILES.md](REWARD_PROFILES.md). The first three:

| Term | score | speedrun | balanced |
|---|---:|---:|---:|
| `score`: game points gained | 1 | 0 | 1 |
| `pellet`: pellets eaten (dots and power pellets) | 0 | 10 | 0 |
| `level_clear`: levels completed | 0 | 1000 | 500 |
| `step`: per agent step | 0 | -0.5 | -0.1 |
| `life_loss`: lives lost | 0 | 0 | 0 |

**Training starts.** `env.noop_max = 0` (default) starts every training episode from the same state; `--noop-max N` adds seeded random 0..N no-op steps after each reset.

**Action masking.** `mask.mode = "none"` (default) trains plain PPO with all five actions. `--mask stationary` trains sb3-contrib's MaskablePPO with a stationary-only mask (`skillforge\masking.py`):
- While Pac-Man moves, all five actions are allowed, so early turns, the tunnel and all game mechanics are unchanged.
- When he is stopped against a wall, only directions that move him are allowed.
- Frozen phases (deaths, level transitions) are skipped inside a step and never masked, and a mask is never empty.

Evaluation, checkpoint loading and replay recording use the run's own mask. The mask is recorded in `config.json`, `meta.json` (`action_mask`, `algorithm`), `training_hash` and every evaluation record. Masked run names end in `_maskstationary`. The mask is a pure function of the raw observation, so Hybrid PPO reuses it for its primitive actions.

**Comparing runs.** Runs with the same `training_hash` used identical training settings (only the seed may differ). Evaluation results are comparable only when their `eval_hash` (evaluation protocol) matches.

## Observations

The policy sees **features_v2** (`skillforge\features.py`):
- binary pellet and power-pellet grids;
- Pac-Man's tile and in-tile offset;
- ghost positions relative to Pac-Man, with direction and state;
- lives, level, pellet progress and fruit;
- an 11x11 egocentric window (walls, pellets, power pellets, dangerous and frightened ghosts).

All values are fixed-scale. The raw structured observation (`tiles`, `pacman`, `ghosts`, `stats`; see `pacman_gym\env.py`) stays available: `skillforge.envs.raw_observation(env)` returns it for a training env, and `features_v2(raw)` is a pure function. Skill-aware and hybrid variants can add capability observations; see [HYBRID_PILOT.md](HYBRID_PILOT.md).

## Evaluation

Three suites, each seeded and run under its own RNG state, so results are exactly reproducible:

| Suite | Start | Actions | Episodes |
|---|---|---|---|
| `det_fixed` | fixed | argmax | 1 |
| `sto_fixed` | fixed | sampled | 30 |
| `det_noop30` | 30 seeded random no-op starts | argmax | 30 |

Reported per suite:
- score (mean, median, std, min, max);
- levels cleared and first-level completion rate;
- fraction of the first level's 244 pellets eaten, and pellets per level;
- level-clear time in game ticks;
- deaths and episode length;
- stalls: `stationary_pct` (steps in which Pac-Man stood still against a wall), `longest_stop` (steps), `stalls` (runs of 5 or more such steps) and `stall_deaths` (lives lost right at the end of a stall).

## Browser demo and replays

```
.\.venv\Scripts\python -m pacman_gym.serve --port 8001
```

Use `pacman_gym.serve` rather than `python -m http.server`. The stock server takes MIME types from the operating system, and on a fresh Windows install `.mjs` and `.js` can be served as `text/plain`, which browsers reject for ES modules. `pacman_gym.serve` serves `pacman_gym/web` by default (`--bind` and `--directory` are optional) and fixes the types on every platform. The Lab serves the same viewer as its Replay page.

Open http://127.0.0.1:8001/ to watch the pathfinding baseline, or the **Replays** tab (http://127.0.0.1:8001/?mode=replay) for recorded episodes:
- a list of the recorded replays left of the game (run, checkpoint, policy type, suite, episode and seed; recordings of one run grouped), with a file opener; play/pause, restart, speed (0.25x to 20x) and a timeline;
- score, lives, level and remaining pellets;
- the policy's action probabilities and value estimate at each step, and for hybrid replays the selected capability and capability availability;
- the activity log (moves, key moments, capability selections), derived by replaying the recorded actions.

Each recording is verified in WASM when loaded, and at the end of playback the engine state is compared with the recorded outcome. No model runs in the browser.

Beneath the selector the page shows each replay's metadata, including the recorded model's training settings, which `replay record` reads from the run's `config.json`. Files without them are marked "not recorded". New recordings are indexed in `pacman_gym\web\replays\index.local.json` (git-ignored). Any replay file can also be opened with the file input; files that are not valid replays are rejected with a message. A fresh clone has no replays.
