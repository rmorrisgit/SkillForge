# SkillForge

## Project Overview

A headless Pac-Man reinforcement-learning environment for [Gymnasium](https://gymnasium.farama.org/),
built on [floooh/pacman.c](https://github.com/floooh/pacman.c). The same C core is compiled to a native
library (used from Python via ctypes) and to WebAssembly (used by the browser demo); both produce identical
game states.

## Requirements

- Python 3.11 or newer (tested with 3.13; the training code reads TOML with the standard-library `tomllib`)
- Git
- Node 22+ and Microsoft Edge or Google Chrome, only for the optional developer validation

The C compiler (Zig) and PPO dependencies (Stable-Baselines3, CPU PyTorch, about 130 MB) are installed
automatically; no system compiler is needed. Ollama is not needed for PPO training.

Tested on Windows. Linux and macOS are expected to work for setup and the Python environment but are unverified.
The commands below are for Windows (PowerShell or Command Prompt), run from the repository root; on Linux and
macOS use `.venv/bin/python` instead of `.\.venv\Scripts\python`.

## Quick Start

Required setup:

```
git clone https://github.com/rmorrisgit/SkillForge.git
cd SkillForge
python bootstrap.py
.\.venv\Scripts\python -m skillforge.check config env replay     # optional: confirm the install (about 1 minute)
```

Model files (checkpoints) are not in the repository; `runs\` is created locally by training. Results, configs and
replays are in git, so the checks and replay verification work on a fresh clone. To use a reference model, get
its files from a teammate and compare them with `results\models.json` (`python -m skillforge.archive models verify`).

`bootstrap.py` creates `.venv`, installs `requirements.txt`, installs the pinned Zig compiler into `bench\.zig`,
and builds the native (`pacman_gym\pacman_core.dll`) and WASM (`pacman_gym\web\pacman_core.wasm`) cores.
Re-running it skips completed steps; `python bootstrap.py --rebuild` forces both builds.
No venv activation is needed: the commands below call `.\.venv\Scripts\python` directly.

## Browser Demo

```
.\.venv\Scripts\python -m http.server 8001 --bind 127.0.0.1 --directory pacman_gym\web
```

Open http://127.0.0.1:8001/ to watch the pathfinding baseline play on the WASM core.

The **Replays** tab plays the recorded PPO episodes in `results\replays\` on the same engine and renderer: replay
selector, play/pause, restart, speed (0.25x to 20x), timeline, score, lives, level, remaining pellets and the policy's
recorded action probabilities and value estimate. The replays live outside `pacman_gym\web\`, so for the selector
serve the repository root instead and open http://127.0.0.1:8001/pacman_gym/web/?mode=replay:

```
.\.venv\Scripts\python -m http.server 8001 --bind 127.0.0.1
```

(With the first command, the Replays tab can still open a replay file from disk.) Each recording is verified in WASM
when it is loaded, and when playback reaches the end the page compares the engine state with the recorded outcome
and final state digest. No model runs in the browser.

## Python API Example

This shows how a Python agent interacts with the Gymnasium environment (reset, observe, act). For training,
see [PPO Training](#ppo-training).

```python
import gymnasium as gym
import pacman_gym  # registers PacmanC-v0

env = gym.make("PacmanC-v0")
obs, info = env.reset()
obs, reward, terminated, truncated, info = env.step(env.unwrapped.baseline_action())
```

Run it from the repository root with `.\.venv\Scripts\python`. Actions: 0 no-op, 1 up, 2 down, 3 left, 4 right.
See `pacman_gym\env.py` for the observation layout.

## PPO Training

Experiments are defined by one config per comparison, e.g. `configs\comparison_v1.toml`. Everything outside
`[arms.*]` (environment, PPO settings, normalization, budget, seeds, evaluation) is shared by every arm, so arms
can only differ in their action space. `env.noop_max = 0` gives deterministic starts; a value above 0 adds
seeded random no-op starts.

Train one arm and seed (seeds must be listed in `train.seeds`):

```
.\.venv\Scripts\python -m skillforge.train --config configs\comparison_v1.toml --arm standard --seed 1
```

Add `--timesteps 100000` for a short smoke test; the run directory then gets a `_t100000` suffix. Each run
writes `runs\<name>\<arm>\seed<N>\`: the resolved config (PPO defaults filled in), metadata (commit, versions,
hashes), `model.zip` with its `vecnormalize.pkl`, checkpoints of both, training logs, `evals\<step>.json` and
`eval_history.csv`. Existing run directories and results are never overwritten.

The evaluation protocol is the config's `[[eval.suites]]` list. Each suite fixes the start (`noop_max`),
deterministic or sampled actions, and the episode count; normalization statistics are frozen and scores are raw
game points. Evaluation runs every `eval.freq` steps during training, under its own seeded RNG state, so it does
not change training and matches a later evaluation of the same checkpoint. Evaluate a run or a reference policy:

```
.\.venv\Scripts\python -m skillforge.evaluate --run runs\comparison_v1\standard\seed1
.\.venv\Scripts\python -m skillforge.evaluate --run runs\comparison_v1\standard\seed1 --checkpoint 100000
.\.venv\Scripts\python -m skillforge.evaluate --run runs\comparison_v1\standard\seed1 --all-checkpoints
.\.venv\Scripts\python -m skillforge.evaluate --config configs\comparison_v1.toml --policy random
.\.venv\Scripts\python -m skillforge.evaluate --config configs\comparison_v1.toml --policy pathfinding
```

Run results go to `<run>\evals_posthoc\`; `--protocol <config.toml>` evaluates an older run with a newer
protocol. Reference results go to `runs\references\<eval_hash>\`. Reported per suite: score (mean, median,
max), levels cleared, first-level completion rate (fraction of episodes clearing at least one level), fraction
of the first level's 244 pellets eaten, pellets per level, first-level clear time in game ticks, deaths and
episode length. `train_summary.json` adds throughput, the first timestep at which any evaluation episode of a
suite cleared a level, and the first timestep of reliable completion (completion rate of at least 0.8 over at
least 10 episodes, see `skillforge\metrics.py`).

Hashes in `meta.json` and every result: `shared_config_hash` (everything except the arm, seed and override
metadata, so all arms and seeds of a fair comparison match; overridden values such as the budget still count),
`training_hash` (only training settings) and `eval_hash` (the evaluation protocol).

The shared baseline for comparing standard and hybrid PPO is `configs\comparison_v2.toml`: `features_v2`
observations, the H4 PPO settings, gamma 0.99, no life-loss penalty, 3M steps, seeds 1 to 3. It is provisional (H4
was chosen before feature engineering). All three observation representations (`raw_v1`, `features_v1`,
`features_v2`) remain supported, and `comparison_v1.toml` is kept as the original baseline.

One-factor PPO baseline experiments live in `configs\experiments\`, indexed with their questions, results and
decisions in `configs\experiments\README.md`; each differs from its base config only in its factor, which
`skillforge.check` verifies. `runs\` is not committed (checkpoints are large); lightweight results are archived in
`results\`.

`env.policy_obs` selects what the PPO network sees (default `"raw_v1"`, the environment's structured dict).
`"features_v1"` (`skillforge\observations.py`) gives fixed-scale features: binary pellet and power-pill grids
(31x28, maze layout preserved), Pac-Man's tile and within-tile offset, ghost positions relative to Pac-Man,
one-hot directions and ghost states, and lives, level, pellet progress and fruit availability. The cumulative
score is not a policy input. It needs `normalize.obs_keys = []`. The raw observation is unchanged and stays
available: future skills sit below the feature wrapper, and `skillforge.envs.raw_observation(env)` returns the
latest raw observation of a feature-wrapped env. `"features_v2"` adds to `features_v1` an 11x11-tile window
centred on Pac-Man (walls, pellets, power pills, dangerous and frightened ghosts; wrapping through the tunnel).
`features_v2` is the preferred PPO observation (reproducible improvement over `features_v1` across three seeds);
the PPO hyperparameters used with it (H4: `ent_coef = 0.05`) are still provisional.

Reward shaping is off by default: the reward is the game's score delta. `env.life_penalty = N` (optional) subtracts
N from the training reward for each life lost, including the last one. Scores, pellet counts and all evaluation
metrics come from the game itself and are unaffected; the shaped return only appears in training logs
(`rollout/ep_rew_mean`, Monitor files).

Check the training infrastructure after changing anything in `skillforge\` (a few minutes; the tiny PPO runs are
last):

```
.\.venv\Scripts\python -m skillforge.check                  # all areas
.\.venv\Scripts\python -m skillforge.check env replay       # chosen areas (run in a fixed order)
```

Areas (`skillforge\checks\`): `config` (hashes, one-factor configs, comparison configs), `env` (factory, no-op
starts, metrics, evaluator reset information), `observations`, `shaping`, `replay`, `report` (grouping by
training configuration and budget; archive and local runs agree) and `training`.

### Tooling

```
.\.venv\Scripts\python -m skillforge.config show configs\comparison_v2.toml        # hashes
.\.venv\Scripts\python -m skillforge.config derive BASE.toml --set ppo.gamma=0.995 --name NAME --out NEW.toml
.\.venv\Scripts\python -m skillforge.batch configs\batches\comparison_v2_seeds.toml --dry-run
.\.venv\Scripts\python -m skillforge.report ppo_x_features_v2_3m ppo_s2_features_v2
.\.venv\Scripts\python -m skillforge.diagnose --run runs\ppo_s2_features_v2\standard\seed1 --checkpoint 800000
.\.venv\Scripts\python -m skillforge.archive results --dest NEW_DIR  # lightweight run outputs (see results\EXPERIMENTS.md)
.\.venv\Scripts\python -m skillforge.archive verify-results          # archive reproduces every evaluation in runs\
```

`results\runs\` stores every evaluation episode in compressed tables (`evals\episodes.csv.gz` with `index.json`);
`skillforge.archive.load_eval(run_dir, label)` rebuilds a full evaluation record from them. `skillforge.report
--runs-dir results\runs` works on the archive in a fresh clone.

`skillforge.batch` runs a plan file serially, takes a lock so only one batch runs, runs the checks first, skips
completed runs and appends to `runs\_logs\batch_<name>.txt`. It does not need polling.

### Results, models and replays

- `results\EXPERIMENTS.md`: findings of the standard-PPO experiments and the decisions taken.
- `results\runs\`, `results\reports\`: archived configs, metadata, evaluation outputs and reports (small).
- `results\models.json`: reference models with SHA-256 checksums, configuration and normalization settings.
  Model files stay out of git; `python -m skillforge.archive models verify` checks local copies.
- `results\replays\`: replay files (`docs\replay-format.md`). Verify them in Python and in the WASM engine:

```
.\.venv\Scripts\python -m skillforge.replay verify results\replays\*.json
node pacman_gym\web\replay.mjs results\replays\*.json
```

Architecture, milestones and the planned skill and LLM layers: `docs\architecture.md`.

## Developer Validation

Optional; not needed to use the environment. Run from the repository root and pick the tier that matches your change.

**Quick check** (about 5 seconds). Use during routine PPO development, when the environment itself is unchanged.
Runs Gymnasium's `check_env` plus determinism, random-agent and baseline-agent checks.

```
.\.venv\Scripts\python -m pacman_gym.check
```

**Core checks** (under a minute). Use after changing the C core, `pacman_headless.h`, `env.py` or the
observation layout. Adds the C game-logic validator. Needs no Node or browser.

```
.\.venv\Scripts\python pacman_gym\run_checks.py
```

**Full suite** (a few minutes, Windows only). Use before merging changes to the environment, the WASM build or
the browser demo. Adds the WASM build, native vs WASM parity, WASM baseline games and a headless browser test of
the demo. Needs Node; the browser test is skipped, not failed, if neither Edge nor Chrome is installed.

```
.\.venv\Scripts\python pacman_gym\run_web_checks.py
```

All three exit with code 0 only if every required check passed. The two runners also print a PASS/FAIL/SKIP
summary and write a full log to `pacman_gym\check_results.txt` or `pacman_gym\web_check_results.txt`.

Benchmarks live in `bench\` (`run.py`, `validate.py`; Windows only). `bench\results.txt` and
`bench\validate_results.txt` are the recorded reference results and are not overwritten.

## Vendored Code

`pacman.c/` is an unmodified copy of floooh/pacman.c (MIT licence, see `pacman.c/LICENSE`). Do not edit it.
