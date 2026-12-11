# SkillForge

A headless Pac-Man reinforcement-learning environment for [Gymnasium](https://gymnasium.farama.org/), built on
[floooh/pacman.c](https://github.com/floooh/pacman.c), with PPO training, evaluation and browser replays. The same C
core is compiled to a native library (used from Python via ctypes) and to WebAssembly (used by the browser demo);
both produce identical game states.

## Requirements

- Python 3.11 or newer (tested with 3.13)
- Git
- Node 22+ and Microsoft Edge or Google Chrome, only for the WASM and browser checks

The C compiler (Zig), Stable-Baselines3 (with sb3-contrib for MaskablePPO) and CPU PyTorch (about 130 MB) are installed automatically; no system
compiler is needed. Tested on Windows. Linux and macOS are expected to work but are unverified; there, use
`.venv/bin/python` instead of `.\.venv\Scripts\python`.

## Setup

```
git clone https://github.com/rmorrisgit/SkillForge.git
cd SkillForge
python bootstrap.py
.\.venv\Scripts\python -m skillforge.check --quick        # optional: confirm the install (about 1 minute)
```

`bootstrap.py` creates `.venv`, installs `requirements.txt`, installs the pinned Zig compiler into `bench\.zig`, and
builds the native (`pacman_gym\pacman_core.dll`) and WASM (`pacman_gym\web\pacman_core.wasm`) cores, and downloads
Chart.js (pinned and hash-checked) into `pacman_gym\web\vendor` for the Lab's charts. Re-running it skips completed steps;
`python bootstrap.py --rebuild` forces both builds. No venv activation is needed. If the Chart.js download fails (offline),
setup still finishes and the Lab's charts say to re-run `python bootstrap.py`.

## Train, evaluate, replay

```
.\.venv\Scripts\python -m skillforge.train                                  # score objective, 1M steps, seed 1 (~8 min)
.\.venv\Scripts\python -m skillforge.train --objective speedrun --timesteps 3000000 --seed 2 --noop-max 30
.\.venv\Scripts\python -m skillforge.train --mask stationary                 # MaskablePPO, stationary-only mask
.\.venv\Scripts\python -m skillforge.train --live                            # also feed the Lab's Runs page
.\.venv\Scripts\python -m skillforge.evaluate runs\score_1M_seed1                       # final model
.\.venv\Scripts\python -m skillforge.evaluate runs\score_1M_seed1 --checkpoint 500000   # a checkpoint
.\.venv\Scripts\python -m skillforge.evaluate --reference pathfinding                   # or random
.\.venv\Scripts\python -m skillforge.replay record runs\score_1M_seed1 --suite sto_fixed --select max_pellets --title "Best episode"
.\.venv\Scripts\python -m skillforge.replay verify pacman_gym\web\replays\<file>.json     # any replay files
.\.venv\Scripts\python -m skillforge.heatmap runs\score_1M_seed1                        # gameplay heatmaps, final model
.\.venv\Scripts\python -m skillforge.heatmap runs\score_1M_seed1 --reference pathfinding --episodes 100
.\.venv\Scripts\python -m skillforge.run_replays runs\score_1M_seed1                    # 8 replays for the Runs page
```

Training writes `runs\<objective>_<budget>_seed<N>\` (git-ignored; `--name` chooses another name, existing runs are
never overwritten): `config.json` (resolved settings, including the effective reward weights), `meta.json` (git
commit, package versions, native library hash, seed, `training_hash`, `eval_hash`), `model.zip` (final model),
`checkpoints\model_<N>_steps.zip` (every 500k steps), `progress.csv` (SB3 log), `monitor\` (training episodes),
`evals.jsonl` and `eval_history.csv` (every 200k steps and the final model), and `train_summary.json` (wall time,
steps/s with and without evaluation, the first timestep an evaluation cleared a level, training episodes that cleared
a level and when, final evaluation). Resuming training from a checkpoint is not supported; checkpoints can be
evaluated and replayed.

`skillforge.run_replays` records replays of a run for the Runs page's Games tab: it plays the `sto_fixed` evaluation
with the final model (`--suite`, `--checkpoint`) and keeps 8 games (`--games`) spread from the best to the worst by
score (ranks 1, 5, 9, 13, 18, 22, 26 and 30 of 30; `--pick first` keeps the first 8 instead). Each file records the
game's rank and is written to `runs\<name>\replays\` in the replay viewer's format. Existing files are never
overwritten.

`--live` also writes `live.json` (about 10 times a second; `--live-hz` changes the rate) for the Lab's Runs page: the
current game of every training env with every move since the previous frame, the policy's action probabilities and
value, and per-env episode counters. It
reads what training already computed and does not change training: the same seed gives the same model with or
without it. A frame that cannot be written (for example while the file is being read) is skipped.

`skillforge.heatmap` plays one evaluation suite of a run (`--suite`, default `sto_fixed`; `--episodes` for more
games) exactly as evaluation does, with the final model, a `--checkpoint` or a `--reference` policy (pathfinding or
random, on the run's own suite settings so it compares directly), and counts per maze tile: steps spent there,
deaths, pellets still uneaten when the game ended, close calls (a dangerous ghost within 2 tiles), turn-backs and
stationary steps. It writes `runs\<name>\heatmaps\<policy>__<suite>__<N>ep.json`, which the Lab's Runs page draws under the games.

## Configuration

`configs\default.toml` holds every setting, with the best tested PPO settings. Common overrides have flags
(`--objective`, `--timesteps`, `--seed`, `--noop-max`, `--mask`); any value can be overridden with
`--set section.key=value` (repeatable), e.g. `--set ppo.ent_coef=0.02` or `--set reward.presets.speedrun.pellet=5`,
or by passing another TOML file with `--config`.

**Reward objectives.** The training reward per step is a weighted sum of five terms. The game score, observations and
all evaluation metrics come from the game itself and do not depend on the objective.

| Term | score | speedrun | balanced |
|---|---:|---:|---:|
| `score`: game points gained | 1 | 0 | 1 |
| `pellet`: pellets eaten (dots and power pellets) | 0 | 10 | 0 |
| `level_clear`: levels completed | 0 | 1000 | 500 |
| `step`: per agent step | 0 | -0.5 | -0.1 |
| `life_loss`: lives lost | 0 | 0 | 0 |

`score` was used for all previous results. **speedrun and balanced are untested starting points.**

**Training starts.** `env.noop_max = 0` (default) starts every training episode from the same state; `--noop-max N`
adds seeded random 0..N no-op steps after each reset.

**Action masking.** `mask.mode = "none"` (default) trains plain PPO with all five actions. `--mask stationary` trains
sb3-contrib's MaskablePPO with a stationary-only mask (`skillforge\masking.py`): all five actions while Pac-Man moves
(so early turns, the tunnel and all game mechanics are unchanged); when he is stopped against a wall, only
directions that move him. Frozen phases (deaths, level transitions) are skipped inside a step and never masked, and a
mask is never empty. Evaluation, checkpoint loading and replay recording use the run's own mask; the mask is recorded
in `config.json`, `meta.json` (`action_mask`, `algorithm`), `training_hash` and every evaluation record. Masked run
names end in `_maskstationary`. The mask is a pure function of the raw observation, so a hybrid policy can reuse it
for its primitive actions.

**Comparing runs.** Runs with the same `training_hash` used identical training settings (only the seed may differ);
unmasked runs keep the hashes they had before masking existed. Evaluation results are comparable only when their
`eval_hash` (evaluation protocol) matches.

## Observations

The policy sees **features_v2** (`skillforge\features.py`): binary pellet and power-pellet grids, Pac-Man's tile and
in-tile offset, ghost positions relative to Pac-Man with direction and state, lives, level, pellet progress and fruit,
plus an 11x11 egocentric window (walls, pellets, power pellets, dangerous and frightened ghosts). All values are
fixed-scale. The raw structured observation (`tiles`, `pacman`, `ghosts`, `stats`; see `pacman_gym\env.py`) stays
available: `skillforge.envs.raw_observation(env)` returns it for a training env, and `features_v2(raw)` is a pure
function.

## Evaluation

Three suites, each seeded and run under its own RNG state so results are exactly reproducible:
`det_fixed` (fixed start, argmax actions, 1 episode), `sto_fixed` (fixed start, sampled actions, 30 episodes) and
`det_noop30` (30 seeded random no-op starts, argmax actions). Reported per suite: score (mean, median, std, min, max),
levels cleared, first-level completion rate, fraction of the first level's 244 pellets eaten, pellets per level,
level-clear time in game ticks, deaths, episode length, and stalls: `stationary_pct` (steps in which Pac-Man stood
still against a wall), `longest_stop` (steps), `stalls` (runs of 5 or more such steps) and `stall_deaths` (lives
lost right at the end of a stall).

## Browser demo and replays

```
.\.venv\Scripts\python -m pacman_gym.serve --port 8001
```

Use `pacman_gym.serve` rather than `python -m http.server`: the stock server takes MIME types from the operating system,
and on a fresh Windows install `.mjs`/`.js` can be served as `text/plain`, which browsers reject for ES modules
(`replay.mjs`). `pacman_gym.serve` serves `pacman_gym/web` by default (`--bind`, `--directory` are optional) and fixes
the types on every platform. The browser checks in `pacman_gym.run_web_checks` use it and fail if a module is not
served as JavaScript.

Open http://127.0.0.1:8001/ to watch the pathfinding baseline, or the **Replays** tab
(http://127.0.0.1:8001/?mode=replay) for recorded PPO episodes: replay selector, play/pause, restart, speed (0.25x to
20x), timeline, score, lives, level, remaining pellets, and the policy's action probabilities and value estimate at
each step. Each recording is verified in WASM when loaded, and at the end of playback the engine state is compared with
the recorded outcome. No model runs in the browser. Five replays from the stationary-masked 1M-step runs are bundled:
the score objective's highest-scoring episode, and level clears by speedrun (seeds 2 and 3), speedrun with
`ppo.ent_coef=0.01` (seed 1, deterministic fixed start) and balanced (seed 1); titles
give the objective, seed and checkpoint. Beneath the selector the page shows each replay's full metadata,
including the recorded model's training settings (objective, `ent_coef`, `gamma`, learning rate, life-loss penalty,
action mask, seed, checkpoint), which `replay record` reads from the run's `config.json`; older files without them
are marked "not recorded". `replay record` adds new replays to `pacman_gym\web\replays\index.json`
(and the selector), and any replay file can be opened with the file
input; files that are not valid replays are rejected with a message. The earlier research replays are archived in
`runs\_archive\research_replays\` (local), in commit `3784b31` and on the `research-baseline` branch.

## SkillForge Lab (training launcher, run comparison and experiment library)

```
.\.venv\Scripts\python -m lab.server
```

Open http://127.0.0.1:8002/ (localhost only; the browser demo keeps port 8001): the home page is the replay viewer, and its **Workspace** button (or http://127.0.0.1:8002/experiments.html) opens the Lab. The Lab is a front end for the commands
above: it runs `skillforge.train` and `skillforge.replay record` as subprocesses and reads the files they write, so a
run started from the Lab is identical to one started from the command line. No extra packages are needed.

- **Lab** (`/experiments.html`): pick an objective, adjust the five reward weights (pre-filled from the preset in
  `configs\default.toml`), timesteps, seed, run name and optional advanced settings. Settings are checked with
  `skillforge.config.load_config` as you type, and the page shows the exact command, which you can copy. **Add to
  queue** runs queued runs one at a time (reorder, remove, pause, stop) with live progress: timesteps, steps/s, ETA,
  the latest evaluation and the training output. **Record a replay** records an episode of a finished run or a
  checkpoint and links to the Lab's **Replay** page (`/replay.html`), which is the replay viewer below inside the Lab. The standalone viewer page is the site's home page, `/` (also what `pacman_gym.serve` serves); its **Workspace** button opens the Lab's Experiments page, `/experiments.html`, and the Lab's logo leads back. Both pages run the same module, `pacman_gym\web\viewer.mjs`. **Automatically save replay after training** (ticked by default) records one
  replay of each successfully trained run's final model on the replay queue (a level-completing episode if there is one, else the most
  pellets), lists it in the Library and puts a **Watch replay** link on the finished queue entry; a recording failure never marks the
  training as failed. The collapsible **Example experiments** panel above the queue lists the five bundled examples
  (the same catalogue as the **Library**, below), each with **Load settings** (a checkpoint example offers the original
  budget or the checkpoint's), **Watch replay** (the Replay page) and **View details** (its Library entry). **Load settings into
  the Lab** fills the whole form (reward weights, budget, seed and every advanced setting, including action masking,
  reward normalization, GAE lambda, frame skip and evaluation settings) from the example's stored configuration,
  suggests a unique run name and shows the hash of the result. It never queues or starts anything, and it trains a new
  model from scratch.
- **Compare** (`/compare.html`): select experiments (local runs in `runs\`, bundled examples and imported packages) to
  plot completion rate and first-level pellet fraction (plus score, deaths and levels cleared) for any evaluation
  suite, see final results from `train_summary.json` and a table of the settings that differ. Results are only shown
  together when their `eval_hash` matches; otherwise the page shows one evaluation protocol at a time and says which
  experiments it left out. Replay-only entries show their settings and their individual replays, never invented curves.
- **Library** (`/library.html`): browse, search and filter bundled examples, local runs and imported experiments;
  see configuration (with where it came from and whether its hashes verify), training and evaluation, replays and
  provenance; and export, import, download configurations or retrain. Replays recorded from now on embed their run's
  configuration, provenance, hashes, requested and trained budgets and checkpoint identity, validated when recorded.
  The five bundled examples include the original runs' evaluation history and checkpoint results (146 KB in total), so their learning
  curves and comparisons work on a fresh clone without model weights. See `docs\experiment-library.md`.
- **Runs** (`/runs.html`; it was called Live, and the old `/live.html` and `/heatmaps.html` addresses redirect here): pick a run (or tick **Follow the running job**); two tabs.
  At the top, **Jobs** lists every queued and running Lab job (training, discovery runs and tools, replays, evaluations,
  and the heatmaps and game replays queued after training) with its progress, cancel and reorder buttons, and the
  pause switches of the training and discovery queues.
  - **Games & heatmap** plays 8 games of the run's model, recorded after training finishes: 8 of its 30
    `sto_fixed` evaluation games spread from the best to the worst by score, labelled by rank ("Best of 30",
    "#5 of 30", …, "Worst of 30"), so you see the whole range of how it plays. **Model at** picks the point in
    training: the final model or any saved checkpoint, to see how the play changed. Runs queued from the Lab save a
    checkpoint every 200k steps, the evaluation schedule, so every evaluation has games to watch (the form's
    `train.checkpoint_freq`, passed as `--set train.checkpoint_freq=200000`; `configs\default.toml` and the
    command line keep 500k). A checkpoint is about 17 MB and does not change training. When a run started from the Lab finishes, the Lab queues
    `python -m skillforge.run_replays runs\<name>` and `python -m skillforge.heatmap runs\<name>` for the final model
    and every checkpoint (about a minute each); for older runs the tab has a **Record 8 replays** button, which also
    makes the heatmap. The Training tab's checkpoint table links each saved model to its games and heatmap. While a run is still training, the tab says so and points to the Training tab. All games
    play together on one timeline: **Play/Pause** (or the space bar), **Restart**, **Speed** (0.25× to 8×; 1× is
    real game time, 15 steps/s) and a slider to jump to any step; a finished game stays on its last frame, marked
    "game over". Each game shows score, lives, level, pellets, the value estimate and the action probabilities
    (the chosen move highlighted). Click a game to enlarge it with ghost states; arrow keys switch games, Esc closes. **Show** picks
    which games are drawn (remembered, and kept in the URL as `?games=2,5`), and **Fit to window** sizes them so
    they all fit on screen, switching to compact cards when full ones would be too small. Below the games,
    **Deaths** investigates every life lost in them: the 10 seconds before it, replayed (the ghost that catches
    Pac-Man ringed; 1× to 0.25×), and what went wrong: ran into a ghost, caught from behind, cut off at a junction,
    trapped between two ghosts, stopped and got caught, or caught just after a power pellet wore off, with notes on
    the warning it had, turn-backs, a nearby power pellet, whether its value estimate fell (it saw the danger) and
    its last move. Buttons above the list count each cause and filter by it. The analysis is
    `lab/static/deaths.mjs`, read from the game engine's frames in the browser (also `node lab/static/deaths.mjs
    <replay.json>`). Then the
    **Heatmap** of the same model, from all 30 of its evaluation games: where it goes, dies, leaves pellets, has close
    calls with ghosts, turns back and stands still (per game; hover a tile for its numbers). Its picker can show
    another checkpoint's or another run's heatmap instead, to compare.
  - **Training stats** answers "how is this run going?" in plain words: a verdict (still improving, levelling off or
    getting worse, with a noise test so a change smaller than the evaluation's own spread is not called a trend),
    the progress bar and headline numbers, then **Is it learning?** (evaluation score and Level 1 progress over
    timesteps, optionally against another run of the same objective), **Is it getting stuck?** (time standing still,
    longest stop, deaths after a stall), **Training health** (PPO's exploration, update size, clipping and value
    predictions from `progress.csv`, each with a ✓/!/✗; point at a card for what it means) and a **Checkpoints** table that links
    each saved model to its games and heatmap. It refreshes every 5 seconds while the run trains.
  Runs trained with `--live` (Lab runs, unless you untick **Live view**) also get live timesteps, steps/s and ETA,
  and **hybrid runs** (a `[hybrid]` skill manifest, where PPO picks one of the 5 moves or one of the skills each
  step) a **Skills** panel: how often each move and skill was picked and allowed, how often a skill is picked when
  it is allowed, and skills never picked. Skill names come from the manifest.

The queue lives in server memory, so it is lost when the server stops; runs on disk are kept. Ctrl+C stops the server
and any running job. A stopped run leaves a partial `runs\<name>\` folder, which you have to delete before you can
reuse the name. Each job's output is also saved in `lab\logs\` (git-ignored).

## Checks

```
.\.venv\Scripts\python -W ignore -m unittest tests.test_library tests.test_replay_metadata tests.test_bundled_evaluation tests.test_auto_replay   # experiment library, replay metadata, bundled evaluation, hybrid schema, automatic replay (a few seconds)
node tests\lab_browser_check.mjs "<path to msedge.exe or chrome.exe>" http://127.0.0.1:8002 .tmp   # Lab pages in a headless browser (start the Lab first)
.\.venv\Scripts\python -m skillforge.check            # all (a few minutes; includes tiny PPO runs)
.\.venv\Scripts\python -m skillforge.check --quick    # without training (about 1 minute)
```

Covers: features_v2 exact against the raw observation at every step of a full game; reward objectives (weighted terms,
game score and metrics unchanged); the stationary mask against the engine (stops, deaths, level clears, tunnel, early
turns) and stall metrics; masked MaskablePPO training, reload and replays; config validation and hashes; evaluation metrics, reference policies and reset
info; reproducible tiny training runs, checkpoints and reload; `--live` leaves training unchanged and its
snapshot holds every env (PPO and MaskablePPO), and the Lab adds and serves it; the live view's hybrid-run
bookkeeping (skill names, the move a skill made, selection counts) against stand-ins for the hybrid wrapper;
heatmaps play a suite exactly as evaluation does (PPO, MaskablePPO, a checkpoint) and their tile counts add up, and the
Lab validates and serves them; replay record/verify, tamper detection and WASM
verification, using a generated test replay, so no bundled replays are needed. The browser check plays the bundled
list (or confirms the page reports none), a served test replay and an opened file, and checks that tampered and
invalid files are rejected.

**Environment checks** (after changing the C core, `env.py`, the WASM build or the browser demo):

```
.\.venv\Scripts\python -m pacman_gym.check            # quick environment check (about 5 seconds)
.\.venv\Scripts\python pacman_gym\run_checks.py       # adds the C game-logic validator (under a minute)
.\.venv\Scripts\python pacman_gym\run_web_checks.py   # adds WASM build, parity, headless browser demo and replay playback
```

All checks exit with code 0 only if everything passed. The runners write logs to `pacman_gym\check_results.txt` and
`pacman_gym\web_check_results.txt`. Benchmarks live in `bench\` (`run.py`, `validate.py`; Windows only).

## Findings from the research phase

The full experiment history (configs, results and reports) is on the `research-baseline` branch.

- The observation mattered most. With the same PPO settings at 1M steps (3 seeds each), vector features scored 1531
  against 530 for raw observations, and features_v2 raised the first-level pellet fraction from .52 to .83.
- The default PPO settings (entropy coefficient 0.05) were the most stable tested. Lower entropy collapsed, a KL limit
  froze learning, 10 epochs per update gave no wall-clock gain, and gamma 0.995 was neutral.
- A life-loss penalty of 250 did not reduce deaths. Most deaths are to a chasing ghost about one tile away; at the
  final death a mean of 40 pellets remained.
- With 3M steps the score objective reached a .87 pellet fraction and cleared level 1 in 1 of 30 sampled episodes;
  4 of about 78,000 training episodes cleared a level.

## Architecture and next steps

The design has four agents: three LLM agents (curriculum, programmer, critic) that use one configurable local model
(or per-agent overrides) through Ollama and CrewAI to write and refine skills, and the PPO gameplay agent that will learn
when to use them. The skill library, validator, evaluator and orchestrator are ordinary components. Skills are
single-step (one primitive action per environment step). The skill language, library, evaluator, mocked workflow and
hybrid-action contracts are implemented; see [docs/DISCOVERY.md](docs/DISCOVERY.md) (commands, configuration, limits) and
[docs/METHODOLOGY.md](docs/METHODOLOGY.md) (what counts as a useful skill, the acceptance methodologies, confirmatory evidence),
[docs/PPO_RELATIVE.md](docs/PPO_RELATIVE.md) (discovery against frozen PPO checkpoints, protocol v1 and the speedrun-aligned v2),
[docs/EXPERIMENTS_SPEEDRUN.md](docs/EXPERIMENTS_SPEEDRUN.md) (reference selection, experiment matrix, commands, runtimes) and [docs/HYBRID_PILOT.md](docs/HYBRID_PILOT.md) (a controlled hybrid-PPO pilot);
[docs/KNOWLEDGE.md](docs/KNOWLEDGE.md) describes the K0 to K3R and KP to KP3R knowledge bundles the discovery agents can be given and the origin classes (autonomous, human objective, research-guided) every run records; [docs/SEARCH.md](docs/SEARCH.md) the independent-sampling and parameter-optimisation search and its controlled matrix; [docs/EVALUATION_INTEGRITY.md](docs/EVALUATION_INTEGRITY.md) the evaluation-integrity findings and protocol 3; [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) the reusable framework and the environment-adapter seam; [docs/ARCHITECTURE_REVIEW.md](docs/ARCHITECTURE_REVIEW.md) and [docs/FEASIBILITY_RESULTS.md](docs/FEASIBILITY_RESULTS.md) the research behind them.
[docs/PREDICTIVE_CAPABILITY_DEVELOPMENT.md](docs/PREDICTIVE_CAPABILITY_DEVELOPMENT.md) covers native snapshots, bounded predictive simulation, the
predictive reference capabilities, predictive LLM discovery and their hybrid-PPO integration (`demo-predictive`, `diagnostics.predictive_smoke`).
Real discovery needs `pip install -r requirements-discovery.txt` and a local Ollama model; hybrid PPO training is not
implemented yet. A skill wrapper will belong between `RewardObjective` and `FeaturesV2` in `skillforge\envs.py`.

```
.\.venv\Scripts\python -m unittest discover -s tests -t .                       # skill/discovery tests (no model needed)
.\.venv\Scripts\python -m skillforge.discovery demo-mock --set discovery.backend=direct   # scripted end-to-end demo
```

## Vendored code

`pacman.c/` is an unmodified copy of floooh/pacman.c (MIT licence, see `pacman.c/LICENSE`). Do not edit it.
