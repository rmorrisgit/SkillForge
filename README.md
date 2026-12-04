# SkillForge

## Project Overview

A headless Pac-Man reinforcement-learning environment for [Gymnasium](https://gymnasium.farama.org/),
built on [floooh/pacman.c](https://github.com/floooh/pacman.c). The same C core is compiled to a native
library (used from Python via ctypes) and to WebAssembly (used by the browser demo); both produce identical
game states.

## Requirements

- Python 3 (tested with 3.13)
- Git
- Node 22+ and Microsoft Edge or Google Chrome, only for the optional developer validation

The C compiler (Zig) is installed automatically; no system compiler is needed.

Tested on Windows. Linux and macOS are expected to work for setup and the Python environment but are unverified.
The commands below are for Windows (PowerShell or Command Prompt), run from the repository root; on Linux and
macOS use `.venv/bin/python` instead of `.\.venv\Scripts\python`.

## Quick Start

Required setup:

```
git clone https://github.com/rmorrisgit/SkillForge.git
cd SkillForge
python bootstrap.py
```

`bootstrap.py` creates `.venv`, installs `requirements.txt`, installs the pinned Zig compiler into `bench\.zig`,
and builds the native (`pacman_gym\pacman_core.dll`) and WASM (`pacman_gym\web\pacman_core.wasm`) cores.
Re-running it skips completed steps; `python bootstrap.py --rebuild` forces both builds.
No venv activation is needed: the commands below call `.\.venv\Scripts\python` directly.

## Browser Demo

```
.\.venv\Scripts\python -m http.server 8001 --bind 127.0.0.1 --directory pacman_gym\web
```

Open http://127.0.0.1:8001/ to watch the pathfinding baseline play on the WASM core.

## Python API Example

This shows how a Python agent interacts with the Gymnasium environment (reset, observe, act). It is not a
training example; no PPO agent is included yet.

```python
import gymnasium as gym
import pacman_gym  # registers PacmanC-v0

env = gym.make("PacmanC-v0")
obs, info = env.reset()
obs, reward, terminated, truncated, info = env.step(env.unwrapped.baseline_action())
```

Run it from the repository root with `.\.venv\Scripts\python`. Actions: 0 no-op, 1 up, 2 down, 3 left, 4 right.
See `pacman_gym\env.py` for the observation layout.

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
