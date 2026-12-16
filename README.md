# SkillForge

**[Live Demo](https://skillforge-public.onrender.com/)** · **[Models](https://skillforge-public.onrender.com/models.html)** · **[Discoveries](https://skillforge-public.onrender.com/discoveries.html)** · **[Getting Started](GETTING_STARTED.md)**

SkillForge trains reinforcement-learning agents on a deterministic Pac-Man engine and discovers reusable gameplay capabilities ("skills") with a local LLM. Discovered skills are evaluated against fixed acceptance protocols, registered in versioned libraries, and frozen into capability sets. Hybrid PPO is then offered those sets as extra actions, executed for one step or as multi-step options.

The game is [floooh/pacman.c](https://github.com/floooh/pacman.c), compiled to a native library (used from Python through a [Gymnasium](https://gymnasium.farama.org/) environment) and to WebAssembly (used by the browser replay viewer). Native and WebAssembly builds produce matching game states for the same engine variant, initial state and action sequence, enabling reproducible replay verification.

## Public showcase and local Lab

The [hosted public interface](https://skillforge-public.onrender.com/) is a read-only research showcase. Visitors can explore the trained models and their training and evaluation results, watch recorded gameplay in the replay viewer and on the leaderboard, and browse the discovered capabilities with their source and evaluation evidence. It is the same server run in public-only mode (`SKILLFORGE_PUBLIC=1`), which serves only those pages and their read-only APIs; see [docs/DEPLOY_PUBLIC.md](docs/DEPLOY_PUBLIC.md).

The full **SkillForge Lab**, with LLM discovery, training, evaluation and experiment management, runs on a local installation. Start with [GETTING_STARTED.md](GETTING_STARTED.md).

## Bundled and generated artifacts

A fresh clone includes curated, read-only reference artifacts, allowing users to explore reference models, evaluation results and reusable capabilities immediately after installation:

- `reference_runs/`: reference models with their weights, configurations, training and evaluation histories, lineage and verified representative replays ([reference_runs/README.md](reference_runs/README.md));
- `capabilities/`: capability libraries, the capability sets (manifests) those models were trained with, and their evidence and provenance ([capabilities/README.md](capabilities/README.md)).

Everything generated on your machine (training runs, discovery runs, newly registered capabilities and capability sets, evaluations, heatmaps and recorded replays) is written under `runs/`, which Git ignores. The bundled artifacts are never modified by the Lab.

## What is in the repository

| Part | Where |
| --- | --- |
| Game engine (C, native and WASM builds; legacy and strict collision modes) and Gymnasium environment | `pacman.c/` (upstream, unmodified), `pacman_gym/` |
| Training, evaluation, replays, heatmaps | `skillforge/` |
| Skill language, static validation, runtime, libraries, manifests (capability sets), hybrid action spaces and options | `skillforge/skills/` |
| LLM discovery: methodologies, agents, providers (Ollama; scripted mock), evaluators, acceptance protocols, parameter optimisation; predictive capabilities | `skillforge/discovery/`, `skillforge/predictive/` |
| SkillForge Lab (browser UI): Overview, Model Library, Skill Library, Discovery, Capabilities, Training, Runs, Compare, Replay, Terminal | `lab/` |
| Public pages (Replays, Models, Discoveries), replay viewer and leaderboard | `pacman_gym/web/` |
| Public-only deployment (allowlists, build script, Render blueprint, runtime requirements) | `lab/public_mode.py`, `deploy/`, `render.yaml`, `requirements-public.txt` |
| Bundled reference models (weights, histories, lineage, replays; read-only) | `reference_runs/` |
| Bundled capability libraries, capability sets, evidence and provenance (read-only) | `capabilities/` |
| Everything generated locally (Git-ignored) | `runs/` |
| Training defaults and reward profiles, discovery presets, objective catalogues | `configs/` |
| Knowledge bundles given to the discovery agents | `knowledge/` |
| Evaluation and analysis tools used by the Lab, the tests and the documented workflows | `diagnostics/` |
| Tests (unit, integration, browser checks), engine validator and benchmarks | `tests/`, `pacman_gym/run_*checks.py`, `bench/` |

## Training modes

The PPO modes use the same `skillforge.train` command; the mode follows from the configuration (`lab/model_class.py` classifies every model):

- **Standard PPO**, or MaskablePPO with a stationary-only action mask (`--mask stationary`).
- **Skill-aware PPO:** primitive actions only, but the policy observes which capabilities of a set are available (`hybrid.availability_only`).
- **Hybrid PPO, single-step:** PPO selects among the five moves and the capabilities of a frozen capability set; a selected capability chooses one move.
- **Hybrid PPO, multi-step:** a selected capability keeps control as an option for up to `hybrid.max_option_steps` steps.

- **Hybrid BC → PPO pipeline:** Hybrid PPO can start from behaviour cloning instead of random weights. `python -m skillforge.hybrid_pipeline` collects capability-aware demonstrations from a planner teacher, trains a joint (5 + N)-action behaviour-cloning policy, then fine-tunes it with PPO through `skillforge.train` (`train.init_model`) and evaluates it. Behaviour-cloning samples are recorded in the lineage separately from PPO environment steps. See [docs/HYBRID_BC_PPO_PIPELINE.md](docs/HYBRID_BC_PPO_PIPELINE.md).

Hybrid variants can also observe capability information (`hybrid.skill_obs`, `hybrid.skill_obs_outcomes`). Five reward profiles are defined in `configs/default.toml` ([docs/REWARD_PROFILES.md](docs/REWARD_PROFILES.md)). PPO alone decides when to select a capability: there is no forced selection and no skill-use reward.

## Discovery

Discovery has up to three LLM agents, all using one local model through Ollama; the skill library, static validator, evaluator and orchestrator are ordinary code. Which agents take part depends on the methodology and the search strategy:

- the **programmer** writes (and, when asked, repairs) the candidate capabilities in every run;
- the **curriculum** agent proposes the objectives only where the methodology leaves that to it. Human-directed, objective-catalogue and combined runs supply the objective themselves;
- the **critic** reviews candidates between rounds in critic refinement (`discovery.critic_mode = "llm"`; `"none"` leaves the evaluator's feedback only), and can optionally give an advisory review of accepted candidates. Independent sampling generates separate candidates without critic revisions.

A discovery run combines:

- **a methodology** (who sets the objective, and what the agents receive): fully autonomous, failure-driven (evidence from a trained PPO model), knowledge-guided (research findings), human-directed objective, objective catalogue, or combined (human objective plus research);
- **a capability type:** reactive (`skill(state)`, one decision from the current state) or predictive (`score(state, outcome)` over simulated futures);
- **an acceptance protocol**, chosen by the configuration file: controller-relative (global), specialist, PPO-relative v1 and v2, and the predictive single-step, option and strategic protocols;
- **a knowledge bundle** (K0 to K3R for reactive, KP to KP3R for predictive capabilities) and a **search strategy** (critic refinement, independent sampling, parameter optimisation).

Accepted capabilities are registered as versions in a library; registered versions are frozen into capability sets for Hybrid PPO. Candidates that fail stay visible with their failed requirements. See [docs/DISCOVERY.md](docs/DISCOVERY.md) and [docs/lab-interface.md](docs/lab-interface.md).

Discovery runs retain the original LLM prompts, responses, generated implementations, evaluation results and revision history. These can be inspected through the Lab's Terminal and Skill Library, or exported as discovery run packages.

## Requirements

- Python 3.11 or newer (tested with 3.13), Git.
- Node 22+ and Microsoft Edge or Google Chrome, only for the WASM and browser checks.
- The public-only site alone needs just Python and NumPy (`requirements-public.txt`); its build step compiles the WASM cores and fetches Chart.js ([docs/DEPLOY_PUBLIC.md](docs/DEPLOY_PUBLIC.md)).
- For discovery: [Ollama](https://ollama.com) running locally with a code model (for example `qwen2.5-coder:7b`). The reactive presets use the CrewAI backend, so also install `requirements-discovery.txt` (or run them with `--set discovery.backend=direct`, which uses the same prompts and provider without CrewAI). The predictive presets use the direct backend.

`bootstrap.py` installs the C compiler (Zig), Stable-Baselines3, sb3-contrib and PyTorch; no system compiler is needed. On Windows the PyPI PyTorch wheel is the CPU build (about 130 MB); on Linux see the note in `requirements.txt` for a CPU-only install. Tested on Windows. Linux and macOS are expected to work but are unverified; there, use `.venv/bin/python` instead of `.\.venv\Scripts\python`.

## Setup

```
git clone https://github.com/rmorrisgit/SkillForge.git
cd SkillForge
python bootstrap.py
.\.venv\Scripts\python -m pacman_gym.check                 # validate the environment (a few seconds)
.\.venv\Scripts\python.exe -m lab.server --port 8013
```

Then open:
- Public interface: http://127.0.0.1:8013/
- SkillForge Lab: http://127.0.0.1:8013/overview.html

`bootstrap.py`:
1. creates `.venv`;
2. installs `requirements.txt`;
3. installs the pinned Zig compiler into `bench\.zig`;
4. builds the native cores, legacy and strict (`pacman_gym\pacman_core.dll` and `pacman_core_strict.dll`, or `.so` / `.dylib`);
5. builds the WASM cores, legacy and strict (`pacman_gym\web\pacman_core.wasm` and `pacman_core_strict.wasm`);
6. downloads Chart.js (pinned and hash-checked) into `pacman_gym\web\vendor` for the Lab's charts;
7. creates the empty workspace folder `runs\`.

Re-running it skips completed steps; `python bootstrap.py --rebuild` forces the builds. It never adds or changes models, skills or runs (the bundled `reference_runs/` and `capabilities/` come with the clone). No venv activation is needed. If the Chart.js download fails (offline), setup still finishes and the Lab's charts say to re-run `python bootstrap.py`.

## Command line

```
.\.venv\Scripts\python -m skillforge.train --objective score --timesteps 1000000 --seed 1     # writes runs\score_1M_seed1\
.\.venv\Scripts\python -m skillforge.evaluate runs\score_1M_seed1
.\.venv\Scripts\python -m skillforge.replay record runs\score_1M_seed1 --suite sto_fixed --select max_pellets --title "Best episode"
.\.venv\Scripts\python -m skillforge.heatmap runs\score_1M_seed1
.\.venv\Scripts\python -m skillforge.discovery check-llm
.\.venv\Scripts\python -m skillforge.discovery demo-mock          # the whole discovery pipeline with a scripted model, in a temporary library
.\.venv\Scripts\python -m skillforge.discovery demo-predictive    # the same for predictive capabilities
.\.venv\Scripts\python -m skillforge.discovery run --help
```

Bad input stops a command before any work starts, with the usage line and one message saying what was wrong (for example `argument --timesteps: must be a whole number of at least 1, got -5`, `run folder not found: ...`, or `--set 'ppo.learning_rate=abc': this setting must be a number`). Missing or damaged files end the same way instead of with a Python traceback; set `SKILLFORGE_DEBUG=1` to see the full traceback.

Every setting is in `configs\default.toml` and can be overridden with `--set section.key=value`. The full reference (run folder layout, evaluation suites and metrics, observations, masking, live view, heatmaps, replays) is [docs/TRAINING.md](docs/TRAINING.md).

## Discovery prerequisites

Some discovery presets compare candidates with trained PPO reference policies that are pinned by path and sha256 model hash: `configs/discovery_ppo_*.toml`, `configs/discovery_predictive_ppo*.toml` and `configs/discovery_predictive_option_nav.toml`. They are the frozen research protocols the platform was developed with. The specific historical reference models they pin are not bundled (the models in `reference_runs/` are different models with different hashes), so the Discovery page marks these presets as research protocols and refuses to run them.

Presets that run as soon as an LLM is available: `configs/discovery.toml`, `configs/discovery_specialist.toml`, `configs/discovery_predictive.toml` and `configs/discovery_predictive_strategic.toml`.

To use a PPO-relative protocol with your own policy, train it (or import a model package that includes its weights), then open *Discovery > Reference configurations*. It takes one of those presets as a template and writes a new `configs/discovery_user_<name>.toml` with your models pinned by sha256. It can also freeze the new protocol to `runs/protocol_user_<name>.json`. That is a new protocol with its own hash; templates and frozen protocols are never overwritten.

## Developer validation

```
.\.venv\Scripts\python -m pacman_gym.check                       # environment: Gymnasium checks, determinism, agents (seconds)
.\.venv\Scripts\python -m skillforge.check --quick               # core regression checks without training (about a minute)
.\.venv\Scripts\python -m skillforge.check                       # adds tiny PPO and MaskablePPO training runs (a few minutes)
.\.venv\Scripts\python -m unittest discover -s tests -t .        # the full unit and integration suite
.\.venv\Scripts\python pacman_gym\run_checks.py                  # adds the C game-logic validator
.\.venv\Scripts\python pacman_gym\run_web_checks.py              # adds the WASM build, native/WASM parity, the headless browser demo and replay playback
```

The suites build their own temporary models, libraries, replays and fixtures; they need nothing under `runs\` and no LLM. All checks exit with code 0 only if everything passed. The runners write logs to `pacman_gym\check_results.txt` and `pacman_gym\web_check_results.txt`. Browser checks of the Lab pages are listed in [docs/lab-interface.md](docs/lab-interface.md#browser-checks). Engine benchmarks live in `bench\` (`run.py`, `validate.py`, `snapshot_bench.py`).

## Documentation

**Using SkillForge**
- [GETTING_STARTED.md](GETTING_STARTED.md): first model, first skills, first capability set, first Hybrid PPO run.
- [docs/lab-interface.md](docs/lab-interface.md): the Lab, page by page, with the commands each page runs, sharing and the metadata contract.
- [docs/TRAINING.md](docs/TRAINING.md): command-line training, evaluation, replays and heatmaps.
- [docs/DISCOVERY.md](docs/DISCOVERY.md): discovery commands, configuration and architecture.
- [docs/capability-workflow.md](docs/capability-workflow.md): libraries, versions, capability sets, evaluation and sharing.
- [docs/HYBRID_PILOT.md](docs/HYBRID_PILOT.md): Hybrid PPO configuration (single-step and multi-step).
- [docs/HYBRID_BC_PPO_PIPELINE.md](docs/HYBRID_BC_PPO_PIPELINE.md): the Hybrid BC → PPO pipeline (demonstrations, joint behaviour cloning, PPO fine-tuning).
- [docs/experiment-library.md](docs/experiment-library.md) and [docs/skill-library.md](docs/skill-library.md): the Model Library and Skill Library catalogues.
- [docs/workspace-management.md](docs/workspace-management.md) and [docs/lab-terminal.md](docs/lab-terminal.md): archiving and deleting history; the activity console.

**Design and methodology**
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/lab-architecture.md](docs/lab-architecture.md): the reusable framework and the environment-adapter seam.
- [docs/SKILL_API.md](docs/SKILL_API.md): the skill language and state API.
- [docs/METHODOLOGY.md](docs/METHODOLOGY.md): what counts as a useful skill and the acceptance methodologies.
- [docs/PPO_RELATIVE.md](docs/PPO_RELATIVE.md), [docs/EVALUATION_INTEGRITY.md](docs/EVALUATION_INTEGRITY.md), [docs/CAPABILITY_EVIDENCE.md](docs/CAPABILITY_EVIDENCE.md), [docs/CAPABILITY_V1.md](docs/CAPABILITY_V1.md), [docs/CAPABILITY_V2.md](docs/CAPABILITY_V2.md): protocols, evidence levels and qualification tiers.
- [docs/KNOWLEDGE.md](docs/KNOWLEDGE.md), [docs/SEARCH.md](docs/SEARCH.md), [docs/OBJECTIVES_NAV.md](docs/OBJECTIVES_NAV.md), [docs/REWARD_PROFILES.md](docs/REWARD_PROFILES.md): knowledge bundles, search strategies, the navigation objective vocabulary and reward profiles.
- [docs/PREDICTIVE_CAPABILITY_DEVELOPMENT.md](docs/PREDICTIVE_CAPABILITY_DEVELOPMENT.md): native snapshots, predictive simulation and predictive capabilities.

**Research history.** [docs/research/](docs/research/README.md) holds the reports of the experiments the platform was developed with: feasibility studies, the speedrun experiments, the Stage 1 to 3 campaigns, the hybrid positive control and the predictive headroom study. They describe past results, not current instructions.

## Third-party code and licences

- `pacman.c/` is an unmodified copy of [floooh/pacman.c](https://github.com/floooh/pacman.c) by Andre Weissflog (MIT licence, see `pacman.c/LICENSE`), including its bundled sokol headers. Do not edit it.
- [Chart.js](https://www.chartjs.org/) 4.6.3 (MIT licence) is downloaded by `bootstrap.py` into `pacman_gym/web/vendor/`, together with its licence file (`chart.js-LICENSE.md`). It is not committed.
- Python packages (Gymnasium, NumPy, Stable-Baselines3, sb3-contrib, PyTorch, the Zig compiler through the `ziglang` package and, optionally, CrewAI) are installed from PyPI under their own licences.
