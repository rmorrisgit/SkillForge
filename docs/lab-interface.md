# SkillForge Lab

The Lab is a local browser front end over the SkillForge command line. Every page builds a `python -m skillforge.<tool>` command from its form, shows it, and runs it as a queued subprocess. The options, defaults and validation come from the same Python code the command line uses (`skillforge.config`, `skillforge.discovery.config`, the objective schema and the skill catalogue). So a run started from the Lab and the same command pasted into a terminal are identical.

```
.\.venv\Scripts\python -m lab.server                 # http://127.0.0.1:8002/overview.html  (--port N, --parallel)
```

The Lab listens on localhost only and needs no other server, cloud service or database. The SkillForge logo opens the standalone home page (`/`), which hosts the pathfinding baseline and the replay viewer.

On a fresh installation every page starts empty: no models, skills, capability sets, discovery runs or replays. They appear as you create or import them. Everything is written under `runs/`, which Git ignores.

## Layout

- **Sidebar** (every page):
  - Workspace: Overview, Model Library, Skill Library
  - Development: Discovery, Capabilities, Training
  - Analysis: Runs, Compare, Replay
- **Status bar** (bottom): the server connection, the training, discovery and other jobs, Ollama reachability, and the workspace focus.
  - Job counts come from `/api/state`. Pages that already poll it pass their answer to the bar.
  - `/api/health` gives the Ollama check (cached 30 s on the server, 5 s timeout, read only) and the workspace focus.
  - The **Terminal** button at its left (or Ctrl+\`) opens the activity console: job output, LLM calls and server events. It is not an operating-system shell; see [lab-terminal.md](lab-terminal.md).
- **One interface.** There are no display modes. Complexity is organised with tabs, collapsible sections and inline explanations.
  - A collapsed section that holds a changed or invalid setting says so in its summary.
  - A tab's badge counts changed settings, or shows `!` when one of its settings has a validation problem.
  - Every validation message that names a setting has a "Go to the setting" link. The link opens the tab and the section, and marks the field.
- **Tabs** remember the last one used per page. `?tab=<name>` opens a given tab, for example `/capabilities.html?tab=sets`.

## Pages and the commands they run

| Page | What it does | Command it runs |
|---|---|---|
| Overview (`/overview.html`) | Counts and recent items across the workspace; links into each step of the research cycle | read only |
| Model Library (`/library.html`) | Trained models (local, imported, and any bundled examples): configuration, hashes, training and evaluation, replays and provenance; export, import, retrain; evaluate a model; analyze a Standard PPO model's weaknesses (failure evidence, per model and checkpoint) and open Discovery with it | read only, plus inert imports, `skillforge.evaluate` and `skillforge.discovery evidence` |
| Skill Library (`/skills.html`) | Registered skills, discovery candidates, failed attempts and capability sets; compare versions; export and import skill packages; manage the workspace (archive, restore, delete) | read only, plus inert imports |
| Discovery (`/discovery.html`) | Configure and queue skill discovery with one of six methodologies (failure-driven runs choose an evidence file generated in the Model Library); create PPO reference configurations; inspect recorded discovery runs | `skillforge.discovery run`, `protocol`, `library snapshot`, `predictive-references` |
| Capabilities (`/capabilities.html`) | Versions per library, capability sets (frozen manifests), evaluation against a trained policy, library management | `skillforge.discovery library ...`, `diagnostics.selection_quality` |
| Training (`/experiments.html`) | Configure, validate and queue Standard, skill-aware or Hybrid PPO training; save and load reusable configurations; the automatic replay after training | `skillforge.train` |
| Runs (`/runs.html`) | The job monitor (every queued and running job, with progress, cancel and the queue switches); per run: 8 replayed games and the heatmap of the model at any checkpoint, death analysis, and training statistics. `/live.html` and `/heatmaps.html` redirect here | read only, plus stop and pause, `skillforge.run_replays`, `skillforge.heatmap` |
| Compare (`/compare.html`) | Evaluation curves, final results, cost, capability usage and settings differences of two or more models | read only |
| Replay (`/replay.html`) | The replay viewer: playback verified in WASM, timeline, action probabilities, hybrid capability selection and availability, the activity log and the heatmap overlay. The same viewer is the home page `/` (pathfinding baseline by default, `/?mode=replay` for replays); both load `pacman_gym/web/viewer.mjs`. **Record replay** tab: record an evaluation episode of a trained run (run, model or checkpoint, suite, episode, title), with the command, the recording jobs and Open in viewer; `?tab=record&run=<run>[&checkpoint=<steps>]` preselects a run | viewer: none (runs in the browser); Record replay: `skillforge.replay record` |

## The research cycle

The steps, and where each one happens:

1. **Train PPO** on Training.
2. **Identify weaknesses:** Model Library › select the trained Standard PPO model › **Analyze weaknesses** (Policy weakness analysis). **Open in Discovery** then selects the evidence file.
3. **Discover capabilities** on Discovery.
4. **Evaluate them against PPO:** Capabilities › Evaluation.
5. **Combine and freeze a capability set:** Capabilities › Capability sets and Library management.
6. **Train Hybrid PPO** on Training, from the set ("Use in Training").
7. **Analyse:** Compare; Capabilities › Evaluation › "Analyse a trained Hybrid PPO policy's capability selection"; Runs. Then repeat.

A finished training job, and each row of Overview › Recent experiments, has two links:

- **Analyze weaknesses** opens `library.html?id=local:<run>&analyze=1` (the model's Policy weakness analysis). Older `discovery.html?policy=<run>` links forward there.
- **Evaluate capabilities** opens `capabilities.html?tab=eval&run=<run>`.

The same cycle from the command line, with the page for each step:

| Step | Page | Equivalent command |
|---|---|---|
| Train standard PPO | Training | `python -m skillforge.train --objective speedrun --timesteps 3000000 --seed 1 --name speedrun_3M_seed1` |
| Measure its failures | Model Library › Analyze weaknesses | `python -m skillforge.discovery evidence --set "evaluation.ppo_relative.references=[{name = \"ppo\", run = \"runs/speedrun_3M_seed1\"}]" --out runs/_lab/evidence/evidence_speedrun_3M_seed1.json` |
| Discover skills from them | Discovery › Methodology: failure-driven | `python -m skillforge.discovery run --set llm.model="qwen2.5-coder:7b" --set discovery.evidence="runs/_lab/evidence/evidence_speedrun_3M_seed1.json" --set discovery.objective_policy="evidence"` |
| Freeze a capability set | Capabilities › Capability sets | `python -m skillforge.discovery library snapshot` |
| Train hybrid PPO | Training › Policy and capabilities: Hybrid PPO | `... --set hybrid.manifest="runs/skill_library/manifests/<file>.json" --set hybrid.library="runs/skill_library" --set mask.mode="stationary"` |
| Compare | Compare | |
| Inspect capability use | Replay (hybrid replays), Runs (Training stats, Skills panel), Skill Library | |

## Discovery

The tabs are Methodology, Capability and protocol, Strategic objective, Knowledge bundle, Failure evidence (failure-driven only), Search and agents, and Target library. The run list and the run detail are on the right. *Reference configurations* (New configuration, Your configurations, Protocol templates, Frozen protocols) builds PPO-relative configurations from your own models.

- **Methodology.** All six are offered and none is preferred. They are named ways of filling the existing discovery settings (`MODES` in `lab/discovery.py`); the discovery engine is the same for all of them.

  | Methodology | What the agents receive | Settings |
  |---|---|---|
  | Fully autonomous | the knowledge bundle only (game mechanics and the skill API) | `discovery.knowledge` |
  | Failure-driven | plus a trajectory evidence file measured from a trained PPO policy; the curriculum is restricted to the top-ranked measured failures | `discovery.evidence`, `discovery.objective_policy = "evidence"` |
  | Knowledge-guided | plus a research-findings file for the curriculum agent (format: `configs/research_findings.example.json`) | `run --research FILE` |
  | Human-directed objective | a fixed objective; the curriculum agent is skipped | `run --objective-file FILE` |
  | Objective catalogue | the objective statements of a `configs/objectives/<catalogue>/` folder, pursued in file order; exhausted objectives are skipped | `discovery.objective_policy = "catalogue"` |
  | Combined | a fixed human objective together with a research bundle (K3R, KP3R) and/or a research-findings file | `run --objective-file`, `--research` |

  - Each shows what the curriculum, programmer and critic agents receive, who decides the objective, and what is withheld (`MODE_AGENTS` in `lab/discovery.py`).
  - The LLM always designs the strategy and writes the capability. A human objective says what to achieve, never how.
  - The server refuses inputs that do not belong to the chosen methodology (for example research findings or a human objective in an autonomous run). An objective entered on the page is checked by the same parser as the curriculum agent's replies and written to `runs/_lab/objectives/<name>.json` when the run is queued.
  - Methodology isolation: a configuration written for failure-driven runs (the PPO-relative presets name an evidence file) does not pass that evidence to other methodologies. The command clears `discovery.evidence` and says so in a warning.
  - In combined discovery, the curriculum agent is skipped, so a research-findings file goes to the programmer and to the critic (when the critic is called). `run.json` records who read it under `research_delivery`. Runs from before this rule (no `research_delivery` key) passed the file to no agent.
- **Capability and protocol.** Capability types are `discovery.capability_kind`:
  - *Reactive*: the programmer writes `skill(state)`; acceptance is the configured protocol; accepted skills go to a reactive library.
  - *Predictive*: the programmer writes `score(state, outcome)` over simulated futures (`skillforge/predictive`). The predictive development evaluation decides, and records go to a predictive library with development evidence only, never production. It needs a native core with snapshot support (`python pacman_gym/build.py`).

  Every run starts from one configuration file, `configs/discovery*.toml`. The command carries `--config` for any file but the default `configs/discovery.toml`, and the page adds only the settings you change as `--set` lines. Each configuration file is described by what it measures and what it is compared against, how the candidate acts during evaluation, whether that is single-step or multi-step, and the pinned comparison policies for the PPO-relative protocols. Protocol families:
  - **Controller-relative (global):** forced activation wherever the skill applies, compared with the pathfinding controller.
  - **Specialist:** paired counterfactuals; the skill acts for up to 20 steps, then the controller plays on.
  - **PPO-relative v1 and v2:** paired counterfactuals at states a frozen PPO plays; the skill acts for 20 steps, then the PPO plays on.
  - **Predictive, controller-relative:** single step.
  - **Predictive, PPO-relative single step:** one step, the same as single-step Hybrid PPO execution.
  - **Predictive, PPO-relative option:** the capability acts as a multi-step option, like multi-step Hybrid PPO.
  - **Strategic:** simulated futures; the capability acts for 20 to 30 steps, then a continuation policy.

  Multi-step protocols are marked "Differs from Hybrid PPO": single-step Hybrid PPO executes a selected capability for one step (`STEPS_PER_SELECTION = 1`), so a benefit measured over several steps carries over only to a multi-step Hybrid PPO run whose option length (`hybrid.max_option_steps`) matches the duration the protocol measured. Protocol hashes, thresholds, seeds and reference policies are never changed by the Lab.

  **Prerequisites.** The *Prerequisites* box says whether the chosen configuration can run now. The PPO-relative presets (`configs/discovery_ppo_*.toml`, `configs/discovery_predictive_ppo*.toml`, `configs/discovery_predictive_option_nav.toml`) are frozen research protocols: they pin trained PPO reference models by path and sha256, and those models are not part of a fresh installation. They are marked as research protocols and refused until their references exist. Use *Reference configurations* to make a configuration with your own models (see [GETTING_STARTED.md](../GETTING_STARTED.md), step 5).
- **Strategic objective.**
  - The catalogue and objective statements are readable in full: description, weakness, situation and metric with their definitions, thresholds, and which protocols can measure them. Catalogues are the folders under `configs/objectives/`; objectives entered on the page are stored under `runs/_lab/objectives/`.
  - The "Advanced gameplay strategies" table lists 15 strategies with the metric that expresses each, its horizon and commit, and an honest grade (below). "Use" switches to human-directed discovery, the predictive capability type and the strategic protocol, and says which settings it changed.
  - Catalogues and objectives that do not fit the chosen protocol's vocabulary are listed with the reason.
- **Knowledge bundle** (every methodology; with the research-findings file for knowledge-guided and combined) and, directly below it for failure-driven discovery only, **Failure evidence**.
  - For each bundle: what each agent role receives (research goal, evaluation requirements, capability API, game mechanics, maze information, predictive simulation, research findings, tunable parameters), the sections from `knowledge/pacman/bundles.toml`, and the token budget. Bundles that do not fit the capability type or the methodology are named with the reason. See [KNOWLEDGE.md](KNOWLEDGE.md).
  - Failure evidence: the chosen file names its source policy, model checkpoint, games and seed, and the evaluation baseline (set by the protocol); the policy-versus-controller table and the ranked objective pairs are collapsed below. A failure-driven run without a file says so where the file is chosen. `discovery.html?evidence=<file>` selects the failure-driven methodology and that file.
  - The **evidence source policy** (the model the file measured) informs which objectives the curriculum chooses. It is not the capability evaluation baseline, which the evaluation protocol sets (for PPO-relative protocols, the reference policies pinned in its configuration), and it does not decide which PPO model is trained later with the discovered capabilities.
  - Evidence is generated in the Model Library (select a Standard PPO model, **Analyze weaknesses**), from its final model or a checkpoint, with a game count, command preview and the evidence builds on the discovery queue. Each model lists its evidence files per checkpoint with **Open in Discovery**. Existing evidence files (`runs/evidence*.json`, `runs/*/evidence*.json`, `runs/_lab/evidence/*.json`) are listed as before.
  - Research-findings files can be read as the curriculum agent receives them.
- **Search and agents.** The LLM model, the search strategy ([SEARCH.md](SEARCH.md)) and its budgets (`BUDGET_FIELDS` in `lab/discovery.py`):
  - Independent sampling: candidate budget (`discovery.sampling_budget`, programmer calls, repairs included) and evaluation budget (`discovery.shortlist`).
  - Critic refinement: revision rounds (`max_revisions`), proposals per round, duplicate retries and the programmer call cap (`max_programmer_calls`).
  - Parameter optimisation: total (`optimizer_total_evaluations`), per-candidate (`optimizer_max_evaluations`) and grid (`optimizer_grid`).
  - Every search: format retries, critic reviews (`critic_mode`, `critic_reviews_accepted`), reply token limit (`llm.max_tokens`) and context length (`llm.num_ctx`). Objective retries apply when the curriculum agent chooses the objective, and `explore_top_k` applies to failure-driven runs.

  The Quick, Extended and Deep presets set only the search-size fields; Extended is the default, and editing a field switches the preset to Custom. The only limits are the minimums `skillforge/discovery/config.py` enforces. Before you queue, the page shows the backend's estimate of LLM calls, candidates and evaluations. These are upper bounds; a run stops at its first accepted candidate. Acceptance thresholds, evaluation sizes and seeds come from the configuration file and cannot be changed on the page.
- **Target library.** Origins never share a library: the page refuses a target library that holds hand-written capabilities (`diagnostic`, `human_reference`), and a reactive run into a predictive library. *Library tools* queue `python -m skillforge.discovery predictive-references` (the hand-written predictive references, labelled "Human reference" everywhere, never a discovery) and `python -m skillforge.discovery library snapshot`.
- **Results.**
  - Progress and results are read from what a run writes under `<library>/discovery/<run_id>/`: `events.jsonl` (stage, objective, candidates, duplicates, unreadable replies, evaluations with their failed requirements, shortlist, optimisation) and `result.json` (status, metrics, accepted skills). Rejected candidates and unreadable replies stay visible.
  - The run list shows the methodology, capability type and protocol, comparison policies, objectives, candidate, unreadable and accepted counts, model and knowledge.
  - The run detail adds every candidate: outcome, stage reached, development requirements met, failed requirements (runtime problems are highlighted), lineage, and an Inspect link to the Skill Library (source, evaluation measurements, critic and refinement history).
  - It also shows the generation cost per agent (calls, seconds, tokens from `llm_calls.json`).

### Advanced strategies: what the metrics establish

All strategic metrics need predictive capabilities with `configs/discovery_predictive_strategic.toml`.

| Grade | Strategies |
|---|---|
| Outcome measured | predictive escape, ambush avoidance, power pellet baiting, escape route preservation, frightened-time management, strategic pellet clearing |
| Outcome proxy | strategic stalling, ghost baiting, scatter exploitation, ghost reversal exploitation, tunnel exploitation, safe looping, endgame cleanup, ghost-house timing |
| Not measurable yet | ghost grouping (no objective statement; the nearest pair measures ghosts eaten, not grouping) |

- **Outcome measured:** the metric is the intended outcome.
- **Outcome proxy:** the metric measures a consequence, so a capability can pass without showing the named behaviour (for example, survival while a ghost is in the house says nothing about stalling).

## Capabilities

The library list stays on the left. The tabs are Capabilities, Capability sets, Evaluation and Library management.

- **Compare versions** (shown for capabilities with more than one version) opens all versions in the Skill Library, where Compare sets them side by side.
- **Capability sets** freeze registered versions into a manifest: the exact versions in action order, named after its own hash. A set never changes; a different choice of skills is a new set. See [capability-workflow.md](capability-workflow.md).
- **Evaluation:**
  - Screen one version against a Standard PPO policy. The policy generates the evaluation states and is the comparison policy, with one-step substitution, which matches single-step hybrid execution.
  - Or analyse a trained Hybrid PPO run's own capabilities and its selection probabilities (`diagnostics.selection_quality`; nothing is trained).
  - Results list availability, advantage with its interval, and selection AUC.

## Training

Tabs, each made of expanded sections:
- **Setup** (opens first): General (run name, timesteps, seed, starting model) and Policy and capabilities (policy type, capability set, action masking, option duration).
- **Training settings**: Reward objective and weights, PPO hyperparameters, Observations and features, Environment settings, Extra `--set` overrides.
- **Evaluation**: Evaluation frequency and protocols, Checkpoint frequency, Replay recording.

Less common settings sit in collapsible "More ... settings" sections. Each tab and section shows how many of its settings differ from the defaults, or "!" when one has a validation problem; a problem's "Go to the setting" link opens its tab. The saved-configuration selector sits above the tabs; saving, validation, the command and Add to queue sit below them, shared by all three. The command under the form is exactly what runs. The command-line reference is [TRAINING.md](TRAINING.md).

- **Policy variants** are combinations of the same settings, not separate training implementations (`lab/model_class.py`):
  - Standard PPO (or MaskablePPO with the stationary-only mask);
  - Skill-aware PPO: primitive actions only, with capability observations (`hybrid.availability_only`);
  - Hybrid PPO, single-step: PPO selects among the 5 moves and the capabilities of a set, and a selected capability acts for one step;
  - Hybrid PPO, multi-step: a selected capability runs as an option for up to *Capability execution* steps (`hybrid.max_option_steps`);
  - Hybrid PPO with skill-aware observations (`hybrid.skill_obs`) or predicted-outcome observations (`hybrid.skill_obs_outcomes`).

  The Policy and capabilities section (Setup tab) shows, for the current settings: which actions PPO can select, what it observes, how capabilities execute, whether predicted outcomes are exposed, and the capability set. See [HYBRID_PILOT.md](HYBRID_PILOT.md).
- **What is displayed is what runs.**
  - With Hybrid PPO, `mask.mode` shows `"stationary"`, the value the run uses. Switching back to Standard PPO restores `"none"`.
  - After validation, a setting whose resolved value differs from what the box shows says "the run uses ..." (from the server's resolved configuration, `effective` in `/api/validate`).
- **Authorization.** Capability sets with `production = false` (diagnostic or fixture skills) and experimental-tier sets need the explicit "Allow non-production skills" opt-in, which sets `hybrid.allow_non_production` (and `hybrid.allow_experimental` for the experimental tier) exactly as on the command line. It is shown whenever the chosen set needs it and is never ticked for you; the run's metadata records it.
- **PPO keeps the decision.** PPO alone learns when to select an available capability. Availability is an execution constraint; there is no forced selection, no distance trigger, no preference for capability actions and no skill-use reward.
- **New run, retraining, resuming.**
  - *New training run*: the form's settings, a new model from scratch.
  - *Retrain* (loaded from the Model Library): the stored settings, a new model from scratch. The page says whether the training hash matches the original's, which means the settings reproduce it; trained weights and games still differ.
  - `skillforge.train` always starts a new policy. It cannot resume a checkpoint, continue training an existing model, initialise Hybrid PPO from Standard PPO weights, or add capabilities to a trained hybrid policy (new capabilities change the action space, and the skill-aware options change the observation space). Existing models are reused as reference, comparison and evidence policies, in replays and in Compare.
- **Saved configurations.** *Save as a reusable configuration* writes `configs/experiments/<name>.json` (format `skillforge-run-config/1`): the objective, budget, seed and the `--set` lines of the form, plus the exact training command, author, creation time and the training hash at save time. It is a record of command-line flags, not a second configuration format: `configs/default.toml` stays the single source of defaults. Commit the file to share it with your team; *Start from* lists every saved configuration. A fresh clone has none.
- `/experiments.html?manifest=<id>` opens a Hybrid PPO run with that capability set. Optional parameters: `allow_non_production=1`, `objective`, `timesteps`, `seed`, `skill_obs=1`, `skill_obs_outcomes=1`, `availability_only=1`. Nothing is queued.

## Runs

Pick a run (or tick **Follow the running job**). The **Jobs** panel at the top lists every queued and running Lab job (training, discovery runs and tools, replays, evaluations, and the heatmaps and game replays queued after training) with its progress, cancel and reorder buttons, and the pause switches of the training and discovery queues.

- **Games & heatmap** plays 8 of the model's 30 `sto_fixed` evaluation games, spread from the best to the worst by score and labelled by rank, recorded after training finishes. **Model at** picks the final model or any saved checkpoint. When a run started from the Lab finishes, the Lab queues `skillforge.run_replays` and `skillforge.heatmap` for the final model and every checkpoint; older runs get a **Record 8 replays** button. All games play together on one timeline (Play/Pause or the space bar, Restart, Speed 0.25× to 8×, a slider). Click a game to enlarge it with ghost states. Below the games:
  - **Deaths** investigates every life lost: the 10 seconds before it, replayed, and what went wrong (ran into a ghost, caught from behind, cut off at a junction, trapped between two ghosts, stopped and got caught, or caught just after a power pellet wore off). The analysis is `lab/static/deaths.mjs`, read from the engine's frames in the browser (also `node lab/static/deaths.mjs <replay.json>`).
  - **Heatmap** of the same model from all 30 of its evaluation games: where it goes, dies, leaves pellets, has close calls with ghosts, turns back and stands still. Its picker can show another checkpoint's or another run's heatmap to compare.
- **Training stats** answers "how is this run going?": a verdict (still improving, levelling off or getting worse, with a noise test), the progress bar, evaluation score and Level 1 progress over timesteps, time standing still, PPO training health from `progress.csv`, and a **Checkpoints** table. It refreshes every 5 seconds while the run trains.

Runs trained with `--live` (Lab runs, unless you untick **Live view**) also get live timesteps, steps/s and ETA. Hybrid runs get a **Skills** panel: how often each move and skill was picked and allowed, how often a skill is picked when it is allowed, and skills never picked. Skill names come from the capability set.

## Queues

Training, discovery and evaluation jobs each load every CPU core (discovery also the GPU), and training records its steps per second. So by default only one of them runs at a time across the three queues; a queued job says what it waits for. Replay recording runs on its own. `python -m lab.server --parallel` lets them run together.

The queues live in server memory, so they are empty when the server starts and lost when it stops; runs on disk are kept. Ctrl+C stops the server and any running job. A stopped run leaves a partial `runs/<name>/` folder, which you have to delete before you can reuse the name. Each job's output is also saved in `lab/logs/` (git-ignored).

## Metadata contract

Pages show a model's name, type, objective, budget, seed and results; hashes, Git state, versions and digests stay in the files and in expandable details.

| Group | Fields (where they are stored) |
|---|---|
| General | `experiment_type` (`standard_ppo` or `hybrid_ppo`), `author` (`$SKILLFORGE_AUTHOR`, else `git config user.name`), `started`, `cpu_count`, `git_commit` and `git_dirty` (recorded, never required): `runs/<name>/meta.json` |
| Training | `config.json` (resolved configuration), `training_hash`, `eval_hash`, `train_summary.json`, `eval_history.csv`, `checkpoints/`; hybrid runs add the manifest hash, skills and action map (`meta.json` `hybrid`) |
| Discovery | `run.json` (configuration, config hash, agents and models, knowledge bundle, objective source, and the general fields above with `experiment_type` `reactive_discovery` or `predictive_discovery`), `events.jsonl`, `result.json`, `candidates/`, `llm_calls.json` |
| Compare | training duration and throughput from `train_summary.json`; capability selection, per-capability usage, availability and execution cost from `hybrid_telemetry.json` and the latest `hybrid_eval.jsonl` record. A value a run did not record is "not recorded", never 0 |
| Replays | `skillforge-replay/1`: executed actions, telemetry (`action_probs`, `value`, optional extra series), outcome and final-state digest; hybrid replays add `hybrid.selected`, `hybrid.available`, `hybrid.action_map`, `hybrid.manifest_hash` |

`skillforge.config.is_hybrid` is the single definition of a hybrid run, and `skillforge.config.with_optional_sections` the single place where configurations saved before the `mask`, `hybrid` and `features` sections existed get their defaults, so older runs keep their hashes. Readers are backward compatible: what a run recorded is shown, what it did not record is labelled "not recorded", and nothing is retrained or reconstructed silently.

## Sharing

Everything is files. JSON in every package is written with repository-relative paths (paths outside the repository become `<outside the repository>/<file name>`), and every import checks a checksum manifest, accepts only known member names, never overwrites, and never executes code or loads model files.

| What | How | Lands in |
|---|---|---|
| Training configuration | commit `configs/experiments/<name>.json` | Training › Start from |
| Model (configuration, evaluation results, training metrics, replays; optional: per-episode evaluations, model weights) | Model Library › Export (`.skillforge.zip`) | Model Library, source "imported" (`runs/_library/imported/`) |
| A hybrid model's capability set and capability sources | included in the model package by default (`capabilities/`) | shown on the imported model; inert, sources checked against the manifest hash |
| One capability with its evaluation and manifests | Skill Library › Export skill | Skill Library, "Imported, unverified" |
| A discovery run (records, events, results, objectives, candidates; optional: every LLM call) | Discovery › run › Export run (`.skillforge-discovery.zip`) | Discovery runs and the Skill Library, marked imported (`runs/_library/discovery/`) |

Inspecting an imported model is different from reproducing it (load its settings and train a new model) or resuming it (not supported). Archiving and deleting old history is described in [workspace-management.md](workspace-management.md). The Model Library and Skill Library catalogues are described in [experiment-library.md](experiment-library.md) and [skill-library.md](skill-library.md).

## Replays recorded on this machine

`skillforge.replay record` (and the automatic replay after training) indexes new recordings in `pacman_gym/web/replays/index.local.json`. That file and new replay files are git-ignored, so local recordings never show up as changes. `pacman_gym/web/replays/index.json` lists bundled examples only; a fresh clone ships it empty. To bundle a recording as a team example, run `python -m lab.library freeze <replay>`, which writes the example sidecar under `configs/examples/` and moves the entry into `index.json`, then `git add -f` the replay file.

## Browser checks

Headless Edge or Chrome against a running Lab. They never queue or start anything, and they remove what they create.

```
node tests\lab_browser_check.mjs <browser> http://127.0.0.1:8002 <screenshot dir>            # every page; works on an empty workspace
node tests\skills_browser_check.mjs <browser> http://127.0.0.1:8002 <screenshot dir>
node tests\workspace_browser_check.mjs <browser> http://127.0.0.1:8002 <screenshot dir> [hybrid replay file]
```

`workspace_browser_check.mjs` needs a workspace with a standard and a hybrid PPO run, a discovery run and a replay; it says what is missing and checks nothing otherwise. `tests/lab_workspace_browser_check.mjs` archives and deletes, so run it only against a disposable copy of `runs/`.
