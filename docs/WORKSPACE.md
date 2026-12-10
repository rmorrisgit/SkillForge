# SkillForge workspace

The Lab (`python -m lab.server`; the home page http://127.0.0.1:8002/ is the replay viewer, the Lab starts at http://127.0.0.1:8002/experiments.html) is a local front end over the SkillForge command line. Every page builds a
`python -m skillforge.<tool>` command from its form, shows it, and runs it as a queued subprocess. The options, defaults and validation
come from the same Python code the command line uses (`skillforge.config`, `skillforge.discovery.config`, the objective schema, the
skill catalogue), so a run started from the Lab and the same command pasted into a terminal are identical.

Nothing here needs a server beyond the local Lab, a cloud service or a clean Git working tree.

## Pages

| Page | What it does | Command it runs |
|---|---|---|
| Experiments (`/experiments.html`) | Configure, validate and queue training (standard or hybrid PPO); save and load reusable configurations; record replays | `skillforge.train`, `skillforge.replay record` |
| Discovery | Configure and queue skill discovery in one of four modes; build evidence from a trained PPO run; inspect recorded discovery runs | `skillforge.discovery run`, `skillforge.discovery evidence` |
| Library | Browse experiments (local, bundled, imported) and skills (candidates, library skills, manifests); export and import packages | read only, plus inert imports |
| Compare | Evaluation curves, final results, replays and settings differences of two or more experiments | read only |
| Runs | Every queued and running job with its progress and cancel/queue controls (the Jobs panel); per run: 8 replayed games and the heatmap of the model at any checkpoint, death analysis, and training stats (live timesteps, steps/s and skill picks for runs trained with `--live`). It replaced the Live page; `/live.html` redirects here | read only, plus stop/pause and recording run replays |
| Replay (`/replay.html`) | The replay viewer inside the Lab: playback verified in WASM, timeline, action probabilities, hybrid skill selection and availability, the Activity log, the heatmap overlay and the pathfinding baseline. Library, Experiments and Runs links open replays here. The same viewer is the home page `/` (pathfinding baseline by default, `/?mode=replay` for replays; also served by `python -m pacman_gym.serve`), and the Experiments page is `/experiments.html`; both pages load one module, `pacman_gym/web/viewer.mjs`, with one stylesheet, `viewer.css` | none (runs in the browser) |

## Standard workflow

1. **Configure.** Experiments starts from `configs/default.toml`, a saved configuration (`configs/experiments/<name>.json`) or a Library
   experiment ("Load settings into the Lab"). Loading never queues anything.
2. **Run.** Add to queue. Runs execute one at a time; the discovery queue is separate from the training queue.
3. **Inspect.** Watch progress on Runs; finished runs appear in the Library.
4. **Evaluate.** Library > experiment > Evaluate a trained model (`skillforge.evaluate`).
5. **Save and share.** Save the form as a configuration, or export an experiment as a package.
6. **Compare and reuse.** Compare experiments; load any of them back into the form.

Example chain, with the page for each step:

| Step | Page | Equivalent command |
|---|---|---|
| Train standard PPO | Experiments | `python -m skillforge.train --objective speedrun --timesteps 3000000 --seed 1 --name speedrun_3M_seed1` |
| Measure its failures | Discovery > Failure-driven > Build evidence | `python -m skillforge.discovery evidence --set "evaluation.ppo_relative.references=[{name = \"ppo\", run = \"runs/speedrun_3M_seed1\"}]" --out runs/_lab/evidence/evidence_speedrun_3M_seed1.json` |
| Discover skills from them | Discovery > Failure-driven | `python -m skillforge.discovery run --set llm.model="qwen2.5-coder:7b" --set discovery.evidence="runs/_lab/evidence/evidence_speedrun_3M_seed1.json" --set discovery.objective_policy="evidence"` |
| Freeze a manifest | command line | `python -m skillforge.discovery library snapshot` |
| Train hybrid PPO | Experiments > Policy: Hybrid PPO | `... --set hybrid.manifest="runs/skill_library/manifests/<file>.json" --set hybrid.library="runs/skill_library" --set mask.mode="stationary"` |
| Compare | Compare | |
| Inspect skill usage | Replay (hybrid replays), Runs (Training stats, Skills panel), Library > Skills | |

## Training: new run, retraining, resuming

* **New training run**: the form's settings, a new model from scratch.
* **Retrain** (loaded from the Library): the stored settings, a new model from scratch. The page says whether the training hash matches
  the original experiment's, which means the settings reproduce it; trained weights and games still differ.
* **Resume from a checkpoint** is not supported by `skillforge.train`, so the Lab does not offer it.

Hybrid PPO: pick a manifest from the skill catalogue. Manifests with `production = false` (diagnostic or fixture skills) and
experimental-tier manifests need the explicit "Allow non-production skills" opt-in, which sets `hybrid.allow_non_production` (and
`hybrid.allow_experimental` for the experimental tier) exactly as on the command line; the run's metadata records it.

### Saved configurations

`configs/experiments/<name>.json` (format `skillforge-run-config/1`) stores the objective, budget, seed and the `--set` lines of the form,
plus the exact training command (`command`), author, creation time and the training hash at save time. It is a record of command-line
flags, not a second configuration format: `configs/default.toml` stays the single source of defaults, and the presets, defaults and
evaluation settings are never changed by saving. Commit the file to share it.

## Discovery modes

The modes are named ways of filling the existing discovery settings; the discovery engine is unchanged.

| Mode | What the agents receive | Settings |
|---|---|---|
| Fully autonomous | the knowledge bundle only (game mechanics and the skill API) | `discovery.knowledge` |
| Failure-driven | plus a trajectory evidence file measured from a trained PPO policy; the curriculum is restricted to the top-ranked measured failures | `discovery.evidence`, `discovery.objective_policy = "evidence"` |
| Knowledge-guided | plus a research-findings file for the curriculum agent | `run --research FILE` |
| Human-directed objective | a fixed objective; the curriculum agent is skipped | `run --objective-file FILE` |

The server refuses inputs that do not belong to the chosen mode (for example research findings or a human objective in an autonomous
run), so a human-selected strategy cannot reach mechanics-only autonomous discovery. An objective entered on the page is checked by the
same parser as the curriculum agent's replies and written to `runs/_lab/objectives/<name>.json` when the run is queued.

Budgets: independent sampling has a candidate budget (`discovery.sampling_budget`, programmer calls) and an evaluation budget
(`discovery.shortlist`, full evaluations); parameter optimisation (`discovery.optimize_parameters`) is bounded by
`discovery.optimizer_total_evaluations`. Acceptance thresholds and seeds come from `configs/discovery.toml` and cannot be changed on the page.

Every run starts from one configuration file (`configs/discovery*.toml`): `discovery.toml` (reactive defaults), `discovery_ppo_relative.toml`,
`discovery_ppo_speedrun.toml`, `discovery_specialist.toml` and `discovery_predictive.toml`. The command carries `--config` for any file but the
default, and the page adds only the settings you change as `--set` lines.

**Capability types** are `discovery.capability_kind`:

* *Reactive*: the programmer writes `skill(state)`; acceptance is the configured protocol; accepted skills go to a reactive library.
* *Predictive*: the programmer writes `score(state, outcome)` over simulated futures (`skillforge/predictive`); the predictive development
  evaluation decides, and records go to a predictive library with development evidence only, never production. It starts from
  `configs/discovery_predictive.toml` (KP bundle, library `runs/predictive_llm_library`) and needs a native core with snapshots
  (`python pacman_gym/build.py`). The run detail shows the predictive evaluation per candidate, including the branched-advice diagnostic.

Origins never share a library: the page refuses a target library that holds hand-written capabilities (`diagnostic`, `human_reference`),
and a reactive run into a predictive library. **Capability libraries and manifests** on the Discovery page queue the existing commands
`python -m skillforge.discovery predictive-references` (the hand-written predictive references, labelled "Human reference" everywhere, never
a discovery) and `python -m skillforge.discovery library snapshot` (freeze a manifest; a predictive manifest holds one origin). The
Experiments page's hybrid manifest picker lists every manifest these write.

**Objective catalogue**: `configs/objectives/*.json` ("standard"), optional further catalogues in `configs/objectives/<catalogue>/*.json`,
and objectives entered on the page (`runs/_lab/objectives/`, "lab"). No advanced objective catalogue or advanced knowledge bundle exists
in any branch yet; adding one is a file in those folders (objectives) or in `knowledge/pacman/bundles.toml` (bundles), with no Lab change.

Progress and results are read from what a run writes under `<library>/discovery/<run_id>/`: `events.jsonl` (stage, objective,
candidates, duplicates, unreadable replies, evaluations with their failed requirements, shortlist, optimisation) and `result.json`
(status, metrics, accepted skills). Rejected candidates and unreadable replies stay visible.

## Metadata contract

Simple on the surface, detailed underneath: pages show the experiment's name, type, objective, budget, seed and results; hashes, Git
state, versions and digests stay in the files and in expandable details.

| Group | Fields (where they are stored) |
|---|---|
| General | `experiment_type` (`standard_ppo` or `hybrid_ppo`), `author` (`$SKILLFORGE_AUTHOR`, else `git config user.name`), `started`, `cpu_count`, `git_commit` and `git_dirty` (recorded, never required) — `runs/<name>/meta.json` |
| Training | `config.json` (resolved configuration), `training_hash`, `eval_hash`, `train_summary.json`, `eval_history.csv`, `checkpoints/`; hybrid runs add the manifest hash, skills and action map (`meta.json` `hybrid`) |
| Discovery | `run.json` (configuration, config hash, agents and models, knowledge bundle, objective source, and the general fields above with `experiment_type` `reactive_discovery` or `predictive_discovery`), `events.jsonl`, `result.json`, `candidates/`, `llm_calls.json` |
| Compare | training duration and throughput from `train_summary.json`; capability selection, per-capability usage, availability and execution cost (mean interpreter steps per step, all skills together; per-skill cost is not recorded) from `hybrid_telemetry.json` and the latest `hybrid_eval.jsonl` record. A value a run did not record is "not recorded", never 0 |
| Replays | `skillforge-replay/1`: executed actions, telemetry (`action_probs`, `value`, optional extra series), outcome and final-state digest; hybrid replays add `hybrid.selected`, `hybrid.available`, `hybrid.action_map`, `hybrid.manifest_hash` |

`skillforge.config.is_hybrid` is the single definition of a hybrid run, and `skillforge.config.with_optional_sections` the single place
where configurations saved before the `mask`, `hybrid` and `features` sections existed get their defaults, so older runs keep their hashes.

## Historical experiments

Readers are backward compatible: what a run recorded is shown, what it did not record is labelled "not recorded", and nothing is
retrained or reconstructed silently. The replay viewer's activity log (life lost, power pellet, ghost eaten, level complete, skill
selected) is derived by replaying the recorded actions in the browser engine, so it holds for old replays too; skill selection and
availability are shown only for replays that recorded them.

## Sharing

Everything is files; there is no server or database. JSON in every package is written with repository-relative paths (paths outside the
repository become `<outside the repository>/<file name>`), and every import checks a checksum manifest, accepts only known member names,
never overwrites, and never executes code or loads model files.

| What | How | Lands in |
|---|---|---|
| Configuration | commit `configs/experiments/<name>.json` | Experiments > Start from |
| Experiment (configuration, evaluation results, training metrics, replays; optional: per-episode evaluations, model checkpoints) | Library > experiment > Export experiment (`.skillforge.zip`) | Library > Experiments, source "imported" (`runs/_library/imported/`) |
| A hybrid experiment's manifest and capability sources | included in the experiment package by default (`capabilities/`) | shown on the imported experiment; inert, sources checked against the manifest hash |
| One capability with its evaluation and manifests | Library > Skills > Export skill | Library > Skills, "Imported, unverified" |
| A discovery run (records, events, results, objectives, candidates; optional: every LLM call) | Discovery > run > Export run (`.skillforge-discovery.zip`) | Discovery runs and Library > Skills, marked imported (`runs/_library/discovery/`) |

Inspecting an imported experiment is different from reproducing it (load its settings and train a new model) or resuming it (not supported).

## Replays recorded on this machine

`skillforge.replay record` (and the automatic replay after training) indexes new recordings in `pacman_gym/web/replays/index.local.json`.
That file and new replay files are git-ignored, so local recordings never show up as changes. `index.json` lists the bundled examples only.
To bundle a recording as an example, run `python -m lab.library freeze <replay>`, which writes the example sidecar and moves the entry into
`index.json`, then `git add -f` the replay file.

## Queues

Training, discovery and evaluation jobs each load every CPU core (discovery also the GPU), and training records its steps per second.
So by default only one of them runs at a time across the three queues; a queued job says what it waits for. Replay recording runs on its
own. `python -m lab.server --parallel` lets them run together.

## Launching

```
.\.venv\Scripts\python -m lab.server            # http://127.0.0.1:8002/  (--port N, --parallel)
.\.venv\Scripts\python pacman_gym\build.py --wasm   # once per checkout: the replay viewer's engine (pacman_gym/web/pacman_core.wasm)
.\.venv\Scripts\python pacman_gym\build.py      # native core with snapshot support, needed for predictive discovery
```

Browser checks (headless Edge or Chrome, a running Lab, nothing queued; they remove what they create):

```
node tests\workspace_browser_check.mjs "C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe" http://127.0.0.1:8002 <screenshot dir> [hybrid replay file]
node tests\lab_browser_check.mjs <browser> http://127.0.0.1:8002 <screenshot dir>
node tests\skills_browser_check.mjs <browser> http://127.0.0.1:8002 <screenshot dir>
```
