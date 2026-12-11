# Lab architecture: what is environment-independent, what needs an adapter, what is Pac-Man

This is an assessment of the Lab as it is, plus the extension points a second environment would use. Only Pac-Man exists; nothing here creates, simulates or hints at another environment, and the
Lab offers Pac-Man only. It covers `lab/`, `skillforge/experiment_meta.py` and the replay viewer; the framework side (`skillforge/adapters/`, `skillforge/skills/`) is described in [ARCHITECTURE.md](ARCHITECTURE.md).
The Lab reads discovery and skill artifacts from disk rather than importing the discovery code.

## Environment registries that exist today (and the rule: do not add another)

| Where | Keyed by | Holds | Used by |
|---|---|---|---|
| `lab/library.py` `ENVIRONMENTS` | environment id | label, reward terms, observation, action labels, replay format, metrics; **now also** `skill_api` (version, entry, helper names), `situations`, `requirement_labels` | Experiment Library, Skill Library, `/api/library` |
| `skillforge/experiment_meta.py` `DESCRIBERS` | environment id | function describing a run's observation, actions, reward | replay recorder, embedded experiment record |
| `skillforge/adapters/` `base.py`, `pacman.py` | `discovery.environment` | skill API doc and runtime, primitive actions, knowledge directory, vocabulary, environment construction, raw observation | discovery workflow |

These are three lookups for three audiences (UI vocabulary, run description, discovery code), not three competing definitions of an environment. The existing metadata and adapter interfaces are enough for the Skill
Library: it needed only five new keys in `ENVIRONMENTS`. A future change should make `ENVIRONMENTS[id]` the single entry the UI reads and let it point at the describer and adapter by name, instead of adding a fourth table.

## Classification

| Component | Class | Why, and what is Pac-Man today |
|---|---|---|
| Experiment catalogue, filters, tabs, export/import packaging, artifact manifest, hashes (`library.py`, `library.js`) | Independent | entries carry id, algorithm, config, budget, seed, hashes, evaluation history; vocabulary is looked up in `ENVIRONMENTS`. `entry["environment"]` is hard-set to `"pacman"` in `_header` |
| Configuration inspector and hash verification | Reusable with an adapter | `skillforge.config` hashes env/reward/ppo/policy/normalize/mask; the section list and reward terms are Pac-Man's (`REWARD_TERMS`) |
| Hyperparameters, seeds, budgets, `--set` plumbing, training queue (`server.py` `Worker`, `Job`) | Independent | generic subprocess queue over `python -m skillforge.train`; names `skillforge.train`, `runs/<name>` |
| Training launcher form and presets (`lab.js`, `/api/info`) | Reusable with an adapter | form layout is generic; objectives (`score`, `speedrun`, `balanced`), reward weights and `env.noop_max` come from `INFO` built from `skillforge.config` |
| Compare page, learning curves (`compare.js`, `charts.js`) | Independent chart code; metrics need an adapter | `charts.js` has no game words; `METRICS` in `common.js` (completion rate, first-level pellet fraction, levels cleared) is Pac-Man and should come from `ENVIRONMENTS[...]["metrics"]` |
| Evaluation history and suites (`det_fixed`, `sto_fixed`, `det_noop30`) | Environment-specific | suite names and `noop` starts are Pac-Man's evaluation protocol |
| Skill Library, catalogue, status, provenance, history, parameters, comparison, sharing (`skills.py`, `skills.js`) | Independent | reads discovery artifacts; no game vocabulary outside `ENVIRONMENTS` (a test enforces it) |
| Evaluation inspector (`normalise_evaluation`, `renderEvaluation`) | Independent with environment labels | stages, thresholds and comparability are generic; requirement labels come from the environment's metadata |
| Source viewer, diff, sweep chart, usage bars (`skillview.js`) | Independent | helper names highlighted come from the skill API metadata |
| Manifest inspection | Reusable with an adapter | action map uses the manifest's own `primitive_actions`; the environment is **not recorded** in manifests (shown as assumed) |
| Hybrid telemetry display | Independent | selection, availability, commitment come from `hybrid_telemetry.json`; circumstance bins (danger distance, level progress) are analysis outputs of Pac-Man |
| Runs page (`runs.html`, `runs.js`, `training.js`, `heatoverlay.js`, `deaths.mjs`) | Mixed | job monitor, progress, timesteps, throughput, run selection, action probabilities, playback controls and training statistics: generic. `drawMaze`, `drawBoard`, `TILE`, `MAZE_W/H`, `MAZE_TOP`, ghost and Pac-Man sprites, the heatmap overlay and the death analysis: Pac-Man |
| Replay viewer (`pacman_gym/web/`) and `skillforge-replay/1` | Environment-specific | replays hold raw Pac-Man observations and re-simulate on the WASM engine; the envelope (`source`, `experiment`, `telemetry`) is generic |
| Artifact export/import | Independent | zip with checksummed members; member whitelist is per kind |
| Native engine, `envs.py`, `features.py`, `masking.py` | Environment-specific | |

## Extension points (the lightweight contract)

A new environment would supply, through `ENVIRONMENTS[id]` (and the existing describer and adapter), and nothing else in the shared UI would change:

| Needs | Where it goes today |
|---|---|
| Identity and version | `label`, plus an `engine` block (already in the replay record) |
| Reward objectives and terms, configuration fields and defaults | `reward_terms`; the launcher's `INFO` (today built in `server.py` from `skillforge.config`; becomes `adapter.config_schema()`) |
| Metric definitions and units | `metrics` (names only today; add label, unit, format, range; replaces `METRICS` in `common.js`) |
| Observation and action labels | `observation`, `actions`, `DESCRIBERS` |
| Skill API and capabilities | `skill_api` (version, entry signature, return convention, helper names, doc path) |
| Situation definitions | `situations`; objectives come from the discovery adapter vocabulary |
| Requirement and stage labels | `requirement_labels`, `stage_labels` |
| Replay format and gameplay renderer | `replay_format` plus a renderer module (below) |

The shared UI already understands experiments, algorithms, configurations, hyperparameters, seeds, budgets, metrics, skills, evaluation protocols, artifacts and provenance as data; none of them is a Pac-Man concept.

## Environment selection (design only)

Today the Lab has no selector and `entry["environment"]` is constant; Pac-Man stays the only choice. When a second real environment exists a selector would set one value, `env`, in the page state and in every `/api/...` call
(`?env=`), and that value would pick: the launcher's fields and presets (`INFO`), the reward terms, which experiments and skills are listed (`entry.environment`), which metrics and requirement labels are used, action labels,
and the renderer. The shared PPO settings, queue, chart code and statistical comparisons stay the same. Skills and experiments of different environments are never listed together unless the user clears the filter, and the
comparison view already warns when environments differ. The Skill Library's `environment` filter and the `environment_source` field (`recorded` or `assumed`) are the first part of this; older runs and manifests do not record an
environment, so the catalogue marks it assumed rather than guessing.

## Runs page and replay viewer

Reusable concepts are already separate in code: progress, timesteps, throughput, run selection, action-probability bars, playback controls and learning curves (`runs.js`, `training.js`, `charts.js`). The Pac-Man parts are
`drawMaze`/`drawBoard`, the geometry constants, `DIR_ANGLE`, ghost states and the decoding of the raw observation. The smallest sufficient change is a renderer interface that the page looks up by `entry.environment`:

```js
renderers[env] = { size(): {w, h}, draw(ctx, state, scale), describe(state): [[label, value]], actions: [...], decode(replayFrame): state }
```

`runs.js` would call `renderers[env].draw` where it calls `drawBoard` now, and take action labels from the registry. The replay viewer needs the same plus a re-simulation hook (`verify`) because replays are checked on the
engine. This was **not** implemented: the working Pac-Man renderer and replay code were not touched, and a one-implementation interface would be speculative.

## Remaining Pac-Man dependencies (found, not changed)

- `lab/library.py` `_header`: `"environment": "pacman"`; `REWARD_TERMS`; the evaluation suite names; `budget_options` assume speedrun-style budgets.
- `lab/server.py`: the training command (`python -m skillforge.train`), `REWARD_TERMS`/presets in `/api/info`, replay recording (`skillforge.replay`), `auto_replay_suite` suite names, `run_info` metrics.
- `lab/static/common.js` `METRICS`, `SUITE_HELP`; `compare.js` metric charts; `library.js` experiment detail (reward weights table, `first_level_*`).
- `lab/static/runs.js`, `heatoverlay.js` and `deaths.mjs` rendering and observation decoding; `pacman_gym/web/` viewer.
- `skills.py` is game-free by test; it relies on `ENVIRONMENTS["pacman"]` for helper names, requirement labels and situations.
- Manifests do not record an environment, and library records do not either (the run does, for newer runs).

## Recommendations

1. **Registry**: make `ENVIRONMENTS[id]` the single UI entry and have it name the describer and adapter; give it `metrics` with label, unit and format, and move `METRICS`/`SUITE_HELP` out of `common.js`.
2. **Record the environment** in library records, candidate records and manifests when they are written (a field, not a schema change), so the catalogue stops assuming it.
3. **Skills**: the training form's capability-set picker exists (Training > Policy and capabilities); keep it the only path from registered skills to a hybrid run.
   Add an environment-independent status field to `record.json` (`registration.status`) so the Library does not recompute it from `origin` and `provider`.
4. **Hybrid PPO**: write per-circumstance selection tables during evaluation (the Library today only displays analysis files, labelled as replays); record the telemetry of each evaluation with the checkpoint hash;
   keep the display rule that frequent use is not evidence of benefit, and add paired no-skill and decoy runs to the comparison view when they exist.
5. **Evaluation**: record `stages_expected` in each report so "never reached" does not depend on the mode table in the viewer.
6. **Runs page and replay viewer**: introduce the renderer interface above when the second renderer is written, not before.
7. **Sharing**: a skill package could carry the discovery history of its candidate (calls, events) when the exporter chooses to, with the same checksums and inert import.
