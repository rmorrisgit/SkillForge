# Model Library (experiment catalogue)

The Lab's **Model Library** page (`/library.html`) and the **Example experiments** panel on the Training page read one catalogue,
`lab/library.py`. There is no database and no extra dependency. Skills have their own catalogue, the Skill Library ([skill-library.md](skill-library.md)).

## Collections

| Collection | Where it comes from | Notes |
|---|---|---|
| Bundled examples | `pacman_gym/web/replays/index.json` and the replay files, grouped by the run that produced them, plus the stored configuration in `configs/examples/<run>.json` and the original run's aggregate evaluation in `configs/examples/<run>.evaluation.json` | Read-only, with learning curves and checkpoint tables. No model weights, per-episode results or training logs. A fresh clone has none; a team adds them by committing them (see *Contributing a lightweight bundled example*). |
| Local experiments | Folders in `runs/` that hold a `config.json` | Found automatically, including runs started from the Lab (they appear while training). |
| Imported experiments | `runs/_library/imported/<id>/` | Created by importing a package. Never overwritten. |

`runs/` is git-ignored, so imported experiments and local runs are never committed.

## Configuration provenance and verification

Each experiment shows where its configuration came from, in priority order:

1. **Original configuration available**: the run's own `config.json` (or a copy of it bundled with an example).
2. **Complete bundled / exported configuration**.
3. **Reconstructed configuration**: replay metadata (`source`, `source.training`) combined with `configs/default.toml`.
   Every setting taken from the defaults is listed, never substituted silently.
4. **Partially reconstructed**: some settings could not be recovered (they are listed).

Whatever the source, the Lab recomputes `training_hash` and `eval_hash` with `skillforge.config` and compares them with
the stored hashes: *match*, *mismatch* (shown as **Configuration hash mismatch**) or *unverified* (no stored hash).
A matching training hash confirms the settings it covers (env, reward, ppo, policy, normalize, mask, training budget,
n_envs). It does not cover the seed, checkpoint frequency, evaluation frequency or logging, and it does not guarantee
identical weights or gameplay.

### Bundled evaluation of an example

`configs/examples/<run>.evaluation.json` (`skillforge-example-evaluation/1`, about 30 KB) is copied from the
original local run by `python -m lab.library freeze-evaluation runs/<run>`, using only their existing files:

- `train_summary.json` verbatim (wall time, throughput, first level clears, final evaluation),
- `eval_history.csv` verbatim (one row per evaluation: 200k, 400k, 600k, 800k, 1M and the final model),
- per-checkpoint, per-suite summaries from `evals.jsonl` (completion rate, score, pellets, deaths, stall metrics...). The
  per-episode lists that make `evals.jsonl` about 150 KB are left out,
- size and sha256 of the five source files, and what was omitted.

Freezing refuses runs whose stored hashes do not match their configuration, evaluation records with other hashes, histories
that disagree with the records, and it never overwrites. The Library re-checks each record's hashes against the example's
configuration and ignores (and reports) an inconsistent file. A test compares the bundled data with the local runs when they are present.

With it, a clone can plot the original learning curves, read the checkpoint table, and compare the examples with each other
and with local runs (when their `eval_hash` matches) without any model weights.

**Aggregate evaluation versus a replay.** The curves, the final-results table and the checkpoint table are aggregates over all
test games of a suite (30 for `sto_fixed` and `det_noop30`). A replay is one selected episode, often the best of those games, so
its score can be far above the checkpoint's average. The detail page shows the aggregate for the replay's checkpoint next to each replay and labels it "not this episode".

### Configuration of a bundled example

An example ships its complete stored configuration (`configs/examples/<run>.json`) rather than relying on today's defaults, because some
settings, such as `train.checkpoint_freq`, are in no hash. `python -m lab.library check` re-verifies every bundled example.

## What a new replay records

`python -m skillforge.replay record runs/<run> ...` (and the Lab's *Replay › Record replay*) now embed the experiment in the replay
JSON as `experiment` (schema `skillforge-replay-experiment/1`, about 6 KB). The replay format is still
`skillforge-replay/1`: the browser viewer, `replay.mjs` and older tools ignore the extra field, and replays without it
(recorded before this field existed) still play, verify and appear in the Library ("legacy replay").

Everything is read from the run's own files, nothing is reconstructed or re-evaluated:

| Field | Source |
|---|---|
| `config` (complete resolved configuration), `config_source` (path + sha256 of `config.json`) | `config.json` |
| `hashes`: stored `training`/`evaluation`, recomputed ones, `match` | `meta.json` + `skillforge.config` |
| `training`: `requested_budget`, `trained_timesteps`, `checkpoint` (`"final"` or the timestep), `checkpoint_timesteps`, `checkpoint_freq`, `n_envs`, `complete` | `config.json`, `train_summary.json`, the loaded model |
| `policy`: algorithm, observation (`features_v2`), action mask, action names; `reward`: objective and weights | configuration and the environment's describer |
| `provenance`: git commit/dirty, Python and package versions, native library hash, start time | selected `meta.json` keys |
| `evaluation.aggregate`: headline numbers of the evaluation `evals.jsonl` already holds for this checkpoint (or `aggregate_unavailable` with the reason, e.g. no evaluation at that step) | `evals.jsonl` |
| `artifacts`: size and sha256 of `config.json`, `meta.json`, `train_summary.json`, `eval_history.csv`, `evals.jsonl` and of the model or checkpoint file | the run folder |
| `engine`, `config_schema` | environment id, frame skip, episode limit, engine source and native library hashes; which configuration sections this version does not know |
| `extensions` | caller supplied (see below); filled automatically for hybrid runs |

"Requested" and "trained" are separate on purpose: a finished run trains `1,001,472` steps for a `1,000,000`-step budget,
and a checkpoint replay has trained fewer steps than requested. Large things are only referenced (path, size, sha256).
The Library shows the references under *Artifacts and references*; an export always carries the configuration, summaries,
`eval_history.csv`, replays (with their embedded record) and hashes, and can add `evals.jsonl` and model weights as options.

**Validation.** `record` checks the embedded record against the rest of the replay (recomputed hashes equal the stored ones
and `source.*`, seed, objective, mask, evaluation suite, frame skip, budgets and checkpoint identity agree, provenance is
flat scalars, size limit), re-simulates the written file on the engine, deletes the file and exits non-zero if either
fails, adds it to the replay index, and confirms the Library lists it. `python -m skillforge.replay verify` runs the same
metadata check (`metadata: ...` problems) next to the existing integrity check. The Library validates embedded records
too and does not trust one that fails: it falls back to the stored or reconstructed configuration and shows the problems.

**Where a replay appears.** A replay whose run exists in `runs/` is listed under that local experiment. A replay of a run that
is not here (for example one a teammate committed) is a replay-only entry built from its embedded configuration, shown
as a bundled example with "Complete bundled configuration" status and usable for *Load settings*. So a new example only
needs the replay and its index entry; `lab.library freeze` is only needed to store a configuration for older replays.

**Hybrid runs.** If the run's configuration has a `hybrid` section or its `meta.json` has hybrid provenance, `extensions.hybrid`
(configuration, `features`, provenance and file references) and `extensions.skills` (`manifest_ref` with the manifest path and
`manifest_hash`, the skills with their sha256, the action map, and a `usage_telemetry` reference to `hybrid_telemetry.json`) are copied
from those files; nothing is generated, and the skill manifest file itself is referenced, not embedded. The recorder on this
branch refuses to *play* such a run (see "Hybrid runs and other branches" below); a branch that can play it calls
`replay_from_episode(..., extensions=..., extra_telemetry=...)`.

**Other experiment kinds.** `extensions` is an open namespace and `telemetry` accepts further per-step series
(`record(..., extensions=..., extra_telemetry=...)`; every series needs one value per action, checked by `verify`).
Reserved for hybrid PPO: `extensions["skills"] = {"manifest": {...}` or `"manifest_ref": {"file", "sha256"}`,
`"usage_telemetry": {"series": "<telemetry key>"}}`; a named series must exist. Environments register a describer in
`skillforge/experiment_meta.py` (`DESCRIBERS`) for their observation and actions, as the Library does in `ENVIRONMENTS`.

## Automatic replay after training

The Lab's training form has **Automatically save replay after training** (ticked by default; it is not part of the training command or
any hash). When a queued run finishes successfully (exit code 0, `model.zip` present) the training queue adds **one** job to the
separate replay queue:

```
python -m skillforge.replay record runs/<run> --suite <suite> --select auto --auto-title
```

- **Model:** the final model only. No checkpoint is recorded automatically.
- **Suite:** `sto_fixed` (the Lab's usual) if the run has it, else `det_noop30`, `det_fixed`, else the suite with the most games.
- **Episode (`--select auto`):** a level-completing episode if the suite has one (the fastest first clear, earliest on ties), otherwise
  the episode with the most pellets (levels cleared x 244 + pellets of the last level). `source.selected_by` records what it resolved
  to (`auto:cleared` or `auto:max_pellets`).
- **Metadata:** the replay embeds the run's complete configuration, provenance, hashes, budgets and checkpoint identity like any
  recording, is validated by re-simulation before it is indexed, and is added to `pacman_gym/web/replays/index.json`, so it is
  listed under the run in the Library (and in the replay viewer) at once.
- **Title and file name** are unique: `<run> | seed N | 1,001,472 steps (final model) | sto_fixed ep 6 | <result>` (a repeated title gets
  ` (2)`...) and `<run>_final_<suite>_<episode>.json` (a taken name gets `_2`...). Replays are never overwritten.
- **Queue:** the finished entry gets a **Watch replay** link as soon as the recording is done; while it runs the entry says so.
- **Separation:** the recording is its own job (own log, own status, replay queue). If it fails, the training entry stays *done*, shows
  "Training finished successfully, but the automatic replay was not saved (reason)", and a replay can still be recorded by hand under
  *Replay › Record replay*. Training that failed or was stopped records nothing. The recorder runs after, and concurrently with, the next
  queued training run, so a long queue may slow both a little; it plays one evaluation suite and does not train or re-evaluate.
- It changes no PPO behaviour, uses no new dependency and no LLM.

## Configurations from another SkillForge version

A run trained by a different SkillForge version can store configuration sections this version does not hash (`experiment_meta.unsupported_sections`).
Its stored training hash then differs for a reason that is not a wrong configuration, so the Library reports it as **Unsupported configuration schema**:
the sections are named, the training hash is "not comparable", and the evaluation hash is still verified. A mismatch of an ordinary configuration, or of
the evaluation hash, is still a mismatch. For such experiments *Load settings*, *Retrain*, *Record replay* and *Evaluate* are disabled with the reason
(the training form cannot reproduce the configuration), while the configuration, the evaluation history, any hybrid configuration (manifest, manifest
hash, skill ids, versions and sha256, action map, API version, steps per selection) and the hybrid files (`hybrid_eval.jsonl`, `hybrid_telemetry.json`,
listed as optional export items) stay visible and exportable. Hybrid runs of this version are ordinary experiments.

## Retraining

**Load settings** fills the training form from the stored configuration and never queues anything. It starts a new
model from scratch; resuming a trained model is a different operation. Settings the form has no field for are added as
`--set` lines, so the result does not depend on the current defaults.

For a checkpoint replay there are two budgets, shown separately: the *original training budget* (reproduces the
experiment's settings and training hash) and *train a new model for the checkpoint timestep* (for example 600,000 steps
for a replay of the 600k checkpoint). The second is a different experiment with a different hash, not a reproduction of the
checkpoint. Replays of final models record the steps actually taken (1,001,472), which is a rollout-rounded 1,000,000.

## Sharing

**Export** (Library, experiment detail) downloads `<name>.skillforge.zip` (`skillforge-experiment-package/1`):

```
manifest.json        file list with sha256 and sizes
experiment.json      name, environment, algorithm, configuration source, hashes, origin
config.json          the complete resolved configuration
meta.json            commit, package versions, hashes (when known)
train_summary.json, eval_history.csv, evals.jsonl      when the run has them
replays/*.json       associated replays
model.zip, checkpoints/model_<N>_steps.zip             only if "include model weights" is ticked
```

**Import** (Library, *Import experiment...*) validates the package and stores it as a new imported experiment.

- Only the files above are accepted. Path traversal, absolute or drive paths, backslashes, symbolic links, encrypted
  members, unknown files and duplicates are rejected, as are packages over the size limits (256 MiB package, 512 MiB
  unpacked, 200 files, per-file limits). Sizes are enforced while reading, not taken from the headers.
- Every file must match the checksum in `manifest.json`. JSON, CSV and replays are parsed and shape-checked.
- Files are written under names the Lab chooses, into a temporary folder that is renamed into place, so a failed import
  leaves nothing behind. An existing experiment is never overwritten; a name clash gets a `-2`, `-3`... suffix.
- The package's `experiment.json`, `config.json` and `meta.json` are kept byte for byte; import details go in `import.json`.
- Nothing from a package is executed, no model is loaded and no training starts. Imported model weights are stored but
  model-based actions stay disabled for them. Text from packages is displayed as text only.
- Hashes are recomputed from the imported configuration; a tampered configuration shows as a hash mismatch.

## Contributing a lightweight bundled example

0. Optionally bundle the run's evaluation for learning curves without weights: `python -m lab.library freeze-evaluation runs/<run>`
   (about 30 KB; needs the finished run's `evals.jsonl`).
1. Record a replay from your run: `python -m skillforge.replay record runs/<run> --suite det_noop30 --select cleared --title "..."`.
   It lands in `pacman_gym/web/replays/` and `index.json` (about 65 KB) with the run's configuration, provenance and hashes
   embedded and validated. That is enough for it to appear in the Library on any machine.
2. Only for replays recorded before the metadata existed, or if you want a stored sidecar: freeze its configuration (prefer the original `config.json`):
   `python -m lab.library freeze pacman_gym/web/replays/<file>.json --original-config runs/<run>/config.json --meta runs/<run>/meta.json`
   This writes `configs/examples/<run>.json` and refuses to write if the configuration's hashes do not match the replay's.
   Without the run folder, omit `--original-config` and pass `--budget <original training budget>` to reconstruct.
3. Run `python -m lab.library check` and `python -m unittest tests.test_library`. The tests build their own synthetic examples
   (`tests/example_fixtures.py`), so they do not depend on which examples are bundled.
4. Commit only the replay, the index entry and the small `configs/examples/<run>.json`. Do not commit run folders, models
   or checkpoints.

## Other environments and skills

Skills have their own collection next to the experiments: see [skill-library.md](skill-library.md) (catalogue, evaluation inspector, history, parameters, comparison, manifests, hybrid connections, sharing) and [lab-architecture.md](lab-architecture.md) (what is environment-independent and how a second environment would plug in). Still not implemented here:

Entries keep environment-independent information at the top level (id, algorithm, configuration, budget, seed,
hashes, evaluation history, artifact manifest, provenance). Game-specific vocabulary (reward terms, observation,
actions, replay format, metrics) sits in `ENVIRONMENTS` in `lab/library.py`, keyed by `entry["environment"]`. A new
environment such as Tetris needs an `ENVIRONMENTS` entry plus its own replay and metric renderers on the pages. Future
collections (skill manifests and source, candidate revisions, acceptance reports, optimisation history, hybrid PPO runs,
skill usage telemetry) can be added as further artifact kinds in the artifact manifest and new sources next to
bundled/local/imported; the discovery workflow itself was not touched.

## Limitations

- Bundled examples have the original run's aggregate evaluation but no training log (`progress.csv`), per-episode results,
  checkpoints or weights; replays recorded now also carry the aggregate evaluation of their checkpoint when `evals.jsonl` had one.
- Configurations from another SkillForge version are inspected, compared and exported but not retrained, evaluated or replayed.
- Replays recorded before the embedded experiment record are not rewritten; they stay legacy (their configurations come from `configs/examples/`).
- `training_hash` does not cover `checkpoint_freq`; bundled examples carry the original values, recorded in their files.
- Imported model weights are inert; there is no "promote to local run" step.
- A local run is listed only if its folder has a parseable `config.json`.
- Replays are not re-simulated by the library (use `python -m skillforge.replay verify`); the viewer verifies in WASM.
