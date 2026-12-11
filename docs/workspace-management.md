# Workspace management: archiving, restoring and deleting discovery history

Discovery leaves many runs and candidates behind (rejected, invalid, duplicate, screened). The workspace tools let you clear them out of the
Skill Catalogue, the Discovery page and the Capabilities page without losing anything that a registered capability, a trained model, a replay or a
recorded result depends on. The code is in `lab/workspace.py`; the Lab uses it through `/api/workspace/*`, and `python -m lab.workspace` offers the
same operations on the command line.

## What can be changed

| Id | What | Where |
|---|---|---|
| `run:<path>` | a discovery run directory (`run.json` + `candidates/`) | `runs/<library>/discovery/<run_id>` (path relative to `runs/`) |
| `cand:<run>:<name>` | one candidate of a run (the catalogue's id) | `<run>/candidates/<name>` |
| `imp:<name>` | an imported, inert skill package | `runs/_library/skills/<name>` |
| `arch:<archive_id>[:<n>]` | an archive, or one item of it | `runs/_archive/workspace/<archive_id>/` |

Registered capability versions (`lib:...`) can be named in a selection but are always skipped. Training runs, models, checkpoints, replays, libraries,
manifests, protocols, ledgers, evidence files, configs, knowledge bundles and docs are never targets. They are only read to find dependencies.

## Protection

Protection is computed from the files at every preview, and again when a change is applied. The preview shows each protected item with its reasons
and the file that caused each one.

* **registered**: every registered capability version, including human references and diagnostic controls.
* **capability provenance**: the discovery run a registered version came from (`provenance.run_id`, `discovery_run_dir`, `screening_run_dir`,
  `candidate_dir`, `confirmed_by_report`, `lineage.refinement_run`), and its base candidate.
* **source used elsewhere**: a candidate or package whose source sha256 appears outside discovery runs: in a manifest, a library record, a trained
  model's `meta.json`, a replay, a diagnostic result, or any other record under `runs/`.
* **referenced by a record**: a run whose id is named in `configs/`, `knowledge/`, `docs/`, a README, a replay, a protocol, ledger or evidence file, a
  training run, a diagnostic result, a library record, or another discovery run's `run.json` or `result.json`.
* **diagnostic**: discovery runs of diagnostic experiments (under `runs/diagnostics/`).
* **active**: named by a queued or running Lab job; no `result.json` and written within the last 30 minutes; or inside a library whose lock is held.
* **part of a protected run**: every candidate of a protected run (the run is one piece of evidence).

A reference from a file that is itself part of the selection does not count, so two runs that only cite each other can be archived together.
Discovery runs' own logs (`events.jsonl`, `llm_calls.json`) and the curriculum's `attempts.jsonl` are not treated as references.

## Preview, then apply

Every change starts with a preview. The preview lists the items that would change, the protected items that would be skipped and why, every affected
file, entry counts by kind and status, disk usage, and a **plan id**. Applying a change needs that plan id. If anything changed since the preview
(files, sizes, modification times or protection), the change is refused and you need to preview again.

* **Archive** (reversible) moves each item to `runs/_archive/workspace/<archive_id>/files/<original path>` and writes `archive.json`. The record
  holds the original paths, sizes, your note, and the catalogue rows at archive time. The catalogue and the Discovery and Capabilities pages skip
  `runs/_archive`, so archived items disappear from them and are listed on the **Archived** tab of Library › Skills. Archiving never deletes
  anything.
* **Restore** moves archived items back to exactly where they were. It refuses when the original path is occupied again, or when a candidate's run is
  no longer in the workspace (restore the run first).
* **Delete permanently** removes unprotected live items or archived items. It needs the plan id and the typed phrase `DELETE <n>`. Every deletion is
  recorded in `runs/_archive/workspace/deletions.jsonl`, and a deleted archive item stays listed in its `archive.json` as `deleted`.

On Windows, an item whose archived path would exceed 259 characters is skipped with a reason.

## In the Lab

* **Library › Skills**: use **Manage workspace…** to tick entries, or *Select all shown* after filtering by status chips, origin, discovery run, age and
  protection. Then use **Preview archive…** or **Preview permanent delete…**. The **Archived** tab lists every archive with its items and catalogue
  entries, with *Restore* and *Delete…* buttons. `skills.html?manage=1` and `skills.html?tab=archived` open these directly.
* **Discovery**: on the run list, tick *all runs* to list every run (not only the newest 60), then use **Manage…** to see each run's size and
  protection and to select runs (*Select all unprotected*) for an archive or delete preview. **Clear finished** in the queue panel forgets the
  finished discovery jobs. Under Advanced settings, *Start a fresh discovery library* creates an empty library and makes it the run's target library.
* **Capabilities**: use *Start a fresh library* to create a new, empty library with its own identity.
* **Runs**: the Jobs panel has one *Clear …* button per queue with finished entries (training, discovery, evaluation, replay, heatmap, run replays).

Clearing a queue only removes finished jobs from the Lab's in-memory queue. Run folders, results and `lab/logs/*.log` stay. `POST /api/clear` with
no body still clears every jobs-API queue, as before. `{"queues": ["discovery"], "statuses": ["done"]}` narrows it.

## On the command line

```
python -m lab.workspace inventory                               # runs, entries, protection, disk usage, archives
python -m lab.workspace preview archive --status duplicate invalid --older-than 30
python -m lab.workspace archive --status duplicate invalid --older-than 30 --note "old duplicates" --apply
python -m lab.workspace archive --run pd_failure/discovery/20261210-093546-f53a90 --apply
python -m lab.workspace archive --runs --unprotected --origin llm --older-than 60      # whole runs; preview only without --apply
python -m lab.workspace archives
python -m lab.workspace restore --archive 20261210-150609-fb80ee --apply              # or <archive_id>:<n> for one item
python -m lab.workspace preview delete --archive 20261210-150609-fb80ee
python -m lab.workspace delete --archive 20261210-150609-fb80ee --plan <plan id> --confirm "DELETE 3"
python -m lab.workspace fresh-library disc_2027_a
python -m lab.workspace clear-queue --queue discovery train                            # asks the running Lab
```

Every command without `--apply` (or, for `delete`, without `--plan` and `--confirm`) only prints the preview. The CLI asks a Lab server on
`http://127.0.0.1:8002` (`--lab URL`, or `--no-lab`) for its queued and running jobs. If no Lab answers, it says so, and runs written within the last
30 minutes without a result stay protected. `--json` prints machine-readable output.

## Hiding history and focusing the workspace (nothing moves)

Protected runs cannot be archived, but they can be **hidden** from the active workspace. The view is one file,
`runs/_lab/workspace_view.json`, listing the hidden ids and an optional focused library. Hiding never moves, changes or deletes a file, and it never
changes protection. It only decides what the Lab shows by default.

* Discovery runs, candidates and imported packages can be hidden. A candidate of a hidden run is hidden with it. Registered capability versions are
  never hidden, not even with their discovery run; focus on another library instead.
* **Library › Skills**: *Manage workspace…*, tick entries, then *Hide from workspace* or *Unhide*. *Show hidden* lists them again, marked "hidden".
* **Discovery**: *Manage…*, *Select all shown* (protected runs included), then *Hide from workspace*. Use *Show hidden* to list them again.
* **Focus**: *Focus workspace here* on a Capabilities library card (or `python -m lab.workspace focus <library>`). The catalogue, the Discovery run
  list and the Capabilities page then show that library only. *Show everything* lifts the filter for the page, and *Clear focus* ends the focus.
  New discovery runs on the Discovery page target the focused library.
* **A fresh, filtered workspace**: the *Start a fresh library* forms (Discovery and Capabilities) create an empty library and focus the workspace on
  it by default. That gives you a clean workspace without archiving or deleting anything.

```
python -m lab.workspace hide --runs --older-than 30 --note "2026 campaigns"     # protected runs included; files untouched
python -m lab.workspace unhide --all
python -m lab.workspace fresh-library disc_2027_a --focus
python -m lab.workspace focus --clear
python -m lab.workspace view
```

## Combining capabilities from several libraries

On the Capabilities page, tick versions from any libraries, then use *Combine versions from several libraries*. Each version is adopted into one
target library through `skillforge.skills.portable.adopt`: it is registered there with its own accepted report, re-checked by the target, and with
`lineage.imported_from` naming the original identity. Optionally a manifest of the combination is frozen. The default target is a new library, so no
existing library changes. A version whose source is already in the target is reused rather than registered twice. When the target already has a
capability of the same name, the adopted implementation becomes its next version (a manifest can pin both). If the target refuses that, for
example because it was accepted under a different protocol, the combination stops with that reason. Reactive and predictive versions
are not combined, and an imported (unvalidated) library is not a target. Source versions and manifests are only read. A source library that has no
identity yet gets its write-once `library_id.json`, as on its first registration, snapshot or export, so the lineage names it.

## A fresh library

`fresh-library` (and the Lab forms) create `runs/<name>/` containing `library.json` (empty), `library_id.json` (a new identity) and `skills/`. A
discovery run that targets it starts with no capabilities and no attempt history, so the curriculum does not see the old library's attempts.
Nothing else is changed, and an existing folder is never overwritten.

## Discovery page: approaches, knowledge and configurations

The Discovery form offers the six approaches, and the server refuses any input that does not belong to the chosen one:

| Approach | What the agents receive | Command |
|---|---|---|
| Fully autonomous | the knowledge bundle only | `run` |
| Failure-driven | a trajectory evidence file from a trained PPO policy | `--set discovery.evidence=… --set discovery.objective_policy="evidence"` |
| Knowledge-guided | a research-findings file (and optionally a research bundle) | `--research FILE` |
| Human-directed objective | one fixed objective | `--objective-file FILE` |
| Objective catalogue | the catalogue's human objective statements, in file order | `--set discovery.objective_policy="catalogue" [--set discovery.objective_catalogue=DIR]` |
| Combined | a fixed objective plus human research (K3R/KP3R and/or a research file) | `--objective-file FILE [--research FILE]` |

* **Knowledge bundles** are listed only for the matching capability type: K0–K3R for reactive, KP, KP3 and KP3R for predictive. The research bundles
  (K3R, KP3R) are offered only for the knowledge-guided and combined approaches. Each bundle shows a one-line description.
* **Configurations** (`configs/discovery*.toml`) are listed per capability type, each with a description of its acceptance protocol.
* **Objective files and catalogues** are listed only when they fit the configuration's objective vocabulary: the strategic predictive protocol uses
  its own tables. The server re-checks every objective with the same parser the curriculum agent's replies go through.
* *Objectives per run* (`discovery.max_objectives`) applies to the approaches that can pursue several objectives. *Runtime repair* applies to
  independent sampling. An optional *frozen protocol file* (`--protocol`, reactive protocols only) is checked against the form's settings, so a run
  that the CLI would refuse is not queued.
* The command shown under the form is the one that is queued: the preset as `--config` (omitted for `configs/discovery.toml`), one `--set` per
  setting that differs from the preset, then the approach's input files.
