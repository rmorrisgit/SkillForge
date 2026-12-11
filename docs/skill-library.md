# Skill Library

The Lab's **Library** has two collections that share navigation, filters, badges, provenance wording and components:

| Collection | Page | Module | Source of truth |
|---|---|---|---|
| Experiments | `/library.html` | `lab/library.py` | `runs/<run>/`, bundled replays, imported packages (unchanged; see [experiment-library.md](experiment-library.md)) |
| Skills | `/skills.html` | `lab/skills.py` | discovery libraries, discovery runs, manifests, imported skill packages |

The Skills collection is **read-only**. It reads files discovery already wrote. It never executes, evaluates, registers, approves or re-optimizes anything, it imports no
`skillforge.discovery` or `skillforge.skills` code (so it works on a checkout of any branch), and it uses no database or dependency. The one write is importing an inert package (below).

## What is catalogued

Found by walking `runs/` (depth-limited, skipping checkpoints, monitor folders and the like): a directory with `library.json` and `skills/` is a **library**; one with `run.json` and `candidates/` is a **discovery run**;
`<library>/manifests/*.json` are **manifests**; `runs/_library/skills/<id>/` holds **imported** packages. Nothing is inferred from a directory name.

## Status comes from records

| Status | Rule (from the records) |
|---|---|
| Registered production skill | library record `status = accepted`, `origin = llm`, `provenance.provider = ollama` (the registration rule of [DISCOVERY.md](DISCOVERY.md)) |
| Registered, not production eligible | accepted record whose origin is `mock` or `fixture` |
| Hand-written diagnostic | record `origin = diagnostic`; never production |
| Accepted, not registered | candidate whose `candidate.json` outcome is `accepted` **and** whose `evaluation.json` says `accepted: true`, with no library holding its sha256 |
| Development-screened | outcome `screened_candidate` |
| Rejected | outcome `rejected` (a full evaluation failed) |
| Invalid | `unreliable`, `structural_invalid`, `malformed_response`, `declaration_invalid` |
| Duplicate | `duplicate`, `behaviour_duplicate` (hidden unless "show duplicates" or its chip is chosen) |
| Imported, unverified | an imported package, whatever it claims |
| Unclassified | contradictory or incomplete record (for example outcome accepted but the report disagrees) |

A registered skill and the candidate it came from are one entry (the candidate's history is reached from the skill). **Provenance class**: `diagnostic`, `pure_llm`, `llm_parameter_optimized`, `imported`; older refinement
candidates record no class and are labelled "pure_llm (inferred)" only when the run was an LLM run that predates parameter optimization. The Library works with zero production skills: it says so and lists everything else.

## Detail views (lazy, one request per tab)

| Tab | API | Content |
|---|---|---|
| Overview | `detail` | name, description, environment (and whether it was recorded or assumed), objective/situation/metric, API version, hashes (recomputed and compared), fingerprints, a static scan (helpers used, actions returned, declared parameters), provenance, registration, related entries, **what the record lacks** |
| Source | `source` | read-only highlighted source with line numbers, copy, download. Never executed |
| Evaluation | `evaluation` | the evaluation inspector (below) |
| Discovery history | `history`, `prompt` | workflow (independent sampling or refinement; critic only when one ran), run settings and budgets, curriculum objective and reply, proposal, candidate record, related candidates with source diffs, raw replies, LLM calls (prompts loaded on demand), timeline events, search counters, final outcome |
| Parameters | `parameters` | declarations, eligibility and skip reasons, default/selected values, every evaluated combination, sweep chart, before/after candidates, source diff |
| Experiments | `experiments` | hybrid runs that used the skill (matched by source hash), role, use during training |

Half-written artifacts (a truncated JSON, a call log still growing, a candidate without `skill.py`, a run without `result.json`) are reported as such and never fail the page.

## Evaluation inspector

`normalise_evaluation` turns any `evaluation.json` / library record into one format without rewriting files. Per requirement: label, category, raw name, measured value, op and threshold, pass/fail, stage, detail. Per stage:
`passed`, `failed`, `not reached` (an earlier stage failed, so it never ran) or `no record`; a failed stage and an unreached stage are drawn differently. The stage order comes from the mode (`global`, `specialist`,
`ppo_relative`); reports from before the protocol block existed get an **inferred** mode and say so. The header shows mode, protocol hash and version, evaluator version, evidence level and the reference policies.
`comparability()` lists why two reports are not the same measurement (environment, mode, protocol hash or version, evaluator version, references, objective). Game vocabulary (`pellet_advantage`, `survival`...) lives in
`ENVIRONMENTS["pacman"]["requirement_labels"]`; unknown requirements are humanised.

## Comparison

2 to 6 entries: status, provenance, objective, model, search, hashes, protocol, stages, failures, measured values, and a source diff against the first. Warnings are raised for different environments, objectives, protocol
hashes/versions, evaluator versions, references, unverified imports and identical sources. **Nothing is ranked**; when anything differs the page says the measurements are not the same evidence.

## Manifests and hybrid PPO

`manifests`/`manifest`: skills with versions, hashes and action indices, the primitive/skill action map, production flag and the reason, a check of each skill against its library record (a changed hash shows `MISMATCH`),
and the experiments that trained with it. **This page cannot build or edit one.** Manifests are frozen by `python -m skillforge.discovery library snapshot`
or by the Lab's **Capabilities** page (`/capabilities.html`, `lab/capabilities.py`), which calls that same snapshot code (registration and the production
flag are enforced there; there is no other approval path). See [capability-workflow.md](capability-workflow.md).

`experiment` (and the Experiments detail page in the Library): skills, manifest, per-skill selection share, availability, chosen-when-available, run lengths, re-selection (from `hybrid_telemetry.json`), usage at each evaluation
(`hybrid_eval.jsonl`) and, only when an analysis file under `runs/diagnostics/*/summary.json` records the same run (equal decisions, skill runs and skill steps), circumstance tables labelled as a replay analysis.
Missing telemetry shows as missing, never as zero. Hand-written diagnostics are labelled **positive controls, not discovered skills**, and every view says that use is not benefit.

## Sharing

Export (`/api/skills/export?id=`) writes `skillforge-skill-package/1`: `manifest.json` (sha256 and size of every member), `skill.json` (name, environment, objective, hash, status **as the exporter's claim**, protocol, provenance),
`skill.py`, and when present `evaluation.json`, `parameters.json`, `record.json` or `candidate.json`, `proposal.json`, `manifests/*.json`. Import validates like the experiment importer (allowed member names only, no traversal, absolute paths,
backslashes, symlinks or encrypted members, size limits enforced while reading, every checksum, JSON members parse), recomputes the source hash and compares it with the claim, stores the files byte for byte under
`runs/_library/skills/<name>/` through a temporary folder renamed into place (never overwriting; a clash gets `-2`), and writes `import.json`. The entry is always **Imported, unverified**: not executed, not accepted,
not registered, not in any manifest, whatever the package says. Text from packages is displayed as text only.

Whole capability libraries (every version, record and manifest, with the library's identity) travel as library packages
(`skillforge-library-package/1`; `library export` / `library import`, or the Capabilities page). Imported library versions stay unusable until
`library validate` re-evaluates them under their recorded protocol; see [capability-workflow.md](capability-workflow.md#sharing-libraries).

## Not implemented here

This page stays read-only: editing, registering, accepting or deleting skills, running or re-evaluating anything and comparing across environments are
not done here. Manifest building, hybrid training from a manifest, evaluating a capability against a PPO policy, refinement as new versions, library
packages, validation of imports and recovery are on the Capabilities page ([capability-workflow.md](capability-workflow.md)). A single-skill package
imported on this page stays inert; to use a teammate's capability, import their library package and validate it.
Recommendations are in [lab-architecture.md](lab-architecture.md).

## Tests and checks

`python -m unittest tests.test_skills` (synthetic worlds for every status and artifact state, HTTP routes on an ephemeral server, page wiring, and read-only checks of the real `runs/` when present; skipped on a fresh clone).
Browser check: `python -m lab.server --port 8013` then `node tests/skills_browser_check.mjs <msedge.exe or chrome.exe> http://127.0.0.1:8013 <screenshot dir>` (read-only: it queues nothing).
