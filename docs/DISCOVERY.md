# Skill discovery

LLM agents propose, write and critique single-step gameplay skills. Ordinary software validates and measures them and
decides acceptance. A PPO agent (not part of this change) will later learn when to use accepted skills.
Status of each part is listed in [Status](#status).

## Architecture

```mermaid
flowchart LR
  subgraph LLM agents via CrewAI
    C[Curriculum agent]
    P[Programmer agent]
    K[Critic agent]
  end
  subgraph Deterministic Python
    W[Workflow: budgets, retries, termination]
    V[Validator: restricted language]
    E[Evaluator: dev + held-out states + gameplay]
    L[(Skill library: files)]
    R[Skill runtime: interpreter]
  end
  W -->|context| C -->|objective JSON| W
  W -->|objective, feedback| P -->|code + metadata| W
  W --> V --> E
  E --> R
  E -->|report| W
  W -->|report| K -->|advice| W
  W -->|only if report.accepted| L
  L -->|frozen manifest| H[Future hybrid PPO]
```

Only the workflow talks to the agents, and only the evaluator's report can lead to registration. The critic's advice goes
to the programmer; it never reaches the acceptance decision. PPO stays independent of CrewAI and of any LLM.

## Modules

```
skillforge/skills/          no LLM, no CrewAI; needs numpy only
  maze.py      maze graph, BFS, tunnel handling
  lang.py      restricted skill language: validator + interpreter + limits
  api.py       build_state(raw_obs): the read-only state skills see
  helpers.py   names skills can call: constants, built-ins, maze helpers
  runtime.py   compile_skill(), SkillResult, source hashing
  library.py   versioned library, attempts log, frozen manifests
  hybrid.py    5 primitive + N skill action space, masks, resolution
  fixtures.py  handwritten TEST fixtures (never discoveries)
skillforge/discovery/       LLM side
  config.py    configs/discovery.toml + --set, per-agent settings
  llm.py       Ollama provider, mock provider, call recorder
  schemas.py   structured agent outputs and their validation
  scenarios.py scenario collection and one-step geometric metrics
  evaluator.py validation, behavioural evaluation, acceptance
  agents.py    role definitions, prompts, DirectBackend
  crew_backend.py  CrewAI agents/tasks/crews (imported only when used)
  workflow.py  the bounded discovery loop and its records
  mock.py      scripted replies for the mocked demonstration
  cli.py       python -m skillforge.discovery ...
configs/discovery.toml   configs/research_findings.example.json   requirements-discovery.txt
docs/SKILL_API.md        (the programmer and critic agents read this file)
tests/                   unittest suites
```

Existing code is reused, not changed: `pacman_gym.PacmanEnv` (scenario collection, gameplay), `skillforge.masking`
(legal actions), `skillforge.envs`/`evaluate.run_episodes`/`metrics` (gameplay stage), `skillforge.config.parse_set`.
`pacman.c`, `features_v2`, the PPO code and its defaults are untouched.

## Skill API and contract

Full reference: [SKILL_API.md](SKILL_API.md). A skill is `def skill(state):` returning one primitive action id
(0 noop, 1 up, 2 down, 3 left, 4 right) or `None`. The state is built from the raw environment observation, not from
`features_v2`, and contains only the present: maze, player, ghosts, pellets, stats, ticks, and `legal_actions` (the primitive
mask). Skills are pure and deterministic: constants are frozen and every call starts from a fresh interpreter. A skill
call equals one primitive environment step. Multi-step skills, hierarchical execution and dynamic action spaces are not
implemented.

## Generated-code safety

Generated code is never `exec`/`eval`-ed and never runs in the PPO process as Python. It is parsed with `ast.parse`, every
node is checked against a whitelist, and a small tree-walking interpreter (`skills/lang.py`) runs it on its own value types.
Alternatives considered: (1) `exec` with restricted builtins or AST filtering: rejected, escapes through object attributes
are well known; (2) a separate process with OS limits: strongest, but heavier, platform-dependent (rlimits and seccomp are
unavailable on Windows) and slow per call at one call per environment step per skill; (3) a purpose-built language:
rejected, LLMs write Python far more reliably. The chosen subset of Python gives LLM-friendly syntax, enforceable limits and
identical behaviour on every platform.

- No import, class, attribute access beyond the state's fields, `getattr`, file, network, process, clock or randomness. Names
  starting with `_` are refused. Helpers are pure functions of immutable data and validate their arguments.
- Deterministic bounds: source size, AST size/depth, 20,000 interpreter steps per call, call depth 12, container size 5,000,
  200,000 allocated elements per call, integer magnitude 10^12. Helpers charge one step per maze node they visit, so they
  cannot be used to dodge the budget. Wall-clock (1 s) is only a last-resort backstop.
- Invalid action outputs, runtime errors and malformed source make the skill unavailable; they never raise into the caller.

Limitations: the interpreter shares the host process, so a bug in `lang.py` or a helper would be a sandbox bug, and memory
is bounded by allocation counting, not by the OS. For a hostile environment, add an OS-level sandbox around the
evaluator. `ast.parse` of pathological input is size-limited. `tests/test_skill_language.py` exercises escape attempts.

## CrewAI orchestration

Three `crewai.Agent`s (curriculum, programmer, critic). Each has a `ProviderLLM` (a `crewai.BaseLLM`) that forwards to our
provider (Ollama or mock), so per-agent models, settings, bounded retries, timeouts and provenance work the same with or
without CrewAI. Every workflow step is one `Task` run by a one-agent sequential `Crew`. Control flow is not delegated to
CrewAI (a CrewAI manager or autonomous loop would let an LLM decide when to stop or what to accept). Telemetry is disabled.
`--backend direct` sends the same prompts without CrewAI.

## LLM configuration

`configs/discovery.toml`, overridable with `--set`. All three agents use `llm.model` unless `llm.agents.<role>.model` (or any
other `llm` key) is set for that role.

```
python -m skillforge.discovery run --set llm.model=<name>                                   # one model for all agents
python -m skillforge.discovery run --set llm.model=<general> --set llm.agents.programmer.model=<coder>
python -m skillforge.discovery run --set llm.model=<a> --set llm.agents.critic.model=<b> --set llm.agents.critic.temperature=0.0
```
Settings: endpoint, model, temperature, num_ctx, max_tokens, seed, timeout_s, max_retries (+ retry_backoff_s), keep_alive.
When the three agents use different models, `keep_alive` defaults to unloading after each call, so one model is resident
at a time. Each call records model name, digest (from `/api/tags`), generation settings, the effective seed, the exact messages,
the raw reply, the finish reason (`done_reason`), duration, token counts, load time and resident size where Ollama reports them
(`llm_calls.json`). `max_retries` covers transport failures; unreadable replies are handled by `discovery.format_retries`.
Ollama is never started and no model is pulled. Structured output (`format` with a JSON schema) needs Ollama 0.5 or later.

## Evaluation and acceptance

> Two methodologies exist. `acceptance.mode = "global"` (default, described below) is the original forced-activation baseline.
> `acceptance.mode = "specialist"` judges a skill by paired counterfactual outcomes in the states where it acts, with confidence bounds,
> several references and a confirmatory pool; use `configs/discovery_specialist.toml`. See [METHODOLOGY.md](METHODOLOGY.md) for the
> reasons, the exact requirements and the limits. The skill API is now version 2 (timing facts, a strict superset).
> `acceptance.mode = "ppo_relative"` (`configs/discovery_ppo_relative.toml`) measures a skill against pinned PPO checkpoints from the states they reach; see
> [PPO_RELATIVE.md](PPO_RELATIVE.md). Trajectory evidence, objective scheduling, the optional critic (`discovery.critic_mode`), the seed ledger and
> `replicate` are described there; the hybrid-PPO preparation and its controls are in [HYBRID_PILOT.md](HYBRID_PILOT.md).
> What the agents are told (`discovery.knowledge` = K0 | K1 | K2: original prompts, corrected instructions and API docs, plus verified mechanics) is in [KNOWLEDGE.md](KNOWLEDGE.md). `discovery.search = "independent"` (independent batch sampling with optional parameter optimisation) is in [SEARCH.md](SEARCH.md); the evaluation-integrity options of PPO-relative protocol 3 are in [EVALUATION_INTEGRITY.md](EVALUATION_INTEGRITY.md).

Skills return one action, so behaviour is measured on states, and then in play. Stages run in order; a failure stops the
candidate. Only the report's `accepted` flag (every requirement of every stage, including held-out gameplay) can lead to
registration.

1. **Structural**: restricted-language validation, then a smoke run.
2. **Development behaviour**: 400 raw states from the real game (seeded: pathfinding baseline with exploration noise, plus
   wandering). Requirements: no execution errors, no action outside the primitive mask, deterministic (re-run in reverse order
   on fresh states), mean interpreter steps within limit, `sufficient_evidence` (at least 20 states in the declared situation and
   15 where the skill acted and the metric is defined), coverage, objective effect, margin over a uniformly random legal action,
   fraction of applications that improve the metric.
3. **Development gameplay**: `evaluation.gameplay.episodes` (16) episodes from seeded no-op starts, the skill acting wherever it
   returns a usable action and the pathfinding baseline elsewhere, against the baseline alone **on the same starts** (episode i of
   both uses the same start; the requirement `matched_scenarios` checks it). Requirements, all configurable under `[acceptance]`:

   | requirement | rule (skill vs baseline alone) | why |
   |---|---|---|
   | `survival` | mean steps survived >= 0.9 x baseline | the original check missed a skill that ended games in a third of the time |
   | `death_rate` | deaths per 1000 steps played <= 1.25 x baseline + 0.1 | deaths per episode are capped at three lives, so they are normalised by play time |
   | `game_over_rate` | at most 0.25 more episodes ending in game over (rather than the time limit) | separates dying from reaching the time limit |
   | `score`, `pellets` | mean game score and pellets eaten >= 0.9 x baseline | surviving without progress is not enough |
   | `level_completion` | first-level completion rate at most 0.15 below baseline | |
   | `stationary` | at most 5 percentage points more steps standing still | |
   | `skill_usage` | acted on >= 1% of steps and in >= 50% of episodes | a skill that rarely activates proves nothing |
   | `matched_scenarios` | same starts for both, at least 8 episodes | |

   These are non-inferiority checks against the baseline, not proof of benefit. The skill's effect is established by stage 2;
   the improvement a skill brings to a trained policy is measured only in hybrid PPO (future work). A skill for a rare situation
   may legitimately fail `skill_usage`; lower the two usage thresholds in `[acceptance]` for such experiments, deliberately.
   A BFS-heavy skill makes this stage slow (about two minutes for the default sizes).
4. **Held-out behaviour** and 5. **held-out gameplay**: the same requirements on states that equal no development state
   (collection excludes them) and on different start seeds. They decide acceptance; agents see only pass/fail.
6. **Downstream hybrid PPO**: future work.

Agent feedback (`report["feedback"]`) contains development numbers and failure examples. Held-out requirements appear by name
only, and held-out scenarios and per-episode results exist only in the run directory's `evaluation.json`, which no prompt reads.
`report["evidence"]` states how many states each behavioural verdict rests on (states, in the situation, where the skill
applied, measured).

Objectives choose a **situation** and a **metric** from the pairs that are meaningful together
(`schemas.COMPATIBLE`; other pairs are re-asked): `danger_distance_gain` with `danger_near`; `pellet_distance_gain` with `any`,
`danger_near` or `frightened_present`; `frightened_distance_gain` with `frightened_present`; `power_pellet_distance_gain` with
`power_pellet_present` or `danger_near`. Metrics are maze-distance changes toward where the action heads, computed from the state
alone. `min_effect` and `min_coverage` below the `[acceptance]` floors are raised to them.
Comparing models on a fixed objective: `run --objective-file objective.json` (skips the curriculum agent; invalid files are
reported, exit code 2). Comparing autonomous discovery: omit it.

## Skill library

Versions and lineage, capability identities (`<library_id>/<skill_id>@v<N>`), manifests from chosen versions, refinement, library packages
(export, import, validation, adoption), recovery and the Lab's Capabilities page are described in [capability-workflow.md](capability-workflow.md).

```
<library>/library.json                    index in acceptance order
<library>/skills/skill_001/v1/skill.py    normalized source (sha256 recorded)
<library>/skills/skill_001/v1/record.json objective, evaluation report, provenance (models, settings, revision history)
<library>/attempts.jsonl                  every attempt, accepted or rejected (the curriculum's memory)
<library>/discovery/<run_id>/...          run records (candidates, critiques, calls, events)
<library>/manifests/<hash>.json           frozen snapshots
```
Default library: `runs/skill_library` (git-ignored). Only accepted skills are stored as skills; `register()` re-compiles the
source and refuses a report that is not accepted or is for a different hash. A registration is crash-safe: files are written
under a temporary name and renamed, the index is written last, and directories an interrupted registration left behind are
discarded by the next one.

**Provenance.** `origin` is `llm`, `mock` or `fixture`. It is derived from the provider object that produced the replies
(`llm.origin_for`: only `OllamaProvider` gives `llm`), never from configuration, and `register()` refuses `origin: llm`
unless the recorded provider is `ollama`. Only `llm` skills can enter a production manifest (`"production": true`).
`snapshot(allow_non_llm=True)` (tests) writes `nonproduction_<hash>.json` with `"production": false`, and
`HybridActionSpace.from_manifest` refuses it unless `allow_non_production=True`. Records carry `objective_source`
(`curriculum` or `fixed`). A manifest lists skill id, version and hash with action indices 5, 6, ... and is verified when
loaded; a training run should load a manifest, never the live library.

## Workflow

curriculum objective (malformed or duplicate: re-asked, bounded) -> programmer candidate (unreadable: targeted repair, bounded) ->
validator + evaluator -> if accepted: critic advisory review, register -> else critic review, programmer revision ->
... at most `1 + max_revisions` candidates. Terminal states: `accepted`, `rejected_budget_exhausted`, `rejected_abandoned`
(critic advised stopping), `rejected_malformed_responses` (a revision's reply stayed unreadable after its formatting retries),
`no_valid_objective`, `aborted_llm_unavailable`. Duplicate objectives (same situation and metric as an accepted skill, or already
attempted `max_attempts_per_signature` times) are refused.

**Objective catalogue.** `discovery.objective_policy = "catalogue"` replaces the curriculum agent with human objective statements
from `discovery.objective_catalogue` (default `configs/objectives/catalogue/`, one JSON objective per file plus a `catalogue` key with
id, title and sources). The statements say what to improve and in which situation, never how. Entries are pursued in file-name
order, at most `max_objectives` of them; entries the library has already covered or exhausted (the duplicate rule above) are skipped
and listed in `run.json` (`objective_catalogue.skipped`); an invalid entry stops the run before it starts. Each objective directory
keeps the entry it came from (`catalogue_entry.json`) and registered skills carry `objective_catalogue_id`. Such runs are
`human_objective` (or `human_objective_research_guided` with K3R or KP3R); see the origin classes in [KNOWLEDGE.md](KNOWLEDGE.md).
Example: `python -m skillforge.discovery run --config configs/discovery_ppo_speedrun.toml --set discovery.objective_policy="catalogue" --set discovery.knowledge="K3R" --set llm.num_ctx=20480`.

**Rounds, proposals and budgets.** Refinement runs in rounds: round 0 plus `max_revisions` revision rounds. Each round asks for
`proposals_per_revision` independent proposals, each with its own seed, and every readable, new proposal is evaluated. After each
round except the last, the critic reviews the round's best candidate. All limits are hard:

| setting | limits |
|---|---|
| `max_revisions` | revision rounds after round 0 |
| `proposals_per_revision` | proposals per round (default 1) |
| `duplicate_retries` | extra requests when a proposal repeats an evaluated candidate (default 1) |
| `format_retries` | extra requests for one unreadable reply (targeted repair) |
| `max_programmer_calls` | overall cap per objective (0 = the product of the limits above) |

Formatting retries and duplicate retries never use up a revision round. A round in which no reply could be read ends the objective
(`rejected_malformed_responses`).

**Duplicates.** A proposal whose code fingerprint (`runtime.code_fingerprint`: the syntax tree without formatting, comments or
docstrings) equals an already evaluated candidate is recorded as `duplicate` (with `duplicate_of`) and is not evaluated again.
The programmer is re-asked with a notice naming the version it repeated and that version's failed requirements.

**Best candidate.** Candidates are ranked by `evaluator.rank_key`, using agent-visible information only: accepted, then furthest
stage reached, then development requirements met, then gameplay survival ratio, then development effect. The next round starts from
the best candidate, not from the latest one. If the latest is worse, the prompt says so and shows both. Every programmer and critic
prompt after round 0 carries a version table (stage reached, requirements met, failed requirements, key numbers, selective-use
summary). The ranking only chooses what to revise; acceptance is still decided by the evaluator report alone.

**Seeds.** `generation_seed(seed, revision, proposal, duplicate retry, format attempt)`. All-zero coordinates keep the configured
seed, so the first call of a run is unchanged; every other call has its own fixed seed. Revisions therefore no longer reuse the
same seed. The schedule and its first values are recorded in `run.json` (`seed_schedule`), and each call's seed in `llm_calls.json`.

**What each prompt contains.** Every agent gets the objective together with `schemas.objective_semantics`: the metric and situation
definitions from `schemas.METRICS` / `SITUATIONS` (the only copy) and the pass condition. Every metric states which direction
counts as improvement. For example, `frightened_distance_gain` is positive when Pac-Man moves *closer* to an edible ghost. The definition is marked
as overriding the objective's free-text description. The programmer and critic both get `docs/SKILL_API.md`. The critic also gets a
key that separates structural issues (unsupported language constructs), runtime errors (failing helper calls) and behaviour numbers.
Behavioural feedback (evaluator report and critic advice) and the previous version stay in the programmer prompt on every formatting
retry. A formatting problem is shown in its own `FORMAT PROBLEM` section and never replaces that feedback.

**Structured output and repair.** With `discovery.structured_output = true` (default), each call sends Ollama a JSON schema in the
`format` field (`schemas.OUTPUT_SCHEMAS`). The programmer's reply is one JSON object whose `source` string holds the code. The
Markdown form (a JSON metadata block plus a ```` ```python ```` block) is still accepted. If the metadata parsed but the code is
missing, the retry asks only for the code (`{"source": ...}`) and merges it with the kept metadata. Any other unreadable reply is quoted
back with the parse problems. A reply cut off at `max_tokens` (`done_reason: "length"`) is reported as truncated. Formatting
attempt `k` uses seed `retry_seed(seed, k)`: attempt 0 keeps the configured seed, and later attempts follow a fixed sequence recorded
in `run.json` (`retry_seeds`), so retries differ from each other yet repeat exactly on a rerun. No extra LLM call is used for parsing.

**Feedback content** (`evaluator.feedback_text`, development information only):
- a one-line stage summary (`development behaviour PASSED (9/9 requirements met); development gameplay FAILED (5/9 …)`);
- the override rule: a returned action replaces the pathfinding controller, which avoids tiles near chasing or scattering ghosts;
- every visible requirement as `PASS`/`FAIL name: measured X; required >= / <= T`;
- gameplay deaths: how many, whether the skill chose the action at the death step or within the 8 steps before it
  (`evaluation.gameplay.death_context_steps`), the share of skill actions that moved onto a tile the controller treats as dangerous
  (compared with the controller's own rate), and up to three death examples with action, controller action, nearest dangerous
  ghost distance and ghost modes;
- the development selective-use summary (below).

Held-out requirements appear by name and pass/fail only. Held-out gameplay deaths and held-out selective-use results stay in
`evaluation.json`, which no prompt reads.

**Selective-use diagnostic** (`skillforge/discovery/selective.py`). This is informational and is never an acceptance requirement.
The hybrid PPO policy will choose a skill only where it expects a benefit, while forced-activation gameplay plays the skill wherever
it is usable. This diagnostic measures the effect of choosing the skill in one state.

How it works:
1. Seeded episodes produce replayable branch points: the raw state plus the exact action sequence from reset. Replay reproduces
   the state exactly; `replay_mismatches` checks this.
2. From each sampled state in the objective's situation where the skill is usable and its action differs from the controller's,
   two branches run for `horizon` steps from the identical replayed state:
   - the skill's action (the skill continues while usable for up to `skill_steps` steps), then the controller;
   - the controller alone.
3. Each pair is classified benefit, harm or neutral:
   - harm: the skill branch lost a life that the controller branch did not;
   - benefit: the reverse, or more objective progress or score without less of the other.

   Score differences within `neutral_score_band` (50 points) and pellet-count differences within `neutral_pellet_band` (3) count
   as no difference. Without the bands, two routes to different dots over 40 steps would register as harm or benefit by a single
   dot. A lost life always counts.

Results are reported overall and by circumstance (dangerous ghost within 3 steps, 4–8 steps, farther or none; frightened ghost
present or not). Objective progress per metric: frightened ghosts eaten, power pellets eaten, pellets eaten, or closest distance to
a dangerous ghost.

The development and held-out pools come from different seeds (`evaluation.selective.dev_seed` / `heldout_seed`). The development
pool contains no held-out behaviour state; the held-out pool contains no development state of either kind. The development result
runs for every candidate usable in its situation. The held-out result runs once development behaviour passes, and only its summary
is stored. Disabling the diagnostic (`evaluation.selective.enabled = false`) leaves every verdict unchanged; a test checks this.

**Toward a hybrid-PPO acceptance policy (not implemented; a decision for the experimenter).** Forced activation tests whether a
skill is safe as a replacement policy everywhere it is available. A selective policy needs something different: states where
choosing the skill helps, and an availability mask that keeps it out of states where it hurts. A future policy could use the
held-out selective summary as follows:
- require the benefit rate to exceed the harm rate overall, or in a named circumstance;
- require no extra deaths in that circumstance;
- keep the existing structural, behavioural, determinism and cost requirements;
- relax forced-activation gameplay to a catastrophic-harm bound;
- finally confirm usefulness only in hybrid PPO training (Eureka's notion of fitness).

Until that is decided, the existing thresholds apply unchanged and no previously rejected skill is registered.

**Skill API additions.** `danger_tiles(state, radius=2)`, `is_danger_tile(state, tile, radius=2)` and `danger_distance(state, tile)`
expose the controller's ghost-avoidance rule as information. Keyword arguments are validated per callee
(`lang.KEYWORDS_BY_CALLEE`): `avoid=`, `limit=`, `radius=`, `key=`, `default=` where documented; anything else is a structural
error naming the accepted keywords.

**Runtime diagnostics.** Helper errors name the helper, the argument, what it expects and what it got, for example
`nearest(): argument 'targets' expected a tile (x, y) or a tuple/list of tiles, got a list of 1 items whose item 0 is not a tile:
a record (such as a ghost or the player) instead of a tile; pass its .tile field`. Identical errors appear once in the feedback with
their count and first state (`stages.dev.error_counts`).

## Without Ollama

```
.\.venv\Scripts\python -m unittest discover -s tests -t .                     # all tests, no model, no CrewAI needed
.\.venv\Scripts\python -m skillforge.discovery demo-mock --set discovery.backend=direct
```
`demo-mock` runs the whole loop on scripted replies in a temporary library (about 90 s with `--set evaluation.gameplay.episodes=8`):
a malformed objective reply, a forbidden import (validator rejects), a valid candidate that heads for the farthest pellet
(behavioural evaluation rejects), one that ignores ghosts (passes behaviour, rejected by the gameplay requirements), critic
feedback after each, and a final ghost-avoiding candidate that passes every stage and is registered. All four skills are
handwritten test fixtures with origin `mock`; the run is a demonstration, not a discovery. With CrewAI installed, drop `--set`
to run the same demonstration through CrewAI agents.

## With Ollama

```
.\.venv\Scripts\python -m pip install -r requirements-discovery.txt         # CrewAI (optional dependency)
ollama serve                                                                 # your own Ollama install
ollama pull <model>                                                          # you choose and download models
.\.venv\Scripts\python -m skillforge.discovery check-llm --set llm.model=<model>
.\.venv\Scripts\python -m skillforge.discovery run --set llm.model=<model> --research configs/research_findings.example.json
.\.venv\Scripts\python -m skillforge.discovery library list
.\.venv\Scripts\python -m skillforge.discovery library show skill_001
.\.venv\Scripts\python -m skillforge.discovery library snapshot              # freeze enabled skills for a PPO run
```
Inspect a run in `<library>/discovery/<run_id>/`:

| file | contents |
|---|---|
| `run.json` | resolved config, effective per-agent settings, `structured_output`, `retry_seeds`, provider, backend, evaluator version |
| `context.json` | what the curriculum agent saw |
| `events.jsonl` | timeline: objectives, evaluations, unreadable replies (with problems and seed), termination |
| `llm_calls.json` | every call: role, model, digest, settings, exact `messages` sent, raw `response`, effective `seed`, `structured`, `finish_reason`, token counts, timing, and `parse` (`ok`, `problems`, `parsed` record) |
| `objectives/<n>/` | `objective.json`, `curriculum_response<k>.txt` |
| `candidates/<n>_v<k>/` | `candidate.json` (outcome, `format_retries_used`), `skill.py`, `proposal.json`, `evaluation.json`, `critique.json` (accepted and rejected candidates), `programmer_response<k>.txt`, `critic_response<k>.txt` |
| `result.json` | outcome, `best_candidate` per objective, and metrics: `malformed_responses` / `malformed_response_rate` (proposals whose reply never became code), `duplicate_proposals`, `structurally_valid_rate` / `invalid_implementation_rate` (over evaluated candidates only), `format_retry_calls`, `behavioural_revisions`, `rounds_used`, per-role calls, tokens, `unreadable_replies`, `retry_calls`, `truncated_replies` |
| `candidates/<n>_v<k>/evaluation.json` | full report: requirements (with `op`), stages (gameplay `deaths`, `death_summary`, `action_safety`), `diagnostics.selective_dev` / `selective_heldout`, feedback text |

Runs recorded before these fields existed (for example `20261207-181319-68f4f5`) lack prompts, seeds, finish reasons and parse
records, and their `invalid_implementation_rate` counted unreadable replies as invalid implementations.
Evaluate a hand-supplied source with `evaluate SKILL.py --objective-file F.json`.

## Hybrid PPO integration (interfaces only)

`HybridActionSpace.from_manifest(manifest, library)`; `resolve(raw_obs, ticks)` returns a `Resolution` with a bool mask of
size `5 + N` and `resolve(index)` giving the single primitive action. Skill `i` is action `5 + i`. A skill is available
only if it applies and its action is allowed by the primitive mask; availability and execution come from one evaluation per
state. The primitive part of the mask equals `masking.action_mask`. `training_metadata()` and `replay_step()` give the
manifest hash, action map and per-step records (selected kind/skill/version, resolved action, availability, probabilities,
value) for checkpoints and replays; existing replay files are unchanged. The wrapper belongs between `RewardObjective` and
`FeaturesV2` in `skillforge/envs.py` and is not written yet. Training notes: a larger action space changes the policy's
output distribution and entropy, so compare with the same `ent_coef` and with entropy coefficients tuned per action-space
size; budgets must count primitive steps (one skill call = one step, so they already do). No LLM call happens during
training, evaluation or play.

## Decisions and deviations

- Skill applicability is the result of the one `skill(state)` call (`None` = not applicable) instead of a separate
  `applies()` function, which guarantees mask/execution consistency and halves the interpreter work.
- Objective metrics are one-step geometric maze-distance changes rather than per-strategy evaluators; four metrics and four
  situations (with a table of meaningful pairs) cover the first discovery runs. New metrics belong in `scenarios.StateFacts.effect`.
- Gameplay evaluation uses the existing baseline controller as the fallback and reference and checks non-inferiority on matched starts.
- The repository contains `pacman.c/pacman-dossier.pdf` (the Pac-Man Dossier, game mechanics). The "SkillForge CrewAI Team
  Review" PDF was not in the repository, so its content was not used; the code is the source of truth.

## Status

Implemented and tested (no model): skill language, API, runtime, library, manifests, hybrid contracts, configuration, Ollama
provider (against a fake server), schemas, scenarios, evaluator, workflow, CLI, mocked end-to-end run (direct backend and
CrewAI 1.15.50 backend). Awaiting a real model: curriculum/programmer/critic output quality, CrewAI behaviour with a live
Ollama model (prompt wrapping and reply parsing are only exercised with the mock), real discovery, model comparison.
Not built: hybrid PPO wrapper and training, hybrid replay UI, benchmarking harness (milestone 5).
