# Architecture: reusable framework and environment-specific code

SkillForge discovers executable skills with a pretrained LLM, evaluates them deterministically against reference policies and offers them to a reinforcement-learning agent as extra actions. Pac-Man is the first environment. This page says what is reusable, what is Pac-Man, and where the seam between them runs. It describes the code as it is; nothing here is a rewrite plan.

## Pipeline

```
curriculum (objective) --> candidate generation --> screening --> [parameter search] --> frozen source --> protocol evaluation --> library --> manifest --> hybrid PPO
   LLM (optional)           LLM, independent           cheap          deterministic        sha256            development, then        accepted     frozen      hybrid
                            samples or refinement      evaluator      optimiser            fixed             confirmatory pools       skills       action map  action space
```

Selection and optimisation use development evidence only. The frozen source is evaluated by the protocol, and confirmatory pools are touched only there, once per frozen source and fresh seed pair.

## The adapter seam

`skillforge/adapters/base.py` lists what an environment provides: the skill API document and runtime, the primitive action set and legality, the knowledge directory and curriculum vocabulary, environment construction, and the raw-observation accessor. `skillforge/adapters/pacman.py` implements it by delegation. `discovery.environment = "pacman"` selects it; the workflow reads the API document through the adapter, and `knowledge/<game>/bundles.toml` names its own API document (`[api] doc`).

Only seams with a present need are implemented. The last two (evidence and outcomes) stay behind the Pac-Man modules (see below), because abstracting them without a second environment would be guesswork.

## Reusable components (no game knowledge)

| component | what it does | game words in the code |
|---|---|---|
| `skills/lang.py` | restricted Python interpreter (no `exec`, step budget, no I/O) | 1 |
| `discovery/params.py` | declaration validation, bounded grid, coordinate search, equivalence skipping | 0 (a test enforces it) |
| `discovery/sampling.py` | independent batch sampling, dedupe, screening, shortlist, optimise, evaluate | 0 (calls the evaluator through `screen_cheap`, `development_fitness`, `evaluate`) |
| `discovery/workflow.py` | run directories, seeds, retries, critic, library registration, refinement loop | 0 (reads the API document through the adapter; evidence still from `weakness`) |
| `discovery/llm.py`, `crew_backend.py` | Ollama and mock providers, call recording | 0 |
| `discovery/knowledge.py` | sectioned knowledge bundles, hashes, size budgets | 3 (default file names) |
| `discovery/ledger.py`, `stats.py` | confirmatory-seed ledger, game-clustered bootstrap | 0 and 5 |
| `discovery/config.py` | configuration, protocol hash, frozen-protocol checks | 20 (defaults of the PPO-relative settings) |
| `skills/hybrid.py` telemetry | selection counts, availability, commitment run lengths | mostly generic; the primitive action count comes from `skills.api` |

## Environment-specific components and the seam each should move behind

| module | Pac-Man coupling | next seam when a second environment arrives |
|---|---|---|
| `skills/api.py`, `helpers.py`, `maze.py` | the state, 16 maze helpers, 5 actions | adapter: `build_state`, `helper_names`, `primitive_action_names` (exists); the helper library itself is per environment |
| `skills/hybrid.py` | `N_PRIMITIVE` and `ACTION_NAMES` imported from the Pac-Man API; manifests state "5" | take both from the adapter; manifests then record the action names |
| `discovery/schemas.py` | situations, metrics, pairs of the curriculum menu | adapter `vocabulary()` (exists) |
| `discovery/scenarios.py`, `selective.py` | `StateFacts` (ghost and pellet distances), one-step metrics, branch outcomes (pellets, ghosts eaten, lives) | adapter: situation predicates, objective metrics, outcome record |
| `discovery/reference.py` | PPO reference runner, no-op and random starts, pellet accounting | adapter: environment factory and replay; outcome accounting |
| `discovery/specialist.py`, `ppo_relative.py` | the statistics are generic; the outcome classification (`better`, `worse`) uses lives and pellets or score | an `outcome_delta` hook returning benefit, harm, neutral |
| `discovery/evaluator.py` | gameplay stage, scenario collection, error-example text | split the generic stage runner from the environment's scenario provider |
| `discovery/agents.py`, `weakness.py`, `mock.py` | prompts name the menu; evidence is ghost and pellet statistics | adapter-provided prompt fragments and evidence builder |
| `envs.py`, `features.py`, `masking.py`, `metrics.py` | `PacmanEnv` wrappers, `features_v2`, the stationary mask | the environment's own wrapper stack; the hybrid and timer wrappers are generic over it |
| `train.py`, `evaluate.py`, `replay.py`, `check.py` | training and replays of Pac-Man runs | the hybrid parts (telemetry, replay record) are already environment neutral |

From an import and keyword scan of this checkout: the modules with no Pac-Man import and no game vocabulary are `skills/lang.py`, `discovery/llm.py`, `crew_backend.py`, `ledger.py` and `params.py`. `sampling.py` and `workflow.py` contain no game vocabulary but depend on the evaluator (and the workflow on `weakness` for evidence), and `cli.py` imports the Pac-Man scenario, reference and evidence modules; the evaluator (1,188 lines, 92 game words) is the largest coupled module, followed by `skills/helpers.py` and `discovery/selective.py`.

## Predictive capabilities (docs/PREDICTIVE_CAPABILITY_DEVELOPMENT.md)

| component | role | game words |
|---|---|---|
| `pacman_gym/pacman_core.c` `pm_save`/`pm_restore`, `PacmanEnv.save_state`/`restore_state`/`fork` | exact native snapshots, restorable into any env instance | engine |
| `skillforge/predictive/simulator.py` | bounded rollouts of every legal action from a snapshot into a private env; outcome facts; per-decision cache and budget | Pac-Man facts (the outcome record) |
| `skillforge/predictive/language.py` | `score(state, outcome)` composed into a standard `skill(state)` skeleton; `predict()` builtin only for sources marked `CAPABILITY_KIND = "predictive"` | none |
| `skillforge/predictive/evaluator.py`, `library.py` | the predictive tier's development evaluation and library (never production) | via SkillEvaluator |
| `skillforge/predictive/reference.py` | human-reference scoring functions | Pac-Man |

The simulator is the seam a second environment would replace (snapshot, rollout, outcome record); the language skeleton, the tier library and the
discovery integration (`discovery.capability_kind`) are generic.

### Snapshot layers and the generic forward model (experimental; docs/research/PREDICTIVE_HEADROOM.md)

Built on the same native snapshots (`save_state`/`restore_state`); nothing here is part of the production skill API or of predictive discovery.

| component | role | game words |
|---|---|---|
| `pacman_gym/pacman_core.c` `pm_step_many`, `PacmanEnv.step_many` | a fixed action sequence (or the pathfinding controller, action -1) in one native call | engine |
| `skillforge/snapshots.py` | restore of a whole wrapped environment (the wrappers' own state included); unknown wrappers are refused | 0 |
| `skillforge/forward.py` | bounded forward simulation: `ForwardModel`, `lookahead`, `choose`, `tree_search`, `Budget`, continuations, `PredictiveCapability` | 0 (a test enforces it) |
| `skillforge/adapters/pacman_forward.py` | the Pac-Man `ForwardModel`: private native game, neutral outcome facts, maze distance matrix | environment specific |
| `diagnostics/predictive_headroom.py`, `predictive_optimize.py`, `reference_capabilities.py` | headroom measurement and the diagnostic human-reference capabilities it uses | Pac-Man |

Two simulation layers exist side by side: `skillforge/predictive/simulator.py` (what predictive discovery, its evaluator and hybrid PPO use) and
the environment-independent `skillforge/forward.py` seam (used by the diagnostics). They share the native snapshots and nothing else; merging them
is open work, not done here.

## Assumptions to avoid in shared code

- Exactly five primitive actions: still in `skills/hybrid.py`, `skills/library.py` (manifest checks) and `skills/api.py`. New shared code uses `adapter.n_primitive`.
- Ghosts, pellets, mazes or tiles: none of the new components (`params`, `sampling`, the matrix and comparison tools) mention them.
- A fixed outcome vocabulary (lives, pellets): pellets are counted by the reward wrapper's rule (`selective.PelletCounter`, documented in EVALUATION_INTEGRITY.md); a second environment supplies its own accounting.

## Skill classes (never mixed)

| class | produced by | recorded as |
|---|---|---|
| pure LLM | one LLM reply, unchanged | candidate `skill_class = pure_llm`; library origin `llm` |
| LLM with optimised parameters | an LLM reply plus the deterministic parameter search | candidate `skill_class = llm_parameter_optimized`, `base_candidate`, `parameters.json`; registered with `provenance.skill_class` |
| diagnostic or control | written by hand | `origin = diagnostic` libraries (`skills/diagnostic.py`), manifests with `production = false`; never registered in a production library |

## Tetris, later

Nothing here implements Tetris. A second environment needs the adapter methods, its own `knowledge/<game>/` directory, a skill API document, a helper library, an outcome accounting and a reference policy to compare with. The parameter search would then declare, for example, `PARAM_HEIGHT` and a board-height bound without any change to `params.py`.
