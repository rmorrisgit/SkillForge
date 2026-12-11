# Search strategies: iterative refinement, independent sampling, parameter optimisation

`discovery.search` selects how candidates for one objective are produced. The original critic and refinement loop stays available (`"refine"`, the default) as the experimental comparison; `"independent"` is new. Both end in the same full protocol evaluation, the same registration rules and the same run records, so their results are directly comparable.

Why: in the feasibility study (docs/research/FEASIBILITY_RESULTS.md, Qwen2.5-Coder 7B, fixed flee objective, 64 calls) refinement made 94% duplicate calls and produced no development-passing program, independent sampling made 34 to 38% duplicates and 5 to 11 development-passing programs, and a one-parameter sweep over an activation radius turned two of five distinct passing programs into development-protocol passers. These are findings from one model and one objective, not a general proof; the matrix below is the test.

## Independent batch sampling (`skillforge/discovery/sampling.py`)

```
generate (N independent calls)  ->  syntactic dedupe  ->  cheap screen  ->  behavioural dedupe  ->  deterministic shortlist  ->  [parameter search]  ->  full evaluation
```

| step | what happens | cost |
|---|---|---|
| generate | `sampling_budget` programmer calls, each with its own generation seed (`generation_seed(base, proposal=k)`), the first-round prompt of the chosen knowledge bundle and evidence examples drawn with that call's seed. No previous candidate code, no evaluator feedback, no critic text. Unreadable replies use the workflow's format retries | about 2 s per call (Qwen 7B) |
| syntactic dedupe | candidates with equal code fingerprints (formatting, comments, docstrings ignored) are recorded as `duplicate` and never evaluated | free |
| cheap screen | `SkillEvaluator.screen_cheap`: structure and development behaviour (the behaviour requirements of the protocol). Candidates that do not compile are `structural_invalid`, those with runtime errors or masked actions are `unreliable` | about 0.1 s |
| behavioural dedupe | equal development action fingerprints are `behaviour_duplicate`; the first candidate keeps the behaviour | free |
| shortlist | rank: behaviour requirements passed, requirements met, effect margin over a random action, coverage, earlier sample first. The best `shortlist` distinct candidates continue. The rule is deterministic: no model, no randomness | free |
| parameter search | optional, below | bounded expensive evaluations |
| full evaluation | the frozen source gets `SkillEvaluator.evaluate` of the configured protocol, exactly like a refinement candidate: development stages first, confirmatory pools last (or none in a `screen_only` run). The first accepted (or screened) candidate in rank order ends the search | about 100 s per candidate for the PPO-relative counterfactual |
| critic | optional (`critic_mode = "llm"`): the best candidate is reviewed once for the record. The review never changes selection | one call |

Every candidate has a directory under `candidates/` (`candidate.json`, `skill.py`, `proposal.json`, and for evaluated ones `evaluation.json`). Per objective `objectives/<n>/search.json` records counts and seconds per stage (`generation_s`, `screen_s`, `optimizer_s`, `full_evaluation_s`).

Configuration (`[discovery]`): `search`, `sampling_budget` (default 16), `shortlist` (3), `optimize_parameters` (false), `optimizer_max_evaluations` (8 per candidate), `optimizer_total_evaluations` (24 per objective), `optimizer_grid` (5 values per parameter).

## Parameter optimisation (`skillforge/discovery/params.py`)

A skill may declare bounded numeric parameters as module-level literals, which the skill language already allows:

```python
PARAM_LIMIT = 4        # default chosen by the LLM
PARAM_LIMIT_MIN = 1
PARAM_LIMIT_MAX = 9
```

The generic prompt section is `knowledge/pacman/parameters.md` (bundle `K1P` = `K1` plus that section). It names no game concept and gives no strategy.

The optimiser (environment independent; a test forbids game words in the module):

1. validates the declarations (int or float literals, `MIN < MAX`, `MIN <= default <= MAX`, one-line assignment, at most 3 parameters; problems are recorded and the skill simply stays untunable);
2. builds a deterministic grid (`optimizer_grid` evenly spaced values plus the default, ints for int parameters);
3. runs one coordinate pass: each parameter in declaration order, values nearest the default first, the others at their best value so far; the default configuration is always evaluated first;
4. skips a variant whose development action fingerprint equals an earlier one (equivalent behaviour) or that does not run cleanly (cheap check);
5. evaluates the rest with `SkillEvaluator.development_fitness`, which is the protocol's development evidence only (behaviour and, when it passes, the development counterfactual; no held-out behaviour, no gameplay stage, no confirmatory pool, no ledger entry), at most `optimizer_max_evaluations` times;
6. replaces the incumbent only with a strictly better rank key (all requirements passed, requirements met, counterfactual lower bound, mean), so ties keep the default and a rerun gives the same answer;
7. writes the chosen source as a NEW candidate (`<id>_p`) and leaves the LLM's original untouched; `parameters.json` holds the declarations, base and chosen values, the full trace and the budget used.

The chosen source is frozen before confirmation: the protocol evaluates exactly that text. Registered skills carry `provenance.skill_class` (`pure_llm` or `llm_parameter_optimized`). The optimiser never injects logic: it only rewrites the default literal of a constant the LLM wrote.

Multiple-comparison note: a search over several candidates and parameter values selects on noisy development evidence (net-benefit standard error about 0.08), so a development pass is a hypothesis. Acceptance needs a fresh, independent confirmatory pair, which is a separate step.

## Controlled matrix (`diagnostics/discovery_matrix.py`, `diagnostics/compare_search.py`)

Four arms, Qwen2.5-Coder 7B for every role, the same objective, evidence, references, reward configuration, knowledge bundle (`K1P`) and generation settings, `screen_only` (no confirmatory seed spent):

| arm | search | optimisation | objective |
|---|---|---|---|
| `refine` | iterative refinement, critic on, the same number of programmer calls | no | fixed (`avoid_ghost_flee`) |
| `independent` | independent sampling | no | fixed |
| `independent_opt` | independent sampling | yes | fixed |
| `curriculum_opt` | independent sampling | yes | chosen by the curriculum from the trajectory evidence |

```powershell
# from the repository root
$env:PYTHONPATH='.'
# 1. look at the commands first (nothing runs)
.\.venv\Scripts\python.exe -m diagnostics.discovery_matrix --dry-run
# 2. the smallest informative run: three arms with a fixed objective, one seed, 16 calls
.\.venv\Scripts\python.exe -m diagnostics.discovery_matrix --arms refine independent independent_opt --seeds 1
# 3. all four arms, three seeds
.\.venv\Scripts\python.exe -m diagnostics.discovery_matrix --seeds 1 2 3
# 4. compare (records only)
.\.venv\Scripts\python.exe -m diagnostics.compare_search runs/exp_search --out runs/diagnostics/compare_exp_search.json
```

`compare_search` reports calls, seconds per stage and in total, structural validity, runtime reliability, distinct behaviours, development fitness, counterfactual performance, parameter-search cost and confirmation outcomes.

Confirmation is a separate, deliberate step per screened candidate that spends one fresh seed pair (never reuse a pair; the ledger records it):

```powershell
.\.venv\Scripts\python.exe -m diagnostics.discovery_matrix --confirm runs/exp_search/independent_opt/s1/discovery/<run id> --candidate <candidate id> --seeds-pair 9411 9412
# prints the command; run it, then re-run compare_search to include confirmation.json
```

Under the frozen protocol 2 the confirmatory games are drawn from the same at most 31 no-op openings as the development games (docs/EVALUATION_INTEGRITY.md), so a confirmation there is weaker evidence than its seed freshness suggests. The credible path is protocol 3 (`--integrity`, below).

```powershell
# freeze protocol 3 once, then run the matrix with --integrity (separate results root and protocol hash)
.\.venv\Scripts\python.exe -m skillforge.discovery protocol --config configs/discovery_ppo_speedrun.toml --set evaluation.ppo_relative.start_random_steps=20 --set 'evaluation.ppo_relative.pellet_accounting="reward_wrapper"' --set evaluation.ppo_relative.outside_branches=30 --out runs/protocol_ppo_speedrun_v3.json
.\.venv\Scripts\python.exe -m diagnostics.discovery_matrix --integrity --dry-run
```

## Parameter declarations: optional versus required

The protocol-3 run `runs/exp_search_p3` had 0 of 32 candidates declare a `PARAM_*` constant, so the optimiser never ran. The K1P instruction was present but sat in the middle of a 24,500-character prompt (char 6,919), and 7 of 16 sources in one arm hard-coded threshold literals (2 or 6) instead. The 7B model did not act on an optional hint.

`discovery.parameter_declarations` (default `optional`, which is the unchanged behaviour):

| value | meaning |
|---|---|
| `optional` | A skill may declare parameters. Without a valid declaration the candidate is simply not optimised. |
| `required` | Every sample must carry a valid declaration. Needs `discovery.search = independent` and a bundle with a programmer `tail` (`K1R`); the workflow refuses to start otherwise, because the model must not be rejected for something its prompt never said. |

`K1R` appends the requirement as the very last part of the programmer prompt, with a complete example reply (declaration syntax, use of each parameter, required JSON format) built only from `state.legal_actions`, `NOOP` and `len`. It contains no strategy and no game concept.

Validation (`params.validate`, status `missing | invalid | valid`): constants must follow the `PARAM_X`, `PARAM_X_MIN`, `PARAM_X_MAX` syntax with a default inside the bounds, at most three parameters, and every declared parameter must be READ inside a function (a declared but unused constant is `invalid`). `params.sensitivity` then moves each parameter to its bounds and compares development behaviour fingerprints; a skill whose behaviour does not depend on its parameters is not optimised.

Retries: in required mode a missing or invalid declaration is a schema error, so the normal format-retry loop re-asks with a targeted message that names the problem and returns the previous reply. `discovery.sampling_budget` now counts programmer CALLS (first samples plus repairs), so repairs are paid for, not free. A sample that never gets a valid declaration ends as `declaration_invalid`.

Stats (`objectives/<n>/search.json`, `metrics.search`, `diagnostics.compare_search`): `declaration_mode`, `calls_used`, `declaration_status {valid, invalid, missing}`, `declaring_candidates`, `declaration_rejections`, `declaration_failed_samples`, `valid_unused_parameters`, `eligible_for_optimization`, `optimization_attempts`, `candidates_with_changed_parameters`, `parameter_values_changed`, and `optimization_skipped` by reason: `optimization_disabled`, `evaluation_budget_exhausted`, `no_declaration`, `invalid_declaration`, `parameters_do_not_change_development_behaviour`.

### Controlled comparisons (Qwen2.5-Coder 7B, protocol 3, development evidence only)

1. Optional instructions versus required declarations: matrix arms `independent_opt` (K1P, optional) and `independent_opt_required` (K1R, required). Both use the same optimiser settings and budget. The new arm is opt-in; the default arms are unchanged.
2. The SAME frozen candidates with defaults versus optimised values: `diagnostics.parameter_ablation` re-evaluates the valid-declaration candidates of earlier runs, source unchanged, with the declared defaults and with the optimiser's chosen values. `--check-seed` also scores both on a second development pool the search never saw, which separates a real gain from selection noise.

```powershell
# protocol 3 must be frozen first (see above)
.\.venv\Scripts\python.exe -m diagnostics.discovery_matrix --integrity --arms independent_opt independent_opt_required --seeds 1 2 3 --dry-run
.\.venv\Scripts\python.exe -m diagnostics.discovery_matrix --integrity --arms independent_opt independent_opt_required --seeds 1 2 3 --root runs/exp_search_p3_decl
.\.venv\Scripts\python.exe -m diagnostics.compare_search runs/exp_search_p3_decl --out runs/diagnostics/compare_decl.json
.\.venv\Scripts\python.exe -m diagnostics.parameter_ablation --runs (Get-ChildItem runs/exp_search_p3_decl/independent_opt_required/*/discovery/* -Directory).FullName --check-seed 9031 --out runs/diagnostics/parameter_ablation.json
```

Limitations: frozen candidates come from generation, so the ablation only covers models that declared; required mode may change WHICH skills are written (the prompt is longer at the end), which is what comparison 1 measures; a gain on the search pool alone is not evidence.

## Numeric literal extraction (feasibility only, not in the workflow)

`diagnostics/numeric_literals.py` labels every numeric literal of a skill as `tunable`, `action_id`, `structural` or `constant` with syntactic, environment-independent rules; the only environment input is the adapter's action range. Rules: indexes, slices, `range` arguments and 0/1 offsets are structural; floats, ints compared with a value, keyword arguments and positional ints greater than 1 passed to a call are tunable; ints returned or compared with action-like names inside the action range are action ids.

On the 151 distinct generated sources in `runs/exp_search_p3` and `runs/exp_sampling` it found 121 tunable, 143 structural and 6 constant literals, and 102 sources (68%) with at least one tunable literal, against 0 of 32 declared parameters in `exp_search_p3`. No action ids were found, because these skills return action names. A first version misread positional call arguments such as `danger_tiles(state, 2)` as constants; adding the rule fixed that, which shows the labels are heuristic. Open risks before any use: the labels have not been checked against behaviour (a literal can be tunable by syntax and irrelevant in effect), rewriting literals into parameters would change the code the model wrote and needs the same sensitivity check as declarations, and integers like `2` can be a distance threshold or a count with the same syntax. Treat it as a candidate source of parameters for a later, separately versioned experiment.

## What the matrix can and cannot show

It can show whether independent sampling and parameter optimisation find more development-passing and counterfactually positive candidates than refinement at equal generation budgets, and what each costs. It cannot show that a discovered skill improves PPO: that is the hybrid pilot (docs/HYBRID_PILOT.md), and a skill must first be confirmed. Three seeds per arm are a screening design.
