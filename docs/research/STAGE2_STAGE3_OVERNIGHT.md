# Stage 2 (LLM capability discovery) and Stage 3 (PPO integration): overnight run, 2026-12-11

Run window: 00:44 to about 03:45 (local time); total budget 8 hours. Nothing was committed or pushed. Stage 1 results, configurations, models and
frozen protocols were not modified (`.tmp/frozen_check.py`: the 8 frozen code files of `runs/protocol_option_confirm_v1.json` and
`configs/discovery_predictive_ppo_option.toml` unchanged). No Stage 1 seed was launched. No confirmatory seed was spent.

## Verdict

* **Stage 2: no LLM-discovered capability passed the development PPO-relative stage**: 28 bounded discovery runs, 186 candidates, two local models.
  Every candidate that reached the stage was worse than, or equal to, the frozen speedrun PPO at every option duration (net benefit -0.28 to +0.00;
  the gate needs at least +0.10 with a lower bound of at least 0).
* **Stage 3 was not run.** Its precondition (a suitable set of reliable LLM-discovered capabilities with sufficient evidence) was not met. No
  human-reference capability was substituted.
* **Calibration finding (most important):** the human-reference positive control `route_planner`, which improved hybrid PPO in Stage 1 seed 1
  (level-1 pellets 0.89 to 0.95, completion 0.00 to 0.20), **also fails** the development PPO-relative gate: net benefit -0.107 on the nav-v1 endgame
  objective, +0.007 on distant-pellet navigation, -0.10 in the Stage 0 option study. On the training objective (discounted speedrun return) it is
  clearly positive: +23.4 at K = 20 (lower bound +2.1). No LLM candidate has a positive lower bound on that measure. The acceptance gate and the
  quantity that predicted the Stage 1 gain disagree. This is a protocol question for you to decide; the thresholds were not changed.

## 1. What was run

| pathway | protocol | arms | models | objectives | budget per objective |
|---|---|---|---|---|---|
| reactive `skill(state)` | `configs/discovery_stage2_reactive_option.toml`, frozen as `runs/protocol_stage2_reactive_option_v1.json` (hash `e232d0c8683d7196`): PPO-relative protocol 3 integrity options + option execution (version 4), durations 1/5/20, gate 20, screen only | guided (K3R, fixed objective), autonomous (K3, curriculum from the evidence schedule) | Qwen2.5-Coder 7B, Llama 3.1 8B | pellet pursuit, dangerous-ghost avoidance, frightened-ghost pursuit, power-pellet pursuit (`configs/objectives/catalogue_stage2_reactive/`, objective statements only) | 8 programmer calls, repairs included, shortlist 3 |
| predictive nav-v1 | `configs/discovery_predictive_option_nav.toml` (unchanged; nav-v1 situations and multi-step metrics, option execution in the development stage, then the PPO-relative option tail) | guided (KP4R, fixed objective), autonomous (KP4, curriculum) | both | distant-pellet navigation, endgame cleanup (`configs/objectives/catalogue_navigation/`) | 12 calls (8 in the refine variant) |

The reactive objectives use the original one-step vocabulary, which measures these four behaviours directly. Distant-pellet navigation and endgame
cleanup use the versioned nav-v1 vocabulary (`skillforge/predictive/navigation.py`), so no one-step proxy was used for them. Thresholds are the
unchanged PPO-relative numbers in both pathways. Every run was screen only: the confirmatory seed pairs (9481/9482 reactive, 9571/9572 nav) are
still fresh. Runs were strictly sequential (one LLM and evaluator job at a time; no training ran concurrently).

Runner: `diagnostics/stage2_run.py` (one library per run under `runs/stage2/lib/`), queues `runs/stage2/queue_*.json` with
`diagnostics/stage2_queue.py`, log `runs/stage2/runs.jsonl`, `runs/stage2/queue.log`, `runs/stage2/logs/`. Summary: `python -m
diagnostics.stage2_summary` (writes `runs/stage2/summary.json`).

## 2. Results

| arm | runs | candidates | reached the PPO-relative stage | screened | dominant failures |
|---|---|---|---|---|---|
| reactive, guided, Qwen | 4 | 23 | 5 | 0 | PPO stage: net benefit < 0 (5 of 5), pellet advantage, extra deaths (4), fewer than 12 games (3); dev: coverage (7), objective effect (5) |
| reactive, guided, Llama | 4 | 20 | 0 | 0 | dev: objective effect / margin over random / success fraction (11), coverage (8), illegal actions (4), runtime errors (6) |
| reactive, autonomous, Qwen | 1 (2 objectives) | 10 | 0 | 0 | the curriculum chose dangerous-ghost avoidance twice; dev: objective effect (6), coverage (5) |
| reactive, autonomous, Llama | 1 (2 objectives) | 12 | 0 | 0 | illegal actions (6), objective effect (9) |
| nav-v1, guided, Qwen | 10 | 62 | 4 (2 distinct sources) | 0 | dev: degenerate (25), duplicates (11), insufficient evidence (11); refine variant: 0 structurally valid |
| nav-v1, guided, Llama | 6 | 59 | 1 | 0 | dev: decisive evidence (25), degenerate (22), coverage (21), runtime errors (14) |
| nav-v1, autonomous, both | 2 | 0 | 0 | 0 | the curriculum never produced a valid objective: it paired `pellet_reach_time_gain` with situation `any` on all 4 attempts, both models |

Candidates that reached the PPO-relative stage (primary reference speedrun PPO seed 2, development pool 9021 reactive / 9071 nav; net benefit at
240 steps, mean [one-sided 95% lower bound]):

| candidate | K = 1 | K = 5 | K = 20 | other failures at the gate |
|---|---|---|---|---|
| Qwen reactive dangerous-ghost avoidance `0_s3` | -0.100 [-0.169] | -0.100 [-0.205] | -0.027 [-0.136] | pellet advantage, short-term trap |
| Qwen reactive frightened-ghost pursuit `0_s3` | -0.067 | -0.147 | -0.233 [-0.425] | extra deaths +0.10 |
| Qwen reactive power-pellet pursuit `0_s2` | -0.220 | -0.267 | -0.220 [-0.469] | 5 games only, extra deaths +0.19 |
| Qwen reactive pellet pursuit `0_s3` | -0.047 | -0.020 | -0.067 [-0.193] | 8 games only |
| Qwen reactive pellet pursuit `0_s5` | -0.067 | -0.113 | -0.127 [-0.213] | extra deaths +0.13 |
| Qwen nav endgame `0_v1` / `0_s1` (same source, regenerated identically from the same seed) | +0.000 [-0.032] | -0.027 | -0.013 [-0.049] | 9 games only, pellet advantage |
| Qwen nav endgame seeds 2 and 3 (one each) | | | negative | extra deaths, 9 games or fewer |
| Llama nav endgame `0_s3` | -0.060 | -0.080 | -0.180 [-0.299] | extra deaths +0.13 |

**Exploratory option-value study** (`python -m diagnostics.stage2_option_value`: the frozen Stage 0 `diagnostics/option_study.py`, unchanged, run on
the same development pool 9071 with 120 branched states each; `runs/stage2/option_value/`). Discounted speedrun return, option minus policy:

| capability | K = 1 | K = 5 | K = 20 | net-benefit share at K = 20 |
|---|---|---|---|---|
| route_planner (human reference, positive control) | -1.1 [-2.3] | **+11.4 [+1.5]** | **+23.4 [+2.1]** | -0.100 |
| Qwen nav endgame `0_v1` | +13.4 [-2.5] | +2.0 [-15.7] | +0.4 [-30.0] | -0.050 |
| Qwen reactive dangerous-ghost avoidance | +10.2 [-7.2] | -11.6 [-21.4] | -12.5 [-29.5] | -0.217 |
| Qwen reactive pellet pursuit | -2.1 [-4.0] | -4.7 [-8.6] | -13.9 [-18.6] | -0.275 |
| Llama nav endgame `0_s3` | -0.7 [-1.5] | +6.4 [-9.3] | -7.4 [-17.7] | -0.167 |

This is development evidence only and does not accept anything. It shows two things. First, no LLM candidate shows the option value route_planner
has. Second, the acceptance gate's net-benefit share rejects route_planner even though its return gain is positive.

**Discovered capabilities:** none accepted, none screened. All 186 candidates are development-only records in `runs/stage2/lib/*/discovery/`;
no library holds a registered capability from tonight.

## 3. Failure investigation

* **Runtime errors.** Static repair and runtime repair reduced crashes. Qwen's structurally-valid rate was 1.0 in every independent run. The remaining
  errors are `None` comparisons in `applies` and undefined names (`random`). Llama crashes more (14 of 59 nav candidates unreliable) and returns masked
  actions (10 of its 32 reactive candidates fail `legal_actions`). The legality failures get no repair, because they are measured after generation.
* **Repeated code.** Code duplicates are rejected before evaluation. In the refine variant (evaluator feedback, no critic), 11 of 15 Qwen proposals
  and 9 of 13 Llama proposals repeated an earlier version. That variant also skips the static/runtime repairs, so its Qwen structurally-valid rate
  was 0.0: module-level `PARAM_X = PARAM_Y` was rejected by the validator and the same code came back. Refine was abandoned after one round of
  four runs.
* **Insufficient coverage / evidence.** Reactive: coverage below 0.3 in the declared situation. Nav: decisive evidence below 10 states.
* **NOOP degeneracy.** This is the main nav failure (47 of 121 candidates). Predictive scoring gives ties to action 0. The LLMs score only
  `pellets_eaten` over 20 simulated steps with controller continuation, and those futures tie. In the first nav pilot, 2 of the 3 shortlisted
  candidates passed every other development requirement and failed only this one.
* **Not more of the same.** The reactive arms were not rerun after 10 runs showed negative net benefit at every duration. The refine variant was
  dropped after its first round. The autonomous nav arm stopped at its curriculum failure.

## 4. Reliability changes (additive; acceptance unchanged; defaults keep earlier runs identical)

1. **tail-alias-v1** (`skillforge/predictive/evaluator.py`, `_tail_objective`). This was a bug. Every nav-v1 candidate that passed the development
   stage crashed the run with `KeyError: 'endgame_pellet_gain'`. The frozen `specialist.summarize` looks up a progress description in
   `selective.OBJECTIVE_PROGRESS`, and that table has only the four one-step metrics. Under `outcome = "reward"`, better/worse is survival then
   pellets for every metric (`ppo_relative.progress_key`). The tail is therefore given the same objective with metric `pellet_distance_gain`;
   the situation and the branch states are unchanged, and the alias is recorded in `report["protocol"]["ppo_tail_metric_alias"]`. The frozen files
   are untouched. This is why the first nav endgame run (`nav_guided_qwen_05_endgame_cleanup_s1`) has no result: it crashed on its first candidate.
   That candidate was re-evaluated after the fix (`runs/stage2/reeval/`).
2. **degeneracy-repair-v1** (`discovery.degeneracy_repair`, default false; `skillforge/discovery/sampling.py`, `config.py`, `workflow.py` pipeline record;
   `evaluator.screen_cheap` now also returns `action_hist`). It has two parts:
   - Repair: a reliable sample whose development screen is degenerate gets one targeted repair inside the same call budget. The repair message
     is the evaluator's existing degeneracy feedback and contains no strategy.
   - Screen rule: the shortlist applies the evaluator's own `non_degenerate` rule. Without it, three degenerate samples filled the shortlist, and a
     clean Llama endgame candidate was never evaluated.

   Effect: with the screen rule, that Llama candidate reached the PPO-relative stage (it failed there). The repair fired 10 times, but the repaired
   code was still degenerate in the full development stage. Neither model fixed the ties.
3. Tests: `tests/test_stage2_reliability.py` (5) plus `test_discovery`, `test_discovery_reliability`, `test_search`, `test_static_check`,
   `test_navigation` and `test_ppo_relative`: 192 tests, OK (`runs/stage2/tests.err`).

## 5. chase_edible: provenance and evidence

* Source: `runs/diagnostics/ablation/critic_seed2/skills/skill_001/v1/skill.py`. Its sha256 `8d026f67…4b137` matches its record and
  `runs/diagnostics/accepted_pilot_candidate.py`.
* What it does: it steps toward the nearest frightened ghost when that ghost is within 8 maze steps.
* Provenance: origin `llm`, provider `ollama`, Qwen2.5-Coder 7B (digest `dae161e2…`), seed 2, a fixed human objective, direct backend, refinement
  pilot (critic arm). The LLM origin is genuine.
* Acceptance: specialist protocol `0fd9204c94866b42`, which compares against the pathfinding controller, not against PPO. It was confirmed on seed
  808. The ledger records that use as `pilot-diagnostic`.
* Evidence against PPO is negative:
  - On 10 fresh specialist pools it passed every requirement once.
  - It was rejected under PPO-relative v2 (`runs/diagnostics/pilot_on_speedrun_v2.json`: net -0.085, lower bound -0.246).
  - In the option study its net was -0.137, -0.078 and -0.039 at K = 1, 5 and 20.
  - It was never evaluated under protocol 3 or with option execution on a confirmatory pool.
* Caution: the record sits in a library with `origin: llm` and an accepted specialist report, so catalogue code classifies it as a registered
  production skill (`tests/test_skills.py`). It is not suitable for Stage 3, and it should not be counted as a PPO-relative discovery.

## 6. Stage 3

Not run (Section "Verdict"). Nothing was trained; there are no PPO results, gradient-update counts, replays or heatmaps from tonight. The prepared
design is unchanged (standard, skill-aware = `hybrid.availability_only` + `hybrid.skill_obs`, single-step hybrid, multi-step hybrid K = 20; seed 1;
200k steps; speedrun reward) and can be launched once a capability set exists.

## 7. Computational cost

| item | value |
|---|---|
| discovery runs | 28, sequential (16 Qwen, 12 Llama) plus one aborted queue (2 runs, killed after the evaluator fix) |
| wall time | 109 min of discovery (Qwen 69, Llama 40) + 13 min re-evaluations and positive controls + 10 min option-value study |
| LLM time / evaluator time inside runs | 40 min generation, 62 min evaluation; about 290 LLM calls |
| one PPO-relative development evaluation | 5 to 8 min per candidate (3 references, durations 1/5/20, 150 branches, 240-step horizon) |
| confirmatory seeds used | none |

## 8. Recommendations (each needs your decision)

1. **Calibrate the acceptance gate on positive controls before more discovery.** The current gate counts states where the option is better or worse
   at 240 steps (net-benefit share ≥ 0.10). It rejects route_planner, whose return gain is positive and whose Stage 1 hybrid gain is real. Candidate
   replacement, pre-registered as a new protocol version: Stage 0's H1, a training-objective return delta with lower bound > 0 on every confirmatory
   pool, plus the existing no-harm and death bounds. This changes what acceptance means, so it is your call; nothing was changed tonight.
2. **Game-stratified branch selection.** The frozen tail takes branch states in pool order until it has 150 of them. Any capability that differs
   from PPO in more than about 12 states per game therefore fails `sample_size` (at least 12 games): route_planner (7 to 11 games), endgame
   candidates (7 to 9) and reactive candidates (5 to 8). Choosing branches round-robin across games keeps 150 states and makes them more independent.
   It needs a new protocol version, because `ppo_relative.py` is frozen.
3. **Degeneracy in predictive capabilities.** The models cannot remove ties themselves. Options:
   - a scoring-skeleton change where a tie among the best actions returns None, so the capability defers to PPO; or
   - a knowledge section that explains ties in generic terms.

   Both are versioned changes.
4. **Autonomous nav curriculum.** Show the curriculum the allowed situation/metric pairs as a table, or validate against them before asking again.
   Both models repeated the same invalid pair 4 times.
5. **Llama legality.** Add a legality probe to the runtime repair (return only actions in `state.legal_actions`). Nearly a third of Llama's
   reactive candidates (10 of 32) fail on legality.
6. **Stage 3.** Run it once one capability passes the recalibrated gate. Until then, the only capability with demonstrated option value is the
   human reference, which stays a positive control.

## 9. Files

New:
- configs: `configs/discovery_stage2_reactive_option.toml`, `configs/objectives/catalogue_stage2_reactive/` (4 objectives);
- frozen protocol: `runs/protocol_stage2_reactive_option_v1.json`;
- diagnostics: `diagnostics/stage2_run.py`, `diagnostics/stage2_queue.py`, `diagnostics/stage2_summary.py`, `diagnostics/stage2_option_value.py`;
- tests: `tests/test_stage2_reliability.py`;
- results: `runs/stage2/` (libraries, logs, queues, `summary.json`, `reeval/`, `option_value/`).

Changed (additive): `skillforge/discovery/sampling.py`, `skillforge/discovery/config.py`, `skillforge/discovery/workflow.py`,
`skillforge/discovery/evaluator.py`, `skillforge/predictive/evaluator.py`.
