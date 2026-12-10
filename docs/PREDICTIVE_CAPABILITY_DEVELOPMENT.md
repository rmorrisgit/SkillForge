# Predictive capabilities: implementation record

See also [PREDICTIVE_HEADROOM.md](PREDICTIVE_HEADROOM.md): the wrapped-environment snapshots, the generic forward model, batched stepping
(`PacmanEnv.step_many`) and the headroom diagnostics built on the same native snapshots.

This document follows `docs/ADVANCED_CAPABILITY_FEASIBILITY.md`, which recommended a native snapshot (P8) and simulated lookahead (P7). It records what was built, the design decisions, the measured performance, the limitations and the reproduction commands.

Scope and evidence:
- Development seeds only: scenarios 101, gameplay 303 and 404. All three were already in `inspected_seeds`. No confirmatory seed was used.
- No frozen protocol, threshold, reward definition or gameplay mechanic changed. Capability v3 and temporally extended options were not implemented.
- No new dependency was added. Nothing was committed or pushed.
- Work is on the local branch `predictive-capability`, created from `origin/skill-discovery` (the branch that holds the research documents).

## 1. What exists now

| Part | Files | Status |
|---|---|---|
| Native snapshots | `pacman_gym/pacman_core.c` (`pm_save`, `pm_restore`, `pm_state_hash`, `pm_snapshot_size`, diagnostics), `pacman_gym/env.py` (`Snapshot`, `save_state`, `restore_state`, `fork`, `state_hash`) | working, 9 tests |
| Bounded predictive simulation | `skillforge/predictive/simulator.py` (`Simulator`, `SimContext`, continuations, outcome facts) | working |
| Scoring-function language | `skillforge/predictive/language.py` (`compose`, `predict()` builtin, `compile_predictive`) | working |
| Reference capabilities (human-informed) | `skillforge/predictive/reference.py`: `margin_escape`, `route_planner`, `pellet_lure` | working, development-evaluated |
| Predictive tier | `skillforge/predictive/library.py` (`PredictiveLibrary`, `build_reference_library`), `skillforge/predictive/evaluator.py` (`PredictiveEvaluator`) | working |
| LLM discovery pathway | `discovery.capability_kind = "predictive"`, knowledge bundle `KP` (`knowledge/pacman/predictive.md`), `demo-predictive`, `predictive-references` CLI commands, `skillforge/predictive/mock.py` | working (mocked; no Ollama on this machine) |
| Hybrid PPO | `skillforge/skills/hybrid.py`, `skillforge/skills/hybrid_env.py` (simulator per env, `needs_simulation`, metadata) | working, smoke test passes |
| Tools | `bench/snapshot_bench.py`, `diagnostics/predictive_dev_eval.py`, `diagnostics/predictive_smoke.py` | |
| Tests | `tests/test_snapshots.py` (9), `tests/test_predictive.py` (14) | pass |

Small additive edits to existing code:
- `skills/api.py`: `build_state(..., sim=None)`, and `StateHost.sim`.
- `skills/runtime.py`: `CompiledSkill` takes its builtins, and `compile_skill` dispatches marked predictive sources.
- `discovery/scenarios.py`: `collect_scenarios(..., with_snapshots=False)`.
- `discovery/evaluator.py`: the gameplay state is built by a new `_live_state` hook. This is a pure refactor with the same behaviour.
- `discovery/workflow.py` and `sampling.py`: replies are parsed through `_parse_proposal`, and the previous code is shown through `_shown_source`.
- `discovery/config.py`: `capability_kind`, plus a `[predictive]` section that is outside `protocol_hash`.
- `discovery/cli.py`: the new commands and the predictive library default.
- `skills/library.py`: `register` refuses `predictive_dev` reports.
- `tests/test_knowledge.py`: the bundle list now includes `KP`.

## 2. Native snapshots

**Mechanism.** `pacman.c` keeps all game state in one static struct, including the xorshift RNG, every trigger and timer, the actors and the tile map in `video_ram`. A snapshot is a byte copy of the parts of that struct that game logic can read, plus the core's `pm_reset_tick`, for 2,740 bytes in total:
- `[0, audio.sample_buffer)`
- `[gfx.fadein, gfx.tilerom)`

The audio sample buffer, sokol handles, vertex buffer and decode scratch are not copied. Two independent tests check that nothing that matters was left out:
- `pm_state_hash(1)` hashes the whole struct, and the tests require it to be equal after a restore and after long lockstep play.
- The lockstep tests run through deaths, frightened ghosts (which use the RNG), level changes and game over.

**Pointer relocation (a bug found during implementation).** The active sound effects hold a callback pointer and a data pointer into the loaded library image. Every `PacmanEnv` loads its own copy of the DLL at a different address, so a raw copy made instance B call instance A's code. That code wrote into instance A's state, which means a simulation could mutate another env. The first lockstep test caught it: 2 differing bytes after one step. Snapshots now store these two pointers relative to `&state`, and `pm_restore` rebases them onto the restoring image. `pm_state_hash` hashes them the same way. The test `test_independent_instance_continues_identically_after_the_source_is_closed` closes the source env before the copy plays on.

**Python API.**
- `env.save_state()` returns a `Snapshot`: immutable bytes plus the reward baseline.
- `env.restore_state(snapshot)` accepts a snapshot from any instance and returns `(obs, info)`.
- `env.fork()` returns a new independent env in the same state.
- `env.state_hash(full=False)` hashes the native state.

An older DLL without the exports still loads (`has_snapshots = False`), so plain training does not need a rebuild. The WASM build (`pacman_wasm.c` includes `pacman_core.c`) still compiles; it was checked into a scratch output, and `web/pacman_core.wasm` was not rebuilt.

**Compatibility.**
- Engine parity: the new DLL and a build of the unmodified HEAD `pacman_core.c` ran in lockstep for 12 games and 16,219 steps (controller with 20% random actions). There were 0 mismatches in observation, reward, termination, info, timers and controller action.
- Standard PPO: identical 4,096-step MaskablePPO runs (speedrun reward, 2 envs, seed 1) in a HEAD worktree with the HEAD-source DLL and in this tree gave the same `policy.pth` hash (`de3e14bed82aa4f4`), `progress.csv`, `evals.jsonl` and `training_hash` (`bda045a95ba043c3`). Only the native library hash differs.
- Replays: the 5 shipped replays still verify. The "engine sources differ" note also appears at HEAD, so it is not new.
- The shared `pacman_gym/pacman_core.dll` was rebuilt (`python pacman_gym/build.py`). The previous binary is in `.tmp/native_backup/pacman_core_before_snapshots.dll`. It lacked `pm_timers_size`, so it could not load with this branch's `env.py` anyway.

**Benchmark** (`python bench/snapshot_bench.py`; one process on this machine, no other training job running):

| Operation | Cost |
|---|---|
| `save_state` | 2.6 µs |
| `restore_state` (includes the observation copy) | 8.6 µs |
| `env.step` (includes the observation copy) | 16.1 µs |
| Restore by replaying 400 steps from reset (the alternative) | 4.1 ms |
| `fork` (loads a private library copy) | 45 ms, once per env |
| All legal actions × 20 steps, controller continuation, one decision | 1.29 ms mean, 2.04 ms p99 |
| All three reference capabilities on one decision (shared context) | 2.38 ms mean, 4.79 ms p99 |

## 3. Bounded predictive simulation

**Design.** `Simulator` owns one private `PacmanEnv` and never steps any other env. `SimContext` is the simulation view of one decision. It snapshots the live env lazily and read-only, or uses a stored snapshot.

`ctx.outcomes(horizon, continuation)` returns one outcome record per legal primitive action, in action order. Legal means the run's primitive mask. For each action the simulator restores the root, plays that action for one step and the continuation for up to `horizon - 1` more steps, and stops early at a lost life, a cleared level or game over.

**Separation of concerns.** The simulator reports facts only and never scores. Scoring lives in the capability's `score(state, outcome)`, and the choice of action is the fixed skeleton in `language.py`.

**Outcome facts.** `knowledge/pacman/predictive.md` has the full table. The facts are:
- life lost and its step, game over, level cleared;
- pellets eaten and the step of the first dot; power pellets eaten, their step, and the dangerous ghosts near Pac-Man at that moment;
- ghosts eaten and score gained;
- minimum Manhattan distance to a dangerous ghost;
- end tile, and from it the maze distance to the nearest ghost, pellet and power pellet;
- escape room: tiles within 10 steps that Pac-Man reaches strictly before every dangerous ghost;
- pellets left and stranded pellets;
- frightened ghosts and frightened time left.

Maze distances use an all-pairs table that is computed once per maze (about 0.1 s).

**Shared computation and budget.**
- Every capability resolved at one decision shares one `SimContext`. Outcomes are cached per `(horizon, continuation)`, so `margin_escape` and `route_planner`, which both use (20, controller), share their rollouts.
- While Pac-Man moves, NOOP and his current heading are the same engine input, so that rollout is computed once. The test `test_shared_heading_rollout_equals_a_direct_branch` checks this, and 8,889 of 8,889 checked pairs were identical.
- Budget: at most 1,200 simulated steps per decision (`max_sim_steps`) and a horizon of at most 60. Past the budget, `predict()` raises a budget error and the capability is unavailable for that state.
- `predict()` charges 4 interpreter steps per requested simulated step, whether the result was cached or not. Interpreter cost is therefore a deterministic function of the state.

**Chosen defaults** (configurable per capability through `HORIZON` and `CONTINUATION`):
- Horizon 20 steps, with the controller continuation. P7 measured this as the best of the cheap settings (0.667 advice quality on the controller oracle). It costs about 1.3 ms per decision.
- Alternatives: `keep` (no input) and `hunt` (walk toward the nearest frightened ghost, otherwise the controller).
- A PPO-policy continuation is not provided. It would run the network inside every rollout (see section 9).

## 4. Predictive capability format

The author writes only `score(state, outcome)`, which returns a number or `None`. Optionally the author also writes:
- `applies(state)`, which avoids any simulation when it returns False;
- `HORIZON` and `CONTINUATION`;
- `PARAM_*` literals.

`compose()` adds the marker `CAPABILITY_KIND = "predictive"`, the missing defaults and the standard `skill(state)` skeleton. The skeleton plays the best-scored legal action; ties go to the lower action id, and if every score is `None` the capability returns `None`.

The composed text is an ordinary skill source, so the following apply unchanged:
- the single-step contract (one call, one primitive action);
- the validator, fingerprints and parameter search;
- library hashes and manifests;
- `HybridActionSpace`.

Only sources with the marker are compiled with `predict()`. Reactive skills compile exactly as before and fail validation if they name `predict`. Without a simulator (an old call site), a predictive capability returns the error `no_simulator` and is unavailable. It never guesses.

## 5. Reference capabilities (human-informed)

These three are written by hand from `ADVANCED_GAMEPLAY_RESEARCH.md` (CAP-2, CAP-6 and CAP-8). They carry `origin = origin_class = "human_reference"` and live only in a predictive library, never in a production library. They are not LLM discoveries.

| Capability | Applies | Scoring (summary) | Settings |
|---|---|---|---|
| `margin_escape` | dangerous ghost ≤ `PARAM_TRIGGER` (7) maze steps | 1. Survive longest. 2. Most escape room. 3. Farther from ghosts. 4. Pellets. | 20, controller |
| `route_planner` | pellets left, no ghost within 5 | Pellets eaten, first pellet soonest; penalties for distance to the next pellet, newly stranded pellets, passing within 3 of a ghost, and reversals. A lost life is unacceptable. | 20, controller |
| `pellet_lure` | power pellet left, none frightened, ghost ≤ 12 | Eat the pill only with ≥ `PARAM_NEAR` (2) ghosts near, then hunt (rewarding ghosts eaten); otherwise approach without eating. A lost life is unacceptable. | 30, hunt |

**Development tuning (disclosed).** The first `route_planner` cleared slowly: 443 pellets against the controller's 672 on gameplay seed 303. A replanning lookahead with a controller continuation postpones turns, because each delay costs nothing within the horizon. The fix was:
- add the generic fact `first_pellet_step` and an earliness term;
- add a ghost-proximity term;
- shorten the horizon from 30 to 20.

These were chosen on gameplay seed 303, so the 303 numbers below are optimistic for `route_planner`. Seed 404 was not used for any choice.

**Bounded development evaluation** (`python -m diagnostics.predictive_dev_eval`). Forced use means the capability plays wherever it is available and the controller plays elsewhere. Each table uses 8 matched episodes with a 3,000-step limit. The gated-random control plays a random legal action exactly where the capability is available.

Seed 303:

| Policy | Steps | Deaths / 1000 steps | Score | Pellets | Level 1 cleared | Acted on |
|---|---|---|---|---|---|---|
| Controller alone | 2155 | 1.28 | 7831 | 672 | 0.88 | 0 |
| + flee-within-3 (reactive control) | 2500 | 0.85 | 8295 | 708 | 0.88 | 0.12 |
| + `margin_escape` | 3000 | 0.08 | 8778 | 713 | 1.00 | 0.34 |
| + gated random (`margin_escape` availability) | 628 | 4.78 | 2342 | 215 | 0.12 | 0.11 |
| + `route_planner` | 2961 | 0.97 | 9026 | 752 | 1.00 | 0.76 |
| + gated random (`route_planner` availability) | 1346 | 2.23 | 1809 | 154 | 0.00 | 0.69 |
| + `pellet_lure` | 3000 | 0.33 | 9230 | 723 | 1.00 | 0.37 |
| + gated random (`pellet_lure` availability) | 577 | 5.20 | 1986 | 186 | 0.00 | 0.24 |

Seed 404 (not used for tuning):

| Policy | Steps | Deaths / 1000 steps | Score | Pellets | Level 1 cleared |
|---|---|---|---|---|---|
| Controller alone | 2141 | 1.17 | 7840 | 657 | 0.62 |
| + flee-within-3 | 2778 | 0.72 | 9904 | 789 | 1.00 |
| + `margin_escape` | 3000 | 0.00 | 8882 | 730 | 1.00 |
| + `route_planner` | 2974 | 0.80 | 8989 | 752 | 1.00 |
| + `pellet_lure` | 3000 | 0.33 | 7665 | 674 | 1.00 |

Paired branches compare the capability's first action with each baseline action from the same snapshot, with the controller for 60 steps afterwards. Development states come from scenario seed 101. Each cell is life-lost rate / mean pellets eaten:

| Capability | States | Differs from controller | Capability | Controller | Random legal | NOOP |
|---|---|---|---|---|---|---|
| `margin_escape` | 49 | 20 | 0.245 / 8.9 | 0.286 / 8.8 | 0.286 / 8.7 | 0.306 / 8.4 |
| `route_planner` | 150 | 12 | 0.053 / 19.0 | 0.040 / 19.0 | 0.073 / 18.6 | 0.067 / 18.8 |
| `pellet_lure` | 95 | 33 | 0.095 / 11.7 | 0.084 / 11.5 | 0.158 / 11.0 | 0.116 / 11.4 |

Distinct behaviour, measured on development states where both capabilities of a pair are available:

| Pair | States | Same move |
|---|---|---|
| `margin_escape` / `route_planner` | 20 | 0.55 |
| `margin_escape` / `pellet_lure` | 39 | 0.69 |
| `route_planner` / `pellet_lure` | 76 | 0.63 |

Availability on development states: `margin_escape` 0.16, `route_planner` 0.90, `pellet_lure` 0.32.

Cost per call on development states:

| Capability | Mean | p99 | Interpreter steps, mean | Interpreter steps, max |
|---|---|---|---|---|
| `margin_escape` | 0.35 ms | 1.6 ms | 314 | 1,044 |
| `route_planner` | 1.45 ms | 2.1 ms | 1,033 | 1,217 |
| `pellet_lure` | 0.61 ms | 2.5 ms | 492 | 1,179 |

All are far below the 20,000-step budget and the 8,000-step mean bound.

**Reading.**
- Under forced use, all three beat the controller on survival on both seeds. The gated-random controls collapse, so the benefit comes from each capability's choice, not from its gate.
- `margin_escape` and `pellet_lure` reach the 3,000-step limit in every episode, so their survival is capped by the limit.
- `pellet_lure` gains score on seed 303 but not on 404, where flee-within-3 scores higher.
- The paired-branch differences are small at these sample sizes (20 to 33 differing states) and are not resolvable. This matches the earlier finding that one-step advice is hard to separate from noise.
- Under the predictive tier's own development evaluation (objective metric plus gameplay non-inferiority), `margin_escape` passes on `danger_near/danger_distance_gain`. `pellet_lure` fails `power_pellet_distance_gain`, because waiting to lure is not approaching. That is the metric-menu limit noted in the feasibility document.

## 6. Predictive autonomous discovery

`discovery.capability_kind = "predictive"` (default `"reactive"`) switches one thing: what the programmer writes. Everything else is reused:
- curriculum and objective menu;
- both search strategies (refine with critic, independent sampling with code and behaviour deduplication);
- format retries, seeds, parameter optimisation (`PARAM_*` in the scoring function), call recording and provenance.

The predictive-specific pieces are:
- **Knowledge bundle `KP`** (K1 plus `predictive.md`). It explains the format and the outcome facts, and its tail says not to write `skill`. K0, K1, K1P, K1R and K2 are unchanged. `SKILL_API.md` is unchanged, so earlier prompts are byte-identical.
- **Parsing.** `workflow._parse_proposal` composes the reply. A reply that is not a scoring function counts as unreadable and gets a targeted repair within the format-retry budget; it is never treated as a behavioural revision. Previous code is shown without the skeleton.
- **Evaluation.** `PredictiveEvaluator` is a `SkillEvaluator` whose development states carry snapshots and whose gameplay states carry a simulator. Its stages:
  1. structural;
  2. the existing objective behaviour requirements, plus non-degeneracy;
  3. a paired-branch advice diagnostic, which does not gate;
  4. the existing gameplay non-inferiority requirements with the `[acceptance]` thresholds unchanged.

  The report says `protocol.mode = "predictive_dev"` and `evidence_level = "development"`. Only development seeds are used.
- **Registration.** An accepted candidate goes into the `PredictiveLibrary` with origin `llm_predictive` (a real Ollama provider is required) or `mock_predictive`. The record keeps the objective, the report, the simulation settings and the provenance. `Library.register` refuses `predictive_dev` reports, so a predictive candidate can never become a production skill.

**Mocked demonstration** (`python -m skillforge.discovery demo-predictive`; about 25 s):
1. The scripted programmer first writes `skill(state)`. This is rejected as unreadable, and the targeted repair counts as 1 format retry.
2. A scoring function that prefers futures that lose a life is evaluated and rejected (`objective_effect`, `margin_over_random`, `success_fraction`).
3. The critic reviews it.
4. A survival-and-room scoring function is accepted and registered as `pred_001` (`mock_predictive`).

`--search independent --set discovery.optimize_parameters=true` runs the same script through independent sampling. That run found one code duplicate and ran 5 optimiser evaluations, and the defaults were kept. Real models are needed for a discovery result; Ollama is not installed on this machine, so no real model was run.

## 7. Hybrid PPO integration (experimental configuration)

A manifest of predictive capabilities loads into the unchanged `HybridActionSpace`. The manifest is `production = false`, so it needs `hybrid.allow_non_production = true`.

How the wrapper works:
- When the space contains a predictive capability (`space.needs_simulation`), `HybridActions` creates one private `Simulator` per env.
- At each decision it passes a `SimContext` of the live env to `resolve()`.
- One policy decision is still one primitive step, so the single-step contract is unchanged.
- Checkpoint metadata gains `hybrid.predictive`: each capability's horizon and continuation, and the per-decision budget. Runs without predictive skills write no new key.

**Smoke test** (`python -m diagnostics.predictive_smoke --out runs/predictive_smoke/final`; all 10 checks pass):
- Mask: 600 env steps with a seeded random policy over the available hybrid actions. The mask was always 8 long and its primitive part always equalled the run's primitive mask. Every recommendation was a legal primitive action, and every executed action was the stored resolution's.
- Live env: resolving, which simulates, left the native state byte-identical (whole-struct hash) at every step.
- Training: hybrid MaskablePPO, 4,096 steps, 2 envs, completed. The final evaluation ran and the metadata lists the 3 predictive skills. Training telemetry: the policy chose the capabilities 123, 930 and 140 times out of 4,096 decisions.
- Inspection: the existing tools work. `skillforge.evaluate` runs on the run, `hybrid_eval.jsonl` and `hybrid_telemetry.json` hold selections and availability, and `skillforge.replay.record` produced a replay whose 955 capability selections out of 1,115 steps verify.
- Standard env: from the same config without `hybrid.*`, it has no hybrid wrapper and no simulator. Section 2 shows that standard training is byte-identical to HEAD.

**Cost.**
- Resolution takes 2.4 ms mean and 6.0 ms p99 per decision for all three capabilities.
- Smoke training ran at 104 to 185 steps/s, including evaluation, against 548 steps/s for the same standard config.
- A 1M-step 8-env run would add roughly 40 minutes of serial simulation (`DummyVecEnv`). That is an estimate; no such run was launched.

## 8. Limitations

- **Continuation mismatch.** The planner simulates the pathfinding controller after the first step, but in hybrid PPO the learned policy plays on. P7 found lookahead pays off only when it simulates the policy that follows. The forced-use gameplay above has the controller in control, so it is the favourable case.
- **Evidence.** Everything here is development evidence from a few seeds:
  - 8 episodes per gameplay table;
  - 49 to 150 branch states;
  - the 3,000-step limit caps the survival measures.
  Nothing here is confirmatory.
- **Reference capabilities.** They are untuned beyond what section 5 discloses. `route_planner`'s weights were adjusted on gameplay seed 303. `pellet_lure` fails its menu metric by design.
- **Objective menu.** The predictive tier reuses the reactive objective metrics, which are one-step distance gains. They do not measure what predictive capabilities optimise, such as margin, ghosts near at the pill, or clearing time. The gameplay non-inferiority stage carries most of the signal.
- **Advice diagnostic.** It uses the same continuation as the default planner, so it is not independent evidence. It is reported and never gates.
- **Outcome facts.** End facts are undefined after a lost life, a cleared level or game over. Ghost distance during the rollout is Manhattan, not maze distance, for cost reasons.
- **Cost.** It is about 4× a reactive skill library per decision, and in `DummyVecEnv` it is serial across envs.
- **No real LLM run.** The predictive discovery pathway has only been exercised with scripted replies.

## 9. Future investigations (not started; outside this assignment)

- A continuation that runs the frozen PPO reference policy, at a batched or reduced cost, to address the continuation mismatch.
- A predictive objective menu: margin, ghosts near at the pill, steps to clear. Adding it would be a new, separately frozen tier version.
- Real Ollama runs of the predictive pathway (KP, independent sampling) against the human references, with novelty measured as agreement with them.
- Hybrid PPO runs at full budget with the predictive manifest, against arm A and a gated-random decoy manifest.
- `SubprocVecEnv` to parallelise simulation across envs.

## 10. Reproduction

```
.\.venv\Scripts\python pacman_gym\build.py                                          # rebuild the native core with snapshots
.\.venv\Scripts\python -m unittest tests.test_snapshots tests.test_predictive       # 23 tests, about 15 s
.\.venv\Scripts\python -m unittest discover -s tests -t .                           # full suite: 442 tests, about 6 min
.\.venv\Scripts\python bench\snapshot_bench.py                                      # section 2 benchmark
.\.venv\Scripts\python -m diagnostics.predictive_dev_eval --out runs\predictive_dev_eval\final_303
.\.venv\Scripts\python -m diagnostics.predictive_dev_eval --out runs\predictive_dev_eval\final_404 --gameplay-seed 404
.\.venv\Scripts\python -m skillforge.discovery demo-predictive                      # mocked predictive discovery (refine)
.\.venv\Scripts\python -m skillforge.discovery demo-predictive --search independent --set discovery.optimize_parameters=true
.\.venv\Scripts\python -m diagnostics.predictive_smoke --out runs\predictive_smoke\final
```

Real predictive discovery, which needs `ollama serve` and a pulled model (not run here):

```
.\.venv\Scripts\python -m skillforge.discovery run --backend direct --set discovery.capability_kind=predictive --set discovery.knowledge=KP `
    --set discovery.search=independent --set llm.model=qwen2.5-coder:7b --objective-file configs\objectives\avoid_ghost_flee.json
```

Experimental hybrid PPO with the reference capabilities (not run beyond the smoke test):

```
.\.venv\Scripts\python -m skillforge.discovery predictive-references                # writes runs\predictive_library and prints the manifest path
.\.venv\Scripts\python -m skillforge.train --name pred_hybrid_s1 --set 'mask.mode="stationary"' --set 'reward.objective="speedrun"' `
    --set 'hybrid.manifest="runs/predictive_library/manifests/nonproduction_<hash>.json"' --set 'hybrid.library="runs/predictive_library"' `
    --set 'hybrid.allow_non_production=true'
.\.venv\Scripts\python -m skillforge.replay record runs\pred_hybrid_s1 --suite det_fixed --out runs\pred_hybrid_s1\replay.json
```

The current reference manifest is `runs/predictive_library/manifests/nonproduction_97654a266b075f7a662f91ee943c8d82841906295afdffff0dd31fa1f3f5c4de.json`.

**Known pre-existing failure.** `tests.test_feasibility_tools.GateWrapperTests.test_catalogue_is_labelled_and_compiles` fails identically at HEAD. It needs earlier `runs/` artifacts (LLM candidates) that are not on this machine.

## 11. Running predictive discovery with a real local LLM

### 11.1 Status of this machine (checked 2026-12-09)

| Item | Found |
|---|---|
| Ollama binary, models directory, process | none |
| Ports 11434 (Ollama), 1234 (LM Studio), 8080 (llama.cpp) | closed |
| `check-llm --config configs/discovery_predictive.toml` | `NOT FOUND` for all three roles |
| CrewAI in `.venv` | not installed. It is not needed: the config uses `backend = "direct"` |
| GPU | NVIDIA RTX 4050 Laptop, 6,141 MiB, driver 610.74 |
| RAM, disk free on C: | 15.7 GB, 86 GB |

The code supports one real backend: an Ollama server over HTTP (`skillforge/discovery/llm.py`). LM Studio and llama.cpp servers are not supported.

### 11.2 Install and configure (once)

```
winget install Ollama.Ollama          # or the installer from https://ollama.com/download
ollama pull qwen2.5-coder:7b          # about 4.7 GB; llama3.1:8b (about 4.9 GB) is the alternative
ollama list                           # the exact model name to use
.\.venv\Scripts\python -m skillforge.discovery check-llm --config configs\discovery_predictive.toml
```

The Ollama app starts the server on `127.0.0.1:11434` automatically. If it is not running, use `ollama serve`. `check-llm` must report `available, digest ...` for curriculum, programmer and critic. All three use the same model. For another model, add `--set llm.model=llama3.1:8b` to every command below.

A 7B Q4 model with the 12,288-token context fits mostly into 6 GB of VRAM. Ollama moves layers to the CPU when it does not fit, which is slower but works. `timeout_s = 900` allows for that.

### 11.3 The bounded configuration (`configs/discovery_predictive.toml`)

- **Model and context:** `qwen2.5-coder:7b`, temperature 0.4, `num_ctx = 12288`. The measured programmer prompt is about 7,000 tokens (26,553 characters with the KP bundle), so the default 8,192 would leave too little room for the reply. `max_tokens = 1536`.
- **Search:** `direct` backend, `capability_kind = "predictive"`, knowledge `KP`, independent search.
  - Up to 6 programmer calls per objective, format repairs included.
  - 2 shortlisted candidates get the full predictive development evaluation (about 25 to 60 s each).
  - Parameter search: at most 4 evaluations per candidate and 8 in total.
  - No critic calls.
- **Library:** `runs/predictive_llm_library`, separate from the human references in `runs/predictive_library`.
- **Expected cost:** 6 LLM calls plus about 2 to 5 minutes of evaluation. Each LLM call takes about 0.5 to 3 minutes on this GPU (estimate; no model has run here).

### 11.4 Discovery, inspection, evaluation

Use a fixed objective for the first run. `avoid_ghost_flee` (`danger_near` / `danger_distance_gain`) is the one `margin_escape` passes, so the LLM result and the reference can be compared on the same terms.

```
# 1. discover (writes runs\predictive_llm_library\discovery\<run_id>\ and, if a candidate is accepted, a record)
.\.venv\Scripts\python -m skillforge.discovery run --config configs\discovery_predictive.toml --objective-file configs\objectives\avoid_ghost_flee.json
#    optional second objective (pellet progress near ghosts):
.\.venv\Scripts\python -m skillforge.discovery run --config configs\discovery_predictive.toml --objective-file configs\objectives\avoid_ghost_progress.json

# 2. inspect
.\.venv\Scripts\python -m skillforge.discovery library list --config configs\discovery_predictive.toml
.\.venv\Scripts\python -m skillforge.discovery library show pred_001 --config configs\discovery_predictive.toml
#    every candidate, accepted or not: runs\predictive_llm_library\discovery\<run_id>\candidates\<id>\{skill.py, proposal.json, evaluation.json, candidate.json}
#    the exact prompts and raw replies: ...\<run_id>\llm_calls.json; search statistics: ...\objectives\0\search.json

# 3. re-evaluate any candidate file (composed capability or a bare scoring function); nothing is registered by this
.\.venv\Scripts\python -m skillforge.discovery evaluate runs\predictive_llm_library\discovery\<run_id>\candidates\0_s1\skill.py `
    --objective-file configs\objectives\avoid_ghost_flee.json --config configs\discovery_predictive.toml --out runs\predictive_llm_library\eval_0_s1.json

# 4. freeze a manifest of the LLM-discovered capabilities only (an origin is required; origins are never mixed)
.\.venv\Scripts\python -m skillforge.discovery library snapshot --origin llm_predictive --config configs\discovery_predictive.toml
```

If no candidate passes, the run reports `rejected_budget_exhausted` and registers nothing. The candidates and their evaluation reports remain in the run directory. The evaluator is the only way into the library, and there is no manual override. A rerun with another seed (`--set llm.seed=2`) is a new, independently recorded attempt.

### 11.5 Three capability classes, never mixed

| Class | Produced by | Record `origin` | Library | Can be called a discovery |
|---|---|---|---|---|
| Human reference | hand-written, `skillforge/predictive/reference.py` | `human_reference` (`provenance.human_written = true`) | `runs/predictive_library` | no |
| Mock-generated | scripted replies (`demo-predictive`, `MockProvider`) | `mock_predictive` (run origin `mock`) | a temporary directory unless `--library` is given | no |
| LLM-discovered | a real Ollama reply, accepted by the predictive development evaluation | `llm_predictive` (`provenance.provider = "ollama"`, model digest and seeds recorded; `skill_class` is `pure_llm` or `llm_parameter_optimized`) | `runs/predictive_llm_library` | yes, at development evidence level |

The origin is derived from the provider object, not from configuration, so a mock run cannot produce an `llm_predictive` record. `library snapshot` refuses a manifest that mixes origins. Each manifest row carries its origin, and the training run's `config.json` names the manifest.

### 11.6 Hybrid PPO: training and replays (not started; approval needed)

There are three matched arms. All use the speedrun reward, the stationary mask, seed 1, 1M steps, 8 envs and default evaluation; they differ only in `hybrid.*`. The commands avoid inner quotes, which Windows PowerShell 5.1 strips from native arguments; `--set` reads bare words as strings.

```
# arm A: standard MaskablePPO (no capabilities)
.\.venv\Scripts\python -m skillforge.train --name pred_A_std_s1 --set mask.mode=stationary --set reward.objective=speedrun --set train.seed=1

# arm H: the three HUMAN-REFERENCE predictive capabilities (manifest already written)
.\.venv\Scripts\python -m skillforge.train --name pred_H_ref_s1 --set mask.mode=stationary --set reward.objective=speedrun --set train.seed=1 `
    --set hybrid.manifest=runs/predictive_library/manifests/nonproduction_97654a266b075f7a662f91ee943c8d82841906295afdffff0dd31fa1f3f5c4de.json `
    --set hybrid.library=runs/predictive_library --set hybrid.allow_non_production=true

# arm L: the LLM-DISCOVERED predictive capabilities (manifest path printed by `library snapshot --origin llm_predictive`)
.\.venv\Scripts\python -m skillforge.train --name pred_L_llm_s1 --set mask.mode=stationary --set reward.objective=speedrun --set train.seed=1 `
    --set hybrid.manifest=runs/predictive_llm_library/manifests/nonproduction_<hash>.json `
    --set hybrid.library=runs/predictive_llm_library --set hybrid.allow_non_production=true
```

Add `--set train.total_timesteps=20000` to any arm for a quick check before the full run. Seeds 2 and 3 use `--name ..._s2 --set train.seed=2`, and so on.

Inspection and replays (the same for every arm; `--out` keeps replays out of the browser index):

```
.\.venv\Scripts\python -m skillforge.evaluate runs\pred_H_ref_s1 --no-save                   # re-run the evaluation suites
#   runs\<run>\hybrid_eval.jsonl        selections and availability per capability at each evaluation
#   runs\<run>\hybrid_telemetry.json    training-time selection counts, availability, run lengths
#   runs\<run>\meta.json -> hybrid      action map, manifest hash, predictive horizon/continuation per capability
.\.venv\Scripts\python -m skillforge.replay record runs\pred_H_ref_s1 --suite det_fixed --out runs\pred_H_ref_s1\replay_det_fixed.json
.\.venv\Scripts\python -m skillforge.replay verify runs\pred_H_ref_s1\replay_det_fixed.json
```

A replay's `hybrid.selected` and `hybrid.action_map` show which capability was chosen at each step. To show it in the browser demo, record without `--out`; that writes to `pacman_gym/web/replays/` and adds it to `index.json`.

**Runtime estimate** (not measured at this scale):
- Arm A: about 10 to 15 minutes (622 s measured earlier for 1M steps).
- Arm H: about 1 to 1.5 hours. Capability resolution costs 2.4 ms per decision and runs serially across the 8 `DummyVecEnv` envs, so 1M steps add about 40 minutes, and the periodic evaluations take longer too.
- Arm L: between the two, depending on how many capabilities were discovered.

**Verified on this machine** with the commands above at 2,048 steps: a `mock_predictive` library from `demo-predictive` went through snapshot, hybrid MaskablePPO training, replay recording and replay verification. The capability appears in `meta.json` as `pred_001@v1` (horizon 16, controller continuation).
