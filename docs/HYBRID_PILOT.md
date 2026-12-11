# Preparing a controlled hybrid-PPO pilot

What exists (nothing trains by itself; `skillforge.train` and `skillforge.evaluate` are unchanged and train a hybrid run when the config asks for one):

| piece | where | what it fixes |
|---|---|---|
| frozen manifest | `python -m skillforge.discovery library snapshot` | the skills of a run, their hashes and action indices (5 + k); production manifests hold only LLM-discovered, accepted skills |
| `HybridActions` | `skillforge/skills/hybrid_env.py` | `Discrete(5 + N)`; index 5 + k runs skill k for ONE primitive step; one policy decision = one environment step |
| mask | `HybridActions.action_masks()` | primitive stationary-only mask plus skill availability; availability and the executed action come from one evaluation per state |
| telemetry | `SelectionTelemetry` (`env.telemetry.summary()`) | selection and availability rates per action, skills never chosen, interpreter cost |
| config | `[hybrid]`, `[features]` in `configs/default.toml` | `hybrid.manifest`, `hybrid.library`; `features.timers` |

Unchanged: primitive actions and their order, stationary-only masking, `features_v2`, reward objectives, `VecNormalize` reward scaling, the evaluation suites, deterministic
games. The wrapper is outermost before `Monitor`, so the inner stack sees primitive actions only. `training_hash` includes the manifest hash and `features.timers` only when
used, so every earlier run keeps its hash. A hybrid run must be masked (`mask.mode = stationary`) because unavailable skills have to be masked.

**No temporally extended actions.** A skill is one step. The multi-step `commit` of the evaluators is an evaluation device that stands in for a policy that keeps selecting the skill; it
is not an action semantics, and `STEPS_PER_SELECTION = 1` is recorded in the training metadata, so primitive-step budgets of standard and hybrid runs match exactly. Introducing options
would need its own evidence (for example that selection every step cannot reach the benefit seen in the 20-step counterfactual) and a new manifest schema.

## Separating "more actions" from "more information"

Skills read the engine timing facts (frightened time left, speeds, the scatter/chase clock) that `features_v2` does not contain, and a skill that returns `None` hands that
information to the policy through the mask. A hybrid-versus-standard difference therefore mixes two effects. Arms (same `training_hash` settings otherwise, several seeds each, equal
primitive-step budget, evaluation on the unchanged suites):

| arm | config | what it shows |
|---|---|---|
| A standard | `mask.mode=stationary` | baseline |
| B hybrid | A + `hybrid.manifest`, `hybrid.library` | skill actions and timing information through the mask |
| C information control | A + `features.timers=true` | the same timing facts as an observation, no extra actions |
| D decoy | B with a manifest of skills not selected for the task (for example accepted for another objective) | whether extra actions alone matter |

Reading: B - A is the total effect; C - A is information alone; B - C is the skill actions beyond the information; D - A is the effect of extra actions without task-relevant behaviour.
`features.timers` adds the observation key `timers` (7 values in 0..1: frightened time left of each ghost as a share of the level's frightened duration, that duration relative to 360 ticks, the time until the
scatter/chase clock changes, ghosts eaten with this pellet / 4); the other observation keys and all dynamics and rewards are identical (checked by a test).

## Commands (not run here: they train)

```powershell
# 1. freeze the skills of a library
.\.venv\Scripts\python -m skillforge.discovery library snapshot --config configs\discovery_ppo_relative.toml --library runs\spec_lib
# 2. arm A, B, C (3 seeds each; same --timesteps)
.\.venv\Scripts\python -m skillforge.train --mask stationary --timesteps 1000000 --seed 1
.\.venv\Scripts\python -m skillforge.train --mask stationary --timesteps 1000000 --seed 1 `
  --set hybrid.manifest=runs\spec_lib\manifests\<hash>.json --set hybrid.library=runs\spec_lib
.\.venv\Scripts\python -m skillforge.train --mask stationary --timesteps 1000000 --seed 1 --set features.timers=true
```

Report with each run: the manifest hash, `training_hash`, seeds, the telemetry summary (skill selection rate, never-chosen skills) and the evaluation suites.


## Readiness for the controlled positive-control pilot

What is prepared (nothing was trained to prepare it; a 512-step smoke run checked the plumbing only):

**Records.** A hybrid replay keeps the executed primitive actions in `actions` (the bare engine verifies them) and, beside them, a `hybrid` block: the policy's selected index, the availability mask at every step, the manifest hash and the action map. `replay.verify` rejects a replay whose primitive selection differs from the executed action or whose selected action was unavailable. Each step's `info` carries `hybrid_action`, `primitive_action` and `hybrid_available`.

**Telemetry in results.** `SelectionTelemetry` counts selections, availability and interpreter steps and now also measures **commitment**: consecutive selections of the same skill (run lengths, a histogram of 1, 2-4, 5-9, 10-19 and 20+, the mean and maximum), and the rate at which the policy selects a skill again when it is still available. It does not change the action semantics: one selection is one primitive step (`STEPS_PER_SELECTION = 1`), so primitive-step budgets of hybrid and standard runs are identical. Training writes `hybrid_telemetry.json` and `train_summary.json["hybrid_training"]`; every evaluation appends a line to `hybrid_eval.jsonl` (per suite, evaluation only); `meta.json` stores the manifest hash, action map and whether timing features were on. The effective commitment is what the 20-step evaluation assumes the policy does; here it is measured, not assumed.

**Matched arms** (`python -m diagnostics.hybrid_pilot --prepare`): A standard MaskablePPO, B hybrid, C standard with timing observations (`features.timers`), D hybrid with the same timing observations. All four use the speedrun reward objective explicitly, the hyperparameters of the reference speedrun run's own `config.json`, the same seeds, training budget and evaluation suites; the script asserts that the resolved configs differ only in `hybrid.*` and `features.timers`.

**Positive controls.** `skills/diagnostic.py` builds a separate library of hand-written diagnostic skills (a restrained flee, the pathfinding controller as a skill). Records say `origin = diagnostic`, the manifest is `production = false` (stored as `nonproduction_<hash>.json`), loading needs `hybrid.allow_non_production = true`, and the production library and its acceptance rules are untouched. They are not discovered skills. A skill that passed a confirmatory protocol replaces them by pointing `hybrid.manifest` at a production manifest.

```powershell
# from the repository root
$env:PYTHONPATH='.'
.\.venv\Scripts\python.exe -m diagnostics.hybrid_pilot --prepare --seeds 1 2 3          # writes runs\exp_hybrid\diagnostic_library once, checks the arms, prints 12 train commands
# run the printed commands (each is one MaskablePPO run of 1,000,000 steps); then, per run:
#   runs\<name>\train_summary.json  hybrid_telemetry.json  hybrid_eval.jsonl  evals.jsonl
```

**Remaining limitations of the comparison.**
1. Availability is information. A skill's mask bit is a function of the engine state (maze distances, ghost modes, timers) that `features_v2` does not encode, so B - A mixes "extra actions" with "extra information through the mask". D - C removes the timing part only; the maze-distance part remains, which is why the controller-clone and flee skills are positive controls for the pipeline and not clean evidence of skill value.
2. The hybrid policy's output layer is larger, so networks differ by construction.
3. A skill acts for one step per selection; whether a policy sustains it (the commitment measures) decides whether the 20-step counterfactual benefit can be realised.
4. Three seeds per arm detect only large effects. A diagnostic-skill positive control that shows no improvement points at the pipeline or the training budget, not at discovery.
5. No temporally extended options are introduced.


## First results and what they changed

The seed-1 pair (arms A and B) is analysed in [HYBRID_POSITIVE_CONTROL_RESULTS.md](research/HYBRID_POSITIVE_CONTROL_RESULTS.md): a hybrid agent with the two hand-written skills completes level 1 in 14 of 30 stochastic games against 0 of 30 for the standard agent, but it does not beat the controller-clone skill it was given, it depends on that skill (0 of 30 games with it masked), and the varied-start suite `det_noop30` holds only 6 to 8 distinct games per policy, so its "83% against 0%" is 2 of 6 against 0 of 8 distinct games. Consequences for the replication: report the distinct-game count with every deterministic suite; evaluate seeds 1 to 3 with `diagnostics/fresh_eval.py` (protocol `hybrid_eval_v1`: seeded random legal prefix, a new start state per game, the same starts for every policy, fresh seeds 11101 and 11102, the standalone controller on the same starts); treat the training run as the unit of replication; run `diagnostics/hybrid_probe.py` on every hybrid run (replay that reproduces the recorded evaluation, reliance probes, circumstance tables). Arms R1 to R7 of that document (clone only, flee only, decoy, mask-information control, degraded clone) isolate the contribution of each skill and of the mask.
