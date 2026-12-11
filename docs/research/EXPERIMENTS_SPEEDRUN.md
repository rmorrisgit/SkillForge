# Speedrun discovery experiments

Goal: autonomously generated skills that improve first-level completion and speed of a speedrun PPO policy, tested through the hybrid action space. This document fixes the
reference policies, the evaluation, the experiment matrix, the commands, the expected runtimes and the comparison metrics before any experiment runs.

## 1. Reference policy selection

**Rule (fixed before it was applied).** A reference stands for the policy class a hybrid agent will start from. It is chosen by configuration, never by the best number: among runs of
the same configuration the reference is the seed whose completion rate on fresh matched games is the median, not the best or the worst. Secondaries cover other policy classes.

**Evidence.** Recorded training-time evaluations (all checkpoints, `diagnostics/reference_selection.py --recorded`) and 100 fresh matched games per final model (seed 9600, no-op starts 0 to 30,
deterministic actions, `--fresh`):

| run | ent_coef | recorded: completion, second half of training (max over checkpoints) | fresh 100 games: completed (95% interval) | pellets of level 1 | deaths per 1000 steps |
|---|---|---|---|---|---|
| speedrun seed 1 | 0.05 | 0.078 (0.23) | 2 (0.6 to 7%) | 0.937 | 3.53 |
| **speedrun seed 2** | 0.05 | 0.033 (0.07) | **4 (1.6 to 9.8%)** | 0.905 | 3.39 |
| speedrun seed 3 | 0.05 | 0.200 (**0.47**) | 7 (3.4 to 13.7%) | 0.907 | 4.13 |
| speedrun ent_coef 0.01, seed 1 | 0.01 | 0.100 (0.17) | 6 (2.8 to 12.5%) | 0.922 | 3.81 |
| speedrun ent_coef 0.02, seed 1 | 0.02 | 0.000 | 0 (0 to 3.7%) | 0.943 | 3.85 |
| speedrun gamma 0.995 | 0.05 | 0.078 (0.20) | 0 (0 to 3.7%) | 0.939 | 3.55 |
| speedrun life penalty 250 | 0.05 | 0.000 | 2 (0.6 to 7%) | 0.890 | 3.06 |
| balanced | 0.05 | 0.056 (0.10) | 1 | 0.915 | 3.70 |
| score | 0.05 | 0.000 | 0 | 0.878 | 4.09 |

What this says:

* **The ent_coef 0.01 advantage is not confirmed.** Its fresh completion (6%, interval 2.8 to 12.5%) overlaps every default-configuration seed (2%, 4%, 7%). It is one seed. A single recorded
  evaluation of 0.47 (seed 3) fell to 7% on fresh starts: completion near 5% cannot be told apart with 30 games, so no checkpoint is chosen for its best evaluation.
* **Stalls are gone and the binding failure is survival.** Every speedrun policy reaches 89 to 94% of the first level's pellets on average, then loses its three lives (3.1 to 4.1 deaths per 1000
  steps against 1.25 for the controller). Completion is therefore mostly a survival problem, which matches ghost avoidance being the primary weakness.
* The speedrun objective makes the policies collect pellets 0.90 to 0.94 of a level against 0.88 for score: better completion *potential*, not yet completion.

**Decision** (`configs/discovery_ppo_speedrun.toml`):

| role | reference | why |
|---|---|---|
| primary | `speedrun_1M_maskstationary_seed2` (MaskablePPO, stationary mask, speedrun reward, ent_coef 0.05) | median-completion seed of the three default-configuration speedrun runs; the configuration the hybrid pilot will train as its standard arm |
| secondary | `speedrun_1M_maskstationary_ent001_seed1` | the only different policy class (ent_coef 0.01); a skill must not harm the policy that may become the baseline |
| secondary | `score_1M_maskstationary_seed1` | retained as requested |

Not used for gating: speedrun seeds 1 and 3. Every extra secondary adds a `no_harm` requirement with sampling noise, which makes acceptance rarer for statistical reasons, not quality ones.
They are the **transfer check**: a skill that passes should also not hurt them (`python -m diagnostics.whole_game --ref-run runs/speedrun_1M_maskstationary_seed1`).

## 2. Verified before use

| check | result |
|---|---|
| model file hashes pinned in the config | sha256 `9b4615ad...` (primary), `dff7e98d...`, `13e6d526...`; a different file stops the evaluation |
| the pinned files are each run's final model (1,001,472 steps), not the 1M checkpoint | yes (hashes differ from `checkpoints/model_1000000_steps.zip`) |
| evaluation reproducible with the rebuilt engine | `diagnostics.verify_references`: all three re-evaluations are identical to the recorded final evaluations (score, deaths, steps, levels, completion) although the library was rebuilt after training (a read-only timers accessor was added; the game is unchanged) |
| deterministic branch replay | every replayed branch point is compared with its stored state (`replay_integrity`); tests pass on real checkpoints |
| confirmatory seeds fresh | `9341, 9342` (not in `inspected_seeds`, not in the ledger, not used by any test); tests use their own `9990..9992`; `9001, 9301, 9302, 9400..9801` were retired |
| frozen protocol | `runs/protocol_ppo_speedrun_v1.json` (hash `b34037ac5e9680fa`; ignores seeds and `screen_only`, so screening and confirmation share one hash) |

## 3. Is the evaluation aligned with speedrunning?

Review of what the protocol measures against the speedrun goal (first-level completion, quickly):

| quantity | measured by | aligned? |
|---|---|---|
| survival, death rate | `no_catastrophic_downside` (extra lives lost, upper bound), death dominates every better/worse label | yes, and it is the binding constraint |
| pellet efficiency | v1: only through a 3-pellet band when the objective is pellet-based; **v2: `pellet_advantage` and the label itself** | v1 no, v2 yes |
| first-level completion probability | not observable in a 240-step branch (a level takes 800 to 1100 steps) | **no**: measured by the whole-game check and the hybrid pilot |
| completion time | `clear_steps_median` (evidence and whole-game check), not gated | reported only |
| native game score | v1 label and `score_advantage`; **removed from v2** (the speedrun reward ignores it) | v1 no, v2 n/a |
| speedrun return | 10 per pellet, 1000 per level, -0.5 per step. Over a fixed horizon the step term cancels in a paired difference, so the change is 10 x the pellet change | reported (`pellet_delta_ci`), gated through `pellet_advantage` in v2 |
| conditional usefulness | strata by distance to danger and frightened time, descriptive; the counterfactual is only taken where the skill acts | partly |

**Why a v2 is justified (data, not preference).** The ghost-chasing pilot candidate (diagnostic artifact, distance-capped chase of the nearest frightened ghost) was evaluated against the
speedrun primary and both secondaries:

| protocol | verdict | basis |
|---|---|---|
| v1 (score and the objective's progress) | **passes screening**, net benefit +0.34 (lower bound +0.18), score +102 per state | better = more points and ghosts eaten |
| pellets, same states | **-0.5 per state** (lower bound -6.5); extra-death bound only +0.03 | the skill saves no lives and no time |
| v2 (survival, then pellets) | **rejected**: net benefit -0.09 (lower bound -0.25), pellet advantage lower bound -6.5, harms the ent_coef 0.01 reference | |
| whole game, speedrun primary, skill forced where it applies (60 matched games) | completions 2 to 0, pellets per game 230 to 204, speedrun return 1,904 to 1,647, deaths unchanged | agrees with v2, not with v1 |

v1 accepts a skill that earns points for a policy whose reward does not value points. v2 is that single change: the outcome that decides better or worse. It is a separately versioned variant
(`evaluation.ppo_relative.outcome = "reward"`, protocol 2); v1 remains and runs on the same references with `--set evaluation.ppo_relative.outcome=objective`. No numeric threshold was changed;
`score_advantage` is replaced by `pellet_advantage` (same 0 lower bound), so the count of requirements is the same. Documented in [PPO_RELATIVE.md](../PPO_RELATIVE.md) section 7.

## 4. Experiments

All discovery runs are **screening runs** (`screen_only = true`): they stop after the development stages and spend no confirmatory seed. A confirmatory pair is single-use, so each shortlisted
candidate gets its own pair later (section 5).

Evidence (already built, `runs/evidence_speedrun_v1.json`, 40 matched games per policy): speedrun primary 3.18 deaths per 1000 steps (controller 1.25), completion 5 of 40 (controller 36 of 40),
100% of its 120 deaths had a dangerous ghost within 2 tiles, median 40 pellets still on the map at death, 3.1% of its actions go onto tiles the controller treats as dangerous. Ranked objectives
(survival leads because it holds 100% of deaths, ghost chasing earns no gap because the speedrun reward gives no points): `danger_near/danger_distance_gain`, `danger_near/pellet_distance_gain`,
`danger_near/power_pellet_distance_gain`, `any/pellet_distance_gain`, `frightened_present/pellet_distance_gain`. The curriculum agent sees the evidence and the top 4 pairs; the programmer sees
4 contrastive examples (2 of them failure trajectories with the distance-to-ghost trail) per proposal. `objective_policy = "evidence"` restricts choice to the top 4 not-yet-exhausted pairs of the
7 that exist, so it is neither fixed to ghost avoidance nor free of guidance; `--set discovery.objective_policy=free` gives the unguided curriculum.

| stage | arms (3 seeds each) | runs | purpose |
|---|---|---|---|
| 1 Qwen2.5-Coder 7B, all agents | curriculum, fixed flee, fixed progress-near-ghosts; each with critic and evaluator-only | 18 | curriculum discovery; fixed ghost-avoidance objectives; critic against evaluator-only |
| 2 Llama 3.1 8B, all agents | curriculum, fixed flee; each with critic and evaluator-only | 12 | the same with a second model (needs `ollama pull llama3.1:8b`, about 4.9 GB, not installed) |
| 3 mixed | curriculum with Llama chooser and critic, Qwen programmer; fixed flee with Qwen curriculum and programmer and Llama critic; critic enabled | 6 | does a general model read the evaluator better than the code model? Run only if stage 1 or 2 shows the critic matters |

Mixed models are justified only for the critic and the curriculum: the code model writes the code, and the earlier runs showed the critic misreading numbers.

### Commands (PowerShell, from the repository root)

```powershell
$env:PYTHONPATH = '.'
# 0. checks (about 4 minutes)
.\.venv\Scripts\python -m skillforge.discovery references --config configs\discovery_ppo_speedrun.toml
.\.venv\Scripts\python -m diagnostics.verify_references runs/speedrun_1M_maskstationary_seed2 runs/speedrun_1M_maskstationary_ent001_seed1 runs/score_1M_maskstationary_seed1
.\.venv\Scripts\python -m skillforge.discovery protocol --config configs\discovery_ppo_speedrun.toml          # prints the hash; the frozen file is runs\protocol_ppo_speedrun_v1.json
.\.venv\Scripts\python -m skillforge.discovery check-llm --config configs\discovery_ppo_speedrun.toml --set llm.model=qwen2.5-coder:7b

# 1. stage 1 (Qwen). Print the commands first, then run; finished runs are skipped on restart
.\.venv\Scripts\python -m diagnostics.speedrun_matrix --stage 1 --dry-run
.\.venv\Scripts\python -m diagnostics.speedrun_matrix --stage 1
.\.venv\Scripts\python -m diagnostics.compare_runs runs\exp_speedrun --out runs\diagnostics\compare_exp_speedrun.json

# 2. stage 2 (Llama). One-time download, then run
ollama pull llama3.1:8b
.\.venv\Scripts\python -m skillforge.discovery check-llm --config configs\discovery_ppo_speedrun.toml --set llm.model=llama3.1:8b
.\.venv\Scripts\python -m diagnostics.speedrun_matrix --stage 2

# 3. stage 3 (mixed), only if justified by stages 1 and 2
.\.venv\Scripts\python -m diagnostics.speedrun_matrix --stage 3

# one run only, for a first look
.\.venv\Scripts\python -m diagnostics.speedrun_matrix --stage 1 --arms qwen_flee_critic --seeds 1
```

### Expected runtimes

Measured on this machine: building the three reference pools about 1.5 minutes; one candidate through `dev_pcf` against all three references about 3 to 4 minutes the first time and 1 to
2 minutes for later candidates of the same run (reference branches are cached); Qwen 7B programmer call about 4 seconds; evidence build about 5 minutes (once); whole-game check about 3 minutes
per reference at 60 games. Estimates (not measured end to end): a Qwen run 8 to 12 minutes, so stage 1 about 2.5 to 3.5 hours; a Llama run 10 to 15 minutes, stage 2 about 2 to 3 hours; mixed runs
add model reloads (about 10 seconds per call), 12 to 18 minutes each, stage 3 about 1.5 hours. Nothing runs concurrently; one Ollama model is resident at a time.

### Comparison metrics (`diagnostics/compare_runs.py`)

Per arm: runs screened (every development stage passed), furthest stage reached, behaviourally distinct candidates over evaluated candidates (diversity), objectives chosen by the curriculum
(whether it goes beyond ghost avoidance), best primary-reference net-benefit lower bound reached in `dev_pcf`, best pellet change, critic calls, minutes per run. Three seeds per arm: the
table is descriptive, and a difference between arms smaller than a screened run or two is noise. The critic question is answered by counts of screened runs and by distinct behaviours, not by a test.

## 5. From a screened candidate to a validated skill

For each screened candidate, in this order (each step is a deliberate decision, none is automatic):

```powershell
$c = 'runs\exp_speedrun\<arm>\s<seed>\discovery\<run id>\candidates\<id>'      # candidate directory
# a. confirmation on its OWN fresh seed pair: full protocol, both pools must pass every requirement. Pairs reserved: 9341 9342 | 9343 9344 | 9345 9346 | 9347 9348 ...
.\.venv\Scripts\python -m skillforge.discovery evaluate $c\skill.py --objective-file $c\..\..\objectives\0\objective.json `
  --config configs\discovery_ppo_speedrun.toml --protocol runs\protocol_ppo_speedrun_v1.json `
  --set "evaluation.ppo_relative.confirm_seeds=[9341,9342]" --out "$c\confirmation.json"
# b. whole-game stress test on the primary and the transfer references (speedrun seeds 1 and 3 were never used for gating)
.\.venv\Scripts\python -m diagnostics.whole_game $c\skill.py --games 100 --tag cand
.\.venv\Scripts\python -m diagnostics.whole_game $c\skill.py --games 100 --ref-run runs/speedrun_1M_maskstationary_seed1 --tag cand_t1
.\.venv\Scripts\python -m diagnostics.whole_game $c\skill.py --games 100 --ref-run runs/speedrun_1M_maskstationary_seed3 --tag cand_t3
# c. independent replication on further fresh development pools (never-used dev seeds)
.\.venv\Scripts\python -m skillforge.discovery replicate $c\skill.py --objective-file <objective.json> --config configs\discovery_ppo_speedrun.toml --seeds 9401 9402 9403
```

`evaluate` does not register a skill. After step a has accepted a candidate, register it explicitly (this refuses a screened or rejected report, a report whose source hash differs from the
candidate's, exploratory evidence, and a report made under another protocol):

```powershell
.\.venv\Scripts\python -m skillforge.discovery library register --candidate $c --report $c\confirmation.json `
  --protocol-file runs\protocol_ppo_speedrun_v1.json --library runs\skill_library_speedrun
.\.venv\Scripts\python -m skillforge.discovery library snapshot --library runs\skill_library_speedrun      # a frozen manifest for the hybrid pilot
```

A skill counts as **independently validated** when: it passes both confirmatory pools of
step a, its whole-game numbers are not worse than the policy alone on the primary or either transfer checkpoint, and it passes at least 2 of 3 replication pools (a rate, because the
pilot candidate passed only 1 of 10).

## 6. Then: hybrid PPO

`docs/HYBRID_PILOT.md` describes the four arms (standard, hybrid, standard with the timers, hybrid with decoy skills). Training budget per run: 1M steps; a standard run took about 8 to 10 minutes,
a hybrid run is estimated at 15 to 30 minutes (one interpreter call per skill per step). 4 arms x 3 seeds is 12 runs, about 3 to 5 hours, not run here. Comparison metrics, from the existing
evaluation suites (`det_noop30`, `sto_fixed`): first-level completion rate and its 95% interval, steps to clear, pellets of the first level, deaths per episode, speedrun return, game score,
and the telemetry: skill selection rate, availability rate, skills never chosen.
