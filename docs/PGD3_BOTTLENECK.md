# PGD-3: why autonomous discovery does not reproduce the planner's escape advantage

Branch `skill-research`, 2026-12-12. No PPO training, no commit. Acceptance requirements unchanged: every discovery run below uses an existing protocol
(`configs/pgd2_reactive.toml`, `configs/pgd2_predictive.toml`, `configs/discovery_predictive_strategic.toml`) with its numbers untouched.

## 1. Data used

| Data | Seeds | Role |
|---|---|---|
| `runs/pgd2/screen_9921_main` (PGD-2 screening) and `audit.json` | 9921 | execution and reward-term audit of the PGD-2 candidates |
| `runs/pgd2/trace_9921` (`diagnostics/escape_trace.py`) | 9921 | step-level traces from 40 identical escape states (diagnostic only) |
| `runs/pgd2/screen_9923_ref` (`diagnostics/capability_screen.py --seed 9923`) | 9923, fresh | human-reference feasibility screen, designed after looking at the 9921 traces, so it is measured on a pool nobody had seen |
| `runs/pgd3/disc_*` | development seed 9911 inside each protocol | contrastive and reformulated discovery runs |

## 2. What the planner does differently (traces from identical states)

From 40 escape states of the speedrun PPO policy (`runs/pgd2/trace_9921/analysis.txt`, `strata.json`); every behaviour starts from the same snapshot,
keeps control for up to 20 steps, then PPO plays on:

| Behaviour | died within 40 steps | pellets in first 20 steps | steps in control |
|---|---|---|---|
| PPO alone | 0.35 | 5.4 | 0 |
| planner (instrument) | 0.07 | 4.6 | 19.0 |
| pathfinding controller | 0.28 | 4.5 | 18.7 |
| planner's first direction held | 0.35 | 4.6 | 12.2 |
| discovered greedy flee (reactive) | 0.25 | 3.3 | 17.5 |
| discovered predictive (distance change) | 0.12 to 0.15 | 2.3 to 2.7 | 18 |
| existing `danger_avoid` (exp_002) | 0.29 | 3.6 | 16.4 |

Split by the planner's own first choice:
- **18 of 40: the planner kept the controller's pellet route** (no deviation). PPO died within 40 steps in 0.22, the planner in 0.11. The flee capabilities
  ate 1.4 to 2.4 pellets in 20 steps against 4.2 to 5.1, with no survival gain over the controller. In these states the right decision is to not intervene.
- **18 of 40: the planner committed to a two-segment route** (one direction for 6 steps, then another). PPO died in 0.44, the planner in 0.06, a held first
  direction in 0.39, greedy flee in 0.28, predictive distance capabilities in 0.17.
- The share of in-control steps on which the ghost distance fell is the same for the planner and the capabilities (0.21 to 0.25): the planner does not
  approach ghosts more. It chooses routes by their simulated consequence over about 60 steps, not by the next step's distance.

Worked example (state 55): ghost 4 steps away. The planner's route let the distance fall to 2 for about 8 steps, passed a junction and then widened it to 7;
Pac-Man survived and ate 44 pellets in 120 steps. Moving away kept the distance at 4 and lost the life at step 63 with 16 pellets.

**Distinguishing decisions**: (a) whether to intervene at all; (b) choosing a route by its consequence (life kept within ~60 steps, pellets kept) rather than by
distance; (c) committing through the next junction, then re-deciding.

## 3. Execution, termination and objective audit

From `runs/pgd2/screen_9921_main/audit.json`:
- Execution is not the problem: the discovered capabilities stayed in control for a mean of 17.6 to 18.5 steps and reached the 20-step limit in 74 to 81% of
  states. exp_001 runs 1 step (it ends itself at once) and is available on 4% of escape states.
- Termination is the problem in the other direction: they rarely return None when the encounter does not need them (they are available on 96 to 100% of escape
  states), so they leave the pellet route in the states where the planner does not deviate.
- The objective rewarded the failure: the PGD-2 escape objective (`configs/objectives/pgd2/01_safe_escape.json`, written by me) stated "choose moves that
  increase the maze distance to the nearest dangerous ghost" and used `danger_distance_gain`. The greedy reactive candidate passed that development stage
  (effect 0.87, coverage 1.0) and then failed every PPO-relative requirement. The objective prescribed the strategy and its metric is satisfied by fleeing.
  The predictive candidates scored only the change in ghost distance, never `life_lost` or `pellets_eaten`.
- Rank correlations between reward-term changes and gameplay across candidates are not stable: on pool 9921 (8 candidates) the `danger_margin` change correlates
  -0.67 with the pellet change; on pool 9923 (6 arms) +0.71. With 6 to 8 arms these correlations carry little information; section 9 uses the direct
  comparison of reward rankings with gameplay instead.

## 4. Interface audit (can the API express the planner's strategy?)

| Planner ingredient (`skillforge/planner.py`) | Reactive API | Predictive API |
|---|---|---|
| exact future over ~64 steps | no simulator | `predict()`: horizon up to 60, but ONE first action then a fixed continuation |
| candidates = held direction for 6 steps, then a second direction, then the controller | not available | not expressible: only the first step is chosen; the continuation (controller, keep, hunt) plays the rest |
| escape room (share of nearby tiles reached before every ghost) | computable with `distance_map` | `end_safe_tiles` exists but is hidden from the KP3/KP4 outcome tables |
| survival over the horizon | not available | `life_lost`, `death_step` |
| re-decide at junctions / when danger is near | the option asks the capability every step | same |

A predictive capability that re-decides every step with continuation `keep` approximates "hold a direction" only until the first wall; with `controller` it
approximates "deviate one step, then collect", which is closer to what the planner chose in 18 of 40 states. Two-segment routes are not expressible.

## 5. Human-reference feasibility controls (clearly labelled, never registered as discoveries)

Written after studying the 9921 traces, using only what a discovered capability can use (`diagnostics/references/`):
- `escape_reactive_human.py`: reactive; escape room computed with `distance_map`, prefers safe pellets, keeps heading on ties, hands back control when no
  dangerous ghost is within 10 steps.
- `escape_predictive_plain_human`: predictive, PLAIN outcome fields only (the table shown to KP3/KP4): life lost and its step, then pellets eaten, then the
  distance to the next pellet, then distance from the ghost; horizon 40, controller continuation, triggers within 10 steps of a ghost.
- `escape_predictive_full_human`: the same plus `end_safe_tiles` (escape room).

## 6. Discovery conditions (same model qwen2.5-coder:7b, temperature 0.4, 6 programmer calls and shortlist 2 per run)

| Condition | What changes | Objective / metric | Protocol |
|---|---|---|---|
| C0 (PGD-2) | nothing | `pgd2_safe_escape` / `danger_distance_gain` | pgd2 reactive (K3) and predictive (KP4), option execution, PPO-relative development stage |
| C1 measured | `--research configs/objectives/pgd2/evidence_c1_measured.json`: matched-trace measurements only | same | same |
| C2 strategy | `--research configs/objectives/pgd2/evidence_c2_strategy.json`: C1 plus abstract strategy observations ("judge by consequence", "hand back control when not needed", "a route, not a step") | same | same |
| C3 objective | existing objective `avoid_ghost_progress.json` (`danger_near` / `pellet_distance_gain`), no evidence | changed | same |
| C4 outcome objective | existing strategic objective `08_safe_looping.json` (`danger_near` / `safe_pellet_gain`: pellets minus 30 x lives lost over 60 simulated steps vs the controller), no evidence | changed | existing strategic protocol (`configs/discovery_predictive_strategic.toml`), acceptance unchanged; knowledge KP4 and budgets matched to C0 |

Input classes: C0, C3 and C4 are human_objective; C1 and C2 are human_objective_research_guided (recorded in each run.json).

## 7. Results: human references and the planner on a fresh pool (seed 9923, 72 escape states, 20-step execution)

| Arm | speedrun | safe_speedrun | profile_combined | first-death change | pellets | matched hold, speedrun |
|---|---|---|---|---|---|---|
| planner (instrument) | +18.6 [-1, 39] | +47.6 [15, 81] | +27.0 [5, 51] | -0.06 [-0.14, +0.04] | +2.6 | +8.2 |
| human predictive, plain fields | +19.4 [-2, 42] | +41.7 [10, 78] | +26.5 [2, 54] | +0.03 [-0.07, +0.13] | +4.2 [1, 8] | -2.4 |
| human predictive, full fields | +16.3 [-9, 41] | +41.6 [4, 83] | +23.0 [-5, 52] | +0.03 | +3.0 | -0.4 |
| human reactive | -31.2 [-46, -16] | -59.8 | -41.6 | +0.15 [+0.04, +0.25] | -4.9 | +2.3 |
| PGD-2 greedy reactive | -3.4 | -9.2 | -5.1 | +0.04 | +0.7 | +5.4 |
| PGD-2 predictive (distance) | -21.1 | -4.2 | -21.5 | +0.04 | -0.3 | n/a |

- The predictive interface CAN express a strategy with the planner's return: the plain-field human reference matches the planner on all three rewards and beats
  its own matched hold by about 22 under speedrun. It earns the gain through pellet progress (+4.2) rather than fewer deaths (+0.03); the planner's death
  reduction on this pool is small and not significant either. Neither the planner nor the reference clears the strict USEFUL rule at n = 72 (speedrun lower
  bound about -1 and -2): the bar is not reachable at this sample size even by the instrument.
- `end_safe_tiles` added nothing (full-field reference slightly worse).
- My reactive reference is harmful (one design, one attempt): the reactive interface is NOT shown to be sufficient; it is also not shown to be insufficient.

**The existing discovery gate rejects the strategy that works** (`runs/pgd3/gate_refs`, `python -m skillforge.discovery evaluate`, acceptance unchanged):
| Reference | PGD-2 gate (`danger_distance_gain`) | strategic `safe_looping` (`safe_pellet_gain`) |
|---|---|---|
| human predictive, plain | rejected at `dev:objective_effect` 0.35 < 0.5 | ACCEPTED (development evidence) |
| human predictive, full | rejected at `dev:objective_effect` 0.38 < 0.5 (its advice diagnostic: life-lost change -0.4, pellets +3.7) | ACCEPTED: effect 15.3 (floor 1.0), success 0.85; 8 matched games vs the controller: 810 vs 672 pellets, score 9528 vs 7831, 3000 vs 2155 steps |
| human reactive | rejected: runtime error (see the `min(..., default=None)` defect below) | not applicable (predictive protocol) |

## 8. Results: discovery conditions

| Condition | Arm | Runs | Readable candidates | What the code scores | Furthest stage |
|---|---|---|---|---|---|
| C0 | reactive | 3 | 7 | distance from nearest ghost (greedy flee) | 2 passed dev, failed dev PPO-relative (net benefit, pellets, trap) |
| C0 | predictive | 3 | 5 | change in ghost distance | dev (objective_effect) |
| C1 | reactive | 2 | 3 | distance from `state.ghosts[0]` (Blinky only) | dev PPO-relative (failed) |
| C1 | predictive | 2 | 4 | change in ghost distance | dev (objective_effect) |
| C2 | reactive | 1 | 2 | moves TOWARD the ghost (misread "distance may shrink"); one never applies (`level.frightened_ticks > 0` is a per-level constant) | dev (coverage, effect) |
| C2 | predictive | 1 | 3 | `end_danger_distance - min_ghost_distance` | dev (objective_effect) |
| C3 | reactive | 1 | 2 | rarely applies (coverage and evidence fail) | dev |
| C3 | predictive | 1 | 1 | one-step pellet geometry (tried to read the metric as an outcome field; repaired) | dev (objective_effect, margin, success) |
| **C4** | **predictive** | **2** | **4** | **pellets eaten with lives lost excluded or penalised x30** (consequence-based, same family as the human reference) | **ACCEPTED in both seeds** (seed 1 `0_s3` registered; seed 2 `0_s1` passed every requirement, registration refused only because the generated name `safe_pellet_gain_predictor` already existed in that library) |

Reading: measured contrastive evidence (C1) and abstract strategy text (C2) did not change what a 7B model writes while the objective's metric is ghost distance;
the strategy text was copied at the surface (C2 reactive). Swapping to another ONE-STEP metric (C3, pellet distance near ghosts) did not help either: what
mattered in C4 is that the metric is measured on simulated futures (life kept and pellets eaten over 60 steps). Changing only the objective to an outcome measure (C4) made the same model write
consequence-based code in both seeds, and the unchanged strategic acceptance protocol accepted it. Section 12 has its PPO-relative screen.

## 9. Reward formulations: what separates genuine escape from distance

Offline on the recorded per-term returns (`diagnostics/escape_rewards.py`; Kendall tau of each reward's ranking of arms against gameplay: fewer first deaths,
then more pellets; exact weights in each `reward_faithfulness.json`):

| Reward | tau, pool 9921 (PGD-2 candidates) | tau, pool 9923 (references + planner) | rewards an arm with worse gameplay than PPO |
|---|---|---|---|
| distance only (`danger_margin`) | -0.50 | +0.21 | yes (both pools) |
| escape routes only (`escape_routes`) | -0.40 | +0.03 | yes (both pools) |
| speedrun | +0.20 | +0.64 | no |
| safe_speedrun | +0.60 | +0.67 | no |
| profile_survival | +0.54 | +0.73 | no |
| `pgd3:survive_progress` (speedrun + life -250 + pellet_progress 0.5) | +0.60 | +0.67 | no |
| `pgd3:room_gated` (life -500, pellet_progress 1, escape_routes 5, stagnation, reversal) | +0.56 | +0.55 | yes on 9923 (a distance-only candidate) |

- Distance and escape-route rewards do not measure escape: they rank the arms against gameplay on one pool and near randomly on the other, and pay arms that lose
  pellets without saving lives.
- The recorded `escape_routes` and `danger_margin` terms are potential-based shaping: their discounted sums over a branch telescope, and their change across
  arms was about 0 in every comparison. They cannot express "future escape-route availability". An end-state measure (`end_safe_tiles` at the end of a
  simulated future) can, but on this data it added nothing over survival plus pellets.
- Survival plus progress (`safe_speedrun`, `pgd3:survive_progress`, `profile_survival`) agree best with gameplay on both pools and are the only ones with a
  positive lower bound for both the planner and the working reference.

## 10. Verdict

| Candidate bottleneck | Evidence | Verdict |
|---|---|---|
| Discovery methodology: the objective and its development metric | `danger_distance_gain` admitted greedy fleeing and rejected the human predictive references that match the planner on fresh data; with an outcome objective (C4) the same model, budget and knowledge produced consequence-based code that the unchanged strategic protocol accepted in both seeds | **primary bottleneck** (and my PGD-2 objective text prescribed fleeing) |
| Reward formulation used to judge escape | distance and escape-route rewards rank arms inconsistently and pay harmful arms; survival plus progress agrees with gameplay on both pools | **contributing** (same root cause as above, at the reward level) |
| LLM knowledge / reasoning (7B) | with a distance objective, neither measured contrastive evidence nor strategy text changed the code; strategy text was misread (C2 reactive approached the ghost); many samples unreadable from API misuse | **secondary**: it follows the metric it is given, and does not infer a better objective from evidence |
| Predictive capability API | a plain-field predictive reference (one first action, controller continuation, horizon 40) matches the planner's return on fresh data; the two-segment routes the planner uses are not expressible, but were not needed for the return | **not the bottleneck for predictive capabilities** |
| Reactive capability API | one human reference failed; no discovered reactive candidate helped | **undetermined** |
| Execution model (options) | capabilities ran 16 to 18 of 20 steps; the problem was intervening when not needed, not duration | **not the bottleneck**; termination (returning None when the encounter does not need you) matters |
| Interface defect | `min(..., default=None)` raises "empty sequence" (`skillforge/skills/helpers.py`, `_extreme`: `default is not None` treats an explicit None as absent) although the static checker recommends exactly that idiom; it made the human reactive reference fail and cost discovery samples | **real defect, small effect**; not fixed here (it changes interpreter behaviour; needs your decision) |

The planner's advantage over PPO in escape states is not "move away from the ghost". It is: decide whether to intervene at all, judge a route by what happens over the
next ~40 to 60 steps (life kept, pellets kept), and commit through the next junction. A predictive capability can express the first two directly.

## 11. Smallest next experiments (nothing launched)

1. **Power the C4 comparison** (section 12): the speedrun bound misses by 4 at n = 77. Screen C4 `0_s3`, the human reference and the planner on one more fresh pool
   with about 2.5 times the escape states (n near 200 pooled with 9924) before deciding. Then, only if it holds, a confirmatory pair under the existing PPO-option
   protocol with fresh seeds (needs your approval: it writes the seed ledger).
2. **Discovery with outcome objectives only** (no new code): the strategic catalogue's `survival_gain` and `safe_pellet_gain` objectives in `danger_near`, 3 seeds each,
   predictive arm, same budget. Measures how often consequence-based code appears (C4 suggests often) and whether it ever adds survival, not only pellets.
3. **Reactive arm with an outcome objective**: the strategic protocol is predictive-only, so the reactive arm can only use the original vocabulary
   (`pellet_distance_gain` in `danger_near`, C3). If C3 also fails, reactive escape needs an outcome-measured development stage (a protocol change: your decision).
4. **Fix `min(..., default=None)`** (one-line change in `_extreme`), with a test, and re-run the PGD-2 reactive arm unchanged to measure how many samples it recovers.
5. Retire `configs/objectives/pgd2/01_safe_escape.json` (it prescribes the strategy). Keep it on disk as a recorded condition.

## 12. The C4 candidates against trained PPO (fresh pool, seed 9924)

`runs/pgd3/screen_9924_c4` (`diagnostics/capability_screen.py --seed 9924`, speedrun PPO and bcft_200k, 77 to 80 escape states, 20-step option execution,
policy plays on; one-sided 95% bounds over games). The strategic protocol that accepted C4 compares with the pathfinding controller only, so this screen is the
first evidence against PPO.

| Arm | speedrun | safe_speedrun | profile_combined | first-death change | pellets | matched hold, speedrun | screen decision |
|---|---|---|---|---|---|---|---|
| planner (instrument) | +28.4 [9, 53] | +88.4 [53, 127] | +41.3 [18, 70] | -0.19 [-0.29, -0.09] | +4.4 [1, 8] | +4.7 | USEFUL, sequenced |
| human predictive reference | +22.2 [-5, 52] | +99.4 [56, 145] | +39.2 [8, 73] | -0.26 [-0.36, -0.16] | +5.8 [2, 10] | -23.5 | not useful at 20 steps (speedrun bound); USEFUL at 5 steps |
| **LLM C4 seed 1 (`0_s3`)** | **+20.0 [-4, 48]** | **+78.7 [40, 120]** | **+33.3 [6, 65]** | **-0.14 [-0.23, -0.06]** | **+5.3 [1, 9]** | **-8.3** | not useful: speedrun lower bound -4; gameplay condition met |
| LLM C4 seed 2 (`0_s1`) | +10.9 [-18, 40] | +72.2 [26, 117] | +23.3 [-10, 56] | -0.10 [-0.18, -0.01] | +3.9 [-1, 8] | -19.4 | not useful |
| PGD-2 greedy reactive | -23.4 [-50, -1] | +3.0 | -21.2 | -0.06 [-0.15, +0.03] | -1.4 | -20.3 | shaped-only (rejected) |

- The LLM-discovered C4 capability (pellets eaten over 20 simulated steps, futures that lose a life excluded) reaches 70% of the planner's speedrun gain, 89% of its
  safe_speedrun gain, fewer first deaths with a bound below zero, and more pellets with a bound above zero. It beats its own matched directional hold by about 28
  (speedrun) and 57 (safe_speedrun): it is a sequence, not a direction. It misses the pre-registered USEFUL rule only on the speedrun lower bound (-4 at n = 77).
- Seed 2's capability (pellets - 30 x life lost, minus a small distance term) is weaker and not significant on speedrun or combined.
- It runs 16 of 20 steps on average and hands control back itself in 36% of executions (`capability_none`), against 19% for the greedy flee: it intervenes less.
- Reward check on this pool: survival-plus-progress rewards and `profile_survival` agree with gameplay (tau +0.78 to +0.82); distance-only and escape-routes-only
  rewards rank against gameplay (tau -0.18 and -0.24).
- Not done: a confirmatory pool (the ledger), more seeds, the planner and the C4 capability on later levels, and any training.

**Answer to "what is the bottleneck"**: the discovery objective and its development metric. With an outcome objective measured on simulated futures and nothing
else changed, the same 7B model wrote a capability that is within reach of the planner's escape advantage against trained PPO on a fresh pool. The predictive API
is sufficient for that; evidence and strategy text are not substitutes for a correct objective; the execution model was never the problem.
