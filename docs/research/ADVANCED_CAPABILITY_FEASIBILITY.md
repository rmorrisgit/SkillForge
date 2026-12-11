# Advanced capability feasibility: probe results

Follows `docs/research/ADVANCED_GAMEPLAY_RESEARCH.md` (sections 7, 12 and 13). These are development and scratch probes only. Nothing was trained or discovered, and nothing was registered, committed or pushed. The engine, skill API, evaluator, thresholds and frozen protocols are unchanged, no protocol pool or confirmatory seed was used, and no existing artifact was overwritten.
Every probe ran in one process at below-normal priority while a training job (PID 28340) was running. Timings are therefore upper bounds for an idle machine.
Scripts, raw outputs and the headroom data are in `runs/diagnostics/advanced_feasibility/` (new directory). The five capability prototypes are in `caps.py` there. I wrote them by hand from the research document, so their provenance is `human_reference` and none is an LLM skill.

## 1. Summary

| Question | Answer | Evidence |
|---|---|---|
| Is the tested library the current engine? | Yes, by behaviour. A fresh build of the current source gave identical observations, timers, rewards and controller actions over 52,000 steps. The binaries differ byte-for-byte. | P0 |
| Can ghost movement be predicted? | Yes, and very accurately when Pac-Man's own path is known. Accuracy falls when it must be assumed. | P1 |
| Does ghost baiting through the decision lag work? | The lag is real, but Pac-Man's input rarely changes a turn. The probe shows almost no leverage. | P2 |
| Do safe hiding places exist? | No. Every one of the 300 reachable tiles is caught within 100 s. The longest holds are about 65 s, near the start area. | P3 |
| Does deliberate waiting give a tactical advantage? | No. Holding until a scheduled reversal raised life loss. A forecast-gated hold was safe during the hold but left Pac-Man worse placed afterwards. | P4 |
| Can predictive code run inside the skill budget? | Partly. A tile-level forecast of all four ghosts costs about 320 interpreter steps per ghost-tile. That allows about 8 tiles per ghost within the 8,000 mean bound. Two of the five prototypes are at or over the budget. | P5 |
| Is there headroom for a perfect selector? | Large over the PPO policy's own primitive choices. With one-step selection there is **none** from capabilities, because a one-step capability only picks a primitive. With an 8-step commitment there is a small amount, and it does not survive a change of the future. | P6 |
| Are the prototypes good advisers? | No. At one step they pick an oracle-optimal action no more often than a random primitive. | P6 |
| Does short simulated lookahead help? | Only when it simulates the policy that will actually follow. | P7 |
| Is a native snapshot feasible? | Yes, in a scratch executable. It needs a 178 KB struct copy taking 3.3 µs, and restores were exact. | P8 |

**Recommendation.** Do not train PPO with these prototypes yet. Phase 1 (section 7) builds `pellet_lure` and `route_planner` as experimental human-reference capabilities. It uses one pre-registered test, *advice quality against the oracle*, as the gate to PPO. The snapshot-based lookahead is the strongest candidate the data shows, but it needs your decision on a harness change.

## 2. Mechanics probes

### P0: library and source match
- The shared `pacman_gym/pacman_core.dll` (sha256 `5ff27e7c…`) was compared with a scratch build of the current `pacman_core.c` (`3272c7bc…`). The scratch build used the repository's own `zig cc` command and wrote outside the repository; the shared DLL was not rebuilt. `pacman_core.c` has no diff against HEAD.
- I ran both libraries in lockstep on the same actions (controller with 20% random actions):
  - 12,000 agent steps at frame_skip 4: 10 games, 31 deaths, 7 level-ups.
  - 40,000 ticks at frame_skip 1.
  - Result: **0 mismatches** in observation, timers, reward, termination or controller action.
- The byte difference most likely comes from build metadata. I did not investigate it.

### P1: ghost forward-model fidelity
- **Setup.** A pixel-level Python mirror of `pacman.c`'s ghost update, covering:
  - decisions at tile centres one tile ahead, the up-left-down-right tie order, red zones and no voluntary reversal;
  - targets, the 6-of-7-tick speed and the tunnel speed;
  - reversals on scheduled mode changes.
- **Speed phase.** The engine moves a ghost when `(tick + 6) % 7 != 0` (observation tick). This fit matched 9,047 of 9,047 movement ticks.
- **Data.** 10 games, 66,254 ticks. Forecasts are for chasing and scattering ghosts only; any forecast that crossed a frightened, house, eyes, death or level event was discarded.

| Measure | 2 steps | 4 | 8 | 16 | 32 steps |
|---|---|---|---|---|---|
| Turn decision at each tile centre (actual Pac-Man position) | 14,412 of 14,412 correct (2,969 at junctions) | | | | |
| Tile-exact, true Pac-Man trajectory (n = 4,004) | 0.994 | 0.992 | 0.992 | 0.991 | 0.991 |
| Same, forecasts that span a mode change (n = 814) | 0.999 | 0.998 | 0.998 | 0.998 | 0.998 |
| Tile-exact, Pac-Man **assumed to keep heading** | 0.994 | 0.992 | 0.990 | 0.965 | 0.878 |
| Baseline: ghost keeps going straight | 0.836 | 0.715 | 0.454 | 0.220 | 0.045 |
| Baseline: ghost stays put | 0.154 | 0.014 | 0.010 | 0.002 | 0.006 |

At 16 steps with assumed heading, accuracy per ghost is Blinky 0.988, Pinky 0.936, Inky 0.966 and Clyde 0.966. Pinky and Inky depend on Pac-Man's heading. The remaining 0.9% error with the true trajectory was not diagnosed.

**Reading.** The engine's ghost rules are fully reproducible. The forecast is limited by Pac-Man's own future, not by the ghost model.

### P2: ghost baiting (decision lag)
- **Setup.** 47 junction decisions by chasing ghosts with Pac-Man within 10 tiles (Manhattan distance), taken from a 3,600-tick game. For each decision, Pac-Man was replayed with a deviation in each of the 4 directions, started at different times relative to the tick when the ghost commits its turn.

| Deviation starts (ticks before or after commit) | −16 | −8 | −4 | −1 | 0 | +1 | +4 |
|---|---|---|---|---|---|---|---|
| Ghost's turn changes | 12/111 (10.8%) | 5/124 (4.0%) | 2/116 | 0/121 | 0/122 | 0/126 | 0/129 |

- **Result.** A committed turn is final. Even 4 steps before the commit, Pac-Man's input changes the turn only 11% of the time. In the 7 pairs where starting the deviation early or late gave different turns, the late start left the ghost nearer in 5 of them (mean −0.9 tiles after 50 ticks).
- **Decision.** CAP-10 `target_bait` is dropped.

### P3: safe hiding locations
- **Setup.** Every one of the 300 tiles reachable from the start was tested. Pac-Man walked there, then held, either by oscillating or by a wall-stop (which only works without the stationary mask). Holds started from a fresh game, or after a 380-tick delay.

| Hold | Died walking there | Caught while holding | Survived 1,500 ticks (25 s) |
|---|---|---|---|
| Oscillation, from the start | 82 | 218: all held ≥ 300 ticks, 90% ≥ 600 | 0 |
| Oscillation, after the delay | 66 | 233: 33% of the holds starting in the first chase phase lasted ≥ 600 | 1 |
| Wall-stop, from the start | 82 | 210 | 4: (14,23), (15,20), (15,21), (15,22) |

- **6,000-tick follow-up on the best tiles.** Every tile was caught. The best wall-stop holds lasted 3,700 to 3,940 ticks (about 65 s), at (14,23) and (15,20..22), just below the ghost house. Oscillation reached 3,700 ticks at only one tile and one delay.
- **Result.** There is no permanent hiding place in this engine. Long holds survive because the ghosts are elsewhere (scatter corners, the house), not because the tile is safe.
- **Limitation.** These holds started with all pellets in place. Mid-level holds were not searched.

### P4: strategic waiting
- **Setup.** 110 states in which a scheduled reversal was due in 10 to 60 steps and the nearest dangerous ghost was 3 to 14 maze steps away. From each state, three branches were played over 300 steps:
  - **Control:** no hold.
  - **Naive hold:** oscillate toward the neighbour farther from the ghosts until 12 ticks after the reversal (at most 70 steps).
  - **Forecast-gated hold:** hold only if the P1 model predicts no dangerous ghost within 1 tile of the hold pair before the reversal. The forecast models Pac-Man's oscillating heading.

| Continuation after the hold | Branch | Life lost | Pellets | Level cleared | Paired benefit / harm vs control |
|---|---|---|---|---|---|
| Controller | Control | 0.245 | 68.2 | 0.355 | |
| | Naive hold (mean 27.5 steps) | 0.673 | 30.6 | 0.109 | 10 / 57 |
| | Gated hold where applied (64 of 110; control on the same 64: 0.234, 68.0) | 0.453 | 49.6 | | 9 / 23 |
| Noisy controller, ε = 0.4 | Control | 0.855 | 24.5 | 0.073 | |
| | Naive hold | 0.927 | 11.9 | 0.045 | 4 / 12 |
| | Gated hold where applied (control on the same 64: 0.875, 26.3) | 0.875 | 19.2 | | 4 / 4 |

- **During the hold.** Only 3 of the 64 gated holds lost a life while holding.
- **After the hold.** 20 steps after the hold ended, the nearest ghost was 16.6 maze steps away, against 20.9 in the control. While Pac-Man waits, the ghosts close in, and the reversal does not undo that.
- **Earlier version.** Fixed holds of 8, 20 and 40 steps from random danger states raised life loss under the controller from 0.129 to 0.63, 0.79 and 0.91 (n = 70).
- **Result.** In this engine, waiting extends survival during the hold and gives no measurable tactical gain. It costs pellets and level completions. CAP-1 `timed_hold` is deprioritised.

## 3. Predictive planning costs

### Prototype costs on real states
2,002 states from 6 games (controller with 25% random actions). All five prototypes ran with no errors and no masked actions. The skill-language budgets are 20,000 steps per call and a mean of at most 8,000 (`configs/discovery_*.toml`).

| Capability | Mean steps | p99 | Max | Wall time, mean / p99 | Available |
|---|---|---|---|---|---|
| `margin_escape` | 6,522 | **21,112** | 31,595 | 3.54 / 12.9 ms | 0.76 |
| `pellet_lure` | 2,351 | 5,218 | 5,228 | 0.59 / 1.8 ms | 0.85 |
| `window_sweep` | 2,289 | 12,911 | 13,089 | 1.01 / 5.9 ms | 0.45 |
| `route_planner` | **7,994** | 15,756 | 15,893 | 4.37 / 10.4 ms | 1.00 |
| `tunnel_run` | 3,355 | 6,157 | 6,175 | 0.61 / 1.6 ms | 0.08 |
| Reference: `diag_001` flee-within-3 | 288 | 451 | 480 | 0.08 ms | 0.10 |
| Reference: `diag_002` controller clone | 1,125 | 1,511 | 1,611 | 0.46 ms | 0.94 |

`margin_escape` would exceed the per-call budget on about 1% of states and fail `execution_reliable`. `route_planner` sits at the mean bound. Both need trimming before they are evaluated.

### Planning primitives

| Operation | Cost |
|---|---|
| `env.step` (4 ticks) | 6.1 µs, about 190,000 steps/s |
| Native controller action, `timers()`, `build_state` | 0.17 µs, 2.0 µs, 57 µs |
| Tile-level forecast of all 4 ghosts in the skill language (Pac-Man fixed), 4 / 8 / 16 / 32 tiles each | 1,376 / 2,648 / 5,173 / 10,166 mean steps; 0.6 / 1.1 / 2.2 / 4.3 ms. At 32 tiles the p99 of 20,449 is over budget |
| Pixel-level forecast in Python | 1.7 µs per ghost-tick; 4 ghosts × 32 steps = 0.9 ms |
| Restore by replay from reset | 1.1 ms at step 200, 6.4 ms at step 1,000, 19.7 ms at step 2,836 |
| Native snapshot save + restore (P8) | 3.3 µs |

### Expected cost in 8-environment PPO training
- **Baseline.** Training is dominated by PPO, not the environment. Arm A ran 1M steps in 622 s (about 1,600 steps/s), against 190,000 steps/s for the raw environment.
- **Why skills are expensive.** The hybrid wrapper runs *every* skill at every decision to build the mask (`HybridActionSpace.resolve`). The 8 environments are a `DummyVecEnv` in one process, so skill cost is serial and does not shrink with 8 environments.
- **Calibration.** Arm B's measured overhead was 1,055 s for two skills whose call cost I measure at 0.6 ms, a factor of about 1.76.

| Library | Measured mean cost per decision | Estimated 1M-step run |
|---|---|---|
| None (A) | | 10 min (measured) |
| `diag_001` + `diag_002` (B) | 0.6 ms | 28 min (measured) |
| `pellet_lure` + `route_planner` | 5.0 ms | about 2.5 h |
| + `margin_escape` | 8.5 ms | about 4.3 h |
| All five Tier 1 | 10.1 ms | about 5 h |
| Lookahead, 5 actions × 40 steps, replay at step 1,000 | about 30 ms + 1.2 ms | more than 9 h |
| Lookahead with a native snapshot, Python env | about 1.2 ms | about 35 min of added time |

These are estimates from measured per-call costs on a busy machine; none of these training runs was launched.

## 4. Headroom (oracle selection)

### Setup (P6)
- **States.** 160 states from games of the speedrun reference policy (`speedrun_1M_maskstationary_ent001_seed1`, deterministic). Each game started with 0 to 30 no-ops and 20 random actions, using scratch seed 7301, which is not any protocol's pool.
- **Options.** 5 primitives and 5 prototype capabilities. Each option was played for a commit of 1 or 8 steps; a capability that returns `None` mid-commit falls back to the reference. The reference then continued to 240 steps.
- **Continuations.** Deterministic PPO, the controller, and stochastic PPO.
- **Oracle ranking.** Lexicographic: no life lost, then level cleared sooner, then more pellets.
- **Run time.** 1,060 s.

Three checks for the optimism of an oracle that sees the future:
1. **Primitive-only oracle.** It has the same foresight, so the difference between the full oracle and the primitive-only oracle is the part attributable to capabilities.
2. **Cross-future check.** Choose under one stochastic future and score under another.
3. **No-foresight rule.** Pick the best option per ghost-distance bucket on half the states and score it on the other half.

### Results

| Continuation, commit | Reference alone: life lost / pellets | Primitive oracle | Primitives + capabilities oracle | Capability increment, 95% bootstrap CI |
|---|---|---|---|---|
| PPO deterministic, 1 | 0.775 / 34.6 | 0.606 / 41.5 | 0.606 / 41.5 | 0 (identical by construction) |
| PPO deterministic, 8 | 0.775 / 34.6 | 0.475 / 45.6 | 0.412 / 49.1 | life lost −0.062 [−0.100, −0.025]; pellets +3.4 [+2.0, +5.2] |
| Controller, 1 | 0.306 / 53.1 | 0.219 / 55.8 | 0.219 / 55.8 | 0 |
| Controller, 8 | 0.306 / 53.1 | 0.075 / 61.5 | 0.062 / 62.4 | life lost −0.012 [−0.031, 0.000]; pellets +0.9 [+0.4, +1.6] |
| PPO stochastic, 8 | 0.713 / 36.1 | 0.519 / 44.0 | 0.425 / 48.5 | life lost −0.094 [−0.144, −0.050]; pellets +4.6 [+2.7, +6.9] |
| **Cross-future (choose on A, score on B)** | 0.787 / 32.7 | 0.675 / 39.6 | 0.675 / 39.6 | capabilities vs primitives: life lost CI [−0.044, +0.050]; pellets CI [−1.6, +1.8] |

- **One-step selection.** With one-step selection, a capability adds nothing an oracle over primitives lacks. A one-step capability's only possible value to PPO is *learnability*: pointing at the good primitive.
- **Primitive headroom is large and partly real.** An oracle over primitives cuts PPO's life loss in 240 steps from 0.775 to 0.606 at one step. Under a different future, the primitive choice still gives 0.675 against 0.787; the capabilities-oracle versus reference CI is [−0.194, −0.031].
- **The 8-step capability increment is foresight.** It vanishes under the cross-future check.
- **No-foresight rules gain nothing.** The bucket rule scored 0.73 to 0.79 life lost, the same as or worse than the reference, with or without capabilities.

**Advice quality.** On "decisive" states, where some primitives are oracle-optimal and others are not, I measured how often each chooser picks an optimal one:

| Chooser | PPO-det oracle (n = 127) | Controller oracle (n = 111) |
|---|---|---|
| Uniform random primitive | 0.506 | 0.592 |
| Reference policy's own action | 0.551 | 0.685 |
| `margin_escape` | 0.524 | 0.452 |
| `pellet_lure` | 0.518 | 0.536 |
| `window_sweep` | 0.460 | 0.723 (n = 47) |
| `route_planner` | 0.504 | 0.667 |
| `tunnel_run` | 0.600 (n = 10) | 0.167 (n = 6) |
| Lookahead, 20 / 40 steps, controller continuation (P7) | 0.551 / 0.543 | 0.667 / 0.640 |
| Lookahead, 40 steps, PPO-det continuation (P7) | **0.646** | 0.631 |

**Perturbation control.** Under deterministic PPO, *any* forced primitive for 8 steps lowers life loss from 0.775 to 0.736 on average, so part of every forced benefit there is perturbation. Forced `pellet_lure` gave 0.671 against 0.764 (deterministic), but 0.736 against 0.693 (stochastic). The forced commit-8 results by capability are in `p6_analyse.out`.

**Recovery from danger.** Only 14 states had a ghost within 3 steps, and the gains there are not resolvable (primitive oracle 0.643, with capabilities 0.571, reference 0.929, deterministic PPO). **Completion time** cannot be measured at this horizon: the reference cleared the level within 240 steps in 1 to 4% of branches.

**Reading.** Within this setup:
- The measurable headroom is in PPO's own primitive choices, not in the prototypes.
- The prototypes do not encode better choices than chance.
- The one chooser clearly above the policy is a lookahead that simulates the policy that follows. That is a native planner, not a learnable skill, and it partly shares the oracle's future.

This is an upper-bound diagnostic. It says nothing about whether PPO would learn any selection.

## 5. Prioritising the Tier-1 capabilities

| Capability | Distinct from flee? | Oracle contribution (strictly better than every primitive, commit 8: det / sto / controller) | Leave-one-out (sto) | Cost | Evaluator fit | Verdict |
|---|---|---|---|---|---|---|
| `pellet_lure` | yes (resource timing) | 18/140, 12/140, 6/140 | life lost −0.013, pellets +0.74 | low | metric `power_pellet_distance_gain` in situation `power_pellet_present` exists, but it measures approach, not ghosts near at eating | **1st** |
| `route_planner` | yes (clearing efficiency) | 12/160, 17/160, 13/160 | −0.019, +0.94 | at the mean bound; trim | `pellet_distance_gain` can penalise chain-end choices by construction; its benefit (time to clear) is outside the 240-step horizon | **2nd** |
| `margin_escape` | partly (predictive flee) | 10/120, 15/120, 7/120 | −0.013, +1.11 | over budget at p99; trim | `danger_distance_gain` in `danger_near` (≤ 6 steps) does not measure margin or exits; the skill is available in 76% of states | 3rd, as the predictive comparator to `diag_001` |
| `window_sweep` | yes | 3, 7, 4 of 76 | −0.013, +0.07 | p99 high | no situation for a "frightened or scatter window" | drop for now |
| `tunnel_run` | yes | 1, 1, 0 of 11 | 0, +0.18 | low | available in 8% of states; forced commit 8 is harmful under all three continuations | drop |

Evaluator limits that apply to all five (the evaluator itself was not changed):
- **Metric menu.** The only metrics are four one-step distance gains (`schemas.METRICS`). None is the quantity these capabilities optimise: tour length, interception margin, ghosts near at eating, or pellets per window.
- **Situation menu.** It has no window, late-level or endgame situations.
- **Completion time.** Branches stop at 240 steps and record pellets, not ticks to clear.
- **Single fixed continuation.** The reference policy after the commit is fixed. P7 shows the value of predictive advice depends on matching the follow-up policy.
- **Commit-20 gates.** Commit-20 gates measure persistence that PPO rarely produces (`docs/research/CAPABILITY_SELECTION_DESIGN.md` section 7).

## 6. Keeping autonomous discovery

All five use the existing generator, interpreter, evaluator and experimental library. Records carry `origin_class` and knowledge-source ids as proposed in `docs/research/ADVANCED_GAMEPLAY_RESEARCH.md` section 11.2.

| Route | `pellet_lure` | `route_planner` | `margin_escape` |
|---|---|---|---|
| Autonomous (A) | existing objective menu (`power_pellet_distance_gain`); no research text | `pellet_distance_gain` in `any`; no research text | the existing `avoid_ghost_flee` objective, already run (`configs/objectives/`) |
| Human objective, LLM code (O) | objective text "arrive at a power pellet with dangerous ghosts near and a positive margin", no algorithm | "minimise remaining travel, avoid stranding pellets" | "keep a positive arrival-time margin to reachable tiles" |
| LLM refinement (R) | parent = `caps.py` source + evaluator report; existing refinement loop with parent hash | same | same |
| Deterministic parameter optimisation | `LURE_TICKS` (an execution parameter: it changes which pellet, not whether the skill acts) via `discovery/params.py`, ranked by advice quality, not by the gate | `end_bonus` (execution) | `DEPTH`, safety ticks (`DEPTH` also sets cost) |
| Recombination (C) | priority lists over validated members (for example lure if margin > 0, else escape), recorded as a combined origin; tested in the same headroom harness | | |
| Skeleton + LLM scoring (EoH-style) | the skeleton enumerates legal moves and computes facts per move: pellet distance, ghost arrival margin, forecast ghost tiles (P1 shows these facts are reliable). The LLM writes `score(facts)`; a human-written facts list is labelled as such | | |

Novelty is measured as the agreement of an A or O candidate's actions with the human prototype on the same states (`docs/research/ADVANCED_GAMEPLAY_RESEARCH.md` section 11.3).

## 7. Recommended first implementation phase

1. **Experimental records.** Move `pellet_lure` and `route_planner` from `caps.py` into the experimental library as `origin_class = human_reference`, with source ids. Trim `route_planner` below a mean of 6,000 steps. Keep `margin_escape` as the comparator only after its p99 is under 20,000.
2. **Headroom harness.** Turn P6 and P7 into a `diagnostics/` script that reuses `selective.collect_branch_points` and the existing reference policies. The pre-registered statistics are:
   - advice quality on decisive states against the policy's own action and against a uniform random primitive (paired bootstrap);
   - the commit-8 capability increment under the cross-future check;
   - the perturbation control.
   Use development pools only. Run time is about 18 min for 160 states.
3. **Parameter search.** Run a deterministic parameter search of the execution parameters, ranked by advice quality on a development pool and checked on a second pool. This gives the first human-reference versus optimised comparison with no LLM involved.
4. **Gate to PPO training, fixed in advance.** A capability goes to a hybrid run only if both hold:
   - its advice quality exceeds the policy's own by at least 0.05, with the CI excluding the random-primitive rate;
   - its cross-future commit-8 increment CI excludes 0.
   **The current prototypes fail both**, which is why no training is proposed yet.
5. **Decision for you (not started).** Add a native snapshot export to the harness (`pacman_core.c`; an additive function, about 20 lines). The scratch executable shows it is exact and costs 3.3 µs. It is the only route measured here that beats the policy's own choices, and it makes the headroom harness about 2,000 times cheaper per branch. A lookahead capability built on it is a native planner and must be its own origin class, never compared with LLM skills as if it were one.

Deprioritised on this evidence: `timed_hold` (waiting harmful, P4), `target_bait` (no leverage, P2), `tunnel_run`, `window_sweep`. Ghost grouping (CAP-5) was not probed. The forward model (P1) remains useful as *information* for predictive capabilities, not for waiting.

## 8. Limitations

- **Sample size.** One development seed (7301) and 160 headroom states. The danger bucket has 14 states, so recovery from danger is underpowered.
- **Prototypes.** The prototypes are untuned first drafts. A null result here is about these drafts, not about the capability families.
- **Oracle definition.** The oracle uses one lexicographic key at a 240-step horizon. It does not capture completion time, and decisive-state labels depend on that key.
- **Waiting and hiding.** The waiting probes used the controller and a noisy controller as continuations, not PPO. The hiding search started from full-pellet games only.
- **Forward model.** Fidelity was measured at pixel level in Python. The skill-language tile-level forecast was costed but its fidelity was not measured; with assumed heading it should be at most the 0.965 measured at 16 steps.
- **Timing.** All timings were taken while another training job used the CPU.
