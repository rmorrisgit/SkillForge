# Human-informed advanced gameplay capabilities: research synthesis, engine audit and experimental design

Status: **research and design only.** Nothing was implemented, trained, discovered, registered, committed or pushed. No engine, training code, acceptance threshold, frozen protocol or existing artifact was modified, and no confirmatory seed was used.
The only things run were two short read-only probe scripts (about 10 s of CPU, kept outside the repository) used to check engine facts; a long training job (python PID 28340) was already running and was not touched.

## 0. How to read this document

Every claim carries one evidence tag. They are never mixed.

| Tag | Meaning |
|---|---|
| **[P]** | Published evidence. Read by me in this investigation (abstract or page) unless marked **[P-brief]**. |
| **[P-brief]** | Published claim as summarised in the task brief, not re-read by me. |
| **[E]** | Verified engine behaviour: read from `pacman.c/pacman.c`, `pacman_gym/pacman_core.c` or `skillforge/` source in this investigation. |
| **[M]** | Measured in this investigation by a probe against the real native engine (section 3.4). |
| **[O]** | Existing SkillForge experimental finding, taken from a repository document or artifact (named). Not re-measured here. |
| **[U]** | Untested proposal or hypothesis. |

Things I could **not** inspect, stated up front:

- **The Pittman grouping video** (`youtube.com/watch?v=LL0LefxiTv0`). My page fetch returned no description or transcript. Everything about it below comes from the task brief. I make no claim about what the video shows.
- **The Pac-Man Dossier.** A PDF exists at `pacman.c/pacman-dossier.pdf`, but I did not extract its text. Statements about arcade behaviour are from the brief, from the comments in `pacman.c` (which cite the Dossier) and from my own recollection, tagged **[P-brief]** or **[recalled]**. Where it matters, I checked the *engine* instead, which is what the task requires.
- **Papers.** I read the abstracts or demo pages of Szita and Lorincz, Schrum and Miikkulainen (demo page), and EASpace. For the others I rely on the brief and on the earlier literature review in `docs/research/ARCHITECTURE_REVIEW.md` (tagged **[P]** there). Quantitative results of papers are not reproduced here.

Content from web sources is paraphrased. Sources are listed in section 14.

## 1. Executive summary

1. **The engine supports more than the skill API exposes.** Ghost targeting, the scatter/chase clock, scheduled reversals, frightened timing, speeds and the tunnel slowdown are all deterministic and readable from the source **[E]**. A skill can already see ghost tiles, directions, modes, per-ghost frightened time left, the scatter/chase phase and its remaining ticks (Skill API v2 **[O]**). It cannot see ghost targets or the committed next turn, but both are computable from what it can see.
2. **The engine is not the arcade game.** There is no Cruise Elroy, no level-dependent speeds, no Pinky/Inky overflow quirk, no pause of the scatter/chase clock during frightened mode, and no level-dependent ghost-house limits **[E]**. Pittman's "manage Blinky's speed as pellets are consumed" technique has **no counterpart** here. Published Ms. Pac-Man results come from a game with stochastic ghosts **[recalled]**; ours is fully deterministic, so planning and prediction are *more* reliable here than in those papers.
3. **Intentional waiting is possible but constrained.** `NOOP` means "keep going", not "stop". Pac-Man stands still only against a wall, and the `stationary` mask used in every training run removes that after one step **[E, M]**. Waiting by oscillation (reverse, reverse) is unaffected by the mask. So the mask does not forbid strategic waiting; it forces it into an oscillating form.
4. **The skill language allows predictive reasoning only in a limited form.** A skill is a pure function with a 20,000-step interpreter budget and a mean-cost requirement of 8,000 **[O]**. Static arrival-time comparison fits. Exact multi-ghost path simulation over a long horizon and any tree search do not **[U: costs not yet measured, section 9.3]**.
5. **Snapshot and restore is not exposed.** Deterministic replay from reset is exact (600 steps reproduced bit-for-bit, including timers) and cheap in absolute terms (about 5 microseconds per step), but lookahead by replay costs time proportional to the game length so far **[M]**. An in-process `memcpy` snapshot looks feasible from the source but needs an additive change to the harness `pacman_core.c`, which needs your approval **[E, U]**.
6. **Ten capabilities are specified (section 7).** Five are implementable on today's skill API (`margin_escape`, `tunnel_run`, `pellet_lure`, `window_sweep`, `route_planner`). Four need one shared, human-supplied *ghost forward model* (information, not strategy): `timed_hold`, `ghost_herd`, `escape_redundancy`, `target_bait`. One needs engine snapshots: `lookahead_veto`. The recommended first library is eight capabilities in three tiers (section 8).
7. **Repeated single-step selection can represent waiting and herding in principle, but PPO's current observation cannot trigger them.** `features_v2` has no scatter/chase clock and no frightened timer; the speedrun reward has `life_loss = 0` and `step = -0.5`, so waiting costs reward and survival is rewarded only indirectly **[E, O]**. The timer-feature arm that already exists is therefore a prerequisite for any waiting capability, not an optional control.
8. **The capability evaluator (capability_v2) cannot see the intended benefit of long-horizon strategies, and I recommend not changing it.** Commit lengths 1, 5 and 20 steps are 4, 20 and 80 game ticks (up to 1.3 s); a scatter phase is 420 ticks. A waiting capability also loses pellets by construction. I recommend a separate, *reported* long-horizon profile and an oracle-selection headroom study (E2) that needs no PPO training (section 12).
9. **Human and autonomous origins can be kept apart** with a provenance record, a knowledge-bundle hash per generation arm, and a behavioural novelty measure against the human library (section 11).
10. **First recommended step** is not training. It is the cheap engine-fidelity and headroom work in section 13 (stages 0 to 2), because every strategic capability here depends on a ghost forward model whose fidelity has not yet been measured.

## 2. Research synthesis

### 2.1 Source-by-source

| Source | What it shows | Evidence | What transfers to SkillForge | What does not |
|---|---|---|---|---|
| [Pac-Man Dossier](https://pacman.holenet.info/) (also [mirror](https://phil.rodgers.ai/pacmandossier/)), local PDF | Ghost targeting, chase/scatter schedule, reversals, frightened behaviour, tunnel speeds, house release, Cruise Elroy, cornering, level-dependent mechanics, "areas to exploit" such as red zones | [P-brief], and `pacman.c` cites it in comments **[E]** | Targeting rules, the clock and red zones are implemented and verified (section 3) | Elroy, level speeds, overflow quirk, clock pause are absent **[E]** |
| Pittman grouping tutorial ([video](https://www.youtube.com/watch?v=LL0LefxiTv0)) | Experts park Pac-Man, wait out reversals, group ghosts, lead them to power pellets, manage Blinky's speed | [P-brief]. **Video not inspected** | Waiting, reversal timing and grouping rely on deterministic targeting, which the engine has | Blinky speed management; score-maximising goals differ from speedrunning; arcade hiding places are unverified here |
| [Szita and Lorincz 2007](https://doi.org/10.1613/JAIR.2368) | Human-designed observation and action modules, selected and prioritised by cross-entropy search; actions are temporally extended and **may act concurrently**; learned policies beat the hand-built one and reach average-human score; success is attributed to concurrency and a bias toward low-complexity policies | [P] abstract | Module library as the unit of design; learned priorities over fixed capabilities | **Our architecture selects one capability per decision**, so concurrency must be approximated (section 7.0) |
| [Schrum and Miikkulainen 2016](https://nn.cs.utexas.edu/downloads/papers/schrum.tciaig16.pdf), [demo](https://nn.cs.utexas.edu/demos/pacman/imprison.html) | Evolved modular networks. Beyond a threat/edible split, evolution found a *luring/surrounded* module: active when nearly surrounded at a junction, it leads to safety or toward a power pill so it is eaten at an opportune time. The human-specified threat/edible split performed worse than the discovered luring split | [P] demo page | Supports capabilities that describe tactical situations, and learned selection among them. Supports `pellet_lure` and `escape_redundancy` | Evolution trained module internals and selection together; we fix the capabilities |
| [Pepels, Winands, Lanctot 2014](https://doi.org/10.1109/TCIAIG.2013.2291577) ([group page](https://project.dke.maastrichtuniversity.nl/games/games_pacman.htm)) | Real-time MCTS for Ms. Pac-Man by simulating future outcomes | [P-brief] | A fast, deterministic engine makes simulation cheap; `lookahead_veto` | Needs snapshots, which we lack; their game has stochastic ghosts |
| [Hybrid Reward Architecture, van Seijen et al. 2017](https://arxiv.org/abs/1706.04208) ([blog](https://www.microsoft.com/en-us/research/blog/hybrid-reward-architecture-achieving-super-human-ms-pac-man-performance/)) | Decomposes reward into components with specialised value estimates, then combines them | [P-brief] | Supports decomposing gameplay into objectives; suggests per-capability *advice features* for PPO (section 7.0) | Different mechanism from an expanded action space |
| [Options, Sutton, Precup, Singh 1999](https://www.ece.uvic.ca/~bctill/papers/learning/Sutton_etal_1999.pdf) | Option = initiation set, internal policy, termination | [P-brief] | Frames strategic waiting; our `None` is an initiation set | Not assumed necessary (section 9.1) |
| [EASpace](https://arxiv.org/abs/2212.03540) | Turns each sub-optimal expert policy into several macro-actions with different execution times, adds them to the primitive action space, and adds an intrinsic reward proportional to execution time | [P] abstract | A capability need not beat the reference everywhere to be useful; duration variants as a cheap experiment (E5) | Needs an intrinsic reward and multi-step execution, both outside the current design |
| [Voyager](https://voyager.minedojo.org/) ([paper](https://arxiv.org/abs/2305.16291)) | Growing library of LLM-written, composable skills; LLM plans the selection | [P] (`docs/research/ARCHITECTURE_REVIEW.md`) | Library growth and composition; skills as code | Voyager's planner is an LLM; ours is PPO |
| [EoH, Liu et al. 2024](https://proceedings.mlr.press/v235/liu24bs.html) ([code](https://github.com/FeiLiu36/EoH)) | LLM-written heuristics (thought plus code) evolved with deterministic fitness | [P] (`docs/research/ARCHITECTURE_REVIEW.md`) | Human capabilities as seeds; evolutionary operators; LLM writes a scoring function inside a fixed template | Needs a scalar fitness and discipline against selection noise **[O]** |
| [Thiery and Scherrer 2009](https://doi.org/10.3233/ICG-2009-32104) | Handcrafted features plus an optimised decision policy work in Tetris | [P-brief] | Transfer rationale (section 10) | Not implemented here, by instruction |

### 2.2 What the literature jointly suggests (and what it does not)

- **Compact human-designed modules plus a learned or searched combiner** is a recurring pattern (Szita, Schrum, HRA) **[P]**. SkillForge fits the pattern; the open question is which modules.
- **Discovered tactical situations beat a hand-specified split** in at least one case (Schrum, luring) **[P]**. That is a precedent for letting capabilities be defined by situations rather than by a flee/chase split, and for keeping autonomous discovery.
- **Prediction by simulation works when simulation is cheap** (Pepels) **[P-brief]**. Our engine runs about 190,000 agent steps per second per process **[M]**, which supports the claim, but only if snapshots exist.
- **Published results are for Ms. Pac-Man with stochastic ghosts** **[recalled]**. Do not treat their numbers as predictions for this deterministic engine (section 3.1).

## 3. The engine, as it actually is

### 3.1 Original Pac-Man, Ms. Pac-Man and this engine are three different games

| Property | Arcade Pac-Man (Dossier) | Ms. Pac-Man (papers above) | **This engine** |
|---|---|---|---|
| Source | arcade ROM behaviour | arcade/clone | floooh `pacman.c`, unmodified, in a headless harness (`pacman_gym/pacman_headless.h`) **[E]** |
| Ghost randomness | none outside frightened mode | ghost decisions contain randomness **[recalled]** | none outside frightened mode; frightened uses a seeded xorshift reset at each life and level start **[E]** |
| Targeting | Blinky tile; Pinky 4 ahead (with up-direction overflow quirk); Inky via Blinky; Clyde 8-tile rule | differs | Blinky tile; Pinky 4 ahead with **no overflow** (source `FIXME`); Inky doubles the vector from Blinky to the tile 2 ahead; Clyde chases when squared distance > 64 **[E]** |
| Cruise Elroy | yes | n/a | **absent** (no match in the source) **[E]** |
| Speeds | change with level, Pac-Man speeds up in frightened mode | differs | **constant on every level**; Pac-Man 7/8 px per tick, ghosts 6/7, tunnel and frightened 1/2, eyes 1.5 **[E]** |
| Scatter/chase clock | pauses in frightened mode | differs | **does not pause** **[E]** |
| Frightened duration | per level, falls to 0 | differs | per level table (360 ticks on level 1, about 1 tick from level 17) **[E]** |
| Ghost house release | level-dependent dot limits | differs | personal limits 0, 0, 30, 60 on **every** level (`FIXME` in source), global counter 7/17/32 after a death, force-out after 4 s without a dot **[E]** |
| Determinism | yes | no | yes: the whole game is a function of the action sequence **[E, M]** |

### 3.2 Verified mechanics that matter for strategy

All **[E]** unless marked. Tick = 1/60 s. One agent step = 4 ticks (`frame_skip`).

| Mechanic | Engine fact | Consequence for capabilities |
|---|---|---|
| Ghost turning | A ghost chooses its **next** direction when it is at a tile centre, using the tile one step ahead of its current heading and its **current target**. It never reverses by choice. Ties prefer up, left, down, right. Red zones forbid choosing up on 12 tiles | A ghost is committed to a turn one tile before it takes it. Pac-Man can change what the ghost *will* target after the ghost has committed (decision lag). This is the basis of baiting, and it is **verified in source but not yet demonstrated by experiment** **[U]** |
| Reversals | Any transition out of scatter or chase (to chase, scatter or **frightened**) sets the ghost's next direction to the reverse. Leaving frightened does **not** reverse | Reversals happen at known ticks 420, 1620, 2040, 3240, 3540, 4740, 5040 of each life/level clock, and at every power pellet. **[M]** at tick 420: Blinky, Pinky and Inky switched scatter to chase and their headings flipped at the next tile centre, 8 to 28 ticks later |
| Clock | One global clock per life or level, schedule 7, 20, 7, 20, 5, 20, 5 s then chase for good. Not paused by frightened. Same on every level | `state.time.phase_ticks_left` is exact. A waiting window is fully predictable |
| Power pellet | Starts the level's frightened duration for all four ghosts and reverses chasing/scatter ghosts. Pac-Man stalls 3 ticks. Eaten ghosts become eyes, immune until the next pellet, and re-leave the house in scatter. Eating a ghost freezes the game 60 ticks | Frozen ticks are skipped inside `PacmanEnv.step` and are not agent steps **[E]** |
| Frightened movement | Target is random: two draws from a shared xorshift generator per frightened ghost per target update. The generator restarts from the same seed at every life and level start | Frightened motion is deterministic given the full history but **not predictable from the skill-visible state**. A native simulator that copies the whole state predicts it exactly |
| Speeds | Pac-Man 9.14 ticks per tile, +1 tick per dot, +3 per power pellet. Chasing/scattering ghost 9.33 ticks per tile; 16 in the tunnel (row 14, x <= 5 or x >= 22) and when frightened; eyes 5.33 | On a dotted corridor a ghost is about 8% faster than Pac-Man; on a cleared corridor Pac-Man is about 2% faster. In the tunnel Pac-Man gains a factor of about 1.75 |
| Cornering | Pac-Man can start a turn before the tile centre and can reverse at any time; ghosts cannot | Pac-Man's escape options are richer than a tile-graph model suggests |
| House release | As in the table above | Release timing is derivable from `dots_eaten` and ghost modes, except after a death (global counter state is not exposed) |
| Level end | All 244 pellets, including the four power pellets, must be eaten | Power pellets cannot be skipped; "conservation" can only mean **ordering** |

### 3.3 What the skill and the PPO policy can see

| Item | Skill API v2 **[O, E]** | PPO `features_v2` **[E]** |
|---|---|---|
| Pac-Man tile, pixel, offset, direction, stopped flag | yes | yes (offset, direction one-hot) |
| Ghost tile, pixel, direction, mode | yes | relative position, direction and a mode one-hot |
| Ghost targets, committed next turn | **no** | no |
| Per-ghost frightened ticks left, nominal ticks per tile | yes | **no** |
| Scatter/chase phase and ticks left, round ticks | yes | **no** (optional `TimerFeatures` wrapper exists) |
| Dots eaten, pellets remaining, power pellets, ghosts eaten this pellet | yes | dots eaten and a 5x11x11 local window plus global pellet maps |
| Ghost-house dot counters, force-out timer, RNG state | **no** | no |
| Reward | n/a | speedrun preset: +10 per pellet, +1000 per level, -0.5 per step, `life_loss = 0`, no score term **[O]** |

### 3.4 Probes run for this document (read-only, scratch directory, bare environment)

| Probe | Result |
|---|---|
| Determinism and replay | A 600-step game was replayed from reset with the same actions and matched exactly on Pac-Man, all ghosts, all seven timers and score. Replay cost 2.8 ms, about 4.7 microseconds per step |
| Environment throughput | 193,760 agent steps per second (50,000 steps, 101 resets) in one process, with another training job running. This is the bare environment, without the skill interpreter, the policy or the controller |
| Reversal at the scheduled switch | At round tick 420, three of four ghosts changed mode from scatter to chase; their headings changed at the next tile centre (ticks 428 to 448) |
| Waiting | Pressing up into a wall then `NOOP` for 20 steps left Pac-Man at a fixed pixel position, confirming that stopping is possible without the mask. Under the `stationary` mask, `masking.py` permits only moving actions once he is stopped, so a wall-stop lasts one step per entry **[E]** |

Not measured: engine state size, snapshot round-trip, interpreter cost of any predictive skill, ghost forward-model fidelity, existence of safe hiding places.

## 4. Existing SkillForge findings that constrain this work

| Finding | Source | Relevance |
|---|---|---|
| Controller loses 1.05 lives per 1000 steps, speedrun PPO 3.86. 79% of speedrun-PPO deaths and 91% of controller deaths happen with a power pellet still on the map; median pellets left at death 70 and 77; ghost within 3 steps in only 3.0% of PPO steps (controller 10.5%) | `runs/diagnostics/trajectories.json` (30 games per policy) **[O]** | Unused power pellets and a late-level survival problem point at `pellet_lure`, `margin_escape`, `route_planner` |
| In the positive control PPO chose the flee skill 0.8 to 0.9% of the time and relied on the controller clone; with the clone masked, B completed 0 of 30 | `docs/research/HYBRID_POSITIVE_CONTROL_RESULTS.md` **[O]** | A narrow specialist may be ignored. Compare against arm B1, not only A |
| Consecutive selection of a skill: 1.5 in training, 5.6 in deterministic evaluation; 5.9% of runs reach 20 | same document and `docs/research/CAPABILITY_SELECTION_DESIGN.md` **[O]** | Repeated single-step selection does not sustain long behaviours today (section 9.1) |
| Three qualifying flee candidates are positive within 3 steps of a ghost and negative at 4 to 8 steps | `docs/research/CAPABILITY_SELECTION_DESIGN.md` section 3 **[O]** | Context-dependent value is real; forced activation hides it |
| Parameter optimisation repaired reliability and shifted applicability, not capability | same, section 6 **[O]** | Do not expect threshold tuning to produce strategy |
| Qwen 7B under-searches (copies its own code); Llama 8B produces diverse but unreliable code; K2 mechanics text was not used by any candidate | `docs/research/ARCHITECTURE_REVIEW.md` **[O]** | Argues for skeleton-plus-scoring-function generation (section 11) |
| Masks leak information: the flee bit is exactly "ghost within 3 steps" | `docs/research/CAPABILITY_SELECTION_DESIGN.md` section 5 **[O]** | Availability design matters for any new capability |
| capability_v1 and v2 exist, uncommitted, as the experimental tier; v2 removes persistence as a gate and adds a margin over a constant control | `docs/CAPABILITY_V1.md`, `docs/CAPABILITY_V2.md` **[O]** | I treat them as the evaluator of record and propose no change |

## 5. Engine compatibility matrix

Legend: **S** supported now; **N** needs additional information, tooling or an approved change; **X** not supported by this engine or architecture; **?** unknown, a probe is specified.

| # | Technique or need | Status | Basis |
|---|---|---|---|
| 1 | Predict each ghost's committed next turn from positions and directions (Blinky, Pinky, Inky, Clyde rules) | **S** (information) / **N** (a helper to do it cheaply) | Rules in source **[E]**; all inputs exposed **[O]**; fidelity at pixel level untested **[U]** (E0.1) |
| 2 | Exploit decision lag (ghost commits one tile early) | **?** | Mechanism in source **[E]**; no demonstration (E0.2) |
| 3 | Read scatter/chase phase and time to change | **S** | `state.time.phase`, `phase_ticks_left` **[O]**; clock verified **[E, M]** |
| 4 | Read frightened time left per ghost | **S** | `.frightened_ticks_left` **[O]** |
| 5 | Anticipate scheduled reversals | **S** | **[E, M]** |
| 6 | Predict frightened ghost movement from skill-visible state | **X** for skills; **N** for native simulators | Hidden RNG state **[E]** |
| 7 | Player and ghost speeds | **S** nominal; stalls from dots must be counted by the skill | **[E]**, API `ticks_per_tile` **[O]** |
| 8 | Tunnel use and slowdown of ghosts | **S** | Geometry and speeds **[E]**; helpers handle wrap **[O]** |
| 9 | Deterministic simulation | **S** | **[E, M]**, replay integrity checks in the evaluators **[O]** |
| 10 | Snapshot and restore of game state | **X** through the current API; **N** for an in-process copy | Static state struct with no owned heap pointers in the parts I read **[E]**, size not measured; needs a harness addition (E0.6, approval-gated) |
| 11 | Restore by replaying from reset | **S** | **[M]** 4.7 microseconds per step; used today by `selective.py` **[O]** |
| 12 | Bounded lookahead without altering the real game | **S** with private environment copies, **N** for cheap in-loop use | One game per loaded library; `PacmanEnv` loads a private library copy per instance **[E]** |
| 13 | Many parallel simulations | **N** | Each needs its own library copy and process memory; cost not measured |
| 14 | Documented arcade hiding places exist in this engine | **?** | The maze has 300 reachable tiles, 34 junctions, no dead ends **[O]**; arcade hiding places were not checked. Mechanics differ (no Elroy, constant speeds), so they cannot be assumed (E0.3) |
| 15 | Intentional waiting at all | **S** by oscillation; wall-stop only without the mask | **[E, M]** |
| 16 | Stationary mask prevents strategic waiting | **Partly.** It removes wall-stop waiting beyond one step; it does not affect oscillation | `masking.py` **[E]** |
| 17 | Cruise Elroy exploitation | **X** | Absent **[E]** |
| 18 | Level-dependent speed tactics | **X** | **[E]** |
| 19 | Pinky/Inky overflow manipulation | **X** | **[E]** |
| 20 | Clock pause in frightened mode | **X** (arcade behaviour not reproduced) | **[E]** |
| 21 | Anticipate ghost-house release | **S** before the first death on a level; **N** after (global counter state hidden) | **[E]** |
| 22 | Red-zone exploitation (ghosts cannot choose up on 12 tiles) | **S** | **[E]**, static maze knowledge |
| 23 | Power-pellet timing and lure | **S** | positions and timers exposed **[O]** |
| 24 | Region clearing during frightened or scatter windows | **S** | timers and pellet maps exposed **[O]** |
| 25 | Pellet-route planning | **S** within the cost budget | `distance_map`, `find_tiles` **[O]** |
| 26 | Predictive planning in the skill language | **Partly** | 20,000 steps per call, mean <= 8,000, recursion <= 12, no nested functions, pure function **[O]**. Static arrival-time comparison fits; path simulation for several ghosts over a long horizon probably does not **[U]** (E0.5) |
| 27 | Stateful skills (memory between calls) | **X** | Pure function of state **[O]**. State-encoded progress works (position, direction, timers carry the phase) |
| 28 | Multi-step skills | **X** by design (`STEPS_PER_SELECTION = 1`) **[O]**; only the evaluator's commit length uses multiple steps | Not needed until a trigger is met (section 9.1) |
| 29 | Concurrent modules (Szita) | **X** (one capability per decision) | **N** for approximations (section 7.0) |
| 30 | PPO can see the scatter/chase clock and frightened timers | **N** | Only through `TimerFeatures`, which exists as an arm **[O]** |
| 31 | Replay files carry what analysis needs | **S** | `skillforge-replay/1`: action sequence, outcome and final-state digest; hidden state is re-derived by re-simulation **[O]** |
| 32 | Action masks and skill legality | **S** | A skill's action must be in the primitive mask **[O]** |
| 33 | Evaluating long-horizon strategies with the existing evaluator | **Partly** (section 12) | **[O, E]** |

## 6. Is strategic waiting possible, and is it currently measurable?

**Possible.** Pac-Man keeps moving unless he is against a wall. `NOOP` keeps the current heading. Two ways to wait exist:

1. *Wall-stop.* Run into a wall and hold. Works with `mask = none`. Under `stationary` (all existing runs) a stopped Pac-Man may only choose moving actions, so a hold lasts one step (4 ticks) **[E, M]**.
2. *Oscillation.* Reverse each step inside a cleared segment. Pac-Man moves about 3.5 pixels per step, so two reversals stay within roughly one tile. This is legal under the mask. It changes Pac-Man's heading every step, which changes Pinky's and Inky's targets (both depend on his direction) **[E]**. Whether that helps or harms is **[U]**.

**Intentional versus accidental.** Existing measurement code (`stood_still`, `reversal_rate`) records stationary steps and reversals **[O]**. A waiting capability must be judged by an *intent* quantity, for example "no dangerous ghost reached the hold segment before the scheduled reversal", not by the absence of movement. A policy that stalls by accident also shows no movement; the two are separated by (a) the capability's own record of why it acted, (b) the predicted ghost trajectory, and (c) the counterfactual of not waiting.

**Does the stationary mask matter?** It removes the cheap version of waiting. I do **not** recommend changing it (it is part of every frozen training hash). Oscillation-based waiting works inside it. A hybrid experiment that wants wall-stop waiting would need a separate, versioned mask mode and a fresh baseline; that is outside this investigation.

**Reward compatibility.** Under the speedrun preset a step costs 0.5 and a life costs nothing directly **[O]**. Twenty waiting steps cost 10 reward, about one pellet. Surviving matters only through the pellets it lets PPO collect later. This is a structural reason a waiting capability could be ignored even if it saves lives. The `life_loss` preset variants already exist as runs (`speedrun_1M_maskstationary_lifeloss250_seed1`); I did not read their results.

**Does the evaluator capture waiting?** See section 12.

## 7. Capability catalogue

### 7.0 Design rules applied to every capability

- **Technical applicability only.** A capability returns an action wherever the quantity it optimises is defined (for example, at least one dangerous ghost exists, or at least one power pellet remains). It does **not** carry a strategic gate such as "only within 3 steps of a ghost". The earlier flee candidates show why: a strategic gate written by a 7B model removes exactly the states PPO needs to explore, and the mask leaks it as information **[O]**. PPO decides when.
- **No full controller.** Each capability optimises one quantity and returns one action. None collects pellets and avoids ghosts and manages power pellets in one rule.
- **Concurrent modules (Szita) within one-action-per-decision.** Szita's modules act concurrently with learned priorities **[P]**. Two approximations are compatible with our architecture, both **[U]**:
  1. *Lexicographic tie-breaks inside a capability*: the primary quantity decides, a secondary quantity (pellets) breaks ties. This is how `margin_escape` becomes "escape routes that also collect pellets".
  2. *Advice features*: expose each capability's preferred action, or its score vector, to PPO as observation features without making it an action. This is the information control (`C_info`) of `docs/research/CAPABILITY_SELECTION_DESIGN.md`, extended with content. It is closest to HRA's decomposition **[P-brief]**.
- **Provenance.** Every capability here has an origin class (section 11). All are `human_reference` until generated otherwise.
- **Costs** are **estimates [U]** against the 8,000-step mean budget unless stated.
- **Pseudocode** uses the skill-language helper names (`distance_map`, `moves`, ...) but is not guaranteed to compile; it is a specification.

### 7.1 Summary

| ID | Name | Family | Tier | Needs beyond API v2 | Steps | Source of inspiration |
|---|---|---|---|---|---|---|
| CAP-1 | `timed_hold` | Timing, waiting | 2 | ghost forward model | multi (state-defined) | Pittman parking and reversals; Options |
| CAP-2 | `margin_escape` | Predictive navigation | 1 | none | single | Szita, Schrum, Pepels |
| CAP-3 | `escape_redundancy` | Predictive navigation | 2 | ghost forward model, graph cycle info | single | Szita, Schrum (surrounded module) |
| CAP-4 | `tunnel_run` | Predictive navigation | 1 | none | multi (about 28 steps), state-defined | Dossier tunnel speeds |
| CAP-5 | `ghost_herd` | Enemy manipulation | 2 | ghost forward model | multi (tens of seconds) | Pittman grouping |
| CAP-6 | `pellet_lure` | Resource management | 1 | none | single, path persists | Schrum luring, Pittman, Szita |
| CAP-7 | `window_sweep` | Resource management, clearing | 1 | none | single, path persists | Brief section 2; Dossier scatter corners |
| CAP-8 | `route_planner` | Efficient clearing | 1 | none | single | Thiery and Scherrer (handcrafted knowledge plus optimisation) |
| CAP-9 | `lookahead_veto` | Predictive simulation | 3 | engine snapshot | single | Pepels et al. |
| CAP-10 | `target_bait` | Enemy manipulation | 2 (research) | ghost forward model, E0.2 success | multi | Pittman, engine source analysis |

Additional families beyond the brief's examples that I considered and *did not* promote: ghost-house-release anticipation (needs hidden counters after a death), fruit (not needed to clear a level), red-zone use (a static fact better given to a capability than made its own), and "eat frightened ghosts for time" (unknown sign for speedrun; the brief says to pursue ghosts only when useful, so it is left to `pellet_lure` and PPO).

### 7.2 Shared enabling component: the ghost forward model (information, not strategy)

Four capabilities (CAP-1, 3, 5, 10) are only meaningful with a prediction of where chasing ghosts will go. API v2 gives ghost tiles and headings but only a conservative reachability bound (a ghost cannot reach tile v sooner than `distance * ticks_per_tile`). That bound is too weak for waiting: it only certifies holds that are farther than the whole wait, which for a 100-step wait is never true.

Proposal **[U]**: a helper `predict_ghosts(state, ticks, pacman_plan)` returning, per chasing or scattering ghost, its predicted tile at `ticks` ahead, assuming Pac-Man follows `pacman_plan` (a heading or a tile path). It states a fact about engine rules; it chooses nothing. Requirements:

- Implemented from the verified rules in section 3.2 and **measured against the engine** (E0.1) before anything uses it. Report fidelity as the fraction of predicted ghost tiles equal to engine tiles at horizons 4, 8, 16, 32 steps, split by ghost, by mode, and by whether a power pellet or release event occurred.
- Frightened ghosts excluded (unpredictable from visible state).
- Documented as a **human-supplied tool** in the provenance record, so any capability using it is labelled as using it.
- Cost bounded by construction (a lookup per ghost per tile, not a search).

Whether this belongs in the skill API (a version 3, additive like version 2) or in a native layer is a decision for you; it is not made here.

### 7.3 CAP-1 `timed_hold`: wait for a scheduled reversal

- **Purpose.** Hold in a safe segment while ghosts that are approaching along their current routes are reversed by the scheduled clock, then resume.
- **Source.** Pittman's "park in a hiding location and wait for scheduled reversals" **[P-brief, video not inspected]**; reversal mechanics **[E, M]**; options framing **[P-brief]**.
- **Required information.** Pac-Man tile, heading; ghost tiles, headings, modes; `phase_ticks_left`; maze graph; pellet map (to prefer already-cleared segments); ghost forward model.
- **Algorithm.** For each pair of adjacent cleared tiles (a hold segment) within reach, predict whether any chasing ghost's tile enters the segment before the next reversal (plus one tile-centre delay). Choose the reachable segment with the best minimum margin. If already on it, oscillate; otherwise step toward it.
- **Pseudocode.**
```
def skill(state):
    R = state.time.phase_ticks_left            # -1 once the last chase has begun
    if R < 0: return None                      # technical: no scheduled reversal exists
    horizon = min(R + 12, 400)                 # ticks; 12 covers the delay to the next tile centre
    ghosts = [g for g in state.ghosts if g.dangerous]
    if not ghosts: return None
    paths = predict_ghosts(state, horizon, plan=HOLD_AT_CANDIDATE)   # one prediction per candidate
    best = None
    for seg in hold_segments(state, reach_limit=12):                 # adjacent cleared tile pairs
        margin = min(ticks_until_ghost_in(seg, paths_for(seg)) for each ghost) - horizon
        eta = my_ticks_to(seg)
        if eta >= first_time_a_ghost_could_block_route(seg): continue
        score = (margin, -eta)
        if best is None or score > best[0]: best = (score, seg)
    if best is None: return None
    seg = best[1]
    here = state.player.tile
    if here not in seg: return first_action(state, here, seg[0])
    other = seg[1] if here == seg[0] else seg[0]                    # oscillate: go to the other tile
    return action_between(state, here, other)
```
- **Applicability (technical).** A scheduled reversal exists (`phase_ticks_left >= 0`), at least one dangerous ghost exists, and a hold segment is reachable. No distance threshold.
- **Cost.** One prediction per candidate; capped to a few candidates. Estimated 3,000 to 12,000 interpreter steps with a forward-model helper charged per ghost tile; likely above the mean bound without a native helper **[U]**.
- **Failure cases.** Prediction error; a ghost leaving the house during the hold (release is invisible after a death); Clyde's 8-tile switch changing his target; oscillation flipping Pinky/Inky targets toward the segment; waiting that costs steps with no gain when ghosts were never coming; hold on a dotted segment eats the dots and changes the stall pattern.
- **Single or multi-step.** Each decision is one step, but the *behaviour* spans up to about 105 steps (a scatter phase is 420 ticks). Progress is encoded in the state (position, clock), so repeated single-step selection can reproduce it if PPO re-selects each step.
- **Isolated evaluation.** In situations where a chasing ghost is within about 12 tiles and a reversal is within about 60 steps: fraction of branches in which the minimum ghost distance never falls below 2 tiles until the reversal plus 8 steps, against a random legal reference, the constant `NOOP`/keep-going control and the controller. Intent metric, not stillness.
- **Strategic counterfactual.** Replay from the same state, apply the capability for a commit of `min(R/4, 60)` steps then hand control to the reference; compare deaths in 240 steps and pellets lost. Report at commits 1, 5, 20, 60 and "until reversal".
- **Expected usefulness to PPO.** High if PPO can see the clock; otherwise low. Needs the timer-feature arm.
- **Relevance to speedrunning.** Indirect. It costs steps and saves lives. Its value depends on the reward weighting of death, which is zero in the speedrun preset **[O]**.

### 7.4 CAP-2 `margin_escape`: move that maximises the interception margin

- **Purpose.** Pick the move that keeps the largest time margin between Pac-Man's arrival at reachable tiles and the earliest ghost arrival, breaking ties toward pellets. A replacement for distance-only flee.
- **Source.** Szita and Lorincz: retreat from dangerous ghosts, choose safer junctions, move away from the collective ghost centre, while concurrently collecting pellets **[P]**; Schrum: escape when nearly surrounded **[P]**; short-horizon simulation in Pepels **[P-brief]**.
- **Required information.** All dangerous ghosts (tile, heading, `ticks_per_tile`), Pac-Man `ticks_per_tile`, graph, pellets.
- **Algorithm.** For each legal move `m`: tile `t_m`. Compute Pac-Man time-to-tile `Tp(v)` from `t_m` by `distance_map` times `ticks_per_tile` (add one tick per remaining dot on the path as a refinement). Compute ghost time-to-tile `Tg(v)` from each ghost's current tile; add two tiles of cost for any route that needs a reversal (a ghost cannot reverse) as an approximation to directed distance. A tile `v` is *safe* when `Tp(v) + margin < Tg(v)`. Score a move by the safe set it keeps: the number of distinct safe exits at the boundary, then the largest minimum margin, then pellets within the safe set.
- **Pseudocode.**
```
def skill(state):
    ghosts = [g for g in state.ghosts if g.dangerous]
    if not ghosts: return None
    gmaps = [(distance_map(state, g.tile, 20), g.ticks_per_tile) for g in ghosts]
    best = None
    for a, t in moves(state, state.player.tile):
        if a not in state.legal_actions: continue
        pm = distance_map(state, t, 20)
        safe = 0; exits = 0; worst = 99999; pellets = 0
        for (x, y) in reachable_tiles(pm):
            tp = (pm[y][x] + 1) * state.player.ticks_per_tile
            tg = min(gd[y][x] * gt for gd, gt in gmaps if gd[y][x] >= 0)
            margin = tg - tp
            if margin > SAFETY_TICKS: safe += 1; pellets += is_pellet(state, (x, y))
            else: worst = min(worst, margin)
        exits = count_boundary_safe_tiles(...)
        score = (exits_capped(exits), worst, pellets)
        if best is None or score > best[0]: best = (score, a)
    return best[1] if best else None
```
- **Applicability.** At least one dangerous ghost exists.
- **Cost.** Up to 8 distance maps (4 ghosts, 4 moves). About 3,000 to 7,000 steps **[U]**; close to the bound.
- **Failure cases.** Undirected ghost distance misjudges routes where a ghost must turn back; a ghost entering from the house; frightened and eyes ghosts are excluded by mode; Pac-Man's dot stalls change `Tp`; a narrow safe set in a corridor may still be a trap at the far end (see CAP-3).
- **Single or multi-step.** Single step.
- **Isolated evaluation.** Gain in minimum interception margin over the next 5 and 20 steps, against random, constant and controller, across *all* ghost-distance strata (not only near).
- **Strategic counterfactual.** Deaths in 240 steps and pellets, stratified by ghost distance. The prior is that earlier flee skills were positive within 3 steps and negative at 4 to 8 **[O]**; this capability is designed to be less distance-sensitive, which is **[U]**.
- **Expected usefulness to PPO.** Highest of the set: the one family with direct evidence of the failure it addresses (deaths with a ghost within 2 tiles in every recorded case **[O]**).
- **Relevance to speedrunning.** Direct; fewer lives lost, with a built-in pellet tie-break.

### 7.5 CAP-3 `escape_redundancy`: do not enter dead-end-like regions

- **Purpose.** Prefer moves that leave Pac-Man with at least two independent escape routes, and avoid moves that leave only one.
- **Source.** Szita (avoid ghost concentrations, navigate toward safer regions) **[P]**; Schrum's "nearly surrounded" module **[P]**; brief ("preserve multiple escape possibilities", "avoid entrapment").
- **Required information.** CAP-2's safe-set computation plus graph structure: the maze has 34 junctions and no dead ends **[O]**, so "trap" means a region whose every exit is cut by predicted ghost arrival.
- **Algorithm.** Build the safe-tile graph per candidate move (as in CAP-2). Count disjoint exit routes (max-flow on a small graph, approximated by counting safe boundary tiles in different directions). Return the move with the highest count; tie-break by CAP-2's margin.
- **Pseudocode.** As CAP-2, replacing the score with `(num_disjoint_exits(safe_graph, start=t_m), worst, pellets)`.
- **Applicability.** At least one dangerous ghost exists.
- **Cost.** CAP-2 plus a graph pass; probably above the mean bound in the skill language **[U]**.
- **Failure cases.** Approximate disjointness; ghosts in a chain make two exits equivalent; large mazes overstate redundancy.
- **Single or multi-step.** Single.
- **Isolated evaluation.** Fraction of branches in which Pac-Man is never in a state with fewer than 2 safe exits in 20 steps, against CAP-2 and the controller.
- **Counterfactual.** As CAP-2.
- **PPO usefulness.** Overlaps CAP-2; keep it only if E2 shows an increment over CAP-2.
- **Speedrun relevance.** Survival only.

### 7.6 CAP-4 `tunnel_run`: use the tunnel to gain distance

- **Purpose.** When a safe route to the tunnel exists, run through it. Ghosts move at half speed in the tunnel zone (16 ticks per tile against Pac-Man's 9.14), so distance accumulates.
- **Source.** Dossier tunnel behaviour **[P-brief]**; verified in the engine **[E]**.
- **Required information.** Tunnel geometry (row 14, wrap), ghost positions and modes, ticks per tile.
- **Algorithm.** Find the nearer tunnel mouth `E`. If `Tp(E) + margin < Tg(E)` for every dangerous ghost and no dangerous ghost is already in the tunnel zone ahead, step toward `E`. Inside the tunnel continue to the far mouth, then compare exit-side ghost distance; if the exit is unsafe, reverse inside the tunnel (allowed at any time).
- **Pseudocode.**
```
def skill(state):
    ghosts = [g for g in state.ghosts if g.dangerous]
    if not ghosts: return None
    mouths = tunnel_mouths(state)                       # (1,14) and (26,14) from the maze, via helpers
    best = None
    for E in mouths:
        tp = maze_distance(state, state.player.tile, E)
        if tp is None: continue
        margin = min(gd_ticks_to(E, g) for g in ghosts) - tp * state.player.ticks_per_tile
        exit_safe = ghost_distance_after_wrap(state, E, ghosts)
        score = (margin > SAFETY_TICKS, exit_safe, margin)
        if best is None or score > best[0]: best = (score, E)
    if best is None or not best[0][0]: return None
    return first_action(state, state.player.tile, best[1])
```
- **Applicability.** At least one dangerous ghost exists and a tunnel mouth is reachable. (A tunnel mouth is always reachable in this maze; the margin decides whether the capability returns an action.) Returning `None` when the margin is negative is a *technical* statement (the route cannot be completed safely under the model), not a strategic gate.
- **Cost.** Two distance maps plus a ghost map. Low, about 1,500 to 3,000 steps **[U]**.
- **Failure cases.** A ghost at the far mouth; a ghost entering the tunnel behind Pac-Man (still half speed); frightened ghosts; Clyde's 8-tile rule can send him elsewhere.
- **Single or multi-step.** Behaviour spans about 28 steps; heading persists, so repeated selection of the capability or of `NOOP` continues it.
- **Isolated evaluation.** Maze-distance gain to the nearest dangerous ghost after traversal against the controller (the controller does not use the tunnel for escape except as a path).
- **Counterfactual.** Deaths in 240 steps.
- **PPO usefulness.** Moderate. PPO may find tunnel escapes with primitives (the heading persists); that is **[U]**.
- **Speedrun relevance.** The tunnel row has no dots in the standard maze **[recalled; tile contents not re-verified here]**, so it costs time and buys distance.

### 7.7 CAP-5 `ghost_herd`: pull ghosts into a compact group

- **Purpose.** Reduce the spread of the dangerous ghosts so they follow one route, which makes later movement and pellet clearing easier to plan.
- **Source.** Pittman's grouping tutorial **[P-brief, video not inspected]**. Ghosts cannot reverse by choice and share targeting rules, so a long route with no junction choices makes them queue **[E]**.
- **Required information.** Ghost forward model, Pac-Man route options, ghost modes.
- **Algorithm.** For each candidate first move and a default continuation (keep heading along the route a lead-and-loop plan would take), predict the ghosts for `H` ticks and compute dispersion `D` (for example the maximum pairwise maze distance among dangerous ghosts). Choose the candidate that lowers `D`, subject to a minimum predicted margin.
- **Pseudocode.**
```
def skill(state):
    ghosts = [g for g in state.ghosts if g.dangerous]
    if len(ghosts) < 2: return None
    best = None
    for a, t in moves(state, state.player.tile):
        pred = predict_ghosts(state, H_TICKS, plan=CONTINUE_FROM(t))
        D = max_pairwise_maze_distance([p.final_tile for p in pred])
        m = min_margin_along(pred, t)
        if m <= SAFETY_TICKS: continue
        if best is None or D < best[0]: best = (D, a)
    return best[1] if best else None
```
- **Applicability.** At least two dangerous ghosts exist (dispersion needs two).
- **Cost.** `predict_ghosts` per candidate; must be native to fit **[U]**.
- **Failure cases.** Model error accumulates over tens of seconds; Inky's dependence on Blinky couples the ghosts and can split them; Clyde's retreat rule can separate him; the group is a hazard if the plan ends in a dead end; grouped ghosts reach power pellets together, which helps eating but not safety.
- **Single or multi-step.** Multi-step; progress is a state function (the dispersion).
- **Isolated evaluation.** Change in dispersion over 60 steps against the controller and a random legal reference.
- **Counterfactual.** After a grouped state (`D` below a threshold), deaths and pellets in the next 240 steps compared with the same state reached without the capability (the controller replay). This is expensive and needs enough grouped states.
- **PPO usefulness.** Unknown. Benefit may only be visible in combination with `route_planner` or `pellet_lure`.
- **Speedrun relevance.** Unclear. Pittman's goal is score **[P-brief]**; transfer to completion time is exactly what E2 should measure first.

### 7.8 CAP-6 `pellet_lure`: approach a power pellet with ghosts in tow

- **Purpose.** Head toward the power pellet where eating it would neutralise the most nearby danger, and arrive with a positive margin.
- **Source.** Schrum's luring module **[P]**; Szita's approach/avoid power-pellet modules **[P]**; Pittman's "draw grouped ghosts toward power pellets" **[P-brief]**.
- **Required information.** Power pellet tiles, ghost tiles and headings, `ghosts_eaten_this_pellet`, frightened timers, phase.
- **Algorithm.** For each remaining power pellet `P` compute Pac-Man's arrival time and, for each dangerous ghost, its predicted distance from `P` at that time (the conservative bound is adequate here). Score = (arrival margin positive, number of dangerous ghosts within 8 tiles of `P` at arrival, then closeness). Return the first action of the shortest path to the best `P`, avoiding tiles within 2 of a dangerous ghost.
- **Pseudocode.**
```
def skill(state):
    pills = state.power_pellets
    if not pills: return None
    ghosts = [g for g in state.ghosts if g.dangerous]
    best = None
    for p in pills:
        path = shortest_path(state, state.player.tile, p, avoid=danger_tiles(state, 2))
        if path is None: continue
        eta = (len(path) - 1) * state.player.ticks_per_tile
        near = sum(1 for g in ghosts if maze_distance(state, g.tile, p) is not None
                   and maze_distance(state, g.tile, p) * g.ticks_per_tile < eta + LURE_RADIUS_TICKS)
        margin = min([maze_distance(state, g.tile, p) * g.ticks_per_tile - eta for g in ghosts] or [99999])
        score = (margin > 0, near, -len(path))
        if best is None or score > best[0]: best = (score, p, path)
    if best is None: return None
    return first_action(state, state.player.tile, best[2][1])
```
- **Applicability.** At least one power pellet remains and is reachable.
- **Cost.** One path and a few distance lookups per pellet (at most 4). About 2,000 to 5,000 steps **[U]**.
- **Failure cases.** Eating the pellet when no ghost is near wastes the frightened window; approach through a junction a ghost reaches first; a power pellet at the far end of a corridor with a ghost behind Pac-Man.
- **Single or multi-step.** Single, path persists.
- **Isolated evaluation.** Number of dangerous ghosts within 8 tiles of Pac-Man at the moment of eating (higher is better), and survival until eating, against the controller (nearest pellet).
- **Counterfactual.** Deaths and pellets over 240 steps from states with a pellet reachable.
- **PPO usefulness.** Plausible: 91% of controller deaths and 79% of speedrun-PPO deaths occurred with a power pellet still on the map **[O]**. That is correlation only.
- **Speedrun relevance.** Eating ghosts is not rewarded in the speedrun preset **[O]**, but removing danger and the frozen ticks (skipped, not counted as steps) may help; **[U]**.

### 7.9 CAP-7 `window_sweep`: clear the dangerous region while the window is open

- **Purpose.** Use a predictable safe window (frightened time left, or a scatter phase in which ghosts head for far corners) to collect pellets in regions that are dangerous at other times, and leave before it closes.
- **Source.** Brief (clear dangerous regions during frightened or scatter periods; manage resources); Dossier scatter corners **[P-brief]** and `pacman.c` targets **[E]**.
- **Required information.** `frightened_ticks_left` per ghost, `phase`, `phase_ticks_left`, pellet map, ghost scatter corners (engine constants: Blinky (25,-3), Pinky (2,-3), Inky (27,31), Clyde (0,31) **[E]**), ghost house location.
- **Algorithm.** Window budget `B` = remaining frightened time (minimum over frightened ghosts that could still threaten on release) or `phase_ticks_left` in scatter. Define hazard of a region as proximity to the ghost house and to the corridors the ghosts use to reach their corners. Search paths of cost at most `B` minus a return margin that maximise pellets collected in high-hazard regions. Return the first action.
- **Pseudocode.**
```
def skill(state):
    window = max([g.frightened_ticks_left for g in state.ghosts] + [0])
    if window == 0 and state.time.phase != GHOST_SCATTER: return None
    if window == 0: window = max(state.time.phase_ticks_left, 0)
    budget = window - EXIT_MARGIN_TICKS
    best = None
    for target, cost in cluster_targets(state, budget):     # pellet clusters reachable within budget
        gain = hazard_weight(state, target) * cluster_size(state, target)
        score = (gain / max(cost, 1), -cost)
        if best is None or score > best[0]: best = (score, target)
    if best is None: return None
    return first_action(state, state.player.tile, best[1])
```
- **Applicability.** A window exists (some ghost frightened, or the clock is in scatter) and at least one pellet remains.
- **Cost.** One distance map plus cluster scoring. About 3,000 to 6,000 steps **[U]**.
- **Failure cases.** The window is mis-estimated because the clock does not pause during frightened mode (arcade intuition fails **[E]**); eaten ghosts return as eyes then re-leave in scatter; ghosts released during the window; the hazard weights are a human design choice, so they should be kept as a documented table, not tuned silently.
- **Single or multi-step.** Single; path persists.
- **Isolated evaluation.** Pellets collected in the window from hazard regions versus the controller; time-to-clear of those regions.
- **Counterfactual.** Deaths and pellets over 240 steps.
- **PPO usefulness.** Moderate; useful when PPO has a timer observation.
- **Speedrun relevance.** Direct (pellets per step in otherwise dangerous areas).

### 7.10 CAP-8 `route_planner`: cluster-aware collection order

- **Purpose.** Choose the next pellet cluster to minimise total remaining travel, avoiding orphaned pellets and U-turns, with an endgame mode for the last pellets.
- **Source.** Brief section 2 (efficient level clearing); Thiery and Scherrer's argument that handcrafted domain knowledge combined with an optimised decision rule is effective **[P-brief]**; Pittman's "maintain control while clearing the remaining pellets" **[P-brief]**.
- **Required information.** Pellet map, graph, Pac-Man heading.
- **Algorithm.** Group pellets into clusters (connected components under graph adjacency within radius 2). Compute travel costs from Pac-Man and between cluster entry points with a handful of distance maps. Choose the first cluster by minimising `cost_to_cluster + remaining_tour_estimate + orphan_penalty + reversal_penalty`, where the tour estimate is a greedy nearest-neighbour completion and the orphan penalty counts pellets that would be stranded if the cluster is skipped.
- **Pseudocode.**
```
def skill(state):
    pellets = find_tiles(state, DOT) + find_tiles(state, POWER_PELLET)
    if not pellets: return None
    clusters = cluster_pellets(state, pellets, radius=2)
    dm_from_me = distance_map(state, state.player.tile)
    best = None
    for c in clusters:
        entry, d0 = nearest_entry(c, dm_from_me)
        tour = greedy_tour_estimate(state, c, [k for k in clusters if k != c])
        orphan = orphans_if_skipped(state, c, clusters)
        turn = REVERSAL_COST if needs_reversal(state, entry) else 0
        score = d0 + tour + ORPHAN_W * orphan + turn
        if best is None or score < best[0]: best = (score, entry)
    return first_action(state, state.player.tile, best[1])
```
- **Applicability.** At least one pellet remains.
- **Cost.** Several distance maps; probably the most expensive Tier 1 capability, 4,000 to 8,000 steps **[U]**.
- **Failure cases.** Ignores ghosts by design (PPO selects it only when it judges that safe). Cluster definition artefacts. The orphan weight is a human parameter.
- **Single or multi-step.** Single.
- **Isolated evaluation.** Reduction in remaining estimated tour length per step against the nearest-pellet controller, on pellet maps drawn from real game states, with ghosts ignored (this is a pure efficiency measure and does not need the engine to disable ghosts).
- **Counterfactual.** Pellets collected in 240 steps and steps to clear from states with at most 40 pellets left, with deaths reported separately.
- **PPO usefulness.** High in the late level: median pellets left at death are 70 to 77 **[O]**, and PPO collects most of a level's pellets but not the rest **[O]**.
- **Speedrun relevance.** Direct.

### 7.11 CAP-9 `lookahead_veto`: bounded simulation of candidate moves

- **Purpose.** Return the move that survives longest under a fixed continuation, using the real engine as the model. It is a safety check, not a plan.
- **Source.** Pepels et al. **[P-brief]**; the brief asks whether the engine supports bounded lookahead.
- **Required information.** Engine snapshot/restore (not available through the API).
- **Algorithm.** For each legal move: restore the saved state, apply the move, then continue for `H` steps under a reference continuation (keep heading, or the controller); record survival depth and pellets. Return the move with the best `(survival, pellets)`, or `None` if all moves tie.
- **Pseudocode.**
```
def lookahead_veto(env_state):
    saved = snapshot()
    best = None
    for a in legal_actions():
        restore(saved)
        outcome = rollout(first=a, horizon=H_STEPS, continuation=KEEP_HEADING)
        score = (outcome.survived_steps, outcome.pellets)
        if best is None or score > best[0]: best = (score, a)
    restore(saved)
    return None if all_equal(best) else best[1]
```
- **Applicability.** Always computable.
- **Cost.** `K` moves times `H` steps at about 190,000 steps per second **[M]**; for example 5 moves and 40 steps is 200 steps, about 1 ms. With replay instead of snapshots each rollout also costs the game length so far, about 5 ms for 1,000 steps, which is roughly 25 ms per decision and not viable for millions of training decisions **[derived]**.
- **Failure cases.** The continuation policy is not the policy that will actually follow; horizon effect; it is **not an LLM-writable skill** because it needs the environment. If included it is a different origin class (native planner), and it would be unfair to compare it with LLM-discovered skills.
- **Single or multi-step.** Single (its simulation is internal).
- **Isolated evaluation.** Deaths within 40 steps against the controller.
- **Counterfactual.** As CAP-2.
- **PPO usefulness.** Likely high as a safety head; also likely to dominate the library, as the controller clone did **[O]**. I recommend it as a ceiling or positive control, not a library member.
- **Speedrun relevance.** Survival.

### 7.12 CAP-10 `target_bait`: change the target after the ghost has committed

- **Purpose.** Use the decision lag (section 3.2) to send a ghost down a branch Pac-Man does not intend to use.
- **Source.** Pittman's "manipulate ghost targeting through player direction" **[P-brief]**; engine mechanism **[E]**.
- **Required information.** Ghost forward model with pixel-level timing of the turn decision.
- **Algorithm.** For a chasing ghost approaching a junction, predict the turn it will commit at the next tile centre given Pac-Man's current tile and heading; choose a move that keeps that target for the commit and then changes it (for example a reversal that changes Pinky's four-ahead target) after the commit.
- **Pseudocode.** Specification only; not given until E0.2 shows the effect exists.
- **Applicability.** A chasing ghost is within one tile of a decision point.
- **Cost.** High; model-dependent.
- **Failure cases.** Everything in CAP-1 plus pixel-level timing errors; a high chance of an accidental collision.
- **Single or multi-step.** Multi-step, a few steps.
- **Isolated evaluation.** Fraction of baits where the ghost took the committed branch; time Pac-Man gained.
- **Counterfactual.** Deaths in 240 steps.
- **PPO usefulness.** Unknown; the most speculative item.
- **Speedrun relevance.** Unknown. Research only.

## 8. Recommended reference capability library

Eight capabilities, three tiers. Not a controller: none of them chooses between survival, pellet collection and power-pellet use except through its own single quantity.

| Tier | Capabilities | Requirement | Why |
|---|---|---|---|
| **1: implementable on API v2** | CAP-2 `margin_escape`, CAP-6 `pellet_lure`, CAP-7 `window_sweep`, CAP-8 `route_planner`, CAP-4 `tunnel_run` | None beyond today's helpers | Directly address measured failures (late-level completion, survival with a ghost near, unused power pellets) |
| **2: needs the ghost forward model** | CAP-1 `timed_hold`, CAP-5 `ghost_herd` | Section 7.2, and the timer-feature arm for PPO | The strategic-waiting and grouping hypotheses from the research brief |
| **3: needs snapshots** | CAP-9 `lookahead_veto` | Harness change (approval) | Planning ceiling and positive control, not a library member |
| Reserve | CAP-3 `escape_redundancy`, CAP-10 `target_bait` | Evidence of increment over CAP-2 (CAP-3); E0.2 success (CAP-10) | Avoid variants of the same distance heuristic |

Availability rule for all: **technical applicability only** (section 7.0). Do not restrict availability by assumptions about when PPO should select a capability. Report availability rates and coverage next to every result, as the existing design requires **[O]**.

Strategic value spread across the families the brief lists: enemy manipulation (5, 10), timing and waiting (1), predictive navigation (2, 3, 4, 9), resource management (6, 7), efficient clearing (8). No two members are variants of one distance rule.

## 9. Assessments

### 9.1 Stateful and temporally extended skills

Question from the brief: can strategic waiting, ghost manipulation and long planned routes be represented adequately by repeated single-step selection?

- **In principle yes.** A skill is a pure function, so persistence cannot live inside it. It can live in the state: the clock, positions and headings already encode "how far into the wait we are". A policy that is near-deterministic in those states reselects the capability every step.
- **In practice, no, today.** PPO under `ent_coef` 0.05 reselects a skill 1.5 times in a row on average in training, and 5.9% of runs reach 20 **[O]**. If each step selects with probability `p`, the chance of `n` consecutive selections is `p^n`:

| `p` | n = 10 | n = 20 | n = 40 | n = 100 |
|---|---|---|---|---|
| 0.90 | 0.35 | 0.12 | 0.015 | 0.00003 |
| 0.95 | 0.60 | 0.36 | 0.13 | 0.006 |
| 0.99 | 0.90 | 0.82 | 0.67 | 0.37 |

Durations to compare against: a scatter phase is 105 steps, a chase phase 300, one frightened period on level 1 about 90, a tunnel run about 28 **[E]**. At a realistic `p` below 0.95, a 100-step wait is not sampled during training, so PPO never learns its value. That is a statement about exploration, not about representability.
- **What would change my mind.** The `HYBRID_PILOT` trigger stands **[O]**: introduce multi-step execution only if a result shows value appearing only with commitment. Section 12 (E5) defines a cheap test that needs no architecture change first: oracle selection with and without duration variants (1, 4, 16 steps, EASpace-style **[P]**).
- **Not assumed.** I do not recommend building options now.

### 9.2 Strategic waiting

Summarised in section 6. Conclusion: possible by oscillation, partly blocked by the mask, blind to PPO because the clock is not observed, penalised by the speedrun reward, and invisible to the current capability evaluator. All four need to be addressed in a controlled way before a null result for `timed_hold` can be interpreted.

### 9.3 Predictive simulation

Three levels, with different feasibility:

| Level | What it needs | Status |
|---|---|---|
| Conservative reachability (CAP-2, 4, 6) | arrival-time bounds | **S** in the skill language |
| Ghost forward model in the skill API (CAP-1, 3, 5, 10) | a verified rule mirror exposed as a helper | **N**; fidelity unmeasured |
| Full engine lookahead (CAP-9) | snapshot or restore | **N**; replay works but scales with game length |

Engine support for the third level, point by point: **deterministic** yes **[E, M]**; **independent simulation** yes through private library copies **[E]**; **restoration** yes only by replay **[M]**; **snapshot** not exposed. The state is one static struct whose pointer members, in the parts I read, refer to static read-only sound tables (`pacman.c` lines 386 and 415), so a struct copy within one process looks workable; I did not measure `sizeof(state)` and did not compile anything. If it works, a restored copy reproduces frightened-ghost randomness exactly because the generator state is part of the struct **[U]**.

**Does the skill language permit prediction?** Static comparisons yes. For path simulation: each simulated ghost-tile step needs about four candidate evaluations at a few interpreter steps each, so a 4-ghost, 12-tile prediction is on the order of a few thousand steps *per Pac-Man candidate* **[U, estimate]**. With 4 candidates that exceeds the 8,000-step mean requirement. Recursion is limited to 12 and nested functions are absent, which rules out a recursive search. **Recommendation:** measure first (E0.5) by writing reference implementations in scratch, and expose prediction as a helper that charges a fixed cost, rather than asking the LLM to re-implement targeting rules in every skill.

### 9.4 What the existing evaluator can and cannot measure

Facts: commit lengths 1, 5, 20 steps are 4, 20, 80 ticks; the branch horizon is 240 steps, 960 ticks (16 s) **[O]**. The primary reference is `speedrun_ppo`; requirements include a margin over a constant control, non-degeneracy, a bound on extra deaths, and replay integrity **[O]**.

| Property of an advanced capability | What the evaluator does | Effect |
|---|---|---|
| Benefit appears after more than 80 ticks (a hold that ends at a reversal, a grouping that pays off later) | The gating commits are short; longer commits are reported only at 20 in v1 and 1, 5, 20 in v2 | Value after the window is invisible to the gate, visible only in the 240-step outcome if the skill is handed back to the reference |
| Waiting costs pellets by construction | Pellet advantage is a reported (not gating) quantity in v2 | Not gating, but any strict-gate comparison would reject waiting |
| Value depends on context (positive near ghosts, negative far, per `CAPABILITY_SELECTION_DESIGN`) | Forced activation within the declared situation | Averages positive and negative strata |
| One-step metric is the one the capability declares (for example `danger_distance_gain`) | The metric id must exist for each capability | New families need new situation and metric ids, which is an addition, not a change to thresholds |
| Reference is a fixed policy (the controller or a frozen PPO) | Branches hand control to the reference after the commit | A capability that only helps a *learning* policy cannot be seen this way |

I recommend **not** changing the evaluator, per the constraint. Instead:

1. Report a **horizon profile** for each reference capability (outcome at 1, 5, 20, 60, 120, 240 steps), as already done at 1, 5, 20 in v2 **[O]**, extended by a read-only analysis script.
2. Use the **oracle-selection headroom study** (E2): at each branch point, the best-of-library outcome against the best primitive, which measures what a perfect selector could extract. This is the measurement that matches the research question, and it needs no PPO training.
3. Record each capability's **intent metric** next to the declared objective metric.

## 10. Transferability

What is general and what is Pac-Man specific, to keep the reusable infrastructure environment-independent as `docs/research/CAPABILITY_SELECTION_DESIGN.md` section 13 intends. Nothing here implements another game.

| Element | Generic (framework) | Pac-Man specific |
|---|---|---|
| Capability record, origin classes, provenance, qualification pathway | yes | no |
| Horizon profile, oracle-selection headroom, leave-one-out contribution | yes | no |
| Forward-model fidelity audit (predicted versus engine state at horizons) | yes | the rules being mirrored |
| Capability *families*: adversary prediction, timing windows, resource timing, route planning, bounded lookahead | yes, as abstractions | the implementations |
| Human reference implementations as seeds for LLM refinement | yes | the specific code |
| Tetris analogue **[U]** | one-step lookahead over placements with handcrafted features, tuned by cross-entropy (Thiery and Scherrer **[P-brief]**), maps to `lookahead_veto` and to LLM-written scoring functions | not implemented, by instruction |

The generic part should be written as "an adversary or environment dynamics model that is exposed as information" and "a state-defined progress variable", not as ghosts or reversals.

## 11. Human-informed and autonomous discovery

### 11.1 Five origin classes

| Class | Definition | Generator input | Controls |
|---|---|---|---|
| **H** human reference | written by a person from the research, no LLM | none | recorded source ids |
| **A** fully autonomous | LLM writes a skill from generic knowledge only | existing K0 to K2 bundles; **no** research text, no capability names | bundle hash proves no research text |
| **O** human objective, LLM implementation | person states the objective (name, situation, metric), LLM writes the code | objective definition only, no algorithm | objective text hash |
| **R** human reference refined by LLM | LLM receives a human capability and an evaluator report and proposes a modified version | the reference code and report | parent hash, edit operator, prompt hash |
| **C** combined | library with members of several classes, or compositions (priority list or gating over validated capabilities) | n/a | each member keeps its own origin |

### 11.2 Provenance (additive; proposal **[U]**)

Every capability record carries `origin_class` (H, A, O, R, C), `knowledge_sources` (a list of source ids from this document, for example `S-pittman-video`, `S-szita-2007`), `knowledge_bundle_hash`, `generator` (model and revision), `prompt_hash`, `parent_skill_hash` and `edit_operator` for R, `forward_model_version` if the helper was used, and the qualification record. This extends what the experimental library already stores (`origin`, `tier`, `qualification`) **[O]**. Source ids are attached to the **knowledge section** the generator saw, so "this capability was written while the Pittman material was in context" is recoverable even if the code looks unrelated.

### 11.3 Using the research without reducing discovery to reproduction

- **Firewall.** Arm A never sees research text. Arm O sees only objective statements, which name a measurable quantity and a situation (for example "keep a positive interception margin to every reachable tile") and no algorithm. Arm R sees code.
- **Novelty measure.** A behavioural fingerprint (the action chosen across a fixed set of states, per situation) compared against the human library by agreement rate. Report the share of A and O candidates that agree with a human capability above 90% on its situation, as a **rediscovery rate**. Also report candidates that are distinct and qualify. This keeps both questions: does the LLM rediscover human capabilities, and does it find different ones.
- **What the LLM writes.** Evidence from our own runs favours small units over whole skills: Qwen under-searches and copies; Llama writes diverse but unreliable code; API misuse caused most failures **[O]**. In order of expected effectiveness **[U]**:
  1. *Scoring function inside a human skeleton* (EoH and FunSearch style **[P]**). The skeleton enumerates legal moves and computes forward-model facts; the LLM writes `score(move_facts)`. Removes legality and `None` errors. The fact set is a human design choice and must stay generic (distances, times, counts).
  2. *Modify an existing strategy* (class R): change thresholds, add a term, replace a tie-break; evaluate each edit with the deterministic evaluator; EoH operators supply the structure.
  3. *Combine validated capabilities* (class C): propose a priority or gating rule over the library. This is close to what PPO does, so the comparison against PPO selection is informative.
  4. *Whole skills from scratch* (class A): keep it, because autonomous discovery is the research question and Schrum's discovered luring module is precedent that discovery can beat a human split **[P]**.
- **Traceability test.** A unit test over frozen records that every library member has all provenance fields and that no class-A record's bundle hash matches a research bundle. (Proposal; not written.)

## 12. Controlled experimental designs

None is run here. Each respects the constraints: no changes to thresholds or frozen protocols, no confirmatory seeds, no overwrite of artifacts. Names `H-*` avoid collision with the existing arms A, B, B1, C, C_info, C_decoy, D.

| ID | Question | Design | Measures | Decision rule | Cost |
|---|---|---|---|---|---|
| **E0.1** | Is a ghost forward model faithful? | Scratch script mirrors the section 3.2 rules; compare predicted and engine ghost tiles at 4, 8, 16, 32 steps over many games under the controller | Match rate by ghost, mode, horizon, after pellets and releases | Proceed with CAP-1, 3, 5 only if fidelity at 16 steps is high enough to be useful (threshold set before the run) | minutes |
| **E0.2** | Does the decision lag exist as an exploitable effect? | Forced action sequences against a ghost approaching a junction; record the branch it takes | Fraction of baits that succeed | If none: drop CAP-10 | minutes |
| **E0.3** | Are there safe hiding places in this engine? | Exhaustive search by deterministic replay: for each tile and entry heading, hold by oscillation and record the time until a dangerous ghost reaches it | Set of tiles safe for at least N ticks per clock phase | If none: CAP-1 relies on prediction, not fixed places | minutes to hours |
| **E0.4** | Is oscillation waiting survivable? | Controlled holds from branch points | Survival and Pinky/Inky target change | Informs CAP-1 | minutes |
| **E0.5** | Does predictive code fit the skill budget? | Reference implementations of CAP-2 and a 1-ghost path prediction run in the interpreter on real states | Interpreter steps per call; mean and 99th percentile | Decides helper versus in-skill prediction | minutes |
| **E0.6** | Is a native snapshot feasible? | **Approval-gated.** Additive export in `pacman_core.c` that copies the static state, plus a round-trip test | `sizeof(state)`, round-trip equality, steps per second | Enables CAP-9 and cheap oracle rollouts | hours |
| **E1** | What does each reference capability do in isolation? | Branch points from the existing development pools; the existing capability_v2 requirements as reported, not gating | Per-requirement results; availability and coverage; horizon profile at 1, 5, 20, 60, 120, 240 steps; intent metric | Descriptive | per capability about 200 s per pool, as for earlier candidates **[O]** |
| **E2** | How much could a *perfect selector* extract from each library? | At each branch point, replay every capability and every primitive for `H` steps, take the best; compare with the controller and with the speedrun PPO reference. Variants: leave-one-out, tiers 1 only, tiers 1 + 2, duration variants 1 and 16 (E5) | Oracle gain in deaths and pellets over 240 steps with a bootstrap interval; per-capability marginal contribution | A capability that never contributes to the oracle is not worth PPO training time. If the oracle gain is near zero, nothing is learnable by PPO either | hours, no training |
| **E3** | Can PPO exploit a human library? | Hybrid PPO arms on the existing matched protocol (1,000,000 steps, `ent_coef` 0.05, seeds 1 to 3): H-0 = arm A (exists); H-1 = tier 1 library; H-1T = tier 1 with `TimerFeatures`; H-1D = decoy actions with identical availability; H-1I = availability bits as features; H-2T = tier 1 + 2 with timers | Preregistered as in `CAPABILITY_SELECTION_DESIGN.md` section 9: decisions survived and pellets on the fresh stochastic suite, then completion, ticks to clear; selection frequency; leave-one-out for survivors | Reuse the existing rule (every run above every A run and a paired interval excluding zero in 2 of 3 seeds) | about 28 min per hybrid run **[O]**, so about 5 h for 3 seeds of two arms |
| **E4** | Human versus autonomous origin | Same objectives, five classes (H, A, O, R, C) with provenance; qualification yield, novelty, rediscovery rate, then E2 oracle gain per class and, only for survivors, E3 | Yield, novelty, oracle gain | Descriptive; no claim of superiority without E3 | LLM cost; follow the repository's approval rule for discovery runs |
| **E5** | Is multi-step execution needed? | E2 with duration variants {1, 4, 16} per capability (EASpace-style **[P]**), no architecture change | Oracle gain with and without variants | If the gain exists only with durations, open an options study; otherwise do not | part of E2 |
| **E6** | Does the evaluator misjudge advanced strategies? | Run the existing qualification on the reference library, record which requirements fail and at which horizon; compare with E2 | Agreement between "qualifies" and "oracle contribution" | Informs a *separate* future evaluator version; no change here | part of E1 |

Preregistration items for E3 that this document adds to the existing ones: the timer-feature arm must be present for any capability that depends on the clock; the baseline for a library is the matched arm A and the hand-written flee-only arm B1 **[O]**, not the controller clone.

Noise to plan with, from the existing document: within-run SD of decisions per game 117 to 193; run-to-run SD of the mean about 52 over three default runs; with 3 seeds a difference below about 120 to 150 decisions is not claimable **[O]**.

## 13. Prioritised implementation roadmap

Approval gates are marked. Nothing below is started.

| Order | Work | Why now | Gate |
|---|---|---|---|
| 0 | This document reviewed; choose which capabilities to prototype | Scope | You |
| 1 | E0.1, E0.2, E0.3, E0.4, E0.5 as scratch scripts outside the repository, read-only on the engine | Cheapest way to learn which capabilities are viable; kills CAP-10 early if the effect is absent | None (no repo change); avoid contention with the running training job |
| 2 | Prototype Tier 1 capabilities as experimental-tier records (not production) and run E1 and E2 | The headroom measurement decides whether PPO training is worth running | Approval to add files under the experimental library path |
| 3 | If E0.1 passes: ghost forward-model helper (API v3 draft, additive) and Tier 2 prototypes | Enables the waiting and grouping hypotheses | Approval: skill API change |
| 4 | E0.6 snapshot export and CAP-9 as a ceiling | Cheap oracle rollouts; positive control | Approval: harness change |
| 5 | E3 on the matched protocol with timers; then leave-one-out | The actual research question | Approval: PPO runs (not confirmatory) |
| 6 | E4 origin comparison using the provenance record | Human versus autonomous distinction | Approval: LLM discovery runs |
| 7 | Transferability write-up once two families have been separated from Pac-Man code | Reusable infrastructure | None |

Interactions with ongoing work: stage 1 uses a single core for minutes. A training job (PID 28340, running since 2026-12-08 07:37) was present and I did not interact with it. The build state of the shared game-core library was noted in `docs/research/CAPABILITY_SELECTION_DESIGN.md` section 12; I used the existing library as built and rebuilt nothing.

## 14. Sources

Read in this investigation (paraphrased; no passages reproduced at length):

- Szita and Lorincz, JAIR 2007: [abstract and PDF mirror](https://www.aiconferences.org/Papers/JAIR/Vol30/JAIR-3017.pdf), [DOI](https://doi.org/10.1613/JAIR.2368), and [arXiv version](https://arxiv.org/abs/cs/0610170).
- Schrum and Miikkulainen, demonstration page: [Imprison Ms. Pac-Man](https://nn.cs.utexas.edu/demos/pacman/imprison.html); [paper](https://nn.cs.utexas.edu/downloads/papers/schrum.tciaig16.pdf) (not read in full).
- EASpace: [arXiv abstract](https://arxiv.org/abs/2212.03540).

Taken from the task brief, not re-read: [Pac-Man Dossier](https://pacman.holenet.info/), [alternate](https://phil.rodgers.ai/pacmandossier/), [Pittman video](https://www.youtube.com/watch?v=LL0LefxiTv0) (page fetch returned nothing; **not inspected**), [Pepels et al.](https://doi.org/10.1109/TCIAIG.2013.2291577) and [group page](https://project.dke.maastrichtuniversity.nl/games/games_pacman.htm), [HRA paper](https://arxiv.org/abs/1706.04208) and [Microsoft blog](https://www.microsoft.com/en-us/research/blog/hybrid-reward-architecture-achieving-super-human-ms-pac-man-performance/), [Options paper](https://www.ece.uvic.ca/~bctill/papers/learning/Sutton_etal_1999.pdf), [Thiery and Scherrer](https://doi.org/10.3233/ICG-2009-32104).

Read in the earlier literature review of this repository (`docs/research/ARCHITECTURE_REVIEW.md`): [Voyager](https://voyager.minedojo.org/), [Voyager paper](https://arxiv.org/abs/2305.16291), [EoH paper](https://proceedings.mlr.press/v235/liu24bs.html), [EoH code](https://github.com/FeiLiu36/EoH), and [When Do Skills Help RL?](https://proceedings.mlr.press/v235/li24be.html).

Repository evidence used: `pacman.c/pacman.c`, `pacman_gym/pacman_core.c`, `pacman_gym/pacman_headless.h`, `pacman_gym/env.py`, `skillforge/masking.py`, `skillforge/features.py`, `skillforge/envs.py`, `skillforge/skills/hybrid.py`, `configs/default.toml`, `knowledge/pacman/{mechanics,objective,roles}.md`, `docs/{SKILL_API,ARCHITECTURE_REVIEW,CAPABILITY_SELECTION_DESIGN,CAPABILITY_V1,CAPABILITY_V2,HYBRID_POSITIVE_CONTROL_RESULTS}.md`, `runs/diagnostics/trajectories.json`.

Content from web sources was rephrased for compliance with licensing restrictions.

## 15. Limits of this investigation

- The video and the Dossier text were not read by me; engine behaviour was checked directly instead. Claims about arcade behaviour are the brief's or recalled.
- Predictions about interpreter cost, capability benefit and PPO usefulness are **[U]**.
- The existing-findings numbers are copied from repository documents and artifacts and were not recomputed.
- `docs/CAPABILITY_V1.md` and `docs/CAPABILITY_V2.md` were read in part (their opening sections); I did not review their results sections or the code in depth.
- The two probe scripts ran against the shared native library while a training job was running, so throughput figures are lower bounds for an idle machine.
