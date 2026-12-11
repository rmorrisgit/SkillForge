# Predictive capability development: native snapshots, simulation-based advice, and the next autonomous-discovery architecture

> **Integration note (skill-discovery merged with origin/main).** This report was written against an earlier, separate native snapshot
> format. The integrated tree has ONE native snapshot implementation, the committed one described in
> [PREDICTIVE_CAPABILITY_DEVELOPMENT.md](../PREDICTIVE_CAPABILITY_DEVELOPMENT.md): `pm_save` / `pm_restore` / `pm_state_hash`, used through
> `PacmanEnv.save_state()` / `restore_state()` / `state_hash()` (a `pacman_gym.Snapshot` object instead of bytes). Everything built on top was
> ported to it: `skillforge/snapshots.py`, `skillforge/forward.py`, `skillforge/adapters/pacman_forward.py`, the diagnostics and the tests
> (`tests/test_snapshot_layers.py`, formerly `tests/test_snapshots.py`). `pm_step_many` (`PacmanEnv.step_many`) was carried over unchanged.
> Not carried over: the versioned, checksummed format with semantic range checks (`pm_snapshot_check`, error codes) and the field-by-field
> `pm_state_digest`; the committed snapshots are in-memory objects that are never read from files, and `restore_state` refuses a wrong size.
> Section 4's function table, sizes and the timings in this report were measured with the earlier format and are kept as measured.

Status: **infrastructure implemented and tested; experiments are development-pool diagnostics only.** Nothing was trained, no LLM discovery ran, nothing was registered, committed or pushed. The frozen protocols, acceptance thresholds, capability_v1 and capability_v2 results (including the void verdict of v2), the confirmatory seeds, the gameplay mechanics, the reward definitions, the production skill API and the shared native library are unchanged. No capability_v3 was written and the completed B1 seed-1 experiment was not repeated.

Evidence tags, never mixed: **[P]** published (as characterised in `docs/research/ADVANCED_GAMEPLAY_RESEARCH.md` and `docs/research/ARCHITECTURE_REVIEW.md`; papers were not re-read for this report), **[E]** verified engine behaviour (source or test), **[M]** measured in this repository (file named), **[H]** untested hypothesis or proposal.

Where the work lives: originally uncommitted work on the `skill-discovery` branch; now part of the integrated tree (see the integration note above). It was developed with private native builds; the integrated tree builds one native core with `python pacman_gym/build.py`, never replacing a shared library.

## 1. Consolidated summary of the two earlier investigations

### 1.1 Capability selection (capability_v1, capability_v2, hybrid positive controls)

| Finding | Source |
|---|---|
| The strict acceptance asks whether a skill beats a reference when forced to act for 20 steps wherever it applies. Hybrid PPO instead asks when a skill is worth selecting. The two questions differ. | **[M]** `docs/research/CAPABILITY_SELECTION_DESIGN.md` |
| capability_v1 (frozen hash `618719b4e8e16861`): the three LLM flee candidates `0_s16`, `0_s7`, `0_s4` passed every single-step requirement and the downside bound, and failed only persistence (net benefit versus random-legal below 0.10 at commit 1). The hand-written flee positive control failed the same gate on one pool. | **[M]** `docs/CAPABILITY_V1.md` section 10, `runs/diagnostics/capability_v1.json` |
| v1's two "independent" pools shared one single-step scenario set (seed 505): its replication covered only the counterfactual part. | **[M]** `docs/CAPABILITY_V1.md` section 11 |
| capability_v2 (hash `cf106521b536308e`, designed after seeing v1): persistence became diagnostic, a margin over a constant control became a gate, fresh pools 9061 and 9071 passed an independence audit. **The verdict is void under its own frozen rule**: the positive control missed the new margin gate by 0.003 on one pool. Nothing was registered. This result is preserved as recorded. | **[M]** `docs/CAPABILITY_V2.md` section 9, `runs/diagnostics/capability_v2.json` |
| The keep-going decoy is not strategically neutral: it beats a random legal action by 0.34 to 0.60 in the states each gate selects. | **[M]** `docs/CAPABILITY_V2.md` section 9 |
| B1 seed 1 (hand-written flee-within-3 specialist, 5+1 actions, 1M steps): selected in **0.23%** of training decisions (available 5.3% of the time, chosen in 4.4% of those); mean run length 1.08 steps, longest 5. Fresh evaluation (`runs/fresh_eval/capv1_B1`): 1 of 100 deterministic games completed against 5 of 100 for the matched standard run (difference -0.04, exact McNemar p = 0.22) and 0 of 100 against 4 of 100 stochastic. The scripted controller completes 98 of 100. One seed, so no conclusion about B1 in general. | **[M]** `runs/capv1_B1_s1/hybrid_telemetry.json`, `runs/fresh_eval/capv1_B1` |
| The controller-clone positive control showed hybrid PPO can use extra capabilities, but the clone dominated the gain; the flee skill was selected about 0.9%. | **[M]** `docs/research/HYBRID_POSITIVE_CONTROL_RESULTS.md` |
| MaskablePPO does not feed the mask to the network. The confounds are gating (the skill's own `None` conditions) and action-space size, not an information leak. | `docs/CAPABILITY_V1.md` section 5 |

### 1.2 Advanced gameplay research and feasibility

| Finding | Source |
|---|---|
| The engine is not the arcade game: no Cruise Elroy, no level-dependent speeds, no overflow quirk, no clock pause in frightened mode. Ghost rules are deterministic and fully reproducible. | **[E]** `docs/research/ADVANCED_GAMEPLAY_RESEARCH.md` section 3 |
| Ghost forward model: tile-exact 0.994 to 0.991 at 2 to 32 steps when Pac-Man's path is known; 0.878 at 32 steps when Pac-Man is assumed to keep heading. Accuracy is limited by Pac-Man's own future, not by the ghost model. | **[M]** `docs/research/ADVANCED_CAPABILITY_FEASIBILITY.md` P1 |
| Decision-lag baiting has almost no leverage (a committed turn changes in about 11% of cases even 4 steps early). No safe hiding place exists (all 300 reachable tiles were caught within 100 s). Deliberate waiting gave no tactical gain (forecast-gated holds left Pac-Man worse placed). | **[M]** same document, P2 to P4 |
| The five hand-written prototypes were no better than chance at picking an oracle-optimal primitive; only a lookahead that simulates the policy that actually follows beat the policy. | **[M]** same document, P6 and P7 |
| A native snapshot prototype (scratch executable) restored exactly in 19 of 19 trials at 3.3 microseconds. | **[M]** `runs/diagnostics/advanced_feasibility/snap.out` |
| Projected 1M-step cost of Python-level advanced capabilities: about 2.5 h for two, about 5 h for five. | **[M]** same document, section 3 |

### 1.3 Existing autonomous discovery (unchanged, reused)

Small local models (Qwen2.5-Coder 7B, Llama 3.1 8B) produce executable but elementary behaviours; Qwen under-searches (copies its own code), Llama is diverse but unreliable; independent sampling raised diversity; parameter optimisation repaired reliability and applicability, not capability (7 of 13 candidates changed, none improved `objective_effect`). **[M]** `docs/research/ARCHITECTURE_REVIEW.md`, `docs/SEARCH.md`, `runs/diagnostics/parameter_ablation.json`. No candidate has qualified under any experimental protocol, so the experimental library is empty.

## 2. Research direction, reassessed

What the evidence now supports, and what it does not:

1. **One-step capabilities cannot enlarge the set of possible moves.** A capability that recommends a primitive can only help by being a better chooser than PPO in some states, or by changing how PPO learns (exploration, credit assignment). **[E]** by construction; first noted in `docs/research/ADVANCED_CAPABILITY_FEASIBILITY.md` section 4.
2. **PPO's own primitive choice is hard to beat.** Over 900 decision states from three independent pools, the PPO action is oracle-optimal in 65.4% of decisive states, a random action in 56.8%. No hand-written capability, and no simulation-based adviser that plans without knowing the actual future, was reliably better than PPO's own choice at a 240-step horizon (section 9); several were reliably worse. **[M]**
3. **The oracle headroom is real but is hindsight.** An adviser that knows the actual future cuts life loss within 240 steps from 0.729 to 0.614. Choosing with one future and scoring under another gives about zero (section 9.3). Most of the headroom sits in states with no ghost nearby, where the first action changes where Pac-Man will be when ghosts arrive much later. **[M]**
4. **Reactive "flee when a ghost is near" skills address a minority of the headroom.** Only 67 of 900 decision states had a threat within 3 maze steps, and the oracle's benefit there (+0.060) is the smallest of the four distance groups. **[M]**
5. **Qualification protocols kept failing for a structural reason.** They try to certify a strategic benefit on a metric whose per-skill effect (about 0.01 to 0.02) is smaller than its sampling error (about 0.015 per 300 states) and depends on an assumed future. Adding more protocol cannot fix that. This report therefore adds no gate and no capability_v3.
6. **The learning question is untested.** Every measurement here is about the quality of the recommended action at deployment. Whether a capability helps PPO *learn* (more informative exploration, easier credit assignment) is not measured by any experiment so far, and B1's one seed is the only data point (0.23% selection). **[H]**

Consequences, taken as the direction for this phase:

- Stop building qualification machinery around elementary behaviours. Rank candidates with diagnostics; do not gate on them.
- Put compute where the evidence points: capabilities with *foresight* (simulation) rather than heuristics; and a first experiment that asks whether *any* adviser with partial foresight improves PPO's learning (section 15).
- Keep autonomous LLM discovery as the central contribution, but change what the LLM is asked to write (section 12): a small scoring function over simulated outcomes is a much smaller target than a whole controller.

## 3. Capability origins and traceability

Five origins stay separate everywhere (libraries, manifests, reports):

| Origin class | Meaning | Where it exists now |
|---|---|---|
| `autonomous_llm` | The LLM chose the objective and wrote the implementation | `runs/exp_*` candidates, production library path (none registered) |
| `human_reference` | Hand-written by a person; never presented as a discovery | `diagnostics/reference_capabilities.py` (this work), `diagnostics/hybrid_pilot.py` diagnostic skills |
| `human_objective_llm_code` | A human wrote the objective, the LLM wrote the code | not yet produced |
| `human_refined_llm` | A human-designed capability refined by an LLM (parent hash recorded) | not yet produced |
| `composed` | Recombination or decomposition of validated capabilities (parent hashes recorded) | not yet produced |

Implemented in this work: every reference capability carries `origin_class = "human_reference"`, a non-production status string and its design source (`PROVENANCE` in `diagnostics/reference_capabilities.py`; tested). The experimental library's `llm_experimental` origin and tier separation (docs/CAPABILITY_V1.md section 3) are unchanged. [H] The remaining three classes need only a record field (`origin_class`, `parents`, `source_ids`) written at registration; no schema change was made now because no such capability exists yet.

## 4. Native snapshots

### 4.1 What was built

All additions are new functions at the end of `pacman_gym/pacman_core.c` (210 lines added, 0 changed or removed; the diff touches no gameplay code). The observation layout `pm_obs_t`, rewards, `pm_reset` and `pm_step` are unchanged. The WASM wrapper exports an explicit list and still exports exactly its original five functions.

| Function | Purpose |
|---|---|
| `pm_snapshot_size`, `pm_snapshot_version` | size (2,412 bytes) and format version (1) |
| `pm_snapshot_save(buf, cap)` | writes a snapshot; returns the byte count or a negative error code; does not change the game |
| `pm_snapshot_check(buf, len)` | validates without touching the game |
| `pm_snapshot_restore(buf, len)` | validates everything first, then restores; on any error the game is left exactly as it was |
| `pm_state_digest()` | 32-bit digest hashed field by field (never over padding), for equality tests |
| `pm_step_many(actions, n, frame_skip, obs, over)` | plays up to `n` actions in one call; an action of -1 means "the pathfinding controller's action at that moment", decided natively |

**What a snapshot holds [E].** Everything gameplay reads: the game state (positions, directions, ghost modes and targets, all trigger ticks, frightened and scatter/chase timers, ghost-house counters, pellets, score, lives, level, fruit, freeze flags), **the RNG state** (`game.xorshift`), the input flags, the tile RAM (dots and pills are read from it), colour RAM, sprites and fade timers, the global tick, and the origin of the `ticks` counter (`pm_reset_tick`). It does not hold `state.audio`, which contains pointers and function pointers into the library image: copying it into another library instance would leave dangling references, and gameplay never reads it (checked: all `state.audio` uses are inside the sound code; sprite and colour RAM reads are only in the draw code, which the headless core does not run). The remaining ~175 KB of the 178,024-byte state struct are vertex buffers, pixel scratch and the palette. All other file-scope data in the engine is `const`; the only mutable globals are `state` and `pm_reset_tick`.

**Format and safety.** Header (magic, format version, total size, a layout id, body size, checksum) plus body, all copied with `memcpy`, so an unaligned caller buffer is fine. The layout id hashes structure sizes and offsets, pointer width, byte order and board dimensions: a snapshot written by a build with a different layout is rejected (the WASM core's snapshot, which has 4-byte pointers, is refused by the native core). The payload is checksummed (word-wise FNV, 1.2 microseconds for 2.4 KB) and range-checked (enum values, directions, positions, lives, counters) so a corrupted or hand-built payload cannot index outside the engine's tables. Error codes: -1 null buffer, -2 wrong size, -3 bad magic, -4 format version, -5 layout, -6 checksum, -7 state out of range. **Snapshots are internal, version-dependent artifacts**: valid for the build that wrote them (and any copy of the same source and compiler settings), not a portable save format, and not guaranteed across engine changes.

**Independence.** `pacman.c` keeps its state in one static struct, so each `PacmanEnv` already loads its own copy of the library; a snapshot can be restored into the same instance, or into any other instance of the same build, any number of times.

### 4.2 Python bindings

`PacmanEnv.snapshot()`, `.restore(blob)` (returns observation and info like `reset()`; resets the reward baseline to the restored score), `.check_snapshot`, `.state_digest`, `.step_many`, `.snapshots_supported`, `.snapshot_size`, and `SnapshotError` (carries the native code). The functions are bound optionally: a library built before snapshots existed still loads and trains exactly as before, and `env.snapshot()` then says to rebuild. When snapshots are not used, nothing in training or evaluation changes (tested: 900-step trajectories of the snapshot build and the shared library are identical in observations, rewards, infos, timers and controller actions).

### 4.3 Native restoration is not wrapped-environment restoration

`PacmanEnv.restore` restores the game. The training environment is a stack of wrappers with their own state, and a native-only restore under that stack is wrong: **[M]** (`tests/test_snapshots.py`) after restoring the native state without the wrappers, the first step's `reward_terms` differ from the continuous run, because `RewardObjective.last` still remembers the counters of whatever was played before. `skillforge/snapshots.py` captures and restores the state each wrapper carries:

| Wrapper | State | Handling |
|---|---|---|
| `RewardObjective` | `last` (previous score, dots, level, lives) | captured and restored |
| `TimeLimit` | elapsed steps | captured and restored (a restored branch is truncated at the same step; tested) |
| `NoopStart` | `noops` (reported in `info`) | captured and restored |
| `Monitor` | the running episode's reward list | captured and restored |
| `FeaturesV2`, `TimerFeatures`, `SkillAvailabilityFeatures`, `HybridActions`, `ActionMasker` | cached observation, bits or skill resolution | recomputed from the restored game (`HybridActions` masks tested equal after restore) |
| any other wrapper | unknown | **raises `UnsupportedWrapper`**; a new stateful wrapper cannot silently make a restore wrong |

Not restored, by design: `HybridActions` selection telemetry (a counterfactual branch must not pollute training telemetry), `Monitor`'s history of completed episodes, and any policy-internal state (PPO has none between steps; a recurrent policy would need its own).

### 4.4 Verification (`tests/test_snapshots.py`, 26 tests; now `tests/test_snapshot_layers.py`)

| Requirement | How it is tested |
|---|---|
| exact restoration; restore-and-replay equivalence | one 1,131-step game with a snapshot and a digest before every step; restoring snapshot k into a second library instance and replaying the recorded actions reproduces observations, rewards, infos and digests exactly, at k = 0, 1, 37, 400, 700 |
| replay-from-reset equals snapshot | replaying the prefix from reset gives byte-identical snapshot bytes and the same digest |
| repeated and divergent branching | six different 80-step branches from one snapshot, each played twice from restore (exact); branches diverge from each other; the base snapshot stays intact |
| independence of instances | a branch in one instance leaves the other's digest unchanged; the same snapshot restored into two instances gives identical games and identical bytes |
| ghost mode transitions, frightened mode, life loss, level transition, game over | the recorded game contains each event; for each, a snapshot 12 steps earlier is restored and replayed across it (scatter to chase, frightened start and end including the whole 77-step frightened period, life lost, level up, game over) |
| RNG | the RNG word is read from the snapshot (it is 0x12345678 at reset and changes during play, which also validates the documented field offset); after replaying through frightened mode the RNG word equals the recorded one |
| invalid snapshots | empty, truncated, extended, bad magic, wrong version, wrong layout id, corrupted byte, a hand-edited payload with a recomputed checksum (caught by the range check), buffer too small, null: each is rejected with the documented code and the game state and its snapshot are unchanged |
| wrapped environments | training-stack restore reproduces observations, rewards and infos; native-only restore does not; time-limit counter; unknown wrappers refused; hybrid masks recomputed |
| unchanged when unused | 900-step trajectory of the snapshot library equals the shared library's; the old library still loads and reports missing support |
| existing native checks | `pacman_gym/check.py` (Gymnasium `check_env`, random and controller episodes) passes on the snapshot build |
| WASM | the web core still builds with exactly its original five exports. Run under Node/WASI: the snapshot round trip is exact inside WASM, its state digest equals the native digest after 60 and after 210 identical steps (cross-platform parity of the whole gameplay state), and the native core rejects the WASM snapshot with the layout error |

Full existing suite with the new tests: **480 tests, OK** (419 before this phase).

### 4.5 Evaluator equivalence (`diagnostics/snapshot_equivalence.py`, `runs/diagnostics/snapshot_equivalence_9061.json`)

`ReferenceRunner` (the PPO-relative evaluator's branch runner) gained two opt-ins that default off: `collect_points(..., capture_snapshots=True)` stores a wrapped snapshot with each branch point, and `use_snapshot_restore()` makes `replay()` restore instead of replaying the prefix. The replay path stays the default and the fallback, and it still verifies the restored observation against the stored one. Protocol configuration and hashes are untouched, because the choice is a property of the runner object, not of the config.

On 80 branch points of development pool 9061, with the reference alone, random-legal, controller and a flee skill at commits 1, 5 and 20 (**800 branches**): **0 mismatches**; every outcome dictionary (including per-checkpoint scores, pellets, deaths, ghosts eaten, minimum danger) is identical.

| | replay | snapshot |
|---|---|---|
| reaching a branch point (mean prefix 257 steps, max 586) | 13.6 ms | 0.062 ms (**220x faster**) |
| the whole evaluation (800 branches) | 73.3 s | 59.8 s (**1.22x faster**) |

The restore speedup is not the evaluation speedup. Each branch still plays 240 steps of PPO inference (about 75 ms), which dominates. Full pools have longer prefixes than this 80-point sample: measured on pools 9081 and 9101, the 1,500 branch points have a mean prefix of 467 and 513 steps (median 413 and 448, 90th percentile 922 and 1,015), so replay restore costs about 24 to 26 ms per branch (47 to 52 ms at the 90th percentile) against 0.06 ms. For the PPO-relative evaluator's 240-step branches that is still a minority of the per-branch cost.

**Recommendation on integration [H]:** the equivalence on 800 real branches justifies offering snapshot restore as an opt-in for exploratory diagnostics, where it removes a cost that grows with game length. It does not justify changing a frozen protocol: results are identical, but the frozen protocols are defined by their procedure, and a new procedure should carry a new protocol identity rather than silently replace the old one.

## 5. Benchmarks (`diagnostics/snapshot_bench.py`, `runs/diagnostics/snapshot_bench.json`)

One process, one thread, medians of repeated timings, run on a shared machine (so absolute numbers are upper bounds). The native library is the private snapshot build. **[M]**

### 5.1 Snapshot and restore

| Operation | Cost |
|---|---|
| snapshot size | 2,412 bytes (the full state struct is 178,024) |
| native save / restore / check, including checksum validation | 1.24 / 1.23 / 1.18 microseconds |
| `env.snapshot()` / `env.restore()` including the observation | 1.9 / 5.3 microseconds |
| wrapped capture / wrapped restore (training stack) | 4.0 / 51.8 microseconds (the restore recomputes features and masks) |
| memory for the snapshots of a 1,500-point pool | 3.6 MB |
| ctypes call floor | 0.11 microseconds |

(The first version of the checksum was byte-wise and made restore 2.5 microseconds; a word-wise checksum halved it. The format version is still 1 because no snapshot had been stored.)

### 5.2 Simulation throughput by layer

| Layer | steps per second | per step |
|---|---|---|
| engine, fixed actions, one native call (`step_many`) | 2,045,000 | 0.49 microseconds |
| engine, controller actions, one native call | 1,538,000 | 0.65 microseconds |
| ctypes loop over `pm_step` | 977,000 (controller 807,000) | 1.02 (1.24) microseconds |
| `PacmanEnv.step` (numpy observations) | 220,000 | 4.5 microseconds |
| the training wrapper stack | 20,100 | 49.7 microseconds |

Binding overhead per step: ctypes +0.53 microseconds, numpy observation conversion +3.5, wrapper stack +45. The engine is about 100 times faster than the stack training steps through; the native controller costs under 0.2 microseconds more than a fixed action. (The earlier scratch probe in `runs/diagnostics/advanced_feasibility/snap.out` reported 51 microseconds per step with the controller; this -O2 library does not reproduce that, and the probe's build flags were not recorded, so I do not know the cause.) (An earlier run of this benchmark reported 10 million steps per second because the timed snapshot was from the end of a game, where every step returns immediately; it was corrected before use, and the measurement now asserts that its game is alive.)

### 5.3 Reaching a branch point: replay versus snapshot

| Prefix length (steps) | replay through the training stack | replay through `PacmanEnv` | replay in one native call | wrapped snapshot restore |
|---|---|---|---|---|
| 100 | 5.2 ms | 0.52 ms | 0.055 ms | 0.055 ms |
| 300 | 15.1 | 1.32 | 0.14 | 0.055 |
| 1,000 | 51.1 | 4.5 | 0.50 | 0.055 |
| 2,000 | 104.9 | 10.4 | 1.07 | 0.055 |

Replay grows with the game length; restore does not. Replaying through the native one-call path is fast but skips the wrappers, so it is not a substitute for a wrapped restore.

### 5.4 A complete branch evaluation (state at prefix 500; K first actions, H decisions each)

Times in milliseconds for the whole K-candidate evaluation. "Replay" and "snapshot" step the full training wrapper stack (what the evaluator does). "Forward" is the private native model with fact extraction (what a predictive capability would use). Selected rows; the JSON has K = 1, 3, 5 and H = 10 to 160.

| Continuation | K | H | replay | snapshot | forward | snapshot vs replay | forward vs replay |
|---|---|---|---|---|---|---|---|
| keep heading | 5 | 20 | 133 | 5.4 | 0.77 | 25x | 173x |
| keep heading | 5 | 160 | 169 | 41.0 | 3.9 | 4.1x | 43x |
| controller | 5 | 20 | 133 | 5.4 | 0.62 | 25x | 214x |
| controller | 5 | 40 | 138 | 10.6 | 1.10 | 13x | 126x |
| controller | 5 | 160 | 173 | 42.9 | 3.0 | 4.0x | 57x |
| frozen PPO | 5 | 10 | 337 | 50.1 | 31.8 | 6.7x | 10.6x |
| frozen PPO | 5 | 20 | 291 | 64.0 | 67.1 | 4.5x | 4.3x |
| frozen PPO | 5 | 40 | 316 | 158 | 131 | 2.0x | 2.4x |
| frozen PPO | 5 | 160 | 705 | 547 | 438 | 1.3x | 1.6x |

PPO inference costs 0.55 ms per decision, which is why the PPO rows barely improve: **the restoration speedup (up to 220x) turns into an evaluation speedup of 1.3x to 7x when the continuation is a neural policy, and into 4x to 200x only when the continuation is cheap.** Cost scales linearly in K and in H once restore is negligible (heading, K = 5: 0.35, 0.55, 1.0, 2.2, 3.9 ms for H = 10, 20, 40, 80, 160).

### 5.5 What a predictive capability would add to a training run

Assumptions: 8 environments in one process (`DummyVecEnv`), so capability cost is serial and 1M decisions cost 1M evaluations; the hybrid wrapper evaluates every capability at every decision to build the mask; measured baselines on this machine: standard run 485 s (8 min), B1 (one cheap skill) 1,110 s (18.5 min, of which 352 s evaluation).

| Configuration | per decision | added to a 1M-step run |
|---|---|---|
| native lookahead, K = 5, H = 20 to 40, heading or controller continuation, every decision | 0.6 to 1.1 ms (up to about 1.9 ms with the hybrid overhead factor of 1.76 measured for the skill path) | **about 10 to 35 minutes** |
| the same, evaluated only when selected (selection rate 0.23% as in B1; 5%; 20%) | 0.002 ms; 0.04 to 0.07 ms; 0.15 to 0.27 ms | a few seconds; about 1 minute; about 3 to 4 minutes |
| three human-reference capabilities in the skill language (`pellet_lure`, `route_planner`, `margin_escape`) | 7.5 ms measured (13 ms with the overhead factor) | **about 2.1 to 3.6 hours** |
| all five Tier-1 reference capabilities | 9.1 ms (16 ms with the factor) | about 2.5 to 4.5 hours |
| lookahead with a frozen-PPO continuation, K = 5, H = 20 | 64 to 67 ms | **about 18 hours** (not affordable). If the K branches share one batched policy call, as the lockstep engine of the headroom study does, an estimate (not measured end to end) is about 5 hours, still too much to run every decision; evaluated lazily at a 5% selection rate it would add about 15 to 20 minutes |

The cheap native lookahead is **4 to 8 times cheaper than interpreting one heuristic** (`route_planner` costs 4.0 ms per call) while simulating the exact dynamics. Any continuation that needs the network is not affordable at every decision.

### 5.6 Where the Python-level capability time goes (`diagnostics/capability_cost_profile.py`, `runs/diagnostics/capability_cost_profile.json`, 150 live states)

| Capability | mean ms (p99) | interpreter steps mean (p99) | share of time in shared helper functions |
|---|---|---|---|
| `margin_escape` | 2.76 (7.6) | 6,077 (18,159) | 8% |
| `pellet_lure` | 0.67 (1.8) | 2,703 (5,222) | 60% |
| `window_sweep` | 1.05 (6.7) | 2,478 (12,835) | 8% |
| `route_planner` | 4.02 (11.0) | **8,436** (15,785) | 12% |
| `tunnel_run` | 0.62 (2.1) | 3,164 (6,143) | 64% |
| flee-within-3 (diagnostic) | 0.15 (0.5) | 278 (457) | 42% |

Across the six, 4,324 of 28,461 helper calls (15.2%) repeat a call with identical arguments made earlier on the same state, and those repeats are 17% of helper time, which is **about 3% of total time**. A shared per-state cache would therefore save little: for the heavy capabilities most of the time is the interpreter running the capability's own loops (strategy-specific), not shared neutral geometry. `route_planner`'s mean (8,436 steps) is above the 8,000 mean bound of `bounded_cost`, and `margin_escape`'s p99 is within 2,000 steps of the 20,000 per-call limit, so both need trimming before any evaluation, as the feasibility report said.

## 6. Predictive capability architecture

### 6.1 Decomposition

```
current state -> enumerate legal first actions -> simulate bounded futures in a PRIVATE simulator
   -> extract factual outcomes -> capability-written scoring function -> recommended primitive action
PPO learns whether and when to select the recommendation.
```

| Infrastructure (`skillforge/forward.py`, environment independent; `skillforge/adapters/pacman_forward.py`) | Capability (a scoring function, `diagnostics/reference_capabilities.py`) |
|---|---|
| enumerate the legal first actions (what the mask allows) | decide which outcomes are desirable |
| restore an unchanged start state into a private simulator from a snapshot of the live game | balance competing objectives |
| simulate bounded trajectories under an explicit continuation policy | compare candidates, recommend an action |
| enforce a budget (`Budget(horizon, max_steps)`: refused up front, never silently exceeded) | optionally say when it applies |
| return reproducible factual outcomes; reject invalid actions; never step the live environment | |

`ForwardModel` (abstract: `load`, `save`, `candidates`, `step`, `outcome`, `observe`) is the only thing an environment provides. `lookahead` simulates every candidate; `choose` takes the best score with a deterministic tie-break (earliest candidate); `tree_search` is a bounded beam search over the first decisions with budgeted truncation; `PredictiveCapability(name, score, continuation, budget, applies, origin)` bundles them. Continuations: `Heading`, `Controller`, `Sequence` (a fixed short action sequence, then another continuation), `External` (any policy, for example a frozen PPO), and for Pac-Man `SkillContinuation` (an existing skill where it applies). The module contains no game words (a test enforces it), and the generic tests run on a toy one-dimensional environment, which is the transferability claim in code.

### 6.2 Facts are neutral and measured, not judged

For Pac-Man (`pacman_forward.py` docstring): steps and ticks; lives lost (a branch ends at the first life lost, as in the evaluator); pellets and power pellets eaten; ghosts eaten; score; level cleared; pellets and power pellets remaining; minimum and final maze distance to the nearest threatening ghost; threats within 6 steps; distance to the nearest pellet and power pellet; frightened time left; the number of moves at the end that increase the distance from the threat. Distances are exact maze distances from a distance matrix computed once per layout. No fact says "good" or "bad", and nothing in the infrastructure encodes a gameplay solution. Tests check the facts against a plain replay of the same branch (pellets, lives, score, step count) and that lookahead leaves the live game's digest unchanged.

### 6.3 A scoring function is a small enough target for the existing language [M]

`CompiledSkill.run` demands an action 0 to 4 or `None` and reads attributes only from the interpreter's own `Rec` records, so a scoring function cannot go through it unchanged. The underlying interpreter (`compile_program`, `run_program`) is value-agnostic. `diagnostics/score_runtime.py` (experimental, **not** part of the production API) runs a restricted-language `def skill(f): ...` over a facts record with the **same validator, builtins, step budget and purity**. Tested: imports are rejected; a misspelled or missing fact is an error, not a silent zero; `None` and non-finite results are errors; a long loop is stopped by the step budget; the six restricted-language scores equal their Python versions on 1,200 random fact sets; a score runs in 33 to 43 interpreter steps (15 to 19 microseconds per call). Adopting a scoring-function mode in production would be an explicit API decision (listed in section 16), not something done here.

Size of the target an LLM must produce: the skill API document is 13,881 characters (about 3,650 tokens at 3.8 characters per token); the list of outcome facts is 1,935 characters (about 510 tokens). The six scoring functions are 106 to 249 characters; the reference skills they replace are 737 to 1,618. That is a 7x smaller prompt and a 4x to 10x smaller output.

### 6.4 Proposed integration with hybrid PPO [H]

Not implemented. A `PredictiveCapability` needs more than the raw observation a skill gets: it needs the live game's snapshot. A new environment wrapper (beside `HybridActions`, not a change to the skill API) would, at each decision, take `env.unwrapped.snapshot()` (1.2 microseconds), and expose capability actions in the same `Discrete(5 + N)` space. The design constraint that makes it affordable and keeps the masking semantics clean:

- **Availability must be a cheap predicate on the state** (for example "a threat is within 8 maze steps", computed from facts that need no simulation). The expensive recommendation is computed **lazily, only when PPO selects the capability**. The cost then scales with the selection rate (B1: 0.23%), not with the number of decisions. Today's skill path evaluates every capability at every step because availability is "the skill returned an action"; the new interface separates the two by construction (`applies` versus `recommend`), and every recommendation is drawn from the mask-legal candidates, so a lazily computed action is always legal.
- The simulation runs in a private model owned by the wrapper; the live game is never stepped; the same snapshot, continuation and budget always give the same action, so training is deterministic.
- PPO's information is unchanged: it sees the same observation and a mask whose capability bits are the cheap predicate. The mask-information controls of `docs/CAPABILITY_V1.md` (C_info, C_decoy) apply unchanged with the predicate as the gate.
- The continuation must be something that exists at deployment: heading, a controller, a fixed sequence, a specialist, or a **frozen** policy checkpoint. The learner's own current policy cannot be queried from inside its environment, and a capability that depends on it would make the learner's reward depend on its own parameters.

## 7. Continuation policies and planning horizons

### 7.1 The question, and what each experiment is allowed to claim

A lookahead recommends the first action whose simulated future scores best, and the simulated future needs an assumption about what happens after that action. The earlier preliminary result (`docs/research/ADVANCED_CAPABILITY_FEASIBILITY.md` P7) said the lookahead helped only when it simulated the policy that actually followed. This section measures that dependency directly, across continuations, horizons and different policies actually playing.

| Kind of statement | Planning continuation versus what actually happens | What it shows | Deployable? |
|---|---|---|---|
| accurate prediction given known future actions | identical (frozen PPO planned, the same PPO plays) | the ceiling for a given horizon | no: the future must be known exactly |
| prediction when future actions are unknown | different (planned with heading or controller, PPO plays) | what advice is worth without knowing the future | yes |
| planning with only currently available information | a **frozen checkpoint** as the model of the future; a different trained policy, or PPO with 15% random actions, plays | whether advice survives a changed policy | yes, if a checkpoint is available |
| oracle with retrospectively observed outcomes | the true future is read from the simulation | an upper bound only | no |

The deterministic `ppo` future is the primary reference policy (`speedrun_1M_maskstationary_seed2`). The other futures are the same policy with 15% random legal actions (`ppo_eps`), the scripted controller, and two other trained policies (`alt_seed1` and `alt_seed3`, the seed-1 and seed-3 standard runs). Method, pools and statistics are in section 9.

### 7.2 Results: effect of the recommended first action on life loss within 240 steps, relative to PPO's own action

Entries are the reduction in the probability of losing a life (positive is better), pooled over 900 decision states from three independent pools, with a 95% interval from resampling the 87 games. `*` marks an interval that excludes 0. There was no multiplicity correction. Over all 430 chooser-by-future comparisons at 240 steps, 26 are nominally positive and 12 nominally negative, where about 11 in each direction would arise by chance; most of the positives are the matched-future cells. An isolated `*` outside the matched diagonal is a hypothesis, not a finding. Safety score unless stated.

| Planning continuation, horizon | future: PPO (deterministic) | PPO with 15% random | controller | other policy 1 | other policy 3 |
|---|---|---|---|---|---|
| frozen PPO, 20 steps | -0.009 | -0.011 | +0.003 | -0.004 | +0.020* |
| frozen PPO, 40 steps | +0.007 | -0.002 | -0.010 | -0.004 | +0.021* |
| frozen PPO, 60 steps | +0.013 | +0.002 | +0.001 | -0.008 | +0.019 |
| frozen PPO, 240 steps (matched oracle) | **+0.114*** | +0.003 | -0.010 | -0.019 | +0.007 |
| controller, 20 steps | -0.003 | -0.007 | -0.007 | -0.018* | -0.002 |
| controller, 60 steps | -0.002 | +0.001 | **+0.024*** | +0.001 | +0.008 |
| controller, 240 steps (matched oracle) | -0.014 | -0.012 | **+0.112*** | -0.007 | -0.022 |
| keep heading, 20 steps | -0.012 | -0.001 | -0.011 | -0.010 | -0.001 |
| keep heading, 40 steps | -0.017 | -0.008 | -0.014 | -0.010 | -0.010 |
| *bounded oracle (best action under the same future)* | *+0.114** | *+0.286** | *+0.112** | *+0.112** | *+0.143** |
| *oracle chosen with the PPO future, scored here* | *+0.114** | *+0.017* | *-0.006* | *-0.007* | *+0.014* |
| random legal action (exact expectation) | -0.021* | -0.002 | -0.008 | -0.011* | -0.002 |
| the scripted controller's action | -0.023* | +0.003 | -0.002 | +0.002 | 0.000 |

**What this says.**

1. **The benefit is entirely conditional on the continuation being the true future.** The matched cells (frozen PPO against a PPO future; controller against a controller future) show +0.11 at the full horizon; every mismatched cell is within about +-0.02 of zero. The 0.114 of headroom is hindsight: the oracle's choice under the PPO future, scored under any other future, is -0.007 to +0.017.
2. **Longer matched horizons help only until the horizon reaches the evaluation window.** Matched PPO planning gives +0.066 within 60 steps at a 60-step horizon (equal to the oracle at that window), but only +0.013 at 240 steps from a 60-step horizon. Short-range foresight does not carry over to events 100 or 200 steps later, because the first action changes which game follows.
3. **Short-range survival advice partly survives a different policy.** Within the next 60 steps, planning with the frozen primary PPO reduces life loss by +0.046 to +0.066 under that PPO, and by +0.006 to +0.020 under a different trained policy, with noise, or under the controller: roughly 10% to 40% of the matched benefit (for example `look:ppo|h60|balanced`: +0.066, +0.019 [+0.004, +0.034] under policy 1, +0.012 under policy 3, +0.014 with noise, +0.008 under the controller). Only policy 1 excludes 0, and only barely.
4. **Heading as a model of the future is worse than nothing**: it is below PPO's own action in every column. Controller planning helps only when the controller plays.
5. **A bounded beam search (depth 2, width 3, controller continuation, 73 simulated steps) is not better than a flat lookahead** (-0.017 [-0.034, +0.001] under the PPO future). With scores that are heuristics, extra search mostly finds the heuristic's mistakes.
6. **Tie-breaking matters and is a design choice.** When every action yields the same facts, `choose` picks the earliest legal action, which is "keep going". Simulation-based advisers therefore agree with PPO's action in only 14% to 16% of states even though their outcomes match PPO's: most first actions are equivalent for the next dozens of steps, and PPO picks among them for reasons the outcome facts cannot see. A capability used in training should say what it recommends when it has no preference (for example "no recommendation", via `applies`) rather than a default action.

### 7.3 Cost and architectural trade-offs

| Continuation | cost per decision (K = 5, H = 20) | needs | assumes | measured here |
|---|---|---|---|---|
| keep heading | 0.77 ms | nothing | Pac-Man keeps going | no benefit; worse than PPO's action |
| scripted controller | 0.62 ms | the controller | the future is the controller | benefit only when the controller plays (+0.024 at 60 steps) |
| fixed short action sequence | same as heading | a plan | a committed plan | implemented and tested (`Sequence`); not evaluated separately [H] |
| existing specialist as the continuation | about 10x to 50x heading (building the skill state costs 0.057 ms per step, plus the skill) | a specialist | the specialist runs after the first action | implemented (`SkillContinuation`) and tested; not evaluated [H] |
| frozen PPO checkpoint | 64 to 67 ms (about 14 ms if batched) | the model in process | the future is that checkpoint | matched benefit; partly survives other policies at 60 steps; unaffordable every step |
| several continuations, voted or averaged | multiplies the cost by their number | several of the above | robustness to the choice | not run [H] |
| bounded beam search | about 1 ms (73 simulated steps) | a score for partial paths | the score is informative early | not better than flat lookahead |

**Can a predictive capability stay useful as PPO changes during training?** The only test available without training is the two other trained policies, and the answer is "partly, only for short horizons, and not reliably" (point 3). During training the policy changes continuously, and a continuation that is a stale checkpoint is a model of a policy that no longer exists; a continuation that is not a policy (heading, controller) carries no benefit. **[H]** The practical options are (a) accept short horizons, where the dependence on the exact future is weakest, (b) refresh the checkpoint periodically, (c) use the capability as an exploration aid whose recommendations PPO is free to learn to ignore, and measure whether that changes learning rather than action quality. None of these was run.

## 8. The priority reference capabilities

The three priorities from the feasibility report were assessed with the same decision states, in the real skill interpreter with the production 20,000-step budget, sources unchanged (`diagnostics/reference_capabilities.py`, `ORIGINAL`). Each acts where it returns a legal action; elsewhere the PPO action is used.

### 8.1 Results (reduction in life loss within 240 steps against the PPO action, game-clustered 95% interval)

| Capability | usable | errors (budget) | differs from PPO where usable | oracle-optimal (decisive states) | PPO future, 240 steps | PPO future, 60 steps | controller future, 240 | ghosts eaten (PPO 0.206) |
|---|---|---|---|---|---|---|---|---|
| `pellet_lure` | 82.8% | 0 | 74% | 58.5% | -0.019 [-0.040, +0.003] | -0.004 | +0.002 | 0.189 |
| `route_planner` | 100% | 0 | 63% | 63.2% | -0.008 [-0.020, +0.005] | -0.003 | -0.002 | 0.203 |
| `margin_escape` | 66.8% | 0.8% (7 states) | 81% | 58.9% | -0.008 [-0.027, +0.014] | +0.001 | -0.003 | 0.204 |
| (reference) PPO's own action | 100% | | | 65.4% | 0 | 0 | 0 | 0.206 |
| (reference) a random legal action | 100% | | | 56.8% | -0.021 [-0.033, -0.009] | -0.011 | -0.008 | 0.195 |
| (reference) flee within 3 steps | 7.4% | 0 | 73% | 64.5% | 0.000 | +0.002 | +0.002 | |

Intent metrics: `pellet_lure` exists to profit from power pellets, yet under its advice ghosts eaten (0.189) and power pellets eaten (0.459) are slightly below PPO's (0.206, 0.484); the best any one-step adviser achieves for ghosts eaten is 0.226 (the oracle). `route_planner` exists to clear efficiently: under the controller future over 480 steps, levels cleared are 0.294 against PPO's 0.297 and pellets 92.3 against 92.8. None of the three does what it is for, at one-step selection, on these states.

### 8.2 Why are the results weak? Hypotheses, with what the evidence says

| Hypothesis | Evidence | Verdict |
|---|---|---|
| poor underlying strategies | each capability deviates from PPO's action in 63% to 81% of the states where it applies, and is oracle-optimal in 58.5% to 63.2% of decisive states: barely above a random action (56.8%) and below PPO (65.4%). They encode a different bias, not a better one. | consistent with the data, **not proven**: only one-step recommendation was tested, and a strategy that pays off over 100+ steps would not show here |
| incorrect implementation assumptions | `route_planner` ignores ghosts by design; `pellet_lure` is usable in 83% of states, including many with no ghost near, so its gate is broad; `margin_escape` assumes constant ghost speeds | partly: these are design choices, not bugs; no implementation defect was found (the parameterised versions reproduce the originals exactly, tested) |
| inappropriate parameters | search over strategic parameters (below) did not produce a gain on pools the search never saw | **not the explanation** within the declared ranges |
| insufficient planning horizons | the predictive counterparts with a 60-step horizon reach +0.066 within 60 steps under the matched future, and the analytic capabilities are at about 0 even at 60 steps | horizon matters only if the future is known; analytic capabilities do not use a horizon beyond their fixed depth |
| excessive computational cost | `route_planner` mean 8,436 steps (above the 8,000 mean bound), `margin_escape` p99 18,159 of 20,000 and 7 budget errors in 900 states | **real, independent of effect**: both would need trimming before any evaluation, and they cost 4.0 and 2.8 ms per call |
| weak evaluation metrics | the discovery evaluator's metrics (one-step distance gains) do not measure these objectives (`docs/research/ADVANCED_CAPABILITY_FEASIBILITY.md` section 5); here the metrics were life loss, pellets, ghosts eaten, levels cleared, directly | the old metrics were weak; the direct metrics also show no benefit |
| inappropriate reference policy | the primary PPO clears a level in 3.6% of 240-step branches (fresh evaluation 5 of 100 games), so the reference leaves little to improve in clearing; the controller future clears 14% (30% in 480 steps) | the reference matters for clearing metrics; it does not explain the life-loss result |
| interactions between ghosts | `margin_escape` takes the minimum arrival time over all dangerous ghosts; the other two do not model interactions | not isolated; a multi-ghost fact (`threats_within_6_end`) exists for a future test |
| inability to express the strategy in the skill API | the intent of each is expressible as a 106 to 249 character scoring function once a simulator exists; as a skill it takes 737 to 1,618 characters and 2,700 to 8,400 interpreter steps | the language can express the heuristics, at 4x to 10x the size and 5x to 10x the cost |

### 8.3 Optimising the strategic parameters (`diagnostics/predictive_optimize.py`, `runs/diagnostics/predictive_headroom/optimization.json`)

The existing `params.optimize` was used unchanged, but over parameters that change the decision itself, and with a strategic fitness read from the outcome tables: planning depth, safety margin and exit count for `margin_escape`; lure time, route-avoidance radius and minimum margin for `pellet_lure`; end-of-chain bonus, chain-degree and a next-step safety distance for `route_planner`; and the weights of the scoring functions. Selection used pool 9081 only (40 evaluations); the chosen values were then scored on pools 9101 and 9111, which the search never saw.

| Subject | Chosen values | Selection pool, before to after | Unseen pools, before to after |
|---|---|---|---|
| `margin_escape` | depth 5, margin 12 (range maximum), exits 5 (maximum) | -0.020 to -0.017 | -0.002 to **-0.017** |
| `pellet_lure` | lure 200 (maximum), avoid 1, min margin -20 (minimum) | -0.030 to -0.017 | -0.013 to -0.008 |
| `route_planner` | end bonus 6, degree 1, safe 4 | -0.007 to -0.003 | -0.008 to **-0.015** |
| safety score, controller planning, 20 steps | threat weight 6, others 0 | -0.030 to -0.020 | +0.010 to +0.007 |
| safety score, frozen-PPO planning, 60 steps | all weights 0 | -0.013 to +0.007 | +0.027 to +0.020 |
| balanced score, frozen-PPO planning, 60 steps | threat 6, pellets 4, distance 0 | -0.003 to +0.007 | +0.020 to +0.018 |

**Reading.** The search improves the selection pool by 0.003 to 0.02 and transfers nothing reliably (two of the three capabilities got worse on unseen pools). Chosen values sit at range limits, and the improvements are of the size of the standard error of one pool (about 0.015 at 300 states). The optimiser is fitting noise. In the scoring-function rows the chosen safety weights are zero or at a range limit and differ from row to row (frozen-PPO planning at 60 steps: all three weights 0, leaving plain survival; controller planning at 20 steps: only the threat weight; frozen-PPO planning at 40 steps: exits weight 8, the maximum), so there is no stable optimum, which is what fitting noise looks like. This is evidence that strategic-parameter search needs far larger development evidence than 300 states (cheap to produce now: about 0.5 s per state with PPO futures), and that these capabilities have no strategic optimum to find at one-step selection.

### 8.4 Predictive counterparts of the three capabilities

`score_margin_escape`, `score_pellet_lure` and `score_route_planner` (`diagnostics/reference_capabilities.py`) state each capability's intent as a scoring function over simulated facts. Under a **realistic** (non-matched) continuation they perform like the analytic versions: under the controller continuation at 60 steps against a PPO future, -0.003 (margin), -0.004 (lure), -0.007 (route), all intervals containing 0. Under a **matched** PPO continuation at 60 steps they reach +0.066 within 60 steps (the oracle's value) and +0.011 at 240 (intervals include 0). They cost 0.6 to 1.1 ms instead of 0.6 to 4.0 ms, are 4x to 10x shorter, and use the exact dynamics, but they buy nothing the analytic versions did not, unless the continuation is right. Priority order for the three, on this evidence (descriptive, no threshold): the safety-scored predictive form of `margin_escape` first, as the capability that targets the one outcome (life loss) where any signal was found; `pellet_lure` second, but only with a metric that sees its payoff (ghosts eaten, power pellets), which one-step selection did not move; `route_planner` third, with a completion-time metric over a long horizon (the 240-step window cannot see it).

## 9. Predictive headroom across independent development pools

### 9.1 Pools and their independence (`diagnostics/pool_audit.py`)

Different seeds do not make different trajectories (the reference plays deterministically; games differ only by their random start). The audit of capability_v2 was turned into a reusable command and applied with its frozen limits (at most 10% shared states, no shared game prefix). Candidate seeds 9081, 9091, 9101, 9111, 9121 were audited against the earlier pools 9021, 9031, 9032, 9061, 9071.

| Seed | Result |
|---|---|
| 9081, 9101, 9111 | **used**: no shared game prefix with any earlier pool or each other; shared states 0% to 7.8% (largest: 9111 against 9061); among the three, 2.0% to 2.9% |
| 9091 | **rejected**: 4 of its 69 game prefixes (5.8%) are shared with pool 9061 |
| 9121 | **rejected**: 1 of its 73 game prefixes (1.4%) is shared with pool 9031 |

Both audit files are kept (`runs/diagnostics/predictive_pool_audit.json`, `predictive_pool_audit_2.json`). The pools are development pools: confirmatory seeds were not used.

### 9.2 Method

For each pool, 300 decision states are taken evenly from the 1,500 branch points of the primary reference's games (87 distinct games, 900 states in all). For **every legal first action** the future is simulated once in a private native model restored from a snapshot, with the continuation played to 240 steps under five futures and to 480 steps under the controller. Outcomes: life lost, survival time, pellets, levels cleared, ghosts and power pellets eaten. A branch ends at the first life lost, like the evaluator's. Every chooser's result is then a lookup in this table, so none can be favoured by extra simulation. The lockstep engine that runs the five branches in parallel (one batched policy call per step) was checked against the generic, separately tested `lookahead` on sampled states (equal facts), and the matched full-horizon lookahead reproduces the oracle exactly (0.614), as it must.

Choosers: PPO's own action; a random legal action (the exact expectation); the controller's action; keep heading; the bounded oracle; the five human-reference capabilities and the flee-within-3 diagnostic in the real interpreter; and 78 simulation-based advisers (3 planning continuations x horizons 10 to 240 x 6 hand-written scoring functions) plus 2 beam searches. Pre-registered statistics: life-loss reduction against the PPO action, pellet gain, advice quality on decisive states, availability, deviation from PPO, action diversity, cost, effect by threat distance; intervals by resampling whole games. **No threshold, gate or qualification was applied.** Selecting the best variant on one pool and confirming on two others is built in.

### 9.3 Results, primary future (deterministic PPO, 240 steps; 900 states, 87 games)

| Chooser | life-loss rate | reduction vs PPO's action [95% interval over games] | pellets | levels cleared |
|---|---|---|---|---|
| PPO's own action | 0.729 | 0 | 39.5 | 3.6% |
| random legal action | 0.750 | -0.021 [-0.033, -0.009] | 37.8 | 3.1% |
| scripted controller's action | 0.752 | -0.023 [-0.038, -0.009] | 38.7 | 3.2% |
| keep heading | 0.733 | -0.004 [-0.011, +0.002] | 39.4 | 3.6% |
| `cap:margin_escape` / `pellet_lure` / `route_planner` | 0.737 / 0.748 / 0.737 | -0.008 / -0.019 / -0.008 (all intervals include 0) | 39.0 / 38.2 / 39.3 | 3.2% / 3.1% / 3.2% |
| flee within 3 (diagnostic) | 0.729 | 0.000 [-0.007, +0.007] | 39.5 | 3.4% |
| lookahead, controller, 20 steps, safety | 0.732 | -0.003 [-0.021, +0.014] | 39.4 | 3.2% |
| lookahead, frozen PPO, 40 steps, balanced (matched, short) | 0.721 | +0.008 [-0.010, +0.026] | 40.8 | 3.6% |
| beam search, controller, depth 2 | 0.746 | -0.017 [-0.034, +0.001] | 39.3 | 3.1% |
| *bounded oracle (hindsight)* | *0.614* | *+0.114 [+0.095, +0.137]* | *44.7* | *4.0%* |

**Other measured facts.** Advice quality on the 696 decisive states (some actions strictly better than others): PPO's action is oracle-optimal in 65.4%; a matched 40-step lookahead 66.8%; the best lookahead that does not use the true future 63.4% (controller continuation, 10 steps, route score); capabilities 58.5% to 63.2%; random 56.8%. (A matched lookahead over the full 240 steps reaches 99%, which only confirms that it is the oracle.) Cost of the capabilities per call: 0.15 to 4.0 ms (section 5.6). Behavioural deduplication works on scoring functions at no simulation cost: of 78 simulation-based advisers, 65 are behaviourally distinct (`speed` and `route_planner` scores coincide because level clears are rare); mean pairwise agreement of their recommendations is 0.67.

**By circumstance (threat distance at the decision; oracle reduction).** No threat 292 states: +0.113; within 3 steps 67 states: +0.060; 4 to 8 steps 148 states: +0.095; 9 or more 393 states: +0.132. The headroom is **not concentrated where a ghost is near**. Most deaths within 240 steps follow from where Pac-Man is when later ghosts arrive; a reactive "flee when close" capability is aimed at the smallest share. The capabilities' effects by distance are within +-0.03 with 67 to 393 states per group and are not interpretable.

### 9.4 Ranking for prioritisation (descriptive; no new threshold)

Ranked by effect under a **deployable** continuation (one that does not use the true future), then by consistency across pools and futures, then by cost:

1. Simulation-based advice with a frozen-PPO continuation, 20 to 60 steps, survival-first score. The only family with a consistent positive effect, limited to the next 60 steps (+0.046 to +0.066 matched; +0.006 to +0.020 under other policies; three of three pools positive for the matched case). Expensive with a network in the loop; affordable if evaluated lazily.
2. Controller-continuation lookahead, 40 to 60 steps: +0.014 to +0.029 under a controller future only; useless against PPO. Relevant only if the policy ends up controller-like.
3. `margin_escape` (analytic): about 0, high cost; keep as the human reference comparator.
4. `pellet_lure`, `route_planner`: about 0 or slightly negative on the metrics tested; their payoffs lie beyond the horizon and the metrics measured here.
5. `window_sweep` (-0.012*), `tunnel_run` (-0.007, available 7.7%): deprioritised, as the feasibility report concluded.

### 9.5 Limitations

- **Hindsight and chaos.** The first action changes which game follows, so a 240-step outcome is nearly unpredictable from short simulations. This is a property of the game plus a strong policy, not of the capabilities; it limits any evaluation based on single deep futures.
- **Sample.** 900 states from 87 games; the standard error of a life-loss difference is about 0.01 to 0.015. Effects below about 0.02 cannot be resolved, and with 430 comparisons isolated nominal positives are expected by chance.
- **One reference policy for the primary future.** The PPO future is one policy (seed 2); two others were used as futures. A capability that helps a policy that clears levels (the controller clears 14% in 240 steps) may look different; only 480-step controller futures measure clearing, and no capability moved it.
- **Scores are hand-written stand-ins**, not LLM output. They were not tuned beyond the 78 fixed variants; their weights are guesses, and the optimisation of weights found nothing beyond plain survival.
- **One-step selection only.** Nothing here measures whether a capability changes how PPO learns, which is the actual research question.
- **Time:** the pool collection took 130 s per pool with 3 pools in parallel on a shared machine.

## 10. The advanced gameplay catalogue, and strategic waiting and temporal abstraction

### 10.1 What is retained, and what must not be concluded

The catalogue of ten capability families in `docs/research/ADVANCED_GAMEPLAY_RESEARCH.md` section 7 is retained unchanged; nothing was deleted. Findings that constrain it are limits of **this engine, these prototypes and these circumstances**, not verdicts on a strategy: no verified indefinitely safe hiding place (300 of 300 reachable tiles caught within 100 s from full-pellet starts; mid-level holds were not searched), no Cruise Elroy, no overflow quirk, level-dependent speeds simplified, immediate decision-lag baiting with little leverage, and no tactical gain from the waiting rules tested (**[M]** P2 to P4). A different waiting rule, a different state, or a different continuation could behave differently; those experiments were not run.

Evidence from this phase that bears on the families still worth pursuing, in the order the data supports them:

| Family | Evidence in this phase | Status |
|---|---|---|
| predictive interception avoidance and escape-route preservation (survival over the next 20 to 60 steps) | the one family with a consistent positive effect, +0.046 to +0.066 within 60 steps with a matched continuation, +0.006 to +0.020 under other policies | worth a learning experiment (section 15), with the continuation as the open problem |
| multi-ghost risk management | `threats_within_6_end` and `min_threat_distance` exist as facts; effect not isolated | untested |
| power-pellet use (`pellet_lure`) | one-step advice did not raise ghosts or power pellets eaten (section 8); payoff lies beyond the horizon | needs a long-horizon metric |
| planned pellet clearing, late-level cleanup, empty-corridor efficiency (`route_planner`) | one-step advice did not change clearing even with 480-step controller futures | needs completion time as a metric, and probably multi-step execution |
| exploitation of temporary safety windows, safe junction selection | no direct test; `window_sweep` was negative (-0.012) | untested beyond the prototype |
| strategic waiting, grouping, baiting | negative or null in the probes above | de-prioritised, not refuted |

The objective is speedrunning, so the metric that matters is time to clear a level. Within 240 steps PPO clears a level in 3.6% of branches, so this study cannot measure it; a clearing metric needs 500 to 1,000-step futures (the controller future at 480 steps clears 29.7%). **[H]** The next headroom study should use controller or alternate-policy futures of that length, which are cheap (about 0.07 s per state).

### 10.2 Is single-step selection enough?

The current contract is one primitive step per selection (`STEPS_PER_SELECTION = 1`) and is **not changed**. Evidence on whether persistence is needed:

- **PPO rarely re-selects.** B1: 2,146 skill runs, 2,001 of length 1, 144 of length 2 to 4, 1 of length 5 to 9, none longer; mean 1.08 steps. The controller-clone arm of the first positive control had 1.5 training and 5.6 evaluation (5.9% of runs reached 20). **[M]**
- **Persistence changes the comparison with random but not with PPO.** For `0_s16` on pool 9021 (capability_v1), net benefit against the PPO policy was -0.100, -0.100 and -0.053 at commits 1, 5 and 20, while against a random-legal reference it was -0.007, +0.107 and +0.413. Forcing the skill for longer beats random actions; it does not beat PPO's own continuation. **[M]** `runs/diagnostics/capability_v1.json`
- **No capability tested needed persistence to be harmed or helped in a way single steps hid.** The waiting probes showed harm, not gain. **[M]**
- **The headroom study cannot say.** It measures one-step advice. Whether committing to a *plan* (for example five steps) has headroom that single steps lack is a cheap, untried experiment: the oracle over short action sequences against the oracle over single actions, under the same cross-future check. **[H]** A positive result there would be the evidence that temporally extended capabilities are needed.

**Proposal, not implemented [H].** If that experiment shows plan headroom that survives a changed future, add an optional *option* capability: an initiation predicate (the existing `applies`), a plan or policy, a termination condition, and interruptibility with a variable duration charged in primitive steps.

| | single step (today) | option with variable duration |
|---|---|---|
| step accounting | one selection = one primitive step; matched budgets across arms | duration varies; the budget must be primitive steps, so arms stay comparable |
| credit assignment | selection and consequence are one step apart | a long option hides which part helped; needs per-step telemetry |
| masks | availability each step | availability only at initiation; an interrupt rule is a new semantic |
| evaluator | commit lengths 1, 5, 20 are a proxy | the commit becomes the option's own termination |
| cost | per-decision cost | a plan is computed once per option, amortising prediction cost |
| risk | cannot express waiting or routes | adds action-space and exploration complexity, and a change to the telemetry and replay formats |

Nothing temporally extended was implemented.

## 11. Computational scalability

All timings are in section 5. The conclusions that matter for design:

1. **Shared per-state helper computation is a weak lever.** Repeated helper calls across capabilities are about 3% of total time (section 5.6). Most of a heavy capability's time is the interpreter executing its own loops.
2. **Moving the neutral computation into native code is a strong lever.** The native lookahead (K = 5, H = 20, exact dynamics, 21 facts) costs 0.6 to 0.9 ms, below the cost of interpreting `route_planner` alone (4.0 ms), and its per-layout distance matrix costs 16 ms once (1.5 MB).
3. **Many predictive capabilities can share one simulation.** The facts are neutral, so one set of K simulated futures serves any number of scoring functions. A scoring function costs 15 to 19 microseconds per call; scoring five candidates is 0.08 ms. Twenty scoring functions over one simulation cost about 2.5 ms in total; twenty skill-language capabilities cost 12 to 80 ms (0.6 to 4 ms each). The 78 advisers of section 9 came from 13 sets of simulations. **[M]**
4. **Evaluate lazily, with a cheap predicate.** If availability is a state predicate that needs no simulation, the expensive recommendation is computed only when selected, and the cost scales with the selection rate (B1: 0.23%), not with the number of decisions. This preserves the masking semantics because the recommendation is always one of the mask-legal candidates. It does not apply to today's skills, whose availability is "the skill returned an action". **[H, design]**
5. **Duplicate work between availability and execution does not occur in the hybrid wrapper**: `resolve` runs each skill once and executes the stored result; the duplication is in the evaluators, which re-run skills for branch decisions.
6. **Do not give the policy hidden information.** The recommendation changes the executed action, not what PPO observes. Availability bits are the only new information; a predicate based on maze distance carries information `features_v2` lacks, which is why the C_info and decoy controls stay necessary (section 15).
7. **Bounded budgets are enforced by construction** (`Budget`), unlike skills, which can only be stopped at the interpreter limit.

Realistic end-to-end estimates for a 1M-step, 8-environment run, from measured components (section 5.5): standard 8 minutes; one cheap skill (B1) 18.5 minutes including evaluation; three Python-level reference capabilities 2.1 to 3.6 hours; five, 2.5 to 4.5 hours; native lookahead every decision 10 to 35 minutes; native lookahead evaluated lazily at a 5% selection rate about 1 minute; frozen-PPO lookahead every decision about 18 hours, lazily at 5% about 1 hour. These are not end-to-end measurements of a predictive training run, because no such run exists yet; they are products of measured per-call costs.

## 12. The next autonomous-discovery architecture

The constraint from earlier work: Qwen 7B under-searches (it copies its own code), Llama 8B is diverse but unreliable, mechanics text (K2) was not used by any candidate, refinement is where a 7B model is weakest, and published systems that work let the LLM write a **small unit** and let deterministic code select (FunSearch edits one function in a fixed skeleton; EoH writes heuristics with deterministic fitness; Eureka writes reward code). **[P]** `docs/research/ARCHITECTURE_REVIEW.md` sections 1 and 2.

| Approach | What the LLM writes | Evidence | Practical for local 7B/8B? | Reuses |
|---|---|---|---|---|
| **A. Unrestricted strategy** (today) | a whole capability in the skill language (737 to 1,618 characters for the references) | elementary flee-like behaviours; none qualified; Qwen 3 candidates all one-step | works, low ceiling | everything |
| **B. Knowledge-guided** | the same, after reading gameplay principles | K2 text unused; mechanics do not become code | marginal; adds prompt weight to a 3,650-token API document | knowledge bundles |
| **C. Predictive scoring function** | `score(facts)`, 100 to 250 characters | **measured here**: the restricted language runs it (33 to 43 steps); the prompt is 510 tokens against 3,650; the validator catches misspelled facts at once; 65 of 78 hand-written variants are behaviourally distinct. **No LLM was run**, so quality is unknown | **most plausible**: small output, arithmetic over named fields, immediate feedback | validator, interpreter, behavioural dedup, independent sampling, params, library |
| **D. Reference refinement** | a modified scoring function or capability, given the parent and its report | the existing refinement loop re-emits the parent for 7B (`ARCHITECTURE_REVIEW`) | weak for code; better for scores, where the edit is a term or a threshold | refinement loop with parent hash |
| **E. Algorithmic optimisation** | nothing | `params.optimize` tunes strategic parameters and score weights (section 8.3); over-fits at 300 states | yes, deterministic | `params.py` unchanged |
| **F. Composition** | a priority list or a gate over validated members | trivially evaluable for scores (sum or gate over cached facts) | plausible | library, manifests |

**Recommendation.** Pursue **C with E** first, with D and F as follow-ups; keep A as the autonomous baseline so the contribution of the predictive scaffold is measurable; do not pursue B for the 7B/8B models now. Reasons, all from this phase's measurements: C shrinks the target the LLM must hit by roughly 7x in prompt and 4x to 10x in output; a candidate's fitness is a **lookup in stored outcome tables**: 900 states x 5 actions x 16 microseconds = 72 ms per candidate, so thousands of independent samples can be scored in minutes with no new simulation; independent sampling, behavioural deduplication (the fingerprint is the vector of recommended actions) and deterministic selection carry over unchanged.

What must be fixed before C can say anything: the fitness is noisy (standard error about 0.015 per 300 states), so the selection pool must be much larger than 300 states, selection and confirmation must stay on separate pools (done here), and the **continuation is outside the LLM's control**: a better score cannot recover information the continuation does not carry (section 7). Provenance honesty: a scoring function generated inside this scaffold is autonomous *within a human-designed predictive scaffold*; its record must carry the facts version, continuation and budget (`infrastructure` field) so it is never presented as equivalent to a whole-controller discovery.

**Pilot, not run (no LLM discovery was launched):** C0, offline. N = 32 to 64 independent samples of `score(facts)` from the local models with the facts document and two examples; evaluate on the stored 9081 tables; confirm the best five on 9101 and 9111 under the three futures; report validity rate, behavioural distinctness, effect against PPO's action and against the hand-written scores. Cost: minutes of compute, tens of seconds of LLM time per model.

## 13. Evaluation integrity

Retained, unchanged: the frozen protocols and hashes, the capability_v1 and v2 results and the void verdict, the existing positive and negative control findings, development and confirmatory seed separation (no confirmatory seed was used or named; the seed check rejects them), trajectory-independence audits (applied, and they rejected two candidate seeds), candidate provenance, and the production registration rules (the experimental library is empty).

Evaluator limitations for advanced capabilities, with this phase's evidence:

| Limitation | Evidence |
|---|---|
| one-step distance-based metrics | they do not measure these objectives; here life loss, pellets, ghosts eaten and clearing were measured directly and also show no one-step benefit |
| forced activation and fixed commit lengths | one-step selection followed by the policy (section 9) differs from forced 20-step activation: the first is what PPO does |
| short counterfactual horizons | 240 steps cannot see completion time; 3.6% of branches clear a level |
| rare situations | only 7.4% of decision states have a threat within 3 steps |
| temporal strategy measurement | no measurement of plans |
| correlated observations | 87 games supply 900 states; game-clustered intervals were used (they matched the state-level ones here) |
| variability across reference policies | signs of cells change with the future; an adviser's effect depends on which policy plays |
| availability-mask information | a predicate on maze distance gives PPO information `features_v2` lacks; the C_info and decoy controls stay necessary |
| the chaos of long futures | the oracle's choice under one future is worth about zero under another (section 7) |

**Proposed evaluation extension, kept separate [H].** The headroom study as a reported-only *ranking profile* for capability candidates: pools audited for independence, outcome tables for all legal first actions under several futures, game-clustered intervals, selection on one pool and confirmation on others, no gate. It is exactly what `diagnostics/predictive_headroom.py` does. No threshold was changed and none is proposed.

## 14. Transferability

| Environment-independent (no game words, tested on a toy environment where stated) | Environment-specific |
|---|---|
| `skillforge/forward.py`: `ForwardModel`, `lookahead`, `choose`, `tree_search`, `Budget`, continuations, `PredictiveCapability` (a test enforces no game vocabulary; generic tests use a toy walk) | native game state and its snapshot (`pacman_core.c`), the layout id, what is excluded |
| `skillforge/snapshots.py` wrapper registry (works for any Gymnasium stack with a `snapshot()` and `restore()` underneath; refuses unknown wrappers) | `PacmanEnv.snapshot/restore` bindings; the wrapper list is SkillForge's stack |
| `diagnostics/score_runtime.py` (a scoring function is a pure function over a record of numbers) | the list and meaning of the facts (`pacman_forward.py`): lives, pellets, ghost distances |
| `diagnostics/pool_audit.py` logic (state and game-identity overlap), clustered bootstrap, lexicographic oracle, headroom analysis | legal actions and the mask; neutral action; game identity (`prefix` of actions) |
| independent sampling, behavioural deduplication, `params.optimize`, libraries, manifests, provenance, learned selection | domain knowledge, strategy objectives, reference policies, evaluator metrics |

For a falling-block game: a snapshot is the board, the current and next pieces and the piece-bag RNG (small and plain); legal actions are placements or key moves; facts would be lines cleared, maximum height, holes, bumpiness and game over; useful continuations are drop-only, a standard heuristic controller and a frozen policy. `forward.py`, `snapshots.py`, `score_runtime.py` and the generic part of the audit would be used unchanged. **Not generalised on purpose:** `diagnostics/predictive_headroom.py` still imports the Pac-Man model, capabilities and policy loader; it would be parameterised when a second environment exists, not before, and no second environment was implemented.

## 15. The next experimental phase (recommended; not launched)

**Principle.** Establish whether any adviser with partial foresight improves *learning*, before spending effort on qualification, discovery or breadth. Distinguish three contributions and test them in this order:

| Question | Contrast | Interpretation |
|---|---|---|
| Q1 does a strong adviser help PPO learn at all? | **A** (standard, exists) against **P_ref** | if no, no capability line justifies a large matrix |
| Q2 is it the planning, or only the teacher? | **P_ref** against **P_teacher** and **P_decoy** | planning adds value only if P_ref beats both |
| Q3 does autonomous discovery contribute? | LLM-written scoring functions in the same scaffold against the hand-written ones (**H_score**) | only after Q1 and Q2 are positive |

Arms, all 1M steps, speedrun reward, the reference run's hyperparameters, three seeds (the existing A runs are seeds 1 to 3):

- **A** standard: exists (training hash `fdc4ee563c7026d5`).
- **B1** hand-written flee specialist: seed 1 exists; seeds 2 and 3 cost about 18 minutes each.
- **P_ref** predictive capability: lookahead over the frozen primary reference checkpoint as continuation, K = 5 legal first actions, 20 steps, survival-first score, availability a cheap predicate (a threat within 8 maze steps, or always), recommendation computed lazily. Labelled an *upper-bound advice source*, not a deployable capability: the continuation is a trained policy.
- **P_teacher** the same predicate and the same action space, recommending **the reference policy's own action** (no simulation). It separates "advice from a trained policy" from "advice from planning".
- **P_decoy** the same predicate, recommending a verified-neutral action (the neutral-action verification of `docs/CAPABILITY_V2.md` section 6, which found the hashed legal action more neutral than keep-going). Controls action-space size and gating.
- **P_info** the availability bit as an observation feature with the 5 primitive actions: the information control.
- **H_score** (conditional) the human-written scoring functions with a realistic (controller) continuation.

Controls and records: availability information (P_info; the predicate is identical across arms); expanded action space (P_decoy; all hybrid arms have 5 + 1 actions); computational cost (steps are matched; wall-clock is reported, lazily evaluated cost is small); unequal availability (one predicate, logged per arm); seeds (three per arm detect about 120 to 150 decisions per game of about 750, 15% to 20%, from the earlier noise estimate; five if effects are expected to be smaller); primitive environment steps equal; evaluation independence (fresh evaluation with `hybrid_eval_v1`, seeds 11101 and 11102 unspent, scoring policies never used for selection; pools used for the advice scores are development pools 9081, 9101, 9111).

Estimated cost (from the measured components of section 5, not a measured run) with lazy evaluation at a selection rate of 5% or less: P_ref about 0.5 hours per seed, the other P arms about 0.3; the four P arms with three seeds about 4 to 5 hours of training plus 1 to 2 hours of evaluation. With an always-on predicate and a high selection rate the PPO continuation cost would reach 14 ms per selected decision; the predicate and the telemetry of the selection rate must therefore be reported before the arms are compared.

**Prerequisites (not implemented):** an opt-in environment wrapper that offers a predictive capability (section 6.4), a teacher capability, the four arm configurations in `capability_arms.py`, tests that the mask and the executed action cannot disagree and that the live game is never stepped by a recommendation, a training hash that changes only when the capability is configured. Estimated one to two days.

If P_ref does not beat A (and P_teacher), the supported conclusion is that one-step advice, even with partial foresight and a trained policy's knowledge, does not help PPO learn here, and the capability line should not be extended to the discovered capabilities. If it does, the ablations say where the benefit comes from, and the discovery pilot (section 12) becomes worth running.

## 16. Roadmap and outstanding decisions

**Roadmap.**

1. (done) Snapshots, forward model, headroom, benchmarks, assessment, this report.
2. Optional, cheap, no training: B1 seeds 2 and 3 for a replicated baseline; a multi-step-plan oracle study (decides whether temporally extended capabilities are justified); a larger outcome-table pool (3,000 states per pool, about 20 minutes with controller futures) if one-step advisers are to be tuned further; a 500 to 1,000-step clearing metric.
3. Implement the opt-in predictive wrapper and the arm configurations (1 to 2 days), with tests.
4. Run the A, P_ref, P_teacher, P_decoy, P_info comparison (about 6 to 8 hours of compute).
5. Conditional on Q1 and Q2: the offline LLM scoring-function pilot C0 (section 12), then LLM-in-the-loop discovery inside the scaffold, then H_score and autonomous arms.
6. Not planned: capability_v3, further qualification protocols, more hand-written controllers, temporally extended options before the plan-headroom evidence.

**Decisions for you.**

1. **Snapshot restore in evaluators.** Offer it as an opt-in diagnostic (recommended: equivalent on 800 branches, 220x faster restore, 1.2x faster evaluation), or give it a new protocol identity. It is not applied to any frozen protocol.
2. **Rebuild the shared native library with snapshots?** The functions are additive and the old library still works; a rebuild makes recorded native-library hashes differ from earlier runs (gameplay is identical, tested). Nothing is running now (checked); I did not rebuild it.
3. **Approve the predictive-capability wrapper and a scoring-function mode?** Both are new code paths outside the production skill API; the scoring runtime lives in `diagnostics/` for now.
4. **Which continuation for P_ref**: the frozen reference checkpoint (the upper bound; recommended) or the controller (deployable, no measured benefit against PPO).
5. **Whether to run B1 seeds 2 and 3** before the P arms.
6. **Branch handling.** The work is uncommitted in the worktree on `skill-discovery`; commit it when you are ready, and decide whether the worktree stays.

## 17. Files, tests and reproduction

### 17.1 Files created

| File | Purpose |
|---|---|
| `skillforge/snapshots.py` | wrapped-environment capture and restore, with the wrapper registry |
| `skillforge/forward.py` | environment-independent bounded forward simulation and `PredictiveCapability` |
| `skillforge/adapters/pacman_forward.py` | the Pac-Man forward model, facts, distance matrix, skill continuation |
| `diagnostics/reference_capabilities.py` | the human-reference capabilities (verbatim), parameterised variants, scoring functions, provenance labels |
| `diagnostics/score_runtime.py` | experimental restricted-language scoring runtime |
| `diagnostics/snapshot_equivalence.py`, `diagnostics/snapshot_bench.py` | equivalence and benchmarks |
| `diagnostics/pool_audit.py` | trajectory-independence audit |
| `diagnostics/predictive_headroom.py`, `diagnostics/predictive_optimize.py`, `diagnostics/capability_cost_profile.py` | headroom study, strategic-parameter search, cost profile |
| `tests/test_snapshot_layers.py` (was `tests/test_snapshots.py`), `tests/test_forward.py`, `tests/test_reference_capabilities.py`, `tests/test_predictive_headroom.py` | 61 new tests |
| `docs/research/PREDICTIVE_HEADROOM.md` | this report |

### 17.2 Files modified (tracked)

| File | Change |
|---|---|
| `pacman_gym/pacman_core.c` | +210 lines at the end (snapshot functions, digest, `pm_step_many`); no existing line changed |
| `pacman_gym/env.py` | optional snapshot bindings and methods; `pm_get_obs` binding |
| `skillforge/discovery/reference.py` | opt-in `capture_snapshots` and `use_snapshot_restore`; default behaviour unchanged |
| `tests/helpers.py` | a private snapshot-enabled native build helper |
| `docs/ARCHITECTURE.md` | one new section, "Snapshots and forward simulation (experimental)" |

Experimental artifacts written under `runs/diagnostics/` (nothing existing was overwritten): `snapshot_equivalence_9061.json`, `snapshot_bench.json`, `predictive_pool_audit.json`, `predictive_pool_audit_2.json`, `capability_cost_profile.json`, `predictive_headroom/` (pool tables, other-policy futures, `summary.json`, `optimization.json`).

### 17.3 Tests executed

`tests.test_snapshots` 26, `tests.test_forward` 17, `tests.test_reference_capabilities` 8, `tests.test_predictive_headroom` 10: all pass. Full existing suite with them: **480 tests, OK** (about 280 s). Not run: browser-based WASM checks (`run_web_checks.py`); the WASM core was instead compiled and executed under Node/WASI (section 4.4).

### 17.4 Reproduction (PowerShell, from the repository root; `$env:PYTHONPATH='.'`)

```
# private native build; the shared library is never touched
$env:PYTHONPATH='bench\.zig'; .\.venv\Scripts\python.exe -m ziglang cc -O2 -shared -fPIC -Ipacman.c\sokol pacman_gym\pacman_core.c -o pacman_gym\pacman_core.dll
$env:PYTHONPATH='.'; $py = '.\.venv\Scripts\python.exe'; $lib = 'pacman_gym\pacman_core.dll'

& $py -W ignore -m unittest discover -s tests -t .                                   # full suite (snapshot tests build their own private library)
& $py -W ignore -m diagnostics.snapshot_equivalence --pool-seed 9061 --points 80 --native-library $lib --out runs/diagnostics/snapshot_equivalence_9061.json
& $py -W ignore -m diagnostics.snapshot_bench --native-library $lib --out runs/diagnostics/snapshot_bench.json
& $py -W ignore -m diagnostics.pool_audit --earlier 9021 9031 9032 9061 9071 --fresh 9081 9101 9111 --native-library $lib --out runs/diagnostics/predictive_pool_audit_2.json
foreach ($s in 9081,9101,9111) { & $py -W ignore -m diagnostics.predictive_headroom collect --seed $s --states 300 --native-library $lib; & $py -W ignore -m diagnostics.predictive_headroom collect-extra --seed $s --native-library $lib }
& $py -W ignore -m diagnostics.predictive_headroom analyse 9081 9101 9111 --select-on 9081
& $py -W ignore -m diagnostics.predictive_optimize --select-on 9081 --confirm 9101 9111 --native-library $lib
& $py -W ignore -m diagnostics.capability_cost_profile --native-library $lib
```
`collect` and `collect-extra` refuse to overwrite an existing pool file; the six collections ran in parallel as separate processes. The pool tables are 11 MB each; the analysis recomputes every number in this report from them in under a minute.
