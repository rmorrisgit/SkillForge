# Navigation objective vocabulary (nav-v1)

Protocol: `predictive.protocol = "option_nav"` (requires `execution = "option"`). Implementation: `skillforge/predictive/navigation.py`.
Config: `configs/discovery_predictive_option_nav.toml`. Catalogue: `configs/objectives/catalogue_navigation/`.

## Measurement

Each objective is measured on simulated futures from the exact snapshot of a development state, with the capability executed as an option
(`skillforge/skills/options.py`, option-v1; the same `OptionExecution` Hybrid PPO uses), at durations K = 1, 5 and 20 (`evaluation.ppo_relative.commits`).
The gate is K = 20.

| Arm | Plays |
|---|---|
| capability | the capability while it returns a usable action, at most K steps; then the pathfinding controller to the metric horizon |
| random option | a random legal action for exactly as many steps as the capability used; then the same controller |
| controller | the controller from the start (reported; used for the safety requirement only) |

Value of a state = metric(capability) - metric(random option). Acceptance (development seeds only):
effect over the random option above the floor (mean and on most decisive states), life-loss rate at most the controller's + 0.05,
enough coverage in the situation, reliable, bounded cost, non-degenerate. The capability is not required to beat the controller.
The PPO-relative option stage (protocol v4) follows unchanged.

## Objectives

| Capability | Situation (initiation) | Metric | Horizon | Measures |
|---|---|---|---|---|
| Distant pellet navigation | `pellets_far`: nearest pellet >= 8 maze steps | `pellet_reach_time_gain` | 40 | outcome proxy |
| Cleared-area exit | `cleared_area`: no pellet within 4 steps | `empty_area_steps_reduction` | 40 | intended behaviour |
| Corridor traversal | `corridor`: exactly 2 walkable neighbours | `corridor_progress_gain` | 30 | intended behaviour |
| Oscillation recovery | `any` | `oscillation_reduction` | 40 | outcome proxy (the state has no movement history) |
| Endgame cleanup | `endgame`: <= 60 pellets left | `endgame_pellet_gain` | 60 | intended behaviour |
| Pellet cluster clearing | `pellet_cluster`: >= 10 pellets within 6 steps | `cluster_pellet_gain` | 40 | outcome proxy |

Definitions, shortcuts and compatible situations: `NAV_METRICS` and `NAV_COMPATIBLE` in `navigation.py`; the Lab shows them in the objective catalogue.
Situations are computed from the game state alone, so they are identical in development states and at PPO branch states.

## Claims

- forced execution: the capability executed for K steps beats a matched random option on the objective (this gate);
- selective use: a policy that chooses when to start it does better than always starting it (not measured here);
- trained hybrid: Hybrid PPO with the capability beats Standard PPO, with matched-duration random-option controls (requires training; not run).

## Versions

nav-v1 (this vocabulary), option-v1 (execution), static-check-v1, rel-v1 (knowledge), knowledge bundles KP4 / KP4R / KP4C.
The protocol hash includes `navigation.spec()`, so changing any parameter changes the recorded protocol.
