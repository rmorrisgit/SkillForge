# Reliability facts for generated capabilities (rel-v1)

Facts about how capability code is checked and run, for every model and every protocol. They say nothing about strategy. Bundles KP4, KP4R and KP4C include them; earlier bundles are recorded conditions and are unchanged.

## Reliability: fields and metrics
- A record has exactly the fields its table lists (the state, the player, ghosts, the outcome of `predict()`). Reading any other name is a runtime error in every state where that line runs, and a static check rejects it before evaluation.
- The objective's METRIC (for example `pellet_distance_gain`, `survival_gain`, `pellet_reach_time_gain`) is measured by the evaluator; it is never a field of the state or of an outcome. To pursue it, compute what you need from documented fields (for example from `outcome.first_pellet_step`, `outcome.end_pellet_distance`, `outcome.pellets_eaten`).
- `state.power_pellets` lists only the power pellets. Dots are tiles with code `DOT` in `state.tiles` (`find_tiles(state, DOT)`); `state.pellets_remaining` counts dots and power pellets together.
- Helpers are functions, not methods: `maze_distance(state, a, b)`, never `state.maze_distance(a, b)`. A function is called with parentheses; it cannot be indexed.

## Reliability: None, empty collections and numbers
- `outcome.end_tile` is `None` when the simulated future stopped at a lost life, game over or a cleared level; the `end_` distances are then `-1`. Test `outcome.end_tile is None` before passing it to a helper.
- `maze_distance`, `danger_distance`, `nearest`, `shortest_path`, `first_action`, `step` and `action_between` can return `None`. Test `is None` before ordering, arithmetic or indexing.
- `min()` and `max()` of an empty sequence are runtime errors: pass `default=...` when the sequence can be empty (no power pellet left, a filter that excludes everything).
- There is no infinity: `float('inf')` and `float("nan")` are errors (`float()` accepts numbers only). Use a large number such as `1000000` to mean "very far", or handle the `None` case explicitly.
- A runtime error in ANY development state rejects the capability (error rate 0), also outside the objective's situation, because `applies` and `score` run in every state.

## Reliability: cost limits
- Every decision has a hard limit of 20,000 interpreter steps; exceeding it is a runtime error. The MEAN cost per decision over the development states must stay at most 8,000 steps (requirement `bounded_cost`).
- Costs: about one step per expression, statement and loop iteration; maze-search helpers (`maze_distance`, `distance_map`, `danger_distance`, `nearest`, `shortest_path`, `first_action`) one step per tile they visit (a full-maze search is several hundred); `predict(state, horizon, continuation)` costs 4 x horizon x (number of legal actions).
- `score(state, outcome)` runs once per legal action, so everything inside it costs up to 5 times per decision; a maze search inside a loop inside `score()` multiplies again. Compute values that do not depend on the outcome once (in `applies`, or as a module constant).

## Reliability: ties and degenerate behaviour
- A predictive capability plays the legal action with the highest score; equal scores go to the LOWEST action id. NOOP is action 0: while Pac-Man moves it keeps the current heading. A `score()` that gives several actions the same value therefore plays NOOP.
- A capability that returns the same action in more than 90% of the states where it acts is rejected as degenerate (a primitive action behind a gate). Make `score()` distinguish the actions' futures, or return `None` where no action is better.
- `PARAM_*` constants are optional. A declared parameter needs `PARAM_<NAME>_MIN` and `PARAM_<NAME>_MAX` literals and must be used in a calculation that decides the result; an unused or malformed declaration is reported and the capability is not tuned.
