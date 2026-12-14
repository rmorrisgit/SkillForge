# Predictive capabilities (KP knowledge)

Describes the predictive capability format and the simulated-outcome facts. It says nothing about which strategy is good: you decide how to judge the futures.

## Predictive capabilities
A predictive capability does not write `def skill(state):` itself. You write a **scoring function** that judges simulated futures; a fixed skeleton does the rest:

1. For every legal primitive action of the current state, the engine itself is copied (an exact snapshot) and the future is simulated: your action for one step, then a continuation policy for up to `HORIZON` steps in total. The real game is never touched.
2. Your `score(state, outcome)` is called once per legal action with that action's `outcome` record. Return a number (larger is better) or `None` (this action is unacceptable).
3. The capability plays the legal action with the highest score for ONE step (ties: the lower action id, NOOP first). If every score is `None`, the capability is not available in this state.

Optional module-level settings (literals before the functions):
- `HORIZON = 20`: steps simulated per action, an int from 1 to 60 (default 20). Longer sees further and costs more.
- `CONTINUATION = "controller"`: the policy after your first action: `"controller"` (walks to the nearest dot or power pellet, never steps within 2 tiles of a dangerous ghost; default), `"keep"` (no input: keeps heading, stops at walls) or `"hunt"` (walks toward the nearest frightened ghost while there is one, otherwise the controller).
- `def applies(state):` returning True or False: when False the capability is unavailable and nothing is simulated (cheaper). Default: always True.
- `PARAM_<NAME>`, `PARAM_<NAME>_MIN`, `PARAM_<NAME>_MAX` tunable parameters, exactly as for other skills.

`score` and `applies` may use every field of `state` and every helper of the skill API (for example `danger_distance(state, state.player.tile)`, `opposite(state.player.direction)`). Do not define `skill` or `predict`; they are provided.

**Outcome fields** (all ints or booleans; distances are maze steps unless stated; `-1` means "none" or "undefined"):
| field | meaning |
|---|---|
| `action` | the first action this outcome is for |
| `steps` | steps actually simulated (fewer than the horizon when it stopped early) |
| `life_lost`, `death_step` | Pac-Man lost a life in the simulation, and at which step (0 = the first) |
| `game_over`, `level_cleared` | the simulation stopped because the game ended or the level was cleared |
| `pellets_eaten`, `first_pellet_step` | dots and power pellets eaten, and the step at which the first dot was eaten |
| `power_pellets_eaten`, `first_power_pellet_step` | power pellets eaten, and the step of the first one |
| `dangerous_near_power_pellet` | dangerous ghosts within Manhattan distance 6 of Pac-Man when the first power pellet was eaten (-1 if none was) |
| `ghosts_eaten`, `score_gain` | frightened ghosts eaten, and game points gained |
| `min_ghost_distance` | smallest Manhattan distance (tiles) to a dangerous ghost over the simulation (-1: no dangerous ghost) |
| `first_tile` | Pac-Man's tile after the first step |
| `end_tile` | Pac-Man's tile at the end (`None` when the simulation stopped at a lost life, game over or cleared level; the `end_` fields are then -1 or 0) |
| `end_danger_distance` | maze distance from the end tile to the nearest dangerous ghost |
| `end_pellet_distance`, `end_power_pellet_distance` | maze distance from the end tile to the nearest pellet, and to the nearest power pellet |
| `end_safe_tiles` | tiles within 10 steps of the end tile that Pac-Man reaches strictly before every dangerous ghost (escape room) |
| `end_pellets_remaining`, `end_isolated_pellets` | pellets left, and pellets with no pellet next to them (stranded), at the end |
| `isolated_pellets_start` | stranded pellets in the current state (compare with `end_isolated_pellets`) |
| `end_frightened_ghosts`, `end_frightened_ticks_left` | frightened ghosts at the end, and the longest frightened time left (game ticks) |

The simulation is exact for the continuation it uses, but the real game continues with whatever policy is in control after this one step, so a future that the continuation would ruin or rescue may play out differently.

## Predictive reply
**This is a PREDICTIVE capability.** In the `source` you return, do NOT write `def skill(state):`. Write `def score(state, outcome):` (required) and, optionally, `def applies(state):`, `HORIZON`, `CONTINUATION` and `PARAM_*` literals. The skeleton that simulates every legal action and plays the best-scored one is added automatically. Example of the format only (the logic is not a recommendation):

```json
{"name": "example_scoring", "description": "prefers futures that keep the most pellets close", "applicability": "always",
 "source": "HORIZON = 16\n\ndef score(state, outcome):\n    if outcome.game_over:\n        return None\n    return outcome.score_gain"}
```

## Predictive capabilities, plain outcomes
A predictive capability does not write `def skill(state):` itself. You write a **scoring function** that judges simulated futures; a fixed skeleton does the rest:

1. For every legal primitive action of the current state, the engine itself is copied (an exact snapshot) and the future is simulated: your action for one step, then a continuation policy for up to `HORIZON` steps in total. The real game is never touched.
2. Your `score(state, outcome)` is called once per legal action with that action's `outcome` record. Return a number (larger is better) or `None` (this action is unacceptable).
3. The capability plays the legal action with the highest score for ONE step (ties: the lower action id, NOOP first). If every score is `None`, the capability is not available in this state.

Optional module-level settings (literals before the functions):
- `HORIZON = 20`: steps simulated per action, an int from 1 to 60 (default 20). Longer sees further and costs more.
- `CONTINUATION = "controller"`: the policy after your first action: `"controller"` (walks to the nearest dot or power pellet, never steps within 2 tiles of a dangerous ghost; default), `"keep"` (no input: keeps heading, stops at walls) or `"hunt"` (walks toward the nearest frightened ghost while there is one, otherwise the controller).
- `def applies(state):` returning True or False: when False the capability is unavailable and nothing is simulated (cheaper). Default: always True.
- `PARAM_<NAME>`, `PARAM_<NAME>_MIN`, `PARAM_<NAME>_MAX` tunable parameters, exactly as for other skills.

`score` and `applies` may use every field of `state` and every helper of the skill API (for example `danger_distance(state, state.player.tile)`, `opposite(state.player.direction)`). Do not define `skill` or `predict`; they are provided.

**Outcome fields** (all ints or booleans; distances are maze steps unless stated; `-1` means "none" or "undefined"). These are direct measurements of the simulated game; combine them as you see fit:
| field | meaning |
|---|---|
| `action` | the first action this outcome is for |
| `steps` | steps actually simulated (fewer than the horizon when it stopped early) |
| `life_lost`, `death_step` | Pac-Man lost a life in the simulation, and at which step (0 = the first) |
| `game_over`, `level_cleared` | the simulation stopped because the game ended or the level was cleared |
| `pellets_eaten`, `first_pellet_step` | dots and power pellets eaten, and the step at which the first dot was eaten |
| `power_pellets_eaten`, `first_power_pellet_step` | power pellets eaten, and the step of the first one |
| `ghosts_eaten`, `score_gain` | frightened ghosts eaten, and game points gained |
| `min_ghost_distance` | smallest Manhattan distance (tiles) to a dangerous ghost over the simulation (-1: no dangerous ghost) |
| `first_tile` | Pac-Man's tile after the first step |
| `end_tile` | Pac-Man's tile at the end (`None` when the simulation stopped at a lost life, game over or cleared level; the `end_` fields are then -1 or 0) |
| `end_danger_distance` | maze distance from the end tile to the nearest dangerous ghost |
| `end_pellet_distance`, `end_power_pellet_distance` | maze distance from the end tile to the nearest pellet, and to the nearest power pellet |
| `end_pellets_remaining` | pellets left at the end |
| `end_frightened_ghosts`, `end_frightened_ticks_left` | frightened ghosts at the end, and the longest frightened time left (game ticks) |

The simulation is exact for the continuation it uses, but the real game continues with whatever policy is in control after this one step, so a future that the continuation would ruin or rescue may play out differently.

## Predictive capabilities (tie policy: abstain)
A predictive capability does not write `def skill(state):` itself. You write a **scoring function** that judges simulated futures; a fixed skeleton does the rest:

1. For every legal primitive action of the current state, the engine itself is copied (an exact snapshot) and the future is simulated: your action for one step, then a continuation policy for up to `HORIZON` steps in total. The real game is never touched.
2. Your `score(state, outcome)` is called once per legal action with that action's `outcome` record. Return a number (larger is better) or `None` (this action is unacceptable).
3. The capability plays the legal action with the highest score for ONE step. If two or more actions share the highest score, no action has an advantage: the capability returns None and is not available in this state, so the policy in control keeps acting (tie policy: abstain). A single best action is always played, NOOP included. If every score is `None`, the capability is not available either.

Optional module-level settings (literals before the functions):
- `HORIZON = 20`: steps simulated per action, an int from 1 to 60 (default 20). Longer sees further and costs more.
- `CONTINUATION = "controller"`: the policy after your first action: `"controller"` (walks to the nearest dot or power pellet, never steps within 2 tiles of a dangerous ghost; default), `"keep"` (no input: keeps heading, stops at walls) or `"hunt"` (walks toward the nearest frightened ghost while there is one, otherwise the controller).
- `def applies(state):` returning True or False: when False the capability is unavailable and nothing is simulated (cheaper). Default: always True.
- `PARAM_<NAME>`, `PARAM_<NAME>_MIN`, `PARAM_<NAME>_MAX` tunable parameters, exactly as for other skills.

`score` and `applies` may use every field of `state` and every helper of the skill API (for example `danger_distance(state, state.player.tile)`, `opposite(state.player.direction)`). Do not define `skill` or `predict`; they are provided.

**Outcome fields** (all ints or booleans; distances are maze steps unless stated; `-1` means "none" or "undefined"):
| field | meaning |
|---|---|
| `action` | the first action this outcome is for |
| `steps` | steps actually simulated (fewer than the horizon when it stopped early) |
| `life_lost`, `death_step` | Pac-Man lost a life in the simulation, and at which step (0 = the first) |
| `game_over`, `level_cleared` | the simulation stopped because the game ended or the level was cleared |
| `pellets_eaten`, `first_pellet_step` | dots and power pellets eaten, and the step at which the first dot was eaten |
| `power_pellets_eaten`, `first_power_pellet_step` | power pellets eaten, and the step of the first one |
| `dangerous_near_power_pellet` | dangerous ghosts within Manhattan distance 6 of Pac-Man when the first power pellet was eaten (-1 if none was) |
| `ghosts_eaten`, `score_gain` | frightened ghosts eaten, and game points gained |
| `min_ghost_distance` | smallest Manhattan distance (tiles) to a dangerous ghost over the simulation (-1: no dangerous ghost) |
| `first_tile` | Pac-Man's tile after the first step |
| `end_tile` | Pac-Man's tile at the end (`None` when the simulation stopped at a lost life, game over or cleared level; the `end_` fields are then -1 or 0) |
| `end_danger_distance` | maze distance from the end tile to the nearest dangerous ghost |
| `end_pellet_distance`, `end_power_pellet_distance` | maze distance from the end tile to the nearest pellet, and to the nearest power pellet |
| `end_safe_tiles` | tiles within 10 steps of the end tile that Pac-Man reaches strictly before every dangerous ghost (escape room) |
| `end_pellets_remaining`, `end_isolated_pellets` | pellets left, and pellets with no pellet next to them (stranded), at the end |
| `isolated_pellets_start` | stranded pellets in the current state (compare with `end_isolated_pellets`) |
| `end_frightened_ghosts`, `end_frightened_ticks_left` | frightened ghosts at the end, and the longest frightened time left (game ticks) |

The simulation is exact for the continuation it uses, but the real game continues with whatever policy is in control after this one step, so a future that the continuation would ruin or rescue may play out differently.

## Predictive reply (tie policy: abstain)
**This is a PREDICTIVE capability.** In the `source` you return, do NOT write `def skill(state):`. Write `def score(state, outcome):` (required) and, optionally, `def applies(state):`, `HORIZON`, `CONTINUATION` and `PARAM_*` literals. The skeleton that simulates every legal action and plays the best-scored one (none when two or more actions share the best score) is added automatically. Example of the format only (the logic is not a recommendation):

```json
{"name": "example_scoring", "description": "prefers futures that keep the most pellets close", "applicability": "always",
 "source": "HORIZON = 16\n\ndef score(state, outcome):\n    if outcome.game_over:\n        return None\n    return outcome.score_gain"}
```

## Predictive capabilities, plain outcomes (tie policy: abstain)
A predictive capability does not write `def skill(state):` itself. You write a **scoring function** that judges simulated futures; a fixed skeleton does the rest:

1. For every legal primitive action of the current state, the engine itself is copied (an exact snapshot) and the future is simulated: your action for one step, then a continuation policy for up to `HORIZON` steps in total. The real game is never touched.
2. Your `score(state, outcome)` is called once per legal action with that action's `outcome` record. Return a number (larger is better) or `None` (this action is unacceptable).
3. The capability plays the legal action with the highest score for ONE step. If two or more actions share the highest score, no action has an advantage: the capability returns None and is not available in this state, so the policy in control keeps acting (tie policy: abstain). A single best action is always played, NOOP included. If every score is `None`, the capability is not available either.

Optional module-level settings (literals before the functions):
- `HORIZON = 20`: steps simulated per action, an int from 1 to 60 (default 20). Longer sees further and costs more.
- `CONTINUATION = "controller"`: the policy after your first action: `"controller"` (walks to the nearest dot or power pellet, never steps within 2 tiles of a dangerous ghost; default), `"keep"` (no input: keeps heading, stops at walls) or `"hunt"` (walks toward the nearest frightened ghost while there is one, otherwise the controller).
- `def applies(state):` returning True or False: when False the capability is unavailable and nothing is simulated (cheaper). Default: always True.
- `PARAM_<NAME>`, `PARAM_<NAME>_MIN`, `PARAM_<NAME>_MAX` tunable parameters, exactly as for other skills.

`score` and `applies` may use every field of `state` and every helper of the skill API (for example `danger_distance(state, state.player.tile)`, `opposite(state.player.direction)`). Do not define `skill` or `predict`; they are provided.

**Outcome fields** (all ints or booleans; distances are maze steps unless stated; `-1` means "none" or "undefined"). These are direct measurements of the simulated game; combine them as you see fit:
| field | meaning |
|---|---|
| `action` | the first action this outcome is for |
| `steps` | steps actually simulated (fewer than the horizon when it stopped early) |
| `life_lost`, `death_step` | Pac-Man lost a life in the simulation, and at which step (0 = the first) |
| `game_over`, `level_cleared` | the simulation stopped because the game ended or the level was cleared |
| `pellets_eaten`, `first_pellet_step` | dots and power pellets eaten, and the step at which the first dot was eaten |
| `power_pellets_eaten`, `first_power_pellet_step` | power pellets eaten, and the step of the first one |
| `ghosts_eaten`, `score_gain` | frightened ghosts eaten, and game points gained |
| `min_ghost_distance` | smallest Manhattan distance (tiles) to a dangerous ghost over the simulation (-1: no dangerous ghost) |
| `first_tile` | Pac-Man's tile after the first step |
| `end_tile` | Pac-Man's tile at the end (`None` when the simulation stopped at a lost life, game over or cleared level; the `end_` fields are then -1 or 0) |
| `end_danger_distance` | maze distance from the end tile to the nearest dangerous ghost |
| `end_pellet_distance`, `end_power_pellet_distance` | maze distance from the end tile to the nearest pellet, and to the nearest power pellet |
| `end_pellets_remaining` | pellets left at the end |
| `end_frightened_ghosts`, `end_frightened_ticks_left` | frightened ghosts at the end, and the longest frightened time left (game ticks) |

The simulation is exact for the continuation it uses, but the real game continues with whatever policy is in control after this one step, so a future that the continuation would ruin or rescue may play out differently.

## Predictive reply (compact)
**Reply format.** In `source`, do NOT write `def skill(state):`. Write `def score(state, outcome):` (required) and optionally `def applies(state):`, `HORIZON`,
`CONTINUATION` and `PARAM_*` literals; the skeleton is added automatically. This example shows only the syntax and the JSON format. Its logic is a placeholder,
not a recommendation: as written every action scores the same, so it would never act.

```json
{"name": "example_format", "description": "placeholder that shows the reply format", "applicability": "always",
 "source": "HORIZON = 20\n\ndef applies(state):\n    return True\n\ndef score(state, outcome):\n    if outcome.life_lost:\n        return None\n    value = 0\n    return value"}
```
