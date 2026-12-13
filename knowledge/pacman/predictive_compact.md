# Compact predictive knowledge (KP5, predictive-compact-v1)

Only what a predictive capability needs: its format, the simulated outcome, how it is evaluated and how it is executed. It describes the game, the API and the
evaluation; it says nothing about which strategy is good. Every statement here is about how the system works, not about what to do.

## Predictive evaluation
**What decides.** The evaluator is deterministic code and the only authority on acceptance. Nobody's opinion changes a verdict. A pass is evidence about the
situations that were tested; it does not prove that the capability will help a policy that learns when to select it.

**Stages** (a failure stops the candidate):
1. *Structural*: only the documented language and names; `score(state, outcome)` is required.
2. *Development*: on development states the capability must run without errors in every state, return only legal actions, be deterministic, stay within the cost
   limit, act on enough of the objective's situation (coverage), not return the same action almost everywhere (non-degenerate), and improve the objective's metric
   as the protocol below measures it. The metric is computed by the evaluator from simulated futures; it is not a field of the state or of an outcome.
3. *Against trained PPO* (development): from identical game states the capability acts, then a frozen PPO policy plays on, compared with that policy alone.
4. *Held-out and confirmatory*: the same checks on games you never see. You are told only PASS or FAIL for them.

**Reading a report.** Each line is PASS or FAIL with the measured and the required value. Fix the FAIL lines and keep the PASS lines passing. A *lower bound* is
a one-sided 95% bound from resampling whole games; when the mean passes but the lower bound does not, the evidence is not strong enough yet.

**Execution.** Where the capability returns an action it is available; `None` means "not available here" and, during an option, ends the option. How many
consecutive steps it keeps control is set by the protocol below.

## Predictive capability
You do not write `def skill(state):`. You write a **scoring function** over simulated futures; a fixed skeleton does the rest:

1. For every legal primitive action (`NOOP=0` keeps the current heading, `UP=1`, `DOWN=2`, `LEFT=3`, `RIGHT=4`) the engine is copied from an exact snapshot and the
   future is simulated: that action for ONE step, then the continuation policy for the rest of `HORIZON` steps. The real game is never touched.
2. `score(state, outcome)` is called once per legal action with that action's outcome. It returns a number (larger is better) or `None` (this action is not acceptable).
3. The legal action with the highest score is played for one step (ties: the lower action id, NOOP first). If every score is `None`, the capability is not available
   in this state.

Facts that follow from this:
- After the first step every action's future is played by the same continuation policy, so futures that differ only in their first step can end with equal
  outcome values; equal scores are ties.
- `outcome.life_lost` is true when ANY life is lost in the simulated future; `outcome.game_over` only when the last life is lost. A future can lose a life without
  ending the game.
- Values read only from `state` are the same for every action, so they cannot change which action scores highest; they can only shift every score equally.
- Only outcome fields that can differ between the actions rank them; a score that is constant (or `None`) whenever nothing happens within the horizon
  ties in most states. Larger must mean better: negate a distance or step count you want small.
- A capability that returns the same action in more than 90% of the states where it acts is rejected as degenerate.

Optional module-level settings (literals before the functions):
- `HORIZON = 20`: steps simulated per action, an int from 1 to 60 (default 20).
- `CONTINUATION = "controller"`: the policy after the first step: `"controller"` (walks to the nearest dot or power pellet, never steps within 2 tiles of a
  dangerous ghost; default), `"keep"` (no input: keeps heading, stops at walls) or `"hunt"` (walks toward the nearest frightened ghost while there is one,
  otherwise the controller).
- `def applies(state):` returning True or False: when False the capability is unavailable and nothing is simulated. Default: always True.
- `PARAM_<NAME>`, `PARAM_<NAME>_MIN`, `PARAM_<NAME>_MAX` literals: optional tunable numbers (MIN < MAX, MIN <= default <= MAX), each used in a calculation that
  decides the result.

`score` and `applies` may use every field of `state` and every helper of the API. Do not define `skill` or `predict`; they are provided.

**Outcome fields** (ints or booleans; distances are maze steps unless stated; `-1` means "none" or "undefined"):
| field | meaning |
|---|---|
| `action` | the first action this outcome is for |
| `steps` | steps actually simulated (fewer than the horizon when it stopped early) |
| `life_lost`, `death_step` | a life was lost in the simulation, and at which step (0 = the first) |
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

The simulation is exact for its continuation, but the real game continues with whatever policy is in control after this step.

## Predictive capability (tie policy: abstain)
You do not write `def skill(state):`. You write a **scoring function** over simulated futures; a fixed skeleton does the rest:

1. For every legal primitive action (`NOOP=0` keeps the current heading, `UP=1`, `DOWN=2`, `LEFT=3`, `RIGHT=4`) the engine is copied from an exact snapshot and the
   future is simulated: that action for ONE step, then the continuation policy for the rest of `HORIZON` steps. The real game is never touched.
2. `score(state, outcome)` is called once per legal action with that action's outcome. It returns a number (larger is better) or `None` (this action is not acceptable).
3. The legal action with the highest score is played for one step. If two or more actions share the highest score, no action has an advantage: the capability
   returns None and is not available in this state, so the policy in control keeps acting (tie policy: abstain). A single best action is always played, NOOP
   included. If every score is `None`, the capability is not available either.

Facts that follow from this:
- After the first step every action's future is played by the same continuation policy, so futures that differ only in their first step can end with equal
  outcome values; equal scores are ties, and a tie means the capability is not available.
- `outcome.life_lost` is true when ANY life is lost in the simulated future; `outcome.game_over` only when the last life is lost. A future can lose a life without
  ending the game.
- Values read only from `state` are the same for every action, so they cannot change which action scores highest; they can only shift every score equally.
- Only outcome fields that can differ between the actions rank them; a score that is constant (or `None`) whenever nothing happens within the horizon
  ties in most states. Larger must mean better: negate a distance or step count you want small.
- A capability that returns the same action in more than 90% of the states where it acts is rejected as degenerate.

Optional module-level settings (literals before the functions):
- `HORIZON = 20`: steps simulated per action, an int from 1 to 60 (default 20).
- `CONTINUATION = "controller"`: the policy after the first step: `"controller"` (walks to the nearest dot or power pellet, never steps within 2 tiles of a
  dangerous ghost; default), `"keep"` (no input: keeps heading, stops at walls) or `"hunt"` (walks toward the nearest frightened ghost while there is one,
  otherwise the controller).
- `def applies(state):` returning True or False: when False the capability is unavailable and nothing is simulated. Default: always True.
- `PARAM_<NAME>`, `PARAM_<NAME>_MIN`, `PARAM_<NAME>_MAX` literals: optional tunable numbers (MIN < MAX, MIN <= default <= MAX), each used in a calculation that
  decides the result.

`score` and `applies` may use every field of `state` and every helper of the API. Do not define `skill` or `predict`; they are provided.

**Outcome fields** (ints or booleans; distances are maze steps unless stated; `-1` means "none" or "undefined"):
| field | meaning |
|---|---|
| `action` | the first action this outcome is for |
| `steps` | steps actually simulated (fewer than the horizon when it stopped early) |
| `life_lost`, `death_step` | a life was lost in the simulation, and at which step (0 = the first) |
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

The simulation is exact for its continuation, but the real game continues with whatever policy is in control after this step.

## Predictive capability (tie policy: abstain v2)
You do not write `def skill(state):`. You write a **scoring function** over simulated futures; a fixed skeleton does the rest:

1. For every legal primitive action (`NOOP=0` keeps the current heading, `UP=1`, `DOWN=2`, `LEFT=3`, `RIGHT=4`) the engine is copied from an exact snapshot and the
   future is simulated: that action for ONE step, then the continuation policy for the rest of `HORIZON` steps. The real game is never touched.
2. `score(state, outcome)` is called once per legal action with that action's outcome. It returns a number (larger is better) or `None` (this action is not acceptable).
3. The legal action with the highest score is played for one step. Actions whose simulated futures are verified identical (for example NOOP and the current
   heading) count as ONE option. If two or more different futures share the highest score, the capability returns None and the policy in control keeps
   acting (tie policy: abstain v2). If every score is `None`, the capability is not available either.

Facts that follow from this:
- After the first step every action's future is played by the same continuation policy, so different futures can end with equal outcome values; equal
  scores of different futures are ties, and a tie means the capability is not available.
- `outcome.life_lost` is true when ANY life is lost in the simulated future; `outcome.game_over` only when the last life is lost. A future can lose a life without
  ending the game.
- Values read only from `state` are the same for every action, so they cannot change which action scores highest; they can only shift every score equally.
- Only outcome fields that can differ between the actions rank them; a score that is constant (or `None`) whenever nothing happens within the horizon
  ties in most states. Larger must mean better: negate a distance or step count you want small.
- A capability that returns the same action in more than 90% of the states where it acts is rejected as degenerate.

Optional module-level settings (literals before the functions):
- `HORIZON = 20`: steps simulated per action, an int from 1 to 60 (default 20).
- `CONTINUATION = "controller"`: the policy after the first step: `"controller"` (walks to the nearest dot or power pellet, never steps within 2 tiles of a
  dangerous ghost; default), `"keep"` (no input: keeps heading, stops at walls) or `"hunt"` (walks toward the nearest frightened ghost while there is one,
  otherwise the controller).
- `def applies(state):` returning True or False: when False the capability is unavailable and nothing is simulated. Default: always True.
- `PARAM_<NAME>`, `PARAM_<NAME>_MIN`, `PARAM_<NAME>_MAX` literals: optional tunable numbers (MIN < MAX, MIN <= default <= MAX), each used in a calculation that
  decides the result.

`score` and `applies` may use every field of `state` and every helper of the API. Do not define `skill` or `predict`; they are provided.

**Outcome fields** (ints or booleans; distances are maze steps unless stated; `-1` means "none" or "undefined"):
| field | meaning |
|---|---|
| `action` | the first action this outcome is for |
| `steps` | steps actually simulated (fewer than the horizon when it stopped early) |
| `life_lost`, `death_step` | a life was lost in the simulation, and at which step (0 = the first) |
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

The simulation is exact for its continuation, but the real game continues with whatever policy is in control after this step.
