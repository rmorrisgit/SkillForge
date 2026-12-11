# Skill API (version 2)

Version 2 adds read-only engine timing facts (frightened time left, speeds, the scatter/chase clock). It is a strict superset of version 1: every
version 1 skill runs unchanged and gives the same answers.

A skill is one function, `def skill(state):`, that looks at the current Pac-Man game state and returns **one primitive
action id** or **`None`** (not applicable). One call stands for one environment step (4 game ticks). The function must be a
pure function of `state`: no memory between calls, no randomness, no I/O. The same state always gives the same answer.

## Actions
`NOOP=0` (keep going), `UP=1`, `DOWN=2`, `LEFT=3`, `RIGHT=4`. Return one of these ints, or `None`.
The action must be in `state.legal_actions` (the primitive action mask). When Pac-Man is stopped against a wall
(`state.player.blocked`), `NOOP` and directions that cannot be moved into are illegal; otherwise all five are legal.
An illegal action makes the skill unavailable for that state (and is a failed requirement during evaluation).

## Coordinates
Tiles are `(x, y)`: `x` = column 0..27 (right is +x), `y` = row 0..30 (down is +y). `state.tiles[y][x]` is the tile code.
Pixels: 8 per tile, origin at the top-left of the maze. A tile is walkable unless its code is `WALL` or `DOOR`.
**Tunnel**: the maze has one tunnel, on row 14. Moving `LEFT` from `x=0` arrives at `x=27` and `RIGHT` from `x=27` arrives at `x=0`;
`moves`, `neighbors`, `distance_map` and the other helpers know this. `state.maze.tunnel_rows` lists every row whose first and last
tile are both walkable. That is row 14 and also some empty margin rows beside the ghost house that no corridor reaches, so it has
more than one entry. Use the path helpers, not that list, to reason about the tunnel.
Pac-Man cannot enter wall tiles or the ghost-house `DOOR`.

## Tile codes
`EMPTY=0`, `WALL=1`, `DOT=2`, `POWER_PELLET=3`, `DOOR=4`.

## The state (read-only; assigning to it is an error)
| field | meaning |
|---|---|
| `state.tiles` | 31 rows of 28 tile codes |
| `state.maze.rows`, `.cols`, `.tunnel_rows` | 31, 28, rows whose first and last tile are walkable (see Coordinates) |
| `state.player.tile` | `(x, y)` |
| `state.player.pixel` | `(px, py)` |
| `state.player.offset` | `(dx, dy)` in -4..3 pixels from the tile centre |
| `state.player.direction` | action id of the current movement direction (`UP`..`RIGHT`) |
| `state.player.blocked` | True when stopped against a wall |
| `state.player.ticks_per_tile` | game ticks Pac-Man needs to walk one tile: 9.14 (each dot eaten adds 1 tick, each power pellet 3) |
| `state.ghosts` | 4 records (blinky, pinky, inky, clyde), each with `.name .index .tile .pixel .direction .mode .mode_name .frightened .dangerous .frightened_ticks_left .ticks_per_tile` |
| `state.pellets_remaining` | dots + power pellets left (244 at the start of a level) |
| `state.power_pellets` | tiles of the remaining power pellets |
| `state.stats` | `.score .lives .level .dots_eaten .fruit_active .ghosts_eaten_this_pellet` (0..4 eaten since the last power pellet) |
| `state.level` | `.number` (0-based level) and `.frightened_ticks` (see Timing fields: a per-level constant, not a countdown) |
| `state.time` | `.ticks .frame_skip .round_ticks .phase .phase_ticks_left` (see Timing fields) |
| `state.legal_actions` | tuple of allowed primitive action ids |

Ghost `.mode`: `GHOST_CHASE=1`, `GHOST_SCATTER=2` (**dangerous**: touching Pac-Man costs a life), `GHOST_FRIGHTENED=3`
(edible after a power pellet), `GHOST_EYES=4` (eaten, returning home, harmless), `GHOST_HOUSE=5`, `GHOST_LEAVE_HOUSE=6`,
`GHOST_ENTER_HOUSE=7` (harmless). `.dangerous` is True for modes 1 and 2. `.direction` is an action id.
Not available: ghost targets, ghost AI internals, the future, and anything not listed above.

### Timing fields (all in game ticks; 60 per second; one environment step is 4 ticks)
| field | lives on | meaning |
|---|---|---|
| `.frightened_ticks_left` | each **ghost record** | exact ticks until THIS ghost stops being frightened; 0 for a ghost that is not frightened (a ghost eaten while frightened is no longer frightened) |
| `.ticks_per_tile` | each ghost record, and `state.player` | nominal ticks to walk one tile in the current mode. Ghosts: 9.33 chasing or scattering, 16 frightened or in the tunnel, 5.33 as eyes. Pac-Man: 9.14. They are engine constants but ignore stalls (Pac-Man stops 1 tick per dot and 3 per power pellet) and turns |
| `.frightened_ticks` | `state.level` | how long ONE power pellet frightens ghosts on this level (a fixed total, for example 360 on level 0). It is **not** time remaining: remaining time is `frightened_ticks_left` on each ghost |
| `.round_ticks` | `state.time` | ticks on the scatter/chase clock since this life (or level) started |
| `.phase`, `.phase_ticks_left` | `state.time` | the mode the global clock asks for now (`GHOST_SCATTER` or `GHOST_CHASE`) and the ticks until it changes (`-1` once the last chase phase has begun). Individual ghosts can differ: frightened, eyes, in the house |

## How a skill is used
A skill never takes control by itself. Returning an action makes the skill **available** in that state, with that action; returning `None` makes it
unavailable there (that is how a skill says "not here").
- **In the agent the skill is built for (hybrid PPO)**, a learned policy chooses at every step between the five primitive actions and the skills that are
  available. A skill acts only when the policy selects it, and then plays its action for one primitive step; the policy decides again at the next step.
  Whether and when the skill is used is the policy's decision, learned from the game's reward.
- **In an evaluation**, the skill's action is applied wherever the skill is available, so that its effect can be measured against a reference: the
  handcrafted pathfinding controller (the global, specialist and controller-relative predictive evaluations), or a frozen trained PPO policy (the
  PPO-relative evaluations). The controller walks to the nearest dot or power pellet and never steps onto a tile within Manhattan distance 2 of a chasing
  or scattering ghost (`danger_tiles(state)`); a trained policy has no such rule. How many steps the skill's action is applied for depends on the
  evaluation (the evaluation guide in your instructions says).
Because a returned action is the step that is played whenever it is applied, it must be safe on its own. The evaluation guide in your instructions explains how the result is judged.

## Helper functions (all take `state` first; tiles are `(x, y)` tuples)
Helpers are plain functions, not methods: `maze_distance(state, a, b)`, never `state.maze_distance(a, b)`.
Keyword arguments are accepted only where listed: `avoid=` for `first_action` and `shortest_path`, `limit=` for
`distance_map`, `radius=` for `danger_tiles` and `is_danger_tile`, `key=` for `min`, `max`, `sorted`, `default=` for `min`
and `max`. Positional arguments work everywhere; any other keyword is a structural error that names the accepted ones.
- `moves(state, tile)` -> `((action, next_tile), ...)` for each walkable neighbour (order: up, down, left, right)
- `neighbors(state, tile)` -> tuple of walkable neighbour tiles
- `step(state, tile, action)` -> the tile reached by one move, or `None` if blocked (`NOOP` returns `tile`)
- `is_walkable(state, tile)`, `opposite(action)`, `action_between(state, a, b)` (adjacent tiles -> action or `None`)
- `distance_map(state, sources, limit=None)` -> 31x28 grid `d[y][x]` (row first) of walking distances from the nearest of `sources`
  (a tile or a tuple of tiles); `-1` = unreachable; `limit` is a non-negative int
- `maze_distance(state, a, b)` -> int or `None`
- `shortest_path(state, a, b, avoid=())` -> tuple of tiles or `None`; `first_action(state, a, b, avoid=())` -> action or `None`
- `nearest(state, source, targets)` -> `(tile, distance)` or `None`
- `find_tiles(state, code)` -> tuple of tiles with that code (for example `find_tiles(state, DOT)`)
- `manhattan(a, b)`
- `danger_tiles(state, radius=2)` -> sorted tuple of walkable tiles within Manhattan distance `radius` (0..10) of a dangerous
  ghost; at radius 2 this is exactly the set the pathfinding controller refuses to enter
- `is_danger_tile(state, tile, radius=2)` -> bool, the same rule for one tile
- `danger_distance(state, tile)` -> maze distance from `tile` to the nearest dangerous ghost, or `None` if none is reachable

`avoid` tiles are never entered, except that the start tile may be in `avoid`; if the target is in `avoid` (or every path
to it crosses `avoid`), `first_action` and `shortest_path` return `None`.
These are building blocks. They report facts and do not choose a strategy for you.

### Ghost records are not tiles
`state.ghosts` holds records, and every helper that takes a tile needs the `(x, y)` tuple, which is the record's `.tile`.
Passing a record (or a list of records) to `nearest`, `maze_distance`, `first_action`, `distance_map` and the like is a
runtime error (`bad_argument`) and the skill is unavailable in that state.
```python
# wrong: a list of ghost records, and a record as a tile argument
frightened = [g for g in state.ghosts if g.frightened]
found = nearest(state, state.player.tile, frightened)          # bad_argument: targets must be tiles
d = maze_distance(state, state.player.tile, frightened[0])     # bad_argument: b must be a tile

# right: take the .tile of each ghost
tiles = [g.tile for g in state.ghosts if g.frightened]
found = nearest(state, state.player.tile, tiles)                # (tile, distance) or None
d = maze_distance(state, state.player.tile, tiles[0]) if tiles else None
```
`nearest` returns `(tile, distance)`, so use `found[0]` for the tile and `found[1]` for the distance.

### Common mistakes (each one has failed real candidates)
- Calling a helper as a method (`state.maze_distance(...)`): runtime error `no field 'maze_distance'`.
- Looking for a ghost field on the wrong object: `frightened_ticks_left` and `ticks_per_tile` belong to a ghost record (and `ticks_per_tile` to `state.player`);
  `state.level` has only `number` and `frightened_ticks`.
- `avoid=` takes a tuple of tiles (for example `avoid=danger_tiles(state)`), not a bool or a single number.
- `distance_map(...)` returns `d[y][x]`, row first, and `-1` for unreachable tiles: test `d[y][x] < 0` before comparing or subtracting.
- `maze_distance`, `shortest_path`, `first_action`, `step`, `nearest` and `danger_distance` can return `None`: check `is None` before ordering, arithmetic or indexing
  (`cannot order NoneType and int` is a runtime error). `min(..., default=...)` is available for empty sequences.
- Only the keyword arguments listed above exist; there is no `next()`, no import, no f-string, no `print`.
- Return an int action from `state.legal_actions`, or `None`. Any other value is an error.

## Language
A restricted subset of Python, **interpreted** (never executed as real Python):
- allowed: `def`, `return`, `if/elif/else`, `for`, `while`, `break`, `continue`, `pass`, assignments (names, tuple
  unpacking, `x[i] = v` on local lists/dicts), `+ - * / // %`, comparisons, `and or not`, `x if c else y`, list/tuple/set/dict
  displays, list comprehensions, generator expressions, `lambda`, slicing, `in`, `is None`.
- methods: `list.append/pop/extend/index`, `set.add/discard`, `dict.get/keys/values/items`.
- built-ins: `abs min max sorted len range sum any all tuple list set dict int float bool enumerate zip reversed`;
  `min`, `max` and `sorted` accept `key=` and `min`/`max` accept `default=`. Ties pick the first element.
- keyword arguments: only those listed under "Helper functions"; your own functions take positional arguments only.
- module level: only constants (literals) and `def`s. Type annotations are ignored.
- **not available**: imports, classes, nested functions, try/except, raise, with, global/nonlocal, `**`, bit operations,
  f-strings, `print`, `open`, `eval`, names and attributes starting with `_` (a bare `_` is fine as a throwaway variable), string methods, recursion deeper than 12 calls.
- limits per call: 20,000 interpreter steps (helpers charge for the maze nodes they visit), containers up to 5,000
  elements, integers up to 10^12. Exceeding a limit is a runtime error and fails the candidate.
- sets and dicts accept only numbers, booleans, `None` and tuples of those as members/keys.

## Syntax examples (fragments that show what the names return; they are not skills and say nothing about what to do)
Each fragment is the body of a `skill(state)` function. They are checked to run without errors.
```python example
# reading plain fields
x, y = state.player.tile
lives = state.stats.lives
names = [g.name for g in state.ghosts if g.dangerous]
```
```python example
# the walkable neighbours of a tile, with the action that reaches each
for action, tile in moves(state, state.player.tile):
    kind = state.tiles[tile[1]][tile[0]]          # a tile code such as DOT or EMPTY
```
```python example
# a grid of walking distances from some tiles; row first, -1 means unreachable
sources = tuple(g.tile for g in state.ghosts if g.dangerous)
if sources:
    grid = distance_map(state, sources, 12)
    here = state.player.tile
    value = grid[here[1]][here[0]]
```
```python example
# helpers that can return None, and how to test it
target = (1, 1)
path = shortest_path(state, state.player.tile, target)
if path is not None:
    length = len(path) - 1
```
```python example
# collecting tiles by code, and a nearest-of-several query
pills = find_tiles(state, POWER_PELLET)
found = nearest(state, state.player.tile, pills)
if found is not None:
    tile, distance = found
```
```python example
# the timing fields live on ghost records, on state.time and on state.level
left = [g.frightened_ticks_left for g in state.ghosts]
until_change = state.time.phase_ticks_left
level_total = state.level.frightened_ticks
```
```python example
# legal actions and returning None for "not applicable"
options = [a for a in state.legal_actions if a != NOOP]
if not options:
    return None
```
```python example
# a set of tiles used with `in`, and an action chosen from a list of candidates
unsafe = set(danger_tiles(state, 3))
safe_moves = [a for a, t in moves(state, state.player.tile) if t not in unsafe]
```
