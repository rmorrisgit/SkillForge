# Skill API for predictive capabilities (version 2, predictive-compact-v1)

A predictive capability is `score(state, outcome)` (and optionally `applies(state)`); the fixed skeleton calls it once per legal action and plays the best-scored action (see the predictive capability section). `state` is the read-only current game state described here; `outcome` is one simulated future (its fields are listed in the predictive capability section). Every helper below may be called from `score` and `applies`.

These sections are verbatim copies of docs/SKILL_API.md (Coordinates, Tile codes, The state, Helper functions, Language), pinned for this bundle.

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
- `state.maze.rows`, `.cols` are the numbers 31, 28, not lists. Read tiles as `state.tiles[y][x]` (`0 <= x < 28`, `0 <= y < 31`).
  `state.power_pellets` can be empty: test it before `[0]`.
- A search per dot exceeds the step limit. For many targets search ONCE: `nearest(state, source, targets)` or one `distance_map`.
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
