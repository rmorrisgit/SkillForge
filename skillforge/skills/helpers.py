"""Names a skill can use: constants, a few Python built-ins and the maze helpers.

Everything here is a pure function of its arguments (tuples, numbers, the read-only state). Helpers cannot reach the
environment, the filesystem or the library, cannot keep state between calls, and charge the interpreter for the work
they do (one step per maze node visited), so calling them cannot get around the step budget. They validate every
argument before use: a skill passing a malformed tile gets a bad_argument error, not a Python exception."""
import ast
import functools

from skillforge.skills.api import N_PRIMITIVE, StateHost
from skillforge.skills.lang import Interpreter, Rec, SkillRuntimeError, builtin, MAX_RANGE, _hashable
from skillforge.skills.maze import (COLS, DOOR, DOWN, LEFT, MOVE_ACTIONS, NOOP, PILL, RIGHT, ROWS, UP, WALL,
                                   DOT, step_tile, to_index, to_tile)

_OPPOSITE = {NOOP: NOOP, UP: DOWN, DOWN: UP, LEFT: RIGHT, RIGHT: LEFT}
_LT = ast.Lt()


def _state(s):
    if not isinstance(s, Rec) or not isinstance(s._host, StateHost):
        raise SkillRuntimeError("bad_argument", "first argument must be the state")
    return s._host.graph


def _is_tile(v):
    return isinstance(v, tuple) and len(v) == 2 and all(type(c) is int for c in v) and 0 <= v[0] < COLS and 0 <= v[1] < ROWS


def _describe(v):
    """What a rejected argument was, in terms a skill author can act on (shown in runtime-error feedback)."""
    if isinstance(v, Rec):
        if "tile" in v._fields:
            return "a record (such as a ghost or the player) instead of a tile; pass its .tile field"
        return "a state record with fields " + ", ".join(sorted(v._fields))
    if isinstance(v, (tuple, list)):
        kind = type(v).__name__
        if not v:
            return f"an empty {kind}"
        bad = next((t for t in v if not _is_tile(t)), None)
        if bad is None:
            return f"a {kind} of {len(v)} tiles (too many)"
        return f"a {kind} whose item {v.index(bad)} is not a tile: " + _describe(bad)       # no length: one mistake, one message
    if v is None:
        return "None"
    text = repr(v)
    return f"{type(v).__name__} {text if len(text) <= 40 else text[:37] + '...'}"


def _tile(v, arg="tile"):
    if not _is_tile(v):
        raise SkillRuntimeError("bad_argument", f"argument '{arg}' expected a tile (x, y) with 0 <= x < {COLS} and 0 <= y < {ROWS}, got {_describe(v)}")
    return v


def _tiles(v, arg="tiles"):
    """A tile or a tuple/list of tiles -> list of tiles."""
    if _is_tile(v):
        return [v]
    if isinstance(v, (tuple, list)) and len(v) <= ROWS * COLS and all(_is_tile(t) for t in v):
        return list(v)
    raise SkillRuntimeError("bad_argument", f"argument '{arg}' expected a tile (x, y) or a tuple/list of tiles, got {_describe(v)}")

def _action(v):
    if type(v) is not int or not 0 <= v < N_PRIMITIVE:
        raise SkillRuntimeError("bad_argument", f"argument 'action' expected an action id 0..4, got {_describe(v)}")
    return v


# ---- maze helpers ------------------------------------------------------------------------------------------------

@builtin
def is_walkable(it, state, tile):
    g = _state(state)
    x, y = _tile(tile)
    return g.walkable(x, y)


@builtin
def moves(it, state, tile):
    """((action, next_tile), ...) for every walkable neighbour of `tile`, in the order up, down, left, right."""
    g = _state(state)
    it.charge(2)
    return tuple((a, to_tile(n)) for a, n in g.moves[to_index(_tile(tile))])


@builtin
def neighbors(it, state, tile):
    g = _state(state)
    it.charge(2)
    return tuple(to_tile(n) for n in g.adjacency[to_index(_tile(tile))])


@builtin
def step(it, state, tile, action):
    """The tile reached by moving one tile in `action` from `tile`, or None when a wall (or door) blocks it.
    NOOP returns `tile` itself."""
    g = _state(state)
    x, y = _tile(tile)
    a = _action(action)
    if a == NOOP:
        return (x, y)
    nx, ny = step_tile(x, y, a)
    if 0 <= ny < ROWS:
        for act, n in g.moves[y * COLS + x]:
            if act == a:
                return to_tile(n)
    return None


@builtin
def opposite(it, action):
    return _OPPOSITE[_action(action)]


@builtin
def action_between(it, state, a, b):
    """The action that moves from tile `a` to the adjacent tile `b`, or None when they are not adjacent."""
    g = _state(state)
    a, b = _tile(a, "a"), _tile(b, "b")
    for act, n in g.moves[to_index(a)]:
        if n == to_index(b):
            return act
    return None


@builtin
def distance_map(it, state, sources, limit=None):
    """Maze distances (in tiles) from the nearest of `sources` (a tile or a tuple of tiles) to every tile, as 31 rows
    of 28 numbers indexed [y][x]; -1 where unreachable. `limit` stops the search at that distance."""
    g = _state(state)
    src = _tiles(sources, "sources")
    if limit is not None and (type(limit) is not int or limit < 0):
        raise SkillRuntimeError("bad_argument", "limit must be a non-negative integer")
    dist, visited = g.bfs([to_index(t) for t in src], limit)
    it.charge(visited + 1)
    it._grow(ROWS * COLS)
    return tuple(tuple(dist[y * COLS:(y + 1) * COLS]) for y in range(ROWS))


@builtin
def maze_distance(it, state, a, b):
    """Shortest walking distance in tiles from `a` to `b` (tunnel included), or None when unreachable."""
    g = _state(state)
    a, b = _tile(a, "a"), _tile(b, "b")
    dist, visited = g.bfs([to_index(a)])
    it.charge(visited + 1)
    d = dist[to_index(b)]
    return None if d < 0 else d


@builtin
def shortest_path(it, state, a, b, avoid=()):
    """Tiles from `a` to `b` inclusive along a shortest path that does not enter any tile in `avoid`, or None."""
    g = _state(state)
    a, b = _tile(a, "a"), _tile(b, "b")
    avoid_idx = [to_index(t) for t in _tiles(avoid, "avoid")] if avoid else []
    it.charge(ROWS * COLS // 4)
    p = g.path(to_index(a), to_index(b), avoid_idx)
    return None if p is None else tuple(to_tile(n) for n in p)


@builtin
def first_action(it, state, a, b, avoid=()):
    """The action for the first step of shortest_path(state, a, b, avoid); None when there is no path or a == b."""
    g = _state(state)
    a, b = _tile(a, "a"), _tile(b, "b")
    avoid_idx = [to_index(t) for t in _tiles(avoid, "avoid")] if avoid else []
    it.charge(ROWS * COLS // 4)
    p = g.path(to_index(a), to_index(b), avoid_idx)
    if p is None or len(p) < 2:
        return None
    for act, n in g.moves[p[0]]:
        if n == p[1]:
            return act
    return None


@builtin
def nearest(it, state, source, targets):
    """(tile, distance) of the closest of `targets` by maze distance from `source`; None when none is reachable.
    Ties go to the first target in the given order."""
    g = _state(state)
    source = _tile(source, "source")
    dist, visited = g.bfs([to_index(source)])
    it.charge(visited + len(_tiles(targets, "targets")) + 1)
    best = None
    for t in _tiles(targets, "targets"):
        d = dist[to_index(t)]
        if d >= 0 and (best is None or d < best[1]):
            best = (t, d)
    return best


@builtin
def find_tiles(it, state, code):
    """All tiles whose code is `code` (EMPTY, WALL, DOT, POWER_PELLET, DOOR), in row-major order."""
    _state(state)
    if type(code) is not int:
        raise SkillRuntimeError("bad_argument", "tile code must be an int")
    it.charge(ROWS)
    return tuple((x, y) for y, row in enumerate(state.get("tiles")) for x, c in enumerate(row) if c == code)


# ---- danger information (the pathfinding controller's own ghost-avoidance rule, exposed as data) ------------------
# The pathfinding controller (pacman_gym ph_bfs_dir / ph_ghost_danger) never steps onto a tile within Manhattan
# distance 2 of a chasing or scattering ghost's tile. These helpers report the same facts; they choose nothing.
BASELINE_DANGER_RADIUS = 2
MAX_DANGER_RADIUS = 10


def _dangerous_tiles(state):
    return [g.get("tile") for g in state.get("ghosts") if g.get("dangerous")]


def _radius(r):
    if type(r) is not int or not 0 <= r <= MAX_DANGER_RADIUS:
        raise SkillRuntimeError("bad_argument", f"argument 'radius' expected an int 0..{MAX_DANGER_RADIUS}, got {_describe(r)}")
    return r


@builtin
def danger_tiles(it, state, radius=BASELINE_DANGER_RADIUS):
    """Walkable tiles within Manhattan distance `radius` of a dangerous (chasing or scattering) ghost, sorted.
    radius 2 is exactly the set the pathfinding controller refuses to enter. Usable as `avoid` for first_action."""
    g = _state(state)
    r = _radius(radius)
    out = set()
    for gx, gy in _dangerous_tiles(state):
        for dy in range(-r, r + 1):
            span = r - abs(dy)
            for dx in range(-span, span + 1):
                x, y = gx + dx, gy + dy
                if g.walkable(x, y):
                    out.add((x, y))
    it.charge(len(out) + 1)
    it._grow(len(out))
    return tuple(sorted(out, key=lambda t: (t[1], t[0])))


@builtin
def is_danger_tile(it, state, tile, radius=BASELINE_DANGER_RADIUS):
    """True when `tile` is within Manhattan distance `radius` of a dangerous ghost (the controller's rule at radius 2)."""
    _state(state)
    x, y = _tile(tile)
    r = _radius(radius)
    it.charge(4)
    return any(abs(gx - x) + abs(gy - y) <= r for gx, gy in _dangerous_tiles(state))


@builtin
def danger_distance(it, state, tile):
    """Maze distance in tiles from `tile` to the nearest dangerous ghost, or None when no dangerous ghost is reachable."""
    g = _state(state)
    t = _tile(tile)
    sources = _dangerous_tiles(state)
    if not sources:
        return None
    host = state._host
    t_idx = to_index(t)
    # Fast exact path when a predictive SimContext is attached (distance_table is already cached for this maze layout):
    # avoids running a full 300-node Python BFS on every step while preserving exact distances and exact BFS step charge.
    if host.sim is not None:
        from skillforge.predictive.simulator import distance_table
        src_idx = [to_index(s) for s in sources]
        visited = g.bfs_visited(src_idx)
        it.charge(visited + 1)
        table = distance_table(g.blocked)
        best = -1
        for s in src_idx:
            if not g.blocked[s]:
                d = int(table[s, t_idx])
                if d >= 0 and (best < 0 or d < best):
                    best = d
        return None if best < 0 else best
    cached = host._danger_bfs
    if cached is None:
        cached = g.bfs([to_index(s) for s in sources])
        host._danger_bfs = cached
    dist, visited = cached
    it.charge(visited + 1)
    d = dist[t_idx]
    return None if d < 0 else d


@builtin
def manhattan(it, a, b):
    a, b = _tile(a, "a"), _tile(b, "b")
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


# ---- Python built-ins --------------------------------------------------------------------------------------------

def _lt(a, b):
    return Interpreter.compare(_LT, a, b)


def _items(it, args):
    if len(args) == 1:
        return list(it.iterate(args[0]))
    return list(args)


@builtin
def _abs(it, x):
    if not isinstance(x, (int, float)):
        raise SkillRuntimeError("type", "abs() needs a number")
    return abs(x)


# Version of the built-in functions' behaviour, recorded in run.json (generation_pipeline.builtins); it is not part of any hash.
#   builtins-v1  min()/max() of an empty sequence raised even with an explicit default=None (the default was taken as absent)
#   builtins-v2  an explicit default= is returned for an empty sequence whatever its value, None included (Python semantics)
BUILTINS_VERSION = "builtins-v2"
_NO_DEFAULT = object()        # min()/max() called without default=


def _extreme(it, args, key, default, want_less):
    items = _items(it, args)
    it.charge(len(items))
    if not items:
        if default is not _NO_DEFAULT:
            return default
        raise SkillRuntimeError("bad_argument", "min()/max() of an empty sequence (pass default=...)")
    keys = [it.call(key, [x]) for x in items] if key is not None else items
    best = 0
    for i in range(1, len(items)):
        if (_lt(keys[i], keys[best]) if want_less else _lt(keys[best], keys[i])):
            best = i                                     # ties keep the first element, so results are deterministic
    return items[best]


@builtin
def _min(it, *args, key=None, default=_NO_DEFAULT):
    return _extreme(it, args, key, default, True)


@builtin
def _max(it, *args, key=None, default=_NO_DEFAULT):
    return _extreme(it, args, key, default, False)


@builtin
def _sorted(it, iterable, key=None):
    items = list(it.iterate(iterable))
    it.charge(len(items) * 4)
    keys = [it.call(key, [x]) for x in items] if key is not None else items
    try:
        order = sorted(range(len(items)), key=lambda i: keys[i])
    except TypeError:
        raise SkillRuntimeError("type", "sorted() values are not comparable")
    return [items[i] for i in order]


@builtin
def _len(it, x):
    if isinstance(x, (tuple, list, set, dict, str, range)):
        return len(x)
    raise SkillRuntimeError("type", "len() needs a sequence, set, dict or string")


@builtin
def _range(it, *args):
    if not 1 <= len(args) <= 3 or any(type(a) is not int for a in args):
        raise SkillRuntimeError("type", "range() takes 1 to 3 integers")
    r = range(*args)
    if len(r) > MAX_RANGE:
        raise SkillRuntimeError("memory", "range too long")
    return r


@builtin
def _sum(it, iterable, start=0):
    total = start
    for v in it.iterate(iterable):
        it.charge()
        if not isinstance(v, (int, float)):
            raise SkillRuntimeError("type", "sum() needs numbers")
        total += v
    return it._num(total)


@builtin
def _any(it, iterable):
    return any(it.iterate(iterable))


@builtin
def _all(it, iterable):
    return all(it.iterate(iterable))


@builtin
def _tuple(it, iterable=()):
    out = tuple(it.iterate(iterable))
    it._grow(len(out))
    return out


@builtin
def _list(it, iterable=()):
    out = list(it.iterate(iterable))
    it._grow(len(out))
    return out


@builtin
def _set(it, iterable=()):
    items = list(it.iterate(iterable))
    if not all(_hashable(i) for i in items):
        raise SkillRuntimeError("type", "set members must be numbers, booleans, None or tuples of those")
    it._grow(len(items))
    return set(items)


@builtin
def _dict(it, pairs=()):
    out = {}
    for p in it.iterate(pairs):
        if not (isinstance(p, tuple) and len(p) == 2 and _hashable(p[0])):
            raise SkillRuntimeError("type", "dict() takes (key, value) pairs with number/tuple keys")
        out[p[0]] = p[1]
    it._grow(len(out))
    return out


@builtin
def _int(it, x):
    if isinstance(x, (int, float)):
        return it._num(int(x))
    raise SkillRuntimeError("type", "int() needs a number")


@builtin
def _float(it, x):
    if isinstance(x, (int, float)):
        return it._num(float(x))
    raise SkillRuntimeError("type", "float() needs a number")


@builtin
def _bool(it, x):
    return bool(x)


@builtin
def _enumerate(it, iterable, start=0):
    out = tuple((i + start, v) for i, v in enumerate(it.iterate(iterable)))
    it._grow(len(out))
    return out


@builtin
def _zip(it, *iterables):
    out = tuple(zip(*(it.iterate(i) for i in iterables)))
    it._grow(len(out))
    return out


@builtin
def _reversed(it, iterable):
    out = tuple(reversed(list(it.iterate(iterable))))
    it._grow(len(out))
    return out


def _diagnosed(fn):
    """Name the helper in every bad_argument error it raises (e.g. `nearest(): argument 'targets' expected ...`)."""
    @functools.wraps(fn)
    def wrapper(it, *args, **kwargs):
        try:
            return fn(it, *args, **kwargs)
        except SkillRuntimeError as e:
            if e.kind == "bad_argument" and not e.message.startswith(fn.__name__ + "()"):
                raise SkillRuntimeError("bad_argument", f"{fn.__name__}(): {e.message}") from None
            raise
    wrapper._skill_builtin = True
    return wrapper

CONSTANTS = {
    "NOOP": NOOP, "UP": UP, "DOWN": DOWN, "LEFT": LEFT, "RIGHT": RIGHT, "MOVE_ACTIONS": MOVE_ACTIONS,
    "EMPTY": 0, "WALL": WALL, "DOT": DOT, "POWER_PELLET": PILL, "DOOR": DOOR,
    "GHOST_CHASE": 1, "GHOST_SCATTER": 2, "GHOST_FRIGHTENED": 3, "GHOST_EYES": 4, "GHOST_HOUSE": 5,
    "GHOST_LEAVE_HOUSE": 6, "GHOST_ENTER_HOUSE": 7, "ROWS": ROWS, "COLS": COLS,
    "True": True, "False": False, "None": None,
}
_BUILTIN_FUNCS = {
    "abs": _abs, "min": _min, "max": _max, "sorted": _sorted, "len": _len, "range": _range, "sum": _sum, "any": _any,
    "all": _all, "tuple": _tuple, "list": _list, "set": _set, "dict": _dict, "int": _int, "float": _float,
    "bool": _bool, "enumerate": _enumerate, "zip": _zip, "reversed": _reversed,
}
HELPERS = {f.__name__: _diagnosed(f) for f in (is_walkable, moves, neighbors, step, opposite, action_between, distance_map,
                                    maze_distance, shortest_path, first_action, nearest, find_tiles, manhattan,
                                    danger_tiles, is_danger_tile, danger_distance)}
BUILTINS = {**CONSTANTS, **_BUILTIN_FUNCS, **HELPERS}
KNOWN_NAMES = frozenset(BUILTINS)
