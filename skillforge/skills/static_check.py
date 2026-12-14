"""Static checks of capability code against the documented skill API (static-check-v2; VERSION below). No code is run; nothing is rewritten.

compile_skill (skills/lang.py) already rejects what the restricted LANGUAGE forbids. This module checks what the API itself makes impossible or risky,
using the record schemas below (the authoritative copy of what docs/SKILL_API.md and knowledge/pacman/predictive.md document; tests/test_static_check.py
checks them against skills.api.build_state and the simulator's outcome records so they cannot drift):

  errors  definite mistakes that fail at runtime whenever the line runs: a field that does not exist on a record (state, player, ghost, outcome, ...),
          an evaluator METRIC name read as if it were an outcome field, a helper called as a method of a record, indexing a function, float()/int()
          of a string (no infinities: the language has no float('inf')), a helper or user function called with the wrong number of arguments.
  risks   code that fails only in some states: a nullable value (outcome.end_tile; the helpers that return None) used without an `is None` test in
          the same function, min()/max() of a collection that can be empty without default=, helpers that cost a maze search called inside
          score() (which runs once per legal action) or inside a loop.

Every message names the expression, says why it fails and how to fix it, so a repair request is actionable for any model. The checker never decides
acceptance: the discovery workflow may ask for a bounded repair on errors (discovery.static_check = "repair") or only record the report ("report")."""
import ast
import difflib
import inspect

# static-check-v1; static-check-v2 adds the scalar_container error (a number field such as state.maze.rows indexed, iterated, searched with `in` or
# measured with len(), which fails at runtime in every state) and names one nearest()/distance_map() search in the repeated_search risk
VERSION = "static-check-v2"

# ---- record schemas (field -> type tag). Types: "tile", "tiles", "tile?" (tile or None), a record name, or a scalar tag.
RECORDS = {
    "state": {"tiles": "grid", "maze": "maze", "player": "player", "ghosts": "ghosts", "pellets_remaining": "int", "power_pellets": "tiles",
              "stats": "stats", "level": "level", "time": "time", "legal_actions": "actions"},
    "maze": {"rows": "int", "cols": "int", "tunnel_rows": "ints"},
    "player": {"tile": "tile", "pixel": "pair", "offset": "pair", "direction": "int", "blocked": "bool", "ticks_per_tile": "num"},
    "ghost": {"name": "str", "index": "int", "tile": "tile", "pixel": "pair", "direction": "int", "mode": "int", "mode_name": "str", "frightened": "bool",
              "dangerous": "bool", "frightened_ticks_left": "int", "ticks_per_tile": "num"},
    "stats": {"score": "int", "lives": "int", "level": "int", "dots_eaten": "int", "fruit_active": "bool", "ghosts_eaten_this_pellet": "int"},
    "level": {"number": "int", "frightened_ticks": "int"},
    "time": {"ticks": "int", "frame_skip": "int", "round_ticks": "int", "phase": "int", "phase_ticks_left": "int"},
    "outcome": {"action": "int", "horizon": "int", "continuation": "str", "steps": "int", "life_lost": "bool", "death_step": "int", "game_over": "bool",
                "level_cleared": "bool", "pellets_eaten": "int", "first_pellet_step": "int", "power_pellets_eaten": "int", "first_power_pellet_step": "int",
                "dangerous_near_power_pellet": "int", "ghosts_eaten": "int", "score_gain": "int", "min_ghost_distance": "int", "first_tile": "tile",
                "end_tile": "tile?", "end_danger_distance": "int", "end_pellet_distance": "int", "end_safe_tiles": "int", "end_power_pellet_distance": "int",
                "end_pellets_remaining": "int", "end_isolated_pellets": "int", "end_frightened_ghosts": "int", "end_frightened_ticks_left": "int",
                "isolated_pellets_start": "int"},
}
NULLABLE_FIELDS = {("outcome", "end_tile"): "is None when the simulation stopped at a lost life, game over or a cleared level (the end_ distances are -1 then)"}
# helpers that can return None (docs/SKILL_API.md "Helper functions")
NONE_HELPERS = ("step", "action_between", "maze_distance", "shortest_path", "first_action", "nearest", "danger_distance")
SEARCH_HELPERS = ("distance_map", "maze_distance", "shortest_path", "first_action", "nearest", "danger_distance")   # charge one step per maze node visited
SCALAR_TAGS = ("int", "num", "bool")      # record fields that are one value: indexing, iterating, `in` or len() on them always fails (static-check-v2)
MAYBE_EMPTY = {("state", "power_pellets"): "no power pellet remains", ("state", "ghosts"): None}
MAYBE_EMPTY_CALLS = {"find_tiles": "no tile has that code", "danger_tiles": "no dangerous ghost is near"}
ENTRY_TYPES = {("score", 0): "state", ("score", 1): "outcome", ("applies", 0): "state", ("skill", 0): "state"}
PARAM_NAME_TYPES = {"state": "state", "outcome": "outcome"}


def _helper_arity():
    """{helper: (required positional, maximum positional)} read from the live helper functions (the first parameter is the interpreter)."""
    from skillforge.skills.helpers import HELPERS
    out = {}
    for name, fn in HELPERS.items():
        params = list(inspect.signature(getattr(fn, "__wrapped__", fn)).parameters.values())[1:]
        pos = [p for p in params if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
        out[name] = (sum(1 for p in pos if p.default is p.empty), len(pos))
    return out


def _snippet(node, limit=90):
    try:
        text = ast.unparse(node)
    except Exception:
        return "?"
    return text if len(text) <= limit else text[:limit - 3] + "..."


class _Fn:
    """Per-function facts: names typed as records, names assigned from None-able helpers, names tested with `is None`."""

    def __init__(self, fn, defs):
        self.fn, self.types, self.maybe_none, self.tested = fn, {}, set(), set()
        for i, a in enumerate(fn.args.args):
            t = ENTRY_TYPES.get((fn.name, i)) or PARAM_NAME_TYPES.get(a.arg)
            if t:
                self.types[a.arg] = t
        self.text = ast.unparse(fn)
        for n in ast.walk(fn):
            if isinstance(n, ast.Compare) and any(isinstance(op, (ast.Is, ast.IsNot)) for op in n.ops):
                self.tested.add(_snippet(n.left))


class Checker:
    def __init__(self, source, metric_names=(), predictive=None, hidden_fields=()):
        self.source, self.metric_names = source, set(metric_names or ())
        self.hidden = set(hidden_fields or ())          # fields a knowledge bundle does not document (never named in messages; reading one is not an error)
        self.errors, self.risks, self.notes = [], [], []
        self._seen = set()
        self.arity = _helper_arity()
        self.predictive = predictive

    # -- reporting
    def _add(self, bucket, code, node, message):
        key = (code, _snippet(node))
        if key in self._seen:
            return
        self._seen.add(key)
        bucket.append({"code": code, "expression": _snippet(node), "message": message})

    # -- typing
    def _type(self, node, fx):
        """The record type tag of an expression, or None when unknown."""
        if isinstance(node, ast.Name):
            return fx.types.get(node.id)
        if isinstance(node, ast.Attribute):
            base = self._type(node.value, fx)
            rec = RECORDS.get(base)
            return rec.get(node.attr) if rec else None
        if isinstance(node, ast.Subscript):
            base = self._type(node.value, fx)
            return {"ghosts": "ghost", "tiles": "tile", "outcomes": "outcome"}.get(base)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "predict":
            return "outcomes"
        return None

    def _bind(self, target, value_type, fx):
        if isinstance(target, ast.Name) and value_type:
            fx.types[target.id] = value_type

    def _element(self, iter_type):
        return {"ghosts": "ghost", "outcomes": "outcome", "tiles": "tile"}.get(iter_type)

    # -- checks
    def check(self):
        try:
            tree = ast.parse(self.source)
        except SyntaxError:
            return self.report()                        # structural validation reports syntax errors
        defs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
        if self.predictive is None:
            self.predictive = "predict" in self.source and "score" in defs
        for fn in defs.values():
            fx = _Fn(fn, defs)
            # bind loop and assignment types first (flow-insensitive: a name keeps the last record type it was given)
            for n in ast.walk(fn):
                if isinstance(n, (ast.For, ast.comprehension)):
                    self._bind(n.target, self._element(self._type(n.iter, fx)), fx)
                elif isinstance(n, ast.Assign) and len(n.targets) == 1:
                    t = self._type(n.value, fx)
                    self._bind(n.targets[0], t, fx)
                    if isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Name) and n.value.func.id in NONE_HELPERS and isinstance(n.targets[0], ast.Name):
                        fx.maybe_none.add(n.targets[0].id)
            in_score = fn.name == "score" and self.predictive
            self._walk(fn, fx, defs, in_score, loop_depth=0)
        return self.report()

    def _walk(self, node, fx, defs, in_score, loop_depth):
        for child in ast.iter_child_nodes(node):
            depth = loop_depth + (1 if isinstance(child, (ast.For, ast.While, ast.ListComp, ast.GeneratorExp)) else 0)
            self._visit(child, fx, defs, in_score, depth)
            self._walk(child, fx, defs, in_score, depth)

    def _visit(self, n, fx, defs, in_score, loop_depth):
        # a number field used as a container (state.maze.rows is 31, not a list of rows): a runtime error in every state where the line runs
        if isinstance(n, ast.Subscript):
            self._scalar_container(n.value, fx, "indexed")
        elif isinstance(n, (ast.For, ast.comprehension)):
            self._scalar_container(n.iter, fx, "iterated over")
        elif isinstance(n, ast.Compare):
            for op, right in zip(n.ops, n.comparators):
                if isinstance(op, (ast.In, ast.NotIn)):
                    self._scalar_container(right, fx, "searched with `in`")
        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "len" and "len" not in defs and len(n.args) == 1:
            self._scalar_container(n.args[0], fx, "measured with len()")
        if isinstance(n, ast.Attribute):
            base = self._type(n.value, fx)
            rec = RECORDS.get(base)
            if rec is not None and n.attr not in rec:
                self._unknown_field(n, base, rec)
            elif rec is not None and (base, n.attr) in NULLABLE_FIELDS and _snippet(n) not in fx.tested:
                parent_use = self._nullable_use(n, fx)
                if parent_use:
                    self._add(self.risks, "nullable_field", n, f"`{_snippet(n)}` {NULLABLE_FIELDS[(base, n.attr)]}; it is used {parent_use} without an "
                              f"`is None` test in {fx.fn.name}(): test `{_snippet(n)} is None` first and decide what that case means")
        elif isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name) and n.value.id in defs and n.value.id not in fx.types:
            self._add(self.errors, "index_function", n, f"`{_snippet(n)}`: {n.value.id} is a function; call it with parentheses, {n.value.id}(...), "
                      "or build a tuple/dict constant to index")
        elif isinstance(n, ast.Call):
            self._call(n, fx, defs, in_score, loop_depth)
        elif isinstance(n, ast.Compare) and any(isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE)) for op in n.ops):
            for side in [n.left] + list(n.comparators):
                name = side.id if isinstance(side, ast.Name) else None
                helper = side.func.id if isinstance(side, ast.Call) and isinstance(side.func, ast.Name) else None
                if (helper in NONE_HELPERS or name in fx.maybe_none) and _snippet(side) not in fx.tested:
                    self._add(self.risks, "none_order", side, f"`{_snippet(side)}` can be None, and ordering None is a runtime error: test `is None` "
                              f"before `{_snippet(n)}` (with discovery.none_guard on, a distance helper's None is treated as 'unreachable' here)")
        elif isinstance(n, ast.BinOp):
            for side in (n.left, n.right):
                name = side.id if isinstance(side, ast.Name) else None
                helper = side.func.id if isinstance(side, ast.Call) and isinstance(side.func, ast.Name) else None
                if (helper in NONE_HELPERS or name in fx.maybe_none) and _snippet(side) not in fx.tested:
                    self._add(self.risks, "none_arithmetic", side, f"`{_snippet(side)}` can be None (unreachable target or no path), and arithmetic on None is a "
                              f"runtime error: test `is None` before `{_snippet(n)}`")

    def _scalar_container(self, node, fx, use):
        """A documented record field whose type is a number or bool (for example state.maze.rows, state.pellets_remaining) used as a container."""
        if not isinstance(node, ast.Attribute):
            return
        base = self._type(node.value, fx)
        tag = (RECORDS.get(base) or {}).get(node.attr)
        if tag not in SCALAR_TAGS or node.attr in self.hidden:
            return
        hint = (" The maze is read through state.tiles[y][x] (31 rows of 28 tile codes, row first) or helpers such as is_walkable(state, tile); "
                "valid tiles have 0 <= x < 28 and 0 <= y < 31.") if base == "maze" else ""
        self._add(self.errors, "scalar_container", node, f"`{_snippet(node)}` is a single {'number' if tag != 'bool' else 'bool'} ({base} field "
                  f"{node.attr!r}), not a list, tuple or set, so it cannot be {use}; that is a runtime error in every state where this line runs.{hint}")

    def _nullable_use(self, n, fx):
        for p in ast.walk(fx.fn):
            if isinstance(p, ast.Call) and any(a is n for a in p.args):
                return f"as an argument of {_snippet(p.func)}()"
            if isinstance(p, ast.BinOp) and n in (p.left, p.right):
                return "in arithmetic"
            if isinstance(p, ast.Compare) and any(isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE)) for op in p.ops) and n in [p.left] + list(p.comparators):
                return "in an ordering comparison"
        return None

    def _unknown_field(self, n, base, rec):
        attr = n.attr
        rec = {k: v for k, v in rec.items() if k not in self.hidden}
        close = difflib.get_close_matches(attr, list(rec), n=3, cutoff=0.55)
        from skillforge.skills.helpers import HELPERS
        parts = [f"`{_snippet(n)}`: the {base} record has no field {attr!r}."]
        if attr in self.metric_names:
            parts.append(f"{attr!r} is the objective's METRIC: the evaluator measures it from the game; it is not a field your code can read. "
                         f"Compute what you need from documented fields" + (f" (related {base} fields: {', '.join(close)})" if close else "") + ".")
        elif attr in HELPERS:
            parts.append(f"Helpers are plain functions, not methods: write {attr}(state, ...).")
        elif close:
            parts.append(f"Did you mean {' or '.join(repr(c) for c in close)}?")
        parts.append(f"{base} fields: {', '.join(sorted(rec))}.")
        self._add(self.errors, "unknown_field", n, " ".join(parts))

    def _call(self, n, fx, defs, in_score, loop_depth):
        f = n.func
        name = f.id if isinstance(f, ast.Name) else None
        if name in ("float", "int") and n.args and isinstance(n.args[0], ast.Constant) and isinstance(n.args[0].value, str):
            self._add(self.errors, "string_number", n, f"`{_snippet(n)}`: {name}() accepts numbers only, and the language has no infinity; use a large "
                      "number such as 1000000 to mean 'very far', or test for None explicitly")
        if name in self.arity and name not in defs and not any(isinstance(a, ast.Starred) for a in n.args):
            lo, hi = self.arity[name]
            if not lo <= len(n.args) <= hi:
                self._add(self.errors, "helper_arity", n, f"`{_snippet(n)}`: {name}() takes {lo if lo == hi else f'{lo} to {hi}'} positional arguments "
                          f"(state first), got {len(n.args)}")
        if name in defs and name not in fx.types:
            want = len(defs[name].args.args)
            if len(n.args) != want and not n.keywords:
                self._add(self.errors, "function_arity", n, f"`{_snippet(n)}`: {name}() takes {want} arguments, got {len(n.args)}")
        if name in ("min", "max") and len(n.args) == 1 and not any(k.arg == "default" for k in n.keywords):
            why = self._maybe_empty(n.args[0], fx)
            if why:
                self._add(self.risks, "empty_sequence", n, f"`{_snippet(n)}` fails when the sequence is empty ({why}): pass default=... "
                          f"(for example {name}(..., default=None) and test the result for None)")
        if name in SEARCH_HELPERS and (in_score or loop_depth):
            where = "inside score(), which runs once per legal action (up to 5 times per decision)" if in_score else "inside a loop"
            self._add(self.risks, "repeated_search", n, f"`{_snippet(n)}` searches the maze (one interpreter step per tile visited) {where}; the mean "
                      "cost per decision must stay at most 8000 interpreter steps and every decision at most 20000; compute it once per decision or bound the loop"
                      " (one nearest(state, source, targets) or one distance_map(state, sources) searches once for many targets)")

    def _maybe_empty(self, arg, fx):
        if isinstance(arg, (ast.ListComp, ast.GeneratorExp)):
            gen = arg.generators[0]
            if gen.ifs:
                return "the filter can exclude every item"
            return self._maybe_empty(gen.iter, fx) or None
        if isinstance(arg, ast.Attribute):
            base = self._type(arg.value, fx)
            if (base, arg.attr) in MAYBE_EMPTY and MAYBE_EMPTY[(base, arg.attr)]:
                return MAYBE_EMPTY[(base, arg.attr)]
        if isinstance(arg, ast.Call) and isinstance(arg.func, ast.Name) and arg.func.id in MAYBE_EMPTY_CALLS:
            return MAYBE_EMPTY_CALLS[arg.func.id]
        return None

    def report(self):
        return {"version": VERSION, "errors": self.errors, "risks": self.risks, "notes": self.notes,
                "passed": not self.errors}


def check(source, metric_names=(), predictive=None, hidden_fields=()):
    """The static report of one source: {"version", "errors", "risks", "notes", "passed"}. `metric_names`: the objective vocabulary's metric names
    (a field of that name is reported as metric/field confusion). `hidden_fields`: record fields the run's knowledge bundle does not describe (the plain
    outcome table of KP3/KP4 omits the strategy-derived ones); messages never name them, so a repair request cannot leak them."""
    return Checker(source, metric_names, predictive, hidden_fields).check()


from skillforge.skills.lang import UNDOCUMENTED_OUTCOME_FIELDS as PLAIN_OUTCOME_HIDDEN


def repair_lines(report, limit=5):
    """The error messages as repair instructions (one per line), then the risks (at most `limit` lines in all)."""
    lines = [e["message"] for e in report["errors"][:limit]]
    lines += [f"(risk) {r['message']}" for r in report["risks"][:max(0, limit - len(lines))]]
    return lines
