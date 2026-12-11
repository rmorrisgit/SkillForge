"""Deterministic None guard for generated capability code (discovery.none_guard, off by default).

The distance helpers `danger_distance` and `maze_distance` return None when nothing is reachable: no dangerous ghost, or no path. Generated code
very often orders that result directly (`danger_distance(state, state.player.tile) < 6`), which is a runtime error in exactly those states, so the
capability is rejected as unreliable before its behaviour is judged. In the guided pilot (runs/pilot*_*) this was the cause of most of the 34
crashing samples, and a repair request to the model fixed none of them, with or without the expression named in the error.

The guard rewrites each such operand of an ORDERING comparison (<, <=, >, >=) into `none_as_far(<operand>)`, a function it adds to the source,
which returns FAR for None. So for an unreachable target `d < k` and `d <= k` are False and `d > k` and `d >= k` are True: what the comparison
already states about an infinitely distant target. Wherever the helper returned a number the program is unchanged, so the decisions of the code
are identical in every state in which it ran before; only states that crashed now get the comparison's own answer. Also guarded: a local name
assigned directly from such a call and ordered in a function that never tests it with `is None` / `is not None`. Nothing else (arithmetic,
other helpers, unknown fields) is touched.

The model's exact reply stays in the run records (candidates/<id>/programmer_response*.txt); candidate.json and the registered provenance record
`source_normalization` = {"none_guard": <rewritten operands>, "llm_source_sha256": <hash of the code before the guard>}."""
import ast

DISTANCE_HELPERS = ("danger_distance", "maze_distance")
GUARD_NAME = "none_as_far"
FAR = 1000000
VERSION = "none_guard-v1"
_GUARD_SOURCE = f"def {GUARD_NAME}(value):\n    if value is None:\n        return {FAR}\n    return value\n"
_ORDER = (ast.Lt, ast.LtE, ast.Gt, ast.GtE)


def _is_helper_call(node):
    return isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in DISTANCE_HELPERS


class _Guard(ast.NodeTransformer):
    def __init__(self):
        self.rewrites = 0
        self.names = set()               # names assigned from a helper call in the current function and never tested with `is None`

    def visit_FunctionDef(self, node):
        if node.name == GUARD_NAME:
            return node
        saved, assigned, tested = self.names, set(), set()
        for n in ast.walk(node):
            if isinstance(n, ast.Assign) and _is_helper_call(n.value) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
                assigned.add(n.targets[0].id)
            if isinstance(n, ast.Compare) and isinstance(n.left, ast.Name) and any(isinstance(op, (ast.Is, ast.IsNot)) for op in n.ops):
                tested.add(n.left.id)    # the author handles None for this name: leave it alone
        self.names = assigned - tested
        self.generic_visit(node)
        self.names = saved
        return node

    def visit_Compare(self, node):
        self.generic_visit(node)
        if not any(isinstance(op, _ORDER) for op in node.ops):
            return node
        operands = []
        for o in [node.left] + list(node.comparators):
            if _is_helper_call(o) or (isinstance(o, ast.Name) and o.id in self.names):
                o = ast.copy_location(ast.Call(func=ast.Name(id=GUARD_NAME, ctx=ast.Load()), args=[o], keywords=[]), o)
                self.rewrites += 1
            operands.append(o)
        node.left, node.comparators = operands[0], operands[1:]
        return node


def guard(source):
    """(source, rewritten operands). The source is returned unchanged (same text) when no operand needs the guard, when it already defines
    `none_as_far`, or when it does not parse (structural validation reports that)."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return source, 0
    ours = ast.dump(ast.parse(_GUARD_SOURCE).body[0])
    existing = [s for s in tree.body if isinstance(s, ast.FunctionDef) and s.name == GUARD_NAME]
    if existing and any(ast.dump(s) != ours for s in existing):
        return source, 0                   # the author defined a function of that name with other semantics: leave the code alone
    g = _Guard()
    tree = g.visit(tree)
    if not g.rewrites:
        return source, 0
    if not existing:                       # (a revision that kept the guard function from its previous version reuses it)
        first_fn = next(i for i, s in enumerate(tree.body) if isinstance(s, ast.FunctionDef))   # module literals stay first (marker, HORIZON, PARAM_*)
        tree.body[first_fn:first_fn] = ast.parse(_GUARD_SOURCE).body
    return ast.unparse(ast.fix_missing_locations(tree)) + "\n", g.rewrites


def contains_guard(source):
    return f"def {GUARD_NAME}(" in (source or "")
