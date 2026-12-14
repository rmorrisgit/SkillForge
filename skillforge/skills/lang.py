"""Restricted skill language: a small, interpreted subset of Python for untrusted (LLM-generated) skills.

Generated code is NEVER passed to exec/eval/compile. It is parsed with ast.parse into a syntax tree, checked against
a whitelist of node types (validate_source), and run by the tree-walking interpreter below. The interpreter
only knows the data types it creates itself (ints, floats, bools, None, strings, tuples, lists, sets, dicts, Rec and
its own function objects) and only the names it exposes: a fixed set of built-ins, the skill API helpers
(skillforge.skills.helpers) and the state. There is no import, attribute access on arbitrary objects, class, global
state, file, network, process, clock or randomness. Because the program text never reaches the Python runtime, the
usual escapes (__class__, __subclasses__, __import__, getattr, ...) have nothing to attach to.

Bounds (all deterministic, enforced by the interpreter): source size, AST size and depth, interpreter steps per call,
call depth, container sizes, total allocation per call, integer magnitude. A wall-clock limit is a last-resort
backstop only (it is the one non-deterministic limit; well-formed skills never reach it).

Subset: module-level constants and `def`s; if/for/while/break/continue/return/pass; assignment (names, tuple
unpacking, item assignment on local lists and dicts); + - * / // % comparison, and/or/not, conditional expressions;
calls with positional arguments (and key=/default= for min/max/sorted); list/tuple/set/dict displays; list
comprehensions and generator expressions; lambda; slicing. Strings exist only as literals and in comparisons.
Not available: imports, classes, nested def, try/with/raise/assert/del/global, decorators, f-strings, **, bit operations,
walrus, async, star-args, attribute assignment. Type annotations are accepted and ignored.

Limitations: the interpreter is Python code running in the caller's process, so a bug in this file (or in a helper)
would be a sandbox bug; an OS-level sandbox (separate process, rlimits, seccomp) would be a defence in depth and is
not provided. Memory is bounded by container/allocation limits, not by an OS limit. See docs/DISCOVERY.md."""
import ast
import time

MAX_SOURCE_CHARS = 12_000
MAX_AST_NODES = 4_000
MAX_AST_DEPTH = 40
MAX_NAME_LEN = 40
DEFAULT_STEP_BUDGET = 50_000
MAX_CALL_DEPTH = 12
MAX_CONTAINER = 5_000
MAX_ALLOC = 200_000
MAX_INT = 10 ** 12
MAX_RANGE = 1_000_000
DEFAULT_WALL_SECONDS = 1.0
ENTRY_POINT = "skill"


class SkillValidationError(Exception):
    """Static rejection. .issues is a list of 'line N: message' strings."""

    def __init__(self, issues):
        super().__init__("; ".join(issues))
        self.issues = list(issues)


class SkillRuntimeError(Exception):
    """Runtime failure. kind: budget | memory | time | type | name | zero_division | overflow | bad_argument |
    invalid_output | runtime."""

    located = False         # True once the message names the expression that failed (Interpreter.ev adds it; the kind never changes)

    def __init__(self, kind, message):
        super().__init__(f"{kind}: {message}")
        self.kind, self.message = kind, message


# Outcome fields derived from the strategic vocabulary: readable, but not part of the plain outcome table (KP3/KP4/KP4C), so no error message names them
UNDOCUMENTED_OUTCOME_FIELDS = ("end_safe_tiles", "end_isolated_pellets", "isolated_pellets_start", "dangerous_near_power_pellet")


class Rec:
    """Immutable record with attribute and string-key read access (the game state is made of these)."""
    __slots__ = ("_fields", "_host")
    UNLISTED = ()           # fields that exist but are never named in an error message (a subclass sets them: the plain-outcome table omits some)

    def __init__(self, fields, host=None):
        object.__setattr__(self, "_fields", fields)
        object.__setattr__(self, "_host", host)

    def __setattr__(self, name, value):
        raise AttributeError("Rec is read-only")

    def get(self, name):
        if name.startswith("_") or name not in self._fields:
            listed = sorted(f for f in self._fields if f not in self.UNLISTED)
            raise SkillRuntimeError("name", f"no field {name!r} (fields: {listed})")
        return self._fields[name]

    def __repr__(self):
        return "Rec(" + ", ".join(self._fields) + ")"


# ---- static validation -------------------------------------------------------------------------------------------

_ALLOWED = {
    ast.Module, ast.FunctionDef, ast.arguments, ast.arg, ast.Return, ast.Assign, ast.AugAssign, ast.If, ast.For,
    ast.While, ast.Break, ast.Continue, ast.Pass, ast.Expr, ast.Name, ast.Load, ast.Store, ast.Constant, ast.BinOp,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.UnaryOp, ast.Not, ast.USub, ast.UAdd, ast.BoolOp,
    ast.And, ast.Or, ast.Compare, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Is, ast.IsNot, ast.In,
    ast.NotIn, ast.IfExp, ast.Call, ast.keyword, ast.Attribute, ast.Subscript, ast.Slice, ast.Tuple, ast.List,
    ast.Set, ast.Dict, ast.ListComp, ast.GeneratorExp, ast.comprehension, ast.Lambda,
}
_CONST_TYPES = (int, float, bool, str, type(None))
# Keyword arguments are accepted only where documented, per callee name. A call to anything else (user functions,
# methods, other helpers) with a keyword is a structural error that names the accepted keywords.
KEYWORDS_BY_CALLEE = {
    "min": frozenset({"key", "default"}), "max": frozenset({"key", "default"}), "sorted": frozenset({"key"}),
    "first_action": frozenset({"avoid"}), "shortest_path": frozenset({"avoid"}), "distance_map": frozenset({"limit"}),
    "danger_tiles": frozenset({"radius"}), "is_danger_tile": frozenset({"radius"}),
}
_HINTS = {
    ast.Import: "imports are not available; use the built-ins and the skill API helpers",
    ast.ImportFrom: "imports are not available; use the built-ins and the skill API helpers",
    ast.ClassDef: "classes are not available",
    ast.Try: "try/except is not available; check conditions explicitly",
    ast.With: "with is not available", ast.Raise: "raise is not available; return None when not applicable",
    ast.Assert: "assert is not available", ast.Delete: "del is not available",
    ast.Global: "global state is not available", ast.Nonlocal: "nonlocal is not available",
    ast.AsyncFunctionDef: "async is not available", ast.Await: "async is not available",
    ast.Yield: "generators are not available", ast.YieldFrom: "generators are not available",
    ast.JoinedStr: "f-strings are not available", ast.NamedExpr: "the walrus operator is not available",
    ast.Starred: "star-args are not available", ast.SetComp: "use a list comprehension, then set()",
    ast.DictComp: "dict comprehensions are not available", ast.Pow: "** is not available; multiply explicitly",
}


_LOCATED_NODES = frozenset({ast.Attribute, ast.Call, ast.Subscript, ast.BinOp, ast.Compare})
_UNLOCATED_KINDS = frozenset({"budget", "time", "memory"})      # limits of the whole run, not of one expression


def _issue(node, text):
    return f"line {getattr(node, 'lineno', '?')}: {text}"


def _snippet(node, limit=100):
    """Source text of an expression for runtime-error messages (the author sees where the error happened)."""
    try:
        text = ast.unparse(node)
    except Exception:
        return "?"
    return text if len(text) <= limit else text[:limit - 3] + "..."


class _Strip(ast.NodeTransformer):
    """Remove type annotations (accepted, ignored) and turn annotated assignments into plain ones."""

    def visit_arg(self, node):
        node.annotation = None
        return node

    def visit_FunctionDef(self, node):
        node.returns = None
        self.generic_visit(node)
        return node

    def visit_AnnAssign(self, node):
        if node.value is None:
            return ast.Pass()
        new = ast.Assign(targets=[node.target], value=self.visit(node.value))
        return ast.copy_location(new, node)


def parse_source(source):
    """ast.parse with size limits. Returns the (annotation-free) tree or raises SkillValidationError."""
    if not isinstance(source, str):
        raise SkillValidationError(["source must be text"])
    if len(source) > MAX_SOURCE_CHARS:
        raise SkillValidationError([f"source is {len(source)} characters; the limit is {MAX_SOURCE_CHARS}"])
    if "\x00" in source:
        raise SkillValidationError(["source contains a NUL character"])
    try:
        tree = ast.parse(source, mode="exec")
    except (SyntaxError, ValueError, RecursionError, MemoryError) as e:
        line = getattr(e, "lineno", "?")
        raise SkillValidationError([f"line {line}: syntax error: {getattr(e, 'msg', None) or type(e).__name__}"])
    return ast.fix_missing_locations(_Strip().visit(tree))


def _depth(node, d=1):
    return max([d] + [_depth(c, d + 1) for c in ast.iter_child_nodes(node)]) if d < MAX_AST_DEPTH + 2 else d


def validate_source(source, known_names):
    """Static checks. known_names: names provided by the runtime (built-ins, helpers, constants). Returns the tree;
    raises SkillValidationError listing every issue found."""
    tree = parse_source(source)
    issues, count = [], 0
    for node in ast.walk(tree):
        count += 1
        if type(node) not in _ALLOWED:
            issues.append(_issue(node, _HINTS.get(type(node), f"{type(node).__name__} is not allowed")))
    if count > MAX_AST_NODES:
        issues.append(f"program has {count} syntax nodes; the limit is {MAX_AST_NODES}")
    if _depth(tree) > MAX_AST_DEPTH:
        issues.append(f"syntax tree is deeper than {MAX_AST_DEPTH} levels")
    if issues:
        raise SkillValidationError(issues[:20])
    top_defs, top_consts = {}, set()
    for stmt in tree.body:
        if isinstance(stmt, ast.FunctionDef):
            if stmt.name in top_defs:
                issues.append(_issue(stmt, f"function {stmt.name!r} is defined twice"))
            top_defs[stmt.name] = stmt
        elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            top_consts.add(stmt.targets[0].id)
            for n in ast.walk(stmt.value):
                if isinstance(n, (ast.Call, ast.Lambda, ast.Name, ast.Set, ast.Dict, ast.ListComp, ast.GeneratorExp, ast.Attribute, ast.Subscript)):
                    issues.append(_issue(stmt, "module-level constants must be literals (numbers, strings, tuples, lists)"))
                    break
        elif isinstance(stmt, ast.Pass) or (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str)):
            continue
        else:
            issues.append(_issue(stmt, "only `def` and constant assignments are allowed at module level"))
    entry = top_defs.get(ENTRY_POINT)
    if entry is None:
        issues.append(f"no function named {ENTRY_POINT!r}; define `def {ENTRY_POINT}(state):`")
    elif len(entry.args.args) != 1 or entry.args.defaults or entry.args.vararg or entry.args.kwarg or entry.args.kwonlyargs or entry.args.posonlyargs:
        issues.append(_issue(entry, f"{ENTRY_POINT} must take exactly one positional parameter (the state)"))
    glob = set(known_names) | set(top_defs) | top_consts
    for fn in top_defs.values():
        if fn.decorator_list:
            issues.append(_issue(fn, "decorators are not available"))
        if fn.args.vararg or fn.args.kwarg or fn.args.kwonlyargs or fn.args.defaults or fn.args.posonlyargs:
            issues.append(_issue(fn, "only plain positional parameters are allowed"))
        _check_function(fn, glob, issues)
    for node in ast.walk(tree):
        _check_node(node, issues)
    if issues:
        raise SkillValidationError(issues[:20])
    return tree


def _bound_names(fn):
    names = {a.arg for a in fn.args.args}
    for n in ast.walk(fn):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
            names.add(n.id)
        elif isinstance(n, ast.Lambda):
            names |= {a.arg for a in n.args.args}
    return names


def _check_function(fn, glob, issues):
    bound = _bound_names(fn)
    for n in ast.walk(fn):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id not in bound and n.id not in glob:
            hint = " (printing and logging are not available)" if n.id in ("print", "input", "open") else ""
            issues.append(_issue(n, f"undefined name {n.id!r}{hint}"))


def _check_node(n, issues):
    if isinstance(n, ast.Name) and ((n.id.startswith("_") and n.id != "_") or len(n.id) > MAX_NAME_LEN):   # a bare `_` is an ordinary throwaway name
        issues.append(_issue(n, f"name {n.id!r} is not allowed (no leading underscores)"))
    elif isinstance(n, ast.arg) and (n.arg.startswith("_") or len(n.arg) > MAX_NAME_LEN):
        issues.append(_issue(n, f"parameter name {n.arg!r} is not allowed"))
    elif isinstance(n, ast.FunctionDef) and n.name.startswith("_"):
        issues.append(_issue(n, f"function name {n.name!r} is not allowed"))
    elif isinstance(n, ast.Attribute):
        if n.attr.startswith("_"):
            issues.append(_issue(n, f"attribute {n.attr!r} is not allowed"))
        if isinstance(n.ctx, (ast.Store, ast.Del)):
            issues.append(_issue(n, "attribute assignment is not allowed; the state is read-only"))
    elif isinstance(n, ast.Constant):
        if not isinstance(n.value, _CONST_TYPES):
            issues.append(_issue(n, f"constant of type {type(n.value).__name__} is not allowed"))
        elif isinstance(n.value, int) and abs(n.value) > MAX_INT:
            issues.append(_issue(n, "integer constant too large"))
        elif isinstance(n.value, str) and len(n.value) > 200:
            issues.append(_issue(n, "string constant too long"))
    elif isinstance(n, ast.Call):
        if n.keywords:
            callee = n.func.id if isinstance(n.func, ast.Name) else None
            allowed = KEYWORDS_BY_CALLEE.get(callee, frozenset())
            bad = sorted({"**" if k.arg is None else k.arg + "=" for k in n.keywords if k.arg not in allowed})   # arg None: **kwargs
            if bad:
                what = f"{callee}()" if callee else "this call"
                accepted = ", ".join(f"{k}=" for k in sorted(allowed)) if allowed else "none (pass arguments positionally)"
                issues.append(_issue(n, f"keyword argument(s) {', '.join(bad)} not accepted by {what}; accepted keywords: {accepted}"))
        if any(isinstance(a, ast.Starred) for a in n.args):
            issues.append(_issue(n, "star-args are not allowed"))
    elif isinstance(n, ast.Compare):
        for op, right in zip(n.ops, n.comparators):
            if isinstance(op, (ast.Is, ast.IsNot)) and not (isinstance(right, ast.Constant) and right.value is None):
                issues.append(_issue(n, "`is` / `is not` may only be used with None; use == / !="))
    elif isinstance(n, ast.AugAssign) and not isinstance(n.target, (ast.Name, ast.Subscript)):
        issues.append(_issue(n, "augmented assignment targets must be names or items"))
    elif isinstance(n, ast.Dict) and any(k is None for k in n.keys):
        issues.append(_issue(n, "dict unpacking is not allowed"))
    elif isinstance(n, (ast.ListComp, ast.GeneratorExp)):
        for g in n.generators:
            if g.is_async:
                issues.append(_issue(n, "async is not allowed"))
    elif isinstance(n, ast.Lambda) and (n.args.defaults or n.args.vararg or n.args.kwarg or n.args.kwonlyargs):
        issues.append(_issue(n, "lambda takes plain positional parameters only"))


# ---- interpreter -------------------------------------------------------------------------------------------------

class _Return(Exception):
    def __init__(self, value):
        self.value = value


class _Break(Exception):
    pass


class _Continue(Exception):
    pass


class UserFunction:
    __slots__ = ("name", "params", "body", "closure", "is_lambda")

    def __init__(self, name, params, body, closure=None, is_lambda=False):
        self.name, self.params, self.body, self.closure, self.is_lambda = name, params, body, closure, is_lambda


_MISSING = object()


class _Scope:
    __slots__ = ("vars", "parent")

    def __init__(self, parent=None):
        self.vars, self.parent = {}, parent

    def lookup(self, name):
        s = self
        while s is not None:
            v = s.vars.get(name, _MISSING)
            if v is not _MISSING:
                return v
            s = s.parent
        raise KeyError(name)

    def lookup_or_missing(self, name):
        s = self
        while s is not None:
            v = s.vars.get(name, _MISSING)
            if v is not _MISSING:
                return v
            s = s.parent
        return _MISSING


_NUM = (int, float)
_SEQ = (tuple, list)
_ITERABLE = (tuple, list, set, dict, range, str, frozenset)
_HASHABLE_KEY = (int, float, bool, tuple, type(None))   # strings are excluded from sets/dicts: their hash order varies per process


def _freeze(v):
    if isinstance(v, (list, tuple)):
        return tuple(_freeze(x) for x in v)
    return v


def _hashable(v):
    if isinstance(v, tuple):
        return all(_hashable(x) for x in v)
    return isinstance(v, _HASHABLE_KEY)


class Interpreter:
    """Runs one compiled program. Create one per call (cheap): it owns the step counter and allocation tally."""

    def __init__(self, program, builtins, step_budget=DEFAULT_STEP_BUDGET, wall_seconds=DEFAULT_WALL_SECONDS):
        self.program, self.builtins = program, builtins
        self.budget, self.steps, self.alloc, self.depth = int(step_budget), 0, 0, 0
        self.deadline = time.perf_counter() + wall_seconds

    # -- accounting
    def charge(self, n=1):
        self.steps += n
        if self.steps > self.budget:
            raise SkillRuntimeError("budget", f"exceeded {self.budget} interpreter steps")
        if not self.steps & 1023 and time.perf_counter() > self.deadline:
            raise SkillRuntimeError("time", "wall-clock limit exceeded")

    def _grow(self, new, size=None):
        """Tally `new` allocated elements; `size` is the resulting container length (defaults to `new`)."""
        self.alloc += new
        if (new if size is None else size) > MAX_CONTAINER or self.alloc > MAX_ALLOC:
            raise SkillRuntimeError("memory", "container or allocation limit exceeded")

    def _num(self, v):
        if isinstance(v, float):
            if v != v or v in (float("inf"), float("-inf")):
                raise SkillRuntimeError("overflow", "non-finite number")
        elif isinstance(v, int) and abs(v) > MAX_INT:
            raise SkillRuntimeError("overflow", "integer too large")
        return v

    # -- entry
    def call_entry(self, name, args):
        fn = self.program.globals.get(name)
        if not isinstance(fn, UserFunction):
            raise SkillRuntimeError("name", f"no function {name!r}")
        return self.call(fn, list(args))

    def call(self, fn, args):
        self.charge(2)
        if isinstance(fn, UserFunction):
            if len(args) != len(fn.params):
                raise SkillRuntimeError("type", f"{fn.name}() takes {len(fn.params)} arguments, got {len(args)}")
            if self.depth >= MAX_CALL_DEPTH:
                raise SkillRuntimeError("budget", f"call depth over {MAX_CALL_DEPTH}")
            scope = _Scope(fn.closure)
            scope.vars.update(zip(fn.params, args))
            self.depth += 1
            try:
                if fn.is_lambda:
                    return self.ev(fn.body, scope)
                try:
                    self.run_block(fn.body, scope)
                except _Return as r:
                    return r.value
                return None
            finally:
                self.depth -= 1
        raise SkillRuntimeError("type", "object is not callable")

    # -- statements
    def run_block(self, body, scope):
        dispatch = _STMT_DISPATCH
        for stmt in body:
            self.charge()
            dispatch[type(stmt)](self, stmt, scope)

    def s_Pass(self, n, sc):
        pass

    def s_Expr(self, n, sc):
        self.ev(n.value, sc)

    def s_Return(self, n, sc):
        raise _Return(None if n.value is None else self.ev(n.value, sc))

    def s_Break(self, n, sc):
        raise _Break()

    def s_Continue(self, n, sc):
        raise _Continue()

    def s_Assign(self, n, sc):
        value = self.ev(n.value, sc)
        for t in n.targets:
            self.assign(t, value, sc)

    def s_AugAssign(self, n, sc):
        cur = self.ev(self._as_load(n.target), sc)
        self.assign(n.target, self.binop(n.op, cur, self.ev(n.value, sc)), sc)

    @staticmethod
    def _as_load(t):
        if isinstance(t, ast.Name):
            return ast.Name(id=t.id, ctx=ast.Load())
        if isinstance(t, ast.Subscript):
            return ast.Subscript(value=t.value, slice=t.slice, ctx=ast.Load())
        raise SkillRuntimeError("type", "invalid augmented assignment target")

    def assign(self, t, value, sc):
        if isinstance(t, ast.Name):
            sc.vars[t.id] = value
        elif isinstance(t, (ast.Tuple, ast.List)):
            items = self.iterate(value)
            if len(items) != len(t.elts):
                raise SkillRuntimeError("type", f"cannot unpack {len(items)} values into {len(t.elts)} names")
            for e, v in zip(t.elts, items):
                self.assign(e, v, sc)
        elif isinstance(t, ast.Subscript):
            obj, idx = self.ev(t.value, sc), self.ev(t.slice, sc)
            if isinstance(obj, list) and isinstance(idx, int) and not isinstance(idx, bool):
                obj[idx] = value
            elif isinstance(obj, dict) and _hashable(idx):
                if idx not in obj:
                    self._grow(1, len(obj) + 1)
                obj[idx] = value
            else:
                raise SkillRuntimeError("type", "item assignment works on local lists (int index) and dicts only")
        else:
            raise SkillRuntimeError("type", "invalid assignment target")

    def s_If(self, n, sc):
        self.run_block(n.body if self.ev(n.test, sc) else n.orelse, sc)

    def s_For(self, n, sc):
        for item in self.iterate(self.ev(n.iter, sc)):
            self.charge()
            self.assign(n.target, item, sc)
            try:
                self.run_block(n.body, sc)
            except _Break:
                return
            except _Continue:
                continue
        self.run_block(n.orelse, sc)

    def s_While(self, n, sc):
        while self.ev(n.test, sc):
            self.charge()
            try:
                self.run_block(n.body, sc)
            except _Break:
                return
            except _Continue:
                continue
        self.run_block(n.orelse, sc)

    # -- expressions
    def ev(self, n, sc):
        self.charge()
        t = type(n)
        f = _EXPR_DISPATCH[t]
        if t not in _LOCATED_NODES:
            return f(self, n, sc)
        try:
            return f(self, n, sc)
        except SkillRuntimeError as e:
            if e.located or e.kind in _UNLOCATED_KINDS:
                raise
            # the innermost failing expression is named once (`in `<code>``), so a runtime error says WHERE it happened, not only what failed
            err = SkillRuntimeError(e.kind, f"{e.message} in `{_snippet(n)}`")
            err.located = True
            raise err from None

    def e_Constant(self, n, sc):
        return n.value

    def e_Name(self, n, sc):
        name = n.id
        v = sc.lookup_or_missing(name)
        if v is not _MISSING:
            return v
        v = self.program.globals.get(name, _MISSING)
        if v is not _MISSING:
            return v
        v = self.builtins.get(name, _MISSING)
        if v is not _MISSING:
            return v
        raise SkillRuntimeError("name", f"undefined name {name!r}")

    def e_Tuple(self, n, sc):
        out = tuple(self.ev(e, sc) for e in n.elts)
        self._grow(len(out))
        return out

    def e_List(self, n, sc):
        out = [self.ev(e, sc) for e in n.elts]
        self._grow(len(out))
        return out

    def e_Set(self, n, sc):
        items = [self.ev(e, sc) for e in n.elts]
        if not all(_hashable(i) for i in items):
            raise SkillRuntimeError("type", "set members must be numbers, booleans, None or tuples of those")
        self._grow(len(items))
        return set(items)

    def e_Dict(self, n, sc):
        out = {}
        for k, v in zip(n.keys, n.values):
            key = self.ev(k, sc)
            if not _hashable(key):
                raise SkillRuntimeError("type", "dict keys must be numbers, booleans, None or tuples of those")
            out[key] = self.ev(v, sc)
        self._grow(len(out))
        return out

    def e_UnaryOp(self, n, sc):
        v = self.ev(n.operand, sc)
        if isinstance(n.op, ast.Not):
            return not v
        if not isinstance(v, _NUM):
            raise SkillRuntimeError("type", "unary operator needs a number")
        return self._num(-v if isinstance(n.op, ast.USub) else +v)

    def e_BoolOp(self, n, sc):
        v = None
        for e in n.values:
            v = self.ev(e, sc)
            if isinstance(n.op, ast.And) and not v:
                return v
            if isinstance(n.op, ast.Or) and v:
                return v
        return v

    def e_IfExp(self, n, sc):
        return self.ev(n.body if self.ev(n.test, sc) else n.orelse, sc)

    def e_BinOp(self, n, sc):
        return self.binop(n.op, self.ev(n.left, sc), self.ev(n.right, sc))

    def binop(self, op, a, b):
        if isinstance(a, _SEQ) and type(a) is type(b) and isinstance(op, ast.Add):
            self._grow(len(a) + len(b))
            return a + b
        if not (isinstance(a, _NUM) and isinstance(b, _NUM)):
            raise SkillRuntimeError("type", f"unsupported operand types for {type(op).__name__}: {type(a).__name__}, {type(b).__name__}")
        try:
            if isinstance(op, ast.Add):
                r = a + b
            elif isinstance(op, ast.Sub):
                r = a - b
            elif isinstance(op, ast.Mult):
                r = a * b
            elif isinstance(op, ast.Div):
                r = a / b
            elif isinstance(op, ast.FloorDiv):
                r = a // b
            elif isinstance(op, ast.Mod):
                r = a % b
            else:
                raise SkillRuntimeError("type", "unsupported operator")
        except ZeroDivisionError:
            raise SkillRuntimeError("zero_division", "division by zero")
        return self._num(r)

    def e_Compare(self, n, sc):
        left, left_node = self.ev(n.left, sc), n.left
        for op, right_node in zip(n.ops, n.comparators):
            right = self.ev(right_node, sc)
            try:
                ok = self.compare(op, left, right)
            except SkillRuntimeError as e:
                if e.kind == "type" and (left is None or right is None):    # say WHERE: the expression and the operand that was None (kind unchanged)
                    culprit = left_node if left is None else right_node
                    err = SkillRuntimeError("type", f"{e.message} in `{_snippet(n)}` (`{_snippet(culprit)}` is None)")
                    err.located = True
                    raise err from None
                raise
            if not ok:
                return False
            left, left_node = right, right_node
        return True

    @staticmethod
    def compare(op, a, b):
        if isinstance(op, ast.Eq):
            return a == b
        if isinstance(op, ast.NotEq):
            return a != b
        if isinstance(op, ast.Is):                 # validate_source guarantees the right side is None
            return a is None
        if isinstance(op, ast.IsNot):
            return a is not None
        if isinstance(op, (ast.In, ast.NotIn)):
            if isinstance(b, Rec) or not isinstance(b, _ITERABLE):
                raise SkillRuntimeError("type", "`in` needs a tuple, list, set, dict, range or string")
            if isinstance(b, (set, frozenset, dict)) and not _hashable(a):
                raise SkillRuntimeError("type", "unhashable value in membership test")
            r = a in b
            return r if isinstance(op, ast.In) else not r
        ok = (isinstance(a, _NUM) and isinstance(b, _NUM)) or (isinstance(a, tuple) and isinstance(b, tuple)) or \
             (isinstance(a, str) and isinstance(b, str)) or (isinstance(a, list) and isinstance(b, list))
        if not ok:
            raise SkillRuntimeError("type", f"cannot order {type(a).__name__} and {type(b).__name__}")
        try:
            return a < b if isinstance(op, ast.Lt) else a <= b if isinstance(op, ast.LtE) else a > b if isinstance(op, ast.Gt) else a >= b
        except TypeError:
            raise SkillRuntimeError("type", "values are not comparable")

    def e_Attribute(self, n, sc):
        obj = self.ev(n.value, sc)
        if isinstance(obj, Rec):
            return obj.get(n.attr)
        raise SkillRuntimeError("type", f"{type(obj).__name__} has no attribute {n.attr!r}")

    def e_Subscript(self, n, sc):
        obj = self.ev(n.value, sc)
        if isinstance(n.slice, ast.Slice):
            parts = [None if p is None else self.ev(p, sc) for p in (n.slice.lower, n.slice.upper, n.slice.step)]
            if not isinstance(obj, (tuple, list, str)) or any(p is not None and (isinstance(p, bool) or not isinstance(p, int)) for p in parts):
                raise SkillRuntimeError("type", "slicing needs a tuple/list/string and integer bounds")
            if parts[2] == 0:
                raise SkillRuntimeError("bad_argument", "slice step cannot be zero")
            out = obj[slice(*parts)]
            self._grow(len(out))
            return out
        idx = self.ev(n.slice, sc)
        try:
            if isinstance(obj, Rec):
                return obj.get(idx) if isinstance(idx, str) else self._bad_index()
            if isinstance(obj, dict):
                if not _hashable(idx):
                    raise SkillRuntimeError("type", "unhashable dict key")
                return obj[idx]
            if isinstance(obj, (tuple, list, str, range)) and isinstance(idx, int) and not isinstance(idx, bool):
                return obj[idx]
        except (IndexError, KeyError):
            raise SkillRuntimeError("bad_argument", f"index {idx!r} out of range")
        raise SkillRuntimeError("type", f"cannot index {type(obj).__name__} with {type(idx).__name__}")

    @staticmethod
    def _bad_index():
        raise SkillRuntimeError("type", "state records are indexed by field name")

    def e_Lambda(self, n, sc):
        return UserFunction("<lambda>", [a.arg for a in n.args.args], n.body, sc, True)

    def e_ListComp(self, n, sc):
        out = []
        self._comprehend(n.generators, 0, _Scope(sc), lambda s: out.append(self.ev(n.elt, s)))
        self._grow(len(out))
        return out

    e_GeneratorExp = e_ListComp

    def _comprehend(self, gens, i, scope, emit):
        if i == len(gens):
            emit(scope)
            return
        g = gens[i]
        for item in self.iterate(self.ev(g.iter, scope)):
            self.charge()
            inner = _Scope(scope)
            self.assign(g.target, item, inner)
            if all(self.ev(c, inner) for c in g.ifs):
                self._comprehend(gens, i + 1, inner, emit)

    def iterate(self, v):
        if isinstance(v, (tuple, list, range, str)):
            return list(v) if isinstance(v, (list, str)) else v
        if isinstance(v, (set, frozenset)):
            return sorted(v)                # a set is iterated in sorted order, so results never depend on hash order
        if isinstance(v, dict):
            return list(v)
        raise SkillRuntimeError("type", f"{type(v).__name__} is not iterable")

    def e_Call(self, n, sc):
        kwargs = {k.arg: self.ev(k.value, sc) for k in n.keywords}
        if isinstance(n.func, ast.Attribute):
            obj = self.ev(n.func.value, sc)
            if isinstance(obj, Rec):
                fn = obj.get(n.func.attr)
            else:
                return self.method(obj, n.func.attr, [self.ev(a, sc) for a in n.args])
        else:
            fn = self.ev(n.func, sc)
        args = [self.ev(a, sc) for a in n.args]
        if isinstance(fn, UserFunction):
            if kwargs:
                raise SkillRuntimeError("type", "user functions take positional arguments only")
            return self.call(fn, args)
        if callable(fn) and getattr(fn, "_skill_builtin", False):
            self.charge(1)
            return fn(self, *args, **kwargs)
        raise SkillRuntimeError("type", f"{type(fn).__name__} object is not callable")


    def method(self, obj, name, args):
        self.charge(1)
        if isinstance(obj, list):
            if name == "append" and len(args) == 1:
                self._grow(1, len(obj) + 1)
                obj.append(args[0])
                return None
            if name == "pop" and len(args) <= 1 and obj:
                try:
                    return obj.pop(*args) if not args else obj.pop(self._int(args[0]))
                except IndexError:
                    raise SkillRuntimeError("bad_argument", "pop index out of range")
            if name == "extend" and len(args) == 1:
                items = list(self.iterate(args[0]))
                self._grow(len(items), len(obj) + len(items))
                obj.extend(items)
                return None
            if name == "index" and len(args) == 1:
                return self._index(obj, args[0])
        elif isinstance(obj, tuple) and name == "index" and len(args) == 1:
            return self._index(obj, args[0])
        elif isinstance(obj, set):
            if name in ("add", "discard") and len(args) == 1 and _hashable(args[0]):
                if name == "add":
                    self._grow(1, len(obj) + 1)
                    obj.add(args[0])
                else:
                    obj.discard(args[0])
                return None
        elif isinstance(obj, dict):
            if name == "get" and 1 <= len(args) <= 2 and _hashable(args[0]):
                return obj.get(args[0], args[1] if len(args) == 2 else None)
            if name in ("keys", "values", "items") and not args:
                return tuple(obj if name == "keys" else obj.values() if name == "values" else obj.items())
        raise SkillRuntimeError("type", f"{type(obj).__name__} has no method {name!r} with these arguments")

    @staticmethod
    def _int(v):
        if isinstance(v, bool) or not isinstance(v, int):
            raise SkillRuntimeError("type", "integer expected")
        return v

    @staticmethod
    def _index(seq, v):
        try:
            return seq.index(v)
        except ValueError:
            raise SkillRuntimeError("bad_argument", "value not in sequence")


_STMT_DISPATCH = {
    getattr(ast, name[2:]): getattr(Interpreter, name)
    for name in dir(Interpreter) if name.startswith("s_") and hasattr(ast, name[2:])
}
_EXPR_DISPATCH = {
    getattr(ast, name[2:]): getattr(Interpreter, name)
    for name in dir(Interpreter) if name.startswith("e_") and hasattr(ast, name[2:])
}


class Program:
    """A validated skill: the syntax tree plus its frozen module-level constants and functions."""

    def __init__(self, tree, builtins):
        self.tree, self.globals = tree, {}
        scratch = Interpreter(self, builtins, step_budget=10_000)
        scope = _Scope()
        for stmt in tree.body:
            if isinstance(stmt, ast.FunctionDef):
                self.globals[stmt.name] = UserFunction(stmt.name, [a.arg for a in stmt.args.args], stmt.body)
            elif isinstance(stmt, ast.Assign):
                self.globals[stmt.targets[0].id] = _freeze(scratch.ev(stmt.value, scope))


def compile_program(source, builtins, known_names):
    """validate_source + build a Program. Raises SkillValidationError (also for constants that fail to evaluate)."""
    tree = validate_source(source, known_names)
    try:
        return Program(tree, builtins)
    except SkillRuntimeError as e:
        raise SkillValidationError([f"module-level constant failed to evaluate: {e.message}"])


def run_program(program, builtins, entry, args, step_budget=DEFAULT_STEP_BUDGET, wall_seconds=DEFAULT_WALL_SECONDS):
    """Run entry(*args). Returns (value, steps). Raises SkillRuntimeError for any execution failure; unexpected Python
    exceptions raised inside the interpreter are converted too, so a skill can never crash its caller."""
    it = Interpreter(program, builtins, step_budget, wall_seconds)
    try:
        value = it.call_entry(entry, args)
    except SkillRuntimeError:
        raise
    except (_Break, _Continue):
        raise SkillRuntimeError("runtime", "break/continue outside a loop")
    except RecursionError:
        raise SkillRuntimeError("budget", "recursion too deep")
    except MemoryError:
        raise SkillRuntimeError("memory", "out of memory")
    except (TypeError, ValueError, IndexError, KeyError, AttributeError, OverflowError, ZeroDivisionError) as e:
        raise SkillRuntimeError("runtime", f"{type(e).__name__}: {e}")
    return value, it.steps


def builtin(fn):
    """Mark a host function as callable from skills (first argument is the Interpreter)."""
    fn._skill_builtin = True
    return fn
