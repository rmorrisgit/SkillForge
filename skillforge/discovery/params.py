"""Bounded, deterministic parameter optimisation for LLM-written skills. Environment independent: this module knows nothing about any game.

A skill may declare tunable numeric parameters as module-level literals (the only thing the skill language allows at module level besides `def`):

    PARAM_<NAME>      = <int or float literal>      the default the LLM chose; the code uses it like any constant
    PARAM_<NAME>_MIN  = <literal>                   the smallest value the LLM considers reasonable
    PARAM_<NAME>_MAX  = <literal>                   the largest

The names carry no meaning here (a distance cut-off in one game, a board height in another). The optimiser validates the declarations, builds a small grid of values
between the bounds, rewrites ONLY the default literals (the rest of the source is untouched, byte for byte), and searches by coordinate passes: each parameter in turn
is varied while the others keep their best value so far. Candidate variants are first compared by a cheap behaviour fingerprint so that equivalent variants are never
evaluated twice, and the number of expensive evaluations is capped. Selection is a strict improvement over the earlier configuration under a caller-supplied rank key,
so ties keep the earlier (default-closest) configuration and a rerun gives the same answer. The caller supplies `evaluate` (development evidence only); nothing here
can reach a confirmatory pool."""
import ast
from dataclasses import dataclass

PREFIX = "PARAM_"
MAX_PARAMS = 3


class ParamError(ValueError):
    pass


@dataclass(frozen=True)
class Param:
    name: str            # "PARAM_RADIUS"
    default: float
    lo: float
    hi: float
    is_int: bool
    line: int            # 1-based line of the default assignment
    col: int             # UTF-8 byte offsets of the value literal on that line
    end_col: int

    def to_dict(self):
        return {"name": self.name, "default": self.default, "min": self.lo, "max": self.hi, "type": "int" if self.is_int else "float"}


def _literal(node):
    """The number a node stands for when it is an int or float literal (optionally negated), else None."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        v = _literal(node.operand)
        return None if v is None else -v
    return None


def declared(source):
    """(params, problems). `params` are the valid declarations in source order; `problems` explain every rejected or malformed one. A skill with problems still runs
    unchanged; it is just not tunable."""
    try:
        tree = ast.parse(source)
    except SyntaxError as e:
        return [], [f"source does not parse: {e.msg}"]
    consts, problems, twice = {}, [], set()
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id.startswith(PREFIX):
            name = node.targets[0].id
            if name in consts:
                problems.append(f"{name} is assigned more than once")
                twice.add(name)
                continue
            consts[name] = node
    base = [n for n in consts if not (n.endswith("_MIN") or n.endswith("_MAX")) and n not in twice]
    for n in consts:
        if (n.endswith("_MIN") or n.endswith("_MAX")) and n[:-4] not in consts:
            problems.append(f"{n} has no matching {n[:-4]}")
    params = []
    for name in base:
        node = consts[name]
        lo_node, hi_node = consts.get(name + "_MIN"), consts.get(name + "_MAX")
        if lo_node is None or hi_node is None:
            problems.append(f"{name} needs both {name}_MIN and {name}_MAX")
            continue
        value, lo, hi = _literal(node.value), _literal(lo_node.value), _literal(hi_node.value)
        if value is None or lo is None or hi is None:
            problems.append(f"{name}, {name}_MIN and {name}_MAX must be int or float literals")
            continue
        if not lo < hi:
            problems.append(f"{name}_MIN must be below {name}_MAX")
            continue
        if not lo <= value <= hi:
            problems.append(f"{name} = {value} is outside [{lo}, {hi}]")
            continue
        if node.lineno != node.end_lineno:
            problems.append(f"{name} must be assigned on a single line")
            continue
        params.append(Param(name, value, lo, hi, all(isinstance(v, int) for v in (value, lo, hi)), node.lineno, node.value.col_offset, node.value.end_col_offset))
    if len(params) > MAX_PARAMS:
        problems.append(f"at most {MAX_PARAMS} parameters may be declared, found {len(params)}; only the first {MAX_PARAMS} are used")
        params = params[:MAX_PARAMS]
    return params, problems


def _used_names(source):
    """Names read (not assigned) inside any function body of the source."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return set()
    return {n.id for f in ast.walk(tree) if isinstance(f, ast.FunctionDef) for n in ast.walk(f) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}


def declared_names(source):
    """Every module-level PARAM_* name assigned in the source, valid declaration or not (to tell "declared badly" from "not declared")."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    return [n.targets[0].id for n in tree.body if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name) and n.targets[0].id.startswith(PREFIX)]


def validate(source):
    """Declaration check used by the required-declaration mode and by the statistics.

    status  "missing"  no PARAM_* constant at all
            "invalid"  something is declared but malformed (see `messages`), or a valid parameter is never read inside a function
            "valid"    at least one well-formed parameter, no malformed one, every parameter read inside a function
    messages are written for the programmer: each says what to change. Static use is necessary, not sufficient: whether a parameter changes behaviour is measured
    separately (the optimiser skips a skill whose parameters leave the development behaviour unchanged)."""
    params, problems = declared(source)
    names = declared_names(source)
    used = _used_names(source)
    unused = [p.name for p in params if p.name not in used]
    messages = list(problems) + [f"{n} is declared but never used inside a function; use it in a comparison or a calculation that decides what the skill returns" for n in unused]
    if not names:
        status = "missing"
        messages = ["no tunable parameter is declared: add PARAM_<NAME>, PARAM_<NAME>_MIN and PARAM_<NAME>_MAX as literals before `def skill` and use PARAM_<NAME> in the code"]
    elif messages or not params:
        status = "invalid"
        messages = messages or ["the PARAM_* constants do not form a valid declaration (each parameter needs _MIN and _MAX literals)"]
    else:
        status = "valid"
    return {"status": status, "params": [p.to_dict() for p in params], "declared_names": names, "unused": unused, "messages": messages}


def sensitivity(source, fingerprint):
    """Does any declared parameter change the behaviour? `fingerprint(variant_source)` is a cheap behaviour descriptor (equal descriptors = equivalent behaviour). Each
    parameter is moved to its minimum and its maximum with the others at their defaults; a parameter is sensitive when at least one extreme differs from the default
    behaviour. Returns {"sensitive": bool, "parameters": {name: bool}}; an unknown default fingerprint counts as sensitive (nothing can be concluded)."""
    params, _ = declared(source)
    base = {p.name: p.default for p in params}
    ref = fingerprint(source)
    out = {}
    for p in params:
        fps = [fingerprint(apply(source, params, dict(base, **{p.name: v}))) for v in (p.lo, p.hi)]
        out[p.name] = True if ref is None else any(f != ref for f in fps)
    return {"sensitive": any(out.values()), "parameters": out}


def _format(p, value):
    return str(int(round(value))) if p.is_int else repr(round(float(value), 6))


def apply(source, params, values):
    """`source` with the default literals of the named parameters replaced by `values` (dict name -> number). Everything else is unchanged."""
    lines = source.split("\n")
    by_name = {p.name: p for p in params}
    for name, value in values.items():
        p = by_name[name]
        if not p.lo <= value <= p.hi:
            raise ParamError(f"{name} = {value} is outside [{p.lo}, {p.hi}]")
        raw = lines[p.line - 1].encode("utf-8")
        lines[p.line - 1] = (raw[:p.col] + _format(p, value).encode("utf-8") + raw[p.end_col:]).decode("utf-8")
    return "\n".join(lines)


def grid(p, points):
    """Deterministic values for one parameter: `points` evenly spaced values from min to max, plus the default, as ints for an int parameter. Sorted, unique."""
    points = max(int(points), 2)
    vals = {p.lo + (p.hi - p.lo) * i / (points - 1) for i in range(points)} | {p.default}
    vals = {int(round(v)) if p.is_int else round(float(v), 6) for v in vals}
    return sorted(v for v in vals if p.lo <= v <= p.hi)


def schedule(params, points):
    """The values a coordinate pass tries for each parameter, nearest to the default first (ties: the smaller value), the default itself excluded."""
    return {p.name: sorted((v for v in grid(p, points) if v != p.default), key=lambda v: (abs(v - p.default), v)) for p in params}


def optimize(source, evaluate, rank_key, max_evaluations, grid_points=5, fingerprint=None, usable=None, max_variants=64):
    """Coordinate search. Returns a dict (JSON-ready) with the chosen values, the chosen source, the trace of every variant considered and the counts.

    evaluate(variant_source)  -> fitness object (development evidence only); expensive, called at most `max_evaluations` times
    rank_key(fitness)         -> comparable; larger is better; a variant replaces the incumbent only with a strictly larger key
    fingerprint(variant)      -> hashable behaviour descriptor or None (cheap); variants with an already-seen fingerprint are skipped as equivalent
    usable(variant)           -> False for variants that are structurally invalid or unreliable (cheap); they are skipped
    """
    params, problems = declared(source)
    result = {"declared": [p.to_dict() for p in params], "problems": problems, "base_values": {p.name: p.default for p in params}, "trace": [], "evaluations": 0,
              "variants_considered": 0, "equivalent_skipped": 0, "unusable_skipped": 0, "budget": max_evaluations, "grid_points": grid_points, "exhausted": False}
    if not params:
        result.update(chosen_values=result["base_values"], chosen_source=source, changed=False, reason="no valid parameter declaration")
        return result
    seen = set()
    best_values = dict(result["base_values"])

    def consider(values, label):
        variant = apply(source, params, values)
        entry = {"values": dict(values), "label": label}
        result["variants_considered"] += 1
        fp = fingerprint(variant) if fingerprint else None
        if usable is not None and not usable(variant):
            result["unusable_skipped"] += 1
            entry["skipped"] = "unusable"
            result["trace"].append(entry)
            return None
        if fp is not None and fp in seen:
            result["equivalent_skipped"] += 1
            entry["skipped"] = "equivalent behaviour"
            result["trace"].append(entry)
            return None
        if result["evaluations"] >= max_evaluations:
            result["exhausted"] = True
            entry["skipped"] = "budget exhausted"
            result["trace"].append(entry)
            return None
        if fp is not None:
            seen.add(fp)
        fit = evaluate(variant)
        result["evaluations"] += 1
        entry["fitness"] = fit
        result["trace"].append(entry)
        return rank_key(fit)

    best_key = consider(best_values, "defaults")
    for p in params:
        for v in schedule(params, grid_points)[p.name]:
            if result["variants_considered"] >= max_variants or result["evaluations"] >= max_evaluations:
                result["exhausted"] = result["exhausted"] or result["evaluations"] >= max_evaluations
                break
            trial = dict(best_values, **{p.name: v})
            key = consider(trial, f"{p.name}={v}")
            if key is not None and (best_key is None or key > best_key):
                best_key, best_values = key, trial
    changed = best_values != result["base_values"]
    result.update(chosen_values=best_values, chosen_source=apply(source, params, best_values) if changed else source, changed=changed,
                  reason="a configuration with a strictly better development rank key was found" if changed else "the declared defaults were not beaten")
    return result
