"""Feasibility study: can tunable numbers be found in a skill automatically, without the skill declaring them? (docs/SEARCH.md)  NOT used by the workflow.

    python -m diagnostics.numeric_literals runs/exp_search_p3 runs/exp_sampling [--action-range 0 4] [--out runs/diagnostics/numeric_literals.json] [--show 3]

Every numeric literal in a generated skill is labelled by purely syntactic, environment-independent rules:
  tunable      a decision threshold (also a positional int > 1 passed to a call, e.g. `danger_tiles(state, 2)`): a float, or an int compared with something (`x < 6`, `d <= 2`), or the value of a keyword argument (`limit=5`, `radius=3`), or a
               multiplicative/additive factor inside an expression that is then compared
  action_id    an int returned from the skill or compared with / assigned to something named action/move/direction, and inside the adapter's action range
  structural   an index or slice (`xs[0]`, `xs[:3]`), a `range()` argument, a unary sign, an `enumerate` start, or an offset of 0 or 1
  constant     everything else (a large int, an int in a container literal, an int in a plain assignment)
The action range is the only environment input and comes from the adapter (default 0..4 here). No Pac-Man names are used. The labels are heuristics: the output keeps the
reason for every label so they can be audited."""
import argparse
import ast
import collections
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ACTIONISH = ("action", "move", "direction", "act", "dir")


def _name(node):
    if isinstance(node, ast.Name):
        return node.id.lower()
    if isinstance(node, ast.Attribute):
        return node.attr.lower()
    return ""


def classify_literals(source, action_range=(0, 4)):
    """[{line, value, label, reason}] for every int/float literal (bools excluded) in `source`; [] when it does not parse."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    parents = {}
    for p in ast.walk(tree):
        for c in ast.iter_child_nodes(p):
            parents[c] = p
    lo, hi = action_range
    out = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool)):
            continue
        v, par = node.value, parents.get(node)
        label, reason = "constant", "no decision context"
        if isinstance(par, ast.UnaryOp):                       # -1: look through the sign
            node2, par = par, parents.get(par)
        else:
            node2 = node
        if isinstance(par, ast.Subscript) or isinstance(par, ast.Slice) or isinstance(par, ast.Index if hasattr(ast, "Index") else ast.Slice):
            label, reason = "structural", "index or slice"
        elif isinstance(par, ast.Call) and _name(par.func) in ("range", "enumerate", "islice"):
            label, reason = "structural", f"{_name(par.func)} argument"
        elif isinstance(par, ast.Call) and node2 in par.args and isinstance(v, (int, float)) and not (isinstance(v, int) and v in (0, 1)) and _name(par.func) not in ("min", "max", "sum", "round", "abs"):
            label, reason = "tunable", f"positional argument of {_name(par.func) or 'a call'}()"
        elif isinstance(par, ast.keyword):
            label, reason = "tunable", f"keyword argument {par.arg}="
        elif isinstance(par, ast.Return) and isinstance(v, int) and lo <= v <= hi:
            label, reason = "action_id", "returned int inside the action range"
        elif isinstance(par, ast.Compare):
            others = [par.left] + par.comparators
            names = [_name(o) for o in others if o is not node2]
            if isinstance(v, int) and lo <= v <= hi and any(any(a in n for a in ACTIONISH) for n in names):
                label, reason = "action_id", "compared with an action-like name"
            elif isinstance(v, int) and v in (0, 1) and all(isinstance(op, (ast.Eq, ast.NotEq)) for op in par.ops):
                label, reason = "structural", "0/1 equality test (flag or emptiness)"
            elif isinstance(v, int) and v == 0 and any(isinstance(o, ast.Call) and _name(o.func) == "len" for o in others):
                label, reason = "structural", "emptiness test"
            else:
                label, reason = "tunable", "compared with a value"
        elif isinstance(par, ast.BinOp):
            top = par
            while isinstance(parents.get(top), (ast.BinOp, ast.UnaryOp)):
                top = parents[top]
            if isinstance(parents.get(top), ast.Compare) and not (isinstance(v, int) and v in (0, 1)):
                label, reason = "tunable", "factor or offset inside a compared expression"
            elif isinstance(v, int) and v in (0, 1):
                label, reason = "structural", "0/1 offset"
            elif isinstance(v, float):
                label, reason = "tunable", "float factor"
        elif isinstance(v, float):
            label, reason = "tunable", "float literal"
        elif isinstance(par, (ast.Assign, ast.AnnAssign)) and isinstance(v, int) and abs(v) > 1000:
            label, reason = "constant", "large int"
        out.append({"line": node.lineno, "value": v, "label": label, "reason": reason})
    return sorted(out, key=lambda r: (r["line"], str(r["value"])))


def sources(root):
    """(origin, source) for the generated skill sources under a run tree: candidates/*/skill.py and samples.jsonl records with a source."""
    for p in sorted(glob.glob(os.path.join(root, "**", "skill.py"), recursive=True)):
        if "_p" + os.sep not in p and not os.path.dirname(p).endswith("_p"):
            yield p, open(p, encoding="utf-8").read()
    for p in sorted(glob.glob(os.path.join(root, "**", "samples.jsonl"), recursive=True)):
        for i, line in enumerate(open(p, encoding="utf-8")):
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            src = rec.get("source") or rec.get("code")
            if isinstance(src, str):
                yield f"{p}#{i}", src


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--action-range", type=int, nargs=2, default=[0, 4])
    ap.add_argument("--out")
    ap.add_argument("--show", type=int, default=0, help="print N example classified sources")
    a = ap.parse_args(argv)
    seen, per = set(), []
    for root in a.roots:
        for origin, src in sources(root):
            if src in seen:
                continue
            seen.add(src)
            lits = classify_literals(src, tuple(a.action_range))
            per.append({"origin": origin, "literals": lits})
    counts = collections.Counter(l["label"] for r in per for l in r["literals"])
    with_tunable = sum(1 for r in per if any(l["label"] == "tunable" for l in r["literals"]))
    summary = {"distinct_sources": len(per), "literals": dict(counts), "sources_with_a_tunable_literal": with_tunable,
               "sources_with_no_literal": sum(1 for r in per if not r["literals"])}
    print(json.dumps(summary))
    for r in per[:a.show]:
        print(r["origin"])
        for l in r["literals"]:
            print(f"   line {l['line']:3d} {l['value']!s:8s} {l['label']:10s} {l['reason']}")
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump({"summary": summary, "sources": per}, open(a.out, "w", encoding="utf-8"), indent=1)
    return summary


if __name__ == "__main__":
    main()
