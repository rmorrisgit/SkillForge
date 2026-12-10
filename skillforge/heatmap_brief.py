"""Heatmap brief: what a gameplay heatmap (skillforge.heatmap) says about WHERE a policy fails, short enough for an agent to read.

    python -m skillforge.heatmap summary runs/<run>/heatmaps/final__sto_fixed__30ep.json        # vs the pathfinding heatmap beside it
    python -m skillforge.heatmap summary <file> --vs runs/<run>/heatmaps/pathfinding__sto_fixed__30ep.json
    python -m skillforge.heatmap summary <file> --vs none --json

brief(rec, reference) turns a heatmap record into a small dict. For each layer (deaths, close calls, pellets left, turn-backs,
standing still, where it goes) it gives the rate per game, the maze areas holding most of it, the hottest tiles and, with a
reference heatmap of the same suite (normally the pathfinding controller on the same starts), the areas and tiles where the
policy does worse than the reference. text(b) renders the brief as a few lines for a prompt. for_run(run_dir) finds a run's
heatmaps and builds its brief, or returns None when the run has none.

A brief holds measurements only: where things happen, not which skill to write. It is meant as context for skill discovery
(the curriculum and the critic), never as an input to an evaluator or to acceptance. Standard library only, so discovery code
can import it without the game engine or the RL stack."""
import argparse, glob, json, os, re

ROWS, COLS = 31, 28
# layer: (name, what one unit is, whether more is worse); "visits" is where the policy spends its time, neither good nor bad
LAYERS = {
    "deaths": ("deaths", "lives lost per game, on the tile Pac-Man was on", True),
    "close_calls": ("close calls", "steps per game with a dangerous ghost within {close} tiles", True),
    "pellets_left": ("pellets left", "pellets still uneaten when the game ended, per game", True),
    "reversals": ("turn-backs", "times per game Pac-Man turned back the way he came", True),
    "stops": ("standing still", "steps per game standing still against a wall", True),
    "visits": ("where it goes", "steps per game spent on the tile", False),
}
POLICY_NAMES = {"final": "final model", "pathfinding": "pathfinding controller", "random": "random moves"}
HOW_TO_READ = ("Gameplay heatmap: counts per maze tile over the suite's games, divided by the number of games. Tiles are (row, column) of "
               "the 31 x 28 maze, row 0 at the top. Areas: left/right tunnel (row 14 edges), ghost house (rows 12-16, columns 10-17), "
               "start (row 23, columns 13-14), else top/middle/bottom x left/centre/right. 'share' is the area's part of the layer's total. "
               "With a reference (same suite, same starts), 'excess' is how much more per game the policy has there than the reference. "
               "Rates are per game, and games differ in length: when the reference plays much longer games, compare shares "
               "rather than per-game counts. These are measurements of where things happen, not instructions.")


def area(r, c):
    """A rough place name for a maze tile (the same names as the Lab's heatmap overlay)."""
    if r == 14 and (c <= 5 or c >= 22):
        return "left tunnel" if c <= 5 else "right tunnel"
    if 12 <= r <= 16 and 10 <= c <= 17:
        return "ghost house"
    if r == 23 and c in (13, 14):
        return "start"
    v = "top" if r <= 9 else "middle" if r <= 20 else "bottom"
    h = "left" if c <= 8 else "centre" if c <= 18 else "right"
    return "centre" if (v, h) == ("middle", "centre") else f"{v} {h}"


def policy_name(p):
    m = re.fullmatch(r"ckpt(\d+)", p or "")
    return POLICY_NAMES.get(p) or (f"checkpoint {int(m.group(1)):,}" if m else str(p))


def _r(v):
    return round(v, 3) if isinstance(v, float) else v


def _per_game(rec, key):
    n = max(int(rec["episodes"]), 1)
    return [v / n for v in rec["layers"][key]]


def _by_area(values):
    out = {}
    for i, v in enumerate(values):
        if v:
            a = area(i // COLS, i % COLS)
            out[a] = out.get(a, 0.0) + v
    return out


def _about(rec):
    s = rec.get("summary") or {}
    mean = lambda k: (s.get(k) or {}).get("mean")
    return {"run": rec["run"], "policy": rec["policy"], "policy_name": policy_name(rec["policy"]), "suite": rec["suite"],
            "games": rec["episodes"], "deterministic": rec.get("deterministic"), "noop_max": rec.get("noop_max"),
            "steps_per_game": _r(mean("steps")), "score_per_game": _r(mean("score")), "deaths_per_game": _r(mean("deaths")), "level_completion_rate": _r(s.get("completion_rate"))}


def differences(rec, ref):
    """Why two heatmaps are not a like-for-like comparison (empty when they are)."""
    out = [f"{k} differs ({rec.get(k)!r} vs {ref.get(k)!r})" for k in ("suite", "deterministic", "noop_max", "seed")
           if rec.get(k) != ref.get(k)]
    return out + (["the mazes differ"] if rec.get("maze") != ref.get("maze") else [])


def brief(rec, reference=None, top_areas=3, top_tiles=3):
    """The brief of one heatmap record, compared with a reference record when given (see the module docstring)."""
    if reference is not None and reference.get("maze") != rec.get("maze"):
        raise ValueError("the reference heatmap is of a different maze")
    close = rec.get("close_tiles", 2)
    out = {"how_to_read": HOW_TO_READ, "policy": _about(rec)}
    if reference is not None:
        out["reference"] = _about(reference)
        out["reference"]["not_comparable_because"] = differences(rec, reference)
    layers = {}
    for key, (name, unit, worse) in LAYERS.items():
        v = _per_game(rec, key)
        rv = _per_game(reference, key) if reference is not None else None
        total, areas = sum(v), _by_area(v)
        rareas = _by_area(rv) if rv else {}
        rtotal = sum(rv) if rv else 0.0
        entry = {"name": name, "unit": unit.format(close=close), "per_game": _r(total)}
        if rv:
            entry["reference_per_game"] = _r(rtotal)
        top = sorted(areas, key=lambda a: -areas[a])[:top_areas]
        entry["areas"] = [dict({"area": a, "per_game": _r(areas[a]), "share": _r(areas[a] / total)},
                               **({"reference_per_game": _r(rareas.get(a, 0.0)), "reference_share": _r(rareas.get(a, 0.0) / rtotal if rtotal else 0.0)}
                                  if rv else {})) for a in top]
        hot = sorted((i for i, x in enumerate(v) if x), key=lambda i: -v[i])[:top_tiles]
        entry["tiles"] = [dict({"row": i // COLS, "col": i % COLS, "area": area(i // COLS, i % COLS), "per_game": _r(v[i])},
                               **({"reference_per_game": _r(rv[i])} if rv else {})) for i in hot]
        # pellets are counted in the level each game ended in: when one side clears levels and the other does not, the two
        # counts come from different levels and are not compared
        levels_differ = (key == "pellets_left" and rv is not None
                         and (rec.get("summary") or {}).get("completion_rate") != (reference.get("summary") or {}).get("completion_rate"))
        if levels_differ:
            entry["note"] = ("counted in the level each game ended in, and the two policies clear level 1 at different rates, "
                             "so these counts come from different levels and are not compared")
        if rv and worse and not levels_differ:
            excess = {a: areas.get(a, 0.0) - rareas.get(a, 0.0) for a in set(areas) | set(rareas)}
            entry["worse_than_reference"] = [{"area": a, "per_game": _r(areas.get(a, 0.0)), "reference_per_game": _r(rareas.get(a, 0.0)),
                                              "excess": _r(excess[a])}
                                             for a in sorted(excess, key=lambda a: -excess[a])[:top_areas] if excess[a] > 0]
            tex = sorted((i for i in range(len(v)) if v[i] > rv[i]), key=lambda i: rv[i] - v[i])[:top_tiles]
            entry["worse_tiles"] = [{"row": i // COLS, "col": i % COLS, "area": area(i // COLS, i % COLS), "per_game": _r(v[i]),
                                     "reference_per_game": _r(rv[i]), "excess": _r(v[i] - rv[i])} for i in tex]
        layers[key] = entry
    out["layers"] = layers
    return out


def _num(v):
    return "—" if v is None else f"{v:,.0f}" if abs(v) >= 100 else f"{v:.2f}" if abs(v) < 10 else f"{v:.1f}"


def _pct(v):
    return f"{100 * v:.0f}%"


def text(b):
    """The brief as a few plain lines (for a prompt or a terminal)."""
    def who(p):
        return (f"{p['run']} · {p['policy_name']} · suite {p['suite']} · {p['games']} games ({_num(p['steps_per_game'])} steps and score {_num(p['score_per_game'])} per game, "
                f"{_num(p['deaths_per_game'])} deaths per game, level 1 cleared in {_pct(p['level_completion_rate'] or 0)})")
    ref = b.get("reference")
    lines = [b["how_to_read"], "Heatmap: " + who(b["policy"])]
    if ref:
        lines.append("Reference: " + who(ref) + (f". NOT like for like: {'; '.join(ref['not_comparable_because'])}"
                                                 if ref["not_comparable_because"] else ", same suite and starts"))
    for key, e in b["layers"].items():
        r = ref is not None
        head = f"- {e['name']} ({e['unit']}): {_num(e['per_game'])}" + (f" (reference {_num(e['reference_per_game'])})" if r else "")
        if not e["areas"]:
            lines.append(head + "; none recorded")
            continue
        most = ", ".join(f"{a['area']} {_pct(a['share'])}" + (f" (reference {_pct(a['reference_share'])})" if r else "") for a in e["areas"])
        tiles = ", ".join(f"({t['row']}, {t['col']}) {t['area']} {_num(t['per_game'])}" + (f" (reference {_num(t['reference_per_game'])})" if r else "")
                          for t in e["tiles"])
        line = f"{head}. Most in: {most}. Hottest tiles: {tiles}."
        if e.get("note"):
            line += f" Note: {e['note']}."
        if e.get("worse_than_reference"):
            line += " Worse than the reference most in: " + ", ".join(f"{w['area']} +{_num(w['excess'])} per game" for w in e["worse_than_reference"]) + "."
        lines.append(line)
    return "\n".join(lines)


def load(path):
    with open(path) as f:
        return json.load(f)


def find_reference(path, policy="pathfinding"):
    """The reference heatmap beside a heatmap file: same folder and suite, the reference policy, the same number of games if
    there is one, else the most games. None when there is none, or when the file is itself that reference."""
    rec = load(path)
    if rec.get("policy") == policy:
        return None
    files = glob.glob(os.path.join(os.path.dirname(path), f"{policy}__{rec['suite']}__*ep.json"))
    games = lambda f: int(re.search(r"__(\d+)ep\.json$", f).group(1))
    if not files:
        return None
    same = [f for f in files if games(f) == rec["episodes"]]
    return same[0] if same else max(files, key=games)


def for_run(run_dir, suite="sto_fixed", top_areas=3, top_tiles=3):
    """The brief of a run's final-model heatmap on a suite (the one with the most games) against the pathfinding heatmap
    beside it; None when the run has no such heatmap. Make them with skillforge.heatmap (the Lab makes one per model when a run finishes)."""
    files = glob.glob(os.path.join(run_dir, "heatmaps", f"final__{suite}__*ep.json"))
    if not files:
        return None
    path = max(files, key=lambda f: int(re.search(r"__(\d+)ep\.json$", f).group(1)))
    ref = find_reference(path)
    return brief(load(path), load(ref) if ref else None, top_areas, top_tiles)


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m skillforge.heatmap summary", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("file", help="a heatmap file, runs/<run>/heatmaps/<policy>__<suite>__<N>ep.json")
    p.add_argument("--vs", default="auto", help="reference heatmap file; 'auto' (default) = the pathfinding heatmap of the same "
                                                "suite beside it, if any; 'none' = no reference")
    p.add_argument("--areas", type=int, default=3, help="areas listed per layer (default 3)")
    p.add_argument("--tiles", type=int, default=3, help="tiles listed per layer (default 3)")
    p.add_argument("--json", action="store_true", help="print the brief as JSON instead of text")
    a = p.parse_args(argv)
    ref = find_reference(a.file) if a.vs == "auto" else None if a.vs == "none" else a.vs
    b = brief(load(a.file), load(ref) if ref else None, a.areas, a.tiles)
    print(json.dumps(b, indent=1) if a.json else text(b))
    return b


if __name__ == "__main__":
    main()
