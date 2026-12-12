# HUMAN REFERENCE (PGD-3 feasibility control). NOT autonomous discovery: written by a person after studying planner traces, using only the reactive skill API
# (docs/SKILL_API.md: state fields and plain helpers, no simulator, no planner). Purpose: show whether the reactive interface can EXPRESS an escape strategy
# that keeps pellet progress; it is never registered as a discovered capability.
#
# Strategy (what, not a script of moves): pick the move after which Pac-Man reaches the most nearby tiles before every dangerous ghost can (escape room,
# measured on maze distances), prefer routes toward pellets that stay on Pac-Man's side of the ghosts, keep the current heading when scores are close, never step
# next to a ghost, and hand control back (None) as soon as no dangerous ghost is within 10 maze steps.
RADIUS = 5
TRIGGER = 10


def room(pd, gmap, x0, y0):
    total = 0
    safe = 0
    for y in range(max(y0 - RADIUS, 0), min(y0 + RADIUS + 1, 31)):
        for x in range(max(x0 - RADIUS, 0), min(x0 + RADIUS + 1, 28)):
            p = pd[y][x]
            if p > 0 and p <= RADIUS:
                total += 1
                g = gmap[y][x]
                if g < 0 or p < g:
                    safe += 1
    if total == 0:
        return 0.0
    return safe / total


def skill(state):
    ghosts = [g.tile for g in state.ghosts if g.dangerous]
    if not ghosts:
        return None
    me = state.player.tile
    near = nearest(state, me, ghosts)
    if near is None or near[1] > TRIGGER:
        return None
    gmap = distance_map(state, tuple(ghosts), 16)
    pellets = find_tiles(state, DOT) + find_tiles(state, POWER_PELLET)
    safe_pellets = [t for t in pellets if manhattan(t, me) <= 10 and (gmap[t[1]][t[0]] < 0 or gmap[t[1]][t[0]] >= 4)]
    best = None
    best_score = None
    for a, t in moves(state, me):
        if a not in state.legal_actions:
            continue
        g = gmap[t[1]][t[0]]
        if g >= 0 and g <= 1:
            continue
        pd = distance_map(state, t, 10)
        s = 10.0 * room(pd, gmap, t[0], t[1])
        if safe_pellets:
            d = min([pd[p[1]][p[0]] for p in safe_pellets if pd[p[1]][p[0]] >= 0], default=None)
            if d is not None:
                s -= 0.2 * d
        if a == state.player.direction:
            s += 0.5
        if best_score is None or s > best_score:
            best = a
            best_score = s
    return best
