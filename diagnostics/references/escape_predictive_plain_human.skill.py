CAPABILITY_KIND = "predictive"
# HUMAN REFERENCE (PGD-3 feasibility control), predictive, PLAIN outcome fields only (the table shown to the KP3/KP4 bundles: no end_safe_tiles).
# Judges simulated futures by survival first, then pellets eaten, then distance to the next pellet, then distance from the nearest dangerous ghost.
# Uses only predict() (first action, controller continuation, horizon 40). Not autonomous discovery.
HORIZON = 40
CONTINUATION = "controller"
TRIGGER = 10

def applies(state):
    ghosts = [g.tile for g in state.ghosts if g.dangerous]
    if not ghosts:
        return False
    near = nearest(state, state.player.tile, ghosts)
    return near is not None and near[1] <= TRIGGER

def score(state, outcome):
    if outcome.life_lost:
        return -1000 + outcome.death_step
    if outcome.level_cleared:
        return 1000
    value = 10 * outcome.pellets_eaten
    d = outcome.end_pellet_distance
    if d is not None and d >= 0:
        value -= d
    g = outcome.end_danger_distance
    if g is not None and g >= 0:
        value += 2 * min(g, 10)
    return value

def skill(state):
    if not applies(state):
        return None
    best = None
    best_value = None
    for outcome in predict(state, HORIZON, CONTINUATION):
        value = score(state, outcome)
        if value is None:
            continue
        if best_value is None or value > best_value:
            best = outcome.action
            best_value = value
    return best
