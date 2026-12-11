CAPABILITY_KIND = "predictive"
HORIZON = 20

CONTINUATION = 'controller'

PARAM_RADIUS = 10
PARAM_RADIUS_MIN = 5
PARAM_RADIUS_MAX = 15

def applies(state):
    return state.pellets_remaining > 0

def score(state, outcome):
    if outcome.game_over or outcome.level_cleared:
        return None
    if outcome.pellets_eaten == 0:
        return None
    if outcome.pellets_eaten == 1:
        return outcome.pellet_distance_gain
    if outcome.pellets_eaten == 2:
        return outcome.pellet_distance_gain * 2
    return outcome.pellet_distance_gain * 3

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
