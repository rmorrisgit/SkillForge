CAPABILITY_KIND = "predictive"
HORIZON = 20

PARAM_RADIUS = 3
PARAM_RADIUS_MIN = 2
PARAM_RADIUS_MAX = 4

CONTINUATION = 'controller'

def applies(state):
    return state.pellets_remaining < 30

def score(state, outcome):
    if outcome.game_over:
        return None
    pellets_eaten = outcome.pellets_eaten
    pellets_remaining = state.pellets_remaining
    pellets_collected = pellets_eaten - outcome.first_pellet_step
    pellets_left = pellets_remaining - pellets_eaten
    pellets_per_tile = pellets_left / outcome.steps if outcome.steps > 0 else 0
    return pellets_collected + pellets_per_tile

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
