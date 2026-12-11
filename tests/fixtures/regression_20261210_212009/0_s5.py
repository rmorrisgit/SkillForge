CAPABILITY_KIND = 'predictive'
HORIZON = 20
CONTINUATION = 'controller'
PARAM_RADIUS = 5
PARAM_MIN_RADIUS = 3
PARAM_MAX_RADIUS = 7

def none_as_far(value):
    if value is None:
        return 1000000
    return value

def applies(state):
    return state.pellets_remaining < 100 and none_as_far(danger_distance(state, state.player.tile)) > PARAM_RADIUS

def score(state, outcome):
    if outcome.game_over or outcome.level_cleared:
        return None
    return outcome.pellet_distance_gain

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
