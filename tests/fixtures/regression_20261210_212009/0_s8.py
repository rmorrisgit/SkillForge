CAPABILITY_KIND = "predictive"
HORIZON = 20

CONTINUATION = "controller"

PARAM_MIN_PELLETS = 50
PARAM_MAX_PELLETS = 200
PARAM_LIMIT = 100

def applies(state):
    return state.pellets_remaining < PARAM_LIMIT

def score(state, outcome):
    if outcome.game_over or outcome.level_cleared:
        return None
    if outcome.pellets_eaten == 0:
        return -1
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
