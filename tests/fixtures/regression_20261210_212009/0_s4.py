CAPABILITY_KIND = "predictive"
CONTINUATION = "controller"

HORIZON = 16

def applies(state):
    return state.pellets_remaining < 50

def score(state, outcome):
    if outcome.game_over:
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
