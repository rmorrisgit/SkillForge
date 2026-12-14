CAPABILITY_KIND = 'predictive'
HORIZON = 60
CONTINUATION = 'controller'

def none_as_far(value):
    if value is None:
        return 1000000
    return value

def applies(state):
    return none_as_far(danger_distance(state, state.player.tile)) <= 6

def score(state, outcome):
    if outcome.game_over or outcome.life_lost:
        return None
    return outcome.pellets_eaten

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
