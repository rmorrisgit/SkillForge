CAPABILITY_KIND = "predictive"
HORIZON = 20

CONTINUATION = 'controller'

PARAM_PELLET_PROGRESS = 0.2
PARAM_LIFE_LOSS = -10

def applies(state):
    return True

def score(state, outcome):
    if outcome.life_lost:
        return PARAM_LIFE_LOSS

    pellets_eaten = outcome.pellets_eaten
    pellet_progress = PARAM_PELLET_PROGRESS * pellets_eaten

    return pellet_progress

def skill(state):
    if not applies(state):
        return None
    best = None
    best_value = None
    tied = False
    for outcome in predict(state, HORIZON, CONTINUATION):
        value = score(state, outcome)
        if value is None:
            continue
        if best_value is None or value > best_value:
            best = outcome.action
            best_value = value
            tied = False
        elif value == best_value:
            tied = True
    if tied:
        return None
    return best
