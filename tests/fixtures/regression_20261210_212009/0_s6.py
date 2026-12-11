CAPABILITY_KIND = "predictive"
HORIZON = 20

CONTINUATION = 'controller'

PARAM_RADIUS = 10
PARAM_RADIUS_MIN = 5
PARAM_RADIUS_MAX = 15

def applies(state):
    if state.player.blocked or state.stats.lives <= 1:
        return False
    return True

def score(state, outcome):
    if outcome.game_over:
        return None
    if outcome.level_cleared:
        return None
    if outcome.pellets_eaten == 0:
        return None

    current_distance = min([maze_distance(state, state.player.tile, p) for p in state.power_pellets])
    future_distance = min([maze_distance(state, outcome.end_tile, p) for p in state.power_pellets])

    return future_distance - current_distance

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
