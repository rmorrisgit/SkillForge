CAPABILITY_KIND = "predictive"
HORIZON = 20

CONTINUATION = "controller"

PARAM_RADIUS = 5
PARAM_RADIUS_MIN = 3
PARAM_RADIUS_MAX = 7

def applies(state):
    if state.player.blocked:
        return False
    return True

def score(state, outcome):
    if outcome.game_over or outcome.level_cleared:
        return None

    current_distance = maze_distance(state, state.player.tile, state.power_pellets[0]) if state.power_pellets else float('inf')
    future_distance = maze_distance(state, outcome.end_tile, state.power_pellets[0]) if outcome.end_tile and state.power_pellets else float('inf')

    return (current_distance - future_distance) * 100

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
