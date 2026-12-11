CAPABILITY_KIND = "predictive"
HORIZON = 20

CONTINUATION = 'controller'

PARAM_RADIUS = 5
PARAM_RADIUS_MIN = 3
PARAM_RADIUS_MAX = 7

def applies(state):
    return state.pellets_remaining > 0

def score(state, outcome):
    if outcome.game_over or outcome.level_cleared:
        return None

    current_distance = min(maze_distance(state, state.player.tile, p) for p in state.power_pellets)
    future_distance = min(maze_distance(state, outcome.end_tile, p) for p in state.power_pellets if outcome.end_tile is not None)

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
