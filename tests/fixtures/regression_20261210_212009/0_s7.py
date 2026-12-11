CAPABILITY_KIND = "predictive"
HORIZON = 20

PARAM_RADIUS = 10
PARAM_RADIUS_MIN = 5
PARAM_RADIUS_MAX = 15

CONTINUATION = "controller"

def applies(state):
    return state.pellets_remaining > 0

def score(state, outcome):
    if outcome.game_over or outcome.level_cleared:
        return None

    current_distance = min([maze_distance(state, state.player.tile, p) for p in state.power_pellets])
    next_distance = min([maze_distance(state, state.player.tile + action_to_tile[a], p) for a in state.legal_actions for p in state.power_pellets])

    return next_distance - current_distance + outcome.score_gain

def action_to_tile(action):
    if action == NOOP:
        return (0, 0)
    elif action == UP:
        return (0, -1)
    elif action == DOWN:
        return (0, 1)
    elif action == LEFT:
        return (-1, 0)
    elif action == RIGHT:
        return (1, 0)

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
