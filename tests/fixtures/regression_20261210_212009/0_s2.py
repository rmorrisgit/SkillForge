CAPABILITY_KIND = "predictive"
HORIZON = 20
CONTINUATION = 'controller'

def applies(state):
    return state.pellets_remaining < 5 and all(state.tiles[y][x] != DOT for x in range(1, 28) for y in range(1, 31) if (x, y) != state.player.tile)

def score(state, outcome):
    if outcome.game_over or outcome.level_cleared:
        return None
    if outcome.pellets_eaten == 0:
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
