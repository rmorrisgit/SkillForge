CAPABILITY_KIND = "predictive"
# HUMAN REFERENCE (cap3 screening, not autonomous discovery): tie-abstain-v2 escape + safe progress within danger<=8.
HORIZON = 40
CONTINUATION = "controller"
TRIGGER = 8

def applies(state):
    d = danger_distance(state, state.player.tile)
    return d is not None and d <= TRIGGER

def score(state, outcome):
    if outcome.game_over or outcome.life_lost:
        return -2000 + outcome.death_step
    if outcome.level_cleared:
        return 2000
    value = 10 * outcome.pellets_eaten + 2.0 * min(outcome.end_safe_tiles, 40)
    d = outcome.end_pellet_distance
    if d is not None and d >= 0:
        value -= 1.0 * d
    if outcome.power_pellets_eaten > 0 and outcome.ghosts_eaten == 0 and outcome.dangerous_near_power_pellet < 1:
        value -= 40 * outcome.power_pellets_eaten
    return value

def skill(state):
    if not applies(state):
        return None
    outcomes = predict(state, HORIZON, CONTINUATION)
    groups = future_groups(state, HORIZON, CONTINUATION)
    best = None
    best_value = None
    tied = False
    for outcome in outcomes:
        value = score(state, outcome)
        if value is None:
            continue
        if best_value is None or value > best_value:
            best = outcome.action
            best_value = value
            tied = False
        elif value == best_value and groups[outcome.action] != groups[best]:
            tied = True
    if tied:
        return None
    return best
