# HUMAN REFERENCE (PGD-3 feasibility control), predictive, FULL outcome table (adds end_safe_tiles: tiles within 10 steps that Pac-Man reaches strictly
# before every dangerous ghost, documented in knowledge/pacman/predictive.md "Predictive capabilities" but hidden from the plain-outcome bundles KP3/KP4).
# Not autonomous discovery.
HORIZON = 40
CONTINUATION = "controller"
TRIGGER = 10


def applies(state):
    ghosts = [g.tile for g in state.ghosts if g.dangerous]
    if not ghosts:
        return False
    near = nearest(state, state.player.tile, ghosts)
    return near is not None and near[1] <= TRIGGER


def score(state, outcome):
    if outcome.life_lost:
        return -1000 + outcome.death_step
    if outcome.level_cleared:
        return 1000
    value = 10 * outcome.pellets_eaten + 1.5 * min(outcome.end_safe_tiles, 40)
    d = outcome.end_pellet_distance
    if d is not None and d >= 0:
        value -= d
    return value
