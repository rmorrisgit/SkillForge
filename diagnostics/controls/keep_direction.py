def skill(state):
    # Control capability (PGD-2, hybrid arm E): keep the current heading while it is legal, only when a dangerous ghost is within 6 maze steps.
    # No escape logic: it does not look at where the ghost is or where the heading leads. Observable state only.
    d = state.player.direction
    if d not in state.legal_actions:
        return None
    near = nearest(state, state.player.tile, [g.tile for g in state.ghosts if g.dangerous])
    if near is None or near[1] > 6:
        return None
    return d
