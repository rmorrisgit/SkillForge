def skill(state):
    if not state.ghosts:
        return None

    frightened_ghosts = [g for g in state.ghosts if g.mode == 3]
    if not frightened_ghosts:
        return None

    nearest_ghost = min(frightened_ghosts, key=lambda g: maze_distance(state, state.player.tile, g.tile))
    if maze_distance(state, state.player.tile, nearest_ghost.tile) <= 8:
        return first_action(state, state.player.tile, nearest_ghost.tile)
    else:
        return None
