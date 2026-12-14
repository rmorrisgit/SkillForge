def none_as_far(value):
    if value is None:
        return 1000000
    return value

def skill(state):
    if state.player.blocked:
        return None
    player_tile = state.player.tile
    ghost_tiles = [g.tile for g in state.ghosts if g.dangerous]
    if not ghost_tiles:
        return None
    nearest_ghost = min(ghost_tiles, key=lambda tile: maze_distance(state, player_tile, tile))
    safe_moves = [a for a, t in moves(state, player_tile) if none_as_far(maze_distance(state, t, nearest_ghost)) > none_as_far(maze_distance(state, player_tile, nearest_ghost))]
    if safe_moves:
        return safe_moves[0]
    else:
        return None
