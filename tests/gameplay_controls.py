"""HANDWRITTEN TEST CONTROL for the evaluator. Not a discovery and not a shipped skill: it exists so tests can show that the
gameplay requirements reject a skill that is plausible on its own metric but harmful in play (the case the original
no-harm check wrongly accepted)."""

# Objective: situation danger_near, metric danger_distance_gain. Steps to the neighbour farthest from the nearest dangerous
# ghost. Passes the one-step behavioural requirements, but without memory it walks into dead ends and loses the game early.
FLEE_FIXTURE = '''\
def skill(state):
    ghosts = [g.tile for g in state.ghosts if g.dangerous]
    if not ghosts:
        return None
    here = state.player.tile
    dist = distance_map(state, tuple(ghosts))
    d_here = dist[here[1]][here[0]]
    if d_here < 0 or d_here > 6:
        return None
    best = None
    for action, tile in moves(state, here):
        d = dist[tile[1]][tile[0]]
        if best is None or d > best[0]:
            best = (d, action)
    return best[1] if best else None
'''

FLEE_OBJECTIVE = {"name": "flee_nearby_ghost", "description": "step away from a close ghost", "weakness": "test control",
                  "situation": "danger_near", "metric": "danger_distance_gain", "min_effect": 0.5, "min_coverage": 0.3}
