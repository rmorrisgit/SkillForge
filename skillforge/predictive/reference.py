"""HUMAN-REFERENCE predictive capabilities. Written by hand from docs/research/ADVANCED_GAMEPLAY_RESEARCH.md (CAP-2, CAP-6, CAP-8) and the probes of
docs/research/ADVANCED_CAPABILITY_FEASIBILITY.md. They are NOT LLM discoveries: every record made from them carries origin_class "human_reference",
and they live only in a predictive library (skillforge.predictive.library), never in a production library.

Each is a scoring function over simulated outcomes (skillforge.predictive.language); the simulator, the action enumeration and the choice of
the best legal action are the shared skeleton. They are meant to show three distinct strategies, not to be a complete controller:

  margin_escape  survival with a margin: near a dangerous ghost, prefer the move whose simulated future keeps Pac-Man alive longest and ends
                 with the most tiles he reaches before any ghost (escape room), then farther from ghosts, then pellets.
  route_planner  clearing efficiency: away from danger, prefer the move that eats the most pellets, and eats the first one soonest, while ending close to
                 the next pellet, without stranding isolated pellets and without passing close to a ghost.
  pellet_lure    resource timing: while a power pellet remains and no ghost is frightened, prefer eating it only with dangerous ghosts close
                 (then hunt them), otherwise approach it without eating it; never a move whose future loses a life."""
from skillforge.predictive.language import compose

ORIGIN_CLASS = "human_reference"

MARGIN_ESCAPE = '''\
HORIZON = 20
CONTINUATION = "controller"
PARAM_TRIGGER = 7
PARAM_TRIGGER_MIN = 3
PARAM_TRIGGER_MAX = 12

def applies(state):
    d = danger_distance(state, state.player.tile)
    return d is not None and d <= PARAM_TRIGGER

def score(state, outcome):
    if outcome.life_lost:
        return -100000 + 100 * outcome.death_step
    room = min(outcome.end_safe_tiles, 40)
    far = outcome.end_danger_distance
    if far < 0:
        far = 20
    return 10000 + 100 * room + 10 * min(far, 20) + outcome.pellets_eaten
'''

ROUTE_PLANNER = '''\
HORIZON = 20
CONTINUATION = "controller"
PARAM_ORPHAN = 4
PARAM_ORPHAN_MIN = 0
PARAM_ORPHAN_MAX = 12

def applies(state):
    if state.pellets_remaining == 0:
        return False
    d = danger_distance(state, state.player.tile)
    return d is None or d > 5

def score(state, outcome):
    if outcome.life_lost:
        return None
    if outcome.level_cleared:
        return 100000 - outcome.steps
    stranded = outcome.end_isolated_pellets - outcome.isolated_pellets_start
    gap = outcome.end_pellet_distance
    if gap < 0:
        gap = 0
    wait = outcome.first_pellet_step
    if wait < 0:
        wait = outcome.steps
    risk = 0
    if 0 <= outcome.min_ghost_distance <= 3:
        risk = 40
    turn = 0
    if outcome.action == opposite(state.player.direction) and not state.player.blocked:
        turn = 5
    return 10 * outcome.pellets_eaten - 3 * gap - PARAM_ORPHAN * stranded - risk - turn - 4 * wait
'''

PELLET_LURE = '''\
HORIZON = 30
CONTINUATION = "hunt"
PARAM_NEAR = 2
PARAM_NEAR_MIN = 1
PARAM_NEAR_MAX = 4

def applies(state):
    if not state.power_pellets:
        return False
    for g in state.ghosts:
        if g.frightened:
            return False
    d = danger_distance(state, state.player.tile)
    return d is not None and d <= 12

def score(state, outcome):
    if outcome.life_lost:
        return None
    if outcome.power_pellets_eaten > 0:
        if outcome.dangerous_near_power_pellet >= PARAM_NEAR:
            return 1000 + 300 * outcome.ghosts_eaten + 100 * outcome.dangerous_near_power_pellet - outcome.first_power_pellet_step
        return -200 + 300 * outcome.ghosts_eaten
    gap = outcome.end_power_pellet_distance
    if gap < 0:
        return 0
    return 100 - 5 * gap
'''

SOURCES = {"margin_escape": MARGIN_ESCAPE, "route_planner": ROUTE_PLANNER, "pellet_lure": PELLET_LURE}
DESCRIPTIONS = {
    "margin_escape": "Near a dangerous ghost: the move whose simulated future survives longest with the most escape room (human reference, CAP-2).",
    "route_planner": "Away from danger: the move that clears the most pellets soonest over 20 steps without stranding pellets (human reference, CAP-8).",
    "pellet_lure": "With a power pellet left: eat it only with ghosts close, then hunt; otherwise approach it (human reference, CAP-6).",
}


def composed(name):
    return compose(SOURCES[name])


def all_composed():
    return {name: compose(src) for name, src in SOURCES.items()}
