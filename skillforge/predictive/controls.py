"""Control capabilities for capability-architecture experiments. They are NOT strategies and never registered as discoveries.

duration_control   A DURATION-MATCHED CONTROL for route_planner: available exactly where route_planner's own applicability holds (pellets remain and no
                   dangerous ghost within 5 maze steps, or none reachable), it plays a legal move chosen by a fixed arithmetic of the game tick and the
                   action id: deterministic, reproducible, and blind to pellets, ghosts and the maze. Executed as an option it ends where route_planner's
                   applicability ends (and at the shared interruptions and duration bound), so its durations follow the same availability and a
                   multi-step hybrid run with it isolates "extra temporally extended actions" from "useful capability content". It uses the predictive format with HORIZON = 1 only so that it is
                   built, registered, cached and charged like the capability it controls for (the simulated outcome is ignored apart from its action id).
The applicability text is copied from skillforge/predictive/reference.py ROUTE_PLANNER (frozen file; not imported, so that file stays untouched)."""
from skillforge.predictive.language import compose

DURATION_CONTROL = '''\
HORIZON = 1
CONTINUATION = "keep"

def applies(state):
    if state.pellets_remaining == 0:
        return False
    d = danger_distance(state, state.player.tile)
    return d is None or d > 5

def score(state, outcome):
    return (state.time.ticks // 4 * 7 + outcome.action * 13) % 11
'''

SOURCES = {"duration_control": DURATION_CONTROL}
DESCRIPTIONS = {
    "duration_control": ("CONTROL, not a strategy: where route_planner applies, a legal move chosen by fixed arithmetic of the tick and the action id "
                         "(blind to pellets, ghosts and maze). Duration- and availability-matched control for multi-step hybrid PPO."),
}


def composed(name):
    return compose(SOURCES[name])
