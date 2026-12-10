"""Scripted replies for the PREDICTIVE discovery demonstration (`python -m skillforge.discovery demo-predictive`). Not discovery: every reply
below was written by hand, the run's origin is "mock" and anything it registers is origin "mock_predictive" (never usable as an LLM result).

The script walks the predictive pathway through: an objective; a reply that writes skill(state) instead of a scoring function (rejected as
unreadable, repaired by a targeted request); a scoring function that the evaluator rejects (it prefers futures that lose a life); and a
scoring function that passes the predictive development evaluation and is registered in the predictive library with its provenance."""
import json

OBJECTIVE = {
    "name": "predictive_escape",
    "description": "Near a dangerous ghost, take the move whose simulated future keeps the most distance from dangerous ghosts.",
    "weakness": "Mock script: scripted objective for the predictive-pathway demonstration.",
    "situation": "danger_near", "metric": "danger_distance_gain", "min_effect": 0.3, "min_coverage": 0.3,
    "rationale": "Scripted objective for the predictive-pathway demonstration.",
}

# 1. not a scoring function: rejected before evaluation (compose error), then repaired
P1_NO_SCORE = '''\
def skill(state):
    return NOOP
'''

# 2. a valid scoring function with the wrong preference: it prefers futures that LOSE a life (rejected by the evaluator)
P2_WRONG = '''\
HORIZON = 12

def applies(state):
    d = danger_distance(state, state.player.tile)
    return d is not None and d <= 6

def score(state, outcome):
    if outcome.life_lost:
        return 100
    return -outcome.end_danger_distance
'''

# 3. keeps away from ghosts in the simulated future
P3_ESCAPE = '''\
HORIZON = 16
PARAM_NEAR = 6
PARAM_NEAR_MIN = 3
PARAM_NEAR_MAX = 10

def applies(state):
    d = danger_distance(state, state.player.tile)
    return d is not None and d <= PARAM_NEAR

def score(state, outcome):
    if outcome.life_lost:
        return -1000 + outcome.death_step
    far = outcome.end_danger_distance
    if far < 0:
        far = 20
    return 10 * min(far, 20) + outcome.end_safe_tiles + outcome.pellets_eaten
'''


def _programmer(name, description, applicability, source):
    return json.dumps({"name": name, "description": description, "applicability": applicability, "source": source})


SCRIPT = {
    "curriculum": [json.dumps(OBJECTIVE)],
    "programmer": [
        _programmer("escape_v1", "Keeps going.", "always", P1_NO_SCORE),
        _programmer("escape_v1", "Prefers far futures (repaired reply).", "near a dangerous ghost", P2_WRONG),
        _programmer("escape_v3", "Prefers simulated futures far from dangerous ghosts with escape room.", "a dangerous ghost within PARAM_NEAR steps", P3_ESCAPE),
    ],
    "critic": [json.dumps({"verdict": "revise", "summary": "Scripted critique: the score rewards losing a life.", "issues": ["Measured: see the report"],
                           "instructions": ["Return a low score when outcome.life_lost is True."]})],
}
