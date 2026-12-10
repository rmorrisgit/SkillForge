"""Scripted replies for the MOCK provider (MockProvider). This is a demonstration of the workflow, not discovery.

Every reply below was written by hand. The scripted skills are test fixtures; a library record created from them
has origin "mock" and cannot be enabled in a training manifest. The script walks the workflow through each stage:
a malformed curriculum reply, an objective, a candidate the validator rejects (forbidden import), a valid candidate the
behavioural evaluation rejects (wrong direction), one the gameplay requirements reject (ignores ghosts), critic feedback
after each rejection, and a final candidate that passes every requirement and is registered."""
import json

OBJECTIVE = {
    "name": "approach_nearest_pellet",
    "description": "Take the first step of the shortest path to the nearest dot or power pellet.",
    "weakness": "Mock script: scripted objective for the infrastructure demonstration (see context.json for the real measurements).",
    "situation": "any", "metric": "pellet_distance_gain", "min_effect": 0.5, "min_coverage": 0.5,
    "rationale": "Scripted objective for the infrastructure demonstration.",
}

# 1. rejected by the validator: forbidden import
V1_FORBIDDEN_IMPORT = '''\
import os

def skill(state):
    return os.getcwd()
'''

# 2. valid code, rejected by the behavioural evaluation: heads for the FARTHEST pellet
V2_WRONG_DIRECTION = '''\
def skill(state):
    here = state.player.tile
    targets = find_tiles(state, DOT) + find_tiles(state, POWER_PELLET)
    if not targets:
        return None
    farthest = max(targets, key=lambda t: manhattan(here, t))
    return first_action(state, here, farthest)
'''

# 3. passes the behavioural evaluation, rejected by the gameplay requirements: ignores ghosts
V3_IGNORES_GHOSTS = '''\
def skill(state):
    here = state.player.tile
    found = nearest(state, here, find_tiles(state, DOT) + find_tiles(state, POWER_PELLET))
    if found is None or found[0] == here:
        return None
    return first_action(state, here, found[0])
'''

# 4. passes every stage: the same route, keeping two tiles away from dangerous ghosts
V4_AVOIDS_GHOSTS = '''\
def skill(state):
    here = state.player.tile
    avoid = set()
    for g in state.ghosts:
        if g.dangerous:
            ring = [g.tile]
            avoid.add(g.tile)
            for _ in range(2):
                nxt = []
                for t in ring:
                    for n in neighbors(state, t):
                        if n not in avoid:
                            avoid.add(n)
                            nxt.append(n)
                ring = nxt
    found = nearest(state, here, find_tiles(state, DOT) + find_tiles(state, POWER_PELLET))
    if found is None or found[0] == here:
        return None
    return first_action(state, here, found[0], tuple(sorted(avoid)))
'''


def _programmer(name, description, applicability, source):
    meta = json.dumps({"name": name, "description": description, "applicability": applicability})
    return f"```json\n{meta}\n```\n```python\n{source}```"


def _critique(verdict, summary, issues, instructions):
    return "```json\n" + json.dumps({"verdict": verdict, "summary": summary, "issues": issues, "instructions": instructions}) + "\n```"


SCRIPT = {
    "curriculum": [
        "I think the controller should collect pellets better.",                  # malformed: re-asked once
        "```json\n" + json.dumps(OBJECTIVE) + "\n```",
    ],
    "programmer": [
        _programmer("pellet_v1", "Find pellets using the OS.", "always", V1_FORBIDDEN_IMPORT),
        _programmer("pellet_v2", "Walk to the farthest pellet.", "always", V2_WRONG_DIRECTION),
        _programmer("pellet_v3", "Walk to the nearest pellet.", "always", V3_IGNORES_GHOSTS),
        _programmer("approach_nearest_pellet", "Walk to the nearest pellet while keeping two tiles from dangerous ghosts.",
                    "Any state with a reachable pellet.", V4_AVOIDS_GHOSTS),
    ],
    "critic": [
        _critique("revise", "The code imports os, which the skill language forbids, and returns a path string, not an action.",
                  ["import is not allowed", "return value must be an action id"],
                  ["Remove the import.", "Use find_tiles, nearest and first_action to choose an action id."]),
        _critique("revise", "The skill runs but its effect is negative: it heads for the farthest pellet.",
                  ["metric pellet_distance_gain is negative in the failure examples"],
                  ["Use the NEAREST pellet: nearest(state, here, targets)."]),
        _critique("revise", "The evaluator rejected the gameplay requirements: with the skill acting, Pac-Man dies sooner and scores less. "
                            "The route ignores ghosts.",
                  ["survival and death_rate requirements failed in the development gameplay"],
                  ["Pass an `avoid` tuple of tiles close to dangerous ghosts to first_action."]),
        _critique("acceptable", "Short, uses the helpers as intended; no unnecessary complexity.", [], []),
    ],
}
