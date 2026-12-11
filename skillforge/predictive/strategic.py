"""The STRATEGIC predictive protocol (opt-in: predictive.protocol = "strategic"; the original protocol is unchanged and stays the default).

Why: the original behaviour stage scores ONE step of geometry (did the first move increase the distance to a ghost or pellet?). Strategies whose value
is delayed (waiting next to a power pellet until ghosts come close, keeping an escape route open, stalling in a safe loop, clearing pellets so none are
stranded) look neutral or harmful on that scale, and the hand-written luring reference is rejected by it before its gameplay is ever measured.

What this protocol measures instead, on the same snapshot-carrying development states and with the same simulator:

    capability branch   from the state's native snapshot, the capability itself plays while it returns a usable action, for up to `commit` steps,
                        then the metric's continuation policy plays, up to the metric's `horizon` steps in total
    reference branch    from the same snapshot, the pathfinding controller's own action, then the same continuation (identical engine, identical
                        start; the futures differ only by what the capability chose)
    random reference    each legal first action followed by the same continuation, averaged (the "beat a random legal action" requirement)

The metric value of a state is f(capability branch) - f(reference branch), with f fixed per metric below (lives, ghosts, tiles of escape room, pellets).
Every requirement of the original behaviour stage is kept with the same names; only the units of min_effect / margin are the metric's own (each metric
declares its floors), and success_fraction is computed over the DECISIVE states (where the two futures differ), because states where the capability
behaves like the controller have identical futures (value exactly 0) by construction. A minimum number of decisive states is required
(dev:decisive_evidence). Gameplay non-inferiority, non-degeneracy and every acceptance threshold of [acceptance] are unchanged.

Situations that need timing facts (scatter phase, mode change soon, frightened time left) read the scenario's engine timers, which every
development state records. Nothing here is shown to the agents except the definitions in STRATEGIC_SITUATIONS / STRATEGIC_METRICS."""
from skillforge.discovery.scenarios import DANGER_NEAR_DISTANCE
from skillforge.skills.api import PHASE_SCHEDULE, TUNNEL_X, player_tile, scatter_chase_phase

PROTOCOL = "strategic"
STRATEGIC_VERSION = "s1"
LIFE_PELLETS = 30          # safe_pellet_gain: a lost life counts as this many pellets not eaten (a speedrun-scale exchange rate, stated to the agents)
MAX_MEASURED_STATES = 150  # simulated pairs per candidate (the first states of the situation where the capability acts; coverage uses every state)
MIN_DECISIVE_STATES = 10   # dev:decisive_evidence: states where the two futures differ
BASELINE_STATES = 60       # controller futures per situation in the curriculum's baseline report

STRATEGIC_SITUATIONS = {
    "any": "every state",
    "danger_near": f"a chasing or scattering ghost is within {DANGER_NEAR_DISTANCE} maze steps of Pac-Man",
    "frightened_present": "at least one frightened (edible) ghost is reachable",
    "power_pellet_close_danger": "a power pellet is within 8 maze steps of Pac-Man AND a chasing or scattering ghost is within 10 maze steps",
    "frightened_ending": "at least one ghost is frightened and the longest frightened time left is at most 120 game ticks (30 agent steps)",
    "scatter_phase": "the global scatter/chase clock is in a scatter phase (ghosts head for their corners)",
    "mode_change_soon": "the global scatter/chase clock changes mode within 80 game ticks (20 agent steps); ghosts reverse direction when it does",
    "near_tunnel": f"Pac-Man is on a tunnel row within 4 tiles of a tunnel entrance (tunnel tiles: x <= {TUNNEL_X[0]} or x >= {TUNNEL_X[1]})",
    "ghost_in_house": "at least one ghost is in, leaving or entering the ghost house",
    "endgame": "at most 60 dots and power pellets remain on the level",
}

# definition (shown to the agents verbatim), outcome function, continuation, horizon, commit, floors (min_effect, margin over random) in the metric's units
STRATEGIC_METRICS = {
    "survival_gain": {
        "definition": "lives lost by the reference branch minus lives lost by the capability branch, within the horizon (+1 = the capability's future "
                      "survives where the controller's loses a life; -1 = the reverse; 0 = no difference)",
        "f": lambda o: -int(bool(o["life_lost"])), "continuation": "controller", "horizon": 60, "commit": 20, "floors": (0.05, 0.03)},
    "escape_room_gain": {
        "definition": "escape room at the end of the capability branch minus at the end of the reference branch: tiles within 10 steps that Pac-Man "
                      "reaches strictly before every dangerous ghost (a branch that loses a life has 0 escape room)",
        "f": lambda o: int(o["end_safe_tiles"]), "continuation": "controller", "horizon": 40, "commit": 20, "floors": (1.0, 0.5)},
    "ghost_eat_gain": {
        "definition": "frightened ghosts eaten in the capability branch minus in the reference branch, within the horizon, where the continuation "
                      "walks toward the nearest frightened ghost while there is one (otherwise like the controller)",
        "f": lambda o: int(o["ghosts_eaten"]), "continuation": "hunt", "horizon": 90, "commit": 30, "floors": (0.1, 0.05)},
    "safe_pellet_gain": {
        "definition": f"(pellets eaten - {LIFE_PELLETS} x lives lost) in the capability branch minus the same in the reference branch, within the horizon: "
                      "progress that is not paid for with a life",
        "f": lambda o: int(o["pellets_eaten"]) - LIFE_PELLETS * int(bool(o["life_lost"])), "continuation": "controller", "horizon": 60, "commit": 20,
        "floors": (1.0, 0.5)},
    "stranded_pellet_reduction": {
        "definition": "stranded pellets (pellets with no pellet next to them) at the end of the reference branch minus at the end of the capability "
                      "branch (positive = the capability leaves fewer isolated pellets behind); states where either branch loses a life or clears "
                      "the level are not measured",
        "f": lambda o: None if o["end_isolated_pellets"] < 0 else -int(o["end_isolated_pellets"]), "continuation": "controller", "horizon": 60,
        "commit": 20, "floors": (0.3, 0.2)},
}

STRATEGIC_COMPATIBLE = {
    "survival_gain": ("danger_near", "near_tunnel", "mode_change_soon", "ghost_in_house", "power_pellet_close_danger"),
    "escape_room_gain": ("danger_near", "near_tunnel", "mode_change_soon", "ghost_in_house"),
    "ghost_eat_gain": ("power_pellet_close_danger", "frightened_present", "frightened_ending"),
    "safe_pellet_gain": ("any", "danger_near", "scatter_phase", "mode_change_soon", "near_tunnel", "ghost_in_house", "endgame"),
    "stranded_pellet_reduction": ("any", "scatter_phase", "endgame"),
}

# The strategies this protocol is meant to make measurable, with the (situation, metric) pairs that express their intended outcome. Used by the
# strategic catalogue (configs/objectives/catalogue_strategic) and the documentation; never sent to the agents as advice on how to play.
STRATEGY_PAIRS = {
    "strategic_stalling": [("danger_near", "survival_gain"), ("ghost_in_house", "safe_pellet_gain")],
    "ghost_grouping_and_baiting": [("power_pellet_close_danger", "ghost_eat_gain")],
    "ambush_avoidance": [("danger_near", "survival_gain")],
    "predictive_escape": [("danger_near", "survival_gain"), ("danger_near", "escape_room_gain")],
    "power_pellet_baiting": [("power_pellet_close_danger", "ghost_eat_gain")],
    "scatter_and_reversal_exploitation": [("scatter_phase", "safe_pellet_gain"), ("mode_change_soon", "survival_gain")],
    "tunnel_exploitation": [("near_tunnel", "survival_gain"), ("near_tunnel", "escape_room_gain")],
    "safe_looping": [("danger_near", "safe_pellet_gain")],
    "escape_route_preservation": [("danger_near", "escape_room_gain")],
    "frightened_time_management": [("frightened_present", "ghost_eat_gain"), ("frightened_ending", "ghost_eat_gain")],
    "strategic_pellet_clearing": [("any", "stranded_pellet_reduction")],
    "endgame_cleanup": [("endgame", "safe_pellet_gain"), ("endgame", "stranded_pellet_reduction")],
    "ghost_house_timing": [("ghost_in_house", "safe_pellet_gain"), ("ghost_in_house", "survival_gain")],
}

assert all(s in STRATEGIC_SITUATIONS for sits in STRATEGIC_COMPATIBLE.values() for s in sits)
assert all((m in STRATEGIC_COMPATIBLE and s in STRATEGIC_COMPATIBLE[m]) for pairs in STRATEGY_PAIRS.values() for s, m in pairs)


def is_strategic_metric(name):
    return name in STRATEGIC_METRICS


def metric_settings(name):
    m = STRATEGIC_METRICS[name]
    return {"continuation": m["continuation"], "horizon": m["horizon"], "commit": m["commit"], "min_effect_floor": m["floors"][0], "margin_floor": m["floors"][1]}


def public_metrics():
    """{name: definition} for prompts and validation messages (the outcome functions stay in code)."""
    return {k: v["definition"] for k, v in STRATEGIC_METRICS.items()}


def spec():
    """Everything of this protocol that decides acceptance (hashed into the strategic protocol_hash)."""
    return {"version": STRATEGIC_VERSION, "life_pellets": LIFE_PELLETS, "situations": sorted(STRATEGIC_SITUATIONS),
            "max_measured_states": MAX_MEASURED_STATES, "min_decisive_states": MIN_DECISIVE_STATES,
            "metrics": {k: metric_settings(k) for k in sorted(STRATEGIC_METRICS)}, "compatible": {k: list(v) for k, v in sorted(STRATEGIC_COMPATIBLE.items())},
            "success_fraction_over": "decisive states (value != 0)"}


def value(metric, capability_outcome, reference_outcome):
    """f(capability) - f(reference), or None when the metric is undefined in this state."""
    f = STRATEGIC_METRICS[metric]["f"]
    a, b = f(capability_outcome), f(reference_outcome)
    if a is None or b is None:
        return None
    return float(a - b)


def situation(name, scenario, facts):
    """Membership of a development scenario (raw observation + engine timers) in a strategic situation. `facts` is its StateFacts."""
    if name in ("any", "danger_near", "frightened_present"):
        return facts.situation(name)
    raw, timers = scenario.raw, scenario.timers or ()
    if name == "power_pellet_close_danger":
        dp, dd = facts.dist("pill")[facts.player], facts.dist("danger")[facts.player]
        return 0 <= dp <= 8 and 0 <= dd <= 10
    if name == "frightened_ending":
        left = [int(t) for t in timers[:4]] if len(timers) >= 4 else []
        return facts.dist("frightened")[facts.player] >= 0 and bool(left) and 0 < max(left) <= 120
    if name in ("scatter_phase", "mode_change_soon"):
        if len(timers) < 6:
            return False
        mode, left = scatter_chase_phase(int(timers[5]))
        return mode == 2 if name == "scatter_phase" else 0 <= left <= 80
    if name == "near_tunnel":
        x, y = player_tile(raw)
        tiles = raw["tiles"]
        cols = tiles.shape[1]
        on_tunnel_row = tiles[y][0] != 1 and tiles[y][cols - 1] != 1
        return bool(on_tunnel_row and (x <= TUNNEL_X[0] + 4 or x >= TUNNEL_X[1] - 4))
    if name == "ghost_in_house":
        return any(int(raw["ghosts"][i][3]) in (5, 6, 7) for i in range(4))
    if name == "endgame":
        tiles = raw["tiles"]
        return int(((tiles == 2) | (tiles == 3)).sum()) <= 60
    raise KeyError(name)


assert PHASE_SCHEDULE   # the scatter/chase clock used by the timing situations
