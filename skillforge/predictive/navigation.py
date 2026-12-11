"""Option-navigation objectives (predictive.protocol = "option_nav", vocabulary nav-v1): temporally extended navigation outcomes measured with the
capability EXECUTED AS AN OPTION, as Hybrid PPO executes a selected capability (skillforge/skills/options.py, option-v1).

Why: a multi-step navigation capability judged by a one-step distance change (the original vocabulary's pellet_distance_gain) is judged on what its
first step does, not on what the option achieves, and a capability that heads for distant pellets can look worse on that proxy. Here each objective's
outcome is measured on simulated futures from the exact snapshot of a development state:

  (a) capability   the capability decides at every step while it returns a usable action, for at most K steps (each configured duration K, from
                   evaluation.ppo_relative.commits; the gate is gate_commit), then the pathfinding controller plays to the metric's horizon;
  (b) random       a random legal action at every step for EXACTLY as many steps as (a) used (matched duration), then the same controller;
  (c) controller   the controller from the start (the competent reference; reported, and used for the safety requirement).

The metric is a function of one future (its definition below, larger is better); the value of a state is metric(a) - metric(b). The development gate asks:
the capability beats the matched-duration random option on the objective (mean, and on most decisive states), loses no more lives than the controller (plus
a small slack), acts in enough of the situation, and is reliable, bounded in cost and non-degenerate. It does NOT ask the capability to beat the
controller, which is close to optimal for some of these outcomes from the controller's own states; the comparison that decides usefulness is the
PPO-relative stage that follows (paired branches at states trained PPO policies reach, skillforge/discovery/ppo_relative.py, protocol version 4).

Objectives say WHAT to achieve. Nothing here tells a capability how; the situations only say where its effect is measured (a hybrid policy decides where
to select it). Every situation is computed from the game state alone, so it is the same in development states and at PPO branch states."""
import random

from skillforge.discovery.scenarios import StateFacts

PROTOCOL = "option_nav"
NAV_VERSION = "nav-v1"
LIFE_PELLETS = 30                 # a lost life counts as this many pellets in the pellet metrics (the strategic protocol's exchange rate)
MAX_MEASURED_STATES = 100         # development states measured per candidate in the full evaluation (each at every duration)
SCREEN_STATES = 40                # ... and in the cheap screen (gate duration only)
MIN_DECISIVE_STATES = 10          # states where (a) and (b) differ
SAFETY_SLACK = 0.05               # life-loss rate of (a) may exceed (c) by at most this, at the gate duration
FAR_PELLET, CLEARED_RADIUS, CLUSTER_RADIUS, CLUSTER_MIN, ENDGAME_MAX = 8, 4, 6, 10, 60

NAV_SITUATIONS = {
    "any": "every state",
    "pellets_far": f"the nearest dot or power pellet is at least {FAR_PELLET} maze steps from Pac-Man",
    "cleared_area": f"no dot or power pellet within {CLEARED_RADIUS} maze steps of Pac-Man (at least one remains elsewhere)",
    "corridor": "Pac-Man is on a corridor tile: exactly two walkable neighbours (not a junction)",
    "endgame": f"at most {ENDGAME_MAX} dots and power pellets remain on the level",
    "pellet_cluster": f"at least {CLUSTER_MIN} dots and power pellets within {CLUSTER_RADIUS} maze steps of Pac-Man",
}


def _summary(o, horizon):
    """Facts of one traced future (simulator.branch(..., trace=True))."""
    path = o.get("trace") or []
    tiles, distinct, revisits, reversals, empty = [], set(), 0, 0, 0
    prev_tile, prev_dir = None, None
    for tile, heading, near in path:
        if tile != prev_tile:
            if tile in distinct:
                revisits += 1
            distinct.add(tile)
            prev_tile = tile
        if prev_dir is not None and heading != prev_dir and (heading + 2) % 4 == prev_dir:
            reversals += 1                              # dir codes 0 right, 1 down, 2 left, 3 up: opposite = +2 mod 4
        prev_dir = heading
        if near < 0 or near > CLEARED_RADIUS:
            empty += 1
    reach = o["first_pellet_step"] if o["first_pellet_step"] >= 0 else horizon
    return {"reach": reach, "distinct": len(distinct), "revisits": revisits, "reversals": reversals, "empty": empty,
            "pellets": int(o["pellets_eaten"]), "life_lost": bool(o["life_lost"])}


# definition (shown to the agents verbatim), f (summary -> number, larger is better), horizon, floor (min effect over the matched-duration random option),
# what is measured (the intended behaviour, or an outcome proxy for it), and the misleading shortcuts the definition guards against or cannot exclude
NAV_METRICS = {
    "pellet_reach_time_gain": {
        "definition": "steps until Pac-Man eats the next dot (the horizon when no dot is eaten or a life is lost first), random option minus capability "
                      "(positive = the capability's future reaches food sooner)",
        "f": lambda s: -s["reach"], "horizon": 40, "floor": 1.0, "measures": "outcome proxy",
        "shortcuts": "a capability that only acts next to a pellet gains little coverage; safety is a separate requirement, so dying early is no shortcut"},
    "empty_area_steps_reduction": {
        "definition": f"steps spent where no dot or power pellet is within {CLEARED_RADIUS} maze steps, random option minus capability "
                      "(positive = the capability's future leaves pellet-free areas sooner)",
        "f": lambda s: -s["empty"], "horizon": 40, "floor": 1.0, "measures": "intended behaviour",
        "shortcuts": "losing a life ends the future early (fewer empty steps), so the safety requirement is essential for this metric"},
    "corridor_progress_gain": {
        "definition": "distinct tiles entered minus 2 x direction reversals, capability minus random option (positive = more ground covered with fewer "
                      "unproductive reversals)",
        "f": lambda s: s["distinct"] - 2 * s["reversals"], "horizon": 30, "floor": 1.0, "measures": "intended behaviour",
        "shortcuts": "standing still has no reversals but enters no new tiles; walking in a long loop enters new tiles without eating (see the pellet metrics)"},
    "oscillation_reduction": {
        "definition": "distinct tiles entered minus entries into already visited tiles, capability minus random option (positive = less back-and-forth "
                      "movement over the same tiles)",
        "f": lambda s: s["distinct"] - s["revisits"], "horizon": 40, "floor": 1.0, "measures": "outcome proxy",
        "shortcuts": "the state has no movement history, so the situation cannot say that Pac-Man IS oscillating; this measures not starting to"},
    "endgame_pellet_gain": {
        "definition": f"pellets eaten minus {LIFE_PELLETS} x lives lost (a cleared level counts its remaining pellets), capability minus random option",
        "f": lambda s: s["pellets"] - LIFE_PELLETS * int(s["life_lost"]), "horizon": 60, "floor": 1.0, "measures": "intended behaviour",
        "shortcuts": "within the horizon only; the time to clear the whole level is measured by the PPO-relative stage and by training, not here"},
    "cluster_pellet_gain": {
        "definition": f"pellets eaten minus {LIFE_PELLETS} x lives lost, capability minus random option, from states with a pellet cluster nearby",
        "f": lambda s: s["pellets"] - LIFE_PELLETS * int(s["life_lost"]), "horizon": 40, "floor": 1.0, "measures": "outcome proxy",
        "shortcuts": "eating the cluster in any order scores the same; whether it leaves stranded pellets is not measured here"},
}
NAV_COMPATIBLE = {
    "pellet_reach_time_gain": ("pellets_far", "cleared_area", "endgame"),
    "empty_area_steps_reduction": ("cleared_area", "pellets_far"),
    "corridor_progress_gain": ("corridor", "any"),
    "oscillation_reduction": ("any", "corridor", "cleared_area"),
    "endgame_pellet_gain": ("endgame",),
    "cluster_pellet_gain": ("pellet_cluster", "any"),
}
# the first six navigation capabilities (docs/OBJECTIVES_NAV.md) and their (situation, metric); the catalogue configs/objectives/catalogue_navigation holds them
CAPABILITY_PAIRS = {
    "distant_pellet_navigation": ("pellets_far", "pellet_reach_time_gain"),
    "cleared_area_exit": ("cleared_area", "empty_area_steps_reduction"),
    "corridor_traversal": ("corridor", "corridor_progress_gain"),
    "oscillation_recovery": ("any", "oscillation_reduction"),
    "endgame_cleanup": ("endgame", "endgame_pellet_gain"),
    "pellet_cluster_clearing": ("pellet_cluster", "cluster_pellet_gain"),
}
assert all(s in NAV_SITUATIONS for sits in NAV_COMPATIBLE.values() for s in sits)
assert all(s in NAV_COMPATIBLE[m] for s, m in CAPABILITY_PAIRS.values())


def is_nav_metric(name):
    return name in NAV_METRICS


def is_nav_situation(name):
    return name in NAV_SITUATIONS


def metric_settings(name):
    m = NAV_METRICS[name]
    return {"horizon": m["horizon"], "continuation": "controller", "min_effect_floor": m["floor"], "measures": m["measures"]}


def public_metrics():
    return {k: v["definition"] for k, v in NAV_METRICS.items()}


def spec():
    """Everything of this vocabulary that decides acceptance (hashed into the protocol hash of predictive.protocol = "option_nav")."""
    return {"version": NAV_VERSION, "life_pellets": LIFE_PELLETS, "max_measured_states": MAX_MEASURED_STATES, "screen_states": SCREEN_STATES,
            "min_decisive_states": MIN_DECISIVE_STATES, "safety_slack": SAFETY_SLACK,
            "situation_parameters": {"far_pellet": FAR_PELLET, "cleared_radius": CLEARED_RADIUS, "cluster_radius": CLUSTER_RADIUS, "cluster_min": CLUSTER_MIN,
                                     "endgame_max": ENDGAME_MAX},
            "situations": sorted(NAV_SITUATIONS), "metrics": {k: metric_settings(k) for k in sorted(NAV_METRICS)},
            "compatible": {k: list(v) for k, v in sorted(NAV_COMPATIBLE.items())},
            "reference": "matched-duration random option; controller for safety", "continuation": "controller"}


def situation(name, facts):
    """Membership of a state (its StateFacts) in a navigation situation; the game state alone decides it."""
    if name in ("any",):
        return True
    near = facts.dist("pellet")[facts.player]
    if name == "pellets_far":
        return near >= FAR_PELLET
    if name == "cleared_area":
        return near > CLEARED_RADIUS
    if name == "corridor":
        return len(facts.graph.moves[facts.player]) == 2
    if name == "endgame":
        return len(facts.sources["pellet"]) <= ENDGAME_MAX
    if name == "pellet_cluster":
        d = facts.graph.bfs([facts.player])[0]
        return sum(1 for n in facts.sources["pellet"] if 0 <= d[n] <= CLUSTER_RADIUS) >= CLUSTER_MIN
    raise KeyError(name)


def value(metric, a, b):
    """metric(a) - metric(b) for two traced futures of the same horizon."""
    h = NAV_METRICS[metric]["horizon"]
    f = NAV_METRICS[metric]["f"]
    return float(f(_summary(a, h)) - f(_summary(b, h)))


def random_lead(steps, seed, mask_mode, legal_of):
    """A lead that plays a seeded random legal action for exactly `steps` steps (the matched-duration random option)."""
    rng = random.Random(seed)
    calls = [0]

    def lead(env):
        calls[0] += 1
        if calls[0] > steps:
            return None
        legal = legal_of(env)
        return int(rng.choice(legal)) if legal else 0
    return lead


def semantics(o):
    """What a navigation objective's metric and situation mean, how it is measured and what passes (shown to the agents)."""
    m = NAV_METRICS[o["metric"]]
    return {
        "metric": o["metric"], "metric_definition": m["definition"],
        "situation": o.get("situation"), "situation_definition": NAV_SITUATIONS.get(o.get("situation"), "unknown situation"),
        "how_it_is_measured": (f"On development states in the situation where the capability returns an action, futures are simulated from the exact snapshot: "
                               "(a) the capability is executed as an option: it decides at every step while it returns a usable action, for at most each "
                               f"evaluated duration (1, 5 and 20 steps), then the pathfinding controller plays, {m['horizon']} steps in total; (b) a random legal "
                               "action at every step for exactly as many steps as (a) used, then the same controller; (c) the controller from the start. "
                               "The metric is measured by the evaluator from those futures; it is NOT a field of the state or of a predict() outcome."),
        "pass_condition": (f"at the gate duration the mean of the metric must be at least {o.get('min_effect')} (in its own units) and most states where (a) "
                           f"and (b) differ must favour (a); the capability must act on at least {o.get('min_coverage')} of the situation's states and must "
                           f"not lose lives more often than the controller (slack {SAFETY_SLACK}); then it is compared with trained PPO policies from the "
                           "same game states (later stages use games you never see). Return None where the capability should stop: that ends the option."),
        "authority": "The metric definition above is authoritative. If the objective's free-text description or rationale disagrees with it, follow the metric definition.",
    }



assert StateFacts       # situations are computed from the same facts the evaluator and the PPO-relative stage use
