"""HUMAN-INFORMED reference capabilities (non-production, never registered, never presented as autonomous discoveries).

origin_class: human_reference. They were written by hand from docs/research/ADVANCED_GAMEPLAY_RESEARCH.md section 7 and first evaluated in docs/research/ADVANCED_CAPABILITY_FEASIBILITY.md (the sources
below are copied VERBATIM from the feasibility probes, runs/diagnostics/advanced_feasibility/caps.py, so those results stay comparable). They serve three purposes:
benchmarks for autonomous discovery, starting points for LLM-guided refinement, and positive/negative controls for predictive-capability studies.

ORIGINAL        the five prototypes exactly as first evaluated
PARAMETERIZED   the three priority capabilities (pellet_lure, route_planner, margin_escape) with PARAM_* declarations for parameters that change the STRATEGIC decision (planning
                depth, safety margin, lure time, route safety, end-of-chain preference), in the format skillforge/discovery/params.py optimises. With the default values each behaves
                exactly like its ORIGINAL (tests/test_reference_capabilities.py)
SCORES          compact scoring functions over simulated outcome facts (skillforge/forward.py) written by hand as stand-ins for what an LLM would be asked to write; origin_class
                human_reference, not LLM output
"""

ORIGIN_CLASS = "human_reference"
STATUS = "non-production; human-informed; not registered in any library"

MARGIN_ESCAPE = '''
DEPTH = 8
def skill(state):
    ghosts = [g for g in state.ghosts if g.dangerous]
    if not ghosts:
        return None
    gmaps = [(distance_map(state, g.tile, 30), g.ticks_per_tile) for g in ghosts]
    ptt = state.player.ticks_per_tile
    best = None
    for action, start in moves(state, state.player.tile):
        if action not in state.legal_actions:
            continue
        seen = {start: 1}
        frontier = [start]
        safe = 0
        pellets = 0
        worst = 999.0
        boundary = 0
        depth = 1
        while frontier and depth <= DEPTH:
            nxt = []
            for t in frontier:
                tg = 999.0
                for gm in gmaps:
                    v = gm[0][t[1]][t[0]]
                    if v >= 0 and v * gm[1] < tg:
                        tg = v * gm[1]
                margin = tg - depth * ptt
                if margin < worst:
                    worst = margin
                if margin <= 4.0:
                    continue
                safe += 1
                code = state.tiles[t[1]][t[0]]
                if code == DOT or code == POWER_PELLET:
                    pellets += 1
                if depth == DEPTH:
                    boundary += 1
                for n in neighbors(state, t):
                    if n not in seen:
                        seen[n] = 1
                        nxt.append(n)
            frontier = nxt
            depth += 1
        score = (min(boundary, 3), min(worst, 60.0), pellets, safe)
        if best is None or score > best[0]:
            best = (score, action)
    return best[1] if best else None
'''

PELLET_LURE = '''
LURE_TICKS = 70.0
def skill(state):
    pills = state.power_pellets
    if not pills:
        return None
    here = state.player.tile
    ghosts = [g for g in state.ghosts if g.dangerous]
    avoid = danger_tiles(state, 2)
    best = None
    for p in pills:
        path = shortest_path(state, here, p, avoid=avoid)
        if path is None or len(path) < 2:
            continue
        eta = (len(path) - 1) * state.player.ticks_per_tile
        near = 0
        margin = 999.0
        for g in ghosts:
            d = maze_distance(state, g.tile, p)
            if d is None:
                continue
            t = d * g.ticks_per_tile
            if t < eta + LURE_TICKS:
                near += 1
            if t - eta < margin:
                margin = t - eta
        score = (margin > 0, near, -len(path))
        if best is None or score > best[0]:
            best = (score, path)
    if best is None:
        return None
    return action_between(state, here, best[1][1])
'''

WINDOW_SWEEP = '''
EXIT_TICKS = 60.0
HOUSE = (13, 11)
def skill(state):
    window = max([g.frightened_ticks_left for g in state.ghosts] + [0])
    if window == 0:
        if state.time.phase != GHOST_SCATTER or state.time.phase_ticks_left < 0:
            return None
        window = state.time.phase_ticks_left
    budget = int((window - EXIT_TICKS) / state.player.ticks_per_tile)
    if budget < 2:
        return None
    here = state.player.tile
    mine = distance_map(state, here, budget)
    hz = distance_map(state, HOUSE, 40)
    best = None
    for t in find_tiles(state, DOT) + find_tiles(state, POWER_PELLET):
        d = mine[t[1]][t[0]]
        if d <= 0:
            continue
        h = hz[t[1]][t[0]]
        hazard = 41 - h if h >= 0 else 1
        score = hazard / (d + 2)
        if best is None or score > best[0]:
            best = (score, t)
    if best is None:
        return None
    return first_action(state, here, best[1])
'''

ROUTE_PLANNER = '''
def skill(state):
    pellets = find_tiles(state, DOT) + find_tiles(state, POWER_PELLET)
    if not pellets:
        return None
    here = state.player.tile
    mine = distance_map(state, here)
    pset = set(pellets)
    heading = state.player.direction
    ahead = step(state, here, heading)
    best = None
    for t in pellets:
        d = mine[t[1]][t[0]]
        if d <= 0:
            continue
        deg = 0
        for n in neighbors(state, t):
            if n in pset:
                deg += 1
        end_bonus = 3 if deg <= 1 else 0
        cost = d - end_bonus
        if best is None or cost < best[0]:
            best = (cost, t)
    if best is None:
        return None
    return first_action(state, here, best[1])
'''

TUNNEL_RUN = '''
MOUTHS = ((0, 14), (27, 14))
SAFETY = 8.0
def skill(state):
    ghosts = [g for g in state.ghosts if g.dangerous]
    if not ghosts:
        return None
    here = state.player.tile
    ptt = state.player.ticks_per_tile
    if here[1] == 14 and (here[0] <= 5 or here[0] >= 22):
        d = state.player.direction
        if d == LEFT or d == RIGHT:
            return d if d in state.legal_actions else None
    best = None
    for k in range(2):
        m = MOUTHS[k]
        far = MOUTHS[1 - k]
        dp = maze_distance(state, here, m)
        if dp is None:
            continue
        eta = dp * ptt
        margin = 999.0
        exit_gap = 999
        for g in ghosts:
            dg = maze_distance(state, g.tile, m)
            if dg is not None and dg * g.ticks_per_tile - eta < margin:
                margin = dg * g.ticks_per_tile - eta
            de = maze_distance(state, g.tile, far)
            if de is not None and de < exit_gap:
                exit_gap = de
        score = (margin > SAFETY, exit_gap, margin)
        if best is None or score > best[0]:
            best = (score, m)
    if best is None or not best[0][0]:
        return None
    a = first_action(state, here, best[1])
    if a is None and here == best[1]:
        return LEFT if best[1][0] == 0 else RIGHT
    return a
'''

ORIGINAL = {"margin_escape": MARGIN_ESCAPE, "pellet_lure": PELLET_LURE, "window_sweep": WINDOW_SWEEP,
        "route_planner": ROUTE_PLANNER, "tunnel_run": TUNNEL_RUN}


# -- parameterised variants of the three priority capabilities. Defaults reproduce ORIGINAL; the declared range is what the optimiser may explore.
MARGIN_ESCAPE_P = '''
PARAM_DEPTH = 8
PARAM_DEPTH_MIN = 3
PARAM_DEPTH_MAX = 10
PARAM_MARGIN = 4.0
PARAM_MARGIN_MIN = 0.0
PARAM_MARGIN_MAX = 12.0
PARAM_EXITS = 3
PARAM_EXITS_MIN = 1
PARAM_EXITS_MAX = 5
def skill(state):
    ghosts = [g for g in state.ghosts if g.dangerous]
    if not ghosts:
        return None
    gmaps = [(distance_map(state, g.tile, 30), g.ticks_per_tile) for g in ghosts]
    ptt = state.player.ticks_per_tile
    best = None
    for action, start in moves(state, state.player.tile):
        if action not in state.legal_actions:
            continue
        seen = {start: 1}
        frontier = [start]
        safe = 0
        pellets = 0
        worst = 999.0
        boundary = 0
        depth = 1
        while frontier and depth <= PARAM_DEPTH:
            nxt = []
            for t in frontier:
                tg = 999.0
                for gm in gmaps:
                    v = gm[0][t[1]][t[0]]
                    if v >= 0 and v * gm[1] < tg:
                        tg = v * gm[1]
                margin = tg - depth * ptt
                if margin < worst:
                    worst = margin
                if margin <= PARAM_MARGIN:
                    continue
                safe += 1
                code = state.tiles[t[1]][t[0]]
                if code == DOT or code == POWER_PELLET:
                    pellets += 1
                if depth == PARAM_DEPTH:
                    boundary += 1
                for n in neighbors(state, t):
                    if n not in seen:
                        seen[n] = 1
                        nxt.append(n)
            frontier = nxt
            depth += 1
        score = (min(boundary, PARAM_EXITS), min(worst, 60.0), pellets, safe)
        if best is None or score > best[0]:
            best = (score, action)
    return best[1] if best else None
'''

PELLET_LURE_P = '''
PARAM_LURE_TICKS = 70.0
PARAM_LURE_TICKS_MIN = 10.0
PARAM_LURE_TICKS_MAX = 200.0
PARAM_AVOID = 2
PARAM_AVOID_MIN = 0
PARAM_AVOID_MAX = 4
PARAM_MIN_MARGIN = 0.0
PARAM_MIN_MARGIN_MIN = -20.0
PARAM_MIN_MARGIN_MAX = 60.0
def skill(state):
    pills = state.power_pellets
    if not pills:
        return None
    here = state.player.tile
    ghosts = [g for g in state.ghosts if g.dangerous]
    avoid = danger_tiles(state, PARAM_AVOID)
    best = None
    for p in pills:
        path = shortest_path(state, here, p, avoid=avoid)
        if path is None or len(path) < 2:
            continue
        eta = (len(path) - 1) * state.player.ticks_per_tile
        near = 0
        margin = 999.0
        for g in ghosts:
            d = maze_distance(state, g.tile, p)
            if d is None:
                continue
            t = d * g.ticks_per_tile
            if t < eta + PARAM_LURE_TICKS:
                near += 1
            if t - eta < margin:
                margin = t - eta
        score = (margin > PARAM_MIN_MARGIN, near, -len(path))
        if best is None or score > best[0]:
            best = (score, path)
    if best is None:
        return None
    return action_between(state, here, best[1][1])
'''

ROUTE_PLANNER_P = '''
PARAM_END_BONUS = 3
PARAM_END_BONUS_MIN = 0
PARAM_END_BONUS_MAX = 8
PARAM_DEGREE = 1
PARAM_DEGREE_MIN = 0
PARAM_DEGREE_MAX = 2
PARAM_SAFE = 0
PARAM_SAFE_MIN = 0
PARAM_SAFE_MAX = 5
def skill(state):
    pellets = find_tiles(state, DOT) + find_tiles(state, POWER_PELLET)
    if not pellets:
        return None
    here = state.player.tile
    mine = distance_map(state, here)
    pset = set(pellets)
    best = None
    for t in pellets:
        d = mine[t[1]][t[0]]
        if d <= 0:
            continue
        deg = 0
        for n in neighbors(state, t):
            if n in pset:
                deg += 1
        end_bonus = PARAM_END_BONUS if deg <= PARAM_DEGREE else 0
        cost = d - end_bonus
        if best is None or cost < best[0]:
            best = (cost, t)
    if best is None:
        return None
    a = first_action(state, here, best[1])
    if a is not None and PARAM_SAFE > 0:
        nxt = step(state, here, a)
        for g in state.ghosts:
            if g.dangerous:
                dg = maze_distance(state, nxt, g.tile)
                if dg is not None and dg < PARAM_SAFE:
                    return None
    return a
'''

PARAMETERIZED = {"margin_escape": MARGIN_ESCAPE_P, "pellet_lure": PELLET_LURE_P, "route_planner": ROUTE_PLANNER_P}

# the five reference sources, labelled, for provenance records
PROVENANCE = {name: {"origin_class": ORIGIN_CLASS, "status": STATUS, "design": "docs/research/ADVANCED_GAMEPLAY_RESEARCH.md section 7", "evaluation": "docs/research/ADVANCED_CAPABILITY_FEASIBILITY.md",
                     "source_ids": ["advanced_gameplay_research_7"]} for name in ORIGINAL}


# -- scoring functions over the facts of skillforge/adapters/pacman_forward.py (stand-ins for LLM-written scoring functions; human_reference origin).
# Each takes the facts dict of one simulated trajectory and returns a number; the capability recommends the first action of the best-scoring trajectory.
def score_safety(f):
    return -1000.0 * f["lives_lost"] + 3.0 * min(f["min_threat_distance"], 10) + 2.0 * min(f["end_threat_distance"], 10) + f["safe_exits_end"]


def score_speed(f):
    return -1000.0 * f["lives_lost"] + f["pellets_eaten"] + 50.0 * f["level_cleared"] - 0.3 * min(f["end_pellet_distance"], 40)


def score_balanced(f):
    return (-1000.0 * f["lives_lost"] + 2.0 * min(f["min_threat_distance"], 10) + 0.5 * f["pellets_eaten"] + f["safe_exits_end"]
            - 0.1 * min(f["end_pellet_distance"], 40))


def score_margin_escape(f):
    """Predictive counterpart of margin_escape: stay alive and keep distance from the nearest threat and ways out."""
    return -1000.0 * f["lives_lost"] + 4.0 * min(f["min_threat_distance"], 12) + 3.0 * f["safe_exits_end"] + 0.5 * min(f["end_threat_distance"], 12)


def score_pellet_lure(f):
    """Predictive counterpart of pellet_lure: survive, and profit from power pellets (ghosts eaten, pellets) with ghosts near; otherwise move toward the power pellet."""
    return (-1000.0 * f["lives_lost"] + 40.0 * f["ghosts_eaten"] + 10.0 * f["power_pellets_eaten"] + 0.5 * f["pellets_eaten"]
            - 0.4 * min(f["end_power_pellet_distance"], 40) * (1 if f["power_pellets_remaining"] > 0 else 0))


def score_route_planner(f):
    """Predictive counterpart of route_planner: collect efficiently and finish near the next pellets, never at the cost of a life."""
    return -1000.0 * f["lives_lost"] + f["pellets_eaten"] - 0.3 * min(f["end_pellet_distance"], 40)


SCORES = {"safety": score_safety, "speed": score_speed, "balanced": score_balanced, "margin_escape": score_margin_escape, "pellet_lure": score_pellet_lure,
          "route_planner": score_route_planner}


# -- the same scoring functions in the RESTRICTED SKILL LANGUAGE (diagnostics/score_runtime.py runs them in the real interpreter); parity with SCORES is tested.
SCORE_SOURCES = {
    "safety": """
def skill(f):
    return -1000.0 * f.lives_lost + 3.0 * min(f.min_threat_distance, 10) + 2.0 * min(f.end_threat_distance, 10) + f.safe_exits_end
""",
    "speed": """
def skill(f):
    return -1000.0 * f.lives_lost + f.pellets_eaten + 50.0 * f.level_cleared - 0.3 * min(f.end_pellet_distance, 40)
""",
    "balanced": """
def skill(f):
    return -1000.0 * f.lives_lost + 2.0 * min(f.min_threat_distance, 10) + 0.5 * f.pellets_eaten + f.safe_exits_end - 0.1 * min(f.end_pellet_distance, 40)
""",
    "margin_escape": """
def skill(f):
    return -1000.0 * f.lives_lost + 4.0 * min(f.min_threat_distance, 12) + 3.0 * f.safe_exits_end + 0.5 * min(f.end_threat_distance, 12)
""",
    "pellet_lure": """
def skill(f):
    chase = 0.0
    if f.power_pellets_remaining > 0:
        chase = 0.4 * min(f.end_power_pellet_distance, 40)
    return -1000.0 * f.lives_lost + 40.0 * f.ghosts_eaten + 10.0 * f.power_pellets_eaten + 0.5 * f.pellets_eaten - chase
""",
    "route_planner": """
def skill(f):
    return -1000.0 * f.lives_lost + f.pellets_eaten - 0.3 * min(f.end_pellet_distance, 40)
""",
}

# scoring functions with declared weights, for the deterministic optimiser (skillforge/discovery/params.py). Defaults equal the hand-written weights above.
SCORE_SOURCES_P = {
    "safety": """
PARAM_W_MIN_THREAT = 3.0
PARAM_W_MIN_THREAT_MIN = 0.0
PARAM_W_MIN_THREAT_MAX = 12.0
PARAM_W_END_THREAT = 2.0
PARAM_W_END_THREAT_MIN = 0.0
PARAM_W_END_THREAT_MAX = 12.0
PARAM_W_EXITS = 1.0
PARAM_W_EXITS_MIN = 0.0
PARAM_W_EXITS_MAX = 8.0
def skill(f):
    return -1000.0 * f.lives_lost + PARAM_W_MIN_THREAT * min(f.min_threat_distance, 10) + PARAM_W_END_THREAT * min(f.end_threat_distance, 10) + PARAM_W_EXITS * f.safe_exits_end
""",
    "balanced": """
PARAM_W_MIN_THREAT = 2.0
PARAM_W_MIN_THREAT_MIN = 0.0
PARAM_W_MIN_THREAT_MAX = 12.0
PARAM_W_PELLETS = 0.5
PARAM_W_PELLETS_MIN = 0.0
PARAM_W_PELLETS_MAX = 4.0
PARAM_W_PELLET_DISTANCE = 0.1
PARAM_W_PELLET_DISTANCE_MIN = 0.0
PARAM_W_PELLET_DISTANCE_MAX = 2.0
def skill(f):
    return (-1000.0 * f.lives_lost + PARAM_W_MIN_THREAT * min(f.min_threat_distance, 10) + PARAM_W_PELLETS * f.pellets_eaten + f.safe_exits_end
            - PARAM_W_PELLET_DISTANCE * min(f.end_pellet_distance, 40))
""",
}
