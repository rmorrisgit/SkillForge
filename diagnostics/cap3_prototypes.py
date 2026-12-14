"""Human-reference capability-3 prototypes for offline screening against the 2-capability hybrid PPO agent.

PROVENANCE: Every prototype in this module is explicitly `origin = "human_reference"` (human-assisted skill design),
except the planner upper-bound row which is `origin = "instrument"` (never a capability). Nothing here is autonomous
LLM discovery, nothing is registered in a capability library, and no acceptance protocol is modified.

Two families are defined for direct comparison:
  1. Existing-API predictive skills (`kind = "predictive_api"`): compiled via `skillforge.skills.runtime.compile_skill`
     using only `predict()` / `future_groups()` (`tie-abstain-v2`). Tested at `K=1` (exact current `HybridActions`
     contract) and as `option-v1` re-queried options (`K=12`).
  2. Matched multi-step committed-plan prototypes (`kind = "committed_plan"`): simulate a multi-step plan (held prefix
     and/or native controller / frightened-ghost hunt) using the private `Simulator` copy and return a `CommittedPlan`
     whose execution replays the EXACT same action sequence (stopping early on masked action, life loss, level clear,
     or episode end), so predicted commitments match actual execution step-for-step.
"""
from dataclasses import dataclass
import time

import numpy as np

from skillforge.masking import action_mask
from skillforge.predictive.simulator import (
    COLS,
    DANGEROUS,
    FAR,
    FRIGHTENED,
    PELLETS_PER_LEVEL,
    SAFE_RADIUS,
    SimContext,
    Simulator,
    _tile_of,
    distance_table,
)
from skillforge.predictive.ties import abstain_on_ties_v2
from skillforge.rewards import distance_matrix, nearest_pellet_distance
from skillforge.skills.api import DANGEROUS_MODES, build_state, ghost_tile, player_tile
from skillforge.skills.maze import blocked_bytes, graph_for, to_index
from skillforge.skills.runtime import compile_skill

ORIGIN_HUMAN = "human_reference"
ORIGIN_INSTRUMENT = "instrument"


# ----------------------------------------------------------------------------------------------------------------
# 1. Existing-API predictive human-reference skill sources (tie-abstain-v2)
# ----------------------------------------------------------------------------------------------------------------

_P1_ABSTAIN_ESCAPE_BASE = '''\
CAPABILITY_KIND = "predictive"
# HUMAN REFERENCE (cap3 screening, not autonomous discovery): tie-abstain-v2 escape + safe progress within danger<=8.
HORIZON = 40
CONTINUATION = "controller"
TRIGGER = 8

def applies(state):
    d = danger_distance(state, state.player.tile)
    return d is not None and d <= TRIGGER

def score(state, outcome):
    if outcome.game_over or outcome.life_lost:
        return -2000 + outcome.death_step
    if outcome.level_cleared:
        return 2000
    value = 10 * outcome.pellets_eaten + 2.0 * min(outcome.end_safe_tiles, 40)
    d = outcome.end_pellet_distance
    if d is not None and d >= 0:
        value -= 1.0 * d
    if outcome.power_pellets_eaten > 0 and outcome.ghosts_eaten == 0 and outcome.dangerous_near_power_pellet < 1:
        value -= 40 * outcome.power_pellets_eaten
    return value

def skill(state):
    if not applies(state):
        return None
    best = None
    best_value = None
    for outcome in predict(state, HORIZON, CONTINUATION):
        value = score(state, outcome)
        if value is None:
            continue
        if best_value is None or value > best_value:
            best = outcome.action
            best_value = value
    return best
'''

_P2_ENDGAME_NAV_BASE = '''\
CAPABILITY_KIND = "predictive"
# HUMAN REFERENCE (cap3 screening, not autonomous discovery): tie-abstain-v2 endgame / anti-stagnation pellet sweeper.
HORIZON = 40
CONTINUATION = "controller"

def applies(state):
    if state.pellets_remaining <= 50:
        return True
    pellets = find_tiles(state, DOT) + find_tiles(state, POWER_PELLET)
    near = nearest(state, state.player.tile, pellets)
    return near is not None and near[1] >= 7

def score(state, outcome):
    if outcome.game_over or outcome.life_lost:
        return -2000 + outcome.death_step
    if outcome.level_cleared:
        return 3000
    value = 12 * outcome.pellets_eaten + 0.5 * min(outcome.end_safe_tiles, 30)
    d = outcome.end_pellet_distance
    if d is not None and d >= 0:
        value -= 2.5 * d
    value -= 1.0 * outcome.end_isolated_pellets
    fp = outcome.first_pellet_step
    if fp >= 0:
        value -= 0.25 * fp
    else:
        value -= 12.0
    return value

def skill(state):
    if not applies(state):
        return None
    best = None
    best_value = None
    for outcome in predict(state, HORIZON, CONTINUATION):
        value = score(state, outcome)
        if value is None:
            continue
        if best_value is None or value > best_value:
            best = outcome.action
            best_value = value
    return best
'''

_P3_POWER_HUNT_BASE = '''\
CAPABILITY_KIND = "predictive"
# HUMAN REFERENCE (cap3 screening, not autonomous discovery): tie-abstain-v2 power-pellet turnaround and frightened hunt.
HORIZON = 40
CONTINUATION = "hunt"

def applies(state):
    if any(g.frightened for g in state.ghosts):
        return True
    if not state.power_pellets:
        return False
    d = danger_distance(state, state.player.tile)
    if d is None or d > 8:
        return False
    near_pill = nearest(state, state.player.tile, state.power_pellets)
    return near_pill is not None and near_pill[1] <= 12

def score(state, outcome):
    if outcome.game_over or outcome.life_lost:
        return -2000 + outcome.death_step
    if outcome.level_cleared:
        return 3000
    value = 150 * outcome.ghosts_eaten + 10 * outcome.pellets_eaten + 1.0 * min(outcome.end_safe_tiles, 30)
    if outcome.power_pellets_eaten > 0 and outcome.ghosts_eaten == 0 and outcome.dangerous_near_power_pellet < 1:
        value -= 80 * outcome.power_pellets_eaten
    return value

def skill(state):
    if not applies(state):
        return None
    best = None
    best_value = None
    for outcome in predict(state, HORIZON, CONTINUATION):
        value = score(state, outcome)
        if value is None:
            continue
        if best_value is None or value > best_value:
            best = outcome.action
            best_value = value
    return best
'''


def _abstain_v2(src):
    out, ok = abstain_on_ties_v2(src)
    if not ok:
        raise RuntimeError("failed to apply tie-abstain-v2 to prototype source")
    return out


EXISTING_API_SOURCES = {
    "p1_abstain_escape_h40": _abstain_v2(_P1_ABSTAIN_ESCAPE_BASE),
    "p2_endgame_nav_h40": _abstain_v2(_P2_ENDGAME_NAV_BASE),
    "p3_power_hunt_h40": _abstain_v2(_P3_POWER_HUNT_BASE),
}


# ----------------------------------------------------------------------------------------------------------------
# 2. Matched multi-step committed-plan simulator & executor
# ----------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class CommittedPlan:
    """An open-loop/closed-loop multi-step commitment whose simulated trajectory matches its live execution.

    hold_action: primitive action 1..4 to hold during the first `hold_steps` steps (None if `hold_steps == 0`).
    hold_steps:  number of prefix steps to hold `hold_action` (stopping the hold early if stationary-masked).
    tail_mode:   policy for steps `[hold_steps, exec_steps)`: "none" | "controller" | "hunt".
    exec_steps:  total primitive steps to commit to when executed (must be <= simulated horizon).
    first_action: exact primitive action that will be played on step 0 (verified legal under stationary mask).
    label:       human-readable plan tag (e.g. "hold3_ctrl12", "ctrl12", "hold2_hunt16").
    """
    hold_action: int | None
    hold_steps: int
    tail_mode: str
    exec_steps: int
    first_action: int
    label: str


def _danger_and_pellet(raw):
    tiles = np.asarray(raw["tiles"])
    D = distance_matrix(blocked_bytes(tiles))
    pac = to_index(player_tile(raw))
    dang = [int(D[pac, to_index(ghost_tile(raw, i))]) for i in range(4) if int(raw["ghosts"][i][3]) in DANGEROUS_MODES]
    dang = [d for d in dang if d >= 0]
    dd = min(dang) if dang else 99
    pellets_left = int(np.count_nonzero((tiles == 2) | (tiles == 3)))
    pills = [(int(x), int(y)) for y, x in zip(*np.nonzero(tiles == 3))]
    d_pel = nearest_pellet_distance(raw)
    fright = sum(1 for i in range(4) if int(raw["ghosts"][i][3]) == FRIGHTENED)
    pill_dists = [int(D[pac, to_index(p)]) for p in pills if D[pac, to_index(p)] >= 0]
    d_pill = min(pill_dists) if pill_dists else 99
    return {
        "danger_distance": dd,
        "pellets_left": pellets_left,
        "pills_left": len(pills),
        "d_pellet": -1 if d_pel is None else int(d_pel),
        "frightened": fright,
        "d_pill": d_pill,
    }


def _hunt_action(pe, table, graph):
    """Exact same frightened-ghost pursuit policy as Simulator._hunt()."""
    o = pe._obs
    targets = []
    for i in range(4):
        g = o.ghosts[i]
        if g[3] == FRIGHTENED:
            gx, gy = _tile_of(g[0], g[1])
            targets.append(gy * COLS + gx)
    if not targets:
        return int(pe._lib.pm_bfs_action())
    px, py = _tile_of(o.pacman[0], o.pacman[1])
    best, best_d = None, None
    for a, n in graph.moves[py * COLS + px]:
        d = min((int(table[n, t]) for t in targets if table[n, t] >= 0), default=None)
        if d is not None and (best_d is None or d < best_d):
            best, best_d = a, d
    return int(best) if best is not None else int(pe._lib.pm_bfs_action())


class PlanExecutor:
    """Stateful step-by-step executor for a `CommittedPlan`, guaranteed bit-identical to `simulate_committed_prefix`."""

    def __init__(self, plan, tiles0, mask_mode="stationary", continue_after_hold_block=True):
        bb = blocked_bytes(np.asarray(tiles0))
        self.plan = plan
        self.table = distance_table(bb)
        self.graph = graph_for(bb)
        self.mask_mode = mask_mode
        self.continue_after_hold_block = bool(continue_after_hold_block)
        self.step_idx = 0
        self.hold_broken = False

    def next_action(self, raw, pe):
        """Next legal primitive action (0..4), or None when the committed plan finishes."""
        p = self.plan
        if self.step_idx >= p.exec_steps:
            return None
        mask = action_mask(raw, self.mask_mode)
        if p.hold_action is not None and self.step_idx < p.hold_steps and not self.hold_broken:
            if mask[p.hold_action]:
                self.step_idx += 1
                return int(p.hold_action)
            self.hold_broken = True
            if not self.continue_after_hold_block or p.tail_mode == "none":
                return None
        if p.tail_mode == "none":
            return None
        a = _tail_act(pe, p.tail_mode, self.table, self.graph, mask)
        self.step_idx += 1
        return int(a)


def plan_step_action(plan, step_idx, raw, pe, table, graph, mask_mode="stationary"):
    """Stateless single-step helper (kept for convenience; use PlanExecutor for multi-step execution)."""
    if step_idx >= plan.exec_steps:
        return None
    mask = action_mask(raw, mask_mode)
    if plan.hold_action is not None and step_idx < plan.hold_steps:
        if mask[plan.hold_action]:
            return int(plan.hold_action)
        if plan.tail_mode == "none":
            return None
    if plan.tail_mode == "none":
        return None
    return int(_tail_act(pe, plan.tail_mode, table, graph, mask))


def simulate_committed_prefix(sim, native_snap, hold_action, hold_steps, tail_mode, horizon, mask_mode="stationary",
                              continue_after_hold_block=True):
    """Simulate holding `hold_action` for `hold_steps` (respecting `mask_mode`!) followed by `tail_mode` ("controller"|"hunt"|"keep")
    for the rest of `horizon` steps. Returns factual outcome dict + `first_action` + `sim_steps`.

    Crucially, for steps `0..exec_steps-1`, this uses the EXACT same action selection and masking rules as `plan_step_action`."""
    env = sim.env
    raw0, _ = env.restore_state(native_snap)
    tiles0 = np.asarray(raw0["tiles"])
    bb = blocked_bytes(tiles0)
    table = distance_table(bb)
    graph = graph_for(bb)
    pills = [(int(x), int(y)) for y, x in zip(*np.nonzero(tiles0 == 3))]
    lib, o, p, fs = env._lib, env._obs, env._pobs, env.frame_skip
    lives0, level0, dots0, score0 = int(o.lives), int(o.level), int(o.dots_eaten), int(o.score)
    eaten_prev = sim._ghosts_eaten_counter()
    ghosts_eaten = 0
    life_lost = game_over = level_cleared = False
    death_step = first_dot_step = first_pill_step = -1
    near_at_pill = -1
    power_eaten = 0
    steps = 0
    first_action = None
    hold_broken = False

    raw = raw0
    for t in range(horizon):
        mask = action_mask(raw, mask_mode)
        if hold_action is not None and t < hold_steps and not hold_broken:
            if mask[hold_action]:
                a = int(hold_action)
            else:
                hold_broken = True
                if not continue_after_hold_block:
                    break
                a = _tail_act(env, tail_mode, table, graph, mask)
        else:
            a = _tail_act(env, tail_mode, table, graph, mask)
        if t == 0:
            first_action = int(a)
        done = lib.pm_step(int(a), fs, p)
        steps += 1
        if o.lives < lives0:
            life_lost, death_step = True, t
            game_over = bool(done)
            break
        if done:
            game_over = True
            break
        if o.level != level0:
            level_cleared = True
            break
        ptx, pty = _tile_of(o.pacman[0], o.pacman[1])
        if first_dot_step < 0 and o.dots_eaten != dots0:
            first_dot_step = t
        near = 0
        for i in range(4):
            g = o.ghosts[i]
            if g[3] in DANGEROUS:
                gx, gy = _tile_of(g[0], g[1])
                if abs(gx - ptx) + abs(gy - pty) <= 6:
                    near += 1
        if pills:
            for k in range(len(pills) - 1, -1, -1):
                x, y = pills[k]
                if o.tiles[y][x] != 3:
                    pills.pop(k)
                    power_eaten += 1
                    if first_pill_step < 0:
                        first_pill_step, near_at_pill = t, near
        e = sim._ghosts_eaten_counter()
        if e > eaten_prev:
            ghosts_eaten += e - eaten_prev
        eaten_prev = e
        raw = env._get_obs()

    sim.stats["sim_steps"] += steps
    pellets = (int(o.dots_eaten) - dots0) + PELLETS_PER_LEVEL * (int(o.level) - level0)
    if life_lost or game_over or level_cleared:
        end_danger, end_pellet, end_safe, end_escape_ratio = -1, 40, 0, -1.0
    else:
        ptx, pty = _tile_of(o.pacman[0], o.pacman[1])
        node = pty * COLS + ptx
        row = table[node].astype(np.int32)
        ghosts = []
        for i in range(4):
            g = o.ghosts[i]
            if g[3] in DANGEROUS:
                gx, gy = _tile_of(g[0], g[1])
                ghosts.append(gy * COLS + gx)
        tiles_end = np.ctypeslib.as_array(o.tiles)
        pel_nodes = np.flatnonzero((tiles_end == 2) | (tiles_end == 3))
        if pel_nodes.size:
            dp = row[pel_nodes]
            dp = dp[dp >= 0]
            end_pellet = int(dp.min()) if dp.size else 40
        else:
            end_pellet = 0
        if ghosts:
            gd = table[ghosts].astype(np.int32)
            gd[gd < 0] = FAR
            gmin = gd.min(axis=0)
            dd = int(gmin[node])
            end_danger = dd if dd < FAR else -1
            end_safe = int(np.count_nonzero((row >= 0) & (row <= SAFE_RADIUS) & (row < gmin)))
            near_mask = (row > 0) & (row <= 6)
            if near_mask.any() and dd <= 12:
                end_escape_ratio = float(np.mean(row[near_mask] < gmin[near_mask])) - 1.0
            else:
                end_escape_ratio = 0.0
        else:
            end_danger = -1
            end_safe = int(np.count_nonzero((row >= 0) & (row <= SAFE_RADIUS)))
            end_escape_ratio = 0.0

    return {
        "first_action": first_action,
        "steps": steps,
        "life_lost": life_lost,
        "death_step": death_step,
        "game_over": game_over,
        "level_cleared": level_cleared,
        "pellets_eaten": int(pellets),
        "first_pellet_step": first_dot_step,
        "power_pellets_eaten": power_eaten,
        "first_power_pellet_step": first_pill_step,
        "dangerous_near_power_pellet": near_at_pill,
        "ghosts_eaten": ghosts_eaten,
        "score_gain": int(o.score) - score0,
        "end_danger_distance": end_danger,
        "end_pellet_distance": end_pellet,
        "end_safe_tiles": end_safe,
        "end_escape_ratio": end_escape_ratio,
    }


def _tail_act(pe, tail_mode, table, graph, mask):
    if tail_mode == "controller":
        a = int(pe._lib.pm_bfs_action())
    elif tail_mode == "hunt":
        a = _hunt_action(pe, table, graph)
    elif tail_mode == "keep":
        a = 0
    else:
        a = 0
    if mask[a]:
        return a
    return int(np.flatnonzero(mask)[0])


def _planner_style_score(out, horizon, danger_near=False, endgame=False):
    """Planner-inspired survival-first scoring over factual simulated outcomes."""
    w_surv = 6000.0 if danger_near else 2000.0
    w_esc = 180.0 if danger_near else 60.0
    w_pel = 5.0 if danger_near else 10.0
    w_lvl = 6000.0 if endgame else 3000.0
    w_nav = 90.0 if endgame else 30.0
    w_time = 10.0 if danger_near else 20.0
    s = 0.0
    if out["life_lost"] or out["game_over"]:
        t = max(out["death_step"], 0)
        s -= w_surv * (0.98 ** t)
        s -= w_nav + w_esc
    else:
        s -= w_nav * (min(max(out["end_pellet_distance"], 0), 40) / 40.0)
        s += w_esc * out["end_escape_ratio"]
    s += w_pel * out["pellets_eaten"]
    s += w_lvl * (1.0 if out["level_cleared"] else 0.0)
    s += 40.0 * out["ghosts_eaten"]
    if out["power_pellets_eaten"] > 0 and out["ghosts_eaten"] == 0 and out["dangerous_near_power_pellet"] < 1:
        s -= 40.0 * out["power_pellets_eaten"]
    fp = out["first_pellet_step"] if out["first_pellet_step"] >= 0 else horizon
    s -= w_time * (fp / float(horizon))
    return float(s)


# ----------------------------------------------------------------------------------------------------------------
# 3. Committed-plan prototype decision functions
# ----------------------------------------------------------------------------------------------------------------

class CommittedPrototype:
    """Base interface for human-reference multi-step predictive prototypes."""

    def __init__(self, name, description, exec_mode="matched"):
        self.name = name
        self.description = description
        self.origin = ORIGIN_HUMAN
        self.exec_mode = exec_mode          # "matched" | "mismatch_k1"

    def decide(self, sim, native_snap, raw, mask_mode="stationary"):
        """Return `(CommittedPlan | None, sim_steps_used)`."""
        raise NotImplementedError


class D1EscapeHoldOnly(CommittedPrototype):
    """M1: Corridor escape via 6-step directional hold (`[a]*6`, evaluated with controller tail over H=48).
    Only fires when `danger_distance <= 8` AND a directional 6-step hold strictly improves over `controller` alone
    (or rescues from death when `controller` dies). Executes ONLY the 6-step hold (matches the deviated prefix)."""

    def __init__(self, name="m1_d1_escape_commit6", hold=6, horizon=48, trigger=8, margin=15.0):
        super().__init__(name, f"Corridor escape hold={hold} (H={horizon}), fires only when hold beats controller")
        self.hold, self.horizon, self.trigger, self.margin = int(hold), int(horizon), int(trigger), float(margin)

    def decide(self, sim, native_snap, raw, mask_mode="stationary"):
        st = _danger_and_pellet(raw)
        if st["danger_distance"] > self.trigger:
            return None, 0
        mask = action_mask(raw, mask_mode)
        s0 = sim.stats["sim_steps"]
        ctrl = simulate_committed_prefix(sim, native_snap, None, 0, "controller", self.horizon, mask_mode)
        ctrl_sc = _planner_style_score(ctrl, self.horizon, danger_near=True, endgame=st["pellets_left"] <= 30)
        best_a, best_out, best_sc = None, None, None
        for a in (1, 2, 3, 4):
            if not mask[a]:
                continue
            o = simulate_committed_prefix(sim, native_snap, a, self.hold, "controller", self.horizon, mask_mode)
            sc = _planner_style_score(o, self.horizon, danger_near=True, endgame=st["pellets_left"] <= 30)
            if best_sc is None or sc > best_sc:
                best_a, best_out, best_sc = a, o, sc
        used = sim.stats["sim_steps"] - s0
        if best_a is None:
            return None, used
        # Fire only when a held direction rescues a doomed controller OR beats controller cleanly.
        rescues = (ctrl["life_lost"] or ctrl["game_over"]) and not (best_out["life_lost"] or best_out["game_over"])
        if not rescues and (best_sc - ctrl_sc) < self.margin:
            return None, used
        if best_out["life_lost"] and ctrl["life_lost"] and best_out["death_step"] <= ctrl["death_step"]:
            return None, used
        return CommittedPlan(
            hold_action=best_a, hold_steps=self.hold, tail_mode="none",
            exec_steps=self.hold, first_action=best_a, label=f"hold{best_a}x{self.hold}",
        ), used


class D1EscapeFullPlan(CommittedPrototype):
    """M2: Corridor escape committing to the FULL winning plan (`[a]*hold + controller` OR `controller`) for `exec_steps`.
    Addresses the key finding that `controller` already survives 62-71% of pre-death states where PPO wandered into ghosts."""

    def __init__(self, name="m2_d1_escape_commit12", hold=6, exec_steps=12, horizon=48, trigger=8, exec_mode="matched"):
        super().__init__(name, f"Depth-1 escape full committed plan (hold={hold}, exec={exec_steps}, H={horizon}, {exec_mode})",
                         exec_mode=exec_mode)
        self.hold, self.exec_steps, self.horizon, self.trigger = int(hold), int(exec_steps), int(horizon), int(trigger)

    def decide(self, sim, native_snap, raw, mask_mode="stationary"):
        st = _danger_and_pellet(raw)
        if st["danger_distance"] > self.trigger:
            return None, 0
        mask = action_mask(raw, mask_mode)
        s0 = sim.stats["sim_steps"]
        endgame = st["pellets_left"] <= 30
        # Evaluate controller baseline + 4 directional holds (5 rollouts total)
        ctrl = simulate_committed_prefix(sim, native_snap, None, 0, "controller", self.horizon, mask_mode)
        best_kind, best_a, best_out, best_sc = "ctrl", None, ctrl, _planner_style_score(ctrl, self.horizon, danger_near=True, endgame=endgame)
        for a in (1, 2, 3, 4):
            if not mask[a]:
                continue
            o = simulate_committed_prefix(sim, native_snap, a, self.hold, "controller", self.horizon, mask_mode)
            sc = _planner_style_score(o, self.horizon, danger_near=True, endgame=endgame)
            if sc > best_sc:
                best_kind, best_a, best_out, best_sc = "hold", a, o, sc
        used = sim.stats["sim_steps"] - s0
        if best_out["life_lost"] or best_out["game_over"]:
            # If every rollout still dies, only intervene if best delays death past 8 steps.
            if best_out["death_step"] < 8:
                return None, used
        eff_exec = 1 if self.exec_mode == "mismatch_k1" else self.exec_steps
        if best_kind == "ctrl":
            return CommittedPlan(
                hold_action=None, hold_steps=0, tail_mode="controller",
                exec_steps=eff_exec, first_action=int(ctrl["first_action"]),
                label=f"ctrl_x{eff_exec}",
            ), used
        return CommittedPlan(
            hold_action=best_a, hold_steps=min(self.hold, eff_exec),
            tail_mode="controller" if eff_exec > self.hold else "none",
            exec_steps=eff_exec, first_action=int(best_a),
            label=f"hold{best_a}x{min(self.hold, eff_exec)}_ctrl{max(eff_exec - self.hold, 0)}",
        ), used


class SafeEndgameCommit(CommittedPrototype):
    """M3: Verified-safe endgame / anti-stagnation sweeper (`pellets_left <= 50` or `d_pellet >= 7`).
    Fast-path: checks 1 rollout of `controller` (H=60); only tests `[a]*6 + controller` if `controller` dies or stalls."""

    def __init__(self, name="m3_safe_endgame_commit12", hold=6, exec_steps=12, horizon=60):
        super().__init__(name, f"Verified-safe endgame/far-pellet sweeper (exec={exec_steps}, H={horizon})")
        self.hold, self.exec_steps, self.horizon = int(hold), int(exec_steps), int(horizon)

    def decide(self, sim, native_snap, raw, mask_mode="stationary"):
        st = _danger_and_pellet(raw)
        if st["pellets_left"] > 50 and (st["d_pellet"] < 0 or st["d_pellet"] < 7):
            return None, 0
        mask = action_mask(raw, mask_mode)
        s0 = sim.stats["sim_steps"]
        ctrl = simulate_committed_prefix(sim, native_snap, None, 0, "controller", self.horizon, mask_mode)
        ctrl_ok = (not ctrl["life_lost"]) and (not ctrl["game_over"])
        ctrl_progress = ctrl["level_cleared"] or ctrl["pellets_eaten"] > 0 or (
            st["d_pellet"] >= 0 and ctrl["end_pellet_distance"] <= st["d_pellet"] - 2
        )
        # Fast path: safe and making progress with just 1 rollout!
        if ctrl_ok and ctrl_progress and st["danger_distance"] > 6:
            used = sim.stats["sim_steps"] - s0
            return CommittedPlan(
                hold_action=None, hold_steps=0, tail_mode="controller",
                exec_steps=self.exec_steps, first_action=int(ctrl["first_action"]),
                label=f"endgame_ctrl_x{self.exec_steps}",
            ), used
        # Otherwise check directional holds too (handles ghosts guarding the last pellets)
        best_kind, best_a, best_out = "ctrl", None, ctrl
        best_sc = _planner_style_score(ctrl, self.horizon, danger_near=st["danger_distance"] <= 8, endgame=True)
        for a in (1, 2, 3, 4):
            if not mask[a]:
                continue
            o = simulate_committed_prefix(sim, native_snap, a, self.hold, "controller", self.horizon, mask_mode)
            sc = _planner_style_score(o, self.horizon, danger_near=st["danger_distance"] <= 8, endgame=True)
            if sc > best_sc:
                best_kind, best_a, best_out, best_sc = "hold", a, o, sc
        used = sim.stats["sim_steps"] - s0
        if best_out["life_lost"] or best_out["game_over"]:
            return None, used
        if best_kind == "ctrl":
            return CommittedPlan(
                hold_action=None, hold_steps=0, tail_mode="controller",
                exec_steps=self.exec_steps, first_action=int(ctrl["first_action"]),
                label=f"endgame_ctrl_x{self.exec_steps}",
            ), used
        return CommittedPlan(
            hold_action=best_a, hold_steps=min(self.hold, self.exec_steps),
            tail_mode="controller" if self.exec_steps > self.hold else "none",
            exec_steps=self.exec_steps, first_action=int(best_a),
            label=f"endgame_hold{best_a}_x{self.exec_steps}",
        ), used


class PowerPelletTurnaroundCommit(CommittedPrototype):
    """M4: Power-pellet timing & turnaround (`pills_left > 0`, `danger_distance <= 9`, `frightened == 0`, `d_pill <= 14`).
    Only fires when a `hunt` plan eats a power pill, survives, AND either rescues a doomed `controller` or eats >= 1 ghost."""

    def __init__(self, name="m4_power_pellet_commit16", hold=6, exec_steps=16, horizon=60):
        super().__init__(name, f"Power-pellet timing turnaround (hold={hold}, exec={exec_steps}, H={horizon})")
        self.hold, self.exec_steps, self.horizon = int(hold), int(exec_steps), int(horizon)

    def decide(self, sim, native_snap, raw, mask_mode="stationary"):
        st = _danger_and_pellet(raw)
        if st["pills_left"] == 0 or st["frightened"] > 0 or st["danger_distance"] > 9 or st["d_pill"] > 14:
            return None, 0
        mask = action_mask(raw, mask_mode)
        s0 = sim.stats["sim_steps"]
        ctrl = simulate_committed_prefix(sim, native_snap, None, 0, "controller", self.horizon, mask_mode)
        ctrl_dies = ctrl["life_lost"] or ctrl["game_over"]
        cands = []
        h0 = simulate_committed_prefix(sim, native_snap, None, 0, "hunt", self.horizon, mask_mode)
        cands.append(("hunt", None, h0))
        for a in (1, 2, 3, 4):
            if not mask[a]:
                continue
            o = simulate_committed_prefix(sim, native_snap, a, self.hold, "hunt", self.horizon, mask_mode)
            cands.append(("hold_hunt", a, o))
        best = None
        best_val = None
        for kind, a, o in cands:
            if o["life_lost"] or o["game_over"] or o["power_pellets_eaten"] <= 0:
                continue
            rescues = ctrl_dies
            good_turnaround = o["ghosts_eaten"] >= 1 and o["dangerous_near_power_pellet"] >= 1
            if not (rescues or good_turnaround):
                continue
            val = 300.0 * o["ghosts_eaten"] + 15.0 * o["pellets_eaten"] + (1000.0 if rescues else 0.0) + 2.0 * o["end_safe_tiles"]
            if best_val is None or val > best_val:
                best, best_val = (kind, a, o), val
        used = sim.stats["sim_steps"] - s0
        if best is None:
            return None, used
        kind, a, o = best
        if kind == "hunt":
            return CommittedPlan(
                hold_action=None, hold_steps=0, tail_mode="hunt",
                exec_steps=self.exec_steps, first_action=int(o["first_action"]),
                label=f"power_hunt_x{self.exec_steps}",
            ), used
        return CommittedPlan(
            hold_action=a, hold_steps=min(self.hold, self.exec_steps),
            tail_mode="hunt", exec_steps=self.exec_steps, first_action=int(a),
            label=f"power_hold{a}_hunt_x{self.exec_steps}",
        ), used


class UnifiedDangerEndgameCommit(CommittedPrototype):
    """M5: Trigger-gated unified survival + endgame committed navigator.
    Triggers ONLY in the agent's measured blind/danger zones: `danger_distance <= 8` OR `pellets_left <= 50` OR `d_pellet >= 7`.
    Uses 1-rollout fast path in safe endgame; 5-rollout depth-1 hold+controller search when in danger or when controller stalls."""

    def __init__(self, name="m5_d1_unified_commit12", hold=6, exec_steps=12, horizon=48, exec_mode="matched"):
        super().__init__(name, f"Unified danger+endgame committed navigator (hold={hold}, exec={exec_steps}, H={horizon}, {exec_mode})",
                         exec_mode=exec_mode)
        self.hold, self.exec_steps, self.horizon = int(hold), int(exec_steps), int(horizon)

    def decide(self, sim, native_snap, raw, mask_mode="stationary"):
        st = _danger_and_pellet(raw)
        in_danger = st["danger_distance"] <= 8
        in_endgame = st["pellets_left"] <= 50 or (st["d_pellet"] >= 7)
        if not (in_danger or in_endgame):
            return None, 0
        mask = action_mask(raw, mask_mode)
        s0 = sim.stats["sim_steps"]
        ctrl = simulate_committed_prefix(sim, native_snap, None, 0, "controller", self.horizon, mask_mode)
        ctrl_ok = (not ctrl["life_lost"]) and (not ctrl["game_over"])
        eff_exec = 1 if self.exec_mode == "mismatch_k1" else self.exec_steps
        # 1-rollout fast path in safe endgame/far-pellet states
        if (not in_danger) and ctrl_ok and (
            ctrl["level_cleared"] or ctrl["pellets_eaten"] >= 2 or (st["d_pellet"] >= 0 and ctrl["end_pellet_distance"] <= st["d_pellet"] - 2)
        ):
            used = sim.stats["sim_steps"] - s0
            return CommittedPlan(
                hold_action=None, hold_steps=0, tail_mode="controller",
                exec_steps=eff_exec, first_action=int(ctrl["first_action"]),
                label=f"uni_ctrl_x{eff_exec}",
            ), used
        # Full 5-rollout depth-1 search
        endgame_w = st["pellets_left"] <= 35
        best_kind, best_a, best_out = "ctrl", None, ctrl
        best_sc = _planner_style_score(ctrl, self.horizon, danger_near=in_danger, endgame=endgame_w)
        for a in (1, 2, 3, 4):
            if not mask[a]:
                continue
            o = simulate_committed_prefix(sim, native_snap, a, self.hold, "controller", self.horizon, mask_mode)
            sc = _planner_style_score(o, self.horizon, danger_near=in_danger, endgame=endgame_w)
            if sc > best_sc:
                best_kind, best_a, best_out, best_sc = "hold", a, o, sc
        used = sim.stats["sim_steps"] - s0
        if (best_out["life_lost"] or best_out["game_over"]) and best_out["death_step"] < 8:
            return None, used
        if best_kind == "ctrl":
            return CommittedPlan(
                hold_action=None, hold_steps=0, tail_mode="controller",
                exec_steps=eff_exec, first_action=int(ctrl["first_action"]),
                label=f"uni_ctrl_x{eff_exec}",
            ), used
        return CommittedPlan(
            hold_action=best_a, hold_steps=min(self.hold, eff_exec),
            tail_mode="controller" if eff_exec > self.hold else "none",
            exec_steps=eff_exec, first_action=int(best_a),
            label=f"uni_hold{best_a}_x{eff_exec}",
        ), used


def build_prototype_suite():
    """All candidate arms for matched offline screening against the 2-capability hybrid PPO agent."""
    compiled = {k: compile_skill(src) for k, src in EXISTING_API_SOURCES.items()}
    return [
        # Group 1: Existing single-step predictive API (zero wrapper changes; tie-abstain-v2)
        {"label": "p1_abstain_escape_h40_k1", "family": "existing_api", "origin": ORIGIN_HUMAN, "exec": "k1", "skill": compiled["p1_abstain_escape_h40"]},
        {"label": "p1_abstain_escape_h40_opt12", "family": "existing_api_option", "origin": ORIGIN_HUMAN, "exec": "opt12", "skill": compiled["p1_abstain_escape_h40"]},
        {"label": "p2_endgame_nav_h40_k1", "family": "existing_api", "origin": ORIGIN_HUMAN, "exec": "k1", "skill": compiled["p2_endgame_nav_h40"]},
        {"label": "p2_endgame_nav_h40_opt12", "family": "existing_api_option", "origin": ORIGIN_HUMAN, "exec": "opt12", "skill": compiled["p2_endgame_nav_h40"]},
        {"label": "p3_power_hunt_h40_k1", "family": "existing_api", "origin": ORIGIN_HUMAN, "exec": "k1", "skill": compiled["p3_power_hunt_h40"]},
        {"label": "p3_power_hunt_h40_opt12", "family": "existing_api_option", "origin": ORIGIN_HUMAN, "exec": "opt12", "skill": compiled["p3_power_hunt_h40"]},
        # Group 2: Matched multi-step committed-plan prototypes
        {"label": "m1_d1_escape_commit6", "family": "committed_plan", "origin": ORIGIN_HUMAN, "exec": "commit6",
         "proto": D1EscapeHoldOnly("m1_d1_escape_commit6", hold=6, horizon=48, trigger=8)},
        {"label": "m2_d1_escape_commit12", "family": "committed_plan", "origin": ORIGIN_HUMAN, "exec": "commit12",
         "proto": D1EscapeFullPlan("m2_d1_escape_commit12", hold=6, exec_steps=12, horizon=48, trigger=8, exec_mode="matched")},
        {"label": "m2_d1_escape_mismatch_k1", "family": "mismatch_control", "origin": ORIGIN_HUMAN, "exec": "mismatch_k1",
         "proto": D1EscapeFullPlan("m2_d1_escape_mismatch_k1", hold=6, exec_steps=12, horizon=48, trigger=8, exec_mode="mismatch_k1")},
        {"label": "m3_safe_endgame_commit12", "family": "committed_plan", "origin": ORIGIN_HUMAN, "exec": "commit12",
         "proto": SafeEndgameCommit("m3_safe_endgame_commit12", hold=6, exec_steps=12, horizon=60)},
        {"label": "m4_power_pellet_commit16", "family": "committed_plan", "origin": ORIGIN_HUMAN, "exec": "commit16",
         "proto": PowerPelletTurnaroundCommit("m4_power_pellet_commit16", hold=6, exec_steps=16, horizon=60)},
        {"label": "m5_d1_unified_commit6", "family": "committed_plan", "origin": ORIGIN_HUMAN, "exec": "commit6",
         "proto": UnifiedDangerEndgameCommit("m5_d1_unified_commit6", hold=6, exec_steps=6, horizon=48, exec_mode="matched")},
        {"label": "m5_d1_unified_commit12", "family": "committed_plan", "origin": ORIGIN_HUMAN, "exec": "commit12",
         "proto": UnifiedDangerEndgameCommit("m5_d1_unified_commit12", hold=6, exec_steps=12, horizon=48, exec_mode="matched")},
        # Group 3: Handcrafted Planner upper-bound instrument (NEVER a capability)
        {"label": "INST_planner_d1_h60_k12", "family": "instrument", "origin": ORIGIN_INSTRUMENT, "exec": "planner_k12", "proto": None},
    ]
