"""Selective-use diagnostic: what happens when a skill is chosen in ONE state, compared with not choosing it.

Diagnostic only: nothing here is an acceptance requirement, and the evaluator's verdict does not depend on it.

Why: the hybrid PPO policy will pick a skill only in states where it expects a benefit, while the forced-activation gameplay
stage plays the skill in every state where it is usable. A specialist that helps in some states and hurts in others fails
forced activation, although a selective policy could still profit from it. This module measures the per-state effect.

Protocol (reproducible, no change to the game engine):
  1. Branch points: play seeded episodes like scenarios.collect_scenarios (seeded no-op starts, seeded exploration noise)
     and record, for every `stride`-th step, the raw observation and the exact action sequence that led to it from reset.
     The game is deterministic, so replaying that sequence reproduces the state exactly (checked by state_key on replay).
     A development pool and a held-out pool come from different seeds; the held-out pool excludes every development state.
  2. For a candidate and objective: take the branch points in the objective's situation where the skill is usable and its
     action differs from the pathfinding controller's (where they agree, both branches are identical by construction).
  3. From each such state play two branches for `horizon` steps: (a) the skill's action, then the skill again while it
     stays usable for up to `skill_steps` steps, then the controller; (b) the controller throughout. Both start from the
     same replayed state. The controller-only branch does not depend on the candidate and is cached.
  4. Per branch: whether Pac-Man lost a life, steps survived, score gained, pellets eaten, power pellets eaten, ghosts eaten,
     closest maze distance to a dangerous ghost, and the objective's own progress (see OBJECTIVE_PROGRESS).
  5. Per state: benefit, harm or neutral (classify); aggregated overall and by circumstance (distance to the nearest
     dangerous ghost, frightened ghosts present) so the report says where the skill helps.

Development results (aggregates and a few examples) are shown to the agents. Held-out results are stored in the
evaluation report only and never enter an agent prompt."""
from dataclasses import dataclass

import numpy as np

from skillforge.discovery.scenarios import StateFacts, state_key
from skillforge.masking import action_mask
from skillforge.skills.api import build_state, ghost_tile, player_tile
from skillforge.skills.maze import blocked_bytes, graph_for, to_index

# objective metric -> what counts as progress over the horizon (higher is better)
OBJECTIVE_PROGRESS = {
    "frightened_distance_gain": ("ghosts_eaten", "frightened ghosts eaten"),
    "power_pellet_distance_gain": ("pills_eaten", "power pellets eaten"),
    "pellet_distance_gain": ("pellets_eaten", "dots and power pellets eaten"),
    "danger_distance_gain": ("min_danger", "closest distance to a dangerous ghost (higher is safer)"),
}
DANGER_BUCKETS = (("dangerous ghost within 3 steps", 0, 3), ("dangerous ghost 4-8 steps away", 4, 8), ("no dangerous ghost within 8 steps", 9, None))
MAX_EXAMPLES = 3


@dataclass
class BranchPoint:
    index: int
    raw: dict
    ticks: int
    baseline_action: int
    prefix: tuple            # (episode action array, length): actions from reset that reproduce `raw`
    timers: tuple = None     # PacmanEnv.timers() at this state
    episode: int = 0         # ordinal of the game this state came from (stable across runs: the unit a cluster bootstrap resamples)

    def actions(self):
        arr, n = self.prefix
        return arr[:n]


def collect_branch_points(seed, n_points, stride=5, noop_max=30, epsilons=(0.1, 0.5), exclude=frozenset(), max_steps=4000):
    """n_points distinct replayable states (none in `exclude`). Deterministic for a given seed."""
    from pacman_gym import PacmanEnv
    rng = np.random.default_rng(seed)
    env = PacmanEnv(frame_skip=4)
    out, episode, seen = [], 0, set(exclude)
    try:
        while len(out) < n_points:
            if episode > 20000:
                raise RuntimeError("could not collect enough distinct branch points")
            eps = epsilons[episode % len(epsilons)]
            episode += 1
            obs, info = env.reset()
            actions = []
            for _ in range(int(rng.integers(0, noop_max + 1))):
                actions.append(0)
                obs, _, done, _, info = env.step(0)
            pending, step, done = [], 0, False
            while not done and len(out) + len(pending) < n_points and step < max_steps:
                base = env.baseline_action()
                if step % stride == 0:
                    key = state_key(obs)
                    if key not in seen:
                        seen.add(key)
                        pending.append((len(actions), {k: np.array(v, copy=True) for k, v in obs.items()}, int(info["ticks"]), int(base), env.timers(), episode))
                action = int(rng.integers(0, 5)) if rng.random() < eps else int(base)
                actions.append(action)
                obs, _, done, _, info = env.step(action)
                step += 1
            arr = np.asarray(actions, dtype=np.int8)
            for n, raw, ticks, base, timers, ep in pending:
                out.append(BranchPoint(len(out), raw, ticks, base, (arr, n), timers, ep))
    finally:
        env.close()
    return out


class PelletCounter:
    """Pellets eaten since `start`, by one of two accountings (evaluation.ppo_relative.pellet_accounting).
    legacy          decrease of the tiles that hold a pellet, per step, never negative. The step that eats the last pellet also refills the maze in the same
                    environment step, so that pellet is lost (one per level clear).
    reward_wrapper  info["dots_eaten"] delta plus PELLETS_PER_LEVEL per level gained, exactly what skillforge.envs.RewardObjective rewards."""

    def __init__(self, mode, raw, info):
        from skillforge.metrics import PELLETS_PER_LEVEL
        self.mode, self.per_level = mode, PELLETS_PER_LEVEL
        self.eaten = 0
        self._tiles = _counts(raw)[0]
        self._dots, self._level = int(info["dots_eaten"]), int(info["level"])

    def update(self, raw, info):
        if self.mode == "reward_wrapper":
            self.eaten = int(info["dots_eaten"]) - self._dots + self.per_level * (int(info["level"]) - self._level)
        else:
            tiles = _counts(raw)[0]
            self.eaten += max(self._tiles - tiles, 0)
            self._tiles = tiles
        return self.eaten


def _counts(raw):
    t = raw["tiles"]
    return int(np.count_nonzero((t == 2) | (t == 3))), int(np.count_nonzero(t == 3))


def _danger_distance(graph, raw):
    dangerous = [to_index(ghost_tile(raw, i)) for i in range(4) if int(raw["ghosts"][i][3]) in (1, 2)]
    if not dangerous:
        return None
    dist = graph.bfs([to_index(player_tile(raw))])[0]
    ds = [dist[g] for g in dangerous if dist[g] >= 0]
    return min(ds) if ds else None


class BranchRunner:
    """Replays branch points in one private env and plays the two branches."""

    def __init__(self, horizon, skill_steps, step_budget, mask_mode, checkpoints=(), reference_seed=0):
        from pacman_gym import PacmanEnv
        self.env = PacmanEnv(frame_skip=4)
        self.horizon, self.skill_steps, self.step_budget, self.mask_mode = horizon, skill_steps, step_budget, mask_mode
        self.checkpoints, self.reference_seed = tuple(sorted(set(int(c) for c in checkpoints if 0 < int(c) <= horizon))), int(reference_seed)

    def close(self):
        self.env.close()

    def _replay(self, point):
        obs, info = self.env.reset()
        for a in point.actions():
            obs, _, done, _, info = self.env.step(int(a))
        return obs, info, state_key(obs) == state_key(point.raw)

    def play(self, point, skill=None, first_action=None, commit=None, reference=None):
        """One branch from `point`. skill=None and reference=None: controller only. Otherwise `first_action` (the skill's action in
        the replayed state) is played, the skill continues while usable for up to `commit` steps (default: skill_steps), then the
        controller. `reference` replaces the skill by another intervention of the same length, so a skill can be compared with
        more than the pathfinding controller: "keep_direction" (NOOP) or "random_legal" (seeded by reference_seed and the branch
        point, so it is reproducible and does not depend on the candidate); "controller" is the same as None.
        The result also holds `checkpoints`: the outcome after each configured checkpoint number of steps (carried forward after a
        death), `died_step` and `last_skill_step` (for attributing a death to the intervention)."""
        commit = self.skill_steps if commit is None else int(commit)
        rng = np.random.default_rng([self.reference_seed, int(point.index)]) if reference == "random_legal" else None
        obs, info, same = self._replay(point)
        graph = graph_for(blocked_bytes(obs["tiles"]))
        lives0, score0 = int(info["lives"]), int(info["score"])
        pel_prev, pill_prev = _counts(obs)
        modes_prev = [int(obs["ghosts"][i][3]) for i in range(4)]
        out = {"replay_ok": same, "died": False, "steps": 0, "score": 0, "pellets_eaten": 0, "pills_eaten": 0, "ghosts_eaten": 0,
               "min_danger": _danger_distance(graph, obs), "skill_steps": 0, "died_step": None, "last_skill_step": None,
               "checkpoints": {}}
        done = False
        snap = lambda: {"died": out["died"], "score": int(info["score"]) - score0, "pellets_eaten": out["pellets_eaten"],
                        "pills_eaten": out["pills_eaten"], "ghosts_eaten": out["ghosts_eaten"], "min_danger": out["min_danger"]}
        for t in range(self.horizon):
            if skill is not None and t == 0:
                action = first_action
                out["skill_steps"] += 1
                out["last_skill_step"] = t
            elif skill is not None and t < commit:
                r = skill.run(build_state(obs, int(info["ticks"]), self.mask_mode, timers=self.env.timers()), self.step_budget)
                if r.usable:
                    action = r.action
                    out["skill_steps"] += 1
                    out["last_skill_step"] = t
                else:
                    action = self.env.baseline_action()
            elif reference == "keep_direction" and t < commit:
                action = 0
            elif reference == "random_legal" and t < commit:
                legal = np.nonzero(action_mask(obs, self.mask_mode))[0]
                action = int(legal[int(rng.integers(0, len(legal)))])
            else:
                action = self.env.baseline_action()
            obs, _, done, _, info = self.env.step(int(action))
            out["steps"] = t + 1
            pel, pill = _counts(obs)
            out["pellets_eaten"] += max(pel_prev - pel, 0)          # a level clear refills the maze: ignore increases
            out["pills_eaten"] += max(pill_prev - pill, 0)
            pel_prev, pill_prev = pel, pill
            modes = [int(obs["ghosts"][i][3]) for i in range(4)]
            out["ghosts_eaten"] += sum(1 for a, b in zip(modes_prev, modes) if a == 3 and b == 4)
            modes_prev = modes
            d = _danger_distance(graph, obs)
            if d is not None and (out["min_danger"] is None or d < out["min_danger"]):
                out["min_danger"] = d
            dead = int(info["lives"]) < lives0 or done
            if dead:
                out["died"] = True
                out["died_step"] = t
            if t + 1 in self.checkpoints:
                out["checkpoints"][t + 1] = snap()
            if dead:
                break
        out["score"] = int(info["score"]) - score0
        final = snap()
        for c in self.checkpoints:                      # a branch that ended early keeps its final outcome at later checkpoints
            out["checkpoints"].setdefault(c, final)
        return out


def _progress(branch, key):
    if key == "min_danger":
        return 99 if branch["min_danger"] is None else branch["min_danger"]       # no dangerous ghost at all: maximally safe
    return branch[key]


def classify(skill_branch, base_branch, progress_key, score_band=0, pellet_band=0):
    """benefit / harm / neutral for one state. Losing a life that the controller did not lose is harm; avoiding a death the
    controller suffered is benefit. Otherwise (same survival) more objective progress or more score without less of the
    other is benefit, less of both (or less of one, none of the other) is harm. Differences within the noise bands (score
    points; pellets for the pellet objective) count as no difference: over a short horizon two routes to different dots
    differ by a dot or two without either being better."""
    if skill_branch["died"] != base_branch["died"]:
        return "harm" if skill_branch["died"] else "benefit"
    dp = _progress(skill_branch, progress_key) - _progress(base_branch, progress_key)
    ds = skill_branch["score"] - base_branch["score"]
    if abs(ds) <= score_band:
        ds = 0
    if progress_key == "pellets_eaten" and abs(dp) <= pellet_band:
        dp = 0
    if (dp > 0 and ds >= 0) or (ds > 0 and dp >= 0):
        return "benefit"
    if (dp < 0 and ds <= 0) or (ds < 0 and dp <= 0):
        return "harm"
    return "neutral"


def _bucket(danger):
    for name, lo, hi in DANGER_BUCKETS:
        if danger is None:
            if hi is None:
                return name
            continue
        if danger >= lo and (hi is None or danger <= hi):
            return name
    return DANGER_BUCKETS[-1][0]


def _rate(xs, label):
    return (sum(1 for x in xs if x == label) / len(xs)) if xs else None


def summarize(rows, metric):
    """Aggregate per-state rows into the diagnostic summary."""
    key, desc = OBJECTIVE_PROGRESS[metric]
    branched = [r for r in rows if r["kind"] == "branched"]
    labels = [r["outcome"] for r in branched]
    mean = lambda xs: (sum(xs) / len(xs)) if xs else None

    def group(rs):
        ls = [r["outcome"] for r in rs]
        return {"states": len(rs), "benefit_rate": _rate(ls, "benefit"), "harm_rate": _rate(ls, "harm"),
                "mean_score_delta": mean([r["delta"]["score"] for r in rs]), "mean_progress_delta": mean([r["delta"]["progress"] for r in rs]),
                "skill_death_rate": mean([float(r["skill"]["died"]) for r in rs]), "controller_death_rate": mean([float(r["controller"]["died"]) for r in rs])}

    by_danger = {}
    for name, _, _ in DANGER_BUCKETS:
        rs = [r for r in branched if r["context"]["danger_bucket"] == name]
        if rs:
            by_danger[name] = group(rs)
    by_frightened = {}
    for name, test in (("frightened ghost present", lambda r: r["context"]["frightened"] > 0), ("no frightened ghost", lambda r: r["context"]["frightened"] == 0)):
        rs = [r for r in branched if test(r)]
        if rs:
            by_frightened[name] = group(rs)
    return {
        "metric": metric, "progress": key, "progress_description": desc,
        "situation_states": len(rows), "not_available": sum(r["kind"] == "not_available" for r in rows),
        "same_as_controller": sum(r["kind"] == "same_action" for r in rows), "branched": len(branched),
        "replay_mismatches": sum(1 for r in branched if not (r["skill"]["replay_ok"] and r["controller"]["replay_ok"])),
        "overall": group(branched), "by_danger": by_danger, "by_frightened": by_frightened,
        "benefit_states": labels.count("benefit"), "harm_states": labels.count("harm"), "neutral_states": labels.count("neutral"),
    }


def evaluate_selective(skill, objective, points, runner, facts_of, baseline_cache, max_branches, step_budget, mask_mode,
                       collect_examples=False, score_band=0, pellet_band=0):
    """Run the diagnostic over `points` for one candidate. facts_of(point) -> StateFacts. baseline_cache: dict reused across
    candidates for controller-only branches (keyed by point index). Returns (summary, examples)."""
    rows = []
    for p in points:
        f = facts_of(p)
        if not f.situation(objective["situation"]):
            continue
        if sum(1 for r in rows if r["kind"] == "branched") >= max_branches:
            break
        r = skill.run(build_state(p.raw, p.ticks, mask_mode, timers=p.timers), step_budget)
        if not r.usable:
            rows.append({"kind": "not_available", "point": p.index})
            continue
        if r.action == p.baseline_action:
            rows.append({"kind": "same_action", "point": p.index})
            continue
        if p.index not in baseline_cache:
            baseline_cache[p.index] = runner.play(p)
        base = baseline_cache[p.index]
        sk = runner.play(p, skill, r.action)
        key = OBJECTIVE_PROGRESS[objective["metric"]][0]
        danger = f.dist("danger")[f.player]
        danger = None if danger < 0 else danger
        rows.append({"kind": "branched", "point": p.index, "action": r.action, "controller_action": p.baseline_action,
                     "skill": sk, "controller": base, "outcome": classify(sk, base, key, score_band, pellet_band),
                     "delta": {"score": sk["score"] - base["score"], "progress": _progress(sk, key) - _progress(base, key),
                               "pellets": sk["pellets_eaten"] - base["pellets_eaten"]},
                     "context": {"danger_distance": danger, "danger_bucket": _bucket(danger), "frightened": len(f.sources["frightened"]),
                                 "description": f.describe()}})
    summary = summarize(rows, objective["metric"])
    examples = []
    if collect_examples:
        for label in ("harm", "benefit"):
            for r in [x for x in rows if x.get("outcome") == label][:MAX_EXAMPLES]:
                examples.append({"outcome": label, "point": r["point"], "situation": r["context"]["description"], "skill_action": r["action"],
                                 "controller_action": r["controller_action"], "skill_died": r["skill"]["died"], "controller_died": r["controller"]["died"],
                                 "score_delta": r["delta"]["score"], "progress_delta": r["delta"]["progress"]})
    return summary, examples


def make_facts(cache):
    def facts_of(p):
        if p.index not in cache:
            cache[p.index] = StateFacts(p.raw)
        return cache[p.index]
    return facts_of
