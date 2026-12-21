"""Per-episode metrics from env info (the game's own values, independent of the training reward), and their
aggregate over several episodes.

Times are in 60 Hz game ticks from info["ticks"] (ticks since reset, including no-op start steps).
A level's clear time runs from the level's start to the next level's start. The game's level-won
animation and READY pause are skipped inside one agent step, so each clear time includes that fixed
transition; it is the same for every policy, so comparisons are unaffected.

Pellets are dots plus power pills (244 per level). pellets_per_level lists, per level reached, the pellets
eaten in it (244 for a cleared level; the last entry is the level in which the game ended).
first_level_fraction = pellets eaten in the first level / 244 (1.0 when it was cleared).
completion_rate = first-level completion rate: the fraction of episodes that cleared at least one level.
A suite counts as reliably completing the first level when completion_rate >= RELIABLE_COMPLETION over at
least RELIABLE_MIN_EPISODES episodes, so one lucky episode (or the single-episode det_fixed suite) never does.

Stationary steps (skillforge.masking.stood_still): steps in which Pac-Man did not move and stands stopped against a
wall; stationary_pct = 100 * stationary steps / steps. Running into a wall is not stationary (he moved); every
following step that he stays there is. A stall is a run of at least STALL_MIN_STEPS consecutive stationary steps
(20 game ticks); stall_deaths counts lives lost directly at the end of a stall. longest_stop is the longest run of
stationary steps."""
import statistics

PELLETS_PER_LEVEL = 244
RELIABLE_COMPLETION = 0.8
RELIABLE_MIN_EPISODES = 10
STALL_MIN_STEPS = 5


class EpisodeTracker:
    def __init__(self, reset_info):
        self.level = reset_info.get("level", 0)
        self.start_level = self.level
        self.lives = reset_info.get("lives", 3)
        self.level_start_tick = 0
        self.level_ticks = []
        self.pellets = []
        self.deaths = 0
        self.steps = 0
        self.stopped_steps = self.run = self.longest_stop = self.stalls = self.stall_deaths = 0

    def update(self, info, stopped=False):
        """info: the step's info; stopped: a stationary step (masking.stood_still). A multi-step hybrid decision (info["option_stopped"]: one
        stationary flag per executed primitive step, skills/hybrid_env.py) counts every primitive step it executed; `stopped` is then ignored.
        Options end at a lost life or a cleared level, so those happen on the decision's last step."""
        flags = info.get("option_stopped")
        if flags is None:
            flags = [stopped]
        lost = info["lives"] < self.lives
        for j, flag in enumerate(flags):
            self.steps += 1
            if lost and j == len(flags) - 1:
                self.deaths += self.lives - info["lives"]
                self.stall_deaths += self.run >= STALL_MIN_STEPS
                flag = False                             # Pac-Man restarts at his start position
            if flag:
                self.stopped_steps += 1
                self.run += 1
                self.longest_stop = max(self.longest_stop, self.run)
                self.stalls += self.run == STALL_MIN_STEPS
            else:
                self.run = 0
        self.lives = info["lives"]
        if info["level"] > self.level:
            self.level_ticks.append(info["ticks"] - self.level_start_tick)
            self.pellets.append(PELLETS_PER_LEVEL)   # a level only ends by eating all of its pellets
            self.level_start_tick = info["ticks"]
            self.level = info["level"]

    def finish(self, info, truncated):
        pellets = self.pellets + [int(info["dots_eaten"])]
        return {
            "score": int(info["score"]),
            "levels_cleared": self.level - self.start_level,
            "level_clear_ticks": self.level_ticks,
            "pellets_per_level": pellets,
            "first_level_fraction": pellets[0] / PELLETS_PER_LEVEL,
            "deaths": self.deaths,
            "steps": self.steps,
            "game_ticks": int(info["ticks"]),
            "dots_eaten_final_level": int(info["dots_eaten"]),
            "terminated": not truncated,
            "truncated": bool(truncated),
            "termination_reason": "time_limit" if truncated else "game_over",
            "noop_start": int(info.get("noop_start", 0)),
            "stationary_steps": self.stopped_steps,
            "stationary_pct": 100 * self.stopped_steps / max(self.steps, 1),
            "longest_stop": self.longest_stop,
            "stalls": self.stalls,
            "stall_deaths": self.stall_deaths,
            **({"reward": {"scale": "raw", "total": float(info["reward_episode_raw"]),
                           "components": {k[len("reward_"):]: float(v) for k, v in info.items()
                                          if k.startswith("reward_") and k not in ("reward_terms", "reward_episode_raw")}}}
               if "reward_episode_raw" in info else {}),
        }


def stats(values):
    if not values:
        return None
    return {"mean": statistics.fmean(values), "median": statistics.median(values), "std": statistics.pstdev(values),
            "min": min(values), "max": max(values)}


def reliable(summary):
    """True when the summary shows reliable first-level completion (see module docstring)."""
    return summary["episodes"] >= RELIABLE_MIN_EPISODES and summary["completion_rate"] >= RELIABLE_COMPLETION


def summarize(episodes):
    """Aggregate metrics over episodes (see the module docstring for definitions)."""
    first = [e["level_clear_ticks"][0] for e in episodes if e["level_clear_ticks"]]
    every = [t for e in episodes for t in e["level_clear_ticks"]]
    return {
        "episodes": len(episodes),
        "score": stats([e["score"] for e in episodes]),
        "levels_cleared": stats([e["levels_cleared"] for e in episodes]),
        "completion_rate": sum(e["levels_cleared"] >= 1 for e in episodes) / len(episodes),
        "episodes_completing_first_level": sum(e["levels_cleared"] >= 1 for e in episodes),
        "first_level_fraction": stats([e["first_level_fraction"] for e in episodes]),
        "pellets_per_level": stats([p for e in episodes for p in e["pellets_per_level"]]),
        "first_level_clear_ticks": stats(first),
        "level_clear_ticks": stats(every),
        "deaths": stats([e["deaths"] for e in episodes]),
        "steps": stats([e["steps"] for e in episodes]),
        "truncated_rate": sum(e["truncated"] for e in episodes) / len(episodes),
        "truncated_episodes": sum(1 for e in episodes if e.get("truncated")),
        "natural_end_episodes": sum(1 for e in episodes if not e.get("truncated")),
        "natural_end_rate": sum(1 for e in episodes if not e.get("truncated")) / len(episodes),
        "stationary_pct": stats([e["stationary_pct"] for e in episodes]),
        "longest_stop": stats([e["longest_stop"] for e in episodes]),
        "stalls": stats([e["stalls"] for e in episodes]),
        "stall_deaths": stats([e["stall_deaths"] for e in episodes]),
    }
