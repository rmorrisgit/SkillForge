"""Per-episode metrics from env info, and their aggregate over several episodes.

Times are in 60 Hz game ticks from info["ticks"] (ticks since reset, including no-op start steps).
A level's clear time runs from the level's start to the next level's start. The game's level-won
animation and READY pause are skipped inside one agent step, so each clear time includes that fixed
transition; it is the same for every policy, so comparisons are unaffected.

Pellets are dots plus power pills (244 per level). pellets_per_level lists, per level reached, the pellets
eaten in it (244 for a cleared level; the last entry is the level in which the game ended).
first_level_fraction = pellets eaten in the first level / 244 (1.0 when it was cleared).
completion_rate = first-level completion rate: the fraction of episodes that cleared at least one level.
A suite counts as reliably completing the first level when completion_rate >= RELIABLE_COMPLETION over at
least RELIABLE_MIN_EPISODES episodes, so one lucky episode (or the single-episode det_fixed suite) never does."""
import statistics

PELLETS_PER_LEVEL = 244
RELIABLE_COMPLETION = 0.8
RELIABLE_MIN_EPISODES = 10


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

    def update(self, info):
        self.steps += 1
        if info["lives"] < self.lives:
            self.deaths += self.lives - info["lives"]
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
            "noop_start": int(info.get("noop_start", 0)),
        }


def _stats(values):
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
        "score": _stats([e["score"] for e in episodes]),
        "levels_cleared": _stats([e["levels_cleared"] for e in episodes]),
        "completion_rate": sum(e["levels_cleared"] >= 1 for e in episodes) / len(episodes),
        "episodes_completing_first_level": sum(e["levels_cleared"] >= 1 for e in episodes),
        "first_level_fraction": _stats([e["first_level_fraction"] for e in episodes]),
        "pellets_per_level": _stats([p for e in episodes for p in e["pellets_per_level"]]),
        "first_level_clear_ticks": _stats(first),
        "level_clear_ticks": _stats(every),
        "deaths": _stats([e["deaths"] for e in episodes]),
        "steps": _stats([e["steps"] for e in episodes]),
        "truncated_rate": sum(e["truncated"] for e in episodes) / len(episodes),
    }
