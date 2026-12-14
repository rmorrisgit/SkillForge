"""Lightweight progress reporting with elapsed wall time and estimated remaining time (ETA)."""
import time


def format_duration(seconds):
    """Human-readable duration string (MM:SS under 1 hour, else HhMMmSSs)."""
    if seconds is None or seconds < 0:
        return "--:--"
    total = int(round(float(seconds)))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h{m:02d}m{s:02d}s"
    return f"{m:02d}:{s:02d}"


class ProgressReporter:
    """Tracks completed/total units, elapsed wall time, rate, and ETA.

    Intended for evaluation suites, capability ablations, and replay recording so long runs print
    concise progress updates without changing any evaluation or RNG behaviour."""

    def __init__(self, total, label="eval", unit="jobs", clock=None):
        self.total = max(int(total), 0)
        self.label = str(label)
        self.unit = str(unit)
        self._clock = clock or time.perf_counter
        self.start_time = self._clock()
        self.completed = 0

    def elapsed(self):
        return max(self._clock() - self.start_time, 0.0)

    def eta(self):
        if self.completed <= 0 or self.total <= 0:
            return None
        rem = max(self.total - self.completed, 0)
        if rem == 0:
            return 0.0
        return (self.elapsed() / self.completed) * rem

    def update(self, delta=1, detail=""):
        self.completed += int(delta)
        return self.format_line(detail=detail)

    def format_line(self, detail=""):
        pct = (100.0 * self.completed / self.total) if self.total else 100.0
        elapsed_s = format_duration(self.elapsed())
        eta_s = format_duration(self.eta())
        tail = f" | {detail}" if detail else ""
        return f"[{self.label}] {self.completed}/{self.total} {self.unit} ({pct:5.1f}%) | elapsed {elapsed_s} | ETA {eta_s}{tail}"
