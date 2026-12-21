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


class SuiteProgressReporter:
    """Suite-aware progress and ETA reporter for single-suite and multi-suite evaluations.

    Estimates remaining time strictly from the current suite's own completed episode durations.
    When unstarted suites remain (which may have very different episode lengths, e.g. stochastic vs
    deterministic), reports overall ETA as unknown while still providing an estimated ETA for the
    active suite once at least one episode in that suite has completed."""

    def __init__(self, suites, label="evaluate", unit="episodes", clock=None):
        self.suites = [(str(name), max(int(ep), 0)) for name, ep in suites]
        self.total = sum(ep for _, ep in self.suites)
        self.label = str(label)
        self.unit = str(unit)
        self._clock = clock or time.perf_counter
        self.start_time = self._clock()
        self.completed = 0
        self._suite_order = [name for name, _ in self.suites]
        self._suite_totals = {name: ep for name, ep in self.suites}
        self._suite_completed = {name: 0 for name, _ in self.suites}
        self._suite_started = {}
        self._suite_elapsed = {}
        self.current_suite = self._suite_order[0] if self._suite_order else None

    def elapsed(self):
        return max(self._clock() - self.start_time, 0.0)

    def start_suite(self, suite_name):
        self.current_suite = str(suite_name)
        if self.current_suite not in self._suite_started:
            self._suite_started[self.current_suite] = self._clock()
            self._suite_elapsed[self.current_suite] = 0.0

    def update_suite(self, suite_name, delta=1, detail=""):
        name = str(suite_name)
        if name not in self._suite_started:
            self.start_suite(name)
        self.current_suite = name
        now = self._clock()
        self._suite_elapsed[name] = max(now - self._suite_started[name], 0.0)
        self._suite_completed[name] = self._suite_completed.get(name, 0) + int(delta)
        self.completed += int(delta)
        return self.format_line(detail=detail)

    def update(self, delta=1, detail=""):
        if self.current_suite is not None:
            return self.update_suite(self.current_suite, delta=delta, detail=detail)
        self.completed += int(delta)
        return self.format_line(detail=detail)

    def eta_info(self):
        name = self.current_suite
        suite_total = self._suite_totals.get(name, 0) if name else 0
        suite_done = self._suite_completed.get(name, 0) if name else 0
        suite_rem = max(suite_total - suite_done, 0)
        remaining_suites = sum(
            1 for s in self._suite_order
            if s != name and self._suite_completed.get(s, 0) < self._suite_totals.get(s, 0)
        )
        if self.completed >= self.total and self.total > 0:
            return {
                "overall_eta": 0.0,
                "overall_status": "done",
                "suite_eta": 0.0,
                "suite_status": "done",
                "remaining_suites": 0,
                "current_suite": name,
                "suite_completed": suite_done,
                "suite_total": suite_total,
                "completed": self.completed,
                "total": self.total,
                "elapsed": self.elapsed(),
            }
        suite_eta = None
        suite_status = "unknown"
        if suite_rem == 0 and suite_total > 0:
            suite_eta = 0.0
            suite_status = "done"
        elif suite_done > 0 and name in self._suite_elapsed:
            rate = self._suite_elapsed[name] / suite_done
            suite_eta = rate * suite_rem
            suite_status = "estimated"
        if remaining_suites == 0:
            overall_eta = suite_eta
            overall_status = suite_status
        else:
            overall_eta = None
            overall_status = "unknown"
        return {
            "overall_eta": overall_eta,
            "overall_status": overall_status,
            "suite_eta": suite_eta,
            "suite_status": suite_status,
            "remaining_suites": remaining_suites,
            "current_suite": name,
            "suite_completed": suite_done,
            "suite_total": suite_total,
            "completed": self.completed,
            "total": self.total,
            "elapsed": self.elapsed(),
        }

    def format_eta(self, info=None):
        info = info or self.eta_info()
        if info["overall_status"] == "done":
            return "00:00"
        if info["overall_status"] == "estimated" and info["overall_eta"] is not None:
            return f"~{format_duration(info['overall_eta'])}"
        rem_s = info["remaining_suites"]
        if rem_s > 0:
            suite_part = f"suite ~{format_duration(info['suite_eta'])}; " if (info["suite_status"] == "estimated" and info["suite_eta"] is not None) else ""
            noun = "suite" if rem_s == 1 else "suites"
            return f"unknown ({suite_part}{rem_s} {noun} remaining)"
        return "unknown"

    def format_line(self, detail=""):
        info = self.eta_info()
        pct = (100.0 * self.completed / self.total) if self.total else 100.0
        elapsed_s = format_duration(info["elapsed"])
        eta_s = self.format_eta(info)
        suite_part = f" | suite={info['current_suite']} ({info['suite_completed']}/{info['suite_total']})" if info["current_suite"] else ""
        tail = f" | {detail}" if detail else ""
        return f"[{self.label}] {self.completed}/{self.total} {self.unit} ({pct:5.1f}%){suite_part} | elapsed {elapsed_s} | ETA {eta_s}{tail}"
