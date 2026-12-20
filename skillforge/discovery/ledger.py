"""Persistent record of which candidate used or was allocated which confirmatory (or replication) seed, across processes.

A confirmatory pool is only independent evidence for the FIRST candidate that is judged on it: after that, anyone choosing among candidates
(or a later candidate shaped by what passed) has looked at it. The static `evaluation.inspected_seeds` list covers seeds that were used before
this file existed; the ledger covers every allocation and use from now on. A use is {seed, candidate sha256, protocol name, protocol hash, stage, time}.

The ledger never blocks an evaluation. It makes the reuse visible: the report says how many OTHER candidates used the seed before, and a seed
with prior users makes the evidence level "exploratory", which the library refuses to register (library.py)."""
import contextlib
import json
import os
import time

from skillforge.discovery.config import ROOT


class LedgerError(ValueError):
    """Raised when an existing seed ledger file is corrupted or unreadable."""


@contextlib.contextmanager
def _file_lock(lock_path, timeout_s=10.0):
    """Lightweight cross-process advisory file lock using stdlib (`msvcrt` on Windows, `fcntl` on POSIX)."""
    os.makedirs(os.path.dirname(os.path.abspath(lock_path)), exist_ok=True)
    fh = open(lock_path, "a+b")
    try:
        fh.seek(0)
        if os.name == "nt":
            import msvcrt
            deadline = time.monotonic() + timeout_s
            while True:
                try:
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise LedgerError(f"timed out acquiring seed ledger lock {lock_path}")
                    time.sleep(0.02)
        else:
            import fcntl
            deadline = time.monotonic() + timeout_s
            while True:
                try:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise LedgerError(f"timed out acquiring seed ledger lock {lock_path}")
                    time.sleep(0.02)
        try:
            yield
        finally:
            if os.name == "nt":
                import msvcrt
                try:
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                except OSError:
                    pass
            else:
                import fcntl
                try:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass
    finally:
        fh.close()


class SeedLedger:
    def __init__(self, path):
        self.path = None if not path else (path if os.path.isabs(path) else os.path.join(ROOT, path))

    @contextlib.contextmanager
    def _locked(self):
        if not self.path:
            yield
            return
        with _file_lock(f"{self.path}.lock"):
            yield

    def _read(self):
        if not self.path or not os.path.exists(self.path):
            return {"schema": 1, "allocations": [], "uses": []}
        try:
            with open(self.path, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError) as exc:
            raise LedgerError(f"seed ledger at {self.path} could not be read: {exc}") from exc
        if not isinstance(data, dict) or not isinstance(data.get("uses"), list):
            raise LedgerError(f"seed ledger at {self.path} has invalid structure (expected dict with 'uses' list)")
        if "allocations" not in data or not isinstance(data.get("allocations"), list):
            data["allocations"] = []
        data.setdefault("schema", 1)
        return data

    def _write(self, data):
        if not self.path:
            return
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        tmp = f"{self.path}.tmp.{os.getpid()}.{time.time_ns()}"
        try:
            with open(tmp, "w", encoding="utf-8", newline="\n") as f:
                json.dump(data, f, indent=1, sort_keys=True)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.path)
        finally:
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass

    def ensure_initialized(self):
        """Ensure an empty schema-1 ledger exists on disk without fabricating any historical uses."""
        if not self.path:
            return
        with self._locked():
            if not os.path.exists(self.path):
                self._write({"schema": 1, "allocations": [], "uses": []})

    def uses(self, seed):
        return [u for u in self._read()["uses"] if int(u["seed"]) == int(seed)]

    def allocations(self, seed=None):
        rows = self._read()["allocations"]
        if seed is None:
            return list(rows)
        return [a for a in rows if int(a["seed"]) == int(seed)]

    def used_seeds(self):
        """Sorted list of all seeds that have been allocated or used in this ledger."""
        data = self._read()
        seeds = {int(u["seed"]) for u in data["uses"]} | {int(a["seed"]) for a in data["allocations"]}
        return sorted(seeds)

    def others(self, seed, sha256=None, *, run_id=None):
        """Distinct OTHER candidates/owners (by source hash or allocation owner) that already used or allocated `seed`."""
        data = self._read()
        s = int(seed)
        other_ids = set()
        for u in data["uses"]:
            if int(u["seed"]) == s and (sha256 is None or u.get("sha256") != sha256):
                other_ids.add(str(u.get("sha256")))
        for a in data["allocations"]:
            if int(a["seed"]) != s:
                continue
            owner = a.get("owner")
            if sha256 is not None and owner == sha256:
                continue
            if run_id is not None and a.get("run_id") == run_id:
                continue
            other_ids.add(str(owner))
        return sorted(other_ids)

    def is_fresh(self, seed, sha256=None, *, inspected_seeds=(), run_id=None):
        """True iff `seed` is neither in `inspected_seeds` nor previously allocated/used by another candidate."""
        s = int(seed)
        if s in {int(x) for x in (inspected_seeds or ())}:
            return False
        return not self.others(s, sha256=sha256, run_id=run_id)

    def allocate(self, seeds, *, owner, protocol, protocol_hash, stage="confirmatory", run_id=None):
        """Persist confirmatory seed allocations atomically across processes/restarts.
        Returns {str(seed): list_of_prior_other_users_or_owners}."""
        if not self.path:
            return {str(int(s)): [] for s in seeds}
        with self._locked():
            prior = {str(int(s)): self.others(s, sha256=owner, run_id=run_id) for s in seeds}
            data = self._read()
            changed = False
            now = time.strftime("%Y-%m-%dT%H:%M:%S")
            for s in seeds:
                si = int(s)
                if any(
                    int(a["seed"]) == si
                    and a.get("owner") == owner
                    and a.get("stage") == stage
                    and a.get("protocol_hash") == protocol_hash
                    for a in data["allocations"]
                ):
                    continue
                entry = {
                    "seed": si,
                    "owner": owner,
                    "protocol": protocol,
                    "protocol_hash": protocol_hash,
                    "stage": stage,
                    "time": now,
                }
                if run_id is not None:
                    entry["run_id"] = run_id
                data["allocations"].append(entry)
                changed = True
            if changed:
                self._write(data)
            return prior

    def record(self, seed, sha256, protocol, protocol_hash, stage):
        """Append one use (idempotent for the same candidate, seed and stage). Written atomically under lock."""
        if not self.path:
            return
        with self._locked():
            data = self._read()
            si = int(seed)
            if any(int(u["seed"]) == si and u["sha256"] == sha256 and u["stage"] == stage and u["protocol_hash"] == protocol_hash for u in data["uses"]):
                return
            data["uses"].append({"seed": si, "sha256": sha256, "protocol": protocol, "protocol_hash": protocol_hash, "stage": stage,
                                 "time": time.strftime("%Y-%m-%dT%H:%M:%S")})
            self._write(data)
