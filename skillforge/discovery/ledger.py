"""Persistent record of which candidate used which confirmatory (or replication) seed, across processes.

A confirmatory pool is only independent evidence for the FIRST candidate that is judged on it: after that, anyone choosing among candidates
(or a later candidate shaped by what passed) has looked at it. The static `evaluation.inspected_seeds` list covers seeds that were used before
this file existed; the ledger covers every use from now on. A use is {seed, candidate sha256, protocol name, protocol hash, stage, time}.

The ledger never blocks an evaluation. It makes the reuse visible: the report says how many OTHER candidates used the seed before, and a seed
with prior users makes the evidence level "exploratory", which the library refuses to register (library.py)."""
import json
import os
import time

from skillforge.discovery.config import ROOT


class SeedLedger:
    def __init__(self, path):
        self.path = None if not path else (path if os.path.isabs(path) else os.path.join(ROOT, path))

    def _read(self):
        if not self.path or not os.path.exists(self.path):
            return {"schema": 1, "uses": []}
        with open(self.path, encoding="utf-8") as f:
            return json.load(f)

    def uses(self, seed):
        return [u for u in self._read()["uses"] if u["seed"] == int(seed)]

    def others(self, seed, sha256):
        """Distinct OTHER candidates (by source hash) that already used `seed`."""
        return sorted({u["sha256"] for u in self.uses(seed) if u["sha256"] != sha256})

    def record(self, seed, sha256, protocol, protocol_hash, stage):
        """Append one use (idempotent for the same candidate, seed and stage). Written atomically."""
        if not self.path:
            return
        data = self._read()
        if any(u["seed"] == int(seed) and u["sha256"] == sha256 and u["stage"] == stage and u["protocol_hash"] == protocol_hash for u in data["uses"]):
            return
        data["uses"].append({"seed": int(seed), "sha256": sha256, "protocol": protocol, "protocol_hash": protocol_hash, "stage": stage,
                             "time": time.strftime("%Y-%m-%dT%H:%M:%S")})
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        tmp = f"{self.path}.tmp{os.getpid()}"
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            json.dump(data, f, indent=1, sort_keys=True)
        os.replace(tmp, self.path)
