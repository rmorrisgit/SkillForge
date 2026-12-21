"""Lightweight stdlib-only reader for discovery LLM call logs (`llm_calls.json` and incremental `llm_calls.jsonl`).

Shared by both `skillforge.discovery.llm` and read-only Lab catalogues (`lab/skills.py`, `lab/console.py`,
`lab/discovery.py`) so read-only views never need to import `skillforge.discovery` or the training stack."""
import json
import os


def load_calls(run_dir):
    """Load LLM calls for a discovery run directory, recovering from incremental `llm_calls.jsonl` when
    `llm_calls.json` is absent or behind (e.g. after unexpected termination). Ignores any trailing partial JSONL line."""
    json_path = os.path.join(run_dir, "llm_calls.json")
    jsonl_path = os.path.join(run_dir, "llm_calls.jsonl")
    from_json = None
    if os.path.isfile(json_path):
        try:
            with open(json_path, encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict) and isinstance(data.get("calls"), list):
                from_json = data["calls"]
            elif isinstance(data, list):
                from_json = data
        except (OSError, ValueError):
            from_json = None

    from_jsonl = None
    if os.path.isfile(jsonl_path):
        by_idx = {}
        order = []
        try:
            with open(jsonl_path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except ValueError:
                        continue                            # tolerate trailing partial line on abrupt crash
                    if not isinstance(rec, dict):
                        continue
                    idx = rec.get("call_index")
                    if rec.get("_patch"):
                        if isinstance(idx, int) and idx in by_idx and isinstance(rec.get("parse"), dict):
                            by_idx[idx].setdefault("parse", {}).update(rec["parse"])
                        continue
                    if not isinstance(idx, int):
                        idx = len(order)
                        rec["call_index"] = idx
                    if idx not in by_idx:
                        order.append(idx)
                    by_idx[idx] = rec
            from_jsonl = [by_idx[i] for i in order]
        except OSError:
            from_jsonl = None

    if from_jsonl is not None and (from_json is None or len(from_jsonl) >= len(from_json)):
        return from_jsonl
    return from_json if from_json is not None else []
