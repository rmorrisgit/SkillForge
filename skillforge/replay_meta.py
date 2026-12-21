"""Versioned metadata sidecars for SkillForge replay recordings (schema skillforge-replay-meta/1).

A replay file (skillforge-replay/1) holds both ~20 KB of provenance/outcome metadata and up to tens of
megabytes of per-step actions and telemetry. Writing a verified metadata sidecar beside each recording
lets the catalogue read metadata without JSON-decoding multi-megabyte recordings, while never modifying
the original replay file and never trusting stale or mismatched sidecars.

Layout:
    <replay_dir>/_meta/<replay_file>.meta.json

Keeping sidecars in `_meta/` avoids polluting directory scans that look for `*.json` replays in
`<replay_dir>` (such as `runs/<run>/replays/`, `reference_runs/<run>/replays/`, and `pacman_gym/web/replays/`).

Verification rule:
    A sidecar is accepted ONLY when its schema matches, its `replay_file` matches the basename, its
    `replay_size` matches `os.path.getsize(replay_path)`, and its `replay_sha256` matches a fresh
    byte-level SHA-256 of the replay file on disk. Any missing, corrupt, stale, or mismatched sidecar
    returns None so callers fall back cleanly to full replay JSON parsing.
"""
import json
import os
import threading
import time

from skillforge import config as config_mod
from skillforge import experiment_meta

SCHEMA = "skillforge-replay-meta/1"
FORMAT_REPLAY = "skillforge-replay/1"
META_DIR = "_meta"


def meta_path(replay_path):
    """Sidecar metadata path for a replay recording."""
    ap = os.path.abspath(replay_path)
    return os.path.join(os.path.dirname(ap), META_DIR, os.path.basename(ap) + ".meta.json")


def extract_metadata(replay_dict):
    """Extract lightweight catalogue metadata from a parsed skillforge-replay/1 dict."""
    if not isinstance(replay_dict, dict) or replay_dict.get("format") != FORMAT_REPLAY or not isinstance(replay_dict.get("actions"), list):
        raise ValueError("not a skillforge-replay/1 file")
    exp = replay_dict.get("experiment") if isinstance(replay_dict.get("experiment"), dict) else None
    errors, warnings = experiment_meta.validate_experiment(replay_dict) if exp is not None else ([], [])
    return {
        "title": replay_dict.get("title"),
        "engine": replay_dict.get("engine"),
        "source": replay_dict.get("source"),
        "noop_start": replay_dict.get("noop_start"),
        "n_actions": len(replay_dict["actions"]),
        "outcome": replay_dict.get("outcome"),
        "experiment": exp,
        "experiment_problems": errors,
        "experiment_warnings": warnings,
    }


def write_sidecar(replay_path, replay_dict=None):
    """Atomically write a verified skillforge-replay-meta/1 sidecar for `replay_path`.
    If `replay_dict` is already parsed in memory, pass it to avoid re-reading the full replay."""
    if replay_dict is None:
        with open(replay_path, encoding="utf-8") as f:
            replay_dict = json.load(f)
    metadata = extract_metadata(replay_dict)
    size = os.path.getsize(replay_path)
    sha256 = config_mod.file_sha256(replay_path)
    doc = {
        "schema": SCHEMA,
        "replay_file": os.path.basename(replay_path),
        "replay_size": size,
        "replay_sha256": sha256,
        "metadata": metadata,
    }
    dst = meta_path(replay_path)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = f"{dst}.tmp.{os.getpid()}.{threading.get_ident()}.{time.time_ns()}"
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            json.dump(doc, f, separators=(",", ":"))
        os.replace(tmp, dst)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
    return dst


def read_verified_sidecar(replay_path):
    """Return verified metadata from the sidecar of `replay_path`, or None if missing, stale, or mismatched."""
    dst = meta_path(replay_path)
    try:
        if not os.path.isfile(dst):
            return None
        with open(dst, encoding="utf-8") as f:
            doc = json.load(f)
        if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
            return None
        if doc.get("replay_file") != os.path.basename(replay_path):
            return None
        expected_size = doc.get("replay_size")
        expected_sha = doc.get("replay_sha256")
        if not isinstance(expected_size, int) or isinstance(expected_size, bool) or not isinstance(expected_sha, str) or len(expected_sha) != 64:
            return None
        if os.path.getsize(replay_path) != expected_size:
            return None
        if config_mod.file_sha256(replay_path) != expected_sha:
            return None
        meta = doc.get("metadata")
        if not isinstance(meta, dict) or not isinstance(meta.get("n_actions"), int):
            return None
        return meta
    except (OSError, ValueError, TypeError, KeyError, UnicodeDecodeError):
        return None
