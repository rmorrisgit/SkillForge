"""A library of DIAGNOSTIC skills for positive-control experiments of the hybrid pipeline.

These skills are hand-written controls. They never passed an acceptance protocol and are not discoveries, so they must not enter a production library (Library.register
refuses anything without an accepted report, and that is not changed). This module writes a SEPARATE library directory in the same layout, where every record says
`origin: "diagnostic"` and `status: "diagnostic"`, and a manifest that is automatically `production: false` (stored as nonproduction_<hash>.json). A hybrid run can load it
only with hybrid.allow_non_production = true, and every training result then carries that flag in its metadata."""
import json
import os

from skillforge.skills.library import LANGUAGE, Library, SCHEMA, _write_atomic, make_manifest, normalize_source, source_hash
from skillforge.skills.api import API_VERSION, N_PRIMITIVE
from skillforge.skills.runtime import compile_skill


def build_diagnostic_library(root, entries, note="hand-written diagnostic control; not discovered by an LLM and not accepted by any protocol"):
    """entries: [(name, description, source)]. Returns (Library, manifest). Refuses to write into a directory that already holds a library."""
    root = os.path.abspath(root)
    if os.path.exists(os.path.join(root, "library.json")):
        raise FileExistsError(f"{root} already holds a library; diagnostic libraries are written once")
    index = {"schema": SCHEMA, "next_id": 1, "skills": []}
    rows = []
    for i, (name, description, source) in enumerate(entries):
        compile_skill(source)
        sid = f"diag_{i + 1:03d}"
        record = {"schema": SCHEMA, "skill_id": sid, "version": 1, "name": name, "description": description, "status": "diagnostic", "origin": "diagnostic", "sha256": source_hash(source),
                  "api_version": API_VERSION, "language": LANGUAGE, "provenance": {"diagnostic": True, "note": note}}
        d = os.path.join(root, "skills", sid, "v1")
        _write_atomic(os.path.join(d, "skill.py"), normalize_source(source), overwrite=False)
        _write_atomic(os.path.join(d, "record.json"), json.dumps(record, indent=1, sort_keys=True), overwrite=False)
        index["skills"].append({"skill_id": sid, "name": name, "latest_version": 1, "origin": "diagnostic", "signature": "diagnostic"})
        rows.append({"action_index": N_PRIMITIVE + i, "skill_id": sid, "version": 1, "sha256": source_hash(normalize_source(source)), "name": name, "origin": "diagnostic",
                     "acceptance_mode": None, "profile": "diagnostic"})
    _write_atomic(os.path.join(root, "library.json"), json.dumps(index, indent=1))
    manifest = make_manifest(rows)
    assert manifest["production"] is False
    _write_atomic(os.path.join(root, "manifests", f"nonproduction_{manifest['manifest_hash']}.json"), json.dumps(manifest, indent=1, sort_keys=True), overwrite=False)
    return Library(root), manifest
