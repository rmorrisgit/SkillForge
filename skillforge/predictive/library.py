"""The PREDICTIVE library tier: predictive capabilities (skillforge.predictive.language) with their provenance, in a directory of their own.

Same on-disk layout as skills.library (library.json, skills/<id>/v1/{skill.py, record.json}, manifests/), so a hybrid run loads it through
the ordinary Library and HybridActionSpace. Separation from production, each independently enforced:
  origin        "human_reference" (hand-written, skillforge.predictive.reference), "llm_predictive" (a real Ollama run, screened by the
                predictive development evaluation) or "mock_predictive" (scripted demo replies). None is in skills.library.ORIGINS, so
                Library.register cannot create one, and Library.register refuses a predictive_dev report outright.
  record        tier "predictive", capability_kind "predictive", origin_class, simulation settings, evidence level "development".
  manifest      production = false (stored as nonproduction_<hash>.json); HybridActionSpace.from_manifest needs hybrid.allow_non_production.
Records are written once (a name is never registered twice)."""
import json
import os

from skillforge.skills.api import API_VERSION, N_PRIMITIVE
from skillforge.skills.library import LANGUAGE, SCHEMA, Library, RegistrationError, _write_atomic, make_manifest, normalize_source
from skillforge.skills.runtime import compile_skill, source_hash

ORIGINS = ("human_reference", "llm_predictive", "mock_predictive")
PROTOCOL_MODE = "predictive_dev"


class PredictiveLibrary(Library):
    def _write(self, source, name, description, origin, provenance, extra):
        if origin not in ORIGINS:
            raise RegistrationError(f"predictive origin must be one of {ORIGINS}")
        try:
            skill = compile_skill(source)
        except Exception as e:
            raise RegistrationError(f"source does not compile: {e}")
        if getattr(skill, "kind", "") != "predictive":
            raise RegistrationError("not a predictive capability (CAPABILITY_KIND = \"predictive\" missing)")
        index = self._index()
        if any(e["name"] == name for e in index["skills"]):
            raise RegistrationError(f"{name!r} is already in the predictive library (records are written once)")
        sid = f"pred_{index['next_id']:03d}"
        index["next_id"] += 1
        record = {"schema": SCHEMA, "skill_id": sid, "version": 1, "name": name, "description": description, "status": "experimental", "tier": "predictive",
                  "capability_kind": "predictive", "origin": origin, "origin_class": origin, "sha256": source_hash(source), "api_version": API_VERSION,
                  "language": LANGUAGE, "simulation": skill.settings, "provenance": provenance, **extra}
        d = self.skill_dir(sid, 1)
        _write_atomic(os.path.join(d, "skill.py"), normalize_source(source), overwrite=False)
        _write_atomic(os.path.join(d, "record.json"), json.dumps(record, indent=1, sort_keys=True), overwrite=False)
        index["skills"].append({"skill_id": sid, "name": name, "latest_version": 1, "origin": origin, "signature": extra.get("signature", "predictive")})
        _write_atomic(self.index_path, json.dumps(index, indent=1))
        return record

    def register_reference(self, name, description, source, provenance):
        """A hand-written (human-informed) reference capability. Never presented as a discovery."""
        prov = dict(provenance or {}, human_written=True, note="human-informed reference capability; not discovered by an LLM")
        return self._write(source, name, description, "human_reference", prov, {"acceptance": {"mode": "human_reference", "evidence_level": "none"}})

    def register(self, source, name, description, objective, applicability, evaluation, provenance, origin, skill_id=None):
        """Called by the discovery workflow for a candidate the predictive development evaluation accepted into this tier."""
        if skill_id is not None:
            raise RegistrationError("predictive records are written once; new versions are new records")
        if not isinstance(evaluation, dict) or evaluation.get("accepted") is not True or evaluation.get("failed_requirements"):
            raise RegistrationError("evaluation report is missing or not accepted")
        if (evaluation.get("protocol") or {}).get("mode") != PROTOCOL_MODE:
            raise RegistrationError(f"the predictive library takes reports of the {PROTOCOL_MODE} evaluation only")
        if evaluation.get("source_sha256") != source_hash(source):
            raise RegistrationError("evaluation report is for a different implementation (hash mismatch)")
        if origin == "llm":
            if (provenance or {}).get("provider") != "ollama":
                raise RegistrationError("origin 'llm' needs provenance.provider == 'ollama'")
            pred_origin = "llm_predictive"
        elif origin == "mock":
            pred_origin = "mock_predictive"
        else:
            raise RegistrationError("discovered predictive capabilities come from the workflow (origin llm or mock)")
        from skillforge.skills.library import objective_signature
        return self._write(source, name, description, pred_origin, provenance,
                           {"objective": objective, "applicability": applicability, "evaluation": evaluation, "signature": objective_signature(objective),
                            "acceptance": {"mode": PROTOCOL_MODE, "protocol_hash": evaluation["protocol"].get("protocol_hash"), "evidence_level": "development",
                                           "evaluator_version": evaluation.get("evaluator_version"), "profile": None}})

    def snapshot(self, enabled=None, allow_non_llm=True):
        entries = {e["skill_id"]: e for e in self.skills()}
        ids = sorted(entries if enabled is None else enabled)
        rows = []
        for i, sid in enumerate(ids):
            if sid not in entries:
                raise KeyError(f"unknown skill {sid!r}")
            record, _ = self.get(sid)
            rows.append({"action_index": N_PRIMITIVE + i, "skill_id": sid, "version": record["version"], "sha256": record["sha256"], "name": record["name"],
                         "origin": record["origin"], "acceptance_mode": (record.get("acceptance") or {}).get("mode"), "profile": "predictive"})
        manifest = make_manifest(rows)
        assert manifest["production"] is False
        path = os.path.join(self.root, "manifests", f"nonproduction_{manifest['manifest_hash']}.json")
        if not os.path.exists(path):
            _write_atomic(path, json.dumps(manifest, indent=1, sort_keys=True), overwrite=False)
        return manifest, path


def build_reference_library(root, names=None):
    """A predictive library holding the human-reference capabilities (all three by default) and its manifest. Returns (library, manifest, path)."""
    from skillforge.predictive import reference
    lib = PredictiveLibrary(root)
    have = {e["name"] for e in lib.skills()}
    for name in names or list(reference.SOURCES):
        if name not in have:
            lib.register_reference(name, reference.DESCRIPTIONS[name], reference.composed(name),
                                   {"source_module": "skillforge/predictive/reference.py", "research": "docs/ADVANCED_GAMEPLAY_RESEARCH.md section 7"})
    wanted = [e["skill_id"] for e in lib.skills() if e["name"] in set(names or reference.SOURCES)]
    manifest, path = lib.snapshot(wanted)
    return lib, manifest, path
