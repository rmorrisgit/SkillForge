"""The EXPERIMENTAL library (capability_v1 tier). A separate directory, index file and manifest tier so that nothing here can be mistaken for, or loaded as, a production skill.

Separation, each independently enforced:
  index file     experimental_library.json (a production `Library` pointed at this directory sees no skills: it reads library.json)
  origin         every record and manifest row says "llm_experimental"; it is not in library.ORIGINS, so `Library.register` cannot create one, and an untiered manifest refuses it
  registration   `register` (strict acceptance) raises here; `register_experimental` needs a QUALIFIED capability_v1 record for exactly this source and the frozen spec hash
  manifest       body["tier"] = "experimental", production = false, stored as experimental_<hash>.json
  loading        HybridActionSpace.from_manifest needs allow_experimental AND allow_non_production; training metadata records both
The strict Library.register and its thresholds are not touched."""
import json
import os

from skillforge.discovery import capability
from skillforge.skills.api import API_VERSION, N_PRIMITIVE
from skillforge.skills.library import (EXPERIMENTAL_ORIGIN, LANGUAGE, SCHEMA, Library, RegistrationError, _write_atomic, make_manifest, normalize_source, verify_manifest)
from skillforge.skills.runtime import compile_skill, source_hash


class ExperimentalLibrary(Library):
    def __init__(self, root):
        super().__init__(root)
        self.index_path = os.path.join(self.root, "experimental_library.json")

    def register(self, *args, **kwargs):
        raise RegistrationError("the experimental library has no strict registration: use register_experimental with a qualified capability_v1 record")

    def register_experimental(self, source, name, description, objective, qualification, provenance):
        from skillforge.discovery import capability_v2
        from skillforge.discovery import reward_aligned
        # reward-aligned-v1 (additive): a TRAINING-READY record (reliable, legal, deterministic, bounded execution on the development pool) qualifies a
        # capability for exploratory hybrid training only; it is not development screening and not acceptance (docs/CAPABILITY_EVIDENCE.md)
        known = {capability.NAME: capability.spec_hash(), capability_v2.NAME: capability_v2.spec_hash(), reward_aligned.VERSION: reward_aligned.spec_hash()}
        if known.get(qualification.get("spec")) != qualification.get("spec_hash") or qualification.get("spec_hash") is None:
            raise RegistrationError("qualification is not for a frozen capability specification (capability_v1, capability_v2 or reward-aligned-v1)")
        if qualification.get("qualified") is not True or qualification.get("failures"):
            raise RegistrationError("capability_v1 qualification record is missing or not qualified")
        if (provenance or {}).get("provider") != "ollama":
            raise RegistrationError("experimental skills are LLM discoveries: provenance.provider must be 'ollama' (hand-written controls go to the diagnostic library)")
        try:
            skill = compile_skill(source)
        except Exception as e:
            raise RegistrationError(f"source does not compile: {e}")
        digest = source_hash(source)
        if qualification.get("source_sha256") != digest:
            raise RegistrationError("qualification record is for a different implementation (hash mismatch)")
        index = self._index()
        if any(e["name"] == name for e in index["skills"]):
            raise RegistrationError(f"{name!r} is already in the experimental library (skills are written once)")
        sid = f"exp_{index['next_id']:03d}"
        index["next_id"] += 1
        record = {"schema": SCHEMA, "skill_id": sid, "version": 1, "name": name, "description": description, "status": "experimental", "tier": "experimental",
                  "capability_kind": skill.kind, "origin": EXPERIMENTAL_ORIGIN, "objective": objective, "sha256": digest, "api_version": API_VERSION, "language": LANGUAGE,
                  "qualification": qualification, "provenance": provenance,
                  "acceptance": {"mode": qualification["spec"], "protocol_hash": qualification["spec_hash"],
                                 "evidence_level": qualification.get("evidence_level") or "development_pools", "profile": None}}
        d = self.skill_dir(sid, 1)
        _write_atomic(os.path.join(d, "skill.py"), normalize_source(source), overwrite=False)
        _write_atomic(os.path.join(d, "record.json"), json.dumps(record, indent=1, sort_keys=True), overwrite=False)
        index["skills"].append({"skill_id": sid, "name": name, "latest_version": 1, "origin": EXPERIMENTAL_ORIGIN, "signature": "experimental"})
        _write_atomic(self.index_path, json.dumps(index, indent=1))
        return record

    def snapshot(self, enabled=None, allow_non_llm=False):
        entries = {e["skill_id"]: e for e in self.skills()}
        ids = sorted(entries if enabled is None else enabled)
        rows = []
        for i, sid in enumerate(ids):
            if sid not in entries:
                raise KeyError(f"unknown skill {sid!r}")
            record, _ = self.get(sid)
            if record.get("origin") != EXPERIMENTAL_ORIGIN or record.get("tier") != "experimental":
                raise RegistrationError(f"{sid} is not an experimental record")
            rows.append({"action_index": N_PRIMITIVE + i, "skill_id": sid, "version": record["version"], "sha256": record["sha256"], "name": record["name"],
                         "origin": EXPERIMENTAL_ORIGIN, "acceptance_mode": (record.get("acceptance") or {}).get("mode"), "profile": None})
        manifest = make_manifest(rows, tier="experimental")
        assert manifest["production"] is False and manifest["tier"] == "experimental"
        path = os.path.join(self.root, "manifests", f"experimental_{manifest['manifest_hash']}.json")
        if not os.path.exists(path):
            _write_atomic(path, json.dumps(manifest, indent=1, sort_keys=True), overwrite=False)
        return manifest

    def load_sources(self, manifest):
        if manifest.get("tier") != "experimental":
            raise RegistrationError("the experimental library only loads experimental manifests")
        verify_manifest(manifest)
        return super().load_sources(manifest)
