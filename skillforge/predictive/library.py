"""The PREDICTIVE library tier: predictive capabilities (skillforge.predictive.language) with their provenance, in a directory of their own.

Same on-disk layout as skills.library (library.json, skills/<id>/v<N>/{skill.py, record.json}, manifests/), so a hybrid run loads it through
the ordinary Library and HybridActionSpace. Separation from production, each independently enforced:
  origin        "human_reference" (hand-written, skillforge.predictive.reference, and hand-written refinements of it), "llm_predictive" (a real
                Ollama run, accepted by a predictive evaluation) or "mock_predictive" (scripted demo replies). None is in skills.library.ORIGINS, so
                Library.register cannot create one, and Library.register refuses a predictive report outright.
  record        tier "predictive", capability_kind "predictive", origin_class, simulation settings, the evidence level of its report:
                "development" (predictive_dev: the original and strategic protocols, controller-relative) or the PPO-relative single-step protocol's
                own level (predictive_ppo_relative: "confirmatory" when its confirmatory pools were fresh).
  manifest      production = false (stored as nonproduction_<hash>.json); HybridActionSpace.from_manifest needs hybrid.allow_non_production.
Every version is written once. A new capability gets a new id (a name is never registered twice as a new capability); an explicit refinement
(skill_id given) is that capability's next version, with a lineage block naming its parent, accepted under the same protocol mode as the parent."""
import json

from skillforge.skills.api import API_VERSION
from skillforge.skills.library import (LANGUAGE, SCHEMA, Library, RegistrationError, _write_atomic, capability_ref, make_manifest,
                                       objective_signature, portable_provenance)
from skillforge.skills.runtime import compile_skill, source_hash

ORIGINS = ("human_reference", "llm_predictive", "mock_predictive")
PROTOCOL_MODE = "predictive_dev"                       # the original and strategic predictive protocols (development pools, controller-relative)
PPO_PROTOCOL_MODE = "predictive_ppo_relative"          # the single-step PPO-relative predictive protocol (skillforge.predictive.evaluator)
PROTOCOL_MODES = (PROTOCOL_MODE, PPO_PROTOCOL_MODE)


class PredictiveLibrary(Library):
    def _write(self, source, name, description, origin, provenance, extra, skill_id=None, parent_version=None, derivation=None, lineage=None):
        if origin not in ORIGINS:
            raise RegistrationError(f"predictive origin must be one of {ORIGINS}")
        try:
            skill = compile_skill(source)
        except Exception as e:
            raise RegistrationError(f"source does not compile: {e}")
        if getattr(skill, "kind", "") != "predictive":
            raise RegistrationError("not a predictive capability (CAPABILITY_KIND = \"predictive\" missing)")
        digest = source_hash(source)
        with self.lock():
            lid = self.library_id(create=True)
            index = self._index()
            if not skill_id and any(e["name"] == name for e in index["skills"]):
                raise RegistrationError(f"{name!r} is already in the predictive library (a refinement is a new version: pass its skill_id)")
            if skill_id:
                parent_origin = next((e.get("origin") for e in index["skills"] if e["skill_id"] == skill_id), None)
                if parent_origin == "human_reference" and origin != "human_reference":
                    raise RegistrationError("a version of a human reference is hand-written too (register_reference with skill_id)")
            mode = (extra.get("acceptance") or {}).get("mode")
            entry, version, lin = self._version_plan(index, skill_id, name, extra.get("objective"), origin, digest, mode, parent_version, derivation, prefix="pred")
            if not skill_id:
                entry["signature"] = extra.get("signature", "predictive")
            lin.update(lineage or {})
            sid = entry["skill_id"]
            record = {"schema": SCHEMA, "skill_id": sid, "version": version, "name": name, "description": description, "status": "experimental", "tier": "predictive",
                      "capability_kind": "predictive", "origin": origin, "origin_class": origin, "sha256": digest, "api_version": API_VERSION,
                      "language": LANGUAGE, "simulation": skill.settings, "provenance": portable_provenance(provenance), **extra,
                      "identity": {"library_id": lid, "ref": capability_ref(lid, sid, version)}, "lineage": lin}
            self._commit(entry, version, record, source)
            _write_atomic(self.index_path, json.dumps(index, indent=1))
        return record

    def register_reference(self, name, description, source, provenance, skill_id=None, parent_version=None, derivation=None, lineage=None):
        """A hand-written (human-informed) reference capability, or (skill_id given) a hand-written refinement of one. Never presented as a discovery."""
        prov = dict(provenance or {}, human_written=True, note="human-informed reference capability; not discovered by an LLM")
        return self._write(source, name, description, "human_reference", prov, {"acceptance": {"mode": "human_reference", "evidence_level": "none"}},
                           skill_id=skill_id, parent_version=parent_version, derivation=derivation, lineage=lineage)

    def register(self, source, name, description, objective, applicability, evaluation, provenance, origin, skill_id=None, parent_version=None,
                 derivation=None, lineage=None):
        """Called by the discovery workflow (or `library refine`) for a candidate a predictive evaluation accepted into this tier. skill_id: register
        it as the next version of that capability."""
        if not isinstance(evaluation, dict) or evaluation.get("accepted") is not True or evaluation.get("failed_requirements"):
            raise RegistrationError("evaluation report is missing or not accepted")
        protocol = evaluation.get("protocol") or {}
        if protocol.get("mode") not in PROTOCOL_MODES:
            raise RegistrationError(f"the predictive library takes reports of the {' or '.join(PROTOCOL_MODES)} evaluations only")
        if evaluation.get("source_sha256") != source_hash(source):
            raise RegistrationError("evaluation report is for a different implementation (hash mismatch)")
        if origin == "llm":
            if (provenance or {}).get("provider") != "ollama":
                raise RegistrationError("origin 'llm' needs provenance.provider == 'ollama'")
            pred_origin = "llm_predictive"
        elif origin == "mock":
            pred_origin = "mock_predictive"
        elif origin == "human_refined":
            pred_origin = "human_reference"                   # hand-written (for example a person's refinement of an LLM capability), with its own accepted report
            provenance = dict(provenance or {}, human_written=True)
        else:
            raise RegistrationError("predictive capabilities come from the workflow (origin llm or mock), a hand-written refinement with an accepted "
                                    "report (origin human_refined), or register_reference")
        evidence = "development" if protocol["mode"] == PROTOCOL_MODE else protocol.get("evidence_level") or "development"
        return self._write(source, name, description, pred_origin, provenance,
                           {"objective": objective, "applicability": applicability, "evaluation": evaluation, "signature": objective_signature(objective),
                            "acceptance": {"mode": protocol["mode"], "protocol_hash": protocol.get("protocol_hash"), "evidence_level": evidence,
                                           "evaluator_version": evaluation.get("evaluator_version"), "profile": None}},
                           skill_id=skill_id, parent_version=parent_version, derivation=derivation, lineage=lineage)

    def snapshot(self, enabled=None, allow_non_llm=True):
        """Like Library.snapshot (ids, 'id@vN' or (id, N); pinned historical versions allowed); always non-production. Returns (manifest, path)."""
        rows = []
        for i, (sid, v) in enumerate(self.selection(enabled)):
            ok, why = self.usable(sid, v)
            if not ok:
                raise RegistrationError(why)
            record, _ = self.get(sid, v)
            rows.append(self._row(i, sid, v, record, "predictive"))
        manifest = make_manifest(rows, library_id=self.library_id(create=True))
        assert manifest["production"] is False
        path = self._write_manifest(manifest, force_nonproduction=True)
        return manifest, path


def build_reference_library(root, names=None):
    """A predictive library holding the human-reference capabilities (all three by default) and its manifest. Returns (library, manifest, path)."""
    from skillforge.predictive import reference
    lib = PredictiveLibrary(root)
    have = {e["name"] for e in lib.skills()}
    for name in names or list(reference.SOURCES):
        if name not in have:
            lib.register_reference(name, reference.DESCRIPTIONS[name], reference.composed(name),
                                   {"source_module": "skillforge/predictive/reference.py", "research": "docs/research/ADVANCED_GAMEPLAY_RESEARCH.md section 7"})
    wanted = [e["skill_id"] for e in lib.skills() if e["name"] in set(names or reference.SOURCES)]
    manifest, path = lib.snapshot(wanted)
    return lib, manifest, path
