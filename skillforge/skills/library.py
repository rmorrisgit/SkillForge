"""Versioned skill library: human-readable files, no database.

    <root>/library.json                      index: schema, next id, one entry per skill in acceptance order
    <root>/skills/<skill_id>/v<N>/skill.py   the accepted implementation (normalized text, hash = sha256 of it)
    <root>/skills/<skill_id>/v<N>/record.json  objective, validation and evaluation results, provenance, revisions
    <root>/attempts.jsonl                    one line per discovery attempt (accepted AND rejected), for the curriculum
    <root>/manifests/<manifest_hash>.json    frozen snapshots: which skill versions a PPO run enabled, in action order

Only accepted skills live under skills/. Candidates and rejected candidates stay in the discovery run directory
(skillforge.discovery.workflow) and appear here only as attempt records. Skill status is therefore:
    candidate  a discovery run directory, not in the library
    rejected   an attempt record (attempts.jsonl) with outcome "rejected"
    accepted   skills/<id>/v<N> (register() re-checks the acceptance evidence before writing)
    enabled    listed in a manifest (snapshot()); a training run loads a manifest and never the live library

origin says where the implementation came from: "llm" (written by the programmer agent of a real run), "mock"
(scripted response of the mock provider) or "fixture" (handwritten test skill). Only "llm" skills can be enabled in a
manifest unless allow_non_llm=True, and such a manifest is marked "production": false (and stored as nonproduction_<hash>.json)
so mocked or handwritten skills are never mistaken for discoveries; HybridActionSpace.from_manifest refuses it by default.
A registration is crash-safe: the version directory is written under a temporary name and renamed into place, the index is
updated last, and directories left behind by an interrupted registration (never referenced by the index) are discarded by
the next registration of that skill."""
import hashlib
import json
import os
import re
import shutil

from skillforge.skills.api import ACTION_NAMES, API_VERSION, N_PRIMITIVE
from skillforge.skills.runtime import compile_skill, source_hash, normalize_source

SCHEMA = 1
ORIGINS = ("llm", "mock", "fixture")
LANGUAGE = "skillforge-restricted-python-1"


# What a skill can see that the PPO observation (features_v2) does not. Recorded in every manifest so a hybrid-versus-standard comparison states it.
SKILL_INFORMATION = ("skill API 2 state: exact frightened time left per ghost, speeds, scatter/chase clock, maze distances; "
                     "features_v2 has none of the timers. A skill's availability mask can therefore carry timing information to the policy.")


class RegistrationError(ValueError):
    pass


def canonical_json(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _write_atomic(path, text, overwrite=True):
    if not overwrite and os.path.exists(path):
        raise FileExistsError(f"{path} exists; this file is never overwritten")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    os.replace(tmp, path)


def _read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def objective_signature(objective):
    """What makes two objectives equivalent for 'do not propose the same skill again': situation + metric."""
    return f"{objective.get('situation')}/{objective.get('metric')}"


class Library:
    def __init__(self, root):
        self.root = os.path.abspath(root)
        self.index_path = os.path.join(self.root, "library.json")

    # -- index
    def _index(self):
        if os.path.exists(self.index_path):
            return _read_json(self.index_path)
        return {"schema": SCHEMA, "next_id": 1, "skills": []}

    def skills(self):
        """Index entries in stable (acceptance) order."""
        return list(self._index()["skills"])

    def skill_dir(self, skill_id, version):
        return os.path.join(self.root, "skills", skill_id, f"v{version}")

    def get(self, skill_id, version=None):
        """(record, source) of a skill version (latest by default)."""
        entry = next((e for e in self._index()["skills"] if e["skill_id"] == skill_id), None)
        if entry is None:
            raise KeyError(f"unknown skill {skill_id!r}")
        version = entry["latest_version"] if version is None else int(version)
        d = self.skill_dir(skill_id, version)
        with open(os.path.join(d, "skill.py"), encoding="utf-8", newline="") as f:
            source = f.read()
        return _read_json(os.path.join(d, "record.json")), source

    # -- registration
    def register(self, source, name, description, objective, applicability, evaluation, provenance, origin,
                 skill_id=None):
        """Add an accepted skill (or a new version of `skill_id`). Refuses anything without acceptance evidence:
        the source must compile, `evaluation` must be an accepted evaluator report for exactly this source (by hash).
        Returns the record."""
        if origin not in ORIGINS:
            raise RegistrationError(f"origin must be one of {ORIGINS}")
        if origin == "llm" and (provenance or {}).get("provider") != "ollama":
            raise RegistrationError("origin 'llm' needs provenance.provider == 'ollama' (a real model call); mock output cannot be registered as an LLM discovery")
        try:
            compile_skill(source)
        except Exception as e:                       # SkillValidationError, but never register on any compile failure
            raise RegistrationError(f"source does not compile: {e}")
        digest = source_hash(source)
        if not isinstance(evaluation, dict) or evaluation.get("accepted") is not True:
            raise RegistrationError("evaluation report is missing or not accepted")
        if evaluation.get("source_sha256") != digest:
            raise RegistrationError("evaluation report is for a different implementation (hash mismatch)")
        if evaluation.get("status") != "accepted" or evaluation.get("failed_requirements"):
            raise RegistrationError("evaluation report lists failed requirements")
        protocol = evaluation.get("protocol") or {}
        if protocol.get("mode") == "predictive_dev":
            raise RegistrationError("a predictive_dev report is development evidence for the predictive tier (skillforge.predictive.library), not a production acceptance")
        if protocol.get("mode") in ("specialist", "ppo_relative") and protocol.get("evidence_level") != "confirmatory":
            raise RegistrationError("a specialist or PPO-relative acceptance needs confirmatory evidence (confirmatory seeds nobody had inspected or used); "
                                    f"this report says: {protocol.get('evidence_level')!r}")
        index = self._index()
        entry = next((e for e in index["skills"] if e["skill_id"] == skill_id), None) if skill_id else None
        if skill_id and entry is None:
            raise RegistrationError(f"unknown skill id {skill_id!r}")
        if entry is None:
            skill_id = f"skill_{index['next_id']:03d}"
            index["next_id"] += 1
            entry = {"skill_id": skill_id, "name": name, "latest_version": 0, "origin": origin,
                     "signature": objective_signature(objective)}
            index["skills"].append(entry)
        old_latest = entry["latest_version"]
        version = old_latest + 1
        entry["latest_version"], entry["name"] = version, name
        record = {
            "schema": SCHEMA, "skill_id": skill_id, "version": version, "name": name, "description": description,
            "status": "accepted", "origin": origin, "objective": objective, "applicability": applicability,
            "sha256": digest, "api_version": API_VERSION, "language": LANGUAGE, "evaluation": evaluation,
            "provenance": provenance,
            # how it was accepted: the methodology, its protocol hash and the deterministic profile (see docs/METHODOLOGY.md)
            "acceptance": {"mode": protocol.get("mode"), "protocol_hash": protocol.get("protocol_hash"), "evidence_level": protocol.get("evidence_level"),
                           "evaluator_version": evaluation.get("evaluator_version"), "profile": (evaluation.get("profile") or {}).get("kind"),
                           "references": [{k: r.get(k) for k in ("name", "model_sha256", "config_sha256", "training_hash", "algorithm", "mask_mode")}
                                          for r in protocol.get("references", [])]},
        }
        self._discard_orphans(skill_id, old_latest)
        d = self.skill_dir(skill_id, version)
        tmp = f"{d}.tmp{os.getpid()}"
        _write_atomic(os.path.join(tmp, "skill.py"), normalize_source(source), overwrite=False)
        _write_atomic(os.path.join(tmp, "record.json"), json.dumps(record, indent=1, sort_keys=True), overwrite=False)
        os.replace(tmp, d)
        _write_atomic(self.index_path, json.dumps(index, indent=1))     # the index is written last: it decides what exists
        return record

    def _discard_orphans(self, skill_id, referenced_up_to):
        """Remove version directories of `skill_id` the index does not reference (left by an interrupted registration)."""
        base = os.path.join(self.root, "skills", skill_id)
        if not os.path.isdir(base):
            return
        for name in os.listdir(base):
            m = re.fullmatch(r"v(\d+)(\.tmp\d+)?", name)
            if m and (m.group(2) or int(m.group(1)) > referenced_up_to):
                path = os.path.join(base, name)
                if os.path.isdir(path):
                    shutil.rmtree(path, ignore_errors=True)
                else:
                    os.remove(path)

    # -- attempts (the curriculum's memory of what was tried)
    def record_attempt(self, attempt):
        path = os.path.join(self.root, "attempts.jsonl")
        os.makedirs(self.root, exist_ok=True)
        with open(path, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(attempt, sort_keys=True) + "\n")

    def attempts(self):
        path = os.path.join(self.root, "attempts.jsonl")
        if not os.path.exists(path):
            return []
        with open(path, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    def history_summary(self, limit=20):
        """Concise history for the curriculum agent: the skills in the library and the latest attempts."""
        skills = [{"skill_id": e["skill_id"], "name": e["name"], "version": e["latest_version"], "objective": e["signature"]}
                  for e in self.skills()]
        attempts = [{k: a.get(k) for k in ("objective_name", "signature", "outcome", "reason", "best_metrics", "skill_id")}
                    for a in self.attempts()[-limit:]]
        return {"accepted_skills": skills, "recent_attempts": attempts}

    # -- manifests
    def snapshot(self, enabled=None, allow_non_llm=False):
        """Freeze the enabled skills (ids; default: every accepted skill) into a manifest, in stable order (the order
        of skill ids). Skill i gets action index N_PRIMITIVE + i. Written once under manifests/<hash>.json."""
        entries = {e["skill_id"]: e for e in self.skills()}
        ids = sorted(entries if enabled is None else enabled)
        rows = []
        for i, sid in enumerate(ids):
            if sid not in entries:
                raise KeyError(f"unknown skill {sid!r}")
            record, source = self.get(sid)
            if record["origin"] != "llm" and not allow_non_llm:
                raise RegistrationError(f"{sid} has origin {record['origin']!r}; only LLM-discovered skills can be enabled "
                                        f"(pass allow_non_llm=True for tests)")
            acc = record.get("acceptance") or {}
            rows.append({"action_index": N_PRIMITIVE + i, "skill_id": sid, "version": record["version"],
                         "sha256": record["sha256"], "name": record["name"], "origin": record["origin"],
                         "acceptance_mode": acc.get("mode"), "profile": acc.get("profile")})
        manifest = make_manifest(rows)
        prefix = "" if manifest["production"] else "nonproduction_"
        path = os.path.join(self.root, "manifests", f"{prefix}{manifest['manifest_hash']}.json")
        if not os.path.exists(path):
            _write_atomic(path, json.dumps(manifest, indent=1, sort_keys=True), overwrite=False)
        return manifest

    def load_sources(self, manifest):
        """[(skill_id, version, source)] for a manifest, verifying each hash against the manifest."""
        verify_manifest(manifest)
        out = []
        for row in manifest["skills"]:
            record, source = self.get(row["skill_id"], row["version"])
            if source_hash(source) != row["sha256"]:
                raise RegistrationError(f"{row['skill_id']} v{row['version']} no longer matches the manifest hash")
            out.append((row["skill_id"], row["version"], source))
        return out


EXPERIMENTAL_ORIGIN = "llm_experimental"     # capability_v1 skills (skillforge/discovery/capability.py); never in ORIGINS, so Library.register cannot take them


def make_manifest(rows, tier=None):
    """tier=None: the production/diagnostic manifest, byte-identical to before (no "tier" key, so existing manifest hashes are unchanged).
    tier="experimental": every row must have origin "llm_experimental"; the manifest is never production and says so in its hash."""
    if tier not in (None, "experimental"):
        raise RegistrationError(f"unknown manifest tier {tier!r}")
    experimental_rows = [r for r in rows if r["origin"] == EXPERIMENTAL_ORIGIN]
    if tier is None and experimental_rows:
        raise RegistrationError("experimental skills cannot enter an untiered (production or diagnostic) manifest")
    if tier == "experimental" and len(experimental_rows) != len(rows):
        raise RegistrationError("an experimental manifest holds only experimental skills (no mixed tiers)")
    body = {"schema": SCHEMA, "api_version": API_VERSION, "language": LANGUAGE, "n_primitive": N_PRIMITIVE, "skill_information": SKILL_INFORMATION,
            "primitive_actions": list(ACTION_NAMES), "skills": rows, "action_space_size": N_PRIMITIVE + len(rows),
            "production": all(r["origin"] == "llm" for r in rows)}
    if tier:
        body["tier"] = tier
    body["manifest_hash"] = hashlib.sha256(canonical_json(body).encode()).hexdigest()
    return body


def verify_manifest(manifest):
    body = {k: v for k, v in manifest.items() if k != "manifest_hash"}
    if hashlib.sha256(canonical_json(body).encode()).hexdigest() != manifest.get("manifest_hash"):
        raise RegistrationError("manifest hash does not match its contents")
    if [r["action_index"] for r in manifest["skills"]] != list(range(N_PRIMITIVE, N_PRIMITIVE + len(manifest["skills"]))):
        raise RegistrationError("manifest action indices are not contiguous from 5")
    return True


def load_manifest(path):
    m = _read_json(path)
    verify_manifest(m)
    return m
