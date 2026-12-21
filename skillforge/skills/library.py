"""Versioned skill library: human-readable files, no database.

    <root>/library.json                      index: schema, next id, one entry per skill in acceptance order
    <root>/library_id.json                   the library's own identity (written once, the first time a lifecycle operation needs it)
    <root>/skills/<skill_id>/v<N>/skill.py   the accepted implementation (normalized text, hash = sha256 of it)
    <root>/skills/<skill_id>/v<N>/record.json  objective, validation and evaluation results, provenance, revisions, identity and lineage
    <root>/attempts.jsonl                    one line per discovery attempt (accepted AND rejected), for the curriculum
    <root>/manifests/<manifest_hash>.json    frozen snapshots: which skill versions a PPO run enabled, in action order
    <root>/library.lock                      present only while a process registers, snapshots or recovers (stale locks are reclaimed)
    <root>/import.json, validation.json      only in a library that was imported from a package (skillforge.skills.portable)

Only accepted skills live under skills/. Candidates and rejected candidates stay in the discovery run directory
(skillforge.discovery.workflow) and appear here only as attempt records. Skill status is therefore:
    candidate  a discovery run directory, not in the library
    rejected   an attempt record (attempts.jsonl) with outcome "rejected"
    accepted   skills/<id>/v<N> (register() re-checks the acceptance evidence before writing)
    enabled    listed in a manifest (snapshot()); a training run loads a manifest and never the live library

Versions and lineage. register(skill_id=None) creates a new skill (v1). register(skill_id=X) adds X's next version (a refinement, a re-tuned
variant, a rediscovery or an adopted import) with a lineage block naming its parent version; every earlier version directory stays exactly as it
was written, so every manifest that pins an earlier version keeps loading it. A capability's identity across libraries is
"<library_id>/<skill_id>@v<N>" plus its source sha256 (capability_ref); skill ids alone repeat between libraries.

origin says where the implementation came from: "llm" (written by the programmer agent of a real run), "mock"
(scripted response of the mock provider), "fixture" (handwritten test skill) or "human_refined" (a hand-written refinement of a registered skill;
it carries its own accepted report, and like every non-LLM origin it never enters a production manifest).
Only "llm" skills can be enabled in a manifest unless allow_non_llm=True, and such a manifest is marked "production": false (and stored as
nonproduction_<hash>.json) so mocked or handwritten skills are never mistaken for discoveries; HybridActionSpace.from_manifest refuses it by default.

Registration is crash-safe and serialized: the library lock is held, the version directory is written under a temporary name and renamed into
place, the index is updated last, and directories left behind by an interrupted registration (never referenced by the index) are discarded by
the next registration of that skill or by recover()."""
import hashlib
import json
import os
import re
import shutil
import socket
import threading
import time
import uuid

from skillforge.capability_kind import source_kind
from skillforge.skills.api import ACTION_NAMES, API_VERSION, N_PRIMITIVE
from skillforge.skills.runtime import compile_skill, source_hash, normalize_source

SCHEMA = 1
ORIGINS = ("llm", "mock", "fixture", "human_refined")
LANGUAGE = "skillforge-restricted-python-1"
DERIVATIONS = ("new", "refined", "parameter_optimized", "rediscovered", "imported")
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ID_FILE, FORMAT_ID = "library_id.json", "skillforge-library-id/1"
LOCK_FILE, LOCK_TIMEOUT_S, FOREIGN_LOCK_STALE_S = "library.lock", 60.0, 600.0
IMPORT_FILE, VALIDATION_FILE = "import.json", "validation.json"
VERSION_RE = re.compile(r"^([A-Za-z0-9_.-]{1,80})@v(\d{1,6})$")


# What a skill can see that the PPO observation (features_v2) does not. Recorded in every manifest so a hybrid-versus-standard comparison states it.
SKILL_INFORMATION = ("skill API 2 state: exact frightened time left per ghost, speeds, scatter/chase clock, maze distances; "
                     "features_v2 has none of the timers. A skill's availability mask can therefore carry timing information to the policy.")


class RegistrationError(ValueError):
    pass


class LibraryLockTimeout(RegistrationError):
    pass


def canonical_json(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _write_atomic(path, text, overwrite=True):
    if not overwrite and os.path.exists(path):
        raise FileExistsError(f"{path} exists; this file is never overwritten")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}.{threading.get_ident()}"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    os.replace(tmp, path)


def _read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def objective_signature(objective):
    """What makes two objectives equivalent for 'do not propose the same skill again': situation + metric."""
    return f"{objective.get('situation')}/{objective.get('metric')}"


def capability_ref(library_id, skill_id, version):
    """The identity of one capability version across libraries (skill ids alone repeat: every library counts from 001)."""
    return f"{library_id or 'unidentified'}/{skill_id}@v{int(version)}"


def parse_selection(item):
    """'skill_001' -> ('skill_001', None) (its latest version); 'skill_001@v2' or ('skill_001', 2) -> ('skill_001', 2)."""
    if isinstance(item, (tuple, list)):
        sid, v = item
        return str(sid), (None if v is None else int(v))
    m = VERSION_RE.match(str(item))
    if m:
        return m.group(1), int(m.group(2))
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", str(item)):
        raise KeyError(f"not a skill id or id@vN: {item!r}")
    return str(item), None


# ---- portable provenance paths ---------------------------------------------------------------------------------

_ABS = re.compile(r"^([A-Za-z]:[\\/]|/)")


def portable_path(value, root=REPO_ROOT):
    """A path inside the repository as a repository-relative posix path; anything else unchanged."""
    if not isinstance(value, str) or not _ABS.match(value):
        return value
    norm, base = os.path.normcase(os.path.normpath(value)), os.path.normcase(os.path.abspath(root))
    if norm == base or norm.startswith(base + os.sep):
        return os.path.relpath(os.path.normpath(value), os.path.abspath(root)).replace(os.sep, "/")
    return value


def portable_provenance(obj, root=REPO_ROOT):
    """Provenance with every absolute path inside the repository made repository-relative (new records only; old records are never rewritten)."""
    if isinstance(obj, dict):
        return {k: portable_provenance(v, root) for k, v in obj.items()}
    if isinstance(obj, list):
        return [portable_provenance(v, root) for v in obj]
    return portable_path(obj, root)


LOCATIONS_FILE = ("capabilities", "locations.json")


def _location_aliases(root):
    """{historical repository-relative path: bundled path} from capabilities/locations.json (empty when absent or unreadable)."""
    path = os.path.join(root, *LOCATIONS_FILE)
    try:
        mtime = os.stat(path).st_mtime_ns
    except OSError:
        return {}
    hit = _ALIAS_CACHE.get(path)
    if hit and hit[0] == mtime:
        return hit[1]
    try:
        with open(path, encoding="utf-8") as f:
            data = (json.load(f) or {}).get("aliases") or {}
        data = {str(k).strip("/"): str(v).strip("/") for k, v in data.items() if isinstance(k, str) and isinstance(v, str)}
    except (OSError, ValueError, AttributeError):
        data = {}
    _ALIAS_CACHE[path] = (mtime, data)
    return data


_ALIAS_CACHE = {}


def bundled_location(rel, root=REPO_ROOT):
    """The bundled copy (capabilities/...) of a historical repository-relative path (runs/...), or None. The longest recorded prefix wins."""
    parts = [p for p in re.split(r"[\\/]+", rel or "") if p and p != "."]
    aliases = _location_aliases(root)
    for n in range(len(parts), 0, -1):
        target = aliases.get("/".join(parts[:n]))
        if target:
            p = os.path.join(root, *target.split("/"), *parts[n:])
            return p if os.path.exists(p) else None
    return None


def resolve_path(value, root=REPO_ROOT):
    """A provenance path on this machine: repository-relative paths join the repository root; an absolute path from another machine
    (older records) is re-rooted at its 'runs' segment when that exists here. A path under runs/ that is not on this machine (a fresh checkout)
    resolves to its bundled copy under capabilities/ when capabilities/locations.json names one; a local copy always wins.
    Returns None for a path that cannot be resolved."""
    if not isinstance(value, str) or not value:
        return None
    if not _ABS.match(value):
        p = os.path.join(root, *value.replace("\\", "/").split("/"))
        return p if os.path.exists(p) else bundled_location(value, root)
    if os.path.exists(value):
        return value
    parts = re.split(r"[\\/]+", value)
    if "runs" in parts:
        p = os.path.join(root, *parts[parts.index("runs"):])
        if os.path.exists(p):
            return p
        return bundled_location("/".join(parts[parts.index("runs"):]), root)
    return None


# ---- the library lock ------------------------------------------------------------------------------------------

def _pid_alive(pid):
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes
        k = ctypes.windll.kernel32
        h = k.OpenProcess(0x1000, False, int(pid))                 # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return k.GetLastError() == 5                               # access denied: the process exists
        try:
            code = ctypes.c_ulong()
            return bool(k.GetExitCodeProcess(h, ctypes.byref(code))) and code.value == 259     # STILL_ACTIVE
        finally:
            k.CloseHandle(h)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


_HELD = threading.local()
_PROCESS_HELD, _PROCESS_HELD_LOCK = {}, threading.Lock()        # lock path -> holding thread, for this process


class LibraryLock:
    """Exclusive lock of one library directory (a lock file created with O_EXCL), re-entrant within a thread. A lock whose process no longer
    runs is reclaimed; a lock written by another host is reclaimed only after FOREIGN_LOCK_STALE_S."""

    def __init__(self, root, timeout=LOCK_TIMEOUT_S):
        self.root, self.timeout = os.path.abspath(root), timeout
        self.path = os.path.join(self.root, LOCK_FILE)
        self.reclaimed = False

    def _held(self):
        if not hasattr(_HELD, "counts"):
            _HELD.counts = {}
        return _HELD.counts

    def stale(self):
        try:
            info = _read_json(self.path)
        except FileNotFoundError:
            return False
        except (OSError, ValueError):
            try:
                return time.time() - os.path.getmtime(self.path) > 10            # half-written by a process that died at once
            except OSError:
                return False
        if info.get("host") != socket.gethostname():
            return time.time() - float(info.get("time", 0)) > FOREIGN_LOCK_STALE_S
        if int(info.get("pid", -1)) == os.getpid():                    # this process: stale unless one of its threads holds it now
            with _PROCESS_HELD_LOCK:
                return self.path not in _PROCESS_HELD
        return not _pid_alive(int(info.get("pid", -1)))

    def __enter__(self):
        held = self._held()
        if held.get(self.path):
            held[self.path] += 1
            return self
        os.makedirs(self.root, exist_ok=True)
        deadline = time.time() + self.timeout
        while True:
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                if self.stale():
                    try:
                        os.remove(self.path)
                        self.reclaimed = True
                    except OSError:
                        pass
                    continue
                if time.time() > deadline:
                    raise LibraryLockTimeout(f"{self.path} is held by another process; try again (or `library recover` if that process is gone)")
                time.sleep(0.02)
                continue
            with _PROCESS_HELD_LOCK:
                _PROCESS_HELD[self.path] = threading.get_ident()
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump({"pid": os.getpid(), "host": socket.gethostname(), "time": time.time(), "thread": threading.get_ident()}, f)
            held[self.path] = 1
            return self

    def __exit__(self, *exc):
        held = self._held()
        held[self.path] -= 1
        if held[self.path] == 0:
            del held[self.path]
            for _ in range(200):                                        # Windows refuses to delete a file another thread is reading: retry
                try:
                    os.remove(self.path)
                    break
                except FileNotFoundError:
                    break
                except OSError:
                    time.sleep(0.005)
            with _PROCESS_HELD_LOCK:                                    # another thread may already hold a new lock at this path
                if _PROCESS_HELD.get(self.path) == threading.get_ident():
                    del _PROCESS_HELD[self.path]
        return False


class Library:
    def __init__(self, root):
        self.root = os.path.abspath(root)
        self.index_path = os.path.join(self.root, "library.json")

    def lock(self, timeout=LOCK_TIMEOUT_S):
        return LibraryLock(self.root, timeout)

    # -- identity
    def library_id(self, create=False):
        """This library's identity (None until a lifecycle operation creates it; create=True creates it, written once)."""
        p = os.path.join(self.root, ID_FILE)
        if os.path.exists(p):
            return _read_json(p)["library_id"]
        if not create:
            return None
        with self.lock():
            if os.path.exists(p):
                return _read_json(p)["library_id"]
            lid = "lib-" + uuid.uuid4().hex[:16]
            _write_atomic(p, json.dumps({"format": FORMAT_ID, "library_id": lid, "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                                         "note": "the identity of this library; capability references are <library_id>/<skill_id>@v<N>"}, indent=1), overwrite=False)
            return lid

    def ref(self, skill_id, version):
        return capability_ref(self.library_id(), skill_id, version)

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
        if not 1 <= version <= entry["latest_version"]:
            raise KeyError(f"{skill_id} has no version {version} (versions 1..{entry['latest_version']})")
        d = self.skill_dir(skill_id, version)
        with open(os.path.join(d, "skill.py"), encoding="utf-8", newline="") as f:
            source = f.read()
        return _read_json(os.path.join(d, "record.json")), source

    def versions(self, skill_id):
        """Every version of a skill with its identity, hash, acceptance and lineage (oldest first)."""
        entry = next((e for e in self._index()["skills"] if e["skill_id"] == skill_id), None)
        if entry is None:
            raise KeyError(f"unknown skill {skill_id!r}")
        out = []
        for v in range(1, entry["latest_version"] + 1):
            rec, src = self.get(skill_id, v)
            lin = rec.get("lineage") or {}
            out.append({"skill_id": skill_id, "version": v, "ref": (rec.get("identity") or {}).get("ref") or self.ref(skill_id, v), "name": rec.get("name"),
                        "sha256": rec.get("sha256"), "origin": rec.get("origin"), "status": rec.get("status"), "capability_kind": source_kind(src), "acceptance": rec.get("acceptance"),
                        "derivation": lin.get("derivation") or ("new" if v == 1 else "unrecorded"), "parent": lin.get("parent"),
                        "usable": self.usable(skill_id, v)[0]})
        return out

    # -- imported libraries (skillforge.skills.portable): imported versions are inert until validated here
    def import_record(self):
        p = os.path.join(self.root, IMPORT_FILE)
        return _read_json(p) if os.path.exists(p) else None

    def validation_record(self):
        p = os.path.join(self.root, VALIDATION_FILE)
        return _read_json(p) if os.path.exists(p) else {"versions": {}}

    def usable(self, skill_id, version):
        """(True, reason) unless the version came from an imported package and has not been validated on this machine."""
        imp = self.import_record()
        if not imp:
            return True, "registered here"
        key = f"{skill_id}@v{int(version)}"
        if key not in set(imp.get("versions") or []):
            return True, "registered here after the import"
        v = (self.validation_record().get("versions") or {}).get(key)
        if v and v.get("verified"):
            return True, "imported and validated here"
        return False, (f"{key} was imported from a package and has not been validated on this machine "
                       "(python -m skillforge.discovery library validate --library ... --config ...)")

    # -- registration
    def _check_evaluation(self, source, origin, provenance, evaluation):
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
        if str(protocol.get("mode", "")).startswith("predictive"):
            raise RegistrationError("a predictive report is evidence for the predictive tier (skillforge.predictive.library), not a production acceptance")
        if protocol.get("mode") in ("specialist", "ppo_relative") and protocol.get("evidence_level") != "confirmatory":
            raise RegistrationError("a specialist or PPO-relative acceptance needs confirmatory evidence (confirmatory seeds nobody had inspected or used); "
                                    f"this report says: {protocol.get('evidence_level')!r}")
        return digest, protocol

    def _version_plan(self, index, skill_id, name, objective, origin, digest, acceptance_mode, parent_version, derivation, prefix="skill"):
        """(entry, version, lineage) for a registration: a new skill, or the next version of `skill_id` with its parent."""
        if derivation is not None and derivation not in DERIVATIONS:
            raise RegistrationError(f"derivation must be one of {DERIVATIONS}")
        if skill_id:
            entry = next((e for e in index["skills"] if e["skill_id"] == skill_id), None)
            if entry is None:
                raise RegistrationError(f"unknown skill id {skill_id!r}")
            pv = entry["latest_version"] if parent_version is None else int(parent_version)
            if not 1 <= pv <= entry["latest_version"]:
                raise RegistrationError(f"{skill_id} has no version {pv} to refine")
            parent, _ = self.get(skill_id, pv)
            if parent.get("sha256") == digest:
                raise RegistrationError(f"the source is identical to {skill_id} v{pv}; a new version must change the implementation")
            pmode = (parent.get("acceptance") or {}).get("mode")
            if pmode and acceptance_mode and pmode != acceptance_mode:
                raise RegistrationError(f"{skill_id} v{pv} was accepted under {pmode!r}; a new version needs evidence under the same protocol, not {acceptance_mode!r}")
            lineage = {"derivation": derivation or "refined",
                       "parent": {"skill_id": skill_id, "version": pv, "sha256": parent.get("sha256"),
                                  "ref": (parent.get("identity") or {}).get("ref") or capability_ref(self.library_id(), skill_id, pv)}}
            return entry, entry["latest_version"] + 1, lineage
        sid = f"{prefix}_{index['next_id']:03d}"
        index["next_id"] += 1
        entry = {"skill_id": sid, "name": name, "latest_version": 0, "origin": origin, "signature": objective_signature(objective or {})}
        index["skills"].append(entry)
        return entry, 1, {"derivation": derivation or "new", "parent": None}

    def _commit(self, entry, version, record, source):
        """Write one version (temporary directory renamed into place), then the index. Caller holds the lock."""
        sid = entry["skill_id"]
        self._discard_orphans(sid, entry["latest_version"])
        d = self.skill_dir(sid, version)
        tmp = f"{d}.tmp{os.getpid()}"
        if os.path.exists(tmp):
            shutil.rmtree(tmp, ignore_errors=True)
        _write_atomic(os.path.join(tmp, "skill.py"), normalize_source(source), overwrite=False)
        _write_atomic(os.path.join(tmp, "record.json"), json.dumps(record, indent=1, sort_keys=True), overwrite=False)
        os.replace(tmp, d)
        entry["latest_version"] = version
        entry["name"] = record["name"]
        return d

    def register(self, source, name, description, objective, applicability, evaluation, provenance, origin,
                 skill_id=None, parent_version=None, derivation=None, lineage=None):
        """Add an accepted skill, or (skill_id given) the next version of that skill derived from `parent_version` (default: its latest).
        Refuses anything without acceptance evidence: the source must compile, `evaluation` must be an accepted evaluator report for exactly this
        source (by hash), and a new version must be accepted under the same protocol mode as its parent. `lineage` adds fields to the record's
        lineage block (for example base_candidate, imported_from). Returns the record."""
        digest, protocol = self._check_evaluation(source, origin, provenance, evaluation)
        with self.lock():
            lid = self.library_id(create=True)
            index = self._index()
            entry, version, lin = self._version_plan(index, skill_id, name, objective, origin, digest, protocol.get("mode"), parent_version, derivation)
            lin.update(lineage or {})
            sid = entry["skill_id"]
            record = {
                "schema": SCHEMA, "skill_id": sid, "version": version, "name": name, "description": description,
                "status": "accepted", "origin": origin, "objective": objective, "applicability": applicability, "capability_kind": source_kind(source),
                "sha256": digest, "api_version": API_VERSION, "language": LANGUAGE, "evaluation": evaluation,
                "provenance": portable_provenance(provenance),
                # how it was accepted: the methodology, its protocol hash and the deterministic profile (see docs/METHODOLOGY.md)
                "acceptance": {"mode": protocol.get("mode"), "protocol_hash": protocol.get("protocol_hash"), "evidence_level": protocol.get("evidence_level"),
                               "evaluator_version": evaluation.get("evaluator_version"), "profile": (evaluation.get("profile") or {}).get("kind"),
                               "references": [{k: r.get(k) for k in ("name", "model_sha256", "config_sha256", "training_hash", "algorithm", "mask_mode")}
                                              for r in protocol.get("references", [])]},
                "identity": {"library_id": lid, "ref": capability_ref(lid, sid, version)},
                "lineage": lin,
            }
            self._commit(entry, version, record, source)
            _write_atomic(self.index_path, json.dumps(index, indent=1))     # the index is written last: it decides what exists
        return record

    def _discard_orphans(self, skill_id, referenced_up_to):
        """Remove version directories of `skill_id` the index does not reference (left by an interrupted registration). Caller holds the lock."""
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

    def recover(self, apply=False):
        """Report (and with apply=True remove) what an interrupted registration left behind: version directories the index does not reference,
        temporary directories and files, skill directories of an id the index never received, and a stale lock. Referenced versions are never touched."""
        lock = self.lock()
        stale_lock = os.path.exists(lock.path) and lock.stale()
        out = {"library": self.root, "stale_lock": stale_lock, "orphan_versions": [], "temporary": [], "unindexed_skills": [], "missing_versions": [], "applied": bool(apply)}
        with lock:
            index = self._index()
            latest = {e["skill_id"]: e["latest_version"] for e in index["skills"]}
            sdir = os.path.join(self.root, "skills")
            for sid in sorted(os.listdir(sdir)) if os.path.isdir(sdir) else []:
                base = os.path.join(sdir, sid)
                if not os.path.isdir(base):
                    continue
                if sid not in latest:
                    out["unindexed_skills"].append(sid)
                    if apply:
                        shutil.rmtree(base, ignore_errors=True)
                    continue
                for name in sorted(os.listdir(base)):
                    m = re.fullmatch(r"v(\d+)(\.tmp\d+)?", name)
                    if not m:
                        continue
                    if m.group(2):
                        out["temporary"].append(f"skills/{sid}/{name}")
                    elif int(m.group(1)) > latest[sid]:
                        out["orphan_versions"].append(f"{sid}@v{m.group(1)}")
                    else:
                        continue
                    if apply:
                        shutil.rmtree(os.path.join(base, name), ignore_errors=True)
                for v in range(1, latest[sid] + 1):
                    if not os.path.exists(os.path.join(base, f"v{v}", "skill.py")):
                        out["missing_versions"].append(f"{sid}@v{v}")
            for name in sorted(os.listdir(self.root)) if os.path.isdir(self.root) else []:
                if re.fullmatch(r"(library\.json|library_id\.json|validation\.json)\.tmp[\d.]+", name):
                    out["temporary"].append(name)
                    if apply:
                        os.remove(os.path.join(self.root, name))
        out["clean"] = not (out["orphan_versions"] or out["temporary"] or out["unindexed_skills"] or out["missing_versions"])
        return out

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
    def selection(self, enabled=None):
        """[(skill_id, version)] in action order for `enabled` (None: every skill's latest version). Items are ids (latest version), 'id@vN' or
        (id, N), so a manifest can pin historical versions and combine several versions of one capability."""
        entries = {e["skill_id"]: e for e in self.skills()}
        items = [(sid, None) for sid in entries] if enabled is None else [parse_selection(x) for x in enabled]
        out = []
        for sid, v in items:
            if sid not in entries:
                raise KeyError(f"unknown skill {sid!r}")
            v = entries[sid]["latest_version"] if v is None else v
            if not 1 <= v <= entries[sid]["latest_version"]:
                raise KeyError(f"{sid} has no version {v} (versions 1..{entries[sid]['latest_version']})")
            out.append((sid, v))
        if len(set(out)) != len(out):
            raise KeyError("a manifest names each skill version once")
        return sorted(out)

    def _row(self, i, sid, v, record, profile):
        acc = record.get("acceptance") or {}
        return {"action_index": N_PRIMITIVE + i, "skill_id": sid, "version": record["version"], "sha256": record["sha256"], "name": record["name"],
                "origin": record["origin"], "acceptance_mode": acc.get("mode"), "profile": profile if profile is not None else acc.get("profile")}

    def _write_manifest(self, manifest, force_nonproduction=False):
        prefix = "nonproduction_" if force_nonproduction or not manifest["production"] else ""
        path = os.path.join(self.root, "manifests", f"{prefix}{manifest['manifest_hash']}.json")
        with self.lock():
            if not os.path.exists(path):
                _write_atomic(path, json.dumps(manifest, indent=1, sort_keys=True), overwrite=False)
        return path

    def snapshot(self, enabled=None, allow_non_llm=False):
        """Freeze the enabled skill versions (see selection(); default: every skill's latest version) into a manifest, in stable order (by skill id,
        then version). Skill i gets action index N_PRIMITIVE + i. The manifest names this library's identity. Written once under manifests/<hash>.json."""
        rows = []
        for i, (sid, v) in enumerate(self.selection(enabled)):
            ok, why = self.usable(sid, v)
            if not ok:
                raise RegistrationError(why)
            record, _ = self.get(sid, v)
            if record["origin"] != "llm" and not allow_non_llm:
                raise RegistrationError(f"{sid} has origin {record['origin']!r}; only LLM-discovered skills can be enabled "
                                        f"(pass allow_non_llm=True for tests)")
            rows.append(self._row(i, sid, v, record, None))
        manifest = make_manifest(rows, library_id=self.library_id(create=True))
        self._write_manifest(manifest)
        return manifest

    def load_sources(self, manifest):
        """[(skill_id, version, source)] for a manifest, verifying each hash against the manifest (and that imported versions were validated)."""
        if manifest.get("tier") == "mixed":
            raise RegistrationError("a mixed-tier manifest must be loaded with MixedLibrary")
        verify_manifest(manifest)
        out = []
        for row in manifest["skills"]:
            ok, why = self.usable(row["skill_id"], row["version"])
            if not ok:
                raise RegistrationError(why)
            record, source = self.get(row["skill_id"], row["version"])
            if source_hash(source) != row["sha256"]:
                raise RegistrationError(f"{row['skill_id']} v{row['version']} no longer matches the manifest hash")
            out.append((row["skill_id"], row["version"], source))
        return out


EXPERIMENTAL_ORIGIN = "llm_experimental"     # capability_v1 skills (skillforge/discovery/capability.py); never in ORIGINS, so Library.register cannot take them


def _row_tier(row):
    """The capability tier recorded on a manifest row (falls back to origin/profile for rows written without an explicit tier)."""
    if row.get("tier"):
        return row["tier"]
    if row.get("origin") == EXPERIMENTAL_ORIGIN:
        return "experimental"
    if row.get("profile") == "predictive":
        return "predictive"
    return "standard"


def make_manifest(rows, tier=None, library_id=None):
    """tier=None: the production/diagnostic manifest, byte-identical to before (no "tier" key, so existing manifest hashes are unchanged).
    tier="experimental": every row must have origin "llm_experimental"; the manifest is never production and says so in its hash.
    tier="mixed": combines skills from at least two distinct tiers; always non-production (production = false) and says so in its hash.
    library_id: the library the rows come from (manifests written before identities existed have no such key and keep their hashes)."""
    if tier not in (None, "experimental", "mixed"):
        raise RegistrationError(f"unknown manifest tier {tier!r}")
    experimental_rows = [r for r in rows if r["origin"] == EXPERIMENTAL_ORIGIN]
    if tier is None and experimental_rows:
        raise RegistrationError("experimental skills cannot enter an untiered (production or diagnostic) manifest")
    if tier == "experimental" and len(experimental_rows) != len(rows):
        raise RegistrationError("an experimental manifest holds only experimental skills (no mixed tiers)")
    if tier == "mixed":
        if len(rows) < 2 or len({_row_tier(r) for r in rows}) < 2:
            raise RegistrationError("a mixed manifest must combine at least two skills from distinct tiers")
    body = {"schema": SCHEMA, "api_version": API_VERSION, "language": LANGUAGE, "n_primitive": N_PRIMITIVE, "skill_information": SKILL_INFORMATION,
            "primitive_actions": list(ACTION_NAMES), "skills": rows, "action_space_size": N_PRIMITIVE + len(rows),
            "production": False if tier else all(r["origin"] == "llm" for r in rows)}
    if tier:
        body["tier"] = tier
    if library_id:
        body["library_id"] = library_id
    body["manifest_hash"] = hashlib.sha256(canonical_json(body).encode()).hexdigest()
    return body


def _open_source_library(root, skill_id=None):
    """Read-only Library or ExperimentalLibrary for `root`, without altering any library files."""
    root = os.path.abspath(root)
    has_exp = os.path.exists(os.path.join(root, "experimental_library.json"))
    has_std = os.path.exists(os.path.join(root, "library.json"))
    if has_exp and not has_std:
        from skillforge.skills.experimental import ExperimentalLibrary
        return ExperimentalLibrary(root)
    if has_exp and has_std and skill_id is not None:
        from skillforge.skills.experimental import ExperimentalLibrary
        elib = ExperimentalLibrary(root)
        if any(e["skill_id"] == skill_id for e in elib.skills()):
            return elib
    return Library(root)


class MixedLibrary:
    """Read-only loader for tier="mixed" manifests: each row names its source library and tier, so skills stay in their own authoritative
    libraries with their original acceptance/qualification records untouched."""

    def __init__(self, root=None):
        self.root = os.path.abspath(root) if root else None

    def _row_library(self, row):
        lib_ref = row.get("library")
        if not lib_ref:
            raise RegistrationError(f"mixed manifest row {row.get('skill_id')}@v{row.get('version')} has no source library")
        path = resolve_path(lib_ref)
        if path is None and self.root and not _ABS.match(lib_ref):
            candidate = os.path.join(self.root, *lib_ref.replace("\\", "/").split("/"))
            if os.path.exists(candidate):
                path = candidate
        if path is None or not os.path.isdir(path):
            raise RegistrationError(f"source library {lib_ref!r} for {row.get('skill_id')}@v{row.get('version')} does not exist")
        if row.get("origin") == EXPERIMENTAL_ORIGIN or row.get("tier") == "experimental":
            from skillforge.skills.experimental import ExperimentalLibrary
            return ExperimentalLibrary(path)
        return Library(path)

    def load_sources(self, manifest):
        if manifest.get("tier") != "mixed":
            raise RegistrationError("MixedLibrary only loads mixed-tier manifests")
        verify_manifest(manifest)
        out = []
        for row in manifest["skills"]:
            lib = self._row_library(row)
            sid, ver = row["skill_id"], row["version"]
            ok, why = lib.usable(sid, ver)
            if not ok:
                raise RegistrationError(why)
            if row.get("library_id") and lib.library_id() != row["library_id"]:
                raise RegistrationError(f"{sid} v{ver} library_id mismatch: manifest says {row['library_id']!r}, library says {lib.library_id()!r}")
            record, source = lib.get(sid, ver)
            if record.get("origin") != row.get("origin"):
                raise RegistrationError(f"{sid} v{ver} origin mismatch: manifest says {row.get('origin')!r}, record says {record.get('origin')!r}")
            rec_tier = record.get("tier") or ("experimental" if record.get("origin") == EXPERIMENTAL_ORIGIN else "standard")
            if row.get("tier") and rec_tier != row["tier"]:
                raise RegistrationError(f"{sid} v{ver} tier mismatch: manifest says {row['tier']!r}, record says {rec_tier!r}")
            if source_hash(source) != row["sha256"]:
                raise RegistrationError(f"{sid} v{ver} no longer matches the manifest hash")
            out.append((sid, ver, source))
        return out


def snapshot_mixed(items, out=None):
    """Freeze capabilities from multiple libraries/tiers into a tier="mixed" manifest, preserving explicit action order and each capability's
    original provenance without modifying or re-registering anything in the source libraries.
    items: sequence of (library_root, selection) where selection is 'id', 'id@vN' or (id, N). Action index 5 + i is assigned to items[i].
    out: optional output path (.json file, or directory where mixed_<hash>.json is written). Returns (manifest, path)."""
    rows, seen = [], set()
    for i, (lib_root, item) in enumerate(items):
        resolved = resolve_path(lib_root) or os.path.abspath(lib_root)
        if not os.path.isdir(resolved):
            raise RegistrationError(f"source library {lib_root!r} does not exist")
        sid, v = parse_selection(item)
        lib = _open_source_library(resolved, skill_id=sid)
        entries = {e["skill_id"]: e for e in lib.skills()}
        if sid not in entries:
            raise KeyError(f"unknown skill {sid!r} in {lib_root}")
        v = entries[sid]["latest_version"] if v is None else v
        if not 1 <= v <= entries[sid]["latest_version"]:
            raise KeyError(f"{sid} in {lib_root} has no version {v} (versions 1..{entries[sid]['latest_version']})")
        lib_ref = portable_path(lib.root)
        key = (lib_ref, sid, v)
        if key in seen:
            raise RegistrationError(f"mixed manifest names {lib_ref}:{sid}@v{v} more than once")
        seen.add(key)
        ok, why = lib.usable(sid, v)
        if not ok:
            raise RegistrationError(why)
        record, source = lib.get(sid, v)
        if source_hash(source) != record["sha256"]:
            raise RegistrationError(f"{sid} v{v} in {lib_root} no longer matches its record hash")
        acc = record.get("acceptance") or {}
        lid = (record.get("identity") or {}).get("library_id") or lib.library_id()
        row_tier = record.get("tier") or ("experimental" if record.get("origin") == EXPERIMENTAL_ORIGIN else "standard")
        profile = "predictive" if row_tier == "predictive" else acc.get("profile")
        row = {
            "action_index": N_PRIMITIVE + i, "skill_id": sid, "version": record["version"], "sha256": record["sha256"],
            "name": record["name"], "origin": record["origin"], "tier": row_tier,
            "acceptance_mode": acc.get("mode"), "evidence_level": acc.get("evidence_level"), "profile": profile,
            "library": lib_ref,
        }
        if lid:
            row["library_id"] = lid
            row["ref"] = (record.get("identity") or {}).get("ref") or capability_ref(lid, sid, record["version"])
        rows.append(row)
    manifest = make_manifest(rows, tier="mixed")
    assert manifest["production"] is False and manifest["tier"] == "mixed"
    path = None
    if out is not None:
        path = os.path.abspath(out) if str(out).endswith(".json") else os.path.join(os.path.abspath(out), f"mixed_{manifest['manifest_hash']}.json")
        if os.path.exists(path):
            existing = _read_json(path)
            if existing.get("manifest_hash") != manifest["manifest_hash"]:
                raise FileExistsError(f"{path} exists with a different manifest; manifests are never overwritten")
        else:
            _write_atomic(path, json.dumps(manifest, indent=1, sort_keys=True), overwrite=False)
    return manifest, path


def verify_manifest(manifest):
    body = {k: v for k, v in manifest.items() if k != "manifest_hash"}
    if hashlib.sha256(canonical_json(body).encode()).hexdigest() != manifest.get("manifest_hash"):
        raise RegistrationError("manifest hash does not match its contents")
    if [r["action_index"] for r in manifest["skills"]] != list(range(N_PRIMITIVE, N_PRIMITIVE + len(manifest["skills"]))):
        raise RegistrationError("manifest action indices are not contiguous from 5")
    return True


def load_manifest(path):
    if isinstance(path, (str, os.PathLike)) and not os.path.exists(path):
        path = resolve_path(os.fspath(path)) or path        # a recorded runs/ manifest that is not on this machine: its bundled copy (capabilities/locations.json)
    m = _read_json(path)
    verify_manifest(m)
    return m


def manifest_capabilities(manifest, library=None):
    """The unambiguous identity of every skill a manifest enables: [{ref, skill_id, version, sha256}] (library_id from the row or manifest, else from `library`)."""
    default_lid = manifest.get("library_id") or (library.library_id() if library is not None and hasattr(library, "library_id") else None)
    return [{"ref": r.get("ref") or capability_ref(r.get("library_id") or default_lid, r["skill_id"], r["version"]),
             "skill_id": r["skill_id"], "version": r["version"], "sha256": r["sha256"]}
            for r in manifest["skills"]]
