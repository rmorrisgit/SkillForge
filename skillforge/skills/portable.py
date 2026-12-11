"""Portable capability libraries: export, import, validation and adoption. Reactive and predictive libraries alike (same layout).

    export_library(root, out, selection=None, include_discovery=False)   a package (zip, format skillforge-library-package/1)
    import_library(package, dest)                                        a new library directory with the package's identity; nothing is trusted yet
    validate_library(root, evaluate, keys=None)                          re-evaluates imported versions under their recorded protocol; marks them usable
    adopt(src_root, ref, dest_root, as_version_of=None)                  registers a usable version into another library (new id, or a new version)

Package contents (every member checksummed in checksums.json; records and sources are byte-identical copies, so the evaluation evidence travels unchanged):
    package.json                          format, exporter, the library identity and the exported versions
    library_id.json, library.json         identity and the index (restricted to the exported skills)
    skills/<id>/v<N>/{skill.py, record.json}   every version of each exported skill up to the selected one (a version's parents travel with it)
    manifests/<file>.json                  every manifest of the library whose skills are all in the package
    discovery/<run>/...                    optional: the discovery run records the exported versions came from (candidates, evaluations, objectives)

Trust. An imported library is a faithful copy of someone else's evidence, not evidence produced here. Library.usable() refuses every imported version
(no snapshot, no manifest load, no training) until validate_library() has re-run its evaluation on this machine and obtained an accepted report under the
same protocol hash as the record (human references, which claim no acceptance, are verified by source hash only). Evaluating an imported capability
against a PPO policy (diagnostics.selection_quality) needs no validation: it promotes nothing."""
import hashlib
import io
import json
import os
import re
import shutil
import stat
import time
import zipfile

from skillforge.skills.library import (IMPORT_FILE, VALIDATION_FILE, Library, RegistrationError, _read_json, _write_atomic, capability_ref, parse_selection,
                                       portable_provenance, resolve_path, verify_manifest)
from skillforge.skills.runtime import source_hash

FORMAT_PACKAGE = "skillforge-library-package/1"
FORMAT_IMPORT = "skillforge-library-import/1"
MAX_PACKAGE_BYTES = 256 * 1024 * 1024
MAX_MEMBER_BYTES = 32 * 1024 * 1024
MAX_SOURCE_BYTES = 256 * 1024
MAX_MEMBERS = 20000
MEMBER = re.compile(r"^(package\.json|checksums\.json|library_id\.json|library\.json|"
                    r"skills/[A-Za-z0-9][A-Za-z0-9_.-]{0,79}/v\d{1,6}/(skill\.py|record\.json)|"
                    r"manifests/[A-Za-z0-9][A-Za-z0-9_.-]{0,150}\.json|"
                    r"discovery/[A-Za-z0-9][A-Za-z0-9_.-]{0,80}/(run\.json|result\.json|events\.jsonl|knowledge\.json|context\.json|"
                    r"objectives/[A-Za-z0-9_.-]{1,40}/(objective|search|catalogue_entry)\.json|"
                    r"candidates/[A-Za-z0-9_.-]{1,60}/(candidate\.json|proposal\.json|evaluation\.json|parameters\.json|skill\.py|programmer_response\d{0,3}\.txt)))$")
RUN_FILE = re.compile(r"^(run\.json|result\.json|events\.jsonl|knowledge\.json|context\.json|objectives/[A-Za-z0-9_.-]{1,40}/(objective|search|catalogue_entry)\.json|"
                      r"candidates/[A-Za-z0-9_.-]{1,60}/(candidate\.json|proposal\.json|evaluation\.json|parameters\.json|skill\.py|programmer_response\d{0,3}\.txt))$")


class PackageError(RegistrationError):
    pass


def _library(root):
    """Library or PredictiveLibrary, by what the records say (predictive records carry tier "predictive")."""
    lib = Library(root)
    for e in lib.skills():
        rec, _ = lib.get(e["skill_id"], 1)
        if rec.get("tier") == "predictive":
            from skillforge.predictive.library import PredictiveLibrary
            return PredictiveLibrary(root)
        break
    return lib


# ---- export ---------------------------------------------------------------------------------------------------------

def export_library(root, out, selection=None, include_discovery=False):
    """Write a package of `selection` (skill ids, or 'id@vN' = that skill up to version N; default: every skill, every version) to `out`
    (a path or a binary file object). Returns the package description."""
    lib = Library(root)
    if not lib.skills():
        raise PackageError(f"{root} has no capabilities to export")
    lid = lib.library_id(create=True)
    entries = {e["skill_id"]: e for e in lib.skills()}
    upto = {}
    for item in (selection or list(entries)):
        sid, v = parse_selection(item)
        if sid not in entries:
            raise PackageError(f"unknown skill {sid!r}")
        upto[sid] = max(upto.get(sid, 0), v or entries[sid]["latest_version"])
    files = {}
    index = {"schema": 1, "next_id": lib._index()["next_id"], "skills": []}
    versions, runs = [], set()
    for sid in sorted(upto):
        e = dict(entries[sid], latest_version=upto[sid])
        index["skills"].append(e)
        for v in range(1, upto[sid] + 1):
            d = lib.skill_dir(sid, v)
            for n in ("skill.py", "record.json"):
                with open(os.path.join(d, n), "rb") as f:
                    files[f"skills/{sid}/v{v}/{n}"] = f.read()
            versions.append(f"{sid}@v{v}")
            rec = json.loads(files[f"skills/{sid}/v{v}/record.json"])
            run_dir = resolve_path((rec.get("provenance") or {}).get("discovery_run_dir") or (rec.get("provenance") or {}).get("screening_run_dir"))
            if run_dir:
                runs.add(run_dir)
    files["library.json"] = json.dumps(index, indent=1).encode()
    with open(os.path.join(lib.root, "library_id.json"), "rb") as f:
        files["library_id.json"] = f.read()
    exported = set(versions)
    mdir = os.path.join(lib.root, "manifests")
    manifests = []
    for n in sorted(os.listdir(mdir)) if os.path.isdir(mdir) else []:
        if not n.endswith(".json"):
            continue
        try:
            m = _read_json(os.path.join(mdir, n))
            verify_manifest(m)
        except (OSError, ValueError):
            continue
        if all(f"{r['skill_id']}@v{r['version']}" in exported for r in m["skills"]):
            with open(os.path.join(mdir, n), "rb") as f:
                files[f"manifests/{n}"] = f.read()
            manifests.append(n)
    included_runs = []
    if include_discovery:
        for run_dir in sorted(runs):
            name = os.path.basename(os.path.normpath(run_dir))
            for base, dirs, names in os.walk(run_dir):
                dirs[:] = [x for x in dirs if not x.startswith(".")]
                for n in names:
                    member = os.path.relpath(os.path.join(base, n), run_dir).replace(os.sep, "/")
                    if RUN_FILE.match(member) and os.path.getsize(os.path.join(base, n)) <= MAX_MEMBER_BYTES:
                        with open(os.path.join(base, n), "rb") as f:
                            files[f"discovery/{name}/{member}"] = f.read()
            included_runs.append(name)
    pkg = {"format": FORMAT_PACKAGE, "exported_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "library_id": lid,
           "source": portable_provenance(lib.root), "versions": versions, "refs": [capability_ref(lid, *v.split("@v")) for v in versions],
           "manifests": manifests, "discovery_runs": included_runs,
           "note": "records and sources are byte-identical copies; an importer must validate imported versions before using them"}
    files["package.json"] = json.dumps(pkg, indent=1).encode()
    checks = {"format": FORMAT_PACKAGE, "files": {n: {"sha256": hashlib.sha256(b).hexdigest(), "size": len(b)} for n, b in files.items()}}
    close = isinstance(out, (str, os.PathLike))
    fh = open(out, "xb") if close else out
    try:
        with zipfile.ZipFile(fh, "w", zipfile.ZIP_DEFLATED) as z:
            for n in sorted(files):
                z.writestr(n, files[n])
            z.writestr("checksums.json", json.dumps(checks, indent=1))
    finally:
        if close:
            fh.close()
    return pkg


# ---- import ---------------------------------------------------------------------------------------------------------

def read_package(data):
    """Validate a package (bytes) completely and return (package, blobs). Raises PackageError; nothing is written or executed."""
    if not isinstance(data, (bytes, bytearray)) or not data:
        raise PackageError("the package is empty")
    if len(data) > MAX_PACKAGE_BYTES:
        raise PackageError(f"package larger than {MAX_PACKAGE_BYTES // 2**20} MiB")
    try:
        z = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile:
        raise PackageError("not a zip file")
    infos = [i for i in z.infolist() if not i.is_dir()]
    if len(infos) > MAX_MEMBERS:
        raise PackageError("too many files in the package")
    blobs, total = {}, 0
    for i in infos:
        n = i.filename
        if n in blobs:
            raise PackageError(f"duplicate member {n!r}")
        if "\\" in n or n.startswith("/") or ".." in n.split("/") or ":" in n or "\x00" in n or not MEMBER.match(n):
            raise PackageError(f"unexpected member {n!r}: only library files are accepted")
        if i.flag_bits & 0x1 or stat.S_ISLNK(i.external_attr >> 16):
            raise PackageError(f"member {n!r} is encrypted or a symbolic link")
        limit = MAX_SOURCE_BYTES if n.endswith(".py") else MAX_MEMBER_BYTES
        with z.open(i) as f:
            b = f.read(limit + 1)
        if len(b) > limit:
            raise PackageError(f"member {n!r} is too large")
        total += len(b)
        if total > 2 * MAX_PACKAGE_BYTES:
            raise PackageError("package too large when unpacked")
        blobs[n] = b
    for need in ("checksums.json", "package.json", "library.json", "library_id.json"):
        if need not in blobs:
            raise PackageError(f"not a library package: {need} is missing")
    js = lambda n: _json(blobs, n)
    checks, pkg, index, ident = js("checksums.json"), js("package.json"), js("library.json"), js("library_id.json")
    if checks.get("format") != FORMAT_PACKAGE or pkg.get("format") != FORMAT_PACKAGE or not isinstance(checks.get("files"), dict):
        raise PackageError(f"not a {FORMAT_PACKAGE} package")
    listed = checks["files"]
    for n, b in blobs.items():
        if n == "checksums.json":
            continue
        row = listed.get(n)
        if not isinstance(row, dict) or row.get("sha256") != hashlib.sha256(b).hexdigest() or row.get("size") != len(b):
            raise PackageError(f"{n} does not match its checksum")
    missing = [n for n in listed if n not in blobs]
    if missing:
        raise PackageError(f"listed files are missing: {', '.join(missing[:3])}")
    lid = ident.get("library_id")
    if not isinstance(lid, str) or not re.fullmatch(r"lib-[0-9a-f]{16}", lid) or pkg.get("library_id") != lid:
        raise PackageError("the package's library identity is missing or inconsistent")
    versions = []
    for e in index.get("skills") or []:
        sid, latest = e.get("skill_id"), e.get("latest_version")
        if not isinstance(sid, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", sid) or not isinstance(latest, int) or latest < 1:
            raise PackageError("library.json has a malformed entry")
        for v in range(1, latest + 1):
            src_n, rec_n = f"skills/{sid}/v{v}/skill.py", f"skills/{sid}/v{v}/record.json"
            if src_n not in blobs or rec_n not in blobs:
                raise PackageError(f"{sid} v{v} is listed but not in the package")
            rec = js(rec_n)
            try:
                text = blobs[src_n].decode("utf-8")
            except UnicodeDecodeError:
                raise PackageError(f"{src_n} is not UTF-8 text")
            if rec.get("skill_id") != sid or rec.get("version") != v:
                raise PackageError(f"{rec_n} names a different skill or version")
            if rec.get("sha256") != source_hash(text):
                raise PackageError(f"{src_n} does not match the hash its record states")
            ev = rec.get("evaluation")
            if isinstance(ev, dict) and ev.get("source_sha256") not in (None, rec["sha256"]):
                raise PackageError(f"{rec_n}: the evaluation report is for a different implementation")
            rid = (rec.get("identity") or {}).get("library_id")
            if rid not in (None, lid):
                raise PackageError(f"{rec_n} belongs to library {rid}, not {lid}")
            versions.append(f"{sid}@v{v}")
    extra = [n for n in blobs if n.startswith("skills/") and "/".join(n.split("/")[1:3]).replace("/v", "@v") not in set(versions)]
    if extra:
        raise PackageError(f"files not named by library.json: {extra[0]}")
    for n in [x for x in blobs if x.startswith("manifests/")]:
        m = js(n)
        try:
            verify_manifest(m)
        except (RegistrationError, KeyError, TypeError) as e:
            raise PackageError(f"{n}: {e}")
        for r in m["skills"]:
            key = f"{r['skill_id']}@v{r['version']}"
            if key not in versions or js(f"skills/{r['skill_id']}/v{r['version']}/record.json").get("sha256") != r.get("sha256"):
                raise PackageError(f"{n} names {key}, which the package does not hold with that hash")
    for n in blobs:
        if n.endswith(".json") and n.startswith("discovery/"):
            js(n)
    return {"package": pkg, "index": index, "library_id": lid, "versions": versions}, blobs


def _json(blobs, name):
    try:
        v = json.loads(blobs[name].decode("utf-8"))
    except (KeyError, ValueError, UnicodeDecodeError, RecursionError):
        raise PackageError(f"{name} is not valid JSON")
    if not isinstance(v, dict):
        raise PackageError(f"{name} is not a JSON object")
    return v


def import_library(package, dest):
    """Store a validated package as a NEW library directory `dest` (never overwrites). Every version is marked imported and unverified."""
    data = package if isinstance(package, (bytes, bytearray)) else open(package, "rb").read()
    info, blobs = read_package(data)
    dest = os.path.abspath(dest)
    if os.path.exists(dest):
        raise PackageError(f"{dest} exists; an import always creates a new library directory")
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    stage = f"{dest}.incoming-{os.getpid()}"
    shutil.rmtree(stage, ignore_errors=True)
    try:
        for n, b in blobs.items():
            if n == "checksums.json":
                continue
            p = os.path.join(stage, *n.split("/"))
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "xb") as f:
                f.write(b)
        rec = {"format": FORMAT_IMPORT, "imported_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "package_sha256": hashlib.sha256(data).hexdigest(),
               "source_library_id": info["library_id"], "exported_at": info["package"].get("exported_at"), "exported_from": info["package"].get("source"),
               "versions": info["versions"], "manifests": sorted(n.split("/", 1)[1] for n in blobs if n.startswith("manifests/")),
               "discovery_runs": sorted({n.split("/")[1] for n in blobs if n.startswith("discovery/")}),
               "verification": {"checksums": True, "source_hashes": True, "manifests": True},
               "status": "imported_unverified",
               "note": "a faithful copy of another machine's evidence; every imported version is unusable here (no snapshot, manifest load or training) "
                       "until `library validate` re-evaluates it under its recorded protocol"}
        with open(os.path.join(stage, IMPORT_FILE), "x", encoding="utf-8") as f:
            json.dump(rec, f, indent=1)
        os.rename(stage, dest)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return rec


# ---- validation -----------------------------------------------------------------------------------------------------

def validate_library(root, evaluate, keys=None, out_dir=None):
    """Re-evaluate imported versions (keys 'id@vN'; default every imported version not yet verified). `evaluate(record, source)` returns an
    evaluator report produced on this machine (cli.evaluator_for builds one from a config). A version is verified when the report is accepted for
    exactly this source and its protocol hash equals the record's. Human references (no acceptance claimed) are verified by source hash only.
    Results go to validation.json (one entry per version, replaced by a later validation) and the reports to validation/<id>_v<N>.json."""
    lib = _library(root)
    imp = lib.import_record()
    if not imp:
        raise PackageError(f"{root} was not imported from a package; its versions need no validation")
    done = lib.validation_record().get("versions") or {}
    todo = list(keys) if keys else [k for k in imp["versions"] if not (done.get(k) or {}).get("verified")]
    results = {}
    out_dir = out_dir or os.path.join(lib.root, "validation")
    for key in todo:
        if key not in imp["versions"]:
            raise PackageError(f"{key} is not an imported version of this library")
        sid, v = parse_selection(key)
        rec, src = lib.get(sid, v)
        acc = rec.get("acceptance") or {}
        row = {"validated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "sha256": rec["sha256"], "source_hash_ok": source_hash(src) == rec["sha256"],
               "protocol_hash_expected": acc.get("protocol_hash"), "mode": acc.get("mode")}
        if acc.get("mode") in (None, "human_reference"):
            row.update(verified=row["source_hash_ok"], basis="no acceptance is claimed (human reference): source hash verified only")
        else:
            report = evaluate(rec, src)
            os.makedirs(out_dir, exist_ok=True)
            rp = os.path.join(out_dir, f"{sid}_v{v}.json")
            _write_atomic(rp, json.dumps(report, indent=1, sort_keys=True, default=str))
            measured = (report.get("protocol") or {}).get("protocol_hash")
            row.update(report=os.path.relpath(rp, lib.root).replace(os.sep, "/"), accepted=bool(report.get("accepted")), protocol_hash_measured=measured,
                       report_sha256=report.get("source_sha256"))
            ok = row["source_hash_ok"] and report.get("accepted") is True and report.get("source_sha256") == rec["sha256"] and measured == acc.get("protocol_hash")
            row.update(verified=bool(ok), basis=("re-evaluated here: accepted under the recorded protocol" if ok else
                                                 "re-evaluation did not reproduce the acceptance" if measured == acc.get("protocol_hash") else
                                                 "the evaluation configuration given here is not the recorded protocol (protocol hash differs)"))
        results[key] = row
    with lib.lock():
        cur = lib.validation_record()
        cur.setdefault("versions", {}).update(results)
        cur["format"] = "skillforge-library-validation/1"
        _write_atomic(os.path.join(lib.root, VALIDATION_FILE), json.dumps(cur, indent=1, sort_keys=True))
    return results


# ---- adoption -------------------------------------------------------------------------------------------------------

def adopt(src_root, ref, dest_root, as_version_of=None, parent_version=None):
    """Register a usable version of one library into another: a new capability there, or (as_version_of) the next version of an existing one.
    The record's own accepted report is the evidence (the destination re-checks it: accepted, same source hash, confirmatory where required);
    lineage names the original identity."""
    src = _library(src_root)
    sid, v = parse_selection(ref)
    if v is None:
        v = next(e["latest_version"] for e in src.skills() if e["skill_id"] == sid)
    ok, why = src.usable(sid, v)
    if not ok:
        raise PackageError(why)
    rec, source = src.get(sid, v)
    from_ref = (rec.get("identity") or {}).get("ref") or capability_ref(src.library_id(), sid, v)
    prov = dict(rec.get("provenance") or {}, adopted_from=from_ref, adopted_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    lineage = {"imported_from": from_ref, "imported_sha256": rec["sha256"]}
    kw = dict(skill_id=as_version_of, parent_version=parent_version, derivation="imported")
    if rec.get("tier") == "predictive":
        from skillforge.predictive.library import PredictiveLibrary
        dest = PredictiveLibrary(dest_root)
        if rec.get("origin") == "human_reference":
            return dest.register_reference(rec["name"], rec.get("description"), source, prov, lineage=lineage, **kw)
        origin = {"llm_predictive": "llm", "mock_predictive": "mock"}[rec["origin"]]
        return dest.register(source, rec["name"], rec.get("description"), rec.get("objective"), rec.get("applicability"), rec.get("evaluation"),
                             prov, origin, lineage=lineage, **kw)
    return Library(dest_root).register(source, rec["name"], rec.get("description"), rec.get("objective"), rec.get("applicability"), rec.get("evaluation"),
                                       prov, rec["origin"], lineage=lineage, **kw)
