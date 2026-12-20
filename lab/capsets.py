"""Capability sets: the Lab's presentation of frozen skill manifests (Skill Library > Capability Sets).

A capability set is a frozen collection of exact skill versions, in action order, that a Hybrid model trains with. On disk it is still a
manifest: <library>/manifests/[nonproduction_]<manifest_hash>.json, written once by skillforge.skills.library (Library.snapshot) and named after
its own hash. This module never writes, renames or edits such a file. It adds three things around it:

  names      optional display names and descriptions, kept in runs/_lab/capability_set_names.json keyed by manifest_hash (the manifest and its
             hash are untouched, so a name can change at any time);
  references the models, queued or running Lab jobs and saved or bundled training configurations that name a set;
  management archive (reversible), restore and permanent deletion of sets nothing references, with the same preview, plan id and typed
             confirmation as lab/workspace.py. Archived sets live in runs/_archive/workspace/capability_sets/<archive id>/.

Changing the skills or the action order of a set is not an operation here: it is a new manifest with a new hash (Skill Library: Create capability set).
Standard library only apart from the library code it reads (skillforge.skills.library.verify_manifest)."""
import hashlib, json, os, re, time, urllib.parse, uuid

from lab import library as L
from lab import skills as skills_mod
from lab import workspace as W

ROOT = L.ROOT
NAMES_FILE = ("_lab", "capability_set_names.json")
FORMAT_NAMES = "skillforge-capability-set-names/1"
FORMAT_ARCHIVE = "skillforge-capability-set-archive/1"
FORMAT_DELETION = "skillforge-capability-set-deletion/1"
ARCHIVE_SUB = ("capability_sets",)
DELETION_LOG = "deletions.jsonl"
ARCHIVE_ID_RE = W.ARCHIVE_ID_RE
HASH_RE = re.compile(r"^[0-9a-f]{64}$")
MAX_NAME, MAX_DESCRIPTION = 80, 600
MAX_SCAN_BYTES = 2 * 2**20
ACTIONS = ("archive", "restore", "delete")
REASON_LABEL = {"bundled": "bundled, read-only", "model": "used by a trained model", "job": "named by a queued or running job", "config": "named by a saved training configuration",
                "not_found": "not found", "not_applicable": "not applicable", "occupied": "name in use", "missing": "files missing", "unreadable": "unreadable"}


class CapsetError(skills_mod.SkillError):
    pass


def _now_iso():
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def _clean(text, limit):
    text = re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", "", str(text or "")).strip()
    return text[:limit]


def _reason(code, text, source=None):
    return {"code": code, "label": REASON_LABEL.get(code, code), "text": text, "source": source}


class CapabilitySets:
    """One view of the capability sets under runs/ (build a new one per request)."""

    def __init__(self, runs_dir=None, jobs=None, jobs_checked=True, config_dirs=None, tool="lab"):
        self.runs_dir = os.path.abspath(runs_dir or L.RUNS_DIR)
        self.jobs = [j for j in (jobs or []) if j.get("status") in ("queued", "running")]
        self.jobs_checked = jobs_checked
        self.config_dirs = [d for d in (config_dirs if config_dirs is not None else [os.path.join(ROOT, "configs")]) if d]
        self.tool = tool
        self.cat = skills_mod.Catalogue(self.runs_dir)
        self.archive_root = os.path.join(self.runs_dir, "_archive", "workspace")
        self.sets_archive = os.path.join(self.archive_root, *ARCHIVE_SUB)
        self._refs = None

    # ---- paths
    def rel(self, path):
        return W.posix(os.path.relpath(path, self.runs_dir))

    def abs(self, rel):
        return self._inside(os.path.join(self.runs_dir, *str(rel).replace("\\", "/").split("/")))

    def _inside(self, p):
        p = os.path.abspath(p)
        if not W._inside(p, self.runs_dir) or W._norm(p) == W._norm(self.runs_dir):
            raise CapsetError(f"{p!r} is outside the runs folder", 400)
        return p

    # ---- names (a sidecar next to the Lab's other settings; never inside a manifest)
    def names_path(self):
        return os.path.join(self.runs_dir, *NAMES_FILE)

    def names(self):
        try:
            with open(self.names_path(), encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError):
            return {}
        sets = data.get("sets") if isinstance(data, dict) else None
        return {h: v for h, v in (sets or {}).items() if HASH_RE.match(str(h)) and isinstance(v, dict)}

    def set_meta(self, manifest_hash, name, description):
        """Set (or clear, with empty text) the display name and description of a capability set. Only the sidecar changes."""
        if not HASH_RE.match(str(manifest_hash or "")):
            raise CapsetError("manifest_hash must be a 64-character hexadecimal hash", 400)
        known = {r["manifest_hash"] for r in self.cat.manifests()["manifests"]} | {i.get("manifest_hash") for a in self._archive_records() for i in a["items"]}
        if manifest_hash not in known:
            raise CapsetError(f"no capability set with hash {manifest_hash[:16]}… in this workspace", 404)
        name, description = _clean(name, MAX_NAME), _clean(description, MAX_DESCRIPTION)
        data = self.names()
        if name or description:
            data[manifest_hash] = {"name": name, "description": description, "updated": _now_iso()}
        else:
            data.pop(manifest_hash, None)
        path = self.names_path()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f"{path}.tmp{os.getpid()}"
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            json.dump({"format": FORMAT_NAMES, "sets": data}, f, indent=1, sort_keys=True)
        os.replace(tmp, path)
        return {"manifest_hash": manifest_hash, "name": name, "description": description}

    @staticmethod
    def default_name(skills, manifest_hash):
        names = [s.get("name") or s.get("skill_id") for s in skills if s.get("name") or s.get("skill_id")]
        body = ", ".join(map(str, names[:3])) + (f" +{len(names) - 3}" if len(names) > 3 else "") if names else "no skills"
        return f"{body} · {str(manifest_hash or '?')[:8]}"

    # ---- references: models, queued jobs and configurations that name a set
    def references(self):
        if self._refs is not None:
            return self._refs
        by_hash, by_file = {}, {}
        for x in self.cat._hybrid_experiments():
            h = x.get("hybrid") or {}
            ref = {"id": x["id"], "name": x["name"], "display_name": x.get("display_name") or x["name"], "source": x["source"], "status": x.get("status"), "enabled": h.get("enabled")}
            if h.get("manifest_hash"):
                by_hash.setdefault(h["manifest_hash"], []).append(ref)
            elif h.get("manifest"):
                by_file.setdefault(os.path.basename(str(h["manifest"]).replace("\\", "/")), []).append(ref)
        blobs = [(j, json.dumps([j.get("command"), j.get("args"), j.get("info")], default=str)) for j in self.jobs]
        cfg_files = []
        for base in self.config_dirs:
            for d, dirs, names in os.walk(base):
                dirs[:] = [x for x in dirs if not x.startswith(".") and x not in ("__pycache__", "node_modules")]
                cfg_files.extend(os.path.join(d, n) for n in names if n.endswith((".json", ".toml")))
        texts = []
        for p in cfg_files:
            try:
                if os.path.getsize(p) > MAX_SCAN_BYTES:
                    continue
                with open(p, encoding="utf-8", errors="replace") as f:
                    texts.append((p, f.read()))
            except OSError:
                continue
        self._refs = {"by_hash": by_hash, "by_file": by_file, "blobs": blobs, "texts": texts}
        return self._refs

    def used_by(self, manifest_hash, filename):
        r = self.references()
        models = list(r["by_hash"].get(manifest_hash, [])) + list(r["by_file"].get(filename, []))
        jobs = [{"kind": j.get("kind"), "name": j.get("name"), "status": j.get("status")} for j, blob in r["blobs"]
                if (manifest_hash and manifest_hash in blob) or (filename and filename in blob)]
        configs = []
        for p, text in r["texts"]:
            if (manifest_hash and manifest_hash in text) or (filename and filename in text):
                configs.append(W.posix(os.path.relpath(p, ROOT)) if W._inside(p, ROOT) else W.posix(p))
        return {"models": models, "jobs": jobs, "configs": configs}

    @staticmethod
    def reasons_of(used):
        out = []
        for m in used["models"]:
            out.append(_reason("model", f"the {m['source']} model {m['name']} was trained with this set; it needs the set to be replayed, evaluated or retrained", m["id"]))
        for j in used["jobs"]:
            out.append(_reason("job", f"{j['status']} Lab {j['kind']} job {j['name']}"))
        for c in used["configs"]:
            out.append(_reason("config", f"a training configuration that names this set: {c}", c))
        return out

    # ---- listing
    def _integrity(self, path, data):
        """[(check, ok, text)] about the manifest file itself. Nothing is repaired."""
        from skillforge.skills.library import verify_manifest
        out = []
        declared = data.get("manifest_hash")
        try:
            verify_manifest(data)
            out.append(("hash", True, "the recorded manifest hash matches the manifest's contents; action indices are contiguous"))
        except Exception as e:                                           # RegistrationError, KeyError, TypeError on a damaged manifest
            out.append(("hash", False, f"{type(e).__name__}: {e}"))
        name_ok = skills_mod.manifest_name_ok(os.path.basename(path), data)
        explicit = name_ok and not os.path.basename(path)[:-5].endswith(str(declared))
        out.append(("file name", name_ok, ("the explicit mixed-manifest file name (its hash is verified against its contents above)" if explicit else "the file name ends with the manifest hash")
                    if name_ok else "the file name does not end with the recorded manifest hash"))
        n_prim, size, skills = data.get("n_primitive"), data.get("action_space_size"), data.get("skills") or []
        out.append(("action space", isinstance(n_prim, int) and size == n_prim + len(skills), f"{size} actions = {n_prim} primitive + {len(skills)} skill(s)"
                    if isinstance(n_prim, int) and size == n_prim + len(skills) else f"action_space_size {size} does not equal n_primitive {n_prim} + {len(skills)} skill(s)"))
        return out

    def _row(self, m, names):
        path = self.cat._abs(m["file"])
        data, _ = skills_mod.rj(path)
        data = data if isinstance(data, dict) else {}
        h = m.get("manifest_hash")
        fname = os.path.basename(m["file"])
        used = self.used_by(h, fname)
        checks = self._integrity(path, data) if data else [("file", False, "the manifest could not be read")]
        meta = names.get(h) or {}
        from skillforge.skills.api import API_VERSION
        reasons = self.reasons_of(used)
        in_use = bool(reasons)
        bundled = bool(m.get("bundled"))
        if bundled:                                       # tracked in the repository: the Lab never archives, deletes or edits it
            reasons.append(_reason("bundled", "a bundled capability set (tracked in capabilities/); it is read-only in the Lab"))
        versions = [f"{s.get('skill_id')}@v{s.get('version')}" for s in m["skills"]]
        try:
            size = os.path.getsize(path)
        except OSError:
            size = None
        return {"id": m["id"], "file": m["file"], "library": m["library"], "manifest_hash": h, "name": meta.get("name") or self.default_name(m["skills"], h),
                "custom_name": bool(meta.get("name")), "description": meta.get("description") or "", "production": m.get("production") is True, "tier": m.get("tier"),
                "skills": m["skills"], "skill_count": len(m["skills"]), "versions": versions, "action_space_size": m.get("action_space_size"), "api_version": m.get("api_version"),
                "api_compatible": str(m.get("api_version")) == str(API_VERSION), "current_api_version": API_VERSION,
                "environment": {"id": "pacman", "label": L.ENVIRONMENTS["pacman"]["label"], "source": "assumed: manifests do not record an environment"},
                "used": used, "in_use": in_use, "bundled": bundled, "protected": bool(reasons), "reasons": reasons,
                "integrity": {"ok": all(c[1] for c in checks), "checks": [{"check": a, "ok": b, "text": c} for a, b, c in checks]}, "bytes": size,
                "created": W._mtime(path)}

    def listing(self):
        names = self.names()
        rows = [self._row(m, names) for m in self.cat.manifests()["manifests"]]
        rows.sort(key=lambda r: (r["name"].lower(), r["id"]))
        arch = self.archived()
        return {"sets": rows, "counts": {"sets": len(rows), "in_use": sum(r["in_use"] for r in rows), "production": sum(r["production"] for r in rows),
                                          "archived": arch["archived_items"]},
                "jobs_checked": self.jobs_checked, "problems": self.cat.problems[:30],
                "note": "A capability set is a frozen list of exact skill versions. Its file never changes; changing the skills or their order makes a new set."}

    def find(self, man_id):
        names = self.names()
        m = next((x for x in self.cat.manifests()["manifests"] if x["id"] == man_id), None)
        if m is None:
            raise CapsetError(f"no capability set {man_id!r}", 404)
        return self._row(m, names)

    def detail(self, man_id):
        row = self.find(man_id)
        d = self.cat.manifest(man_id)
        path = self.cat._abs(row["file"])
        try:
            with open(path, "rb") as f:
                file_sha = hashlib.sha256(f.read()).hexdigest()
        except OSError:
            file_sha = None
        checks = list(row["integrity"]["checks"])
        for s in d["skills"]:
            checks.append({"check": f"{s['skill_id']}@v{s['version']}", "ok": str(s["check"]).startswith("verified"), "text": s["check"]})
        d.update({k: row[k] for k in ("name", "custom_name", "description", "used", "in_use", "bundled", "reasons", "api_compatible", "current_api_version", "versions", "skill_count", "tier", "bytes")})
        d["environment"] = row["environment"]
        d["integrity"] = {"ok": all(c["ok"] for c in checks), "checks": checks}
        d["file_sha256"] = file_sha
        d["models"] = row["used"]["models"]
        d["training_url"] = f"/experiments.html?manifest={urllib.parse.quote(d['id'], safe='')}" + ("" if d.get("production") else "&allow_non_production=1")
        d["immutable"] = "This set is frozen: its file is named after its own hash and is never edited. A different skill version or action order is a new set (Skill Library: Create capability set)."
        d["note"] = d["immutable"]
        return d

    # ---- archives (reversible)
    def _archive_records(self):
        out = []
        if not os.path.isdir(self.sets_archive):
            return out
        for n in sorted(os.listdir(self.sets_archive)):
            p = os.path.join(self.sets_archive, n, "archive.json")
            if not ARCHIVE_ID_RE.match(n) or not os.path.isfile(p):
                continue
            try:
                with open(p, encoding="utf-8") as f:
                    a = json.load(f)
            except (OSError, ValueError):
                continue
            if isinstance(a, dict) and a.get("format") == FORMAT_ARCHIVE and a.get("archive_id") == n:
                out.append(a)
        return out

    def archived(self):
        names = self.names()
        out, count, total = [], 0, 0
        for a in sorted(self._archive_records(), key=lambda x: x.get("created_ts") or 0, reverse=True):
            items = []
            for it in a["items"]:
                stored = os.path.join(self.sets_archive, a["archive_id"], *it["stored"].split("/"))
                present = os.path.isfile(stored)
                fname = os.path.basename(it["original"])
                used = self.used_by(it.get("manifest_hash"), fname) if it.get("status") == "archived" else {"models": [], "jobs": [], "configs": []}
                if it.get("status") == "archived":
                    count += 1
                    total += it.get("bytes") or 0
                meta = names.get(it.get("manifest_hash")) or {}
                items.append({k: v for k, v in it.items() if not k.startswith("_")} | {"id": f"carch:{a['archive_id']}:{it['n']}", "present": present,
                                                                                       "name": meta.get("name") or it.get("name"), "description": meta.get("description") or it.get("description") or "",
                                                                                       "used": used, "in_use": bool(self.reasons_of(used))})
            out.append({k: v for k, v in a.items() if k != "items"} | {"id": f"carch:{a['archive_id']}", "items": items})
        return {"archives": out, "archived_items": count, "bytes": total}

    # ---- plans
    def _resolve(self, action, ids):
        live_rows = {r["id"]: r for r in (self._row(m, self.names()) for m in self.cat.manifests()["manifests"])}
        records = {a["archive_id"]: a for a in self._archive_records()}
        live, archived, skipped = [], [], []
        for i in ids:
            if i.startswith("carch:"):
                parts = i.split(":")
                a = records.get(parts[1]) if len(parts) > 1 else None
                if a is None:
                    skipped.append({"id": i, "reasons": [_reason("not_found", "no such archive")]})
                    continue
                if action == "archive":
                    skipped.append({"id": i, "reasons": [_reason("not_applicable", "already archived")]})
                    continue
                items = a["items"] if len(parts) == 2 else [x for x in a["items"] if str(x["n"]) == parts[2]]
                if not items:
                    skipped.append({"id": i, "reasons": [_reason("not_found", "no such archive item")]})
                archived += [(a, it) for it in items if it.get("status") == "archived"]
                continue
            row = live_rows.get(i)
            if row is None:
                skipped.append({"id": i, "reasons": [_reason("not_found", "not in the workspace (already archived, deleted or never there)")]})
            elif action == "restore":
                skipped.append({"id": i, "name": row["name"], "reasons": [_reason("not_applicable", "not archived")]})
            else:
                live.append(row)
        seen, uniq = set(), []
        for a, it in archived:
            if (a["archive_id"], it["n"]) not in seen:
                seen.add((a["archive_id"], it["n"]))
                uniq.append((a, it))
        return live, uniq, skipped

    def preview(self, action, selection):
        if action not in ACTIONS:
            raise CapsetError(f"action must be one of {', '.join(ACTIONS)}", 400)
        ids = list(dict.fromkeys(str(x) for x in (selection or {}).get("ids") or []))
        live, archived, skipped = self._resolve(action, ids)
        targets, warnings = [], []
        if not self.jobs_checked:
            warnings.append("The Lab's job queues could not be read, so queued and running jobs were not checked.")
        for r in live:
            if r["reasons"]:
                skipped.append({"id": r["id"], "name": r["name"], "status": "production" if r["production"] else "non-production", "reasons": r["reasons"]})
                continue
            path = self.cat._abs(r["file"])
            targets.append({"id": r["id"], "kind": "capability set", "label": r["name"], "status": "production" if r["production"] else "non-production", "origin": r["library"],
                            "path": r["file"], "manifest_hash": r["manifest_hash"], "files": 1, "bytes": r["bytes"] or 0, "entries": r["skill_count"],
                            "_files": [(r["file"], r["bytes"] or 0, r["created"] or 0)], "_abs": path})
        for a, it in archived:
            stored = os.path.join(self.sets_archive, a["archive_id"], *it["stored"].split("/"))
            tid = f"carch:{a['archive_id']}:{it['n']}"
            if action == "restore":
                if os.path.lexists(self.abs(it["original"])):
                    skipped.append({"id": tid, "name": it.get("name") or it["label"], "reasons": [_reason("occupied", f"runs/{it['original']} exists again; move it away first")]})
                    continue
                if not os.path.isdir(os.path.dirname(self.abs(it["original"]))):
                    skipped.append({"id": tid, "name": it.get("name") or it["label"], "reasons": [_reason("missing", "its library folder is no longer in the workspace")]})
                    continue
            if action == "delete":
                reasons = self.reasons_of(self.used_by(it.get("manifest_hash"), os.path.basename(it["original"])))
                if reasons:
                    skipped.append({"id": tid, "name": it.get("name") or it["label"], "reasons": reasons})
                    continue
            if not os.path.isfile(stored):
                skipped.append({"id": tid, "name": it.get("name") or it["label"], "reasons": [_reason("missing", "the archived file is missing")]})
                continue
            targets.append({"id": tid, "kind": "capability set", "label": it.get("name") or it["label"], "status": it.get("production") and "production" or "non-production",
                            "origin": it.get("library"), "path": it["original"], "archive_id": a["archive_id"], "manifest_hash": it.get("manifest_hash"), "files": 1, "bytes": it.get("bytes") or 0,
                            "entries": it.get("skills") or 0, "_files": [(it["stored"], it.get("bytes") or 0, 0)], "_abs": stored})
        files = [f for t in targets for f in t["_files"]]
        sig = [(t["id"], t["path"], t["bytes"]) for t in targets]
        plan_id = hashlib.sha256(json.dumps(["capsets", action, sorted(sig)]).encode()).hexdigest()[:24]
        by_status = {}
        for t in targets:
            by_status[t["status"]] = by_status.get(t["status"], 0) + 1
        if action == "delete" and targets:
            warnings.append("Permanent deletion cannot be undone. Archive instead if you may want these back. No model, running job or saved configuration names these sets.")
        out = {"action": action, "plan_id": plan_id if targets else None, "selected": len(ids),
               "targets": [{k: v for k, v in t.items() if not k.startswith("_")} for t in targets], "skipped": skipped,
               "counts": {"targets": len(targets), "skipped": len(skipped), "files": len(files), "bytes": sum(f[1] for f in files),
                          "by_kind": {"capability set": len(targets)} if targets else {}, "by_status": by_status, "entries": sum(t["entries"] or 0 for t in targets)},
               "files": [{"path": f"runs/{f[0]}" if not f[0].startswith("files/") else f"runs/_archive/workspace/capability_sets/<archive>/{f[0]}", "bytes": f[1]} for f in files], "files_total": len(files),
               "warnings": warnings,
               "destination": {"archive": "runs/_archive/workspace/capability_sets/<new archive id>/files/<original path>", "restore": "the original paths under runs/",
                               "delete": "removed permanently; recorded in runs/_archive/workspace/capability_sets/" + DELETION_LOG}[action],
               "confirm_phrase": f"DELETE {len(targets)}" if action == "delete" and targets else None}
        return out

    @staticmethod
    def _check_plan(plan, plan_id):
        if not plan["targets"]:
            raise CapsetError("nothing to do: every selected set is in use, missing or not applicable (see the preview)", 400)
        if not plan_id:
            raise CapsetError("plan_id is required: preview the change first and apply exactly that preview", 400)
        if plan_id != plan["plan_id"]:
            raise CapsetError("the workspace changed since the preview (a different file, size or reference); preview again", 409)

    def _write_record(self, a):
        clean = {k: v for k, v in a.items() if not k.startswith("_")}
        path = os.path.join(self.sets_archive, a["archive_id"], "archive.json")
        tmp = f"{path}.tmp{os.getpid()}"
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            json.dump(clean, f, indent=1, sort_keys=True)
        os.replace(tmp, path)

    def _locked(self):
        os.makedirs(self.archive_root, exist_ok=True)
        return W._Lock(self.archive_root)

    def archive(self, selection, plan_id, note=""):
        with self._locked():
            self._refs = None
            ids = list((selection or {}).get("ids") or [])
            plan = self.preview("archive", {"ids": ids})
            self._check_plan(plan, plan_id)
            live, _, _ = self._resolve("archive", ids)
            want = {t["id"]: t for t in plan["targets"]}
            rows = [r for r in live if r["id"] in want]
            aid = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
            adir = os.path.join(self.sets_archive, aid)
            os.makedirs(adir)
            items = [{"n": n, "id": r["id"], "label": r["name"], "name": r["name"] if r["custom_name"] else None, "description": r["description"], "original": r["file"], "stored": f"files/{r['file']}",
                      "manifest_hash": r["manifest_hash"], "library": r["library"], "production": r["production"], "skills": r["skill_count"], "bytes": r["bytes"] or 0, "status": "pending"}
                     for n, r in enumerate(rows, 1)]
            record = {"format": FORMAT_ARCHIVE, "archive_id": aid, "created": _now_iso(), "created_ts": time.time(), "tool": self.tool, "note": str(note or "")[:500], "plan_id": plan_id,
                      "status": "in_progress", "items": items}
            self._write_record(record)
            moved = []
            try:
                for it in items:
                    src, dst = self.abs(it["original"]), os.path.join(adir, *it["stored"].split("/"))
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    os.replace(src, dst)
                    it["status"], it["archived_at"] = "archived", _now_iso()
                    moved.append(it)
            except OSError as e:
                for it in reversed(moved):
                    try:
                        os.replace(os.path.join(adir, *it["stored"].split("/")), self.abs(it["original"]))
                        it["status"] = "rolled_back"
                    except OSError:
                        pass
                record["status"], record["error"] = "failed", f"{type(e).__name__}: {e}"
                self._write_record(record)
                raise CapsetError(f"archiving stopped: {e}; every set already moved was put back", 500)
            record["status"] = "archived"
            self._write_record(record)
            return {"archive_id": aid, "items": len(items), "bytes": sum(i["bytes"] for i in items), "files": len(items), "archive": self.rel(adir), "skipped": len(plan["skipped"])}

    def restore(self, selection, plan_id):
        with self._locked():
            ids = list((selection or {}).get("ids") or [])
            plan = self.preview("restore", {"ids": ids})
            self._check_plan(plan, plan_id)
            records = {a["archive_id"]: a for a in self._archive_records()}
            done = []
            try:
                for t in plan["targets"]:
                    a = records[t["archive_id"]]
                    it = next(x for x in a["items"] if f"carch:{a['archive_id']}:{x['n']}" == t["id"])
                    src, dst = os.path.join(self.sets_archive, a["archive_id"], *it["stored"].split("/")), self.abs(it["original"])
                    os.replace(src, dst)
                    done.append((a, it, src, dst))
            except OSError as e:
                for a, it, src, dst in reversed(done):
                    try:
                        os.replace(dst, src)
                    except OSError:
                        pass
                raise CapsetError(f"restoring stopped: {e}; the sets already moved back were returned to the archive", 500)
            for a, it, _, _ in done:
                it["status"], it["restored_at"] = "restored", _now_iso()
            for a in {id(a): a for a, _, _, _ in done}.values():
                if all(x.get("status") != "archived" for x in a["items"]):
                    a["status"] = "closed"
                self._write_record(a)
            return {"restored": [{"id": f"carch:{a['archive_id']}:{it['n']}", "path": f"runs/{it['original']}"} for a, it, _, _ in done]}

    def delete(self, selection, plan_id, confirm):
        with self._locked():
            ids = list((selection or {}).get("ids") or [])
            plan = self.preview("delete", {"ids": ids})
            self._check_plan(plan, plan_id)
            if str(confirm or "").strip() != plan["confirm_phrase"]:
                raise CapsetError(f"type {plan['confirm_phrase']!r} to confirm the permanent deletion", 400)
            records = {a["archive_id"]: a for a in self._archive_records()}
            live, _, _ = self._resolve("delete", ids)
            rows = {r["id"]: r for r in live}
            log, touched = [], {}
            for t in plan["targets"]:
                entry = {"id": t["id"], "kind": "capability set", "path": t["path"], "label": t["label"], "manifest_hash": t.get("manifest_hash"), "bytes": t["bytes"]}
                if t["id"].startswith("carch:"):
                    a = records[t["archive_id"]]
                    it = next(x for x in a["items"] if f"carch:{a['archive_id']}:{x['n']}" == t["id"])
                    target = os.path.join(self.sets_archive, a["archive_id"], *it["stored"].split("/"))
                else:
                    target = self.cat._abs(rows[t["id"]]["file"])
                try:
                    self._inside(target)
                    os.remove(target)
                    entry["result"] = "deleted"
                    if t["id"].startswith("carch:"):
                        it["status"], it["deleted_at"] = "deleted", _now_iso()
                        touched[a["archive_id"]] = a
                except (OSError, CapsetError) as e:
                    entry.update(result="failed", error=f"{type(e).__name__}: {e}")
                log.append(entry)
            for a in touched.values():
                if all(x.get("status") != "archived" for x in a["items"]):
                    a["status"] = "closed"
                self._write_record(a)
            os.makedirs(self.sets_archive, exist_ok=True)
            with open(os.path.join(self.sets_archive, DELETION_LOG), "a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps({"format": FORMAT_DELETION, "time": _now_iso(), "tool": self.tool, "plan_id": plan_id, "items": log}, sort_keys=True) + "\n")
            return {"deleted": sum(1 for x in log if x["result"] == "deleted"), "failed": [x for x in log if x["result"] != "deleted"],
                    "bytes": sum(x["bytes"] for x in log if x["result"] == "deleted"), "log": f"runs/_archive/workspace/capability_sets/{DELETION_LOG}"}


def display_names(runs_dir=None):
    """{manifest_hash: custom name} for the training form's capability-set picker."""
    return {h: v.get("name") for h, v in CapabilitySets(runs_dir).names().items() if v.get("name")}
