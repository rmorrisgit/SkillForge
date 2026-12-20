"""SkillForge workspace management: inventory, protection, reversible archiving, confirmed permanent deletion and fresh libraries for the
discovery history under runs/ (the Lab's /api/workspace/* and `python -m lab.workspace`).

What can be acted on (everything else is never touched):
    run:<path>             a discovery run directory (run.json + candidates/), path relative to runs/
    cand:<run>:<name>      one candidate of a discovery run (the Skill Catalogue's id)
    imp:<name>             an imported, inert skill package (runs/_library/skills/<name>)
    arch:<id>[:<n>]        an archive made here, or one item of it (restore, or permanent deletion)
Registered capability versions (lib:...) are listed so a selection can name them, and are always protected. Training runs, models,
replays, libraries, manifests, protocols, ledgers, configs, knowledge and docs are never targets; they are read to find dependencies.

Protection (computed from the files on every preview and again when the change is applied):
    registered      every registered capability version, including human references and diagnostic controls
    provenance      the discovery run (and its candidates) a registered version came from: provenance.run_id, discovery_run_dir,
                    screening_run_dir, candidate_dir, confirmed_by_report, lineage.refinement_run / base_candidate
    pinned          a candidate or package whose source sha256 appears in a manifest, a library record, a trained model's metadata,
                    a replay, a diagnostic result or any other record outside discovery runs
    referenced      a discovery run whose id or path is named by a config, knowledge bundle, document, protocol, ledger, evidence file,
                    training run, diagnostic result, library record or another discovery run's run.json/result.json
    active          named by a queued or running Lab job, written within the last 30 minutes without a result.json, or inside a
                    library whose lock is held
A candidate inside a protected run is protected with it (the run is one piece of evidence). A reference from a file that is itself part
of the selection does not count (two runs that only cite each other can go together).

Archiving moves the selection to runs/_archive/workspace/<archive_id>/files/<original path> and writes archive.json (what, where from,
sizes and the catalogue rows at archive time). The Skill Catalogue, the Discovery page and the Skill Library's Libraries skip runs/_archive, so
archived items disappear from them and are listed separately; restoring moves them back to exactly where they were. Archiving never
deletes. Permanent deletion is a separate operation: it needs the plan id of a preview of exactly the same files and the typed phrase
"DELETE <n>", and every deletion is recorded in runs/_archive/workspace/deletions.jsonl. Standard library only."""
import argparse
import datetime
import hashlib
import json
import os
import re
import shutil
import stat
import sys
import time
import urllib.error
import urllib.request
import uuid

LAB_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(LAB_DIR)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from lab import library as L                                       # noqa: E402
from lab import skills as skills_mod                               # noqa: E402

RUNS_DIR = L.RUNS_DIR
FORMAT_ARCHIVE = "skillforge-workspace-archive/1"
FORMAT_DELETION = "skillforge-workspace-deletion/1"
ARCHIVE_DIR = ("_archive", "workspace")
DELETION_LOG = "deletions.jsonl"
LOCK_NAME = "workspace.lock"
ACTIVE_WINDOW_S = 1800
MAX_PATH = 259                                                     # Windows MAX_PATH without the long-path prefix
MAX_SCAN_BYTES = 16 * 2**20
MAX_FILES_SHOWN = 400
STAMP_RE = re.compile(r"(?<![0-9])\d{8}-\d{6}-[0-9a-f]{6}(?![0-9a-f])")
SHA_RE = re.compile(r"(?<![0-9a-f])[0-9a-f]{64}(?![0-9a-f])")
ARCHIVE_ID_RE = re.compile(r"^\d{8}-\d{6}-[0-9a-f]{6}$")
LIBRARY_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
ACTIONS = ("archive", "restore", "delete")
VIEW_FILE = ("_lab", "workspace_view.json")                       # what the active workspace hides and focuses on (no evidence is moved)
FORMAT_VIEW = "skillforge-workspace-view/1"
HIDEABLE = ("run", "candidate", "imported")
QUEUES = ("train", "replay", "evaluate", "discovery", "heatmap", "games")
FINISHED = ("done", "failed", "stopped")
DEFAULT_LAB = "http://127.0.0.1:8002"
# runs/ walk for references: directories that hold no dependency records (or are scanned on their own), files that are logs or caches
SCAN_SKIP_DIRS = {"candidates", "checkpoints", "monitor", "replays", "heatmaps", "objectives", "node_modules", "__pycache__", ".git", "_archive", "_logs", "_source_snapshots"}
SCAN_SKIP_FILES = {"llm_calls.json", "llm_calls.jsonl", "events.jsonl", "attempts.jsonl", "progress.csv", "library.lock", LOCK_NAME}
SCAN_EXT = (".json", ".jsonl", ".md", ".txt", ".toml")
REASON_LABEL = {"registered": "registered capability version", "human_reference": "human reference", "diagnostic": "diagnostic control",
                "provenance": "capability provenance", "pinned": "source used elsewhere", "referenced": "referenced by a record",
                "active": "active", "inherited": "part of a protected run", "path_length": "path too long", "not_found": "not found",
                "not_applicable": "not applicable", "occupied": "destination occupied", "missing": "parent missing"}


class WorkspaceError(L.LibraryError):
    pass


def _now_iso():
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def posix(p):
    return p.replace(os.sep, "/")


def _norm(p):
    return os.path.normcase(os.path.abspath(p))


def _inside(path, base):
    """path is base or below it (both absolute)."""
    a, b = _norm(path), _norm(base)
    return a == b or a.startswith(b.rstrip("\\/") + os.sep)


def du(path):
    """(files, bytes, newest mtime) of a file or directory tree; unreadable parts count as nothing."""
    files = size = 0
    newest = 0.0
    stack = [path]
    while stack:
        p = stack.pop()
        try:
            st = os.stat(p, follow_symlinks=False)
        except OSError:
            continue
        if stat.S_ISDIR(st.st_mode):
            try:
                with os.scandir(p) as it:
                    stack.extend(e.path for e in it)
            except OSError:
                pass
        else:
            files += 1
            size += st.st_size
            newest = max(newest, st.st_mtime)
    return files, size, newest


def list_files(path, base):
    """Every file below path as (path relative to base, bytes, mtime), sorted."""
    out = []
    if os.path.isfile(path):
        st = os.stat(path)
        return [(posix(os.path.relpath(path, base)), st.st_size, st.st_mtime)]
    for d, dirs, names in os.walk(path):
        dirs.sort()
        for n in sorted(names):
            p = os.path.join(d, n)
            try:
                st = os.stat(p, follow_symlinks=False)
            except OSError:
                continue
            out.append((posix(os.path.relpath(p, base)), st.st_size, st.st_mtime))
    return out


def _stamp_time(run_id):
    m = re.match(r"^(\d{8})-(\d{6})", str(run_id or ""))
    if m:
        try:
            return datetime.datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S").timestamp()
        except ValueError:
            return None
    return None


def _iso_time(text):
    try:
        return datetime.datetime.fromisoformat(str(text).replace("Z", "+00:00")).timestamp()
    except (TypeError, ValueError):
        return None


def _mtime(path):
    try:
        return os.stat(path).st_mtime
    except OSError:
        return None


def _write_json(path, obj):
    from skillforge.skills.library import _write_atomic
    _write_atomic(path, json.dumps(obj, indent=1, sort_keys=False))


def _force_remove(func, path, _exc):
    try:
        os.chmod(path, stat.S_IWRITE)
        func(path)
    except OSError:
        raise


def _rmtree(path):
    if os.path.isdir(path) and not os.path.islink(path):
        if sys.version_info >= (3, 12):
            shutil.rmtree(path, onexc=_force_remove)
        else:
            shutil.rmtree(path, onerror=_force_remove)
    elif os.path.lexists(path):
        os.chmod(path, stat.S_IWRITE)
        os.remove(path)


# per-file token cache of the reference scan: path -> ((mtime, size, names_key), stamps, shas, names_found)
_SCAN_CACHE = {}


def _scan_tokens(path, names):
    try:
        st = os.stat(path)
    except OSError:
        return set(), set(), set()
    key = (st.st_mtime, st.st_size, names)
    hit = _SCAN_CACHE.get(path)
    if hit and hit[0] == key:
        return hit[1], hit[2], hit[3]
    if st.st_size > MAX_SCAN_BYTES:
        out = (set(), set(), set())
    else:
        try:
            with open(path, "rb") as f:
                text = f.read().decode("utf-8", errors="replace")
        except OSError:
            text = ""
        low = text.lower()
        out = (set(STAMP_RE.findall(text)), set(SHA_RE.findall(low)), {n for n in names if n in text})
    _SCAN_CACHE[path] = (key, *out)
    return out


class _Lock:
    """The workspace lock (the library lock's O_EXCL file and stale-lock rules, under runs/_archive/workspace)."""

    def __init__(self, root):
        from skillforge.skills.library import LibraryLock
        self.lock = LibraryLock(root, timeout=10)
        self.lock.path = os.path.join(self.lock.root, LOCK_NAME)

    def __enter__(self):
        self.lock.__enter__()
        return self

    def __exit__(self, *exc):
        return self.lock.__exit__(*exc)


class Workspace:
    """One view of runs/ (build a new one per request: nothing is cached between calls except file tokens).
    jobs: the Lab's queued and running jobs ([{kind, name, status, command, args, info}]); jobs_checked False when they could not be read."""

    def __init__(self, runs_dir=None, jobs=None, jobs_checked=True, root=None, replay_dirs=None, tool="lab"):
        self.runs_dir = os.path.abspath(runs_dir or RUNS_DIR)
        self.root = os.path.abspath(root or ROOT)
        self.jobs = [j for j in (jobs or []) if j.get("status") in ("queued", "running")]
        self.jobs_checked = jobs_checked
        self.tool = tool
        self.archive_root = os.path.join(self.runs_dir, *ARCHIVE_DIR)
        self.replay_dirs = replay_dirs if replay_dirs is not None else [os.path.join(self.root, "pacman_gym", "web", "replays")]
        self.cat = skills_mod.Catalogue(self.runs_dir)
        self._inv = None

    # ---- paths
    def rel(self, path):
        return posix(os.path.relpath(path, self.runs_dir))

    def abs(self, rel):
        p = os.path.abspath(os.path.join(self.runs_dir, *str(rel).replace("\\", "/").split("/")))
        if not _inside(p, self.runs_dir) or _norm(p) == _norm(self.runs_dir):
            raise WorkspaceError(f"{rel!r} is outside the runs folder", 400)
        return p

    def shown(self, path):
        """A path for people: repository-relative when it is inside the repository."""
        return posix(os.path.relpath(path, self.root)) if _inside(path, self.root) else posix(path)

    # ---- inventory and protection
    def inventory(self):
        if self._inv is not None:
            return self._inv
        cat = self.cat
        scan = cat.scan()
        entries = cat.entries()
        now = time.time()
        runs, by_id, by_dir = {}, {}, {}
        for d in scan["runs"]:
            info = cat.run_info(d)
            run_json, _ = skills_mod.rj(os.path.join(d, "run.json"))
            run_json = run_json if isinstance(run_json, dict) else {}
            files, size, newest = du(d)
            events = _mtime(os.path.join(d, "events.jsonl")) or _mtime(os.path.join(d, "run.json"))
            parent = os.path.dirname(d)
            library = self.rel(os.path.dirname(parent)) if os.path.basename(parent) == "discovery" and os.path.isfile(os.path.join(os.path.dirname(parent), "library.json")) else None
            if library is None and isinstance(run_json.get("library"), str) and _inside(run_json["library"], self.runs_dir):
                library = self.rel(run_json["library"])
            row = {"id": f"run:{info['rel']}", "kind": "run", "path": info["rel"], "run_id": info["run_id"], "library": library, "origin": info["origin"],
                   "status": info["status"] or ("in progress or interrupted" if not info["complete"] else "unknown"), "finished": info["complete"],
                   "capability_kind": info["capability_kind"], "model": info["model"], "knowledge": info["knowledge"], "search": info["search"], "imported": info["imported"],
                   "created": _stamp_time(info["run_id"]) or _iso_time(run_json.get("started")) or _mtime(os.path.join(d, "run.json")), "updated": events,
                   "files": files, "bytes": size, "candidates": 0, "by_status": {}, "protected": False, "reasons": [], "_dir": d, "_newest": newest}
            runs[row["id"]] = row
            by_id.setdefault(info["run_id"], row)
            by_dir[_norm(d)] = row
        rows = {}
        for e in entries:
            d = e.get("_dir")
            files, size, newest = du(d) if d else (0, 0, 0)
            if e["kind"] == "candidate":
                created = _mtime(os.path.join(d, "candidate.json")) or _mtime(d)
            elif e["kind"] == "library":
                created = _mtime(os.path.join(d, "record.json"))
            else:
                created = _iso_time((e.get("imported") or {}).get("at")) or _mtime(d)
            run = runs.get(f"run:{e['run']}") if e.get("run") else None
            row = {"id": e["id"], "kind": e["kind"], "name": e["name"], "status": e["status"], "origin": e["origin"], "run_id": e.get("run_id"), "run": e.get("run"),
                   "library": e.get("library") or (run or {}).get("library"), "sha256": e.get("sha256"), "skill_id": e.get("skill_id"), "version": e.get("version"),
                   "skill_class": e.get("skill_class"), "objective": (e.get("objective") or {}).get("name"), "model": e.get("model"), "capability_kind": e.get("capability_kind"),
                   "path": self.rel(d) if d else None, "created": created, "files": files, "bytes": size, "protected": False, "reasons": [], "_dir": d, "_newest": newest}
            rows[e["id"]] = row
            if run is not None and e["kind"] == "candidate":
                run["candidates"] += 1
                run["by_status"][e["status"]] = run["by_status"].get(e["status"], 0) + 1
        self._inv = {"runs": runs, "entries": rows, "by_run_id": by_id, "by_dir": by_dir, "libraries": scan["libraries"], "now": now}
        self._protect_all()
        return self._inv

    def _add(self, row, code, text, source=None):
        r = {"code": code, "label": REASON_LABEL.get(code, code), "text": text, "source": source}
        if r not in row["reasons"]:
            row["reasons"].append(r)
        row["protected"] = True

    def _run_of_path(self, path):
        """(run row, candidate name or None) of a path inside a live discovery run, else (None, None)."""
        inv = self._inv
        p = os.path.abspath(path)
        cand = None
        while True:
            row = inv["by_dir"].get(_norm(p))
            if row is not None:
                return row, cand
            parent = os.path.dirname(p)
            if parent == p or not _inside(parent, self.runs_dir):
                return None, None
            if os.path.basename(parent) == "candidates":
                cand = os.path.basename(p)
            p = parent

    def _candidate_row(self, run, name):
        return self._inv["entries"].get(f"cand:{run['path']}:{name}") if run and name else None

    def _protect_all(self):
        inv = self._inv
        runs, entries = inv["runs"], inv["entries"]
        from skillforge.skills.library import resolve_path
        pinned = {}                                                   # sha256 -> [(text, source)]
        # 1. registered versions, their provenance, and their own source hashes
        for e in entries.values():
            if e["kind"] != "library":
                continue
            ref = f"{e['library']}/{e['skill_id']}@v{e['version']}"
            self._add(e, "registered", f"registered capability version {ref}")
            if e["status"] == "human_reference":
                self._add(e, "human_reference", "hand-written human reference capability")
            if e["status"] == "diagnostic":
                self._add(e, "diagnostic", "hand-written diagnostic control")
            rec_path = os.path.join(e["_dir"], "record.json")
            rec, _ = skills_mod.rj(rec_path)
            rec = rec if isinstance(rec, dict) else {}
            src = self.rel(rec_path)
            if e.get("sha256"):
                pinned.setdefault(e["sha256"], []).append((f"source of registered version {ref}", src))
            prov, lin = rec.get("provenance") or {}, rec.get("lineage") or {}
            why = f"discovery evidence of registered version {ref}"
            prov_runs = []
            for rid in (prov.get("run_id"), lin.get("refinement_run")):
                r = inv["by_run_id"].get(rid) if rid else None
                if r:
                    prov_runs.append(r)
                    self._add(r, "provenance", why, src)
            for key in ("discovery_run_dir", "screening_run_dir", "candidate_dir", "confirmed_by_report"):
                p = resolve_path(prov.get(key), self.root)
                if p is None and isinstance(prov.get(key), str) and os.path.isabs(prov[key]) and os.path.exists(prov[key]):
                    p = prov[key]
                if p:
                    r, cname = self._run_of_path(p)
                    if r:
                        prov_runs.append(r)
                        self._add(r, "provenance", f"{why} ({key})", src)
                        c = self._candidate_row(r, cname)
                        if c:
                            self._add(c, "provenance", f"{why} ({key})", src)
            base = lin.get("base_candidate") or prov.get("base_candidate")
            for r in prov_runs:
                c = self._candidate_row(r, base) if isinstance(base, str) else None
                if c:
                    self._add(c, "provenance", f"base candidate of registered version {ref}", src)
        # 2. references from every record outside the targets' own logs
        known = {}
        for r in runs.values():
            known.setdefault(r["run_id"], []).append(("live", r))
        inv["archives"] = self._archive_records()
        for a in inv["archives"]:
            for it in a["items"]:
                rid = (it.get("summary") or {}).get("run_id")
                if it.get("status") == "archived" and it["kind"] == "run" and rid:
                    known.setdefault(rid, []).append(("archived", it))
        odd = tuple(sorted(n for n in known if not STAMP_RE.fullmatch(n) and len(n) >= 8))
        for path, category, own_run in self._reference_files():
            stamps, shas, names = _scan_tokens(path, odd)
            src = self.shown(path) if not _inside(path, self.runs_dir) else self.rel(path)
            for rid in (stamps | names) & set(known):
                for where, target in known[rid]:
                    if where == "live" and own_run is target:
                        continue
                    if where == "live":
                        self._add(target, "referenced", f"named by {category}", src)
                    else:
                        target.setdefault("_reasons", []).append({"code": "referenced", "label": REASON_LABEL["referenced"], "text": f"named by {category}", "source": src})
            if own_run is None:
                for sha in shas:
                    pinned.setdefault(sha, []).append((f"source hash named by {category}", src))
        self._pinned = pinned
        # 3. candidates and packages whose source is used elsewhere
        for e in entries.values():
            if e["kind"] in ("candidate", "imported") and e.get("sha256") in pinned:
                for text, src in pinned[e["sha256"]][:4]:
                    self._add(e, "pinned", text, src)
                if e["kind"] == "candidate":
                    r = runs.get(f"run:{e['run']}")
                    if r:
                        self._add(r, "pinned", f"contains candidate {e['id'].rsplit(':', 1)[-1]}: {pinned[e['sha256']][0][0]}", pinned[e["sha256"]][0][1])
        # 4. activity
        now = inv["now"]
        locked = set()
        for lib in inv["libraries"]:
            lp = os.path.join(lib, "library.lock")
            if os.path.exists(lp):
                from skillforge.skills.library import LibraryLock
                if not LibraryLock(lib).stale():
                    locked.add(self.rel(lib))
        blobs = [(j, json.dumps([j.get("command"), j.get("args"), j.get("info")], default=str)) for j in self.jobs]
        for r in runs.values():
            needles = {r["run_id"], r["path"], "runs/" + r["path"], r["path"].replace("/", "\\"), r["path"].replace("/", "\\\\")}
            for j, blob in blobs:
                if any(n and n in blob for n in needles):
                    self._add(r, "active", f"named by {j.get('status')} Lab job {j.get('kind')} {j.get('name')}")
                elif j.get("status") == "running" and j.get("kind") == "discovery" and r["library"] and not r["finished"] \
                        and (j.get("info") or {}).get("library") in (r["library"], "runs/" + r["library"]):
                    self._add(r, "active", f"in the library a running discovery job writes ({j.get('name')})")
            if not r["finished"] and now - max(r["updated"] or 0, r["_newest"] or 0) < ACTIVE_WINDOW_S:
                self._add(r, "active", f"no result.json and written {int((now - max(r['updated'] or 0, r['_newest'] or 0)) // 60)} min ago: it may still be running")
            if r["library"] in locked:
                self._add(r, "active", f"its library {r['library']} is locked (a registration or snapshot is in progress)")
            if r["path"].split("/")[0] == "diagnostics":
                self._add(r, "diagnostic", "a discovery run of a diagnostic experiment (under runs/diagnostics/): kept as diagnostic evidence")
        # 5. a candidate inside a protected run is protected with it
        for e in entries.values():
            if e["kind"] == "candidate":
                r = runs.get(f"run:{e['run']}")
                if r and r["protected"]:
                    for x in r["reasons"]:
                        self._add(e, "inherited", f"its discovery run {r['run_id']} is protected: {x['label']} ({x['text']})", x["source"])

    def _reference_files(self):
        """(path, category, own run row or None) of every file read for dependencies."""
        out = []
        for sub, category in (("configs", "a bundled configuration or baseline"), ("knowledge", "a knowledge bundle"), ("docs", "the documentation")):
            base = os.path.join(self.root, sub)
            for d, dirs, names in os.walk(base):
                dirs[:] = [x for x in dirs if not x.startswith(".") and x not in ("__pycache__", "node_modules")]
                out.extend((os.path.join(d, n), category, None) for n in names if n.endswith(SCAN_EXT))
        out.extend((os.path.join(self.root, n), "the documentation", None) for n in sorted(os.listdir(self.root)) if n.lower().startswith("readme") and n.endswith(".md"))
        for rd in self.replay_dirs:
            if os.path.isdir(rd):
                out.extend((os.path.join(rd, n), "a replay", None) for n in sorted(os.listdir(rd)) if n.endswith(".json"))
        imported = os.path.join(self.runs_dir, "_library", "imported")
        if os.path.isdir(imported):
            for d, dirs, names in os.walk(imported):
                out.extend((os.path.join(d, n), "an imported experiment", None) for n in names if n.endswith(".json"))
        inv = self._inv
        libs = {_norm(x) for x in inv["libraries"]}
        for d, dirs, names in os.walk(self.runs_dir):
            run = inv["by_dir"].get(_norm(d))
            if run is not None or ("run.json" in names and "candidates" in dirs):
                out.extend((os.path.join(d, n), "another discovery run", run) for n in ("run.json", "result.json") if n in names)
                dirs[:] = []
                continue
            dirs[:] = [x for x in dirs if x not in SCAN_SKIP_DIRS and not x.startswith(".")]
            rel = self.rel(d)
            top = rel.split("/")[0]
            if rel == ".":
                category = "a workspace evidence file (protocol, ledger or evidence)"
            elif any(_inside(d, x) for x in inv["libraries"]) or _norm(d) in libs:
                category = "a capability library record or manifest"
            elif top == "diagnostics":
                category = "a diagnostic result"
            elif os.path.isfile(os.path.join(self.runs_dir, top, "config.json")):
                category = f"training run {top}"
            else:
                category = f"a record under runs/{top}"
            for n in names:
                if n in SCAN_SKIP_FILES or not n.endswith(SCAN_EXT) or ".tmp" in n:
                    continue
                out.append((os.path.join(d, n), category, None))
        return out

    # ---- listing
    @staticmethod
    def _public(row):
        return {k: v for k, v in row.items() if not k.startswith("_")}

    def listing(self):
        inv = self.inventory()
        view = self.view()
        runs = [self._public(r) for r in sorted(inv["runs"].values(), key=lambda r: -(r["created"] or 0))]
        entries = [self._public(e) for e in inv["entries"].values()]
        for r in runs:
            r["hidden"] = self.is_hidden(view, r["id"])
        for e in entries:
            e["hidden"] = self.is_hidden(view, e["id"], e.get("run") if e["kind"] != "library" else None)
            e["workspace_library"] = e.get("library") if e["kind"] == "library" else self.library_of_run(e.get("run"))
        by_status = {}
        for e in entries:
            s = by_status.setdefault(e["status"], {"count": 0, "bytes": 0, "protected": 0})
            s["count"] += 1
            s["bytes"] += e["bytes"]
            s["protected"] += e["protected"]
        arch = self.archives()
        totals = {"runs": len(runs), "entries": len(entries), "protected_runs": sum(r["protected"] for r in runs), "protected_entries": sum(e["protected"] for e in entries),
                  "discovery_bytes": sum(r["bytes"] for r in runs), "discovery_files": sum(r["files"] for r in runs),
                  "imported_bytes": sum(e["bytes"] for e in entries if e["kind"] == "imported"), "archive_bytes": arch["bytes"], "archived_items": arch["archived_items"],
                  "hidden_runs": sum(r["hidden"] for r in runs), "hidden_entries": sum(e["hidden"] for e in entries), "by_status": by_status}
        return {"runs": runs, "entries": entries, "totals": totals, "view": {k: view[k] for k in ("focus", "focus_path")}, "generated_at": inv["now"], "jobs_checked": self.jobs_checked, "active_window_s": ACTIVE_WINDOW_S,
                "reason_labels": REASON_LABEL, "archive_dir": self.rel(self.archive_root),
                "note": "Registered capability versions, the discovery evidence they came from and anything another record names are protected. "
                        "Archiving is reversible; permanent deletion needs a preview and the typed confirmation."}

    # ---- selection
    @staticmethod
    def _match(row, f, now):
        def one_of(key, value):
            want = f.get(key)
            if not want:
                return True
            want = [want] if isinstance(want, str) else list(want)
            return value in want
        if not one_of("status", row.get("status")) or not one_of("origin", row.get("origin")):
            return False
        if row["kind"] != "run" and not one_of("kind", row["kind"]):
            return False
        if f.get("run"):
            want = [f["run"]] if isinstance(f["run"], str) else list(f["run"])
            if row.get("run_id") not in want and (row.get("run") if row["kind"] != "run" else row["path"]) not in want:
                return False
        if not one_of("library", row.get("library")):
            return False
        created = row.get("created")
        if f.get("older_than_days") not in (None, ""):
            if created is None or now - created < float(f["older_than_days"]) * 86400:
                return False
        if f.get("newer_than_days") not in (None, ""):
            if created is None or now - created > float(f["newer_than_days"]) * 86400:
                return False
        if f.get("protected") is not None and bool(row["protected"]) != bool(f["protected"]):
            return False
        return True

    def select(self, selection):
        """Ids of a selection: explicit ids plus everything a filter matches ({scope: entries | runs, status, origin, kind, run, library,
        older_than_days, newer_than_days, protected})."""
        inv = self.inventory()
        ids = [str(x) for x in (selection or {}).get("ids") or []]
        f = (selection or {}).get("filter")
        if f:
            pool = inv["runs"].values() if f.get("scope") == "runs" else inv["entries"].values()
            ids += [r["id"] for r in pool if self._match(r, f, inv["now"])]
        seen, out = set(), []
        for i in ids:
            if i not in seen:
                seen.add(i)
                out.append(i)
        return out

    def _resolve(self, action, ids):
        inv = self.inventory()
        live, archived, skipped = [], [], []
        records = {a["archive_id"]: a for a in inv["archives"]}
        for i in ids:
            if i.startswith("arch:"):
                parts = i.split(":")
                a = records.get(parts[1]) if len(parts) > 1 else None
                if a is None:
                    skipped.append({"id": i, "reasons": [self._reason("not_found", "no such archive")]})
                    continue
                if action == "archive":
                    skipped.append({"id": i, "reasons": [self._reason("not_applicable", "already archived")]})
                    continue
                items = a["items"] if len(parts) == 2 else [x for x in a["items"] if str(x["n"]) == parts[2]]
                if not items:
                    skipped.append({"id": i, "reasons": [self._reason("not_found", "no such archive item")]})
                for it in items:
                    if it.get("status") != "archived":
                        if len(parts) == 3:
                            skipped.append({"id": f"arch:{a['archive_id']}:{it['n']}", "reasons": [self._reason("not_applicable", f"item is {it.get('status')}")]})
                        continue
                    archived.append((a, it))
                continue
            row = inv["runs"].get(i) or inv["entries"].get(i)
            if row is None:
                skipped.append({"id": i, "reasons": [self._reason("not_found", "not in the workspace (already archived, deleted or never there)")]})
                continue
            if action == "restore":
                skipped.append({"id": i, "reasons": [self._reason("not_applicable", "not archived")]})
                continue
            if row["kind"] == "library":
                skipped.append({"id": i, "name": row.get("name"), "reasons": row["reasons"]})
                continue
            live.append(row)
        # a candidate whose run is selected too goes with the run
        run_paths = {r["path"] for r in live if r["kind"] == "run"}
        covered = [r for r in live if r["kind"] == "candidate" and r["run"] in run_paths]
        live = [r for r in live if r not in covered]
        seen, uniq = set(), []
        for a, it in archived:
            k = (a["archive_id"], it["n"])
            if k not in seen:
                seen.add(k)
                uniq.append((a, it))
        return live, uniq, skipped, len(covered)

    @staticmethod
    def _reason(code, text, source=None):
        return {"code": code, "label": REASON_LABEL.get(code, code), "text": text, "source": source}

    # ---- preview
    def preview(self, action, selection):
        """What `action` (archive | restore | delete) would do with `selection`: targets, skipped items with their reasons, files, entry counts,
        disk usage and the plan id an apply must quote. Nothing is changed."""
        if action not in ACTIONS:
            raise WorkspaceError(f"action must be one of {', '.join(ACTIONS)}", 400)
        inv = self.inventory()
        ids = self.select(selection)
        live, archived, skipped, covered = self._resolve(action, ids)
        targets = []
        paths = [r["_dir"] for r in live] + [os.path.join(self.archive_root, a["archive_id"], it["stored"]) for a, it in archived]
        warnings = []
        if not self.jobs_checked:
            warnings.append("The Lab's job queues could not be read, so queued and running jobs were not checked; runs written in the last "
                            f"{ACTIVE_WINDOW_S // 60} minutes without a result are still protected.")
        covered_by = {_norm(p) for p in paths}
        src_cache = {}

        def own(x):
            """The reason comes from a file that is part of the selection itself."""
            s = x.get("source")
            if not s:
                return False
            if s not in src_cache:
                p = _norm(self._source_abs(s))
                hit = False
                while True:
                    if p in covered_by:
                        hit = True
                        break
                    parent = os.path.dirname(p)
                    if parent == p:
                        break
                    p = parent
                src_cache[s] = hit
            return src_cache[s]

        for r in live:
            reasons = [x for x in r["reasons"] if not own(x)]
            if reasons and action in ("archive", "delete"):
                skipped.append({"id": r["id"], "name": r.get("name") or r.get("run_id"), "status": r["status"], "reasons": reasons})
                continue
            targets.append(self._target_live(r))
        for a, it in archived:
            stored = os.path.join(self.archive_root, a["archive_id"], it["stored"])
            tid = f"arch:{a['archive_id']}:{it['n']}"
            if action == "restore":
                dest = self.abs(it["original"])
                if os.path.lexists(dest):
                    skipped.append({"id": tid, "name": it["label"], "reasons": [self._reason("occupied", f"runs/{it['original']} exists again; move it away first")]})
                    continue
                if it["kind"] == "candidate" and not os.path.isdir(os.path.dirname(dest)):
                    skipped.append({"id": tid, "name": it["label"], "reasons": [self._reason("missing", "its discovery run is not in the workspace; restore the run first")]})
                    continue
            if action == "delete":
                reasons = [x for x in it.get("_reasons", []) if not own(x)]
                sha = (it.get("summary") or {}).get("sha256")
                pinned = getattr(self, "_pinned", {}).get(sha) if sha else None
                if pinned:
                    reasons += [self._reason("pinned", t, s) for t, s in pinned[:3]]
                if reasons:
                    skipped.append({"id": tid, "name": it["label"], "reasons": reasons})
                    continue
            if not os.path.lexists(stored):
                skipped.append({"id": tid, "name": it["label"], "reasons": [self._reason("missing", "the archived files are missing")]})
                continue
            files = list_files(stored, os.path.join(self.archive_root, a["archive_id"]))
            targets.append({"id": tid, "kind": it["kind"], "label": it["label"], "status": (it.get("summary") or {}).get("status"), "origin": (it.get("summary") or {}).get("origin"),
                            "path": it["original"], "archive_id": a["archive_id"], "stored": self.rel(stored), "files": len(files), "bytes": sum(f[1] for f in files),
                            "entries": len(it.get("entries") or []) or (1 if it["kind"] != "run" else 0), "_files": files, "_abs": stored})
        if action == "archive":
            stem = os.path.join(self.archive_root, "00000000-000000-000000", "files")
            for t in list(targets):
                longest = max((len(os.path.join(stem, *f[0].split("/"))) for f in t["_files"]), default=0)
                if os.name == "nt" and longest > MAX_PATH:
                    targets.remove(t)
                    skipped.append({"id": t["id"], "name": t["label"], "reasons": [self._reason("path_length", f"an archived path would be {longest} characters (Windows allows {MAX_PATH})")]})
        files = [f for t in targets for f in t["_files"]]
        sig = [(t["id"], t["path"], t["files"], t["bytes"], round(max((f[2] for f in t["_files"]), default=0), 3)) for t in targets]
        plan_id = hashlib.sha256(json.dumps([action, sorted(sig)]).encode()).hexdigest()[:24]
        by_kind, by_status = {}, {}
        for t in targets:
            by_kind[t["kind"]] = by_kind.get(t["kind"], 0) + 1
            if t["kind"] == "run":
                for k, v in t.get("by_status", {}).items():
                    by_status[k] = by_status.get(k, 0) + v
            elif t.get("status"):
                by_status[t["status"]] = by_status.get(t["status"], 0) + 1
        if action == "delete" and targets:
            warnings.append("Permanent deletion cannot be undone. Archive instead if you may want these back.")
            if any(t["kind"] == "candidate" and not t["id"].startswith("arch:") for t in targets):
                warnings.append("A deleted candidate stays named in its run's event log and result; the run's history will show it as missing.")
        if covered:
            warnings.append(f"{covered} selected candidate(s) go with their selected discovery run.")
        out = {"action": action, "plan_id": plan_id if targets else None, "selected": len(ids),
               "targets": [{k: v for k, v in t.items() if not k.startswith("_")} for t in targets], "skipped": skipped,
               "counts": {"targets": len(targets), "skipped": len(skipped), "files": len(files), "bytes": sum(f[1] for f in files), "by_kind": by_kind, "by_status": by_status,
                          "entries": sum(t.get("entries", 0) for t in targets)},
               "files": [{"path": f[0], "bytes": f[1]} for f in files[:MAX_FILES_SHOWN]], "files_total": len(files), "warnings": warnings,
               "destination": {"archive": f"{self.shown(self.archive_root)}/<new archive id>/files/<original path>", "restore": "the original paths under runs/",
                               "delete": "removed permanently; recorded in " + f"{self.shown(self.archive_root)}/{DELETION_LOG}"}[action],
               "confirm_phrase": f"DELETE {len(targets)}" if action == "delete" and targets else None}
        return out

    def _source_abs(self, src):
        if not src:
            return ""
        if os.path.isabs(src):
            return src
        p = os.path.join(self.runs_dir, *src.split("/"))
        return p if os.path.exists(p) else os.path.join(self.root, *src.split("/"))

    def _target_live(self, r):
        files = list_files(r["_dir"], self.runs_dir)
        t = {"id": r["id"], "kind": r["kind"], "label": r.get("name") or r.get("run_id"), "status": r["status"], "origin": r.get("origin"), "path": r["path"],
             "run_id": r.get("run_id"), "created": r.get("created"), "files": len(files), "bytes": sum(f[1] for f in files), "_files": files, "_abs": r["_dir"], "_row": r}
        if r["kind"] == "run":
            t["by_status"] = dict(r["by_status"])
            t["entries"] = r["candidates"]
        else:
            t["entries"] = 1
            t["sha256"] = r.get("sha256")
        return t

    def _check_plan(self, plan, plan_id):
        if not plan["targets"]:
            raise WorkspaceError("nothing to do: every selected item is protected, missing or not applicable (see the preview)", 400)
        if not plan_id:
            raise WorkspaceError("plan_id is required: preview the change first and apply exactly that preview", 400)
        if plan_id != plan["plan_id"]:
            raise WorkspaceError("the workspace changed since the preview (different files, sizes or protection); preview again", 409)

    # ---- archive
    def archive(self, selection, plan_id, note=""):
        os.makedirs(self.archive_root, exist_ok=True)
        with _Lock(self.archive_root):
            self._inv = None
            ids = self.select(selection)
            plan = self.preview("archive", {"ids": ids})
            self._check_plan(plan, plan_id)
            live, _, _, _ = self._resolve("archive", ids)
            want = {t["id"] for t in plan["targets"]}
            rows = [r for r in live if r["id"] in want]
            aid = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
            adir = os.path.join(self.archive_root, aid)
            os.makedirs(adir)
            items = []
            for n, r in enumerate(rows, 1):
                t = next(x for x in plan["targets"] if x["id"] == r["id"])
                items.append({"n": n, "id": r["id"], "kind": r["kind"], "label": t["label"], "original": r["path"], "stored": f"files/{r['path']}",
                              "files": t["files"], "bytes": t["bytes"], "status": "pending", "summary": self._summary(r), "entries": self._entries_of(r)})
            record = {"format": FORMAT_ARCHIVE, "archive_id": aid, "created": _now_iso(), "created_ts": time.time(), "tool": self.tool, "note": str(note or "")[:500],
                      "plan_id": plan_id, "status": "in_progress", "items": items,
                      "how_to_restore": f"python -m lab.workspace restore --archive {aid} --apply (or Restore on the Lab's Archived tab)"}
            path = os.path.join(adir, "archive.json")
            _write_json(path, record)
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
                        it["status"] = "archived"                # left in the archive; restorable from there
                record["status"], record["error"] = "failed", f"{type(e).__name__}: {e}"
                _write_json(path, record)
                raise WorkspaceError(f"archiving stopped at {it['original']}: {e}; every item already moved was put back"
                                     + ("" if all(x["status"] != "archived" for x in moved) else " except the ones still listed in the archive"), 500)
            record["status"] = "archived"
            _write_json(path, record)
            self._inv = None
            return {"archive_id": aid, "items": len(items), "bytes": sum(i["bytes"] for i in items), "files": sum(i["files"] for i in items),
                    "archive": self.rel(adir), "skipped": len(plan["skipped"])}

    def _summary(self, r):
        keep = ("run_id", "status", "origin", "library", "capability_kind", "model", "knowledge", "search", "created", "candidates", "by_status", "name", "sha256",
                "skill_class", "objective", "run", "skill_id", "version")
        return {k: r.get(k) for k in keep if k in r}

    def _entries_of(self, r):
        if r["kind"] != "run":
            return [self._summary(r) | {"id": r["id"]}]
        return [self._summary(e) | {"id": e["id"]} for e in self._inv["entries"].values() if e["kind"] == "candidate" and e.get("run") == r["path"]]

    # ---- restore
    def restore(self, selection, plan_id):
        os.makedirs(self.archive_root, exist_ok=True)
        with _Lock(self.archive_root):
            self._inv = None
            ids = self.select(selection)
            plan = self.preview("restore", {"ids": ids})
            self._check_plan(plan, plan_id)
            records = {a["archive_id"]: a for a in self._inv["archives"]}
            done = []
            try:
                for t in plan["targets"]:
                    a = records[t["archive_id"]]
                    it = next(x for x in a["items"] if f"arch:{a['archive_id']}:{x['n']}" == t["id"])
                    src, dst = os.path.join(self.archive_root, a["archive_id"], *it["stored"].split("/")), self.abs(it["original"])
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    os.replace(src, dst)
                    done.append((a, it, src, dst))
            except OSError as e:
                for a, it, src, dst in reversed(done):
                    try:
                        os.replace(dst, src)
                    except OSError:
                        pass
                raise WorkspaceError(f"restoring stopped: {e}; the items already moved back were returned to the archive", 500)
            for a, it, _, _ in done:
                it["status"], it["restored_at"] = "restored", _now_iso()
            for a in {id(a): a for a, _, _, _ in done}.values():
                self._close_if_empty(a)
                self._save_record(a)
            self._inv = None
            return {"restored": [{"id": f"arch:{a['archive_id']}:{it['n']}", "path": f"runs/{it['original']}"} for a, it, _, _ in done]}

    def _save_record(self, a):
        clean = {k: v for k, v in a.items() if not k.startswith("_")}
        clean["items"] = [{k: v for k, v in it.items() if not k.startswith("_")} for it in a["items"]]
        _write_json(os.path.join(self.archive_root, a["archive_id"], "archive.json"), clean)

    @staticmethod
    def _close_if_empty(a):
        if all(x.get("status") != "archived" for x in a["items"]):
            a["status"] = "closed"

    # ---- permanent deletion
    def delete(self, selection, plan_id, confirm):
        os.makedirs(self.archive_root, exist_ok=True)
        with _Lock(self.archive_root):
            self._inv = None
            ids = self.select(selection)
            plan = self.preview("delete", {"ids": ids})
            self._check_plan(plan, plan_id)
            if str(confirm or "").strip() != plan["confirm_phrase"]:
                raise WorkspaceError(f"type {plan['confirm_phrase']!r} to confirm the permanent deletion", 400)
            records = {a["archive_id"]: a for a in self._inv["archives"]}
            live, _, _, _ = self._resolve("delete", ids)
            rows = {r["id"]: r for r in live}
            log = []
            touched = {}
            for t in plan["targets"]:
                entry = {"id": t["id"], "kind": t["kind"], "path": t["path"], "label": t["label"], "status": t.get("status"), "files": t["files"], "bytes": t["bytes"]}
                if t["id"].startswith("arch:"):
                    a = records[t["archive_id"]]
                    it = next(x for x in a["items"] if f"arch:{a['archive_id']}:{x['n']}" == t["id"])
                    target = os.path.join(self.archive_root, a["archive_id"], *it["stored"].split("/"))
                    entry.update(run_id=(it.get("summary") or {}).get("run_id"), sha256=(it.get("summary") or {}).get("sha256"), archive_id=a["archive_id"])
                else:
                    r = rows[t["id"]]
                    target = r["_dir"]
                    entry.update(run_id=r.get("run_id"), sha256=r.get("sha256"))
                if not (_inside(target, self.runs_dir) and _norm(target) != _norm(self.runs_dir)):
                    entry.update(result="refused", error="outside the runs folder")
                    log.append(entry)
                    continue
                try:
                    _rmtree(target)
                    entry["result"] = "deleted"
                    if t["id"].startswith("arch:"):
                        it["status"], it["deleted_at"] = "deleted", _now_iso()
                        touched[a["archive_id"]] = a
                except OSError as e:
                    entry.update(result="failed", error=f"{type(e).__name__}: {e}")
                log.append(entry)
            for a in touched.values():
                self._close_if_empty(a)
                self._save_record(a)
            with open(os.path.join(self.archive_root, DELETION_LOG), "a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps({"format": FORMAT_DELETION, "time": _now_iso(), "tool": self.tool, "plan_id": plan_id, "items": log}, sort_keys=True) + "\n")
            self._inv = None
            return {"deleted": sum(1 for x in log if x["result"] == "deleted"), "failed": [x for x in log if x["result"] != "deleted"],
                    "bytes": sum(x["bytes"] for x in log if x["result"] == "deleted"), "log": f"{self.shown(self.archive_root)}/{DELETION_LOG}"}

    # ---- archives
    def _archive_records(self):
        out = []
        if not os.path.isdir(self.archive_root):
            return out
        for n in sorted(os.listdir(self.archive_root)):
            p = os.path.join(self.archive_root, n, "archive.json")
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

    def archives(self):
        """Every archive made here (newest first) with its items, plus other folders under runs/_archive (never touched) and recent deletions."""
        recs = self._archive_records()
        out, total, items_archived = [], 0, 0
        for a in sorted(recs, key=lambda x: x.get("created_ts") or 0, reverse=True):
            items = []
            for it in a["items"]:
                stored = os.path.join(self.archive_root, a["archive_id"], *it["stored"].split("/"))
                present = os.path.lexists(stored)
                if it.get("status") == "archived":
                    items_archived += 1
                    total += it.get("bytes") or 0
                items.append({k: v for k, v in it.items() if not k.startswith("_")} | {"id": f"arch:{a['archive_id']}:{it['n']}", "present": present})
            out.append({k: v for k, v in a.items() if k != "items"} | {"id": f"arch:{a['archive_id']}", "items": items})
        other = []
        base = os.path.dirname(self.archive_root)
        if os.path.isdir(base):
            for n in sorted(os.listdir(base)):
                if n != ARCHIVE_DIR[-1] and os.path.isdir(os.path.join(base, n)):
                    files, size, _ = du(os.path.join(base, n))
                    other.append({"path": f"{self.rel(base)}/{n}", "files": files, "bytes": size, "note": "not made by the workspace tools; never changed by them"})
        deletions = []
        lp = os.path.join(self.archive_root, DELETION_LOG)
        if os.path.isfile(lp):
            with open(lp, encoding="utf-8") as f:
                for line in f:
                    try:
                        deletions.append(json.loads(line))
                    except ValueError:
                        continue
        return {"archives": out, "bytes": total, "archived_items": items_archived, "other": other, "deletions": deletions[-20:][::-1], "deletions_total": len(deletions)}

    # ---- the active workspace view: hidden history and a focused library (a display setting; nothing is moved, deleted or changed)
    def view_path(self):
        return os.path.join(self.runs_dir, *VIEW_FILE)

    def view(self):
        """{format, hidden: {id: {kind, label, run_id, hidden_at, note}}, focus: <library under runs/> | None, focus_path}."""
        v = None
        try:
            with open(self.view_path(), encoding="utf-8") as f:
                v = json.load(f)
        except (OSError, ValueError):
            pass
        if not isinstance(v, dict) or v.get("format") != FORMAT_VIEW:
            v = {"format": FORMAT_VIEW, "hidden": {}, "focus": None}
        v.setdefault("hidden", {})
        focus = v.get("focus")
        v["focus_path"] = self.shown(os.path.join(self.runs_dir, *focus.split("/"))) if focus else None
        return v

    def set_view(self, hide=(), unhide=(), note="", focus=None, set_focus=False):
        """Hide entries or whole discovery runs from the active workspace (protected ones too: they stay where they are, untouched), show them
        again, or focus the workspace on one library. Returns the new view and what was refused."""
        os.makedirs(os.path.dirname(self.view_path()), exist_ok=True)
        with _Lock(os.path.dirname(self.view_path())):
            v = self.view()
            inv = self.inventory()
            refused = []
            for i in hide:
                row = inv["runs"].get(i) or inv["entries"].get(i)
                if row is None:
                    refused.append({"id": i, "reason": "not in the workspace"})
                elif row["kind"] not in HIDEABLE:
                    refused.append({"id": i, "reason": "registered capability versions are not hidden; focus the workspace on another library instead"})
                else:
                    v["hidden"][i] = {"kind": row["kind"], "label": row.get("name") or row.get("run_id"), "run_id": row.get("run_id"), "protected": row["protected"],
                                      "hidden_at": _now_iso(), "note": str(note or "")[:300]}
            for i in unhide:
                v["hidden"].pop(i, None)
            if set_focus:
                if focus:
                    lib = os.path.abspath(os.path.join(self.runs_dir, *str(focus).replace("\\", "/").removeprefix("runs/").split("/")))
                    if lib not in inv["libraries"]:
                        raise WorkspaceError(f"{focus!r} is not a capability library under runs/", 404)
                    v["focus"] = self.rel(lib)
                else:
                    v["focus"] = None
            v["updated"] = _now_iso()
            _write_json(self.view_path(), {k: v[k] for k in ("format", "hidden", "focus", "updated")})
            out = self.view()
            out["refused"] = refused
            return out

    @staticmethod
    def library_of_run(run_rel):
        """The library a discovery run belongs to (<library>/discovery/<run_id>), or None."""
        return run_rel.split("/discovery/")[0] if run_rel and "/discovery/" in run_rel else None

    @staticmethod
    def is_hidden(view, entry_id, run_rel=None):
        h = view.get("hidden") or {}
        return entry_id in h or bool(run_rel and f"run:{run_rel}" in h)

    # ---- a fresh library
    def fresh_library(self, name, focus=False):
        """A new, empty capability library runs/<name> with its own identity (library.json, library_id.json, skills/). Discovery runs that
        target it start without the old library's history; nothing else is changed. Refuses an existing folder."""
        name = str(name or "").strip()
        if not LIBRARY_NAME_RE.match(name) or name.startswith("_"):
            raise WorkspaceError("library name: letters, digits, '.', '_' and '-', not starting with '_' (for example disc_2027_a)", 400)
        target = os.path.join(self.runs_dir, name)
        if os.path.lexists(target):
            raise WorkspaceError(f"runs/{name} already exists; choose a new name (nothing is ever overwritten)", 409)
        from skillforge.skills.library import Library, SCHEMA, _write_atomic
        tmp = os.path.join(self.runs_dir, f".fresh-{uuid.uuid4().hex[:8]}")
        os.makedirs(os.path.join(tmp, "skills"))
        try:
            lib = Library(tmp)
            _write_atomic(lib.index_path, json.dumps({"schema": SCHEMA, "next_id": 1, "skills": []}, indent=1), overwrite=False)
            lid = lib.library_id(create=True)
            os.replace(tmp, target)
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        shown = self.shown(target)
        if focus:
            self._inv = None
            self.set_view(focus=name, set_focus=True)
        return {"library": shown, "library_id": lid, "runs_relative": name, "focused": bool(focus),
                "next": f"choose {shown} as the target library of a discovery run (Discovery page, Advanced settings, or --library {shown})"}


# ---- the Lab's queues (CLI side) -----------------------------------------------------------------------------------------------------------------

def lab_jobs(url=DEFAULT_LAB, timeout=2.0):
    """Queued and running jobs of a Lab server, or None when it cannot be reached."""
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/api/state", timeout=timeout) as r:
            st = json.load(r)
    except (OSError, ValueError, urllib.error.URLError):
        return None
    out = []
    for k, v in st.items():
        if k.endswith("_jobs") and isinstance(v, list):
            out.extend(j for j in v if isinstance(j, dict) and j.get("status") in ("queued", "running"))
    return out


def clear_queues(url, queues=None, statuses=None, timeout=5.0):
    body = json.dumps({"queues": list(queues or []), "statuses": list(statuses or [])}).encode()
    req = urllib.request.Request(url.rstrip("/") + "/api/clear", data=body, method="POST", headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


# ---- CLI ----------------------------------------------------------------------------------------------------------------------------------------

def _size(n):
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024


def _selection(a):
    sel = {"ids": list(a.id or []) + [f"run:{x}" if not x.startswith("run:") else x for x in (a.run or [])] + [f"arch:{x}" for x in (a.archive or [])]}
    f = {}
    for k in ("status", "origin", "kind", "library"):
        if getattr(a, k, None):
            f[k] = getattr(a, k)
    if a.in_run:
        f["run"] = a.in_run
    if a.older_than is not None:
        f["older_than_days"] = a.older_than
    if a.newer_than is not None:
        f["newer_than_days"] = a.newer_than
    if f or a.runs:
        f["scope"] = "runs" if a.runs else "entries"
        if a.unprotected:
            f["protected"] = False
        sel["filter"] = f
    return sel


def _print_preview(p):
    c = p["counts"]
    print(f"{p['action']}: {c['targets']} item(s), {c['entries']} catalogue entr(ies), {c['files']} file(s), {_size(c['bytes'])}; {c['skipped']} skipped")
    for k, v in sorted(c["by_kind"].items()):
        print(f"  {k}: {v}")
    for k, v in sorted(c["by_status"].items()):
        print(f"  status {k}: {v}")
    for t in p["targets"][:50]:
        print(f"  + {t['id']}  {t.get('status') or ''}  {t['files']} files  {_size(t['bytes'])}")
    if len(p["targets"]) > 50:
        print(f"  ... and {len(p['targets']) - 50} more")
    for s in p["skipped"][:50]:
        why = "; ".join(f"{r['label']}: {r['text']}" + (f" [{r['source']}]" if r.get("source") else "") for r in s["reasons"][:3])
        print(f"  - {s['id']}  skipped: {why}")
    if len(p["skipped"]) > 50:
        print(f"  ... and {len(p['skipped']) - 50} more skipped")
    for w in p["warnings"]:
        print(f"warning: {w}")
    print(f"destination: {p['destination']}")
    if p["plan_id"]:
        print(f"plan {p['plan_id']}" + (f"; confirmation phrase: {p['confirm_phrase']}" if p.get("confirm_phrase") else ""))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m lab.workspace", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-dir", help="the runs folder (default runs/)")
    ap.add_argument("--lab", default=DEFAULT_LAB, help=f"Lab server whose queued and running jobs protect what they use (default {DEFAULT_LAB})")
    ap.add_argument("--no-lab", action="store_true", help="do not ask a Lab server for its jobs")
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("inventory", help="discovery runs, catalogue entries, protection, disk usage and archives")

    def selection_args(p):
        p.add_argument("--id", nargs="+", help="catalogue ids (cand:..., imp:...) or run:<path>")
        p.add_argument("--run", nargs="+", help="whole discovery runs: path under runs/ (or run:<path>)")
        p.add_argument("--archive", nargs="+", help="archived items: <archive_id> or <archive_id>:<n>")
        p.add_argument("--runs", action="store_true", help="the filters select whole discovery runs instead of catalogue entries")
        p.add_argument("--status", nargs="+", help="filter: status (entries: rejected, invalid, duplicate, ...; runs: result status)")
        p.add_argument("--origin", nargs="+", help="filter: origin (llm, mock, ...)")
        p.add_argument("--kind", nargs="+", choices=["candidate", "imported"], help="filter: entry kind")
        p.add_argument("--in-run", nargs="+", help="filter: discovery run id or path the entries (or runs) belong to")
        p.add_argument("--library", nargs="+", help="filter: library path under runs/")
        p.add_argument("--older-than", type=float, metavar="DAYS")
        p.add_argument("--newer-than", type=float, metavar="DAYS")
        p.add_argument("--unprotected", action="store_true", help="filter: only what is not protected")
        p.add_argument("--plan", help="apply only if the preview still has this plan id")

    pv = sub.add_parser("preview", help="show what an action would do; changes nothing")
    pv.add_argument("action", choices=ACTIONS)
    selection_args(pv)
    ar = sub.add_parser("archive", help="move the selection to runs/_archive/workspace (reversible); preview only without --apply")
    selection_args(ar)
    ar.add_argument("--note", default="")
    ar.add_argument("--apply", action="store_true")
    rs = sub.add_parser("restore", help="move archived items back; preview only without --apply")
    selection_args(rs)
    rs.add_argument("--apply", action="store_true")
    dl = sub.add_parser("delete", help="permanently delete unprotected items; needs --plan from a preview and --confirm 'DELETE <n>'")
    selection_args(dl)
    dl.add_argument("--confirm", help="the confirmation phrase the preview printed")
    sub.add_parser("archives", help="list archives, their items and recent deletions")
    hd = sub.add_parser("hide", help="hide entries or runs from the active workspace (protected ones too); nothing is moved or deleted")
    selection_args(hd)
    hd.add_argument("--note", default="")
    uh = sub.add_parser("unhide", help="show hidden entries or runs again (default: everything hidden)")
    selection_args(uh)
    uh.add_argument("--all", action="store_true", help="show everything again")
    fc = sub.add_parser("focus", help="focus the workspace on one library (catalogue, Discovery and Capabilities show it alone); --clear to stop")
    fc.add_argument("library", nargs="?", help="library path under runs/")
    fc.add_argument("--clear", action="store_true")
    sub.add_parser("view", help="what the active workspace hides and focuses on")
    fl = sub.add_parser("fresh-library", help="create a new, empty capability library under runs/")
    fl.add_argument("name")
    fl.add_argument("--focus", action="store_true", help="focus the workspace on the new library")
    cq = sub.add_parser("clear-queue", help="remove finished entries from the Lab's job queues (saved results stay)")
    cq.add_argument("--queue", nargs="+", choices=QUEUES, help="queues to clear (default: every queue)")
    cq.add_argument("--status", nargs="+", choices=FINISHED, help="finished states to clear (default: done, failed and stopped)")
    a = ap.parse_args(argv)
    out = (lambda obj: print(json.dumps(obj, indent=1, default=str))) if a.json else None
    try:
        if a.cmd == "clear-queue":
            r = clear_queues(a.lab, a.queue, a.status)
            print(json.dumps(r, indent=1) if a.json else f"cleared {r.get('removed', 0)} finished job(s) from {', '.join(r.get('queues') or [])}; saved results were not touched")
            return 0
        jobs = None if a.no_lab else lab_jobs(a.lab)
        ws = Workspace(a.runs_dir, jobs=jobs or [], jobs_checked=jobs is not None, tool="cli")
        if a.cmd == "inventory":
            inv = ws.listing()
            if out:
                out(inv)
                return 0
            t = inv["totals"]
            print(f"{t['runs']} discovery runs ({t['protected_runs']} protected), {_size(t['discovery_bytes'])} in {t['discovery_files']} files")
            print(f"{t['entries']} catalogue entries ({t['protected_entries']} protected); archived: {t['archived_items']} item(s), {_size(t['archive_bytes'])}")
            for k, v in sorted(t["by_status"].items(), key=lambda kv: -kv[1]["count"]):
                print(f"  {k:24s} {v['count']:5d}  {_size(v['bytes']):>10s}  protected {v['protected']}")
            if not inv["jobs_checked"]:
                print(f"note: no Lab server at {a.lab}; queued and running Lab jobs were not checked")
            return 0
        if a.cmd == "archives":
            r = ws.archives()
            if out:
                out(r)
                return 0
            for x in r["archives"]:
                print(f"{x['archive_id']}  {x['status']:10s} {x['created']}  {len(x['items'])} item(s)  {x.get('note') or ''}")
                for it in x["items"]:
                    print(f"    {it['n']:3d} {it['status']:9s} {it['kind']:9s} runs/{it['original']}  {_size(it.get('bytes') or 0)}")
            for o in r["other"]:
                print(f"(other) {o['path']}  {_size(o['bytes'])}: {o['note']}")
            print(f"{r['deletions_total']} recorded deletion(s)")
            return 0
        if a.cmd == "fresh-library":
            r = ws.fresh_library(a.name, focus=a.focus)
            print(json.dumps(r, indent=1) if a.json else f"created {r['library']} ({r['library_id']}){'; the workspace is focused on it' if r['focused'] else ''}; {r['next']}")
            return 0
        if a.cmd in ("view", "focus", "hide", "unhide"):
            if a.cmd == "view":
                v = ws.view()
            elif a.cmd == "focus":
                if not (a.library or a.clear):
                    raise WorkspaceError("focus LIBRARY, or focus --clear", 400)
                v = ws.set_view(focus=None if a.clear else a.library, set_focus=True)
            elif a.cmd == "hide":
                v = ws.set_view(hide=ws.select(_selection(a)), note=a.note)
            else:
                ids = list(ws.view()["hidden"]) if a.all else ws.select(_selection(a))
                v = ws.set_view(unhide=ids)
            if out:
                out(v)
                return 0
            print(f"focus: {v['focus_path'] or 'none (the whole workspace)'}; {len(v['hidden'])} hidden item(s)")
            for r in v.get("refused") or []:
                print(f"  not hidden: {r['id']}: {r['reason']}")
            return 0
        sel = _selection(a)
        action = a.action if a.cmd == "preview" else a.cmd
        p = ws.preview(action, sel)
        if out and (a.cmd == "preview" or not (getattr(a, "apply", False) or (a.cmd == "delete" and a.confirm))):
            out(p)
            return 0
        if not out:
            _print_preview(p)
        if a.cmd == "preview":
            return 0
        if a.plan and a.plan != p["plan_id"]:
            raise WorkspaceError("the workspace changed since that preview (plan id differs); preview again", 409)
        if a.cmd == "archive":
            if not a.apply:
                print("nothing was changed; add --apply to archive (reversible)")
                return 0
            r = ws.archive(sel, p["plan_id"], a.note)
            print(json.dumps(r, indent=1) if out else f"archived {r['items']} item(s) ({_size(r['bytes'])}) as {r['archive_id']}; restore with: python -m lab.workspace restore --archive {r['archive_id']} --apply")
        elif a.cmd == "restore":
            if not a.apply:
                print("nothing was changed; add --apply to restore")
                return 0
            r = ws.restore(sel, p["plan_id"])
            print(json.dumps(r, indent=1) if out else f"restored {len(r['restored'])} item(s)")
        else:
            if not (a.plan and a.confirm):
                print("nothing was deleted; to delete permanently, rerun with --plan <plan id above> --confirm '<confirmation phrase above>'")
                return 0
            r = ws.delete(sel, a.plan, a.confirm)
            print(json.dumps(r, indent=1) if out else f"deleted {r['deleted']} item(s) ({_size(r['bytes'])}); {len(r['failed'])} failed; recorded in {r['log']}")
        return 0
    except (WorkspaceError, urllib.error.URLError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
