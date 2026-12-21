"""SkillForge skill library: a read-only catalogue of skill discovery artifacts for the Lab (the Library's "Skills" collection).

Everything here is read from the files discovery already wrote; nothing is executed, evaluated, registered or re-run, and no module of
`skillforge.discovery` or `skillforge.skills` is imported: the schemas are the files' own, so a catalogue never depends on the discovery code being importable.

Sources (all under runs/, found by walking it; nothing is assumed from a directory name except that a library has a library.json and a discovery
run has a run.json and a candidates/ folder):
    library    <library>/library.json + skills/<skill_id>/v<k>/{record.json, skill.py}      registered skills and hand-written diagnostics
    run        <run>/run.json + candidates/<id>/{candidate.json, skill.py, evaluation.json, parameters.json, ...}   every candidate of a discovery run
    manifests  <library>/manifests/*.json                                                       frozen snapshots used by hybrid PPO
    imported   runs/_library/skills/<id>/                                                       skill packages from teammates (untrusted, inert)

Status comes from the records, never from a path or a description (STATUS below):
    registered_production  a library record with status accepted whose origin is llm and whose provider was ollama (the registration rule of
                           docs/DISCOVERY.md: only such skills can enter a production manifest)
    registered_other       a library record that is accepted but not production eligible (origin mock or fixture)
    diagnostic             a library record with origin diagnostic (hand-written positive control; never production)
    accepted_unregistered  a candidate whose report says accepted and that no library holds (same sha256)
    screened               a candidate that passed the cheap development screening and was not decided yet (or was only shortlisted)
    rejected               a candidate whose full evaluation ended in rejection
    invalid                a candidate that never became a usable skill (malformed reply, structural error, runtime errors, bad declaration)
    duplicate              a candidate identical (code or behaviour) to an earlier one; not evaluated again
    imported_unverified    an imported package: whatever it claims, it is not accepted, registered or trusted here
    unclassified           the record is too incomplete to say

The module is also the HTTP API of the Skills collection (`route`), so tests can call it without a server. Standard library only."""
import ast, difflib, hashlib, io, json, os, re, shutil, tempfile, time, zipfile

from lab import library as L
from skillforge.capability_kind import source_kind

RUNS_DIR = L.RUNS_DIR
FORMAT_SKILL_PACKAGE = "skillforge-skill-package/1"
MIXED_NAME_RE = re.compile(r"mixed_[0-9a-f]{64}\.json")
CAPABILITIES_NAME = "capabilities"               # tracked, curated capability libraries, manifests, evidence and provenance (read-only through the Lab)
SKIP_DIRS = {"candidates", "skills", "checkpoints", "monitor", "objectives", "manifests", "node_modules", "__pycache__", ".git", "replays", "_archive", "_logs"}
MAX_WALK_DEPTH = 9
MAX_SOURCE_BYTES = 256 * 1024
MAX_TEXT_SHOWN = 24 * 1024
MAX_DIFF_LINES = 2000

STATUS = {
    "registered_production": {"label": "Registered production skill", "order": 0, "help": "accepted, registered in a library, discovered by an LLM through the registered provider"},
    "registered_other": {"label": "Registered, not production eligible", "order": 1, "help": "a library record that is not LLM-discovered (mock or fixture origin)"},
    "diagnostic": {"label": "Hand-written diagnostic", "order": 2, "help": "written by hand as a positive control; never a discovered skill and never production"},
    "predictive_dev": {"label": "Predictive tier (development evidence)", "order": 2, "help": "a predictive capability that passed the predictive development evaluation (skillforge.predictive); development evidence only, never production"},
    "experimental": {"label": "Experimental capability", "order": 2, "help": "a capability registered in an experimental library (capability_v1 / reward-aligned); not production"},
    "human_reference": {"label": "Human reference", "order": 2, "help": "a hand-written, human-informed reference capability; never a discovery and never production"},
    "accepted_unregistered": {"label": "Accepted, not registered", "order": 3, "help": "its report says accepted but no library holds it"},
    "screened": {"label": "Development-screened", "order": 4, "help": "passed the cheap development screening; no final decision"},
    "rejected": {"label": "Rejected", "order": 5, "help": "fully evaluated and rejected"},
    "invalid": {"label": "Invalid", "order": 6, "help": "never became a usable skill"},
    "duplicate": {"label": "Duplicate", "order": 7, "help": "identical to an earlier candidate; not evaluated again"},
    "imported_unverified": {"label": "Imported, unverified", "order": 8, "help": "from a package; not accepted, registered or trusted here"},
    "unclassified": {"label": "Unclassified", "order": 9, "help": "the record is too incomplete to classify"},
}
OUTCOME_STATUS = {"accepted": "accepted", "rejected": "rejected", "screened_candidate": "screened", "unreliable": "invalid", "structural_invalid": "invalid",
                  "malformed_response": "invalid", "declaration_invalid": "invalid", "duplicate": "duplicate", "behaviour_duplicate": "duplicate"}
OUTCOME_TEXT = {"unreliable": "runtime errors or illegal actions on development states", "structural_invalid": "failed structural validation",
                "malformed_response": "the reply never became code", "declaration_invalid": "a required parameter declaration was missing or invalid",
                "duplicate": "same code as an earlier candidate", "behaviour_duplicate": "same behaviour as an earlier candidate",
                "screened_candidate": "passed development screening", "rejected": "rejected by the evaluation", "accepted": "accepted"}
SKILL_CLASS = {"diagnostic": "Hand-written diagnostic", "pure_llm": "Pure LLM-generated", "llm_parameter_optimized": "LLM-generated, parameter-optimized",
               "imported": "Imported, unverified", "unknown": "Class not recorded", "human_reference": "Human-written reference",
               "mock_predictive": "Scripted (mock) predictive"}

# Stage order of each evaluation mode. A stage with no requirement in the report is "not run" (never reached) when an earlier stage failed or when the
# report says so; the label table is the only place that names stages. Environments may add labels through ENVIRONMENTS[...]["stage_labels"].
STAGE_LABELS = {"structural": "Structural validation", "dev": "Development behaviour", "dev_gameplay": "Development gameplay", "dev_cf": "Development counterfactual",
                "dev_pcf": "Development PPO-relative counterfactual", "heldout": "Held-out behaviour", "heldout_gameplay": "Held-out gameplay",
                "heldout_cf": "Held-out counterfactual (confirmatory)", "heldout_pcf": "Confirmatory PPO-relative counterfactual"}
MODE_STAGES = {"global": ["structural", "dev", "dev_gameplay", "heldout", "heldout_gameplay"],
               "specialist": ["structural", "dev", "dev_cf", "dev_gameplay", "heldout", "heldout_gameplay", "heldout_cf"],
               "ppo_relative": ["structural", "dev", "dev_pcf", "heldout", "heldout_pcf"],
               "predictive_option_nav": ["structural", "dev", "dev_pcf", "heldout_pcf"],
               "predictive_dev": ["structural", "dev", "dev_gameplay"]}
# Generic requirement vocabulary (names the framework's evaluators write). Game-specific ones come from the environment's metadata.
REQUIREMENT_LABELS = {
    "structural_validation": ("Structural validation", "Structural validation"),
    "execution_reliable": ("No execution errors", "Runtime reliability"), "legal_actions": ("Only legal actions", "Legal actions"),
    "deterministic": ("Deterministic", "Determinism"), "bounded_cost": ("Execution cost within limit", "Execution cost"),
    "sufficient_evidence": ("Enough evidence", "Evidence"), "coverage": ("Coverage of the declared situation", "Coverage"),
    "objective_effect": ("Objective effect", "Objective effect"), "margin_over_random": ("Margin over a random legal action", "Objective effect"),
    "success_fraction": ("Fraction of applications that help", "Objective effect"), "replay_integrity": ("Replay integrity", "Evidence"),
    "sample_size": ("Counterfactual sample size", "Evidence"), "net_benefit": ("Counterfactual net benefit", "Counterfactual benefit"),
    "no_short_term_trap": ("No short-term trap", "Counterfactual benefit"), "no_catastrophic_downside": ("No catastrophic downside", "Counterfactual benefit"),
    "beats_random_reference": ("Beats a random reference", "Reference-policy comparison"), "distinct_from_controller": ("Differs from the reference policy", "Reference-policy comparison"),
    "matched_scenarios": ("Matched scenarios", "Evidence"), "skill_usage": ("Skill usage", "Coverage"),
}


class SkillError(L.LibraryError):
    pass


# ---- reading --------------------------------------------------------------------------------------------------------------------------------------

def rj(path):
    """(data, state) with state ok | missing | unreadable (a file that exists but does not parse, e.g. while it is being written)."""
    if not os.path.exists(path):
        return None, "missing"
    data = L.cached(path, L.read_json)
    return (data, "ok") if data is not None else (None, "unreadable")


def read_text(path, limit=MAX_SOURCE_BYTES):
    """(text, truncated) or (None, False). Never raises on partial or binary content."""
    try:
        with open(path, "rb") as f:
            raw = f.read(limit + 1)
    except OSError:
        return None, False
    return raw[:limit].decode("utf-8", errors="replace"), len(raw) > limit


def normalize_source(source):
    """Canonical text hashed by the skill library (LF line ends, no trailing blanks, one final newline)."""
    lines = [ln.rstrip() for ln in source.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    return "\n".join(lines).strip("\n") + "\n"


def source_hash(source):
    return hashlib.sha256(normalize_source(source).encode("utf-8")).hexdigest()


def capability_kind_at(path, fallback=None):
    """The runtime's source marker takes precedence over older metadata or run intent."""
    source, truncated = read_text(path)
    if source is not None and not truncated:
        return source_kind(source)
    return fallback if fallback in ("reactive", "predictive") else None


def posix_rel(path, base):
    return os.path.relpath(path, base).replace(os.sep, "/")


def scalars(d, limit=24):
    """The scalar members of a dict (one level), for evidence tables."""
    out = {}
    for k, v in (d or {}).items():
        if isinstance(v, (str, int, float, bool)) or v is None:
            out[k] = v if not isinstance(v, str) else v[:300]
        if len(out) >= limit:
            break
    return out


def environment_info(env_id):
    """Environment metadata for the shared UI, from the one registry the Experiment Library already has (lab.library.ENVIRONMENTS)."""
    e = L.ENVIRONMENTS.get(env_id)
    if e is None:
        return {"id": env_id, "label": env_id or "unknown", "known": False, "actions": [], "skill_api": None, "requirement_labels": {}, "situations": []}
    return {"id": env_id, "label": e["label"], "known": True, "actions": e.get("actions", []), "skill_api": e.get("skill_api"),
            "requirement_labels": e.get("requirement_labels", {}), "situations": e.get("situations", []), "stage_labels": e.get("stage_labels", {}),
            "metrics": e.get("metrics", []), "reward_terms": e.get("reward_terms", [])}


# ---- static look at source (parse only; the code is never run) ----------------------------------------------------------------------------------------

def analyse_source(source, env_id="pacman"):
    info = {"lines": source.count("\n") + 1, "bytes": len(source.encode("utf-8")), "syntax_ok": None, "syntax_error": None, "calls": [], "helpers": [], "returns": [],
            "returns_computed": False, "returns_none": False, "parameters": [], "note": "static scan with ast.parse; the source is never executed"}
    if len(source) > MAX_SOURCE_BYTES:
        info["syntax_error"] = "source larger than the inspection limit"
        return info
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError, MemoryError) as e:
        info.update(syntax_ok=False, syntax_error=f"{type(e).__name__}: {e}"[:300])
        return info
    info["syntax_ok"] = True
    api = (environment_info(env_id).get("skill_api") or {})
    helpers = set(api.get("helpers", []))
    calls, rets, consts = set(), set(), {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            calls.add(node.func.id)
        if isinstance(node, ast.Return):
            v = node.value
            if v is None or (isinstance(v, ast.Constant) and v.value is None):
                info["returns_none"] = True
            elif isinstance(v, ast.Constant) and isinstance(v.value, int) and not isinstance(v.value, bool):
                rets.add(v.value)
            else:
                info["returns_computed"] = True
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id.startswith("PARAM_"):
            if isinstance(node.value, ast.Constant) and isinstance(node.value.value, (int, float)):
                consts[node.targets[0].id] = node.value.value
    names = sorted(n for n in consts if not (n.endswith("_MIN") or n.endswith("_MAX")))
    info["parameters"] = [{"name": n, "default": consts[n], "min": consts.get(n + "_MIN"), "max": consts.get(n + "_MAX")} for n in names]
    info["calls"], info["helpers"] = sorted(calls), sorted(calls & helpers)
    info["returns"] = sorted(rets)
    return info


# ---- the catalogue --------------------------------------------------------------------------------------------------------------------------------

class Catalogue:
    """Light entries for browsing (no source, no evaluation) plus detail loaders. Pass `runs_dir` / `import_dir` to point it elsewhere (tests)."""

    def __init__(self, runs_dir=None, import_dir=None, capabilities_dir=None):
        self.runs_dir = os.path.abspath(runs_dir or RUNS_DIR)
        self.import_dir = os.path.abspath(import_dir or os.path.join(self.runs_dir, "_library", "skills"))
        # the tracked, read-only collection (capabilities/libraries, capabilities/manifests) sits next to runs/; a test's temporary runs folder has none
        self.cap_dir = os.path.abspath(capabilities_dir or os.path.join(os.path.dirname(self.runs_dir), CAPABILITIES_NAME))
        self.problems = []
        self._scanned = None
        self._entries = None
        self._index = {}

    # -- scan
    def scan(self):
        if self._scanned is not None:
            return self._scanned
        libs, exp_libs, runs, mixed = [], [], [], []

        def walk(d, depth):
            try:
                with os.scandir(d) as it:
                    items = list(it)
            except OSError:
                return
            names = {i.name for i in items if i.is_file()}
            dirs = [i for i in items if i.is_dir(follow_symlinks=False)]
            dnames = {i.name for i in dirs}
            if d != self.import_dir and ":" not in os.path.relpath(d, self.runs_dir):
                if "library.json" in names and "skills" in dnames:
                    libs.append(d)
                if "experimental_library.json" in names and "skills" in dnames:
                    exp_libs.append(d)
                if "run.json" in names and "candidates" in dnames:
                    runs.append(d)
                # mixed-tier manifests (written by the skill library's snapshot_mixed) live outside any library's manifests/ folder: their rows name
                # their own source libraries. Default name mixed_<hash>.json, or an explicit *mixed_manifest.json path.
                mixed.extend(os.path.join(d, n) for n in names if n.endswith(".json") and (MIXED_NAME_RE.match(n) or n.endswith("mixed_manifest.json")))
            if depth >= MAX_WALK_DEPTH:
                return
            for i in dirs:
                if i.name in SKIP_DIRS or i.path == self.import_dir or i.name.startswith("."):
                    continue
                walk(i.path, depth + 1)

        if os.path.isdir(self.runs_dir):
            walk(self.runs_dir, 0)
        # the bundled collection, minus anything a local copy already provides at the historical location (the local copy wins, as it does for the loaders)
        bl, bx, bm = [], [], []
        bundled_libs = os.path.join(self.cap_dir, "libraries")
        if os.path.isdir(bundled_libs):
            saved = (libs, exp_libs, mixed)
            libs, exp_libs, mixed = bl, bx, bm
            walk(bundled_libs, 1)
            libs, exp_libs, mixed = saved
        bundled_manifests = os.path.join(self.cap_dir, "manifests")
        if os.path.isdir(bundled_manifests):
            bm.extend(os.path.join(bundled_manifests, n) for n in sorted(os.listdir(bundled_manifests)) if MIXED_NAME_RE.fullmatch(n))
        hist = self._historical_locations()
        have_local = lambda p: os.path.exists(os.path.join(self.runs_dir, *hist[p].split("/")[1:])) if p in hist else False
        libs += [d for d in bl if not have_local(d)]
        exp_libs += [d for d in bx if not have_local(d)]
        mixed += [p for p in bm if not have_local(p)]
        self._scanned = {"libraries": sorted(libs), "experimental_libraries": sorted(exp_libs), "runs": sorted(runs), "mixed_manifests": sorted(mixed)}
        return self._scanned

    def _location_aliases(self):
        """Read capabilities/locations.json directly (never importing the skills runtime)."""
        data, _ = rj(os.path.join(self.cap_dir, "locations.json"))
        aliases = data.get("aliases") if isinstance(data, dict) else None
        return {str(k).replace("\\", "/").strip("/"): str(v).replace("\\", "/").strip("/")
                for k, v in (aliases or {}).items() if isinstance(k, str) and isinstance(v, str)}

    def _resolve_lib_path(self, raw):
        if not raw:
            return None
        root = os.path.dirname(self.cap_dir)
        s = str(raw).replace("\\", "/")
        cand = s if os.path.isabs(s) else os.path.abspath(os.path.join(root, *s.split("/")))
        if os.path.exists(cand):
            return cand
        norm = s.strip("/")
        if "/runs/" in "/" + norm:
            norm = "runs/" + ("/" + norm).split("/runs/", 1)[1]
        for old, new in sorted(self._location_aliases().items(), key=lambda kv: -len(kv[0])):
            if norm == old or norm.startswith(old + "/"):
                tail = norm[len(old):].lstrip("/")
                target = os.path.abspath(os.path.join(root, *new.split("/"), *([tail] if tail else [])))
                if os.path.exists(target):
                    return target
        return None

    def _historical_locations(self):
        """{absolute bundled path: the runs/... path it was bundled from}, from capabilities/locations.json."""
        out = {}
        for old, new in self._location_aliases().items():
            if old.startswith("runs/") and new.startswith(CAPABILITIES_NAME + "/"):
                out[os.path.abspath(os.path.join(os.path.dirname(self.cap_dir), *new.split("/")))] = old
        return out

    def is_bundled(self, path_or_rel):
        p = str(path_or_rel)
        if not os.path.isabs(p):
            return p == CAPABILITIES_NAME or p.startswith(CAPABILITIES_NAME + "/")
        try:
            return os.path.commonpath([os.path.abspath(p), self.cap_dir]) == self.cap_dir
        except ValueError:
            return False

    def rel(self, path):
        if self.is_bundled(path):
            return f"{CAPABILITIES_NAME}/" + posix_rel(path, self.cap_dir)
        return posix_rel(path, self.runs_dir)

    def _abs(self, rel):
        if self.is_bundled(rel):
            p = os.path.abspath(os.path.join(self.cap_dir, *rel.split("/")[1:]))
            if os.path.commonpath([p, self.cap_dir]) != self.cap_dir:
                raise SkillError("path outside the capabilities folder", 400)
            return p
        p = os.path.abspath(os.path.join(self.runs_dir, *rel.split("/")))
        if os.path.commonpath([p, self.runs_dir]) != self.runs_dir:
            raise SkillError("path outside the runs folder", 400)
        return p

    # -- runs
    def run_info(self, run_dir):
        run, st = rj(os.path.join(run_dir, "run.json"))
        result, rst = rj(os.path.join(run_dir, "result.json"))
        run = run or {}
        cfg = run.get("config") or {}
        disc, acc = cfg.get("discovery") or {}, cfg.get("acceptance") or {}
        programmer = (run.get("agents") or {}).get("programmer") or {}
        objectives = {}
        odir = os.path.join(run_dir, "objectives")
        if os.path.isdir(odir):
            for n in sorted(os.listdir(odir)):
                o, _ = rj(os.path.join(odir, n, "objective.json"))
                if isinstance(o, dict):
                    objectives[n] = o
        return {"rel": self.rel(run_dir), "run_id": run.get("run_id") or os.path.basename(run_dir), "environment": run.get("environment") or disc.get("environment"),
                "backend": run.get("backend"), "provider": run.get("provider"), "model": programmer.get("model"), "temperature": programmer.get("temperature"),
                "search": run.get("search") or disc.get("search"), "knowledge": (run.get("knowledge") or {}).get("name"), "critic_mode": disc.get("critic_mode"),
                "optimize_parameters": disc.get("optimize_parameters"), "mode": acc.get("mode"), "capability_kind": disc.get("capability_kind") or "reactive",
                "imported": self.rel(run_dir).startswith("/".join(RUN_IMPORT_DIR) + "/"), "evaluator_version": run.get("evaluator_version"),
                "config_hash": run.get("config_hash"), "objective_source": run.get("objective_source"), "origin": run.get("origin"), "status": (result or {}).get("status"),
                "started": run.get("started"),
                "complete": rst == "ok", "run_state": st, "result_state": rst, "objectives": objectives, "library": run.get("library")}

    # -- entries
    def entries(self):
        if self._entries is not None:
            return self._entries
        out, self._index = [], {}
        scan = self.scan()
        runs = {d: self.run_info(d) for d in scan["runs"]}
        by_run_id = {r["run_id"]: r for r in runs.values()}
        lib_sha = {}                                    # (run_id, sha256) -> library entry id, to fold a registered candidate into its skill
        manifests = self._manifest_index()
        for lib in scan["libraries"]:
            for e in self._library_entries(lib, by_run_id, manifests):
                out.append(e)
                lib_sha[(e.get("run_id"), e["sha256"])] = e["id"]
                lib_sha[(None, e["sha256"])] = e["id"]
        for elib in scan.get("experimental_libraries", []):
            for e in self._library_entries(elib, by_run_id, manifests, index_file="experimental_library.json"):
                out.append(e)
                if e.get("_candidate_dir"):
                    lib_sha[(e.get("run_id"), e["sha256"])] = e["id"]
                    lib_sha[(None, e["sha256"])] = e["id"]
        # A discovery can retain its candidate record while sharing the verified registered source.
        self._candidate_sources = {e["_candidate_dir"]: os.path.join(e["_dir"], "skill.py")
                                   for e in out if e.get("_candidate_dir")}
        for d, info in runs.items():
            out.extend(self._candidate_entries(d, info, lib_sha))
        out.extend(self._imported_entries())
        out.sort(key=lambda e: (STATUS[e["status"]]["order"], e["environment"] or "", e["name"] or "", e["id"]))
        self._entries = out
        self._index = {e["id"]: e for e in out}
        return out

    def find(self, entry_id):
        self.entries()
        e = self._index.get(entry_id)
        if e is None:
            raise SkillError(f"no skill or candidate {entry_id!r}", 404)
        return e

    def discovery_entry(self, run_dir, candidate_id):
        """The catalogue entry representing a discovery candidate, including folded registrations."""
        run_dir = os.path.abspath(run_dir)
        entries = self.entries()
        entry = self._index.get(f"cand:{self.rel(run_dir)}:{candidate_id}")
        if entry:
            return entry
        for e in entries:
            if e["kind"] == "library" and e.get("_run_dir") == run_dir:
                twin = self._twin(e)
                if twin and twin[0] == candidate_id:
                    return e
        return None

    def _manifest_index(self):
        """sha256 -> [manifest hash] for every manifest found next to a library (to say which manifests hold a skill)."""
        idx = {}
        for lib in self.scan()["libraries"]:
            mdir = os.path.join(lib, "manifests")
            if not os.path.isdir(mdir):
                continue
            for n in sorted(os.listdir(mdir)):
                m, _ = rj(os.path.join(mdir, n))
                if isinstance(m, dict):
                    for s in m.get("skills") or []:
                        if isinstance(s, dict) and s.get("sha256"):
                            idx.setdefault(s["sha256"], []).append({"manifest_hash": m.get("manifest_hash"), "production": m.get("production"), "file": f"{self.rel(lib)}/manifests/{n}"})
        return idx

    def _library_entries(self, lib, by_run_id, manifests, index_file="library.json"):
        index, st = rj(os.path.join(lib, index_file))
        rows = []
        if not isinstance(index, dict):
            self.problems.append(f"{self.rel(lib)}/{index_file} is {st}")
            return rows
        sdir = os.path.join(lib, "skills")
        for item in index.get("skills") or []:
            sid = item.get("skill_id") if isinstance(item, dict) else None
            if not sid or not re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", sid):
                continue
            base = os.path.join(sdir, sid)
            versions = sorted((d for d in os.listdir(base) if re.fullmatch(r"v\d+", d)), key=lambda v: int(v[1:])) if os.path.isdir(base) else []
            if not versions:
                self.problems.append(f"{self.rel(lib)}: skill {sid} is listed but has no version folder")
            for v in versions:
                rec, rst = rj(os.path.join(base, v, "record.json"))
                if not isinstance(rec, dict):
                    self.problems.append(f"{self.rel(lib)}/skills/{sid}/{v}/record.json is {rst}")
                    continue
                rows.append(self._entry_from_record(lib, sid, int(v[1:]), rec, item, by_run_id, manifests))
        return rows

    def _entry_from_record(self, lib, sid, version, rec, item, by_run_id, manifests):
        prov = rec.get("provenance") or {}
        origin = rec.get("origin") or item.get("origin")
        run_id_ref = prov.get("run_id") or (os.path.basename(str(prov.get("discovery_run") or "").rstrip("/\\")) or None)
        run = by_run_id.get(run_id_ref) or {}
        ev = rec.get("evaluation") or {}
        acc = rec.get("acceptance") or {}
        eligible = rec.get("status") == "accepted" and origin == "llm" and prov.get("provider") == "ollama"
        predictive_tier = rec.get("tier") == "predictive" or origin in ("human_reference", "llm_predictive", "mock_predictive")
        experimental = rec.get("tier") == "experimental" or origin == "llm_experimental" or rec.get("status") == "experimental"
        if predictive_tier:
            status = "human_reference" if origin == "human_reference" else "predictive_dev"
            sclass = {"human_reference": "human_reference", "mock_predictive": "mock_predictive"}.get(origin) or prov.get("skill_class") or "pure_llm"
        elif experimental:
            status = "experimental"
            sclass = prov.get("skill_class") or ("pure_llm" if origin in ("llm", "llm_experimental") else "unknown")
        else:
            status = "diagnostic" if origin == "diagnostic" or rec.get("status") == "diagnostic" else (
                "registered_production" if eligible else "registered_other" if rec.get("status") == "accepted" else "unclassified")
            sclass = "diagnostic" if status == "diagnostic" else prov.get("skill_class") or ("pure_llm" if origin == "llm" else "unknown")
        reasons = []
        if status == "human_reference":
            reasons.append("hand-written reference capability (" + (prov.get("source_module") or "source not recorded") + "); not discovered by an LLM")
        elif status == "predictive_dev":
            reasons.append(f"origin {origin}; accepted by the predictive development evaluation into the predictive tier; not production")
        elif status == "experimental":
            reasons.append(f"origin {origin}; registered in experimental tier ({acc.get('mode') or 'experimental'}); not production")
        if status == "registered_production":
            reasons.append("record status accepted; origin llm; provider ollama")
        elif status == "registered_other":
            reasons.append(f"record accepted but origin is {origin!r}, provider {prov.get('provider')!r}: not production eligible")
        elif status == "diagnostic":
            reasons.append((prov.get("note") or "hand-written diagnostic") + "; never registered as a discovered skill")
        obj = rec.get("objective") or {}
        eid = f"lib:{self.rel(lib)}:{sid}:v{version}"
        source_path = os.path.join(lib, "skills", sid, f"v{version}", "skill.py")
        kind = capability_kind_at(source_path, rec.get("capability_kind") or ("predictive" if predictive_tier else run.get("capability_kind") or "reactive"))
        run_dir = self._abs(run["rel"]) if run.get("rel") else None
        candidate_dir, candidate = self._experimental_candidate(run_dir, rec, source_path) if experimental and not run.get("imported") else (None, None)
        historical = None
        if candidate_dir:
            historical, _ = rj(os.path.join(candidate_dir, "evaluation.json"))
            if (not isinstance(historical, dict) or historical.get("source_sha256") != rec.get("sha256")
                    or historical.get("candidate_id") not in (None, candidate["candidate_id"])):
                historical = None
            reasons.append(f"original discovery candidate {candidate['candidate_id']}: {candidate.get('outcome') or 'outcome not recorded'}")
        discovery_report = historical if not ev else None
        ev = ev or discovery_report or {}
        protocol = self._protocol_light({} if discovery_report else acc, ev)
        if discovery_report:
            protocol["label"] += " (original discovery)"
        discovery_objective = (ev.get("objective") or {}) if candidate else {}
        has_parameters = bool(candidate_dir and os.path.exists(os.path.join(candidate_dir, "parameters.json")))
        optimization = self._opt_light((candidate or {}).get("skill_class") or sclass, candidate)
        if candidate and optimization["status"] == "none":
            if has_parameters:
                optimization = {"status": "searched", "label": "parameter search recorded"}
            elif run.get("optimize_parameters") is False:
                optimization = {"status": "skipped", "label": "optimization disabled"}
            else:
                optimization = {"status": "none", "label": "optimization not recorded"}
        return {"id": eid, "kind": "library", "name": rec.get("name") or item.get("name") or sid, "description": rec.get("description"),
                "environment": run.get("environment") or "pacman", "environment_source": "recorded" if run.get("environment") else "assumed",
                "objective": {"name": obj.get("name"), "situation": obj.get("situation") or rec.get("applicability") or discovery_objective.get("situation"), "metric": obj.get("metric") or discovery_objective.get("metric")},
                "status": status, "reasons": reasons, "origin": origin, "skill_class": sclass, "production_eligible": status == "registered_production",
                "capability_kind": kind,
                "registered": status in ("registered_production", "registered_other", "diagnostic", "predictive_dev", "experimental", "human_reference"), "skill_id": sid, "version": version, "sha256": rec.get("sha256"),
                "run_id": run_id_ref, "run": run.get("rel"), "model": run.get("model") or prov.get("model") or ((prov.get("agents") or {}).get("programmer") or {}).get("model"),
                "discovered_at": rec.get("registered_at") or rec.get("created") or prov.get("started") or run.get("started"),
                "backend": prov.get("backend") or run.get("backend"), "search": run.get("search") or ("refine" if run else None), "knowledge": run.get("knowledge"),
                "protocol": protocol, "optimization": optimization, "api_version": rec.get("api_version"), "skill_class_source": "recorded" if prov.get("skill_class") else "derived from origin",
                "last_stage": ev.get("last_stage"), "requirements": self._req_counts(ev.get("requirements")), "failed_requirements": ev.get("failed_requirements") or [],
                "outcome": rec.get("status"), "has": {"source": os.path.exists(source_path), "evaluation": bool(ev), "parameters": has_parameters, "history": bool(candidate_dir) if experimental else bool(run)},
                "manifests": manifests.get(rec.get("sha256"), []), "library": self.rel(lib), "bundled": self.is_bundled(lib), "revision": {"objective": candidate.get("objective_index"), "proposal": candidate.get("proposal"), "revision": candidate.get("revision"), "base": candidate.get("base_candidate")} if candidate else None, "problems": [] if os.path.exists(source_path) else ["skill.py is missing"],
                "_dir": os.path.dirname(source_path), "_run_dir": run_dir, "_candidate_dir": candidate_dir, "_discovery_evaluation": discovery_report}

    @staticmethod
    def _experimental_candidate(run_dir, rec, source_path):
        """Resolve an experimental registration to its generating candidate by run and verified source hash."""
        if not run_dir or not rec.get("sha256"):
            return None, None
        source, truncated = read_text(source_path)
        if source is None or truncated or source_hash(source) != rec["sha256"]:
            return None, None
        prov = rec.get("provenance") or {}
        explicit = prov.get("candidate") or (prov.get("recovered_registration") or {}).get("candidate")
        candidates = os.path.join(run_dir, "candidates")
        matches = []
        for name in sorted(os.listdir(candidates)) if os.path.isdir(candidates) else []:
            if explicit and name != explicit:
                continue
            path = os.path.join(candidates, name)
            candidate, _ = rj(os.path.join(path, "candidate.json"))
            if not isinstance(candidate, dict) or candidate.get("sha256") != rec["sha256"]:
                continue
            if candidate.get("candidate_id") != name or (not explicit and candidate.get("outcome") in ("duplicate", "behaviour_duplicate")):
                continue
            stored_path = os.path.join(path, "skill.py")
            if os.path.exists(stored_path):
                stored, truncated = read_text(stored_path)
                if stored is None or truncated or source_hash(stored) != rec["sha256"]:
                    continue
            matches.append((path, candidate))
        return matches[0] if len(matches) == 1 else (None, None)

    @staticmethod
    def _req_counts(reqs):
        if not isinstance(reqs, list):
            return None
        return {"met": sum(1 for r in reqs if isinstance(r, dict) and r.get("passed")), "total": len(reqs)}

    @staticmethod
    def _protocol_light(acc, ev):
        p = (ev.get("protocol") or {}) if isinstance(ev, dict) else {}
        mode = acc.get("mode") or p.get("mode")
        h = acc.get("protocol_hash") or p.get("protocol_hash")
        ver = p.get("ppo_relative_protocol") or p.get("specialist_protocol")
        return {"mode": mode, "hash": h, "version": ver, "evaluator_version": acc.get("evaluator_version") or (ev or {}).get("evaluator_version"),
                "label": f"{mode or 'unrecorded'}" + (f" v{ver}" if ver else "") + (f" · {h}" if h else "")}

    @staticmethod
    def _opt_light(sclass, cand):
        if sclass == "llm_parameter_optimized":
            return {"status": "optimized", "label": "parameter-optimized"}
        opt = (cand or {}).get("optimization") if isinstance(cand, dict) else None
        if isinstance(opt, dict):
            if opt.get("status") == "skipped":
                return {"status": "skipped", "label": f"skipped: {opt.get('reason')}"}
            return {"status": opt.get("status") or "searched", "label": f"searched ({opt.get('status')})"}
        decl = (cand or {}).get("declaration") if isinstance(cand, dict) else None
        if isinstance(decl, dict) and decl.get("status") in ("missing", "invalid"):
            return {"status": "no_declaration", "label": f"declaration {decl.get('status')}"}
        return {"status": "none", "label": "not optimized"}

    def _candidate_entries(self, run_dir, info, lib_sha):
        cdir = os.path.join(run_dir, "candidates")
        rows = []
        try:
            names = sorted(os.listdir(cdir))
        except OSError:
            return rows
        optimized_bases = {}
        raw = {}
        for n in names:
            c, st = rj(os.path.join(cdir, n, "candidate.json"))
            if isinstance(c, dict):
                raw[n] = c
                if c.get("base_candidate"):
                    optimized_bases[c["base_candidate"]] = n
            elif os.path.isdir(os.path.join(cdir, n)):
                self.problems.append(f"{info['rel']}/candidates/{n}/candidate.json is {st}")
        for n, c in raw.items():
            sha = c.get("sha256")
            twin = lib_sha.get((info["run_id"], sha)) if c.get("outcome") == "accepted" else None
            if twin:
                continue                                   # shown as the registered skill; the registered entry links to this candidate's history
            d = os.path.join(cdir, n)
            prop, _ = rj(os.path.join(d, "proposal.json"))
            prop = prop if isinstance(prop, dict) else {}
            oi = str(c.get("objective_index", 0))
            obj = info["objectives"].get(oi) or {}
            outcome = c.get("outcome")
            status = OUTCOME_STATUS.get(outcome, "unclassified")
            reasons = []
            problems = []
            if status == "accepted":
                ev, _ = rj(os.path.join(d, "evaluation.json"))
                if isinstance(ev, dict) and ev.get("accepted") is True:
                    status = "accepted_unregistered"
                    reasons.append("evaluation report says accepted; no library holds this sha256")
                else:
                    status, reasons = "unclassified", ["candidate outcome is accepted but its evaluation report does not say so"]
            elif status == "rejected":
                fr = c.get("failed_requirements") or []
                reasons.append((f"failed {', '.join(fr[:6])}" + (" …" if len(fr) > 6 else "")) if fr else OUTCOME_TEXT["rejected"])
            else:
                reasons.append(OUTCOME_TEXT.get(outcome, f"outcome {outcome!r}"))
                if outcome in ("duplicate", "behaviour_duplicate"):
                    reasons.append(f"of {c.get('duplicate_of') or c.get('behaviour_duplicate_of') or '?'}")
            if info["imported"]:
                reasons.append("from an imported discovery run package: the exporter's records, not verified here")
            source_path = os.path.join(d, "skill.py")
            if not os.path.exists(source_path):
                source_path = self._candidate_sources.get(d, source_path)
            has_src = os.path.exists(source_path)
            if not has_src and status not in ("invalid", "duplicate"):
                problems.append("skill.py is missing (artifact incomplete or still being written)")
            sclass, sclass_src = c.get("skill_class"), "recorded"
            if not sclass:
                if info["origin"] == "llm" and not info["optimize_parameters"] and not os.path.exists(os.path.join(d, "parameters.json")):
                    sclass, sclass_src = "pure_llm", "inferred: an LLM run that predates parameter optimization (the candidate records no class)"
                else:
                    sclass, sclass_src = "unknown", "not recorded"
            opt = self._opt_light(sclass, c)
            if n in optimized_bases.values() or n in optimized_bases:
                if opt["status"] == "none":
                    opt = {"status": "has_optimized_variant", "label": "has an optimized variant"}
            if os.path.exists(os.path.join(d, "parameters.json")) and opt["status"] == "none":
                opt = {"status": "searched_unchanged", "label": "searched, values unchanged"}
            rows.append({
                "id": f"cand:{info['rel']}:{n}", "kind": "candidate", "name": prop.get("name") or obj.get("name") or n, "description": prop.get("description"),
                "environment": info["environment"] or "pacman", "environment_source": "recorded" if info["environment"] else "assumed",
                "objective": {"name": obj.get("name"), "situation": obj.get("situation") or prop.get("applicability"), "metric": obj.get("metric")},
                "status": status, "reasons": reasons, "origin": info["origin"], "skill_class": sclass, "skill_class_source": sclass_src, "production_eligible": False, "registered": False,
                "capability_kind": capability_kind_at(source_path, c.get("capability_kind") or info["capability_kind"]),
                "skill_id": c.get("skill_id"), "version": c.get("version"), "sha256": sha, "run_id": info["run_id"], "run": info["rel"], "model": info["model"],
                "discovered_at": c.get("created") or info.get("started"),
                "backend": info["backend"], "search": c.get("search") or info["search"] or "refine", "knowledge": info["knowledge"],
                "protocol": {"mode": info["mode"], "hash": None, "version": None, "evaluator_version": info["evaluator_version"],
                             "label": f"{info['mode'] or 'unrecorded'}"}, "optimization": opt, "api_version": None, "last_stage": c.get("last_stage"),
                "requirements": ({"met": c["dev_requirements_met"], "total": c["dev_requirements_total"]} if c.get("dev_requirements_total") else None),
                "failed_requirements": c.get("failed_requirements") or [], "outcome": outcome,
                "has": {"source": has_src, "evaluation": os.path.exists(os.path.join(d, "evaluation.json")), "parameters": os.path.exists(os.path.join(d, "parameters.json")), "history": True},
                "manifests": [], "library": None, "revision": {"objective": c.get("objective_index"), "proposal": c.get("proposal"), "revision": c.get("revision"), "base": c.get("base_candidate"),
                                                                 "duplicate_of": c.get("duplicate_of") or c.get("behaviour_duplicate_of")},
                "problems": problems, "_dir": d, "_run_dir": run_dir, "_source_path": source_path})
        return rows

    def _imported_entries(self):
        rows = []
        if not os.path.isdir(self.import_dir):
            return rows
        for n in sorted(os.listdir(self.import_dir)):
            d = os.path.join(self.import_dir, n)
            meta, st = rj(os.path.join(d, "import.json"))
            sk, st2 = rj(os.path.join(d, "skill.json"))
            if not isinstance(meta, dict) or not isinstance(sk, dict):
                self.problems.append(f"imported skill {n}: import.json is {st}, skill.json is {st2}")
                continue
            ver = meta.get("verification") or {}
            rows.append({"id": f"imp:{n}", "kind": "imported", "name": str(sk.get("name") or n)[:120], "description": sk.get("description"),
                         "environment": sk.get("environment") or None, "environment_source": "claimed by the package",
                         "objective": {"name": (sk.get("objective") or {}).get("name"), "situation": (sk.get("objective") or {}).get("situation"), "metric": (sk.get("objective") or {}).get("metric")},
                         "status": "imported_unverified", "reasons": ["imported package: not accepted, registered or trusted here"] + ([f"the package claims status {sk.get('status')!r}"] if sk.get("status") else []),
                         "origin": sk.get("origin"), "skill_class": "imported", "production_eligible": False, "registered": False, "skill_id": None, "version": sk.get("version"),
                         "capability_kind": capability_kind_at(os.path.join(d, "skill.py"), sk.get("capability_kind")),
                         "sha256": ver.get("source_sha256_recomputed"), "run_id": None, "run": None, "model": (sk.get("provenance") or {}).get("model"), "backend": None, "search": None,
                         "discovered_at": meta.get("imported_at"),
                         "knowledge": None, "protocol": {"mode": None, "hash": None, "version": None, "evaluator_version": None, "label": "claimed only"}, "optimization": {"status": "none", "label": "not recorded"},
                         "api_version": sk.get("api_version"), "last_stage": None, "requirements": None, "failed_requirements": [], "outcome": None,
                         "has": {"source": os.path.exists(os.path.join(d, "skill.py")), "evaluation": os.path.exists(os.path.join(d, "evaluation.json")),
                                 "parameters": os.path.exists(os.path.join(d, "parameters.json")), "history": False}, "manifests": [], "library": None, "revision": None,
                         "problems": [] if ver.get("hash_matches_claim") is not False else ["the claimed source hash does not match the source"], "_dir": d, "_run_dir": None,
                         "imported": {"at": meta.get("imported_at"), "package_sha256": meta.get("package_sha256"), "verification": ver}})
        return rows

    # -- public light list
    def listing(self):
        es = self.entries()
        light = [{k: v for k, v in e.items() if not k.startswith("_")} for e in es]
        facets = {}
        for key, getter in (("environment", lambda e: e["environment"]), ("status", lambda e: e["status"]), ("skill_class", lambda e: e["skill_class"]),
                            ("capability_kind", lambda e: e.get("capability_kind")),
                            ("objective", lambda e: e["objective"]["name"]), ("situation", lambda e: e["objective"]["situation"]), ("run", lambda e: e["run_id"]),
                            ("model", lambda e: e["model"]), ("backend", lambda e: e["backend"]), ("search", lambda e: e["search"]), ("protocol", lambda e: e["protocol"]["label"]),
                            ("optimization", lambda e: e["optimization"]["status"]), ("version", lambda e: e["version"]), ("origin", lambda e: e["origin"]), ("knowledge", lambda e: e["knowledge"])):
            counts = {}
            for e in es:
                v = getter(e)
                if v is not None and v != "":
                    counts[str(v)] = counts.get(str(v), 0) + 1
            facets[key] = counts
        sources = {"libraries": [self.rel(x) for x in self.scan()["libraries"]], "runs": len(self.scan()["runs"]), "imported": sum(1 for e in es if e["kind"] == "imported")}
        return {"entries": light, "facets": facets, "status": {k: {"label": v["label"], "help": v["help"], "count": sum(1 for e in es if e["status"] == k)} for k, v in STATUS.items()},
                "skill_classes": SKILL_CLASS, "environments": {k: environment_info(k) for k in {e["environment"] for e in es if e["environment"]} | set(L.ENVIRONMENTS)},
                "sources": sources, "problems": self.problems[:50], "counts": {"total": len(es), "registered": sum(1 for e in es if e["registered"] and e["status"] != "diagnostic"),
                                                                                  "production": sum(1 for e in es if e["production_eligible"])}}

    # -- details
    def source(self, entry_id):
        e = self.find(entry_id)
        text, trunc = read_text(e.get("_source_path") or os.path.join(e["_dir"], "skill.py"))
        return text, trunc

    def detail(self, entry_id):
        e = self.find(entry_id)
        text, trunc = self.source(entry_id)
        d = {k: v for k, v in e.items() if not k.startswith("_")}
        env = environment_info(e["environment"])
        d["environment_info"] = {k: env[k] for k in ("id", "label", "known", "actions")}
        d["skill_api"] = env.get("skill_api")
        verified = None
        if text is not None and e.get("sha256") and not trunc:
            verified = source_hash(text) == e["sha256"]
        d["source"] = {"available": text is not None, "text": text, "truncated": trunc, "recorded_sha256": e.get("sha256"), "recomputed_sha256": source_hash(text) if text is not None and not trunc else None,
                       "hash_verified": verified, "analysis": analyse_source(text, e["environment"]) if text is not None else None,
                       "filename": f"{re.sub(r'[^A-Za-z0-9._-]+', '_', e['name'] or 'skill')}_{(e.get('sha256') or 'nohash')[:8]}.py"}
        d["fields"] = self._field_report(e)
        d["related"] = self._related(e)
        d["objective_detail"] = self._objective_detail(e)
        return d

    def _objective_detail(self, e):
        if e["kind"] == "library":
            obj = self._record(e).get("objective") or {}
            tw = self._twin(e) if e.get("_candidate_dir") else None
            if tw:
                c, _ = rj(os.path.join(tw[1], "candidate.json"))
                original, _ = rj(os.path.join(tw[2], "objectives", str((c or {}).get("objective_index", 0)), "objective.json"))
                if isinstance(original, dict):
                    return {**original, **obj}
            return obj
        if e["kind"] == "candidate":
            o, _ = rj(os.path.join(e["_run_dir"], "objectives", str((self._record(e) or {}).get("objective_index", 0)), "objective.json"))
            return o
        sk, _ = rj(os.path.join(e["_dir"], "skill.json"))
        return (sk or {}).get("objective") if isinstance(sk, dict) else None

    def _record(self, e):
        if e["kind"] == "library":
            r, _ = rj(os.path.join(e["_dir"], "record.json"))
            return r or {}
        if e["kind"] == "candidate":
            c, _ = rj(os.path.join(e["_dir"], "candidate.json"))
            return c or {}
        return {}

    def _field_report(self, e):
        """What the record says and what it does not (displayed honestly: missing fields are listed, never filled)."""
        rec = self._record(e)
        have, missing = [], []
        for label, ok in (("source", e["has"]["source"]), ("evaluation report", e["has"]["evaluation"]), ("parameter record", e["has"]["parameters"]), ("discovery history", e["has"]["history"]),
                          ("environment", e["environment_source"] == "recorded"), ("skill API version", bool(e.get("api_version"))), ("model", bool(e.get("model"))),
                          ("evaluation protocol", bool(e["protocol"].get("mode"))), ("source hash", bool(e.get("sha256")))):
            (have if ok else missing).append(label)
        extra = {}
        fp = rec.get("behaviour_fingerprint") or ((rec.get("evaluation") or {}).get("behaviour_fingerprint") if isinstance(rec.get("evaluation"), dict) else None)
        code_fp = rec.get("fingerprint")
        if e["kind"] == "library":
            extra = {"language": rec.get("language"), "provenance": scalars(rec.get("provenance")), "acceptance": rec.get("acceptance"), "revision_history": (rec.get("provenance") or {}).get("revision_history")}
            if e.get("_candidate_dir"):
                c, _ = rj(os.path.join(e["_candidate_dir"], "candidate.json"))
                c = c or {}
                extra["provenance"].update({"original_candidate": c.get("candidate_id"), "original_outcome": c.get("outcome")})
                extra["original_discovery_protocol"] = (e.get("_discovery_evaluation") or {}).get("protocol")
                if c.get("optimization"):
                    have.append("parameter optimization status")
                fp = fp or c.get("behaviour_fingerprint") or (e.get("_discovery_evaluation") or {}).get("behaviour_fingerprint")
                code_fp = code_fp or c.get("fingerprint")
        elif e["kind"] == "candidate":
            extra = {"candidate": {k: rec.get(k) for k in ("candidate_id", "outcome", "proposal", "revision", "version", "fingerprint", "behaviour_fingerprint", "generation_s", "screen_s", "evaluation_s",
                                                           "format_retries_used", "duplicate_attempt", "shortlist_rank", "best_so_far", "best_of_objective", "critic_verdict") if k in rec}}
        return {"have": have, "missing": missing, "behaviour_fingerprint": fp, "code_fingerprint": code_fp, **extra}

    def _related(self, e):
        """Other entries that share a run, a base candidate or a source hash with this one (links, not data)."""
        out = []
        for o in self.entries():
            if o["id"] == e["id"]:
                continue
            why = []
            if e.get("sha256") and o.get("sha256") == e["sha256"]:
                why.append("same source hash")
            if e["kind"] == "candidate" and o["kind"] == "candidate" and o.get("run") == e.get("run"):
                a, b = e.get("revision") or {}, o.get("revision") or {}
                if a.get("base") == o["id"].split(":")[-1] or b.get("base") == e["id"].split(":")[-1]:
                    why.append("base / optimized variant")
                if a.get("duplicate_of") == o["id"].split(":")[-1] or b.get("duplicate_of") == e["id"].split(":")[-1]:
                    why.append("duplicate")
            if e["kind"] == "library" and o["kind"] == "candidate" and o.get("run_id") == e.get("run_id") and o["sha256"] == e["sha256"]:
                why.append("generating candidate")
            if why:
                out.append({"id": o["id"], "name": o["name"], "status": o["status"], "why": ", ".join(why)})
        return out[:40]


# ---- evaluation presentation ------------------------------------------------------------------------------------------------------------------------

def humanize(name):
    return re.sub(r"[_]+", " ", name).strip().capitalize()


def requirement_label(base, env):
    own = (env.get("requirement_labels") or {}).get(base)
    if own:
        return own if isinstance(own, (list, tuple)) else (own, "Environment-specific")
    if base in REQUIREMENT_LABELS:
        return REQUIREMENT_LABELS[base]
    m = re.match(r"no_harm_(.+)$", base)
    if m:
        return (f"No harm to reference '{m.group(1)}'", "Reference-policy comparison")
    if base == "no_harm_outside_situation":
        return ("No harm outside the declared situation", "Outside-situation applicability")
    return (humanize(base), "Other")


def stage_of(name):
    if ":" in name:
        stage, base = name.split(":", 1)
        return {"dev_game": "dev_gameplay", "heldout_game": "heldout_gameplay"}.get(stage, stage), base
    return ("structural" if name.startswith("structural") else None), name


def infer_mode(ev):
    p = ev.get("protocol") if isinstance(ev.get("protocol"), dict) else {}
    if p.get("mode"):
        return p["mode"], False
    keys = set((ev.get("stages") or {}).keys()) | {stage_of(r.get("name", ""))[0] for r in ev.get("requirements") or [] if isinstance(r, dict)}
    for k, mode in (("dev_pcf", "ppo_relative"), ("heldout_pcf", "ppo_relative"), ("dev_cf", "specialist"), ("heldout_cf", "specialist"), ("dev_gameplay", "global"), ("heldout_gameplay", "global")):
        if k in keys:
            return mode, True
    return "global", True


def normalise_evaluation(ev, env_id="pacman", acceptance=None):
    """One presentation format for every evaluation report the repository wrote (older and newer protocols). Nothing is rewritten on disk; fields a report
    does not have stay None, and a stage the evaluation never reached is 'not_run', not 'failed'."""
    env = environment_info(env_id)
    reqs = [r for r in ev.get("requirements") or [] if isinstance(r, dict) and r.get("name")]
    mode, inferred = infer_mode(ev)
    p = ev.get("protocol") if isinstance(ev.get("protocol"), dict) else {}
    acc = acceptance or {}
    labels = {**STAGE_LABELS, **(env.get("stage_labels") or {})}
    order = list(MODE_STAGES.get(mode, MODE_STAGES["global"]))
    seen = []
    for r in reqs:
        s, _ = stage_of(r["name"])
        if s and s not in order and s not in seen:
            seen.append(s)
    order += seen
    by_stage = {}
    rows = []
    for r in reqs:
        s, base = stage_of(r["name"])
        label, cat = requirement_label(base, env)
        row = {"name": r["name"], "base": base, "stage": s, "label": label, "category": cat, "value": r.get("value"), "threshold": r.get("threshold"), "op": r.get("op"),
               "passed": bool(r.get("passed")), "detail": r.get("detail")}
        rows.append(row)
        by_stage.setdefault(s, []).append(row)
    last = ev.get("last_stage")
    last_i = order.index(last) if last in order else None
    stages = []
    for s in order:
        sr = by_stage.get(s, [])
        raw = (ev.get("stages") or {}).get(s)
        if sr:
            status = "passed" if all(x["passed"] for x in sr) else "failed"
        elif isinstance(raw, dict) and raw.get("skipped"):
            status = "not_run"
        elif last_i is not None and order.index(s) > last_i:
            status = "not_run"
        elif last_i is None:
            status = "unknown"
        else:
            status = "unknown"
        stages.append({"key": s, "label": labels.get(s, humanize(s)), "status": status, "met": sum(1 for x in sr if x["passed"]), "total": len(sr),
                       "facts": scalars(raw) if isinstance(raw, dict) else {}, "seed": (raw or {}).get("seed") if isinstance(raw, dict) else None})
    refs = [{"name": x.get("name"), "run": x.get("run"), "algorithm": x.get("algorithm"), "reward_objective": x.get("reward_objective"), "eval_hash": x.get("eval_hash"),
             "model_sha256": (x.get("model_sha256") or "")[:16] or None} for x in (p.get("references") or []) if isinstance(x, dict)]
    version = p.get("ppo_relative_protocol") or p.get("specialist_protocol")
    cfg_hash = (ev.get("config") or {}).get("config_hash") if isinstance(ev.get("config"), dict) else None
    protocol = {"mode": mode, "mode_inferred": inferred, "hash": p.get("protocol_hash") or acc.get("protocol_hash"), "version": version, "evaluator_version": ev.get("evaluator_version") or acc.get("evaluator_version"),
                "evidence_level": p.get("evidence_level") or acc.get("evidence_level"), "outcome": p.get("outcome"), "confirm_seeds": p.get("confirm_seeds") or ([p["confirm_seed"]] if p.get("confirm_seed") else None),
                "confirm_seeds_fresh": p.get("confirm_seeds_fresh", p.get("confirm_seed_fresh")), "config_hash": p.get("config_hash") or cfg_hash, "references": refs,
                "recorded": bool(p), "note": None if p else "this report predates the protocol block: the mode is inferred from its stages and no protocol hash was recorded"}
    protocol["comparability_key"] = "|".join(str(x) for x in (env_id, mode, protocol["hash"] or f"config:{protocol['config_hash']}", protocol["evaluator_version"], version,
                                                             ",".join(sorted(f"{r['name']}:{r['model_sha256']}" for r in refs))))
    ob = ev.get("objective") if isinstance(ev.get("objective"), dict) else {}
    cats = {}
    for r in rows:
        cats.setdefault(r["category"], []).append(r)
    return {"available": True, "accepted": ev.get("accepted"), "status": ev.get("status"), "last_stage": last, "protocol": protocol, "stages": stages, "requirements": rows,
            "categories": [{"category": c, "passed": sum(1 for x in v if x["passed"]), "total": len(v)} for c, v in cats.items()],
            "failed": [r["name"] for r in rows if not r["passed"]], "profile": ev.get("profile"),
            "objective": {k: ob.get(k) for k in ("name", "situation", "metric", "min_coverage", "min_effect", "description")},
            "evidence": ev.get("evidence"), "scenarios": ev.get("scenarios"), "failure_examples": [x if isinstance(x, (str, dict)) else str(x) for x in (ev.get("failure_examples") or [])[:12]],
            "feedback": (ev.get("feedback") or "")[:MAX_TEXT_SHOWN], "behaviour_fingerprint": ev.get("behaviour_fingerprint"), "source_sha256": ev.get("source_sha256"),
            "candidate_id": ev.get("candidate_id"), "report_version": ev.get("version"), "has_diagnostics": bool(ev.get("diagnostics")), "environment": env_id}


def comparability(a, b):
    """Reasons two evaluation payloads must not be read as the same measurement (empty list: comparable)."""
    out = []
    if not a.get("available") or not b.get("available"):
        return ["at least one has no evaluation report"]
    pa, pb = a["protocol"], b["protocol"]
    if a["environment"] != b["environment"]:
        out.append(f"environments differ ({a['environment']} / {b['environment']})")
    if pa["mode"] != pb["mode"]:
        out.append(f"evaluation modes differ ({pa['mode']} / {pb['mode']})")
    if pa["hash"] != pb["hash"] or (pa["hash"] is None and pa["config_hash"] != pb["config_hash"]):
        out.append(f"protocol hashes differ ({pa['hash'] or 'none recorded'} / {pb['hash'] or 'none recorded'})")
    if pa["evaluator_version"] != pb["evaluator_version"]:
        out.append(f"evaluator versions differ ({pa['evaluator_version']} / {pb['evaluator_version']})")
    if pa["version"] != pb["version"]:
        out.append(f"protocol versions differ ({pa['version']} / {pb['version']})")
    ra, rb = sorted(f"{r['name']}:{r['model_sha256']}" for r in pa["references"]), sorted(f"{r['name']}:{r['model_sha256']}" for r in pb["references"])
    if ra != rb:
        out.append("reference policies differ")
    oa, ob = a["objective"], b["objective"]
    if any(oa.get(k) != ob.get(k) for k in ("name", "situation", "metric")):
        out.append("objectives differ (name, situation or metric)")
    if (pa["mode_inferred"] or pb["mode_inferred"]) and not out:
        out.append("a protocol was inferred, not recorded, for at least one of them")
    return out


# ---- catalogue: evaluation, history, parameters, diff, compare ----------------------------------------------------------------------------------------

def _twin_candidate(self, e):
    """The discovery candidate a registered skill came from (same run id and source hash), or None."""
    if e["kind"] == "candidate":
        return os.path.basename(e["_dir"]), e["_dir"], e["_run_dir"]
    if e["kind"] != "library" or not e.get("_run_dir"):
        return None
    if e.get("_candidate_dir"):
        return os.path.basename(e["_candidate_dir"]), e["_candidate_dir"], e["_run_dir"]
    if e["status"] == "experimental":
        return None
    cdir = os.path.join(e["_run_dir"], "candidates")
    try:
        names = sorted(os.listdir(cdir))
    except OSError:
        return None
    # a record registered later by a recovery tool names its candidate explicitly; that candidate keeps its historical outcome
    # (for example registration_refused) and is still the record's source
    recovered = ((self._record(e).get("provenance") or {}).get("recovered_registration") or {}).get("candidate")
    for n in names:
        c, _ = rj(os.path.join(cdir, n, "candidate.json"))
        if isinstance(c, dict) and c.get("sha256") == e["sha256"] and (c.get("outcome") == "accepted" or n == recovered):
            return n, os.path.join(cdir, n), e["_run_dir"]
    return None


def evaluation(self, entry_id):
    e = self.find(entry_id)
    ev, acc = None, None
    if e["kind"] == "library":
        rec = self._record(e)
        ev, acc = rec.get("evaluation"), rec.get("acceptance")
        where = "record.json (evaluation report stored at registration)"
        if not ev and e.get("_discovery_evaluation"):
            ev, acc = e["_discovery_evaluation"], None
            where = f"original discovery candidate {os.path.basename(e['_candidate_dir'])}/evaluation.json; subsequent registration is experimental"
    elif e["kind"] == "candidate":
        ev, st = rj(os.path.join(e["_dir"], "evaluation.json"))
        where = "evaluation.json"
        if ev is None:
            return {"available": False, "reason": ("evaluation.json is still being written or unreadable" if st == "unreadable" else
                                                   "this candidate was not fully evaluated (" + "; ".join(e["reasons"]) + ")"), "environment": e["environment"],
                    "screening": {"requirements": e["requirements"], "failed": e["failed_requirements"], "last_stage": e["last_stage"], "note": "development screening summary from candidate.json"}}
    else:
        ev, st = rj(os.path.join(e["_dir"], "evaluation.json"))
        where = "evaluation.json inside the imported package (claimed, not verified here)"
        if ev is None:
            return {"available": False, "reason": "the package carries no evaluation report", "environment": e["environment"]}
    if not isinstance(ev, dict):
        return {"available": False, "reason": "no evaluation report recorded", "environment": e["environment"]}
    out = normalise_evaluation(ev, e["environment"] or "pacman", acc)
    out["source"] = where
    out["untrusted"] = e["kind"] == "imported"
    return out


def _lineage(self, run_dir, objective_index):
    rows = []
    cdir = os.path.join(run_dir, "candidates")
    for n in sorted(os.listdir(cdir)) if os.path.isdir(cdir) else []:
        c, _ = rj(os.path.join(cdir, n, "candidate.json"))
        if not isinstance(c, dict) or c.get("objective_index") != objective_index:
            continue
        kind = "optimized variant" if c.get("base_candidate") else "revision" if re.fullmatch(r"\d+_v\d+", n) else "independent proposal" if re.fullmatch(r"\d+_s\d+", n) else "candidate"
        entry = self.discovery_entry(run_dir, n)
        rows.append({"id": n, "relation": kind, "outcome": c.get("outcome"), "sha256": (c.get("sha256") or "")[:12], "proposal": c.get("proposal"), "revision": c.get("revision"),
                     "base": c.get("base_candidate"), "duplicate_of": c.get("duplicate_of") or c.get("behaviour_duplicate_of"), "best_so_far": c.get("best_so_far"),
                     "last_stage": c.get("last_stage"), "shortlist_rank": c.get("shortlist_rank"), "entry_id": entry["id"] if entry else f"cand:{self.rel(run_dir)}:{n}"})
    return rows


def history(self, entry_id):
    e = self.find(entry_id)
    tw = _twin_candidate(self, e)
    if e["kind"] == "imported" or not tw:
        return {"available": False, "reason": "no discovery run is recorded for this entry" if e["kind"] != "imported" else "imported packages carry no discovery run"}
    cid, cdir, rdir = tw
    info = self.run_info(rdir)
    cand, _ = rj(os.path.join(cdir, "candidate.json"))
    cand = cand or {}
    oi = str(cand.get("objective_index", 0))
    workflow = cand.get("search") or info["search"] or ("independent" if re.fullmatch(r"\d+_s\d+(_p)?", cid) else "refine" if re.fullmatch(r"\d+_v\d+", cid) else "unknown")
    odir = os.path.join(rdir, "objectives", oi)
    search, _ = rj(os.path.join(odir, "search.json"))
    curr, _ = (None, None)
    for f in sorted(os.listdir(odir)) if os.path.isdir(odir) else []:
        if f.startswith("curriculum_response"):
            curr = read_text(os.path.join(odir, f), 12000)[0]
            break
    prop, _ = rj(os.path.join(cdir, "proposal.json"))
    critique, _ = rj(os.path.join(cdir, "critique.json"))
    responses = []
    for f in sorted(os.listdir(cdir)) if os.path.isdir(cdir) else []:
        if re.fullmatch(r"(programmer|critic)_response\d+\.txt", f):
            t, trunc = read_text(os.path.join(cdir, f), 16000)
            responses.append({"file": f, "role": f.split("_")[0], "text": t, "truncated": trunc})
    from skillforge.llm_calls import load_calls
    calls, st = rj(os.path.join(rdir, "llm_calls.json"))
    recovered = load_calls(rdir)
    if recovered and (not isinstance(calls, list) or len(recovered) > len(calls)):
        calls, st = recovered, "ok"
    mine, total = [], 0
    if isinstance(calls, list):
        total = len(calls)
        for i, c in enumerate(calls):
            if isinstance(c, dict) and (c.get("meta") or {}).get("candidate") == cid:
                parse = c.get("parse") or {}
                mine.append({"index": i, "role": c.get("role"), "model": c.get("model"), "seed": c.get("seed"), "settings": c.get("settings"), "duration_s": c.get("duration_s"),
                             "completion_tokens": c.get("completion_tokens"), "prompt_tokens": c.get("prompt_tokens"), "finish_reason": c.get("finish_reason"), "ok": c.get("ok"),
                             "parse_ok": parse.get("ok"), "problems": parse.get("problems"), "meta": c.get("meta"), "prompt_chars": c.get("prompt_chars"),
                             "response": (c.get("response") or "")[:6000], "response_truncated": len(c.get("response") or "") > 6000,
                             "structured": c.get("structured"), "schema": c.get("schema"), "schema_sha256": c.get("schema_sha256")})
    events = []
    ev_path = os.path.join(rdir, "events.jsonl")
    partial_lines = 0
    t, _ = read_text(ev_path, 2_000_000)
    for line in (t or "").splitlines():
        try:
            x = json.loads(line)
        except ValueError:
            partial_lines += 1
            continue
        if isinstance(x, dict) and (x.get("candidate") == cid or x.get("kind") in ("objective", "result")):
            events.append(x)
    result, _ = rj(os.path.join(rdir, "result.json"))
    rob = ((result or {}).get("objectives") or [])
    final = rob[int(oi)] if oi.isdigit() and int(oi) < len(rob) and isinstance(rob[int(oi)], dict) else None
    disc = (info and rj(os.path.join(rdir, "run.json"))[0] or {}).get("config", {}).get("discovery", {}) if info else {}
    keys = ("search", "sampling_budget", "shortlist", "optimize_parameters", "optimizer_max_evaluations", "optimizer_total_evaluations", "optimizer_grid", "max_revisions", "max_programmer_calls",
            "proposals_per_revision", "duplicate_retries", "format_retries", "critic_mode", "knowledge", "objective_policy", "structured_output", "parameter_declarations")
    return {"available": True, "candidate_id": cid, "workflow": workflow, "has_critic": bool(critique) or any(r["role"] == "critic" for r in responses) or (disc.get("critic_mode") not in (None, "none")),
            "run": {k: v for k, v in info.items() if k not in ("objectives",)}, "objective": info["objectives"].get(oi), "curriculum_response": curr,
            "proposal": prop, "candidate": {k: v for k, v in cand.items() if k not in ("declaration", "optimization", "parameter_sensitivity")}, "critique": critique,
            "responses": responses, "calls": mine, "calls_total": total, "calls_state": st, "calls_note": None if mine or total == 0 else "this run's call log does not attribute calls to candidates (older run)",
            "events": events[:120], "event_lines_unreadable": partial_lines, "search": search, "settings": {k: disc.get(k) for k in keys if k in disc}, "final": final, "run_status": info["status"],
            "lineage": _lineage(self, rdir, cand.get("objective_index", 0)), "run_complete": info["complete"],
            "note": None if info["complete"] else "the run has no result.json yet: it may still be running, so this history can be partial"}


def call_prompt(self, entry_id, index):
    e = self.find(entry_id)
    tw = _twin_candidate(self, e)
    if not tw:
        raise SkillError("no discovery run for this entry", 404)
    from skillforge.llm_calls import load_calls
    calls = load_calls(tw[2])
    if not calls:
        calls, _ = rj(os.path.join(tw[2], "llm_calls.json"))
    if not isinstance(calls, list) or not (0 <= index < len(calls)) or (calls[index].get("meta") or {}).get("candidate") != tw[0]:
        raise SkillError("no such call for this candidate", 404)
    msgs = calls[index].get("messages") or []
    return {"index": index, "schema": calls[index].get("schema"), "schema_sha256": calls[index].get("schema_sha256"),
            "messages": [{"role": m.get("role"), "content": (m.get("content") or "")[:60000], "chars": len(m.get("content") or "")} for m in msgs if isinstance(m, dict)]}


def parameters(self, entry_id):
    e = self.find(entry_id)
    tw = _twin_candidate(self, e)
    d = tw[1] if tw else e["_dir"] if e["kind"] == "imported" else None
    src, _ = self.source(entry_id)
    static = analyse_source(src, e["environment"])["parameters"] if src else []
    out = {"available": False, "static_declarations": static, "skill_class": e["skill_class"], "optimization": e["optimization"]}
    if d is None:
        out["reason"] = "no parameter record"
        return out
    p, st = rj(os.path.join(d, "parameters.json"))
    cand, _ = rj(os.path.join(d, "candidate.json"))
    cand = cand or {}
    run_search = None
    if tw:
        run_search, _ = rj(os.path.join(tw[2], "objectives", str(cand.get("objective_index", 0)), "search.json"))
    out["eligibility"] = {"declaration": cand.get("declaration"), "optimization": cand.get("optimization"), "sensitivity": cand.get("parameter_sensitivity"),
                          "run_level": {k: (run_search or {}).get(k) for k in ("declaration_mode", "declaring_candidates", "declaration_status", "eligible_for_optimization", "optimization_attempts",
                                                                              "candidates_with_changed_parameters", "parameter_values_changed", "optimization_skipped", "valid_unused_parameters",
                                                                              "optimizer_evaluations", "optimizer_equivalent_skipped") if run_search and k in run_search}}
    if not isinstance(p, dict):
        optimization = cand.get("optimization") or {}
        if st == "unreadable":
            out["reason"] = "parameters.json is still being written or unreadable"
        elif optimization.get("reason"):
            out["reason"] = f"Parameter optimization {optimization.get('status') or 'status not recorded'}: {humanize(optimization['reason'])}. No parameter search trace was recorded."
        elif tw and self.run_info(tw[2]).get("optimize_parameters") is False:
            out["reason"] = "Parameter optimization was disabled in the discovery run configuration."
        else:
            out["reason"] = "no parameter search was recorded for this candidate"
        return out
    trace, sweep = [], {}
    for t in p.get("trace") or []:
        if not isinstance(t, dict):
            continue
        fit = t.get("fitness") or {}
        row = {"label": t.get("label"), "values": t.get("values"), "requirements_met": fit.get("requirements_met"), "requirements_total": fit.get("requirements_total"), "net": fit.get("net"), "net_lb": fit.get("net_lb"),
               "failed": fit.get("failed"), "all_passed": fit.get("all_passed"), "skipped": t.get("skipped"), "sha256": (fit.get("sha256") or "")[:12], "fingerprint": fit.get("fingerprint"), "structural_ok": fit.get("structural_ok")}
        trace.append(row)
        for name, v in (t.get("values") or {}).items():
            if isinstance(v, (int, float)):
                sweep.setdefault(name, []).append({"value": v, "requirements_met": row["requirements_met"], "requirements_total": row["requirements_total"], "net_lb": row["net_lb"], "label": row["label"]})
    # parameters.json names the BASE candidate in both the base and the optimized variant; only the variant's own candidate.json has base_candidate
    base_id = cand.get("base_candidate")
    opt_id = None
    if tw and not base_id:
        for n in (os.listdir(os.path.dirname(d)) if os.path.isdir(os.path.dirname(d)) else []):
            c2, _ = rj(os.path.join(os.path.dirname(d), n, "candidate.json"))
            if isinstance(c2, dict) and c2.get("base_candidate") == tw[0]:
                opt_id = n
    ids = {"base": base_id or (tw[0] if tw else None), "optimized": (tw[0] if base_id else opt_id) if tw else None}
    summaries = {}
    for role, cid in ids.items():
        if cid and tw:
            ev, _ = rj(os.path.join(os.path.dirname(d), cid, "evaluation.json"))
            c2, _ = rj(os.path.join(os.path.dirname(d), cid, "candidate.json"))
            summaries[role] = {"candidate_id": cid, "entry_id": f"cand:{self.rel(tw[2])}:{cid}", "sha256": (c2 or {}).get("sha256"), "outcome": (c2 or {}).get("outcome"), "last_stage": (c2 or {}).get("last_stage"),
                               "failed_requirements": (c2 or {}).get("failed_requirements"), "evaluated": isinstance(ev, dict), "requirements": self._req_counts((ev or {}).get("requirements")),
                               "accepted": (ev or {}).get("accepted") if isinstance(ev, dict) else None}
    out.update({"available": True, "declared": p.get("declared"), "base_values": p.get("base_values"), "chosen_values": p.get("chosen_values"), "changed": p.get("changed"), "reason": p.get("reason"),
                "evaluations": p.get("evaluations"), "budget": p.get("budget"), "grid_points": p.get("grid_points"), "equivalent_skipped": p.get("equivalent_skipped"), "unusable_skipped": p.get("unusable_skipped"),
                "problems": p.get("problems"), "evidence_note": p.get("evidence"), "seconds": p.get("seconds"), "base_sha256": p.get("base_sha256"), "trace": trace, "sweep": sweep,
                "before_after": summaries, "diff_ids": [summaries[k]["entry_id"] for k in ("base", "optimized") if k in summaries]})
    return out


def diff(self, a_id, b_id):
    ta, _ = self.source(a_id)
    tb, _ = self.source(b_id)
    if ta is None or tb is None:
        raise SkillError("a source is not available for one of the two entries", 404)
    lines = list(difflib.unified_diff(ta.splitlines(), tb.splitlines(), fromfile=a_id.split(":")[-1], tofile=b_id.split(":")[-1], lineterm="", n=3))
    return {"a": a_id, "b": b_id, "identical": ta == tb, "same_normalized_hash": source_hash(ta) == source_hash(tb), "lines": lines[:MAX_DIFF_LINES], "truncated": len(lines) > MAX_DIFF_LINES,
            "added": sum(1 for x in lines if x.startswith("+") and not x.startswith("+++")), "removed": sum(1 for x in lines if x.startswith("-") and not x.startswith("---"))}


def compare(self, ids):
    if not 2 <= len(ids) <= 6:
        raise SkillError("choose between 2 and 6 skills to compare", 400)
    rows, evals = [], []
    for i in ids:
        e = self.find(i)
        ev = self.evaluation(i)
        evals.append(ev)
        ob = e["objective"]
        reqs = {r["base"]: r for r in ev.get("requirements", [])} if ev.get("available") else {}
        pick = {k: reqs[k]["value"] for k in ("coverage", "objective_effect", "success_fraction", "margin_over_random", "net_benefit", "pellet_advantage") if k in reqs} if reqs else {}
        rows.append({"id": i, "name": e["name"], "status": e["status"], "skill_class": e["skill_class"], "environment": e["environment"], "objective": ob, "model": e["model"], "search": e["search"],
                     "sha256": e["sha256"], "version": e["version"], "protocol": (ev.get("protocol") if ev.get("available") else e["protocol"]), "evaluated": bool(ev.get("available")),
                     "accepted": ev.get("accepted") if ev.get("available") else None, "last_stage": ev.get("last_stage") if ev.get("available") else e["last_stage"],
                     "requirements": (self._req_counts(ev["requirements"]) if ev.get("available") else e["requirements"]), "failed": ev.get("failed") if ev.get("available") else e["failed_requirements"],
                     "measurements": pick, "optimization": e["optimization"], "behaviour_fingerprint": (self._field_report(e) or {}).get("behaviour_fingerprint"), "provenance": e["skill_class"],
                     "stages": [{"key": s["key"], "status": s["status"]} for s in ev.get("stages", [])] if ev.get("available") else []})
    warnings = []
    envs = {r["environment"] for r in rows}
    if len(envs) > 1:
        warnings.append(f"The skills belong to different environments ({', '.join(sorted(map(str, envs)))}); they are not alternatives for one task.")
    if len({json.dumps(r["objective"], sort_keys=True) for r in rows}) > 1:
        warnings.append("The objectives differ (name, situation or metric), so these are not implementations of the same capability.")
    seen = set()
    for i in range(1, len(evals)):
        for why in comparability(evals[0], evals[i]):
            if why not in seen:
                seen.add(why)
                warnings.append(f"{rows[0]['name']} and {rows[i]['name']}: {why}.")
    if any(r["status"] in ("imported_unverified",) for r in rows):
        warnings.append("An imported skill's reports are the package's claims and were not verified here.")
    if any(r["sha256"] and r["sha256"] == rows[0]["sha256"] for r in rows[1:]):
        warnings.append("Two entries have the same source hash: they are the same program.")
    comparable = not warnings
    return {"rows": rows, "warnings": warnings, "comparable": comparable,
            "reading": ("The reports share environment, objective, protocol and references; the measurements are the same kind of evidence, still from different skills on the same pools."
                        if comparable else "At least one difference above means the measurements are not the same evidence. They are listed side by side and deliberately not ranked."),
            "diffs": [self.diff(ids[0], i) if self.source(i)[0] is not None and self.source(ids[0])[0] is not None else {"a": ids[0], "b": i, "lines": [], "identical": None, "missing": True} for i in ids[1:]]}


for _f in (evaluation, history, call_prompt, parameters, diff, compare):
    setattr(Catalogue, _f.__name__, _f)
Catalogue._twin = _twin_candidate


# ---- manifests ------------------------------------------------------------------------------------------------------------------------------------

EXPERIMENTAL_ORIGIN = "llm_experimental"         # the origin of experimental (capability_v1) skills, as the skill library records it


def mixed_manifest_problem(m):
    """Why a mixed-tier manifest file cannot be trusted, or None. The same check the skill library's verify_manifest makes, read only:
    the manifest_hash is the SHA-256 of the canonical JSON of everything else, and the capabilities take action indices 5, 6, ..."""
    try:
        body = {k: v for k, v in m.items() if k != "manifest_hash"}
        canon = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        if hashlib.sha256(canon.encode()).hexdigest() != m.get("manifest_hash"):
            return "manifest hash does not match its contents"
        if [r["action_index"] for r in m["skills"]] != list(range(5, 5 + len(m["skills"]))):
            return "manifest action indices are not contiguous from 5"
    except (KeyError, TypeError, ValueError, AttributeError) as e:
        return f"unreadable manifest ({type(e).__name__})"
    return None


def manifest_name_ok(file_name, data):
    """A manifest file is named after its own hash. A mixed manifest may also carry the explicit name mixed_manifest.json (snapshot_mixed --out);
    its hash is still verified against its contents, so the name is the only thing relaxed."""
    declared = str(data.get("manifest_hash") or "")
    stem = file_name[:-5] if file_name.endswith(".json") else file_name
    return bool(declared) and (stem.endswith(declared) or (data.get("tier") == "mixed" and file_name == "mixed_manifest.json"))


def manifests(self):
    rows = []
    for lib in self.scan()["libraries"] + self.scan().get("experimental_libraries", []):      # an experimental library freezes its sets (1-capability sets) the same way
        mdir = os.path.join(lib, "manifests")
        if not os.path.isdir(mdir):
            continue
        for n in sorted(os.listdir(mdir)):
            if not n.endswith(".json"):
                continue
            m, st = rj(os.path.join(mdir, n))
            if not isinstance(m, dict):
                self.problems.append(f"{self.rel(lib)}/manifests/{n} is {st}")
                continue
            rows.append({"id": f"man:{self.rel(lib)}:{n}", "file": f"{self.rel(lib)}/manifests/{n}", "library": self.rel(lib), "bundled": self.is_bundled(lib), "manifest_hash": m.get("manifest_hash"), "production": m.get("production"), "tier": m.get("tier"),
                         "skills": [{"name": s.get("name"), "skill_id": s.get("skill_id"), "version": s.get("version"), "origin": s.get("origin")} for s in m.get("skills") or [] if isinstance(s, dict)],
                         "action_space_size": m.get("action_space_size"), "api_version": m.get("api_version")})
    for path in self.scan().get("mixed_manifests", []):
        m, st = rj(path)
        if not isinstance(m, dict) or m.get("tier") != "mixed":
            continue                                    # a file with a mixed-looking name that is not a mixed-tier manifest
        why = mixed_manifest_problem(m)                 # the recorded manifest_hash must match the content; never list an altered manifest
        if why:
            self.problems.append(f"{self.rel(path)} is not a valid mixed manifest: {why}")
            continue
        folder, n = os.path.dirname(path), os.path.basename(path)
        skills = [s for s in m.get("skills") or [] if isinstance(s, dict)]
        rows.append({"id": f"man:{self.rel(folder)}:{n}", "file": self.rel(path), "library": self.rel(folder), "bundled": self.is_bundled(path),   # hybrid.library = the manifest's folder (MixedLibrary root)
                     "manifest_hash": m.get("manifest_hash"), "production": m.get("production"), "tier": "mixed",
                     "experimental": any(s.get("origin") == EXPERIMENTAL_ORIGIN or s.get("tier") == "experimental" for s in skills),
                     "skills": [{"name": s.get("name"), "skill_id": s.get("skill_id"), "version": s.get("version"), "origin": s.get("origin")} for s in skills],
                     "action_space_size": m.get("action_space_size"), "api_version": m.get("api_version")})
    return {"manifests": rows, "problems": self.problems[:30]}


def manifest(self, man_id):
    m = next((x for x in self.manifests()["manifests"] if x["id"] == man_id), None)
    if m is None:
        raise SkillError(f"no manifest {man_id!r}", 404)
    path = self._abs(m["file"])
    data, _ = rj(path)
    lib_dir = self._abs(m["library"])
    problems, skills = [], []
    declared = data.get("manifest_hash")
    if declared and not manifest_name_ok(os.path.basename(path), data):
        problems.append(f"the file name does not end with the recorded manifest_hash {declared[:16]}…")
    entries = self.entries()
    mixed = data.get("tier") == "mixed"
    for s in data.get("skills") or []:
        if not isinstance(s, dict):
            continue
        # a mixed manifest's rows live in their own source libraries (row.library), not in the manifest's folder
        row_lib = (self._resolve_lib_path(s["library"]) if mixed and s.get("library") else None) or lib_dir
        row_lib_rel = self.rel(row_lib) if mixed else m["library"]
        rec_path = os.path.join(row_lib, "skills", str(s.get("skill_id")), f"v{s.get('version')}", "record.json")
        rec, rst = rj(rec_path) if re.fullmatch(r"[A-Za-z0-9_.-]+", str(s.get("skill_id"))) else (None, "missing")
        src_text, _ = read_text(os.path.join(os.path.dirname(rec_path), "skill.py"))
        recomputed = source_hash(src_text) if src_text is not None else None
        if rec is None:
            check = "library record not found" if rst == "missing" else "library record unreadable"
        elif rec.get("sha256") != s.get("sha256"):
            check = "MISMATCH: the library record has a different hash"
        elif recomputed is not None and recomputed != s.get("sha256"):
            check = "MISMATCH: the stored source hashes differently"
        else:
            check = "verified against the library record" + (" and its source" if recomputed else "")
        entry = next((e for e in entries if e["kind"] == "library" and e["sha256"] == s.get("sha256") and e.get("library") == row_lib_rel), None)
        skills.append({**{k: s.get(k) for k in ("skill_id", "version", "sha256", "name", "origin", "action_index", "acceptance_mode", "profile")}, "check": check,
                       "entry_id": entry["id"] if entry else None, "entry_status": entry["status"] if entry else None, "capability_kind": entry.get("capability_kind") if entry else None,
                       "production_eligible": bool(entry and entry["production_eligible"])})
    non_prod = [s["name"] or s["skill_id"] for s in skills if not s["production_eligible"]]
    prims = data.get("primitive_actions") or []
    amap = [{"index": i, "kind": "primitive", "name": a} for i, a in enumerate(prims)] + [{"index": s.get("action_index"), "kind": "skill", "name": f"{s['skill_id']}@v{s['version']}"} for s in skills]
    return {"id": man_id, "file": m["file"], "library": m["library"], "manifest_hash": declared, "production": data.get("production"), "api_version": data.get("api_version"), "language": data.get("language"),
            "n_primitive": data.get("n_primitive"), "action_space_size": data.get("action_space_size"), "skill_information": data.get("skill_information"),
            "environment": {"id": "pacman", "source": "assumed: manifests do not record an environment; this checkout has one skill API (version %s)" % (data.get("api_version") or "?")},
            "skills": skills, "action_map": amap, "problems": problems,
            "eligibility": {"production_manifest": data.get("production") is True,
                            "reason": ("the manifest says production = true" if data.get("production") is True else "the manifest says production = false: loading it for hybrid PPO needs hybrid.allow_non_production") +
                                      (f"; skills that are not registered production skills: {', '.join(map(str, non_prod))}" if non_prod else "")},
            "experiments": [{"id": x["id"], "name": x["name"]} for x in self._hybrid_experiments() if (x["hybrid"] or {}).get("manifest_hash") == declared],
            "note": "Read-only. A manifest is frozen when it is written (python -m skillforge.discovery library snapshot); this page cannot create, edit or approve one."}


# ---- hybrid PPO connections -------------------------------------------------------------------------------------------------------------------------

def _hybrid_experiments(self):
    lib = L.Library(runs_dir=self.runs_dir)
    return [e for e in lib.entries() if e.get("hybrid")]


def usage_rows(t):
    """Selection, availability and commitment of one telemetry summary (hybrid_telemetry.json or one suite of hybrid_eval.jsonl), as recorded."""
    acts = {a["name"]: a for a in t.get("actions") or [] if isinstance(a, dict) and "name" in a}
    prim = [n for n in acts if "@" not in n]
    c = t.get("commitment") or {}
    return {"decisions": t.get("steps"), "episodes": t.get("episodes"), "primitive_share": sum(acts[n].get("chosen_rate") or 0 for n in prim),
            "skills": {n: {"chosen_share": a.get("chosen_rate"), "available_share": a.get("available_rate"), "chosen_when_available": a.get("chosen_when_available"),
                           "mean_run_length": ((c.get("per_skill") or {}).get(n) or {}).get("mean_run_length"), "max_run_length": ((c.get("per_skill") or {}).get(n) or {}).get("max_run_length"),
                           "reselect_rate": ((c.get("per_skill") or {}).get(n) or {}).get("reselect_rate_when_available")} for n, a in acts.items() if "@" in n},
            "primitives": {n: acts[n].get("chosen_rate") for n in prim}, "skill_selection_rate": t.get("skill_selection_rate"), "never_chosen": t.get("never_chosen_skills"),
            "commitment": {"mean_run_length": c.get("mean_run_length"), "max_run_length": c.get("max_run_length"), "histogram": c.get("run_length_histogram"), "skill_runs": c.get("skill_runs"),
                           "reselect_rate": c.get("reselect_rate_when_available")}, "interpreter_steps_per_decision": t.get("mean_interpreter_steps")}


def _exp_dir(self, lib, e):
    if e["source"] == "local":
        return os.path.join(self.runs_dir, e["name"])
    if e["source"] == "imported":
        return os.path.join(lib.import_dir, e["id"].split(":", 1)[1])
    return None


def circumstances_for(self, tele):
    """Circumstance tables from an analysis file under runs/diagnostics/*/summary.json, accepted only when its recorded training telemetry equals this run's (same decisions,
    skill runs and skill steps). They come from a replay of the saved model, not from training."""
    root = os.path.join(self.runs_dir, "diagnostics")
    if not tele or not os.path.isdir(root):
        return None
    for n in sorted(os.listdir(root)):
        p = os.path.join(root, n, "summary.json")
        s, _ = rj(p) if os.path.exists(p) else (None, None)
        t = (s or {}).get("telemetry_training") if isinstance(s, dict) else None
        if isinstance(t, dict) and t.get("steps") == tele.get("steps") and t.get("skill_runs") == (tele.get("commitment") or {}).get("skill_runs") and t.get("skill_steps") == (tele.get("commitment") or {}).get("skill_steps"):
            rep = (s.get("replay") or {}).get("recorded/det_noop30")
            if rep:
                return {"file": f"{n}/summary.json", "suite": "det_noop30", "agreement": {k: rep["agreement"].get(k) for k in ("steps", "share_primitive", "share_clone", "share_flee", "executed_equals_controller")},
                        "by_circumstance": {k: v for k, v in (rep.get("by_circumstance") or {}).items() if k in ("danger", "level_progress", "lives", "frightened")},
                        "note": "from a replay of the saved final model on its recorded evaluation suite (an analysis file), not recorded during training; it is not a causal statement."}
    return None


def experiments_for(self, entry_id):
    e = self.find(entry_id)
    lib = L.Library(runs_dir=self.runs_dir)
    rows = []
    for x in self._hybrid_experiments():
        h = x["hybrid"]
        match = next((s for s in h.get("skills") or [] if e.get("sha256") and s.get("sha256") == e["sha256"]), None)
        if not match and e["kind"] == "library":
            match = next((s for s in h.get("skills") or [] if s.get("skill_id") == e["skill_id"] and s.get("version") == e["version"] and not s.get("sha256")), None)
        if not match:
            continue
        d = self._exp_dir(lib, x)
        tele, _ = rj(os.path.join(d, "hybrid_telemetry.json")) if d else (None, None)
        name = f"{match['skill_id']}@v{match['version']}"
        use = usage_rows(tele)["skills"].get(name) if isinstance(tele, dict) else None
        amap = h.get("action_map") or []
        rows.append({"experiment_id": x["id"], "name": x["name"], "source": x["source"], "hybrid_enabled": h["enabled"], "manifest_hash": h.get("manifest_hash"), "seed": x.get("seed"),
                     "skill": {"skill_id": match["skill_id"], "version": match["version"], "sha256": match.get("sha256"), "action_index": amap.index(name) if name in amap else None},
                     "role": ("hand-written diagnostic positive control" if e["status"] == "diagnostic" else "registered production skill" if e["status"] == "registered_production" else
                              "skill with status: " + STATUS[e["status"]]["label"].lower()), "allow_non_production": h.get("allow_non_production"),
                     "usage_training": use, "telemetry_available": isinstance(tele, dict)})
    return {"entry": {"id": e["id"], "name": e["name"], "status": e["status"]}, "experiments": rows,
            "caveat": "Use is not benefit: how often a policy selects a skill says nothing about whether the skill helps. Compare matched runs (docs/research/HYBRID_POSITIVE_CONTROL_RESULTS.md)."}


def experiment_skills(self, exp_id):
    lib = L.Library(runs_dir=self.runs_dir)
    try:
        x = lib.find(exp_id)
    except L.LibraryError as ex:
        raise SkillError(str(ex), 404)
    h = x.get("hybrid")
    if not h:
        return {"experiment": {"id": x["id"], "name": x["name"]}, "hybrid": None, "skills": [], "note": "this experiment did not use skills"}
    d = self._exp_dir(lib, x)
    tele, _ = rj(os.path.join(d, "hybrid_telemetry.json")) if d else (None, None)
    entries = self.entries()
    skills = []
    amap = h.get("action_map") or []
    for s in h.get("skills") or []:
        en = next((c for c in entries if s.get("sha256") and c["sha256"] == s["sha256"] and c["kind"] == "library"), None)
        name = f"{s['skill_id']}@v{s['version']}"
        skills.append({**s, "action_index": amap.index(name) if name in amap else None, "entry_id": en["id"] if en else None, "entry_status": en["status"] if en else None,
                       "role": ("hand-written diagnostic positive control" if en and en["status"] == "diagnostic" else "registered production skill" if en and en["status"] == "registered_production" else
                                "not found in a library on this machine" if not en else "library skill, not production eligible")})
    progress = []
    ev_text, _ = read_text(os.path.join(d, "hybrid_eval.jsonl"), 8_000_000) if d else (None, False)
    for line in (ev_text or "").splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if isinstance(r, dict):
            progress.append({"label": r.get("label"), "timesteps": r.get("timesteps"), "suites": {k: usage_rows(v) for k, v in (r.get("suites") or {}).items() if isinstance(v, dict)}})
    caveats = ["Selection frequency is not evidence that a skill helps.", "Availability of a skill is itself information about the state; see docs/HYBRID_PILOT.md."]
    if any(s["role"].startswith("hand-written") for s in skills):
        caveats.insert(0, "These skills are hand-written diagnostic positive controls, not autonomously discovered skills.")
    return {"experiment": {"id": x["id"], "name": x["name"], "source": x["source"], "seed": x.get("seed")}, "hybrid": {k: h.get(k) for k in ("enabled", "manifest", "manifest_hash", "library", "allow_non_production",
            "api_version", "action_space_size", "n_primitive", "steps_per_selection", "mask_mode", "action_map", "timer_features")}, "skills": skills,
            "usage_training": usage_rows(tele) if isinstance(tele, dict) else None, "usage_progress": progress, "circumstances": self.circumstances_for(tele) if isinstance(tele, dict) else None,
            "telemetry_files": {"hybrid_telemetry.json": isinstance(tele, dict), "hybrid_eval.jsonl": bool(progress)}, "caveats": caveats}


# ---- sharing --------------------------------------------------------------------------------------------------------------------------------------

PACKAGE_MEMBER = re.compile(r"^(skill\.py|skill\.json|evaluation\.json|parameters\.json|record\.json|candidate\.json|proposal\.json|manifest\.json|manifests/[A-Za-z0-9][A-Za-z0-9._-]{0,150}\.json)$")
MAX_PACKAGE = 32 * 1024 * 1024
MAX_MEMBER = 12 * 1024 * 1024
MAX_MEMBERS = 24


def export_skill(self, entry_id, fileobj):
    e = self.find(entry_id)
    src_path = e.get("_source_path") or os.path.join(e["_dir"], "skill.py")
    if not os.path.exists(src_path):
        raise SkillError("this entry has no source to export", 400)
    files = {}

    def add(name, data):
        if isinstance(data, str):
            data = data.encode("utf-8")
        if len(data) <= MAX_MEMBER:
            files[name] = data
    add("skill.py", open(src_path, "rb").read())
    meta = {"format": FORMAT_SKILL_PACKAGE, "exported_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "exported_from": e["id"], "name": e["name"], "description": e["description"], "environment": e["environment"],
            "environment_source": e["environment_source"], "objective": e["objective"], "origin": e["origin"], "skill_class": e["skill_class"], "version": e["version"], "sha256": e["sha256"], "api_version": e["api_version"],
            "status": e["status"], "capability_kind": e.get("capability_kind"), "status_note": "the exporter's classification at export time; an importer must not treat it as acceptance", "protocol": e["protocol"], "optimization": e["optimization"],
            "provenance": {"run_id": e["run_id"], "model": e["model"], "backend": e["backend"], "search": e["search"], "knowledge": e["knowledge"], "revision": e["revision"]},
            "registered_as": {"library": e.get("library"), "skill_id": e.get("skill_id")} if e["kind"] == "library" else None}
    add("skill.json", json.dumps(meta, indent=1))
    twin = self._twin(e)
    for name, p in (("record.json", os.path.join(e["_dir"], "record.json")), ("candidate.json", os.path.join(e["_dir"], "candidate.json")), ("proposal.json", os.path.join(e["_dir"], "proposal.json")),
                    ("evaluation.json", os.path.join(e["_dir"], "evaluation.json")), ("parameters.json", os.path.join(e["_dir"], "parameters.json"))):
        if os.path.exists(p):
            add(name, open(p, "rb").read())
    if e["kind"] == "library" and "evaluation.json" not in files:
        rec = self._record(e)
        if isinstance(rec.get("evaluation"), dict):
            add("evaluation.json", json.dumps(rec["evaluation"]))
        elif e.get("_discovery_evaluation") and twin:
            with open(os.path.join(twin[1], "evaluation.json"), "rb") as f:
                add("evaluation.json", f.read())
    if twin and "parameters.json" not in files and os.path.exists(os.path.join(twin[1], "parameters.json")):
        add("parameters.json", open(os.path.join(twin[1], "parameters.json"), "rb").read())
    for m in (e.get("manifests") or [])[:4]:
        p = self._abs(m["file"])
        if os.path.exists(p):
            add("manifests/" + os.path.basename(p), open(p, "rb").read())
    manifest = {"format": FORMAT_SKILL_PACKAGE, "files": {n: {"sha256": hashlib.sha256(b).hexdigest(), "bytes": len(b)} for n, b in files.items()}}
    with zipfile.ZipFile(fileobj, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("manifest.json", json.dumps(manifest, indent=1))
        for n, b in files.items():
            z.writestr(n, b)
    return {"files": sorted(files)}


def import_skill(self, data):
    """Validate a skill package and store it as an inert, unverified entry. Nothing is executed, registered, approved or overwritten."""
    if len(data) > MAX_PACKAGE:
        raise SkillError("package larger than %d MiB" % (MAX_PACKAGE // 2**20), 413)
    try:
        z = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile:
        raise SkillError("not a zip file", 400)
    infos = [i for i in z.infolist() if not i.is_dir()]
    if len(infos) > MAX_MEMBERS:
        raise SkillError("too many files in the package", 400)
    names = [i.filename for i in infos]
    if len(set(names)) != len(names):
        raise SkillError("duplicate member names", 400)
    blobs, total = {}, 0
    for i in infos:
        n = i.filename
        if not PACKAGE_MEMBER.match(n) or "\\" in n or n.startswith("/") or ".." in n.split("/"):
            raise SkillError(f"unexpected member {n!r}: only skill files are accepted", 400)
        if i.flag_bits & 0x1:
            raise SkillError(f"member {n!r} is encrypted", 400)
        if (i.external_attr >> 16) & 0o170000 == 0o120000:
            raise SkillError(f"member {n!r} is a symbolic link", 400)
        with z.open(i) as f:
            b = f.read(MAX_MEMBER + 1)
        if len(b) > MAX_MEMBER:
            raise SkillError(f"member {n!r} is too large", 400)
        total += len(b)
        if total > 4 * MAX_MEMBER:
            raise SkillError("package too large when unpacked", 400)
        blobs[n] = b
    if "manifest.json" not in blobs or "skill.json" not in blobs or "skill.py" not in blobs:
        raise SkillError("a skill package needs manifest.json, skill.json and skill.py", 400)
    try:
        man, meta = json.loads(blobs["manifest.json"]), json.loads(blobs["skill.json"])
    except ValueError:
        raise SkillError("manifest.json or skill.json is not valid JSON", 400)
    if not isinstance(man, dict) or man.get("format") != FORMAT_SKILL_PACKAGE or not isinstance(man.get("files"), dict) or not isinstance(meta, dict):
        raise SkillError("not a skillforge skill package", 400)
    listed = man["files"]
    for n, b in blobs.items():
        if n == "manifest.json":
            continue
        if n not in listed or listed[n].get("sha256") != hashlib.sha256(b).hexdigest():
            raise SkillError(f"checksum mismatch or unlisted file: {n}", 400)
    missing = [n for n in listed if n not in blobs]
    if missing:
        raise SkillError(f"listed files are missing: {', '.join(missing[:3])}", 400)
    for n in ("evaluation.json", "parameters.json", "record.json", "candidate.json", "proposal.json") + tuple(x for x in blobs if x.startswith("manifests/")):
        if n in blobs:
            try:
                json.loads(blobs[n])
            except ValueError:
                raise SkillError(f"{n} is not valid JSON", 400)
    try:
        text = blobs["skill.py"].decode("utf-8")
    except UnicodeDecodeError:
        raise SkillError("skill.py is not UTF-8 text", 400)
    if len(blobs["skill.py"]) > MAX_SOURCE_BYTES:
        raise SkillError("skill.py is larger than the inspection limit", 400)
    recomputed = source_hash(text)
    claimed = meta.get("sha256")
    syntax = analyse_source(text, meta.get("environment") or "pacman")
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", str(meta.get("name") or "skill"))[:50].strip("._-") or "skill"
    base = f"{stem}-{recomputed[:8]}"
    os.makedirs(self.import_dir, exist_ok=True)
    name, k = base, 2
    while os.path.exists(os.path.join(self.import_dir, name)):
        name, k = f"{base}-{k}", k + 1
    tmp = tempfile.mkdtemp(prefix=".incoming-", dir=self.import_dir)
    try:
        for n, b in blobs.items():
            p = os.path.join(tmp, *n.split("/"))
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "wb") as f:
                f.write(b)
        record = {"format": "skillforge-skill-import/1", "imported_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "package_sha256": hashlib.sha256(data).hexdigest(), "trust": "untrusted",
                  "verification": {"checksums_ok": True, "source_sha256_recomputed": recomputed, "claimed_sha256": claimed, "hash_matches_claim": (recomputed == claimed) if claimed else None,
                                   "syntax_ok": syntax["syntax_ok"], "files": sorted(blobs)},
                  "note": "inert: never executed, accepted, registered or added to a manifest by importing"}
        with open(os.path.join(tmp, "import.json"), "w", encoding="utf-8") as f:
            json.dump(record, f, indent=1)
        os.replace(tmp, os.path.join(self.import_dir, name))
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return {"id": f"imp:{name}", "name": name, "verification": record["verification"], "status": "imported_unverified"}


# ---- discovery run packages ------------------------------------------------------------------------------------------------------------------------
# A discovery run's records travel as one package (format skillforge-discovery-run/1): run.json, result.json, events.jsonl, knowledge.json,
# context.json, the objectives and every candidate's files, optionally llm_calls.json (every prompt and reply; large). JSON is written with
# repository-relative paths. Importing stores the records under runs/_library/discovery/<name>/, where the catalogue lists them as an
# imported run: the candidates stay inert (never executed, accepted or registered), and the skill package remains the way to share one skill.
FORMAT_RUN_PACKAGE = "skillforge-discovery-run/1"
RUN_MEMBER = re.compile(r"^(run\.json|result\.json|events\.jsonl|knowledge\.json|context\.json|llm_calls\.json|llm_calls\.jsonl|import_origin\.json|"
                        r"objectives/[A-Za-z0-9_.-]{1,40}/objective\.json|"
                        r"candidates/[A-Za-z0-9_.-]{1,60}/(candidate\.json|proposal\.json|evaluation\.json|parameters\.json|skill\.py|programmer_response\d{0,3}\.txt))$")
MAX_RUN_PACKAGE = 64 * 1024 * 1024
MAX_RUN_MEMBERS = 4000
RUN_IMPORT_DIR = ("_library", "discovery")


def export_run(self, run_rel, fileobj, include_llm_calls=False):
    """Write a discovery run directory (relative to the runs folder, as the catalogue lists it) as a package."""
    run_dir = self._abs(str(run_rel or "").replace("\\", "/").removeprefix("runs/"))
    if run_dir not in self.scan()["runs"]:
        raise SkillError(f"{run_rel!r} is not a discovery run under runs/", 404)
    files = {}
    for base, dirs, names in os.walk(run_dir):
        dirs[:] = [x for x in dirs if not x.startswith(".")]
        for n in names:
            member = os.path.relpath(os.path.join(base, n), run_dir).replace(os.sep, "/")
            if not RUN_MEMBER.match(member) or (member in ("llm_calls.json", "llm_calls.jsonl") and not include_llm_calls):
                continue
            with open(os.path.join(base, n), "rb") as f:
                data = f.read(MAX_MEMBER + 1)
            if len(data) > MAX_MEMBER:
                continue                                    # an oversized record is left out rather than truncated
            if member == "run.json":
                try:
                    rj_obj = json.loads(data.decode("utf-8"))
                    if isinstance(rj_obj, dict) and isinstance(rj_obj.get("source_provenance"), dict):
                        sp = rj_obj["source_provenance"]
                        sp.pop("snapshot_dir", None)
                        sp.pop("modified_files", None)
                        sp.pop("untracked_files", None)
                        sp["snapshot_exported"] = False
                        data = (json.dumps(rj_obj, indent=1, sort_keys=True) + "\n").encode("utf-8")
                except (UnicodeDecodeError, ValueError):
                    pass
            files[member] = L.portable_bytes(member, data) if member.endswith((".json", ".jsonl")) else data
    self.entries()
    for candidate_dir, source_path in self._candidate_sources.items():
        if os.path.dirname(candidate_dir) == os.path.join(run_dir, "candidates"):
            member = f"candidates/{os.path.basename(candidate_dir)}/skill.py"
            if member not in files:
                with open(source_path, "rb") as f:
                    data = f.read(MAX_MEMBER + 1)
                if len(data) <= MAX_MEMBER:
                    files[member] = data
    run, _ = rj(os.path.join(run_dir, "run.json"))
    origin = {"format": FORMAT_RUN_PACKAGE, "exported_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "exported_from": self.rel(run_dir),
              "run_id": (run or {}).get("run_id") or os.path.basename(run_dir),
              "includes_llm_calls": "llm_calls.json" in files or "llm_calls.jsonl" in files}
    files["import_origin.json"] = json.dumps(origin, indent=1).encode()
    manifest = {"format": FORMAT_RUN_PACKAGE, "files": {n: {"sha256": hashlib.sha256(b).hexdigest(), "bytes": len(b)} for n, b in files.items()}}
    with zipfile.ZipFile(fileobj, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("manifest.json", json.dumps(manifest, indent=1))
        for n, b in sorted(files.items()):
            z.writestr(n, b)
    return {"run_id": origin["run_id"], "files": len(files)}


def import_run(self, data):
    """Validate a discovery run package and store it as an imported, inert run. Nothing is executed, registered or overwritten."""
    if len(data) > MAX_RUN_PACKAGE:
        raise SkillError("package larger than %d MiB" % (MAX_RUN_PACKAGE // 2**20), 413)
    try:
        z = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile:
        raise SkillError("not a zip file", 400)
    infos = [i for i in z.infolist() if not i.is_dir()]
    if len(infos) > MAX_RUN_MEMBERS:
        raise SkillError("too many files in the package", 400)
    blobs, total = {}, 0
    for i in infos:
        n = i.filename
        if n in blobs:
            raise SkillError(f"duplicate member {n!r}", 400)
        if n != "manifest.json" and not RUN_MEMBER.match(n) or "\\" in n or n.startswith("/") or ".." in n.split("/"):
            raise SkillError(f"unexpected member {n!r}: only discovery run records are accepted", 400)
        if i.flag_bits & 0x1 or (i.external_attr >> 16) & 0o170000 == 0o120000:
            raise SkillError(f"member {n!r} is encrypted or a symbolic link", 400)
        with z.open(i) as f:
            b = f.read(MAX_MEMBER + 1)
        if len(b) > MAX_MEMBER:
            raise SkillError(f"member {n!r} is too large", 400)
        total += len(b)
        if total > 4 * MAX_RUN_PACKAGE:
            raise SkillError("package too large when unpacked", 400)
        blobs[n] = b
    try:
        man = json.loads(blobs.get("manifest.json", b"null"))
    except ValueError:
        man = None
    if not isinstance(man, dict) or man.get("format") != FORMAT_RUN_PACKAGE or not isinstance(man.get("files"), dict):
        raise SkillError("not a skillforge discovery run package (manifest.json)", 400)
    for n, b in blobs.items():
        if n != "manifest.json" and (n not in man["files"] or man["files"][n].get("sha256") != hashlib.sha256(b).hexdigest()):
            raise SkillError(f"checksum mismatch or unlisted file: {n}", 400)
    if [n for n in man["files"] if n not in blobs]:
        raise SkillError("files listed in manifest.json are missing", 400)
    if "run.json" not in blobs:
        raise SkillError("the package has no run.json", 400)
    for n, b in blobs.items():
        try:
            if n.endswith(".json"):
                json.loads(b)
            elif n.endswith(".jsonl"):
                for ln in b.decode("utf-8").splitlines():
                    if ln.strip():
                        json.loads(ln)
            else:
                b.decode("utf-8")
        except (ValueError, UnicodeDecodeError):
            raise SkillError(f"{n} is not valid {'JSON' if '.json' in n else 'UTF-8 text'}", 400)
    run = json.loads(blobs["run.json"])
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", str((run or {}).get("run_id") if isinstance(run, dict) else "") or "run")[:60].strip("._-") or "run"
    root = os.path.join(self.runs_dir, *RUN_IMPORT_DIR)
    os.makedirs(root, exist_ok=True)
    name, k = stem, 2
    while os.path.exists(os.path.join(root, name)):
        name, k = f"{stem}-{k}", k + 1
    tmp = tempfile.mkdtemp(prefix=".incoming-", dir=root)
    try:
        for n, b in blobs.items():
            if n == "manifest.json":
                continue
            p = os.path.join(tmp, *n.split("/"))
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "xb") as f:
                f.write(b)
        os.makedirs(os.path.join(tmp, "candidates"), exist_ok=True)      # the catalogue recognises a run by run.json + candidates/
        with open(os.path.join(tmp, "import.json"), "w", encoding="utf-8") as f:
            json.dump({"format": "skillforge-discovery-import/1", "imported_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "trust": "untrusted",
                       "package_sha256": hashlib.sha256(data).hexdigest(), "files": len(blobs) - 1,
                       "note": "inert records: no candidate was executed, accepted or registered by importing"}, f, indent=1)
        os.replace(tmp, os.path.join(root, name))
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    self._scanned = self._entries = None
    rel = self.rel(os.path.join(root, name))
    return {"run": f"runs/{rel}", "run_id": (run or {}).get("run_id"), "files": len(blobs) - 1, "status": "imported_unverified"}


# ---- source for the cards' Code mode -----------------------------------------------------------------------------------------------------------------

RESPONSE_RE = re.compile(r"^programmer_response(\d+)\.txt$")
CODE_VIEWS = (("saved", "Saved source"), ("normalized", "Normalized"), ("original", "Original reply"), ("repaired", "Repaired reply"))


def code(self, entry_id, view="saved"):
    """The stored source of one entry for the card's Code mode, read-only and on demand. Views: saved (skill.py as stored), normalized (the canonical text the
    source hash covers), original / repaired (the first and the last raw programmer reply saved with a candidate, when more than one exists)."""
    e = self.find(entry_id)
    d = e.get("_dir") or ""
    saved, trunc = self.source(entry_id)
    replies = []
    if e["kind"] == "candidate" and os.path.isdir(d):
        replies = sorted((int(m.group(1)), n) for n in os.listdir(d) for m in [RESPONSE_RE.match(n)] if m)
    rec = self._record(e) if e["kind"] != "imported" else {}
    cls = e.get("skill_class")
    if cls == "llm_parameter_optimized":
        variant, note = "parameter-optimized", "the LLM's source with parameter values chosen by the optimizer (the base candidate is named in its history)"
    elif cls in ("human_reference", "diagnostic"):
        variant, note = "hand-written", "written by hand; not an LLM reply"
    elif e["kind"] == "library":
        variant, note = "registered version", "the version stored in the capability library"
    elif len(replies) > 1 or (rec.get("format_retries_used") or 0) > 0 or ((rec.get("declaration") or {}).get("attempts") or 0) > 1:
        variant, note = "repaired", "the saved source came from a repaired reply (a retry or repair call after the first reply)"
    else:
        variant, note = "original", "extracted from the LLM's first reply without repair"
    avail = {"saved": saved is not None, "normalized": saved is not None, "original": bool(replies), "repaired": len(replies) > 1}
    if view not in dict(CODE_VIEWS):
        raise SkillError(f"view must be one of {', '.join(v for v, _ in CODE_VIEWS)}", 400)
    text, label = None, dict(CODE_VIEWS)[view]
    if view == "saved":
        text = saved
    elif view == "normalized":
        text = normalize_source(saved) if saved is not None else None
    elif replies and (view == "original" or len(replies) > 1):
        text, trunc = read_text(os.path.join(d, replies[0 if view == "original" else -1][1]))
    return {"id": e["id"], "name": e["name"], "capability_kind": e.get("capability_kind"), "view": view, "label": label, "text": text, "truncated": bool(trunc), "variant": variant, "variant_note": note,
            "views": [{"key": k, "label": l, "available": avail[k]} for k, l in CODE_VIEWS], "sha256": e.get("sha256"),
            "hash_covers": "the normalized source (LF line ends, no trailing blanks, one final newline)",
            "saved_is_normalized": saved is not None and saved == normalize_source(saved), "filename": f"{re.sub(r'[^A-Za-z0-9._-]+', '_', e['name'] or 'skill')}_{(e.get('sha256') or 'nohash')[:8]}.py",
            "helpers": (environment_info(e["environment"]).get("skill_api") or {}).get("helpers")}


for _f in (code, manifests, manifest, _hybrid_experiments, _exp_dir, circumstances_for, experiments_for, experiment_skills, export_skill, import_skill,
           export_run, import_run):
    setattr(Catalogue, _f.__name__, _f)


# ---- HTTP API ---------------------------------------------------------------------------------------------------------------------------------------

class Raw:
    """A non-JSON answer: the server turns it into a download."""

    def __init__(self, body, content_type, filename=None):
        self.body, self.content_type, self.filename = body, content_type, filename


def route(method, parts, query, body=None, runs_dir=None):
    """GET /api/skills (catalogue), /detail, /source, /evaluation, /history, /prompt, /parameters, /diff, /compare, /manifests, /manifest, /experiments, /experiment, /export; POST /import."""
    cat = Catalogue(runs_dir)
    q = lambda k, d="": (query.get(k) or [d])[0]
    head = parts[0] if parts else ""
    if method == "GET" and not parts:
        return cat.listing()
    if method == "GET":
        if head == "detail":
            return cat.detail(q("id"))
        if head == "source":
            text, _ = cat.source(q("id"))
            if text is None:
                raise SkillError("no source for this entry", 404)
            e = cat.find(q("id"))
            return Raw(text.encode("utf-8"), "text/x-python; charset=utf-8", f"{re.sub(r'[^A-Za-z0-9._-]+', '_', e['name'] or 'skill')}_{(e.get('sha256') or 'nohash')[:8]}.py")
        if head == "code":
            return cat.code(q("id"), q("view", "saved"))
        if head == "evaluation":
            return cat.evaluation(q("id"))
        if head == "history":
            return cat.history(q("id"))
        if head == "prompt":
            try:
                return cat.call_prompt(q("id"), int(q("index", "-1")))
            except ValueError:
                raise SkillError("index must be a number", 400)
        if head == "parameters":
            return cat.parameters(q("id"))
        if head == "diff":
            return cat.diff(q("a"), q("b"))
        if head == "compare":
            return cat.compare([x for x in q("ids").split(",") if x])
        if head == "manifests":
            return cat.manifests()
        if head == "manifest":
            return cat.manifest(q("id"))
        if head == "experiments":
            return cat.experiments_for(q("id"))
        if head == "experiment":
            return cat.experiment_skills(q("id"))
        if head == "export":
            buf = io.BytesIO()
            cat.export_skill(q("id"), buf)
            e = cat.find(q("id"))
            return Raw(buf.getvalue(), "application/zip", f"{re.sub(r'[^A-Za-z0-9._-]+', '_', e['name'] or 'skill')[:50]}.skillforge-skill.zip")
        if head == "run-export":
            buf = io.BytesIO()
            info = cat.export_run(q("run"), buf, include_llm_calls=q("llm") == "1")
            return Raw(buf.getvalue(), "application/zip", f"{info['run_id']}.skillforge-discovery.zip")
    if method == "POST" and head == "import":
        return cat.import_skill(body or b"")
    if method == "POST" and head == "run-import":
        return cat.import_run(body or b"")
    raise SkillError(f"no API route {method} /api/skills/{'/'.join(parts)}", 404)
