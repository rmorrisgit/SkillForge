"""The Lab's capability workspace (capabilities.html): versions, lineage and identities of every capability library under runs/, frozen manifests
built from chosen versions, library packages, and the plans of the jobs that train a hybrid PPO run or evaluate one capability against an existing PPO
policy. Unlike the read-only Skills catalogue (lab/skills.py) this module WRITES, and only through the library code itself
(skillforge.skills.library, skillforge.predictive.library, skillforge.skills.portable): a manifest is Library.snapshot, an import is
portable.import_library (every imported version stays unusable until `library validate` re-evaluates it), and nothing here registers, accepts,
promotes or edits a capability. Evaluations and validations run as Lab jobs (lab/server.py), never in the request."""
import glob
import io
import json
import os
import re
import time

from lab import library as L
from lab import skills as skills_mod

RUNS_DIR = L.RUNS_DIR
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVAL_DIR = ("diagnostics", "lab_capability_eval")
IMPORT_DIR = ("_library", "libraries")
REF_RE = re.compile(r"^[A-Za-z0-9_.-]{1,80}@v\d{1,6}$")
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")


class CapabilityError(L.LibraryError):
    pass


def _rel(path, base):
    return os.path.relpath(path, base).replace(os.sep, "/")


def libraries_found(runs_dir=None):
    return skills_mod.Catalogue(runs_dir=runs_dir).scan()["libraries"]


def _lib_rel(path, runs_dir):
    """Repository-relative path for bundled capabilities/, else runs/-relative path for local libraries."""
    ap = os.path.abspath(path)
    cap_root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(runs_dir)), "capabilities"))
    try:
        if os.path.commonpath([ap, cap_root]) == cap_root:
            return os.path.relpath(ap, os.path.dirname(os.path.abspath(runs_dir))).replace(os.sep, "/")
    except ValueError:
        pass
    return _rel(ap, runs_dir)


def _library(runs_dir, rel):
    """The Library (or PredictiveLibrary) of a scanned library directory (under runs/ or bundled capabilities/)."""
    from skillforge.skills.portable import _library as open_library
    runs_dir = os.path.abspath(runs_dir or RUNS_DIR)
    rel_s = str(rel or "").replace("\\", "/").strip("/")
    found = [os.path.abspath(p) for p in libraries_found(runs_dir)]
    if rel_s.startswith("capabilities/"):
        path = os.path.abspath(os.path.join(os.path.dirname(runs_dir), *rel_s.split("/")))
    else:
        path = os.path.abspath(os.path.join(runs_dir, *rel_s.removeprefix("runs/").split("/")))
    if path not in found:
        raise CapabilityError(f"no capability library {rel!r}", 404)
    return open_library(path)


def _is_bundled_library(path, runs_dir):
    cap_root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(runs_dir)), "capabilities"))
    try:
        return os.path.commonpath([os.path.abspath(path), cap_root]) == cap_root
    except ValueError:
        return False


def overview(runs_dir=None):
    """Every library with its identity, import status, capabilities (every version: hash, origin, acceptance, lineage, usable) and manifests."""
    runs_dir = os.path.abspath(runs_dir or RUNS_DIR)
    from skillforge.skills.library import manifest_capabilities
    out, problems = [], []
    for root in libraries_found(runs_dir):
        lrel = _lib_rel(root, runs_dir)
        try:
            lib = _library(runs_dir, lrel)
            skills = []
            for e in lib.skills():
                versions = lib.versions(e["skill_id"])
                rec, _ = lib.get(e["skill_id"])
                skills.append({"skill_id": e["skill_id"], "name": e["name"], "latest_version": e["latest_version"], "signature": e.get("signature"),
                               "tier": rec.get("tier") or "reactive", "versions": [{**v, "skill_py": _rel(os.path.join(lib.skill_dir(e["skill_id"], v["version"]), "skill.py"), ROOT)}
                                                                                  for v in versions]})
            manifests = []
            mdir = os.path.join(root, "manifests")
            for n in sorted(os.listdir(mdir)) if os.path.isdir(mdir) else []:
                if not n.endswith(".json"):
                    continue
                try:
                    with open(os.path.join(mdir, n), encoding="utf-8") as f:
                        m = json.load(f)
                    manifests.append({"id": f"man:{lrel}:{n}", "file": n, "manifest_hash": m.get("manifest_hash"), "production": m.get("production"),
                                      "library_id": m.get("library_id"), "capabilities": manifest_capabilities(m, lib)})
                except (OSError, ValueError, KeyError) as ex:
                    problems.append(f"{lrel}/manifests/{n}: {ex}")
            imp = lib.import_record()
            out.append({"library": lrel, "library_id": lib.library_id(), "bundled": _is_bundled_library(root, runs_dir),
                        "kind": "predictive" if any(s["tier"] == "predictive" for s in skills) else "reactive",
                        "imported": {k: imp.get(k) for k in ("imported_at", "source_library_id", "status", "exported_from")} if imp else None,
                        "skills": skills, "manifests": manifests})
        except Exception as ex:                                    # one unreadable library must not hide the others
            problems.append(f"{lrel}: {type(ex).__name__}: {ex}")
    return {"libraries": out, "problems": problems,
            "note": "Capability references are <library_id>/<skill_id>@v<N>; a library gets its identity the first time it registers, snapshots or exports."}


def build_manifest(body, runs_dir=None):
    """Freeze chosen versions of ONE library into a manifest (Library.snapshot). Body: {library, selection: ["id@vN", ...], allow_non_llm, mixed_origins}."""
    lib = _library(runs_dir, body.get("library"))
    if _is_bundled_library(lib.root, runs_dir or RUNS_DIR):
        raise CapabilityError("bundled capability libraries under capabilities/ are read-only", 403)
    sel = [str(x) for x in body.get("selection") or []]
    if not sel or not all(REF_RE.match(x) for x in sel):
        raise CapabilityError("choose at least one capability version (selection: ['<skill_id>@v<N>', ...])")
    from skillforge.skills.library import RegistrationError
    try:
        chosen = lib.selection(sel)
        origins = {lib.get(sid, v)[0].get("origin") for sid, v in chosen}
        predictive = lib.__class__.__name__ == "PredictiveLibrary"
        if predictive and len(origins) > 1 and not body.get("mixed_origins"):
            raise CapabilityError(f"the selection mixes origins {sorted(origins)} (for example human references and LLM capabilities); tick "
                                  "'mix origins' to freeze such a combination on purpose")
        if predictive:
            m, path = lib.snapshot(sel)
        else:
            m = lib.snapshot(sel, allow_non_llm=bool(body.get("allow_non_llm")))
            path = os.path.join(lib.root, "manifests", ("" if m["production"] else "nonproduction_") + m["manifest_hash"] + ".json")
    except (KeyError, RegistrationError) as e:
        raise CapabilityError(str(e))
    runs_dir = os.path.abspath(runs_dir or RUNS_DIR)
    return {"id": f"man:{_rel(lib.root, runs_dir)}:{os.path.basename(path)}", "file": _rel(path, ROOT), "manifest_hash": m["manifest_hash"], "production": m["production"],
            "library_id": m.get("library_id"), "skills": [f"{r['skill_id']}@v{r['version']}" for r in m["skills"]], "action_space_size": m["action_space_size"]}


def _reference_dir(runs_dir):
    runs_dir = os.path.abspath(runs_dir or RUNS_DIR)
    return L.REFERENCE_DIR if runs_dir == os.path.abspath(RUNS_DIR) else os.path.join(os.path.dirname(runs_dir), "reference_runs")


def _scan_model_runs(runs_dir=None):
    """Yield (name, folder, source) for runs under runs/ then reference_runs/, without duplicates (local wins)."""
    runs_dir = os.path.abspath(runs_dir or RUNS_DIR)
    ref_dir = _reference_dir(runs_dir)
    seen = set()
    for base, source in ((runs_dir, "local"), (ref_dir, "reference")):
        if not os.path.isdir(base):
            continue
        for n in sorted(os.listdir(base)):
            if n in seen or n[0] in "_." or not NAME_RE.match(n) or not os.path.isdir(os.path.join(base, n)):
                continue
            d = L.run_folder(base, n)
            if os.path.isfile(os.path.join(d, "config.json")):
                seen.add(n)
                yield n, d, source


def policy_runs(runs_dir=None):
    """Trained standard (5-action), masked PPO runs a capability can be evaluated against (selection_quality's --skill needs one)."""
    out = []
    for n, d, source in _scan_model_runs(runs_dir):
        cfg = L.read_json(os.path.join(d, "config.json"))
        if not isinstance(cfg, dict) or (cfg.get("hybrid") or {}).get("manifest") or ((cfg.get("mask") or {}).get("mode") or "none") == "none":
            continue
        cdir = os.path.join(d, "checkpoints")
        ck = sorted(int(m.group(1)) for m in (re.fullmatch(r"model_(\d+)_steps\.zip", f) for f in (os.listdir(cdir) if os.path.isdir(cdir) else [])) if m)
        if os.path.isfile(os.path.join(d, "model.zip")) or ck:
            out.append({"run": n, "source": source, "run_dir": _rel(d, ROOT), "objective": (cfg.get("reward") or {}).get("objective"),
                        "has_model": os.path.isfile(os.path.join(d, "model.zip")), "checkpoints": ck})
    return out


def evaluation_plan(body, runs_dir=None):
    """Arguments of a selection_quality job: one capability version against an existing PPO policy, no retraining. Body: {library, ref, run,
    checkpoint?, games?, different_states?, seed?}. The output folder is new per job (runs/diagnostics/lab_capability_eval/<stamp>_<name>)."""
    runs_dir = os.path.abspath(runs_dir or RUNS_DIR)
    lib = _library(runs_dir, body.get("library"))
    ref = str(body.get("ref") or "")
    if not REF_RE.match(ref):
        raise CapabilityError("ref must be <skill_id>@v<N>")
    sid, v = ref.split("@v")
    try:
        rec, _ = lib.get(sid, int(v))
    except KeyError as e:
        raise CapabilityError(str(e), 404)
    run = str(body.get("run") or "")
    runs = {r["run"]: r for r in policy_runs(runs_dir)}
    if run not in runs:
        raise CapabilityError(f"{run!r} is not a trained standard masked PPO run under runs/ or reference_runs/ (a hybrid run is evaluated with its own manifest)")
    ck = body.get("checkpoint")
    ck = None if ck in (None, "", "final") else int(ck)
    if ck is None and not runs[run]["has_model"]:
        raise CapabilityError(f"{runs[run]['run_dir']} has no final model; choose a checkpoint")
    if ck is not None and ck not in runs[run]["checkpoints"]:
        raise CapabilityError(f"{runs[run]['run_dir']} has no checkpoint at {ck} steps")
    num = lambda k, d, lo, hi: max(lo, min(hi, int(body.get(k) or d)))
    lid = lib.library_id() or "unidentified"
    label = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{lid[-8:]}_{sid}_v{v}")
    out = _rel(os.path.join(runs_dir, *EVAL_DIR, f"{time.strftime('%Y%m%d-%H%M%S')}_{label}_vs_{run}"[:150]), ROOT)
    skill_py = _rel(os.path.join(lib.skill_dir(sid, int(v)), "skill.py"), ROOT)
    args = ["-m", "diagnostics.selection_quality", "--run", runs[run]["run_dir"], "--skill", f"{label}={skill_py}", "--games", str(num("games", 12, 1, 200)),
            "--different-states", str(num("different_states", 60, 1, 1000)), "--seed", str(num("seed", 7811, 0, 2**31 - 1)), "--out", out]
    if ck is not None:
        args += ["--checkpoint", str(ck)]
    request = {"format": "skillforge-lab-capability-eval/1", "requested_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "ref": (rec.get("identity") or {}).get("ref") or f"{lid}/{ref}",
               "library": _rel(lib.root, runs_dir), "skill_id": sid, "version": int(v), "sha256": rec.get("sha256"), "name": rec.get("name"), "origin": rec.get("origin"),
               "policy_run": run, "policy_source": runs[run]["source"], "checkpoint": ck, "label": label, "args": args,
               "note": "selection quality: the capability's action where it is available and differs from the policy's own, one step, then the same frozen policy; "
                       "it measures availability and advantage, never trains or promotes anything"}
    return {"args": args, "out": out, "request": request, "name": f"{label}_vs_{run}"}


def hybrid_runs(runs_dir=None):
    """Trained Hybrid PPO runs (a manifest in config.json) with a model or checkpoints: selection_quality analyses their own capabilities."""
    out = []
    for n, d, source in _scan_model_runs(runs_dir):
        cfg = L.read_json(os.path.join(d, "config.json"))
        if not isinstance(cfg, dict) or not (cfg.get("hybrid") or {}).get("manifest"):
            continue
        cdir = os.path.join(d, "checkpoints")
        ck = sorted(int(m.group(1)) for m in (re.fullmatch(r"model_(\d+)_steps\.zip", f) for f in (os.listdir(cdir) if os.path.isdir(cdir) else [])) if m)
        if os.path.isfile(os.path.join(d, "model.zip")) or ck:
            hy = cfg.get("hybrid") or {}
            out.append({"run": n, "source": source, "run_dir": _rel(d, ROOT), "objective": (cfg.get("reward") or {}).get("objective"),
                        "has_model": os.path.isfile(os.path.join(d, "model.zip")), "checkpoints": ck,
                        "manifest": hy.get("manifest"), "options": [k for k in ("skill_obs", "skill_obs_outcomes", "availability_only") if hy.get(k)]})
    return out


def hybrid_analysis_plan(body, runs_dir=None):
    """Arguments of a selection_quality job on a trained Hybrid PPO run: its own capabilities, where each is available and differs from the policy's
    primitive choice, one step against the policy's own action, plus the policy's selection probability by advantage sign. Nothing is trained."""
    runs_dir = os.path.abspath(runs_dir or RUNS_DIR)
    run = str(body.get("run") or "")
    runs = {r["run"]: r for r in hybrid_runs(runs_dir)}
    if run not in runs:
        raise CapabilityError(f"{run!r} is not a trained Hybrid PPO run under runs/ or reference_runs/")
    ck = body.get("checkpoint")
    ck = None if ck in (None, "", "final") else int(ck)
    if ck is None and not runs[run]["has_model"]:
        raise CapabilityError(f"{runs[run]['run_dir']} has no final model; choose a checkpoint")
    if ck is not None and ck not in runs[run]["checkpoints"]:
        raise CapabilityError(f"{runs[run]['run_dir']} has no checkpoint at {ck} steps")
    num = lambda k, d, lo, hi: max(lo, min(hi, int(body.get(k) or d)))
    out = _rel(os.path.join(runs_dir, *EVAL_DIR, f"{time.strftime('%Y%m%d-%H%M%S')}_hybrid_{run}"[:150]), ROOT)
    args = ["-m", "diagnostics.selection_quality", "--run", runs[run]["run_dir"], "--games", str(num("games", 12, 1, 200)),
            "--different-states", str(num("different_states", 60, 1, 1000)), "--seed", str(num("seed", 7811, 0, 2**31 - 1)), "--out", out]
    if ck is not None:
        args += ["--checkpoint", str(ck)]
    request = {"format": "skillforge-lab-capability-eval/1", "requested_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "ref": None,
               "policy_run": run, "policy_source": runs[run]["source"], "checkpoint": ck,
               "kind": "hybrid_selection", "manifest": runs[run]["manifest"], "args": args,
               "note": "selection quality of a trained hybrid policy: its own capabilities, one step against its own primitive choice, and how often it selects "
                       "each where that helps or hurts; it measures, never trains or promotes anything"}
    return {"args": args, "out": out, "request": request, "name": f"hybrid_selection_{run}"}


def job_info(plan):
    """What the queue shows about an evaluation job (display only; nothing here changes the command): where it writes, what it analyses and with which settings."""
    args, req = plan["args"], plan["request"]
    opt = lambda flag: int(args[args.index(flag) + 1]) if flag in args else None
    return {"out": plan["out"], "ref": req["ref"], "analysis": "hybrid" if req.get("kind") == "hybrid_selection" else "standard",
            "policy_run": req.get("policy_run"), "checkpoint": req.get("checkpoint"), "capability": req.get("skill_id") and f"{req['skill_id']}@v{req['version']}",
            "capability_name": req.get("name"), "games": opt("--games"), "different_states": opt("--different-states"), "seed": opt("--seed")}


def write_request(plan):
    d = os.path.join(ROOT, *plan["out"].split("/"))
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "lab_request.json"), "w", encoding="utf-8") as f:
        json.dump(plan["request"], f, indent=1)


def evaluations(runs_dir=None, sha256=None):
    """Summaries of every selection_quality result under runs/diagnostics (one level, plus the Lab's own folder), optionally for one implementation."""
    runs_dir = os.path.abspath(runs_dir or RUNS_DIR)
    paths = sorted(set(glob.glob(os.path.join(runs_dir, "diagnostics", "*", "selection_quality.json")) +
                       glob.glob(os.path.join(runs_dir, *EVAL_DIR, "*", "selection_quality.json"))))
    rows = []
    for p in paths:
        d = L.read_json(p)
        if not isinstance(d, dict):
            continue
        req = L.read_json(os.path.join(os.path.dirname(p), "lab_request.json")) if os.path.exists(os.path.join(os.path.dirname(p), "lab_request.json")) else None
        args = d.get("args") or {}
        for name, r in (d.get("results") or {}).items():
            sha = (d.get("sources") or {}).get(name)
            if sha256 and sha != sha256 and (req or {}).get("sha256") != sha256:
                continue
            pop, tg = (r.get("population") or {}).get("overall") or {}, r.get("targeted") or {}
            adv = (tg.get("advantage") or {}).get("return") or {}
            sel = tg.get("selection") or {}
            rows.append({"file": _rel(p, runs_dir), "capability": name, "sha256": sha, "request": req, "policy_run": d.get("run"), "checkpoint": d.get("checkpoint"),
                         "policy_selects": (d.get("policy_actions") or 5) > 5, "seed": args.get("seed"), "games": args.get("games"),
                         "different_states": args.get("different_states"),
                         "available_share": pop.get("available_share"), "different_share": pop.get("different_share_of_candidates"),
                         "simulated": tg.get("simulated_different_decisions"), "advantage_mean": adv.get("mean"), "advantage_ci": [adv.get("lo"), adv.get("hi")],
                         "confident_better": (tg.get("advantage") or {}).get("confident_positive"), "confident_worse": (tg.get("advantage") or {}).get("confident_negative"),
                         "always_take_per_state": (tg.get("population_effect_if_always_taken") or {}).get("per_candidate_state"),
                         "oracle_per_state": tg.get("oracle_gain_per_candidate_state"), "selection_auc": sel.get("auc"),
                         "reading": (r.get("suitability") or {}).get("reading")})
    return {"evaluations": rows, "caveat": "Advantage is measured where the capability is available and differs from the policy's own action; it is not "
                                           "evidence that a policy will learn to select it, and selection frequency is not benefit."}


def export_package(runs_dir, rel, ids=None, include_discovery=False):
    from skillforge.skills import portable
    lib = _library(runs_dir, rel)
    buf = io.BytesIO()
    pkg = portable.export_library(lib.root, buf, [x for x in (ids or []) if x] or None, include_discovery=include_discovery)
    return buf.getvalue(), pkg


def import_package(data, runs_dir=None, name=None):
    """Store a library package as a NEW library under runs/_library/libraries/<name> (never overwrites). Imported versions are inert until validated."""
    from skillforge.skills import portable
    runs_dir = os.path.abspath(runs_dir or RUNS_DIR)
    try:
        info, _ = portable.read_package(data)
    except portable.PackageError as e:
        raise CapabilityError(str(e))
    base = re.sub(r"[^A-Za-z0-9._-]+", "_", str(name or "") or info["library_id"])[:60].strip("._-") or info["library_id"]
    target, k = os.path.join(runs_dir, *IMPORT_DIR, base), 2
    while os.path.exists(target):
        target, k = os.path.join(runs_dir, *IMPORT_DIR, f"{base}-{k}"), k + 1
    try:
        rec = portable.import_library(data, target)
    except portable.PackageError as e:
        raise CapabilityError(str(e))
    return {"library": _rel(target, runs_dir), "versions": rec["versions"], "status": rec["status"], "source_library_id": rec["source_library_id"],
            "next": "validate the imported versions (Validate) before using them in a manifest or for training"}


def combine(body, runs_dir=None):
    """Bring chosen versions of several libraries into ONE library (skillforge.skills.portable.adopt: each version is registered there with its
    own accepted report, lineage imported_from = its original identity) and optionally freeze a manifest of the combination.
    Body: {selection: [{library, ref: "<id>@vN"}], target: {new: name} | {library: rel}, freeze: bool, allow_non_llm, mixed_origins}.
    The default target is a NEW library, so no existing library changes; a version already in the target (same source hash) is reused, never
    registered twice. Source versions and manifests are only read; a source library without an identity gets its write-once library_id.json
    (as on its first registration, snapshot or export), so the lineage names it."""
    from skillforge.skills import portable
    from skillforge.skills.library import RegistrationError
    runs_dir = os.path.abspath(runs_dir or RUNS_DIR)
    items = body.get("selection") or []
    if not items or not all(isinstance(x, dict) and REF_RE.match(str(x.get("ref") or "")) for x in items):
        raise CapabilityError("choose capability versions to combine (selection: [{library, ref: '<skill_id>@v<N>'}])")
    sources = []
    for x in items:
        lib = _library(runs_dir, x.get("library"))
        sid, v = str(x["ref"]).split("@v")
        try:
            rec, _ = lib.get(sid, int(v))
        except KeyError as e:
            raise CapabilityError(str(e), 404)
        ok, why = lib.usable(sid, int(v))
        if not ok:
            raise CapabilityError(why)
        sources.append((lib, sid, int(v), rec))
    tiers = {(rec.get("tier") or "reactive") for _, _, _, rec in sources}
    if len(tiers) > 1:
        raise CapabilityError("a combination holds one kind of capability: these versions mix reactive and predictive ones")
    target = body.get("target") or {}
    created = None
    if target.get("new"):
        from lab import workspace as workspace_mod
        try:
            created = workspace_mod.Workspace(runs_dir).fresh_library(target["new"])
        except workspace_mod.WorkspaceError as e:
            raise CapabilityError(str(e), e.status)
        dest = _library(runs_dir, created["runs_relative"])
    else:
        dest = _library(runs_dir, target.get("library"))
        if dest.import_record():
            raise CapabilityError("the target is an imported library; combine into a new library instead")
        if tiers == {"predictive"} and dest.skills() and dest.__class__.__name__ != "PredictiveLibrary":
            raise CapabilityError("predictive versions go into a predictive library (or a new one)")
    adopted, refs = [], []
    for lib, sid, v, rec in sources:
        if os.path.abspath(lib.root) == os.path.abspath(dest.root):
            refs.append(f"{sid}@v{v}")
            adopted.append({"from": f"{_rel(lib.root, runs_dir)}/{sid}@v{v}", "to": f"{sid}@v{v}", "action": "already in the target"})
            continue
        same = next(((e["skill_id"], x["version"]) for e in dest.skills() for x in dest.versions(e["skill_id"]) if x["sha256"] == rec["sha256"]), None)
        if same:
            refs.append(f"{same[0]}@v{same[1]}")
            adopted.append({"from": f"{_rel(lib.root, runs_dir)}/{sid}@v{v}", "to": f"{same[0]}@v{same[1]}", "action": "same source already in the target"})
            continue
        if not lib.import_record():
            lib.library_id(create=True)        # write-once identity (library_id.json) so the lineage names this library, not "unidentified"
        action = "adopted"
        try:
            try:
                new = portable.adopt(lib.root, f"{sid}@v{v}", dest.root)
            except RegistrationError as e:
                # a capability of the same name is already in the target: this implementation becomes its next version (manifests can pin both)
                same_name = next((x["skill_id"] for x in dest.skills() if x.get("name") == rec.get("name")), None)
                if not same_name or "already in" not in str(e):
                    raise
                new = portable.adopt(lib.root, f"{sid}@v{v}", dest.root, as_version_of=same_name)
                action = f"adopted as the next version of {same_name} (same name)"
        except (RegistrationError, portable.PackageError, ValueError) as e:
            raise CapabilityError(f"adopting {_rel(lib.root, runs_dir)}/{sid}@v{v} failed: {e}"
                                  + (f" (already adopted: {', '.join(a['to'] for a in adopted)})" if adopted else ""))
        dest = _library(runs_dir, _rel(dest.root, runs_dir))                # a first adoption may make a new library predictive
        refs.append(f"{new['skill_id']}@v{new['version']}")
        adopted.append({"from": (new.get("lineage") or {}).get("imported_from"), "to": f"{new['skill_id']}@v{new['version']}", "action": action})
    out = {"library": _rel(dest.root, runs_dir), "library_id": dest.library_id(), "created": bool(created), "adopted": adopted, "selection": refs, "manifest": None}
    if body.get("freeze"):
        out["manifest"] = build_manifest({"library": out["library"], "selection": sorted(set(refs)), "allow_non_llm": body.get("allow_non_llm"),
                                          "mixed_origins": body.get("mixed_origins")}, runs_dir)
    return out


def recover(body, runs_dir=None):
    lib = _library(runs_dir, body.get("library"))
    return lib.recover(apply=bool(body.get("apply")))


def discovery_configs():
    return sorted(_rel(p, ROOT) for p in glob.glob(os.path.join(ROOT, "configs", "discovery*.toml")))


def library_job_plan(action, body, runs_dir=None):
    """Arguments of a heavy library job: validate (re-evaluate imported versions) or refine (evaluate a discovery candidate or a hand-written file and,
    if accepted, register it as the capability's next version). Both run the CLI, so the Lab adds no second registration path."""
    runs_dir = os.path.abspath(runs_dir or RUNS_DIR)
    lib = _library(runs_dir, body.get("library"))
    config = str(body.get("config") or "")
    if config not in discovery_configs():
        raise CapabilityError(f"config must be one of {discovery_configs()}")
    lib_rel = _rel(lib.root, ROOT)
    args = ["-m", "skillforge.discovery", "library", action, "--library", lib_rel, "--config", config]
    if action == "validate":
        keys = [k for k in body.get("ids") or [] if REF_RE.match(str(k))]
        if keys:
            args += ["--ids", *keys]
        return {"args": args, "name": f"validate_{os.path.basename(lib.root)}"}
    if action == "refine":
        sid = str(body.get("skill_id") or "")
        if not any(e["skill_id"] == sid for e in lib.skills()):
            raise CapabilityError(f"no capability {sid!r} in {lib_rel}", 404)
        args.insert(4, sid)
        cand = str(body.get("candidate") or "").replace("\\", "/").removeprefix("runs/")
        path = os.path.abspath(os.path.join(runs_dir, *cand.split("/"))) if cand else ""
        if not cand or os.path.commonpath([path, runs_dir]) != runs_dir or not os.path.isfile(os.path.join(path, "skill.py")) \
                or not os.path.isfile(os.path.join(os.path.dirname(os.path.dirname(path)), "run.json")):
            raise CapabilityError("candidate must be a discovery candidate directory under runs/ (<run>/candidates/<id>)")
        args += ["--candidate", _rel(path, ROOT)]
        if body.get("parent_version"):
            args += ["--parent-version", str(int(body["parent_version"]))]
        if body.get("derivation") in ("refined", "parameter_optimized", "rediscovered"):
            args += ["--derivation", body["derivation"]]
        return {"args": args, "name": f"refine_{sid}"}
    raise CapabilityError(f"unknown library job {action!r}")
