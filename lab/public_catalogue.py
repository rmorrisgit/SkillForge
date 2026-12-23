"""Build-time validated public catalogue and pre-compressed asset manifest (schema skillforge-public-catalogue/1).

Generated during public deployment builds (`python deploy/build_public.py`) into `deploy/.public_cache/`
(git-ignored, never modifying original `reference_runs/` artifacts).

At runtime in `PUBLIC_MODE`, `lab/server.py` checks whether the prebuilt catalogue exists and matches
the current filesystem fingerprint of `reference_runs/` and `pacman_gym/web/replays/index.json`:
- If valid: `/api/library`, `/api/library/<id>`, `/api/compare`, and `/api/heatmaps` are served directly
  from the validated catalogue with zero runtime directory scanning, hashing, or replay JSON parsing.
- If absent or stale (e.g. local public-mode run without running `build_public.py`, or tests patching
  directories): `lab/server.py` transparently falls back to live `Library(..., sources=PUBLIC_SOURCES)`.
"""
import gzip
import hashlib
import json
import os
import shutil
import threading
import time

LAB_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(LAB_DIR)

SCHEMA = "skillforge-public-catalogue/1"
CACHE_DIR = os.path.join(ROOT, "deploy", ".public_cache")
CATALOGUE_FILE = "catalogue.json"
GZ_DIR_NAME = "gz"
PRECOMPRESS_MIN_BYTES = 16 * 1024

_loaded_lock = threading.Lock()
_loaded_cache = {}  # path -> (mtime_ns, size, doc)


def _stat_pair(path):
    try:
        st = os.stat(path)
        return [st.st_mtime_ns, st.st_size]
    except OSError:
        return None


def _dir_files_stat(path, suffix=".json"):
    if not os.path.isdir(path):
        return []
    out = []
    try:
        with os.scandir(path) as it:
            for entry in it:
                if suffix and not entry.name.endswith(suffix):
                    continue
                try:
                    st = entry.stat()
                    out.append([entry.name, st.st_mtime_ns, st.st_size])
                except OSError:
                    continue
    except OSError:
        return []
    out.sort()
    return out


def compute_fingerprint(reference_dir, replay_dir, examples_dir):
    """Fast stat-only fingerprint of all public inputs (< 1 ms). Any change to a reference run,
    replay, heatmap, or bundled example invalidates the prebuilt catalogue immediately."""
    from lab import library as library_mod

    ref_runs = []
    if os.path.isdir(reference_dir):
        for name in sorted(os.listdir(reference_dir)):
            if name[0] in "_." or not library_mod.NAME_RE.match(name) or not os.path.isdir(os.path.join(reference_dir, name)):
                continue
            d = library_mod.run_folder(reference_dir, name)
            files = {
                fn: _stat_pair(os.path.join(d, fn))
                for fn in (
                    "config.json", "meta.json", "train_summary.json", "eval_history.csv", "progress.csv",
                    "evals.jsonl", "hybrid_eval.jsonl", "hybrid_telemetry.json", "model.zip",
                )
            }
            ref_runs.append({
                "name": name,
                "files": files,
                "replays": _dir_files_stat(os.path.join(d, "replays"), ".json"),
                "heatmaps": _dir_files_stat(os.path.join(d, "heatmaps"), ".json"),
                "checkpoints": _dir_files_stat(os.path.join(d, "checkpoints"), ".zip"),
                "standalone_evals": [x for x in _dir_files_stat(d, ".json") if x[0].startswith("eval_")],
            })

    index_path = os.path.join(replay_dir, "index.json")
    index_stat = _stat_pair(index_path)
    bundled_replays = []
    if index_stat is not None:
        try:
            with open(index_path, encoding="utf-8") as f:
                idx = json.load(f)
            for item in (idx.get("replays") or []) if isinstance(idx, dict) else []:
                fn = item.get("file") if isinstance(item, dict) else None
                if isinstance(fn, str) and library_mod.FILE_RE.match(fn):
                    bundled_replays.append([fn, _stat_pair(os.path.join(replay_dir, fn))])
        except (OSError, ValueError):
            pass

    return {
        "schema": SCHEMA,
        "reference_runs": ref_runs,
        "bundled_index": index_stat,
        "bundled_replays": bundled_replays,
        "examples": _dir_files_stat(examples_dir, ".json"),
    }


def _precompress_file(src_path, gz_dir):
    """Write a gzipped copy of `src_path` into `gz_dir/<sha256>.gz` without modifying `src_path`.
    Returns metadata dict {rel_path, size, mtime_ns, sha256, gz_file, gz_size}."""
    st = os.stat(src_path)
    h = hashlib.sha256()
    with open(src_path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    digest = h.hexdigest()
    gz_name = f"{digest}.gz"
    gz_path = os.path.join(gz_dir, gz_name)
    if not os.path.isfile(gz_path):
        tmp = f"{gz_path}.tmp.{os.getpid()}.{threading.get_ident()}.{time.time_ns()}"
        try:
            with open(src_path, "rb") as src, gzip.open(tmp, "wb", compresslevel=6) as dst:
                shutil.copyfileobj(src, dst, length=1 << 20)
            os.replace(tmp, gz_path)
        finally:
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass
    rel = os.path.relpath(src_path, ROOT).replace(os.sep, "/")
    return {
        "rel_path": rel,
        "size": st.st_size,
        "mtime_ns": st.st_mtime_ns,
        "sha256": digest,
        "gz_file": gz_name,
        "gz_size": os.path.getsize(gz_path),
    }


def build_public_catalogue(
    reference_dir=None,
    replay_dir=None,
    examples_dir=None,
    cache_dir=CACHE_DIR,
    verify_strict=True,
):
    """Validate all public reference runs and replays and write the build-time public catalogue + pre-compressed
    gzip replays into `cache_dir`."""
    from lab import library as library_mod
    from lab import server as server_mod
    from skillforge import lineage as lineage_mod

    reference_dir = reference_dir or library_mod.REFERENCE_DIR
    replay_dir = replay_dir or library_mod.REPLAY_DIR
    examples_dir = examples_dir or library_mod.EXAMPLES_DIR

    # Run full validation with fresh Library over public sources only
    lib = library_mod.Library(
        runs_dir=os.path.join(cache_dir, "_empty_runs"),
        reference_dir=reference_dir,
        replay_dir=replay_dir,
        examples_dir=examples_dir,
        sources=("bundled", "reference"),
    )
    all_entries = lib.all()
    public_entries = [e for e in all_entries if e.get("source") in ("bundled", "reference")]

    if verify_strict:
        for e in public_entries:
            cs = e.get("config_status") or {}
            if cs.get("verification") == "mismatch":
                raise RuntimeError(f"public build validation failed: {e['id']} has configuration hash mismatch")
            for r in e.get("replays") or []:
                probs = (r.get("experiment") or {}).get("problems") or []
                if probs:
                    raise RuntimeError(f"public build validation failed: {e['id']}/{r['file']} has experiment problems: {probs[0]}")

    # 1. GET /api/library payload
    entries_list = [{**lib.public(e), "actions": lib.model_actions(e)} for e in public_entries]
    library_response = {
        "entries": entries_list,
        "environments": {k: {"label": v["label"]} for k, v in library_mod.ENVIRONMENTS.items()},
        "problems": list(lib.problems),
        "import_dir": os.path.relpath(lib.import_dir, ROOT).replace(os.sep, "/"),
        "limits": {"max_package_mib": library_mod.MAX_PACKAGE_BYTES // 2**20},
    }

    # 2. GET /api/library/<id> details + compare sources
    entry_details = {}
    compare_sources = {}
    for e in public_entries:
        eid = e["id"]
        full = lib.get(eid)
        replays_with_budget = [{**r, "budget_options": library_mod.budget_options(full, r)} for r in full["replays"]]
        entry_details[eid] = {
            **full,
            "replays": replays_with_budget,
            "budget_options": library_mod.budget_options(full, None),
            "actions": lib.model_actions(e),
        }

        cfg = full["config"] or {}
        hist = full["history"] or {"columns": [], "rows": []}
        summary = full["summary"]
        info = {
            "name": eid,
            "label": full.get("display_name") or full["name"],
            "display_name": full.get("display_name") or full["name"],
            "source": full["source"],
            "status": full["status"],
            "objective": full["objective"],
            "weights": full["weights"],
            "timesteps": full["training_budget"],
            "timesteps_done": full["timesteps_done"],
            "seed": full["seed"],
            "started": full["provenance"].get("started"),
            "eval_hash": full["hashes"]["evaluation"] or full["hashes"]["stored_evaluation"],
            "training_hash": full["hashes"]["training"] or full["hashes"]["stored_training"],
            "suites": full.get("suites") or [s["name"] for s in (cfg.get("eval") or {}).get("suites", []) if isinstance(s, dict) and "name" in s],
            "has_model": full["artifacts"]["model"],
            "checkpoints": full["artifacts"]["checkpoints"],
            "evaluations": len(hist["rows"]),
            "max_episode_steps": full.get("max_episode_steps"),
            "standalone_evaluations": full.get("standalone_evaluations") or [],
            "has_config": full["has_config"],
            "classification": full["classification"],
            "replay_only": not hist["rows"] and not summary,
            "collision_mode": full.get("collision_mode") or "legacy",
            "lineage": lineage_mod.compact(full.get("lineage")) if isinstance(full.get("lineage"), dict) else None,
            "config_status": {k: full["config_status"][k] for k in ("kind", "verification", "level", "label")},
        }
        meta = {"eval_hash": info["eval_hash"], "training_hash": info["training_hash"], "git_commit": full["provenance"].get("git_commit")}
        meta = {k: v for k, v in meta.items() if v}
        folder = os.path.join(ROOT, *full["folder"].split("/")) if full.get("folder") else None
        full_meta = e["_detail"]["meta"] if "_detail" in e else None
        outcomes = server_mod.compare_outcomes(folder)
        metrics = library_mod.run_metrics(folder, cfg, full_meta or meta, summary)
        compare_sources[eid] = {
            "info": info,
            "cfg": cfg,
            "meta": meta,
            "summary": summary,
            "history": hist,
            "replays": full["replays"],
            "metrics": metrics,
            **outcomes,
        }

    # 3. GET /api/heatmaps payload (for reference runs)
    ref_names = sorted(
        n for n in (os.listdir(reference_dir) if os.path.isdir(reference_dir) else [])
        if n[0] not in "_." and library_mod.NAME_RE.match(n) and os.path.isdir(os.path.join(reference_dir, n))
    )
    heat_runs = []
    heat_files = []
    for name in ref_names:
        d = library_mod.run_folder(reference_dir, name)
        cfg = library_mod.cached(os.path.join(d, "config.json"), library_mod.read_json)
        if isinstance(cfg, dict) and cfg:
            has_summary = os.path.exists(os.path.join(d, "train_summary.json"))
            lc = library_mod.effective_lifecycle(d, is_active=False, has_summary=has_summary)
            ck_dir = os.path.join(d, "checkpoints")
            cks = sorted(int(m.group(1)) for f in os.listdir(ck_dir) if (m := library_mod.CHECKPOINT_RE.match(f))) if os.path.isdir(ck_dir) else []
            heat_runs.append({
                "name": name,
                "status": library_mod.status_from_lifecycle(lc, is_active=False, has_summary=has_summary),
                "suites": [s["name"] for s in library_mod.get_path(cfg, "eval.suites") or [] if isinstance(s, dict) and "name" in s],
                "checkpoints": cks,
                "has_model": os.path.exists(os.path.join(d, "model.zip")),
            })
        hdir = os.path.join(d, server_mod.HEATMAP_DIR)
        if os.path.isdir(hdir):
            for fn in os.listdir(hdir):
                if not server_mod.HEATMAP_FILE_RE.match(fn):
                    continue
                h = library_mod.cached(os.path.join(hdir, fn), library_mod.read_json)
                if not h or "layers" not in h:
                    continue
                s = h.get("summary") or {}
                mean = lambda k: (s.get(k) or {}).get("mean")
                mp = h.get("model_provenance") if isinstance(h.get("model_provenance"), dict) else {}
                heat_files.append({
                    "run": name, "file": fn, "heatmap_id": h.get("heatmap_id"), "policy": h.get("policy"),
                    "kind": h.get("kind"), "checkpoint": h.get("checkpoint"), "suite": h.get("suite"),
                    "seed": h.get("seed"), "episodes": h.get("episodes"), "timesteps": h.get("timesteps"),
                    "eval_hash": h.get("eval_hash"), "max_episode_steps": h.get("max_episode_steps"),
                    "model_sha256": mp.get("model_sha256"), "created": h.get("created"),
                    "score": mean("score"), "deaths": mean("deaths"), "completion_rate": s.get("completion_rate"),
                })
    heat_files.sort(key=lambda x: x["created"] or "", reverse=True)
    heatmaps_response = {"runs": heat_runs, "files": heat_files, "jobs": []}

    # 4. Pre-compress large public replays (and map replay files for O(1) lookup)
    gz_dir = os.path.join(cache_dir, GZ_DIR_NAME)
    os.makedirs(gz_dir, exist_ok=True)
    compressed_files = {}
    replay_file_map = {}
    for e in public_entries:
        eid = e["id"]
        if e["source"] == "reference":
            base = library_mod.run_folder(reference_dir, e["name"])
            for r in e.get("replays") or []:
                fn = r.get("file")
                if not fn:
                    continue
                p = os.path.join(base, "replays", fn)
                if os.path.isfile(p):
                    rel = os.path.relpath(p, ROOT).replace(os.sep, "/")
                    replay_file_map[f"{eid}/{fn}"] = rel
                    if os.path.getsize(p) >= PRECOMPRESS_MIN_BYTES:
                        info_gz = _precompress_file(p, gz_dir)
                        compressed_files[rel] = info_gz

    doc = {
        "schema": SCHEMA,
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "fingerprint": compute_fingerprint(reference_dir, replay_dir, examples_dir),
        "library_response": library_response,
        "entry_details": entry_details,
        "compare_sources": compare_sources,
        "heatmaps_response": heatmaps_response,
        "replay_file_map": replay_file_map,
        "compressed_files": compressed_files,
    }

    os.makedirs(cache_dir, exist_ok=True)
    out_path = os.path.join(cache_dir, CATALOGUE_FILE)
    tmp = f"{out_path}.tmp.{os.getpid()}.{threading.get_ident()}.{time.time_ns()}"
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            json.dump(doc, f, separators=(",", ":"))
        os.replace(tmp, out_path)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
    return out_path, doc


def load_public_catalogue(reference_dir, replay_dir, examples_dir, cache_dir=CACHE_DIR):
    """Return the validated prebuilt public catalogue dict if present and matching the current filesystem
    fingerprint; otherwise None (caller falls back to live Library scanning)."""
    path = os.path.join(cache_dir, CATALOGUE_FILE)
    try:
        st = os.stat(path)
    except OSError:
        return None
    with _loaded_lock:
        hit = _loaded_cache.get(path)
        if hit is not None and hit[0] == st.st_mtime_ns and hit[1] == st.st_size:
            doc = hit[2]
        else:
            doc = None
    if doc is None:
        try:
            with open(path, encoding="utf-8") as f:
                doc = json.load(f)
        except (OSError, ValueError):
            return None
        if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
            return None
        with _loaded_lock:
            _loaded_cache[path] = (st.st_mtime_ns, st.st_size, doc)
    if doc.get("fingerprint") != compute_fingerprint(reference_dir, replay_dir, examples_dir):
        return None
    return doc


def precompressed_gzip_path(file_path, catalogue, cache_dir=CACHE_DIR):
    """Return path to a verified pre-compressed .gz copy of `file_path`, or None if unavailable/stale."""
    if not catalogue:
        return None
    comp = catalogue.get("compressed_files")
    if not isinstance(comp, dict):
        return None
    try:
        rel = os.path.relpath(file_path, ROOT).replace(os.sep, "/")
        info = comp.get(rel)
        if not isinstance(info, dict):
            return None
        st = os.stat(file_path)
        if st.st_size != info.get("size") or st.st_mtime_ns != info.get("mtime_ns"):
            return None
        gz_path = os.path.join(cache_dir, GZ_DIR_NAME, info["gz_file"])
        if os.path.isfile(gz_path):
            return gz_path
    except OSError:
        return None
    return None
