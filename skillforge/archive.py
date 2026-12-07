"""Archive lightweight research results into results/, and keep the reference-model manifest.

    python -m skillforge.archive results [--runs-dir runs] [--dest results/runs]
    python -m skillforge.archive verify-results [--archive results/runs] [--runs-dir runs]
    python -m skillforge.archive models add RUN[@CHECKPOINT] [RUN[@CHECKPOINT] ...] [--id NAME] [--manifest results/models.json]
    python -m skillforge.archive models verify [--manifest results/models.json] [--require]

`results` writes, for every finished run under runs/ (except EXCLUDE), into <dest>/<run>/:
    config.json, meta.json, train_summary.json, eval_history.csv   as in the run (JSON paths made repository-relative)
    progress.csv.gz                                                 the SB3 training log, gzipped
    monitor_summary.json                                            training episodes, level completions and their
                                                                    timesteps, from the Monitor logs
    evals/episodes.csv.gz, evals/index.json                         every evaluation of every checkpoint (below)
    evals/<label>.json                                              full evaluation records of significant checkpoints
    evals_posthoc/...                                               the same for post-hoc evaluations (+ history.csv)
plus runs/references/. Checkpoints, normalization statistics and raw Monitor logs stay in runs/ (git-ignored).
An existing destination directory is never written into.

Evaluation tables (format skillforge-episodes/1). episodes.csv.gz has one row per checkpoint, suite and episode:
label, timesteps, suite, episode, then every per-episode field the evaluation recorded. Each cell is a JSON literal
(lists such as pellets_per_level stay lists); an empty cell means the field was not recorded at that checkpoint
(evaluations written before the pellet metrics have no pellet fields). index.json holds, per checkpoint, the record
header (policy, run, checkpoint, timesteps, hashes), its evaluation protocol, the suites and episode fields in
order, and the shape of each summary (repeated structures are stored once and referenced by position). Summaries are not stored: they are recomputed from the episodes
(load_eval), and `verify-results` checks that every reconstructed record equals the original in runs/.

Significant checkpoints keep their full JSON record as well: every final evaluation, the checkpoints in
results/models.json and results/replays/, and the best checkpoint of each BEST_CHECKPOINT_RUNS run.

`models add` records a model (RUN is a run directory, CHECKPOINT a timestep or 'final', default 'final') in the
manifest with SHA-256 checksums of model and normalization files, configuration, hashes, observation representation,
normalization settings, library versions and its evaluation summary. The files themselves are shared outside git
(shared drive or GitHub Releases); `models verify` checks local copies against the manifest (files not present locally are skipped; --require fails on them)."""
import argparse, csv, glob, gzip, hashlib, io, json, os, shutil, sys

from skillforge.metrics import _stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEEP_JSON = ["config.json", "meta.json", "train_summary.json"]
KEEP_COPY = ["eval_history.csv"]
EVAL_DIRS = ["evals", "evals_posthoc"]
EXCLUDE = {"comparison_v1/standard/seed1_t100000"}          # the initial 100k smoke test
BEST_CHECKPOINT_RUNS = {"comparison_v1"}                     # B0: keep its peak before the collapse
BEST_BY = ("sto_fixed", "score")
EPISODES_FORMAT = "skillforge-episodes/1"
MONITOR_FORMAT = "skillforge-monitor-summary/1"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rel(path):
    return os.path.relpath(path, ROOT).replace(os.sep, "/")


def portable(value):
    """Rewrite absolute paths inside the repository (in any JSON string) as repository-relative POSIX paths, so
    archived files carry no machine-specific paths."""
    if isinstance(value, dict):
        return {k: portable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [portable(v) for v in value]
    if isinstance(value, str):
        norm = value.replace("\\", "/")
        root = ROOT.replace("\\", "/").rstrip("/") + "/"
        if norm.lower().startswith(root.lower()):
            return norm[len(root):]
    return value


def write_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "x", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
        f.write("\n")


def gzip_writer(path):
    """Deterministic gzip (no timestamp or file name in the header), so unchanged content gives identical bytes."""
    return gzip.GzipFile(filename="", mode="wb", fileobj=open(path, "xb"), mtime=0, compresslevel=9)


def label_key(label):
    return (1, 0) if label == "final" else (0, int(label))


# ---- evaluation tables -------------------------------------------------------------------------------------------

def _summary_shape(summary):
    return {k: (list(v) if isinstance(v, dict) else None) for k, v in summary.items()}


def recompute_summary(episodes, shape):
    """Recompute a stored summary from its episodes. `shape` lists the summary's keys (and the statistics of each
    aggregated key), so summaries written by older code (without medians or pellet metrics) are reproduced too."""
    def field(name):
        return [e[name] for e in episodes if name in e]
    full = {
        "episodes": len(episodes),
        "score": _stats(field("score")),
        "levels_cleared": _stats(field("levels_cleared")),
        "completion_rate": sum(e["levels_cleared"] >= 1 for e in episodes) / len(episodes),
        "episodes_completing_first_level": sum(e["levels_cleared"] >= 1 for e in episodes),
        "first_level_fraction": _stats(field("first_level_fraction")),
        "pellets_per_level": _stats([p for e in episodes for p in e.get("pellets_per_level", [])]),
        "first_level_clear_ticks": _stats([e["level_clear_ticks"][0] for e in episodes if e.get("level_clear_ticks")]),
        "level_clear_ticks": _stats([t for e in episodes for t in e.get("level_clear_ticks", [])]),
        "deaths": _stats(field("deaths")),
        "steps": _stats(field("steps")),
        "truncated_rate": sum(e["truncated"] for e in episodes) / len(episodes),
    }
    out = {}
    for key, stats in shape.items():
        value = full[key]
        out[key] = {s: value[s] for s in stats} if stats is not None and value is not None else value
    return out


def write_eval_table(src_dir, out_dir, keep_labels):
    """All <label>.json records of src_dir -> out_dir/episodes.csv.gz + index.json; full JSON for keep_labels."""
    records = {os.path.basename(p)[:-5]: portable(json.load(open(p, encoding="utf-8")))
               for p in glob.glob(os.path.join(src_dir, "*.json"))}
    labels = sorted(records, key=label_key)
    fields = []
    for label in labels:
        for s in records[label]["suites"].values():
            for e in s["episodes"]:
                fields += [k for k in e if k not in fields]
    protocols, key_orders, layouts, index = [], [], [], []

    def ref(table, item):                                   # store repeated structures once, refer by position
        if item not in table:
            table.append(item)
        return table.index(item)
    os.makedirs(out_dir, exist_ok=True)
    with io.TextIOWrapper(gzip_writer(os.path.join(out_dir, "episodes.csv.gz")), encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["label", "timesteps", "suite", "episode"] + fields)
        for label in labels:
            rec = records[label]
            suites = []
            for name, s in rec["suites"].items():
                layout = {"episode_fields": list(s["episodes"][0]) if s["episodes"] else [],
                          "summary_shape": _summary_shape(s["summary"])}
                suites.append([name, len(s["episodes"]), ref(layouts, layout)])
                for i, e in enumerate(s["episodes"]):
                    w.writerow([label, rec.get("timesteps"), name, i] +
                               [json.dumps(e[k]) if k in e else "" for k in fields])
            index.append({"label": label, "full_record": label in keep_labels,
                          "header": {k: v for k, v in rec.items() if k not in ("suites", "eval_protocol")},
                          "key_order": ref(key_orders, list(rec)),
                          "eval_protocol": ref(protocols, rec.get("eval_protocol")), "suites": suites})
            if label in keep_labels:
                write_json(os.path.join(out_dir, f"{label}.json"), rec)
    write_json(os.path.join(out_dir, "index.json"), {
        "format": EPISODES_FORMAT, "fields": fields, "eval_protocols": protocols, "key_orders": key_orders,
        "suite_layouts": layouts,
        "checkpoints_note": "suites: [name, episodes, suite_layouts position]; key_order, eval_protocol: positions",
        "checkpoints": index})
    return len(labels), sum(label in keep_labels for label in labels)


def load_eval_table(eval_dir):
    """{label: evaluation record} reconstructed from an archived evals/ or evals_posthoc/ directory."""
    meta = json.load(open(os.path.join(eval_dir, "index.json"), encoding="utf-8"))
    rows = {}
    with io.TextIOWrapper(gzip.open(os.path.join(eval_dir, "episodes.csv.gz"), "rb"), encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            rows.setdefault((r["label"], r["suite"]), []).append(r)
    out = {}
    for ck in meta["checkpoints"]:
        suites = {}
        for name, n, layout_i in ck["suites"]:
            layout = meta["suite_layouts"][layout_i]
            eps = [{k: json.loads(r[k]) for k in layout["episode_fields"]}
                   for r in sorted(rows.get((ck["label"], name), []), key=lambda r: int(r["episode"]))]
            if len(eps) != n:
                raise ValueError(f"{eval_dir}: {ck['label']} {name} has {len(eps)} rows, index says {n}")
            suites[name] = {"summary": recompute_summary(eps, layout["summary_shape"]), "episodes": eps}
        parts = {**ck["header"], "eval_protocol": meta["eval_protocols"][ck["eval_protocol"]], "suites": suites}
        out[ck["label"]] = {k: parts[k] for k in meta["key_orders"][ck["key_order"]]}
    return out


def load_eval(archived_run, label, sub="evals"):
    """One reconstructed evaluation record (label: a timestep as text, or 'final') of an archived run."""
    return load_eval_table(os.path.join(archived_run, sub))[label]


# ---- monitor summaries -------------------------------------------------------------------------------------------

def monitor_summary(run, n_envs, total_timesteps):
    """Training episodes from the Monitor logs. The vector envs step in lockstep, so an episode that ends after an
    env's k-th step ends at training timestep k * n_envs."""
    files = sorted(glob.glob(os.path.join(run, "monitor", "*.monitor.csv")))
    if not files:
        return None
    episodes, completions, scores = 0, [], []
    steps = 0
    for path in files:
        env = os.path.basename(path).split(".")[0]
        with open(path, encoding="utf-8") as f:
            next(f)                                              # '#{"t_start": ..., "env_id": ...}'
            cum = 0
            for i, row in enumerate(csv.DictReader(f)):
                if row.get("level") in (None, "") or row.get("score") in (None, ""):
                    raise ValueError(f"{path}: Monitor log without level/score columns")
                length, level = int(row["l"]), int(float(row["level"]))
                cum += length
                episodes += 1
                steps += length
                scores.append(int(float(row["score"])))
                if level > 0:
                    completions.append({"timesteps": cum * n_envs, "env": env, "episode_in_env": i,
                                        "levels_cleared": level, "score": int(float(row["score"])),
                                        "episode_steps": length, "wall_seconds": float(row["t"])})
    completions.sort(key=lambda c: c["timesteps"])
    return {"format": MONITOR_FORMAT, "source": "monitor/env*.monitor.csv (training envs, not evaluation)",
            "n_envs": n_envs, "total_timesteps": total_timesteps, "episodes": episodes,
            "steps_in_completed_episodes": steps,
            "score": _stats(scores),
            "episodes_clearing_a_level": len(completions),
            "first_level_completion_timesteps": completions[0]["timesteps"] if completions else None,
            "level_completions": completions,
            "timesteps_definition": "env step count at episode end x n_envs (training timestep of that vector step)"}


# ---- results archive ---------------------------------------------------------------------------------------------

def significant_checkpoints():
    """{run (repository-relative): labels} referenced by results/models.json and results/replays/."""
    keep = {}
    manifest = os.path.join(ROOT, "results", "models.json")
    if os.path.exists(manifest):
        for m in json.load(open(manifest, encoding="utf-8"))["models"]:
            keep.setdefault(m["run"], set()).add(str(m["checkpoint"]))
    for p in glob.glob(os.path.join(ROOT, "results", "replays", "*.json")):
        rec = json.load(open(p, encoding="utf-8"))
        if "source" in rec:                                       # skip results/replays/index.json
            keep.setdefault(rec["source"]["run"], set()).add(str(rec["source"]["checkpoint"]))
    return keep


def best_label(src_dir):
    suite, metric = BEST_BY
    best = None
    for p in glob.glob(os.path.join(src_dir, "*.json")):
        label = os.path.basename(p)[:-5]
        if label == "final":
            continue
        value = json.load(open(p, encoding="utf-8"))["suites"][suite]["summary"][metric]["mean"]
        if best is None or value > best[0]:
            best = (value, label)
    return best[1] if best else None


def archive_results(runs_dir, dest):
    if os.path.exists(dest):
        raise FileExistsError(f"{dest} exists; archive into a new directory")
    referenced = significant_checkpoints()
    n_runs = n_records = n_full = 0
    for summary in sorted(glob.glob(os.path.join(runs_dir, "*", "*", "seed*", "train_summary.json"))):
        run = os.path.dirname(summary)
        name = os.path.relpath(run, runs_dir).replace(os.sep, "/")
        if name in EXCLUDE:
            print(f"excluded {name}")
            continue
        out = os.path.join(dest, name)
        os.makedirs(out)
        for f in KEEP_JSON:
            if os.path.exists(os.path.join(run, f)):
                write_json(os.path.join(out, f), portable(json.load(open(os.path.join(run, f), encoding="utf-8"))))
        for f in KEEP_COPY:
            if os.path.exists(os.path.join(run, f)):
                shutil.copyfile(os.path.join(run, f), os.path.join(out, f))
        if os.path.exists(os.path.join(run, "progress.csv")):
            with open(os.path.join(run, "progress.csv"), "rb") as f, gzip_writer(os.path.join(out, "progress.csv.gz")) as g:
                shutil.copyfileobj(f, g)
        cfg = json.load(open(os.path.join(run, "config.json"), encoding="utf-8"))
        ms = monitor_summary(run, cfg["train"]["n_envs"], json.load(open(summary))["total_timesteps"])
        if ms:
            write_json(os.path.join(out, "monitor_summary.json"), ms)
        run_rel = rel(run)
        for sub in EVAL_DIRS:
            src = os.path.join(run, sub)
            if not glob.glob(os.path.join(src, "*.json")):
                continue
            keep = {"final"} | referenced.get(run_rel, set())
            if name.split("/")[0] in BEST_CHECKPOINT_RUNS:
                keep.add(best_label(src))
            n, k = write_eval_table(src, os.path.join(out, sub), keep)
            n_records, n_full = n_records + n, n_full + k
            for extra in glob.glob(os.path.join(src, "*.csv")):          # evals_posthoc/history.csv
                shutil.copyfile(extra, os.path.join(out, sub, os.path.basename(extra)))
        n_runs += 1
    for p in glob.glob(os.path.join(runs_dir, "references", "*", "*.json")):
        write_json(os.path.join(dest, os.path.relpath(p, runs_dir)), portable(json.load(open(p, encoding="utf-8"))))
    files = [os.path.join(d, f) for d, _, fs in os.walk(dest) for f in fs]
    size = sum(os.path.getsize(p) for p in files)
    print(f"archived {n_runs} runs, {n_records} evaluation records ({n_full} also kept in full) into {dest}: "
          f"{len(files)} files, {size / 1e6:.2f} MB")


def verify_results(archive, runs_dir):
    """Reconstruct every archived evaluation record and compare it with the original in runs/; check that full
    records equal the reconstruction and that no original record is missing. Returns the number of problems."""
    bad = checked = 0
    for index in sorted(glob.glob(os.path.join(archive, "*", "*", "seed*", "*", "index.json"))):
        eval_dir = os.path.dirname(index)
        name = os.path.relpath(os.path.dirname(eval_dir), archive)
        sub = os.path.basename(eval_dir)
        recon = load_eval_table(eval_dir)
        originals = glob.glob(os.path.join(runs_dir, name, sub, "*.json"))
        if sorted(os.path.basename(p)[:-5] for p in originals) != sorted(recon):
            print(f"FAIL  {name}/{sub}: checkpoint labels differ from runs/")
            bad += 1
        for p in originals:
            label = os.path.basename(p)[:-5]
            checked += 1
            if recon.get(label) != portable(json.load(open(p, encoding="utf-8"))):
                print(f"FAIL  {name}/{sub}/{label}.json: reconstruction differs from the original")
                bad += 1
            full = os.path.join(eval_dir, f"{label}.json")
            if os.path.exists(full) and json.load(open(full, encoding="utf-8")) != recon.get(label):
                print(f"FAIL  {name}/{sub}/{label}.json: full record differs from the reconstruction")
                bad += 1
    print(f"{'FAILED' if bad else 'OK'}: {checked} evaluation records reconstructed and compared with runs/, {bad} problems")
    return bad


def eval_summary(run_dir, checkpoint):
    label = "final" if checkpoint is None else str(checkpoint)
    for sub in ("evals", "evals_posthoc"):
        p = os.path.join(run_dir, sub, f"{label}.json")
        if os.path.exists(p):
            rec = json.load(open(p))
            out = {}
            for suite, s in rec["suites"].items():
                s = s["summary"]
                frac = s.get("first_level_fraction")             # absent in evaluations written before the pellet metrics
                out[suite] = {"episodes": s["episodes"], "score_mean": round(s["score"]["mean"], 1),
                              "first_level_fraction_mean": round(frac["mean"], 4) if frac else None,
                              "completion_rate": round(s["completion_rate"], 4) if "completion_rate" in s else None}
            return rec.get("timesteps"), out
    return None, None


def model_entry(spec, entry_id=None):
    from skillforge.evaluate import checkpoint_paths
    run, _, ck = spec.partition("@")
    run_dir = os.path.abspath(run)
    checkpoint = None if ck in ("", "final") else int(ck)
    model, norm = checkpoint_paths(run_dir, checkpoint)
    cfg = json.load(open(os.path.join(run_dir, "config.json")))
    meta = json.load(open(os.path.join(run_dir, "meta.json")))
    steps, ev = eval_summary(run_dir, checkpoint)
    n = cfg["normalize"]
    return {
        "id": entry_id or f"{os.path.basename(os.path.dirname(os.path.dirname(run_dir)))}/{os.path.basename(run_dir)}@{checkpoint or 'final'}",
        "run": rel(run_dir), "checkpoint": checkpoint if checkpoint else "final", "timesteps": steps,
        "config_name": cfg["name"], "arm": cfg.get("arm"), "seed": cfg.get("seed"),
        "hashes": {k: meta.get(k) for k in ("config_hash", "shared_config_hash", "training_hash", "eval_hash")},
        "policy_obs": cfg["env"].get("policy_obs", "raw_v1"), "action_mode": cfg.get("action_mode", "primitive"),
        "normalization": {"obs_keys": n["obs_keys"], "norm_reward": n["reward"], "clip_obs": n["clip_obs"],
                          "gamma": cfg["ppo"]["gamma"], "stats_file": "vecnormalize.pkl"},
        "net_arch": cfg["policy"].get("net_arch"),
        "env": {k: cfg["env"].get(k) for k in ("frame_skip", "max_episode_steps", "noop_max", "life_penalty")},
        "versions": {k: meta.get(k) for k in ("python", "torch", "stable_baselines3", "gymnasium", "numpy", "native_library_sha256")},
        "files": {"model": {"path": rel(model), "sha256": sha256(model), "bytes": os.path.getsize(model)},
                  "vecnormalize": {"path": rel(norm), "sha256": sha256(norm), "bytes": os.path.getsize(norm)}},
        "evaluation": ev, "hosting": None,
    }


def models_add(specs, entry_id, manifest):
    data = json.load(open(manifest)) if os.path.exists(manifest) else {"format": "skillforge-models/1", "models": []}
    for spec in specs:
        e = model_entry(spec, entry_id if len(specs) == 1 else None)
        if any(m["id"] == e["id"] for m in data["models"]):
            print(f"already in the manifest: {e['id']}")
            continue
        data["models"].append(e)
        print(f"added {e['id']}")
    os.makedirs(os.path.dirname(os.path.abspath(manifest)), exist_ok=True)
    with open(manifest, "w") as f:
        json.dump(data, f, indent=1)
        f.write("\n")


def models_verify(manifest, require=False):
    """Checksum the local copies. Files that are not present are skipped unless require is set."""
    bad = 0
    for m in json.load(open(manifest))["models"]:
        for kind, f in m["files"].items():
            p = os.path.join(ROOT, f["path"])
            if not os.path.exists(p):
                print(f"MISSING  {m['id']} {kind}: {f['path']}" + ("" if require else "  (not present locally, skipped)"))
                bad += bool(require)
            elif sha256(p) != f["sha256"]:
                print(f"CHANGED  {m['id']} {kind}: {f['path']}")
                bad += 1
    print(f"{'FAILED' if bad else 'OK'}: {bad} problems")
    return 1 if bad else 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("results")
    r.add_argument("--runs-dir", default=os.path.join(ROOT, "runs"))
    r.add_argument("--dest", default=os.path.join(ROOT, "results", "runs"))
    v = sub.add_parser("verify-results")
    v.add_argument("--archive", default=os.path.join(ROOT, "results", "runs"))
    v.add_argument("--runs-dir", default=os.path.join(ROOT, "runs"))
    m = sub.add_parser("models")
    m.add_argument("action", choices=["add", "verify"])
    m.add_argument("specs", nargs="*")
    m.add_argument("--id", default=None)
    m.add_argument("--require", action="store_true", help="verify: fail when a listed file is missing locally")
    m.add_argument("--manifest", default=os.path.join(ROOT, "results", "models.json"))
    a = p.parse_args(argv)
    if a.cmd == "results":
        archive_results(a.runs_dir, a.dest)
        return 0
    if a.cmd == "verify-results":
        return 1 if verify_results(a.archive, a.runs_dir) else 0
    if a.action == "add":
        models_add(a.specs, a.id, a.manifest)
        return 0
    return models_verify(a.manifest, a.require)


if __name__ == "__main__":
    sys.exit(main())
