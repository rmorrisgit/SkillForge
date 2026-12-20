"""The Lab terminal (console.js): a read-mostly activity feed over what the Lab and SkillForge already record, and a restricted command set.

Nothing here runs a shell, evaluates Python or starts a process. The feed reads:

  jobs       the in-memory output of Lab-managed jobs (Job.log, every queue), with the actual command line; complete output stays in lab/logs/
  server     warnings and errors of this Lab server (failed API requests, exceptions, Python warnings), a bounded ring buffer
  discovery  <run>/events.jsonl (written live by skillforge.discovery.workflow) of runs a Lab job writes, runs the user watches, and active runs
             started outside the Lab; and <run>/llm_calls.json (written after each objective, so model calls appear in batches, never streamed)
  training   progress.csv / eval_history.csv / checkpoints / hybrid_eval.jsonl of running training runs (the files training writes; nothing is changed)

Every entry says where it came from (Lab job, server, run records, external files). External processes are only seen through their files: their
stdout and stderr are not available here and are never claimed. Credentials are redacted from every record sent to the browser.

The server passes its own objects in (context) rather than this module importing lab.server: run as `python -m lab.server`, that module is
__main__, and importing it again would create a second set of job queues."""
import collections, glob, json, os, re, shlex, threading, time, uuid

BOOT = uuid.uuid4().hex[:12]                 # a new id per server start: job ids and buffers restart with it
FORMAT = "skillforge-console/1"
MAX_JOB_LINES = 500                          # lines per job per poll
MAX_EVENTS = 400                             # discovery events per run per poll
MAX_CALLS = 60                               # LLM call summaries per run per poll
MAX_WATCH = 6
EXTERNAL_TTL = 15.0                          # seconds the external-activity scan is reused
ACTIVE_TRAIN_S = 180                         # a progress.csv written within this many seconds counts as an active run
ACTIVE_DISCOVERY_S = 600
STREAM_OF_KIND = {"train": "training", "discovery": "discovery", "evidence": "discovery", "references": "discovery", "snapshot": "discovery",
                  "evaluate": "evaluation", "replay": "replay", "games": "replay", "heatmap": "replay"}

# ---- redaction ---------------------------------------------------------------------------------------------------------------------------------
_SECRET_KEY = re.compile(r"(api[_-]?key|secret|password|passwd|authorization|cookie|bearer|access[_-]?token|auth[_-]?token|refresh[_-]?token|^token$|credential)", re.I)
_SECRET_TEXT = re.compile(r"(sk-[A-Za-z0-9_\-]{16,}|Bearer\s+[A-Za-z0-9._\-]{8,}|(?<=//)[^/\s:@]+:[^/\s@]+(?=@))")


def redact(obj):
    """A copy of obj with credential-looking keys and values replaced (keys like api_key/authorization; values like 'sk-…', 'Bearer …', user:pass@)."""
    if isinstance(obj, dict):
        return {k: ("[redacted]" if isinstance(k, str) and _SECRET_KEY.search(k) else redact(v)) for k, v in obj.items()}
    if isinstance(obj, list):
        return [redact(v) for v in obj]
    if isinstance(obj, str):
        return _SECRET_TEXT.sub("[redacted]", obj)
    return obj


# ---- job output with line numbers ----------------------------------------------------------------------------------------------------------------
class LineLog(collections.deque):
    """Job.log: the same bounded deque, also counting every line ever appended, so a reader can ask for the lines after a position."""

    def __init__(self, maxlen):
        super().__init__(maxlen=maxlen)
        self.total = 0

    def append(self, line):
        super().append(line)
        self.total += 1

    def since(self, offset, limit=MAX_JOB_LINES):
        """(first index kept, lines from max(offset, first), next offset). A reader behind `first` lost lines (they are in the saved log file)."""
        lines = list(self)
        first = self.total - len(lines)
        start = max(int(offset), first) if offset is not None else first
        chunk = lines[start - first:start - first + limit]
        return first, chunk, start + len(chunk), start


# ---- server warnings and errors ------------------------------------------------------------------------------------------------------------------
_SERVER = collections.deque(maxlen=600)
_SERVER_SEQ = [0]
_SERVER_LOCK = threading.Lock()


def server_log(level, text, detail=None):
    with _SERVER_LOCK:
        _SERVER_SEQ[0] += 1
        _SERVER.append({"seq": _SERVER_SEQ[0], "t": time.time(), "level": level, "text": redact(str(text))[:4000],
                        "detail": redact(detail) if detail else None})


def server_since(seq):
    with _SERVER_LOCK:
        return [e for e in _SERVER if e["seq"] > int(seq or 0)], _SERVER_SEQ[0]


def install_warning_hook():
    """Python warnings raised inside the server also appear in the console (they still go to stderr as before)."""
    import warnings
    original = warnings.showwarning

    def show(message, category, filename, lineno, file=None, line=None):
        try:
            server_log("warn", f"{category.__name__}: {message} ({os.path.basename(str(filename))}:{lineno})")
        except Exception:
            pass
        return original(message, category, filename, lineno, file, line)
    warnings.showwarning = show



# ---- security -------------------------------------------------------------------------------------------------------------------------------------
LOCAL_HOSTS = {"127.0.0.1", "localhost", "[::1]"}


def check_request(method, headers):
    """None when the request may use the console endpoints, else the reason. The Lab binds to 127.0.0.1; these checks also refuse pages of other
    sites (a cross-origin Origin header), DNS-rebinding hosts (the Host header) and form posts (POST needs JSON and the console's own header,
    which a cross-site page cannot send without a CORS preflight this server never answers)."""
    host = str(headers.get("Host") or "")
    name = host.rsplit(":", 1)[0] if not host.startswith("[") else host.split("]")[0] + "]"
    if name.lower() not in LOCAL_HOSTS:
        return f"host {host!r} is not this Lab"
    origin = headers.get("Origin")
    if origin and origin not in (f"http://{host}",):
        return f"origin {origin!r} is not this Lab"
    if method == "POST":
        if headers.get("X-SkillForge-Console") != "1":
            return "console requests need the X-SkillForge-Console header"
        if not str(headers.get("Content-Type") or "").startswith("application/json"):
            return "console requests must be JSON"
    return None


# ---- the feed ----------------------------------------------------------------------------------------------------------------------------------
def _num(v):
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) else None


class Feed:
    """One poll. ctx (from lab.server): workers, runs_dir, root, read_json, cached, live_progress, capability_telemetry, checkpoints, config_of,
    discovery (lab.discovery module), lab_job_dir (job -> run dir rel or None)."""

    _external = {"t": 0.0, "value": None}

    def __init__(self, ctx):
        self.ctx = ctx
        self.root, self.runs_dir = ctx["root"], ctx["runs_dir"]

    # -- paths
    def rel(self, p):
        return os.path.relpath(p, self.root).replace(os.sep, "/")

    def run_dir(self, text):
        """An absolute discovery run directory under runs/ (with run.json), or None."""
        p = os.path.abspath(os.path.join(self.root, str(text or "").replace("\\", "/")))
        runs = os.path.abspath(self.runs_dir)
        try:
            inside = os.path.commonpath([p, runs]) == runs
        except ValueError:
            inside = False
        return p if inside and os.path.isfile(os.path.join(p, "run.json")) else None

    # -- jobs
    def jobs(self, cursors):
        out = []
        for w in self.ctx["workers"]:
            for j in list(w.jobs):
                log = j.log
                total = getattr(log, "total", len(log))
                if isinstance(log, LineLog):
                    first, lines, nxt, start = log.since(cursors.get(str(j.id)))
                else:
                    first, lines, nxt, start = 0, list(log), len(log), 0
                d = {"id": j.id, "kind": j.kind, "queue": w.kind, "stream": STREAM_OF_KIND.get(j.kind, "cli" if j.kind.startswith("cli") else "server"),
                     "name": j.name, "status": j.status, "command": j.command, "created": j.created, "started": j.started, "finished": j.finished,
                     "exit_code": j.exit_code, "error": redact(j.error) if j.error else None,
                     "log_file": self.rel(j.log_path) if j.log_path else None, "total": total, "first": first, "start": start, "next": nxt,
                     "lines": [redact(x) for x in lines], "run_dir": self.ctx["lab_job_dir"](j)}
                if j.kind == "train" and j.status == "running":
                    d["telemetry"] = self.training_telemetry(j.name, j)
                out.append(d)
        return out

    def training_telemetry(self, run, job=None):
        """A compact summary of what a training run has written so far (progress, evaluations, checkpoints, hybrid capability use)."""
        c = self.ctx
        d = os.path.join(self.runs_dir, run)
        p = c["cached"](os.path.join(d, "progress.csv"), c["read_progress"]) or {}
        hist = c["cached"](os.path.join(d, "eval_history.csv"), c["read_history"]) or {"rows": []}
        cfg = c["cached"](os.path.join(d, "config.json"), c["read_json"]) or {}
        total = (job.info.get("timesteps") if job is not None else None) or ((cfg.get("train") or {}).get("total_timesteps"))
        t = {"run": run, "timesteps": p.get("timesteps"), "total": total, "fps": p.get("fps"), "ep_rew_mean": p.get("ep_rew_mean"),
             "ep_len_mean": p.get("ep_len_mean"), "elapsed": (time.time() - job.started) if job is not None and job.started else p.get("elapsed"),
             "eval_rows": len(hist.get("rows") or []), "checkpoints": len(c["checkpoints"](run)), "algorithm": "PPO",
             "objective": (cfg.get("reward") or {}).get("objective"), "hybrid": None, "latest_eval": None, "train_stats": None}
        if total and t["timesteps"] is not None and t["fps"]:
            t["eta_seconds"] = max(0.0, (total - t["timesteps"]) / t["fps"])
        if hist.get("rows"):
            last = hist["rows"][-1]
            t["latest_eval"] = {k: v for k, v in last.items() if k == "label" or k == "timesteps" or k.endswith(("_score", "_completion_rate", "_first_level_fraction", "_deaths"))}
        prog = c["cached"](os.path.join(d, "progress.csv"), c["read_progress_history"]) or []
        if prog:
            row = prog[-1]
            t["train_stats"] = {k: row.get(k) for k in ("approx_kl", "entropy_loss", "clip_fraction", "explained_variance", "value_loss", "policy_loss", "loss") if row.get(k) is not None}
        try:
            cap = c["capability_telemetry"](d, cfg)
        except Exception:
            cap = None
        if cap is not None:
            ev = (cap.get("evaluations") or [])[-1:] or [None]
            t["hybrid"] = {"max_option_steps": cap.get("max_option_steps"), "evaluations": len(cap.get("evaluations") or []), "latest": ev[0]}
        return t

    # -- discovery runs
    def discovery(self, cursors, watch, lab_dirs, external_dirs):
        dirs = []
        for src, items in (("lab", lab_dirs), ("watched", watch[:MAX_WATCH]), ("external", external_dirs)):
            for x in items:
                p = self.run_dir(x)
                if p and all(p != q for q, _ in dirs):
                    dirs.append((p, src))
        out = []
        for p, src in dirs:
            key = self.rel(p)
            cur = cursors.get(key) or {}
            out.append(self.run_records(p, src, int(cur.get("e") or 0), int(cur.get("c") or 0), cur.get("k")))
        return out

    def candidates(self, p, known_sig):
        """(signature, rows or None): the candidate records of a run (candidates/<id>/candidate.json, via lab.discovery.candidate_rows), sent only when
        they changed since the reader's signature. They carry what events.jsonl does not: runtime screening, static validation, duplicates, cost."""
        cdir = os.path.join(p, "candidates")
        try:
            names = os.listdir(cdir)
        except OSError:
            return None, None
        stamps = []
        for n in names:
            try:
                stamps.append(os.stat(os.path.join(cdir, n, "candidate.json")).st_mtime_ns)
            except OSError:
                pass
        sig = f"{len(stamps)}:{max(stamps) if stamps else 0}"
        if sig == known_sig:
            return sig, None
        rows = self.ctx["discovery"].candidate_rows(p, self.runs_dir)
        keep = ("candidate", "outcome", "last_stage", "failed", "failure_category", "repair_attempts", "static_errors", "static_risks", "runtime_errors",
                "mean_steps", "problems", "normalized", "duplicate_of", "revision", "base")
        return sig, [redact({k: r.get(k) for k in keep}) for r in rows]

    def run_records(self, p, source, ev_from=0, calls_from=0, cand_sig=None):
        c = self.ctx
        run = c["cached"](os.path.join(p, "run.json"), c["read_json"]) or {}
        cfg = run.get("config") or {}
        d = cfg.get("discovery") or {}
        events, n = [], 0
        try:
            with open(os.path.join(p, "events.jsonl"), encoding="utf-8") as f:
                for line in f:
                    if n >= ev_from and len(events) < MAX_EVENTS:
                        try:
                            events.append({"i": n, **redact(json.loads(line))})
                        except ValueError:
                            events.append({"i": n, "kind": "unreadable_line", "text": line[:200]})
                    n += 1
        except OSError:
            pass
        ev_next = ev_from + len(events)
        from skillforge.llm_calls import load_calls
        calls = load_calls(p)
        if not calls:
            raw_calls = c["cached"](os.path.join(p, "llm_calls.json"), c["read_json"])
            raw_calls = raw_calls.get("calls") if isinstance(raw_calls, dict) else raw_calls
            calls = raw_calls if isinstance(raw_calls, list) else []
        has_incremental = os.path.isfile(os.path.join(p, "llm_calls.jsonl"))
        summaries = [call_summary(x, i) for i, x in enumerate(calls[calls_from:calls_from + MAX_CALLS], start=calls_from) if isinstance(x, dict)]
        result = c["cached"](os.path.join(p, "result.json"), c["read_json"])
        agents = run.get("agents") or {}
        prog = agents.get("programmer") or {}
        header = {"run_id": run.get("run_id") or os.path.basename(p), "methodology": c["discovery"].methodology_of(run, cfg),
                  "model": prog.get("model"), "provider": run.get("provider") or d.get("provider"), "backend": run.get("backend") or d.get("backend"),
                  "knowledge": (run.get("knowledge") or {}).get("name") or d.get("knowledge"), "capability_kind": d.get("capability_kind") or "reactive",
                  "protocol": ((cfg.get("predictive") or {}).get("protocol") if d.get("capability_kind") == "predictive" else (cfg.get("acceptance") or {}).get("mode")),
                  "search": d.get("search"), "sampling_budget": d.get("sampling_budget") if d.get("search") == "independent" else None,
                  "max_programmer_calls": d.get("max_programmer_calls") or None, "num_ctx": prog.get("num_ctx"),
                  "screen_only": ((cfg.get("evaluation") or {}).get("ppo_relative") or {}).get("screen_only"),
                  "started": run.get("started"), "origin": run.get("origin")}
        csig, crows = self.candidates(p, cand_sig)
        return {"dir": self.rel(p), "source": source, "header": redact(header), "events": events, "events_next": ev_next, "events_total": n,
                "candidates_sig": csig, "candidates": crows,
                "calls": summaries, "calls_next": calls_from + len(summaries), "calls_total": len(calls),
                "calls_note": ("llm_calls.jsonl records each completed model call incrementally" if has_incremental
                               else "llm_calls.json is written after each objective, so model calls appear in batches; responses are not streamed"),
                "finished": result is not None, "status": (result or {}).get("status")}

    # -- activity outside the Lab, from files only
    def external(self, lab_runs, lab_dirs):
        now = time.time()
        cache = Feed._external
        if cache["value"] is not None and now - cache["t"] < EXTERNAL_TTL:
            v = cache["value"]
        else:
            training, discovery = [], []
            try:
                names = os.listdir(self.runs_dir)
            except OSError:
                names = []
            for n in names:
                pc = os.path.join(self.runs_dir, n, "progress.csv")
                try:
                    age = now - os.stat(pc).st_mtime
                except OSError:
                    continue
                if age <= ACTIVE_TRAIN_S and not os.path.exists(os.path.join(self.runs_dir, n, "train_summary.json")):
                    training.append({"run": n, "age_s": round(age)})
            for pat in ("*/discovery/*/events.jsonl", "*/*/discovery/*/events.jsonl"):
                for f in glob.glob(os.path.join(self.runs_dir, pat)):
                    try:
                        age = now - os.stat(f).st_mtime
                    except OSError:
                        continue
                    dr = os.path.dirname(f)
                    if age <= ACTIVE_DISCOVERY_S and not os.path.exists(os.path.join(dr, "result.json")):
                        discovery.append({"dir": self.rel(dr), "age_s": round(age)})
            v = {"training": training, "discovery": discovery}
            cache.update(t=now, value=v)
        tr = [dict(x, telemetry=self.training_telemetry(x["run"])) for x in v["training"] if x["run"] not in lab_runs]
        di = [x for x in v["discovery"] if x["dir"] not in lab_dirs]
        return {"training": tr, "discovery": di,
                "note": "Processes started outside the Lab are seen only through the files they write (progress, evaluations, discovery events, LLM "
                        "records). Their stdout and stderr are not available here, and nothing here can stop or change them."}

    def poll(self, cursor):
        cursor = cursor if isinstance(cursor, dict) else {}
        same = cursor.get("boot") == BOOT
        jobs = self.jobs(cursor.get("jobs") or {} if same else {})
        lab_dirs = [j["run_dir"] for j in jobs if j.get("run_dir")]
        lab_runs = {j["name"] for j in jobs if j["kind"] == "train" and j["status"] == "running"}
        ext = self.external(lab_runs, set(lab_dirs)) if cursor.get("external", True) else None
        watch = [str(x) for x in (cursor.get("watch") or []) if isinstance(x, str)]
        runs = self.discovery(cursor.get("runs") or {}, watch, lab_dirs, [x["dir"] for x in (ext or {}).get("discovery", [])])
        entries, seq = server_since(cursor.get("server") if same else 0)
        return {"format": FORMAT, "boot": BOOT, "now": time.time(), "jobs": jobs, "server": {"entries": entries, "seq": seq}, "runs": runs, "external": ext}


def call_summary(c, index):
    """What the console lists for one recorded LLM call (the full prompts and reply are fetched on demand)."""
    s = c.get("settings") or {}
    pt, ct, ctx = _num(c.get("prompt_tokens")), _num(c.get("completion_tokens")), _num(s.get("num_ctx"))
    meta = {k: v for k, v in (c.get("meta") or {}).items() if isinstance(v, (str, int, float, bool)) or v is None}
    parse = c.get("parse") or {}
    started, dur = _num(c.get("started")), _num(c.get("duration_s"))
    return redact({"index": c.get("call_index", index), "role": c.get("role"), "model": c.get("model") or s.get("model"), "provider": c.get("provider"),
                   "started": started, "finished": (started + dur) if started is not None and dur is not None else None, "duration_s": dur,
                   "load_s": _num(c.get("load_s")), "prompt_tokens": pt, "est_prompt_tokens": _num(c.get("est_prompt_tokens")), "completion_tokens": ct,
                   "num_ctx": ctx, "context_used": ((pt or 0) + (ct or 0)) / ctx if ctx and pt is not None else None, "max_tokens": s.get("max_tokens"),
                   "attempts": c.get("attempts"), "finish_reason": c.get("finish_reason"), "ok": c.get("ok", True), "error": str(c.get("error"))[:600] if c.get("error") else None,
                   "parse_ok": parse.get("ok"), "parse_problems": [str(x)[:300] for x in (parse.get("problems") or [])][:4], "meta": meta,
                   "candidate": meta.get("candidate"), "repair_attempt": meta.get("format_attempt"), "seed": c.get("seed"), "structured": c.get("structured"),
                   "response_chars": len(c.get("response") or "") if isinstance(c.get("response"), str) else None})


def call_detail(feed, dir_text, index):
    p = feed.run_dir(dir_text)
    if p is None:
        raise LookupError(f"{dir_text!r} is not a discovery run directory under runs/")
    from skillforge.llm_calls import load_calls
    calls = load_calls(p)
    if not calls:
        raw_calls = feed.ctx["cached"](os.path.join(p, "llm_calls.json"), feed.ctx["read_json"])
        calls = raw_calls.get("calls") if isinstance(raw_calls, dict) else raw_calls
    if not isinstance(calls, list) or not 0 <= int(index) < len(calls):
        raise LookupError(f"no recorded LLM call {index} in {feed.rel(p)}/llm_calls.json")
    c = calls[int(index)]
    know = feed.ctx["cached"](os.path.join(p, "knowledge.json"), feed.ctx["read_json"]) or {}
    roles = (know.get("roles") or (know.get("knowledge") or {}).get("roles") or {}) if isinstance(know, dict) else {}
    if not roles:
        run = feed.ctx["cached"](os.path.join(p, "run.json"), feed.ctx["read_json"]) or {}
        roles = (run.get("knowledge") or {}).get("roles") or {}
    r = roles.get(c.get("role")) or {}
    sections = [{"id": s.get("id"), "est_tokens": s.get("est_tokens")} for s in (r.get("sections") or []) + (r.get("tail_sections") or []) if isinstance(s, dict)]
    parsed = (c.get("parse") or {}).get("parsed")
    return redact({"summary": call_summary(c, int(index)), "messages": [{"role": m.get("role"), "content": m.get("content")} for m in c.get("messages") or [] if isinstance(m, dict)],
                   "response": c.get("response"), "parse": {"ok": (c.get("parse") or {}).get("ok"), "problems": (c.get("parse") or {}).get("problems"),
                                                            "parsed": parsed if isinstance(parsed, dict) else None},
                   "settings": c.get("settings"), "schema": c.get("schema"), "schema_sha256": c.get("schema_sha256"),
                   "knowledge_sections": sections, "run": feed.rel(p),
                   "labels": {"messages": "the prompts the application sent (system prompt = role text and knowledge sections; user prompt = objective, evidence, research, feedback)",
                              "response": "the model's reply exactly as recorded", "parse": "the application's reading of that reply (parsed fields, normalized source, problems)"}})


SAFE_ID = re.compile(r"^[A-Za-z0-9_.\-]{1,80}$")


def candidate_detail(feed, dir_text, cid):
    p = feed.run_dir(dir_text)
    if p is None or not SAFE_ID.match(str(cid or "")):
        raise LookupError("unknown run or candidate")
    d = os.path.join(p, "candidates", cid)
    if not os.path.isdir(d):
        raise LookupError(f"no candidate {cid} in {feed.rel(p)}")
    rj = lambda n: feed.ctx["cached"](os.path.join(d, n), feed.ctx["read_json"])
    read = lambda n, cap=60000: (open(os.path.join(d, n), encoding="utf-8", errors="replace").read()[:cap] if os.path.isfile(os.path.join(d, n)) else None)
    cand, ev = rj("candidate.json") or {}, rj("evaluation.json") or {}
    reqs = [{k: r.get(k) for k in ("name", "passed", "value", "threshold", "op", "detail")} for r in (ev.get("requirements") or []) if isinstance(r, dict)]
    if not reqs:
        reqs = [{k: r.get(k) for k in ("name", "passed", "value", "threshold")} for r in ((cand.get("screen") or {}).get("requirements") or []) if isinstance(r, dict)]
    status = ev.get("status") or cand.get("outcome")
    responses = sorted(n for n in os.listdir(d) if re.match(r"^(programmer|critic)_response\d+\.txt$", n))
    dev = (ev.get("stages") or {}).get("dev") or {}
    return redact({"run": feed.rel(p), "candidate": cid, "status": status, "accepted": bool(ev.get("accepted")),
                   "screened": bool(ev.get("screened") or cand.get("screened")), "registered_as": cand.get("skill_id"),
                   "claim": ("accepted and registered" if cand.get("skill_id") else "development-screened only: not accepted, not registered"
                             if (ev.get("screened") or cand.get("screened")) else "rejected" if status else None),
                   "last_stage": ev.get("last_stage") or cand.get("last_stage"), "failed": ev.get("failed_requirements") or cand.get("failed_requirements") or [],
                   "failure_category": cand.get("failure_category"), "repair_attempts": cand.get("repair_attempts", cand.get("format_retries_used")),
                   "requirements": reqs, "navigation": dev.get("navigation") or (cand.get("screen") or {}).get("navigation"),
                   "screen": {k: (cand.get("screen") or {}).get(k) for k in ("error_counts", "error_examples", "first_failing_state", "mean_steps", "max_steps")},
                   "static_check": cand.get("static_check"), "normalization": cand.get("source_normalization"), "problems": cand.get("problems"),
                   "tie_policy": cand.get("tie_policy"),
                   "source": read("skill.py"), "responses": [{"file": n, "text": read(n, 20000)} for n in responses[:6]],
                   "critique": rj("critique.json"), "feedback": ev.get("feedback"), "protocol": (ev.get("protocol") or {}).get("mode")})


# ---- the restricted command set --------------------------------------------------------------------------------------------------------------------
COMMANDS = {
    "help": ("help [command]", "list the commands, or explain one"),
    "status": ("status", "server, queues, heavy job and LLM provider status"),
    "jobs": ("jobs [all]", "running and queued Lab jobs (all: finished ones too)"),
    "logs": ("logs <job id> [lines] | logs files | logs file <name> [lines]", "a job's output, or the saved log files in lab/logs"),
    "models": ("models [filter]", "trained models (training runs under runs/)"),
    "skills": ("skills [filter]", "registered skills of the libraries under runs/"),
    "candidates": ("candidates <run dir | latest> [failed|accepted|runtime]", "candidates of a discovery run with outcome and reason"),
    "runs": ("runs [n]", "the newest discovery runs"),
    "capsets": ("capsets", "capability sets (frozen manifests)"),
    "configs": ("configs", "saved training configurations and configs/*.toml"),
    "llm": ("llm status | llm models", "the configured LLM provider: reachability, installed models"),
    "watch": ("watch <run dir> | watch off <run dir>", "follow a discovery run's events and LLM records in the console (browser side)"),
    "clear": ("clear", "clear the displayed output (saved logs are untouched; browser side)"),
    "history": ("history", "the commands you typed (browser side)"),
    "credits": ("credits", "display project credits"),
    "queue": ("queue", "queue the command sent from Training or Discovery, unchanged, through that page's own validation (browser side)"),
}
MAX_ROWS = 200


class CliError(Exception):
    pass


def run_command(line, ctx):
    """Parse and answer one command line. Only the commands above exist; arguments are data, never code or shell text."""
    line = str(line or "").strip()
    if len(line) > 2000:
        raise CliError("command too long")
    try:
        argv = shlex.split(line, posix=True)
    except ValueError as e:
        raise CliError(f"cannot parse the command: {e}")
    if not argv:
        return {"lines": []}
    cmd, args = argv[0].lower(), argv[1:]
    if cmd in ("python", "py", "powershell", "pwsh", "cmd", "bash", "sh") or cmd.startswith((".\\", "./")) or "python" in cmd:
        raise CliError("this console does not run shell or Python commands. A command sent from Training or Discovery is queued with `queue` "
                       "(it goes through the page's own validation); type `help` for the console's commands")
    fn = _HANDLERS.get(cmd)
    if fn is None:
        close = [c for c in COMMANDS if c.startswith(cmd[:2])]
        raise CliError(f"unknown command {cmd!r}" + (f"; did you mean {', '.join(close)}?" if close else "") + " (type help)")
    return fn(args, ctx)


def _table(rows, columns):
    return {"columns": columns, "rows": [[("" if r.get(c) is None else r.get(c)) for c in columns] for r in rows[:MAX_ROWS]], "more": max(0, len(rows) - MAX_ROWS)}


def _help(args, ctx):
    if args:
        c = COMMANDS.get(args[0].lower())
        if not c:
            raise CliError(f"no command {args[0]!r}")
        return {"lines": [{"text": f"usage: {c[0]}"}, {"text": c[1]}]}
    return {"lines": [{"text": "SkillForge console commands (restricted: no shell, no Python):"}],
            "table": _table([{"command": v[0], "does": v[1]} for v in COMMANDS.values()], ["command", "does"])}


def _status(args, ctx):
    st = ctx["state"]()
    count = lambda k, s: sum(1 for j in st.get(k) or [] if j.get("status") == s)
    rows = [{"queue": k.replace("_jobs", ""), "running": count(k, "running"), "queued": count(k, "queued")} for k in st if k.endswith("_jobs")]
    h = ctx["health"]()
    llm = h.get("llm") or {}
    heavy = (st.get("heavy") or {}).get("running")
    return {"lines": [{"text": f"Lab server {BOOT} · runs folder {ctx['rel'](ctx['runs_dir'])} · heavy jobs exclusive: {(st.get('heavy') or {}).get('exclusive')}"},
                      {"text": f"heavy job running: {heavy['kind']} {heavy['name']} (job {heavy['id']})" if heavy else "no heavy job running"},
                      {"level": "ok" if llm.get("available") else "warn", "text": f"LLM provider {llm.get('endpoint')}: {'reachable' if llm.get('available') else 'not reachable'}"
                       f"{'' if not llm.get('model') else ' · model ' + llm['model'] + (' installed' if llm.get('model_installed') else ' NOT installed')}"
                       f"{' · ' + llm['error'] if llm.get('error') else ''}"}],
            "table": _table(rows, ["queue", "running", "queued"])}


def _jobs(args, ctx):
    rows = []
    for w in ctx["workers"]:
        for j in list(w.jobs):
            if args[:1] == ["all"] or j.status in ("queued", "running"):
                rows.append({"id": j.id, "queue": w.kind, "kind": j.kind, "name": j.name, "status": j.status, "exit": j.exit_code,
                             "started": time.strftime("%H:%M:%S", time.localtime(j.started)) if j.started else ""})
    lines = [] if rows else [{"text": "no running or queued Lab jobs" + ("" if args[:1] == ["all"] else " (jobs all: finished ones too)")}]
    return {"lines": lines, "table": _table(rows, ["id", "queue", "kind", "name", "status", "exit", "started"]) if rows else None}


def _int(text, default, lo=1, hi=5000):
    try:
        return max(lo, min(hi, int(text)))
    except (TypeError, ValueError):
        return default


LOG_NAME = re.compile(r"^[A-Za-z0-9_.\-]{1,200}\.log$")


def log_files(log_dir, limit=100):
    try:
        names = [n for n in os.listdir(log_dir) if LOG_NAME.match(n)]
    except OSError:
        return []
    rows = []
    for n in names:
        st = os.stat(os.path.join(log_dir, n))
        rows.append({"name": n, "bytes": st.st_size, "modified": st.st_mtime})
    return sorted(rows, key=lambda r: -r["modified"])[:limit]


def log_tail(log_dir, name, lines=400):
    if not LOG_NAME.match(str(name or "")):
        raise CliError("a log file name looks like 20261210-221856_train_name.log (see logs files)")
    p = os.path.join(log_dir, name)
    if not os.path.isfile(p):
        raise CliError(f"no saved log lab/logs/{name}")
    with open(p, encoding="utf-8", errors="replace") as f:
        tail = collections.deque(f, maxlen=lines)
    return [redact(x.rstrip("\r\n")) for x in tail]


def _logs(args, ctx):
    if not args:
        raise CliError("usage: " + COMMANDS["logs"][0])
    if args[0] == "files":
        rows = [dict(r, modified=time.strftime("%Y-%m-%d %H:%M", time.localtime(r["modified"]))) for r in log_files(ctx["log_dir"])]
        return {"lines": [{"text": f"saved job logs in {ctx['rel'](ctx['log_dir'])} (complete output of every Lab job; never deleted by the console)"}],
                "table": _table(rows, ["name", "bytes", "modified"])}
    if args[0] == "file":
        if len(args) < 2:
            raise CliError("usage: logs file <name> [lines]")
        return {"lines": [{"text": x, "level": _level(x)} for x in log_tail(ctx["log_dir"], args[1], _int(args[2] if len(args) > 2 else None, 400))]}
    if not args[0].isdigit():
        raise CliError("usage: " + COMMANDS["logs"][0])
    jid, n = int(args[0]), _int(args[1] if len(args) > 1 else None, 200)
    for w in ctx["workers"]:
        j = w.find(jid)
        if j is not None:
            lines = list(j.log)[-n:]
            note = [{"text": f"(complete output: {ctx['rel'](j.log_path)})", "level": "muted"}] if j.log_path else []
            return {"lines": [{"text": redact(x), "level": _level(x)} for x in lines] + note, "filter": {"job": jid}}
    raise CliError(f"no Lab job {jid} (jobs all lists them; a server restart forgets finished jobs, their logs stay in lab/logs)")


def _level(line):
    s = str(line)
    if s.startswith("[lab] done") or s.startswith("[lab] ") and " done (" in s:
        return "ok"
    if re.search(r"\b(Traceback|Error|ERROR|Exception|FAILED|failed)\b", s):
        return "error"
    if re.search(r"\b(warn|Warning|WARNING|deprecated)\b", s):
        return "warn"
    return None


def _filter(rows, args, keys):
    words = [a.lower() for a in args]
    return [r for r in rows if all(any(w in str(r.get(k) or "").lower() for k in keys) for w in words)]


def _models(args, ctx):
    rows = []
    for n in ctx["run_names"]():
        try:
            i = ctx["run_info"](n)
        except Exception:
            continue
        rows.append({"run": n, "status": i.get("status"), "objective": i.get("objective"), "timesteps": i.get("timesteps_done"),
                     "type": "hybrid" if ctx["is_hybrid_run"](n) else "standard", "model": "yes" if i.get("has_model") else "no"})
    rows = _filter(rows, args, ("run", "objective", "status", "type"))
    return {"lines": [{"text": f"{len(rows)} training run(s)"}], "table": _table(rows, ["run", "status", "type", "objective", "timesteps", "model"])}


def _skills(args, ctx):
    entries = ctx["catalogue"]().entries()
    rows = [{"id": e.get("skill_id") or e.get("name"), "version": e.get("version"), "library": e.get("library"), "tier": e.get("tier"),
             "origin": e.get("origin"), "status": e.get("status")} for e in entries if e.get("registered")]
    rows = _filter(rows, args, ("id", "library", "tier", "origin", "status"))
    return {"lines": [{"text": f"{len(rows)} registered skill version(s)"}], "table": _table(rows, ["id", "version", "library", "tier", "origin", "status"])}


def _runs(args, ctx):
    rows = ctx["discovery"].discovery_runs(ctx["runs_dir"], limit=_int(args[0] if args else None, 15, 1, 200))
    rows = [{"dir": r["dir"], "status": r["status"], "model": r.get("model"), "knowledge": r.get("knowledge"), "methodology": r.get("methodology"),
             "candidates": r.get("candidates"), "accepted": r.get("accepted"), "updated": time.strftime("%m-%d %H:%M", time.localtime(r["updated"]))} for r in rows]
    return {"lines": [{"text": "newest discovery runs (watch <dir> follows one; candidates <dir> lists its candidates)"}],
            "table": _table(rows, ["dir", "status", "methodology", "model", "knowledge", "candidates", "accepted", "updated"])}


def _candidates(args, ctx):
    if not args:
        raise CliError("usage: " + COMMANDS["candidates"][0])
    disc = ctx["discovery"]
    target = args[0]
    if target == "latest":
        rows = disc.discovery_runs(ctx["runs_dir"], limit=1)
        if not rows:
            raise CliError("no discovery run under runs/")
        target = rows[0]["dir"]
    try:
        p = disc.resolve_run_dir(target, ctx["runs_dir"])
    except Exception as e:
        raise CliError(str(e))
    rows = disc.candidate_rows(p, ctx["runs_dir"])
    f = args[1] if len(args) > 1 else ""
    if f == "failed":
        rows = [r for r in rows if r.get("outcome") not in ("accepted",)]
    elif f == "accepted":
        rows = [r for r in rows if r.get("outcome") == "accepted"]
    elif f == "runtime":
        rows = [r for r in rows if r.get("runtime_problem")]
    out = [{"candidate": r["candidate"], "outcome": r.get("outcome"), "category": r.get("failure_category"), "stage": r.get("last_stage"),
            "repairs": r.get("repair_attempts"), "why": ", ".join(r.get("failed") or [])[:160] or (r.get("static_errors") or [""])[0][:160]} for r in rows]
    return {"lines": [{"text": f"{disc.rel(p)}: {len(out)} candidate(s). Click a candidate in the feed (watch {disc.rel(p)}) for its source, requirements and replies."}],
            "table": _table(out, ["candidate", "outcome", "category", "stage", "repairs", "why"]), "watch": disc.rel(p)}


def _capsets(args, ctx):
    rows = [{"name": r["name"], "skills": r["skill_count"], "production": "yes" if r["production"] else "no", "in use": "yes" if r["in_use"] else "no",
             "integrity": "ok" if r["integrity"]["ok"] else "FAILED", "library": r["library"]} for r in ctx["capsets"]().listing()["sets"]]
    return {"lines": [{"text": f"{len(rows)} capability set(s)"}], "table": _table(rows, ["name", "skills", "production", "in use", "integrity", "library"])}


def _configs(args, ctx):
    rows = [{"name": r["name"], "kind": "saved training", "file": r["file"]} for r in ctx["saved_configs"]()]
    for p in sorted(glob.glob(os.path.join(ctx["root"], "configs", "*.toml"))):
        rows.append({"name": os.path.basename(p), "kind": "discovery" if os.path.basename(p).startswith("discovery") else "training", "file": ctx["rel"](p)})
    return {"lines": [{"text": f"{len(rows)} configuration(s)"}], "table": _table(rows, ["name", "kind", "file"])}


def _llm(args, ctx):
    sub = (args[:1] or ["status"])[0]
    if sub == "status":
        s = ctx["discovery"].llm_status()
        return {"lines": [{"level": "ok" if s.get("available") else "error", "text": f"endpoint {s.get('endpoint')}: {'reachable' if s.get('available') else 'not reachable'}"},
                          {"text": f"configured programmer model: {s.get('model') or '(chosen in the Discovery form)'}"
                                   f"{'' if not s.get('model') else (' · installed' if s.get('model_installed') else ' · NOT installed')} · {s.get('installed_models')} model(s) installed"},
                          *([{"level": "error", "text": s["error"]}] if s.get("error") else [])]}
    if sub == "models":
        disc = ctx["discovery"]
        m = disc.models(disc._dcfg().load(None, []))
        return {"lines": [{"level": "ok" if m["available"] else "error", "text": f"{m['endpoint']}: {len(m['models'])} installed model(s)" + (f" · {m['error']}" if m.get("error") else "")}],
                "table": _table([{"model": x} for x in m["models"]], ["model"])}
    raise CliError("usage: " + COMMANDS["llm"][0])


def _browser_side(args, ctx):
    raise CliError("this command is handled by the console in the browser")


_HANDLERS = {"help": _help, "status": _status, "jobs": _jobs, "logs": _logs, "models": _models, "skills": _skills, "candidates": _candidates,
             "runs": _runs, "capsets": _capsets, "configs": _configs, "llm": _llm, "watch": _browser_side, "clear": _browser_side,
             "history": _browser_side, "queue": _browser_side, "credits": _browser_side}
