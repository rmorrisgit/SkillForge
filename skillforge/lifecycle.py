"""Persistent experiment and pipeline lifecycle state (schema skillforge-lifecycle/1).

Tracks stage transitions and terminal states (running, completed, failed, cancelled, interrupted)
in `lifecycle.json` so interrupted or unsuccessful experiments remain discoverable after restarts
and are clearly distinguished from actively running jobs. Standard library only."""
import json
import os
import time

SCHEMA = "skillforge-lifecycle/1"
FILENAME = "lifecycle.json"
STATES = ("running", "completed", "failed", "cancelled", "interrupted")
TERMINAL_STATES = frozenset({"completed", "failed", "cancelled", "interrupted"})


def _now_iso():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def pid_alive(pid):
    """Best-effort cross-platform check that an OS process id still exists."""
    if not pid or isinstance(pid, bool):
        return False
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    if pid <= 0:
        return False
    if os.name == "nt":
        try:
            import ctypes
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            STILL_ACTIVE = 259
            h = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
            if not h:
                return False
            try:
                code = ctypes.c_ulong()
                if ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code)):
                    return code.value == STILL_ACTIVE
                return False
            finally:
                ctypes.windll.kernel32.CloseHandle(h)
        except Exception:
            return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _read_raw(directory):
    if not directory:
        return None
    path = os.path.join(directory, FILENAME)
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def write_state(directory, *, kind, status, stage=None, stage_status=None, error=None, detail=None, pid=None):
    """Atomically create or update `<directory>/lifecycle.json`, preserving prior stage history."""
    if status not in STATES:
        raise ValueError(f"invalid lifecycle status {status!r}; expected one of {STATES}")
    os.makedirs(directory, exist_ok=True)
    prev = _read_raw(directory) or {}
    now = _now_iso()
    stages = dict(prev.get("stages") or {})
    if stage:
        s_prev = dict(stages.get(stage) or {})
        s_rec = {
            "status": stage_status or status,
            "started_at": s_prev.get("started_at") or now,
            "updated_at": now,
        }
        if (stage_status or status) in TERMINAL_STATES:
            s_rec["finished_at"] = now
        if detail:
            s_rec["detail"] = str(detail)
        if error:
            s_rec["error"] = str(error)[:1000]
        stages[stage] = s_rec

    data = {
        "schema": SCHEMA,
        "kind": kind or prev.get("kind") or "ppo",
        "status": status,
        "stage": stage or prev.get("stage"),
        "stages": stages,
        "pid": os.getpid() if pid is None else pid,
        "started_at": prev.get("started_at") or now,
        "updated_at": now,
        "finished_at": now if status in TERMINAL_STATES else None,
        "error": str(error)[:1000] if error else (prev.get("error") if status == "failed" else None),
    }
    path = os.path.join(directory, FILENAME)
    tmp = f"{path}.tmp.{os.getpid()}.{time.time_ns()}"
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            json.dump(data, f, indent=2, sort_keys=True)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
    return data


def mark_terminal_if_running(directory, status, *, error=None):
    """Transition an existing `running` lifecycle.json to a terminal state (e.g. cancelled/failed from Lab stop)."""
    prev = _read_raw(directory)
    if not prev or prev.get("status") != "running":
        return prev
    return write_state(
        directory,
        kind=prev.get("kind") or "ppo",
        status=status,
        stage=prev.get("stage"),
        stage_status=status,
        error=error,
        pid=prev.get("pid"),
    )


def effective_state(directory, *, is_active_job=False, has_summary=False):
    """Resolve the effective lifecycle record for `directory`, distinguishing actively running jobs
    from interrupted runs after an application restart or crash."""
    raw = _read_raw(directory)
    if raw is None:
        # Backward compatibility: detect older interrupted hybrid pipelines via leftover pipeline_status.json
        pst_path = os.path.join(directory, "pipeline_status.json") if directory else None
        if pst_path and os.path.isfile(pst_path):
            try:
                with open(pst_path, encoding="utf-8") as f:
                    pst = json.load(f)
            except (OSError, ValueError):
                pst = {}
            status = "completed" if has_summary else ("running" if is_active_job else "interrupted")
            return {
                "schema": SCHEMA,
                "kind": "hybrid_pipeline",
                "status": status,
                "stage": pst.get("stage") if isinstance(pst, dict) else None,
                "stages": {},
                "pid": None,
                "started_at": None,
                "updated_at": None,
                "finished_at": None,
                "error": None,
                "reconciled_interrupted": status == "interrupted",
            }
        if has_summary:
            return {"schema": SCHEMA, "kind": "ppo", "status": "completed", "stage": "completed", "stages": {}, "reconciled_interrupted": False}
        if is_active_job:
            return {"schema": SCHEMA, "kind": "ppo", "status": "running", "stage": "training", "stages": {}, "reconciled_interrupted": False}
        return None

    out = json.loads(json.dumps(raw))
    out["reconciled_interrupted"] = False
    if has_summary:
        out["status"] = "completed"
        return out
    if is_active_job:
        out["status"] = "running"
        return out
    if out.get("status") == "running":
        if not pid_alive(out.get("pid")):
            out["status"] = "interrupted"
            out["reconciled_interrupted"] = True
            st = out.get("stage")
            if st and isinstance(out.get("stages"), dict) and st in out["stages"]:
                if out["stages"][st].get("status") == "running":
                    out["stages"][st]["status"] = "interrupted"
    return out
