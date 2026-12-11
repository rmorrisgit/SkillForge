"""PPO-relative evaluation configurations built from the team's own trained reference policies (Discovery page, "Reference configurations").

Three kinds of file, never confused and never overwritten:

  protocol template     a shipped configs/discovery*.toml whose acceptance protocol compares candidates with trained PPO reference policies
                        (acceptance.mode = ppo_relative, or a predictive PPO protocol). Read only. Its references may be research models
                        pinned by sha256; they are never replaced in that file.
  your configuration    configs/discovery_user_<name>.toml, written here once: the template's text with its reference list replaced by the
                        chosen runs, each pinned by its model sha256 (and, when the template names failure evidence, discovery.evidence cleared:
                        failure-driven runs choose an evidence file on the Discovery page). Acceptance and evaluation settings are the template's;
                        the references are part of the protocol hash, so this is a new protocol, never one of the template's frozen hashes.
  frozen protocol       runs/protocol_*.json, written by the discovery CLI's own `protocol --out` command (run as a subprocess, never with
                        --force): protocol hash, seeds, thresholds and the provenance of every reference.

Validation is the discovery package's (skillforge.discovery.config.load and protocol_hash) and the Lab's prerequisite check
(lab.discovery.prerequisites). Nothing here evaluates a skill."""
import datetime
import glob
import json
import os
import re
import subprocess
import sys
import tempfile
import tomllib

from lab import discovery as D
from lab import library as L
from lab import model_class

USER_PREFIX = "discovery_user_"
PROTOCOL_PREFIX = "protocol_user_"
MARKER = "# skillforge-lab-config/1"
NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_]{0,47}$")
REF_HEADER = "[[evaluation.ppo_relative.references]]"
NOT_FREEZABLE = ("Predictive PPO protocols record their protocol hash and the provenance of every reference in each run's report; the discovery "
                 "command takes a frozen protocol file only for reactive acceptance protocols.")
REFERENCE_ROLE = ("A reference plays the five primitive actions: the evaluation replays its games and lets it play on after the candidate. "
                  "Hybrid and skill-aware PPO models act or observe through capabilities the reference runner does not reproduce.")


class RefConfigError(D.DiscoveryError):
    pass


def _rel(path, root):
    return os.path.relpath(path, root).replace(os.sep, "/")


def _cli_path(path):
    """A path as the discovery CLI (cwd = the checkout) reads it: relative inside the checkout, absolute elsewhere (test workspaces)."""
    p = os.path.abspath(path)
    return _rel(p, D.ROOT) if os.path.commonpath([p, D.ROOT]) == D.ROOT else p.replace(os.sep, "/")


def _protocol_key(cfg):
    kind = cfg["discovery"]["capability_kind"]
    return "predictive_" + (cfg["predictive"].get("protocol") or "original") if kind == "predictive" else cfg["acceptance"]["mode"]


def _evaluator_version():
    from skillforge.discovery.evaluator import EVALUATOR_VERSION
    return EVALUATOR_VERSION


def _load(path):
    dcfg = D._dcfg()
    return dcfg.load(path, [])


def _first_comment(path):
    with open(path, encoding="utf-8") as f:
        for ln in f:
            if ln.startswith("#") and not ln.startswith(MARKER):
                return ln.lstrip("# ").strip()
    return ""


def _marker(path):
    """key=value fields of the Lab's marker line, or None when the file was not written here."""
    with open(path, encoding="utf-8") as f:
        for ln in f:
            if ln.startswith(MARKER):
                return {k: v.strip() for k, v in re.findall(r"(\w+)=([^|]+)", ln[len(MARKER):])}
            if ln.strip() and not ln.startswith("#"):
                break
    return None


def _slots(text, cfg):
    """The template's reference slots in order (the first is primary), with the comment written on each run line."""
    notes, block = [], False
    for ln in text.splitlines():
        s = ln.strip()
        if s.startswith(REF_HEADER):
            block = True
            notes.append("")
            continue
        if block and s.startswith("["):
            block = False
        if block and s.startswith("run") and "#" in s:
            notes[-1] = s.split("#", 1)[1].strip()
    refs = [r for r in cfg["evaluation"]["ppo_relative"]["references"] if isinstance(r, dict)]
    return [{"name": r["name"], "template_run": r["run"], "pinned": bool(r.get("sha256")), "primary": i == 0,
             "note": notes[i] if i < len(notes) else ""} for i, r in enumerate(refs)]


def _config_files(root):
    return sorted(glob.glob(os.path.join(root, "configs", "discovery*.toml")))


def _user_name(path):
    base = os.path.basename(path)
    return base[len(USER_PREFIX):-len(".toml")] if base.startswith(USER_PREFIX) and base.endswith(".toml") else None


def templates(root=None):
    """Shipped configurations whose protocol compares candidates with trained PPO references (never the Lab-written ones)."""
    root = root or D.ROOT
    out = []
    for p in _config_files(root):
        if _user_name(p) is not None:
            continue
        try:
            cfg = _load(p)
        except Exception:                                          # a broken file is reported by the Discovery form's own preset list
            continue
        key = _protocol_key(cfg)
        if key not in D.REFERENCE_PROTOCOLS:
            continue
        with open(p, encoding="utf-8") as f:
            text = f.read()
        pre = D.prerequisites(cfg)
        file = _rel(p, root)
        out.append({"file": file, "label": D.PRESET_INFO.get(file) or _first_comment(p), "protocol": key,
                    "protocol_label": (D.PROTOCOLS.get(key) or {}).get("label", key), "capability_kind": cfg["discovery"]["capability_kind"],
                    "slots": _slots(text, cfg), "protocol_hash": D._dcfg().protocol_hash(cfg, _evaluator_version()),
                    "references_status": pre["status"], "references_label": pre["label"],
                    "freezable": cfg["acceptance"]["mode"] == "ppo_relative", "freeze_note": None if cfg["acceptance"]["mode"] == "ppo_relative" else NOT_FREEZABLE})
    return out


def candidates(root=None):
    """Finished trained models in the workspace (runs/<run>/ and imported packages that carry weights), with whether each can be a reference."""
    root = root or D.ROOT
    from skillforge import config as config_mod
    runs = os.path.join(root, "runs")
    dirs = [(d, "local") for d in sorted(glob.glob(os.path.join(runs, "*"))) if not os.path.basename(d).startswith("_")]
    dirs += [(d, "imported") for d in sorted(glob.glob(os.path.join(runs, "_library", "imported", "*")))]
    out = []
    for d, source in dirs:
        model, cfg_path = os.path.join(d, "model.zip"), os.path.join(d, "config.json")
        if not (os.path.isdir(d) and os.path.isfile(model) and os.path.isfile(cfg_path)):
            continue
        cfg = L.cached(cfg_path, L.read_json)
        meta = L.cached(os.path.join(d, "meta.json"), L.read_json) or {}
        if not isinstance(cfg, dict):
            continue
        cls = model_class.classify(cfg, meta)
        ok = cls["variant"] == "standard"
        try:
            mask = config_mod.mask_mode(cfg)
        except Exception:
            mask = None
        t = cfg.get("train") if isinstance(cfg.get("train"), dict) else {}
        out.append({"run": _rel(d, root), "name": os.path.basename(d), "source": source, "class": cls["label"], "compatible": ok,
                    "reason": None if ok else f"{cls['label']}: {REFERENCE_ROLE}", "objective": (cfg.get("reward") or {}).get("objective"),
                    "mask": mask, "timesteps": t.get("total_timesteps"), "seed": t.get("seed"),
                    "algorithm": "MaskablePPO" if mask == "stationary" else "PPO", "model_bytes": os.path.getsize(model)})
    return out


def _sha256(path):
    st = os.stat(path)
    return D._file_sha256(path, st.st_size, st.st_mtime)


def _frozen_docs(root):
    out = []
    for p in sorted(glob.glob(os.path.join(root, "runs", "protocol_*.json"))):
        doc = L.cached(p, L.read_json)
        out.append((p, doc if isinstance(doc, dict) else {}))
    return out


def user_configs(root=None, frozen=None):
    root = root or D.ROOT
    frozen = _frozen_docs(root) if frozen is None else frozen
    out = []
    for p in _config_files(root):
        name = _user_name(p)
        if name is None:
            continue
        mk = _marker(p) or {}
        row = {"file": _rel(p, root), "name": name, "label": _first_comment(p), "template": mk.get("template"), "created": mk.get("created"),
               "lab_created": bool(mk), "protocol_file": f"runs/{PROTOCOL_PREFIX}{name}.json", "error": None}
        try:
            cfg = _load(p)
        except Exception as e:
            out.append({**row, "error": f"{type(e).__name__}: {e}"})
            continue
        h = D._dcfg().protocol_hash(cfg, _evaluator_version())
        refs = [r for r in cfg["evaluation"]["ppo_relative"]["references"] if isinstance(r, dict)]
        statuses = [D.reference_status(r) for r in refs]           # runs are written relative to the checkout (absolute in test workspaces)
        fp = os.path.join(root, "runs", f"{PROTOCOL_PREFIX}{name}.json")
        fdoc = next((d for q, d in frozen if os.path.abspath(q) == os.path.abspath(fp)), None)
        state = "not_frozen" if fdoc is None else ("frozen" if fdoc.get("protocol_hash") == h else "frozen_differs")
        out.append({**row, "protocol": _protocol_key(cfg), "protocol_label": (D.PROTOCOLS.get(_protocol_key(cfg)) or {}).get("label"),
                    "capability_kind": cfg["discovery"]["capability_kind"], "protocol_hash": h,
                    "references": [{"name": r["name"], "run": r["run"], "sha256": r.get("sha256"), "status": s["status"], "text": s["text"]} for r, s in zip(refs, statuses)],
                    "ready": all(s["ok"] for s in statuses), "freezable": cfg["acceptance"]["mode"] == "ppo_relative",
                    "freeze_note": None if cfg["acceptance"]["mode"] == "ppo_relative" else NOT_FREEZABLE,
                    "frozen": state, "frozen_hash": (fdoc or {}).get("protocol_hash")})
    return out


def frozen_protocols(root=None, hashes=None, frozen=None):
    """Every runs/protocol_*.json, with the configurations whose current settings hash to it."""
    root = root or D.ROOT
    hashes = hashes or {}
    rows = []
    for p, doc in (_frozen_docs(root) if frozen is None else frozen):
        h = doc.get("protocol_hash")
        refs = [{"name": r.get("name"), "run": r.get("run"), "model_sha256": r.get("model_sha256")} for r in doc.get("references") or [] if isinstance(r, dict)]
        rows.append({"file": _rel(p, root), "protocol_hash": h, "mode": doc.get("mode"), "evaluator_version": doc.get("evaluator_version"),
                     "created_here": os.path.basename(p).startswith(PROTOCOL_PREFIX), "references": refs,
                     "modified": datetime.datetime.fromtimestamp(os.path.getmtime(p)).isoformat(timespec="seconds"),
                     "matches": sorted(f for f, fh in hashes.items() if fh and fh == h)})
    return rows


def overview(root=None):
    root = root or D.ROOT
    tpl = templates(root)
    frozen = _frozen_docs(root)
    mine = user_configs(root, frozen)
    hashes = {t["file"]: t["protocol_hash"] for t in tpl} | {c["file"]: c.get("protocol_hash") for c in mine}
    cands = candidates(root)
    return {"templates": tpl, "configs": mine, "frozen": frozen_protocols(root, hashes, frozen), "candidates": cands,
            "naming": {"pattern": NAME_RE.pattern, "config": f"configs/{USER_PREFIX}<name>.toml", "protocol": f"runs/{PROTOCOL_PREFIX}<name>.json",
                       "help": "lower-case letters, digits and _ (1-48 characters, starting with a letter or digit)"},
            "reference_role": REFERENCE_ROLE}


# ---- writing a configuration ---------------------------------------------------------------------------------------------------------------

def _rewrite(text):
    """The template text without its reference blocks, and with discovery.evidence cleared (objective_policy evidence -> free).
    Returns (text, changed discovery keys)."""
    out, section, skipping, changed = [], None, False, {}
    for ln in text.splitlines(keepends=True):
        s = ln.strip()
        if s.startswith(REF_HEADER):
            skipping = True
            continue
        if s.startswith("["):
            skipping = False
            section = s.strip("[]").split("]")[0].strip()
        if skipping:
            continue
        if section == "discovery" and re.match(r"evidence\s*=", s) and not re.match(r'evidence\s*=\s*""', s):
            ln, changed["evidence"] = 'evidence = ""   # failure-driven runs choose an evidence file on the Discovery page\n', ""
        elif section == "discovery" and re.match(r'objective_policy\s*=\s*"evidence"', s):
            ln, changed["objective_policy"] = 'objective_policy = "free"   # failure-driven runs set "evidence" with the chosen evidence file\n', "free"
        out.append(ln)
    return "".join(out), changed


def _ref_line(i, name, run, sha, c):
    desc = f"{c['class']}, {c.get('objective') or '?'} reward, {c.get('timesteps') or '?'} steps, seed {c.get('seed')}, {c['source']}"
    return (f"{REF_HEADER}{'      # the FIRST is primary' if i == 0 else ''}\nname = {json.dumps(name)}\nrun = {json.dumps(run)}   # {desc}\n"
            f"sha256 = \"{sha}\"   # pinned when this configuration was created: a changed model stops the evaluation\n")


def plan(body, root=None):
    """Form -> the configuration it would write. Writes nothing. Returns {ok, errors, warnings, file, protocol_file, protocol_hash, references, text, ...}."""
    root = root or D.ROOT
    errors, warnings = [], []
    tpl_file = str(body.get("template") or "").strip().replace("\\", "/")
    tpl = next((t for t in templates(root) if t["file"] == tpl_file), None)
    if tpl is None:
        return {"ok": False, "errors": [f"choose a protocol template (a configs/discovery*.toml file with a PPO-relative protocol), not {tpl_file!r}"], "warnings": []}
    name = str(body.get("name") or "").strip()
    file = f"configs/{USER_PREFIX}{name}.toml"
    proto_file = f"runs/{PROTOCOL_PREFIX}{name}.json"
    if not NAME_RE.match(name):
        errors.append("the name may use lower-case letters, digits and _ (1-48 characters, starting with a letter or digit)")
    else:
        if os.path.exists(os.path.join(root, *file.split("/"))):
            errors.append(f"{file} exists and is never overwritten; choose another name")
        if os.path.exists(os.path.join(root, *proto_file.split("/"))):
            errors.append(f"{proto_file} exists and is never overwritten; choose another name")
    description = " ".join(str(body.get("description") or "").split())[:200]

    cands = {c["run"]: c for c in candidates(root)}
    chosen = body.get("references") or []
    by_slot = {str(r.get("name")): str(r.get("run") or "").strip().replace("\\", "/") for r in chosen if isinstance(r, dict)}
    unknown = sorted(set(by_slot) - {s["name"] for s in tpl["slots"]})
    if unknown:
        errors.append(f"{tpl_file} has no reference slot {', '.join(unknown)}")
    refs, seen = [], set()
    for i, slot in enumerate(tpl["slots"]):
        run = by_slot.get(slot["name"], "")
        if not run:
            if i == 0:
                errors.append(f"choose the primary reference ({slot['name']})")
            continue
        c = cands.get(run)
        if c is None:
            errors.append(f"{slot['name']}: {run} is not a finished trained model in this workspace (runs/<run>/model.zip and config.json)")
            continue
        if not c["compatible"]:
            errors.append(f"{slot['name']}: {run} is not usable as a reference. {c['reason']}")
            continue
        if run in seen:
            errors.append(f"{slot['name']}: {run} is already another reference; each reference is a different model")
            continue
        seen.add(run)
        run_abs = os.path.join(root, *run.split("/"))
        sha = _sha256(os.path.join(run_abs, "model.zip"))
        refs.append({"slot": slot["name"], "name": slot["name"], "run": _cli_path(run_abs), "sha256": sha, "candidate": c})
    if len(refs) < len(tpl["slots"]) and refs and not errors:
        left = [s["name"] for s in tpl["slots"] if s["name"] not in {r["name"] for r in refs}]
        warnings.append(f"{', '.join(left)} left out: the configuration compares candidates with {len(refs)} reference(s) instead of {len(tpl['slots'])}")

    result = {"ok": False, "errors": errors, "warnings": warnings, "file": file, "protocol_file": proto_file, "template": tpl_file,
              "template_protocol_hash": tpl["protocol_hash"], "freezable": tpl["freezable"], "freeze_note": tpl["freeze_note"],
              "references": [{"name": r["name"], "run": r["run"], "sha256": r["sha256"], "class": r["candidate"]["class"], "objective": r["candidate"]["objective"],
                              "timesteps": r["candidate"]["timesteps"], "seed": r["candidate"]["seed"], "mask": r["candidate"]["mask"], "source": r["candidate"]["source"]}
                             for r in refs]}
    if errors:
        return result

    with open(os.path.join(root, *tpl_file.split("/")), encoding="utf-8") as f:
        src = f.read()
    stripped, changed = _rewrite(src)
    if changed:
        warnings.append(f"{tpl_file} names failure evidence for failure-driven runs; this configuration does not (discovery.evidence is empty): "
                        "a failure-driven run chooses an evidence file on the Discovery page")
    created = datetime.datetime.now().isoformat(timespec="seconds")
    header = [f"# {description or f'PPO-relative evaluation with our own reference policies (from {tpl_file})'}",
              f"{MARKER} | template={tpl_file} | created={created}",
              f"# Written by the SkillForge Lab (Discovery > Reference configurations). The acceptance and evaluation settings are those of {tpl_file};",
              "# only the PPO reference policies differ, each pinned by its model sha256. Do not edit: changed references or thresholds are a",
              "# different protocol, so create a new configuration instead.", ""]
    text = "\n".join(header) + "\n" + stripped.rstrip() + "\n\n" + "\n".join(_ref_line(i, r["name"], r["run"], r["sha256"], r["candidate"]) for i, r in enumerate(refs))

    # the written text must parse to exactly the template with the new references (and the cleared evidence): nothing else may change
    expected = tomllib.loads(src)
    expected["evaluation"]["ppo_relative"]["references"] = [{"name": r["name"], "run": r["run"], "sha256": r["sha256"]} for r in refs]
    expected.setdefault("discovery", {}).update(changed)
    try:
        got = tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        got = {"error": str(e)}
    if got != expected:
        errors.append(f"{tpl_file} could not be rewritten safely (its reference list is not a set of [[evaluation.ppo_relative.references]] tables); nothing was written")
        return result

    dcfg = D._dcfg()
    fd, tmp = tempfile.mkstemp(suffix=".toml", prefix="sf_refcfg_")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        resolved = dcfg.load(tmp, [])
    except (dcfg.DiscoveryConfigError, ValueError, KeyError) as e:
        errors.append(f"ConfigError: {e}")
        return result
    finally:
        os.remove(tmp)
    h = dcfg.protocol_hash(resolved, _evaluator_version())
    pre = D.prerequisites(resolved)                              # the Discovery form's own check: present, and matching the pinned sha256
    for i in pre["items"]:
        if not i["ok"]:
            errors.append(f"reference {i['name']}: {i['text']}")
    if h == tpl["protocol_hash"]:
        errors.append("these references give the template's own protocol hash; choose your own reference models")
    same = [r["file"] for r in frozen_protocols(root) if r["protocol_hash"] == h]
    if same:
        warnings.append(f"the protocol hash {h} is already frozen in {', '.join(same)} (the same template and the same models)")
    result.update(ok=not errors, protocol_hash=h, text=text, created=created)
    return result


def save(body, root=None):
    """Write the configuration (exclusive create) and, when asked and possible, freeze its protocol with the discovery CLI."""
    root = root or D.ROOT
    p = plan(body, root)
    if not p["ok"]:
        status = 409 if any("never overwritten" in e for e in p["errors"]) else 400
        raise RefConfigError("; ".join(p["errors"]), status)
    path = os.path.join(root, *p["file"].split("/"))
    try:
        with open(path, "x", encoding="utf-8", newline="\n") as f:
            f.write(p["text"])
    except FileExistsError:
        raise RefConfigError(f"{p['file']} exists and is never overwritten; choose another name", 409)
    out = {"saved": p["file"], "protocol_hash": p["protocol_hash"], "references": p["references"], "warnings": p["warnings"], "frozen": None}
    if body.get("freeze"):
        if not p["freezable"]:
            out["frozen"] = {"ok": False, "skipped": True, "message": p["freeze_note"]}
        else:
            out["frozen"] = _freeze(path, os.path.join(root, *p["protocol_file"].split("/")), p["protocol_hash"], [r["sha256"] for r in p["references"]], root)
    return out


def freeze(body, root=None):
    """Freeze the protocol of a configuration written here (runs/protocol_user_<name>.json); never overwrites."""
    root = root or D.ROOT
    file = str(body.get("config") or "").strip().replace("\\", "/")
    row = next((c for c in user_configs(root) if c["file"] == file), None)
    if row is None:
        raise RefConfigError(f"{file!r} is not one of your configurations (configs/{USER_PREFIX}<name>.toml); templates are frozen from the command line")
    if row["error"]:
        raise RefConfigError(f"{file} does not load: {row['error']}")
    if not row["freezable"]:
        raise RefConfigError(row["freeze_note"])
    if not row["ready"]:
        raise RefConfigError(f"{file}: " + "; ".join(f"{r['name']}: {r['text']}" for r in row["references"] if r["status"] != "present"))
    out = os.path.join(root, *row["protocol_file"].split("/"))
    if os.path.exists(out):
        raise RefConfigError(f"{row['protocol_file']} exists and is never overwritten", 409)
    return _freeze(os.path.join(root, *file.split("/")), out, row["protocol_hash"], [r["sha256"] for r in row["references"]], root)


def _freeze(cfg_abs, out_abs, expected_hash, shas, root):
    args = ["-m", "skillforge.discovery", "protocol", "--config", _cli_path(cfg_abs), "--out", _cli_path(out_abs)]
    command = "python " + " ".join(f'"{a}"' if " " in a else a for a in args)
    try:
        r = subprocess.run([sys.executable, *args], cwd=D.ROOT, capture_output=True, text=True, timeout=600,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except subprocess.TimeoutExpired:
        return {"ok": False, "command": command, "message": "the protocol command did not finish in 10 minutes"}
    tail = "\n".join((r.stdout + r.stderr).strip().splitlines()[-6:])
    if r.returncode != 0 or not os.path.isfile(out_abs):
        return {"ok": False, "command": command, "message": f"the protocol command failed (exit {r.returncode})", "output": tail}
    doc = L.read_json(out_abs) or {}
    pinned = [x.get("model_sha256") for x in doc.get("references") or []]
    problems = []
    if doc.get("protocol_hash") != expected_hash:
        problems.append(f"the frozen hash {doc.get('protocol_hash')} differs from the configuration's {expected_hash}")
    if pinned != shas:
        problems.append("the frozen reference hashes differ from the pinned ones")
    return {"ok": not problems, "file": _rel(out_abs, root), "protocol_hash": doc.get("protocol_hash"), "command": command, "output": tail,
            "message": "; ".join(problems) if problems else f"frozen: protocol {doc.get('protocol_hash')} with {len(pinned)} pinned reference(s)"}
