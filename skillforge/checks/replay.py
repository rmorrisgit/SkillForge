"""Replay area: format, verification on PacmanEnv, tamper detection, export of a policy episode with telemetry,
and (if node and the WASM build are available) agreement of the WASM engine."""
import copy, json, os, shutil, subprocess, tempfile

from skillforge import replay as rp
from skillforge.checks import ROOT, check, pathfinding_episode


def _node_verify(path):
    node = shutil.which("node")
    wasm = os.path.join(ROOT, "pacman_gym", "web", "pacman_core.wasm")
    if not node or not os.path.exists(wasm):
        print("SKIP  WASM verification (node or pacman_gym/web/pacman_core.wasm not available)")
        return
    p = subprocess.run([node, os.path.join(ROOT, "pacman_gym", "web", "replay.mjs"), path],
                       capture_output=True, text=True, cwd=ROOT)
    check("WASM engine verifies the replay", p.returncode == 0, (p.stdout + p.stderr).strip()[-200:])


def _scripted_replay():
    """A short replay made directly on PacmanEnv: no-op start, then a fixed action pattern."""
    actions = [1, 1, 2, 2, 3, 3, 4, 4] * 10
    metrics, digest = rp.simulate(7, actions)
    return {
        "format": rp.FORMAT,
        "engine": {"engine_source_sha256": rp.engine_source_sha256(), "native_library_sha256": None,
                   "frame_skip": 4, "max_episode_steps": 100000},
        "source": {}, "note": "check", "noop_start": 7, "actions": actions, "decisions": None, "telemetry": None,
        "outcome": {**{k: metrics[k] for k in rp.OUTCOME_KEYS}, "final_obs_digest": digest},
    }


def run(ctx):
    r = _scripted_replay()
    check("scripted replay verifies", rp.verify(r) == [], str(rp.verify(r)))
    check("simulation is repeatable", rp.simulate(7, r["actions"]) == rp.simulate(7, r["actions"]))

    bad = copy.deepcopy(r)
    bad["actions"] = bad["actions"][:30] + [2] * 50          # different play from step 30
    check("changed actions are detected", rp.verify(bad) != [], str(rp.simulate(7, bad["actions"])[1]) + " vs " + r["outcome"]["final_obs_digest"])
    bad = copy.deepcopy(r)
    bad["outcome"]["score"] += 10
    check("changed recorded outcome is detected", rp.verify(bad) != [])
    bad = copy.deepcopy(r)
    bad["noop_start"] = 8
    check("changed no-op start is detected", rp.verify(bad) != [])
    bad = copy.deepcopy(r)
    bad["format"] = "skillforge-replay/2"
    check("unknown format version is rejected", rp.verify(bad) != [])
    bad = copy.deepcopy(r)
    bad["telemetry"] = {"value": [0.0]}
    check("telemetry length is validated", rp.verify(bad) != [])

    check("pathfinding reference episode is available", pathfinding_episode(ctx)["score"] > 0)

    rdir = os.path.join(ROOT, "results", "replays")
    index = json.load(open(os.path.join(rdir, "index.json"), encoding="utf-8"))
    listed = sorted(e["file"] for e in index["replays"])
    files = sorted(f for f in os.listdir(rdir) if f.endswith(".json") and f != "index.json")
    check("results/replays/index.json (browser demo list) names exactly the replay files",
          index["format"] == rp.INDEX_FORMAT and listed == files, f"listed {listed}, files {files}")
    bad = {f: rp.verify(json.load(open(os.path.join(rdir, f), encoding="utf-8"))) for f in files}
    check(f"committed replays verify on PacmanEnv ({len(files)} files)", not any(bad.values()), str({k: v for k, v in bad.items() if v}))

    tmp = tempfile.mkdtemp(prefix="sf_replay_")
    try:
        path = os.path.join(tmp, "scripted.json")
        json.dump(r, open(path, "w"))
        check("replay file round-trips through JSON", rp.verify(json.load(open(path))) == [])
        _node_verify(path)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    def after_training(ctx):
        run_dir = ctx["tiny_features_v2_run"]
        replay = rp.record(run_dir, None, "sto_fixed", "index:0", telemetry=True)
        n = len(replay["actions"])
        tel = replay["telemetry"]
        check("policy episode recorded with telemetry",
              tel is not None and len(tel["value"]) == n and len(tel["action_probs"]) == n
              and all(abs(sum(p) - 1) < 1e-2 for p in tel["action_probs"]))
        check("recorded policy episode verifies", rp.verify(replay) == [])
        d = tempfile.mkdtemp(prefix="sf_replay_")
        try:
            path = os.path.join(d, "policy.json")
            json.dump(replay, open(path, "w"))
            _node_verify(path)
        finally:
            shutil.rmtree(d, ignore_errors=True)

    ctx.setdefault("after_training", []).append(after_training)
