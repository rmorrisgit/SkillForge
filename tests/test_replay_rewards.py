"""Tests for live replay reward telemetry, reconstruction, API caching, and viewer integration."""
import json
import os
import subprocess
import unittest

from skillforge import replay as replay_mod
from skillforge.config import load_config

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEB_DIR = os.path.join(ROOT, "pacman_gym", "web")
REPLAY_DIR = os.path.join(WEB_DIR, "replays")


class ReplayRewardsPythonTests(unittest.TestCase):
    def _sample_actions(self):
        return [1, 1, 1, 2, 2, 3, 3, 4, 4, 1, 1, 2, 2, 1, 1, 0, 1, 2, 3, 4]

    def test_reconstruct_rewards_score_objective_reconciles(self):
        cfg = load_config(None, ["reward.objective=score"])
        weights = cfg["reward"]["weights"]
        actions = self._sample_actions()
        rew = replay_mod.reconstruct_rewards(
            0, actions, weights, gamma=0.99, frame_skip=4, collision_mode="legacy", objective="score"
        )
        self.assertEqual(rew["objective"], "score")
        self.assertEqual(rew["scale"], "raw")
        self.assertEqual(rew["components"], ["score"])
        self.assertEqual(len(rew["step_total"]), len(actions))
        self.assertEqual(len(rew["step_components"]["score"]), len(actions))
        for i in range(len(actions)):
            comp_sum = sum(rew["step_components"][c][i] for c in rew["components"])
            self.assertAlmostEqual(comp_sum, rew["step_total"][i], places=5)

    def test_reconstruct_rewards_shaped_profile_combined_reconciles(self):
        cfg = load_config(None, ["reward.objective=profile_combined"])
        weights = cfg["reward"]["weights"]
        actions = self._sample_actions()
        rew = replay_mod.reconstruct_rewards(
            2, actions, weights, gamma=0.99, frame_skip=4, collision_mode="strict", objective="profile_combined"
        )
        self.assertEqual(rew["objective"], "profile_combined")
        self.assertEqual(rew["scale"], "raw")
        self.assertGreater(len(rew["components"]), 5)
        self.assertIn("pellet_progress", rew["components"])
        self.assertIn("danger_margin", rew["components"])
        self.assertEqual(len(rew["step_total"]), len(actions))
        for i in range(len(actions)):
            comp_sum = sum(rew["step_components"][c][i] for c in rew["components"])
            self.assertAlmostEqual(comp_sum, rew["step_total"][i], places=5)
        ep_total = sum(rew["step_total"])
        comp_totals = sum(sum(rew["step_components"][c]) for c in rew["components"])
        self.assertAlmostEqual(comp_totals, ep_total, places=4)

    def test_verify_accepts_rewards_telemetry_and_catches_bad_length(self):
        actions = self._sample_actions()
        cfg = load_config(None, ["reward.objective=speedrun"])
        rew = replay_mod.reconstruct_rewards(0, actions, cfg["reward"]["weights"], objective="speedrun")
        rep = replay_mod.build(
            0, actions, {"run": "test", "objective": "speedrun"},
            telemetry={"rewards": rew}, frame_skip=4,
        )
        self.assertEqual(replay_mod.hard_problems(replay_mod.verify(rep)), [])

        bad = json.loads(json.dumps(rep))
        bad["telemetry"]["rewards"]["step_total"].pop()
        probs = replay_mod.verify(bad)
        self.assertTrue(any("step_total" in p for p in probs), probs)

    def test_missing_weights_reported_honestly_never_fabricated(self):
        actions = self._sample_actions()
        rep = replay_mod.build(0, actions, {"run": "legacy_no_weights", "objective": "score"}, telemetry={})
        res = replay_mod.reconstruct_rewards_from_replay(rep)
        self.assertFalse(res["available"])
        self.assertEqual(res.get("objective"), "score")
        self.assertIn("reward weights", res["reason"])

    def test_lab_server_replay_rewards_endpoint_on_historical_replay(self):
        from lab import server as lab_server

        candidates = [
            f for f in os.listdir(REPLAY_DIR)
            if f.endswith(".json") and not f.startswith("index")
        ] if os.path.isdir(REPLAY_DIR) else []
        target = None
        for f in sorted(candidates):
            with open(os.path.join(REPLAY_DIR, f), encoding="utf-8") as fh:
                d = json.load(fh)
            if ((d.get("source") or {}).get("training") or {}).get("reward_weights"):
                target = f
                break
        if target is None:
            self.skipTest("no historical replay with reward_weights in pacman_gym/web/replays")
        r1 = lab_server.replay_rewards(file_name=target)
        self.assertTrue(r1["available"])
        self.assertIn(r1["source"], ("recorded", "reconstructed"))
        rew = r1["rewards"]
        self.assertGreater(len(rew["components"]), 0)
        self.assertGreater(len(rew["step_total"]), 0)
        # second call hits cache and returns identical object
        r2 = lab_server.replay_rewards(file_name=target)
        self.assertIs(r1, r2)


class ReplayRewardsFrontendTests(unittest.TestCase):
    def test_viewer_has_activity_rewards_tab_and_models_has_reward_design_section(self):
        with open(os.path.join(WEB_DIR, "viewer.mjs"), encoding="utf-8") as f:
            vsrc = f.read()
        self.assertNotIn('id="rewards-card"', vsrc)
        i_moves = vsrc.index('id="act-mode-moves"')
        i_moments = vsrc.index('id="act-mode-moments"')
        i_skills = vsrc.index('id="act-mode-skills"')
        i_rewards = vsrc.index('id="act-mode-rewards"')
        i_rew_head = vsrc.index('id="act-rew-head"')
        i_feed = vsrc.index('id="act-feed"')
        self.assertLess(i_moves, i_moments)
        self.assertLess(i_moments, i_skills)
        self.assertLess(i_skills, i_rewards)
        self.assertLess(i_rewards, i_rew_head)
        self.assertLess(i_rew_head, i_feed)

        with open(os.path.join(WEB_DIR, "models.mjs"), encoding="utf-8") as f:
            msrc = f.read()
        i_cap = msrc.index("capSection,")
        i_rew = msrc.index("rewardSection,")
        i_rep = msrc.index("replaySection,")
        self.assertLess(i_cap, i_rew)
        self.assertLess(i_rew, i_rep)
        self.assertIn("Reward Design", msrc)
        self.assertIn("distinct from realized episode rewards", msrc)
        self.assertNotIn("Reward implementation", msrc)
        self.assertNotIn("/api/library/reward-source", msrc)

    def test_current_reward_source_endpoint_and_training_page_modal(self):
        import hashlib
        import threading
        import urllib.request
        from http.server import ThreadingHTTPServer
        from lab import server as lab_server

        disk_path = os.path.join(ROOT, "skillforge", "rewards.py")
        with open(disk_path, "rb") as f:
            disk_raw = f.read()

        httpd = ThreadingHTTPServer(("127.0.0.1", 0), lab_server.Handler)
        port = httpd.server_address[1]
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/reward-source", timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(data["available"])
            self.assertEqual(data["path"], "skillforge/rewards.py")
            self.assertEqual(data["source"], disk_raw.decode("utf-8"))
            self.assertEqual(data["sha256"], hashlib.sha256(disk_raw).hexdigest())
            self.assertEqual(data["lines"], len(data["source"].replace("\r\n", "\n").split("\n")))

            with urllib.request.urlopen(f"http://127.0.0.1:{port}/experiments.html", timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                exp_html = resp.read().decode("utf-8")
            self.assertIn('id="view-reward-impl"', exp_html)
            self.assertIn("View reward implementation", exp_html)
            self.assertIn('<script src="skillview.js"></script>', exp_html)
        finally:
            httpd.shutdown()
            httpd.server_close()

        for rel in ("skillview.js", "lab.js"):
            p = os.path.join(ROOT, "lab", "static", rel)
            chk = subprocess.run(["node", "--check", p], capture_output=True, text=True)
            self.assertEqual(chk.returncode, 0, f"node --check failed for {rel}: {chk.stderr}")

    def test_library_reward_source_endpoint(self):
        import threading
        import urllib.parse
        import urllib.request
        from http.server import ThreadingHTTPServer
        from lab import server as lab_server

        lib = lab_server.library()
        entries = lib.entries()
        score_model = next((e for e in entries if e.get("objective") == "score" and (e.get("provenance") or {}).get("git_commit")), None)
        shaped_model = next((e for e in entries if e.get("objective") == "profile_combined" and (e.get("provenance") or {}).get("git_commit")), None)
        if score_model is None and shaped_model is None:
            self.skipTest("no library model with recorded git_commit")

        httpd = ThreadingHTTPServer(("127.0.0.1", 0), lab_server.Handler)
        port = httpd.server_address[1]
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        try:
            for model in (m for m in (score_model, shaped_model) if m is not None):
                url = f"http://127.0.0.1:{port}/api/library/reward-source?id={urllib.parse.quote(model['id'], safe='')}"
                with urllib.request.urlopen(url, timeout=5) as resp:
                    self.assertEqual(resp.status, 200)
                    data = json.loads(resp.read().decode("utf-8"))
                self.assertIn("available", data)
                commit = model["provenance"]["git_commit"]
                in_history = subprocess.run(["git", "cat-file", "-e", f"{commit}:skillforge/rewards.py"], cwd=ROOT,
                                            capture_output=True).returncode == 0
                if in_history:          # the historical source exists here, so the endpoint must return it (no silent failure)
                    self.assertTrue(data["available"], data.get("reason"))
                    self.assertIn("CORE_TERMS", data["source"])
                    dirty = (model.get("provenance") or {}).get("git_dirty")
                    expected = "exact" if dirty is False else "uncommitted" if dirty is True else "unknown_tree"
                    self.assertEqual(data["exactness"], expected)
                    self.assertEqual(data["exact"], expected == "exact")
                    self.assertTrue(data["note"])
                else:
                    self.assertFalse(data["available"])
                    self.assertTrue(data.get("reason"))
                # git hashes and technical provenance stay on the server
                for key in ("commit", "source_sha256", "path", "dirty", "hash_verified"):
                    self.assertNotIn(key, data)
                self.assertNotIn(commit[:7], json.dumps({k: v for k, v in data.items() if k != "source"}))

                # Also verify nested /api/library/<id>/reward-source route
                url2 = f"http://127.0.0.1:{port}/api/library/{urllib.parse.quote(model['id'], safe='')}/reward-source"
                with urllib.request.urlopen(url2, timeout=5) as resp:
                    self.assertEqual(resp.status, 200)
                    data2 = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data2["available"], data["available"])
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_js_syntax_and_playback_seeking_reconciliation(self):
        for rel in ("rewards_card.mjs", "viewer.mjs", "models.mjs"):
            p = os.path.join(WEB_DIR, rel)
            chk = subprocess.run(["node", "--check", p], capture_output=True, text=True)
            self.assertEqual(chk.returncode, 0, f"node --check failed for {rel}: {chk.stderr}")

        # Build a core-only replay in Python, get ground-truth Python rewards, and verify JS WASM reconstruction,
        # forward stepping, backward seeking, restart, and objective switching in Node.
        actions = [1, 1, 1, 2, 2, 3, 3, 4, 4, 1, 1, 2, 2, 1, 1, 0, 1, 2, 3, 4]
        cfg_speed = load_config(None, ["reward.objective=speedrun"])
        py_speed = replay_mod.reconstruct_rewards(0, actions, cfg_speed["reward"]["weights"], objective="speedrun")
        cfg_shaped = load_config(None, ["reward.objective=profile_combined"])
        py_shaped = replay_mod.reconstruct_rewards(0, actions, cfg_shaped["reward"]["weights"], objective="profile_combined")

        rep_speed = replay_mod.build(
            0, actions,
            {"run": "test_speed", "objective": "speedrun", "training": {"objective": "speedrun", "reward_weights": cfg_speed["reward"]["weights"]}},
            frame_skip=4,
        )
        payload = json.dumps({"rep_speed": rep_speed, "py_speed": py_speed, "py_shaped": py_shaped})
        node_script = r"""
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";

const webDir = process.env.WEB_DIR;
const { loadPacman } = await import(pathToFileURL(`${webDir}/pacman_wasm.js`).href);
const {
    reconstructCoreRewards, buildRewardTimeline, rewardStateAt,
    buildRewardEvents, rewardEventSummary, formatRewardValue, valueTone
} = await import(pathToFileURL(`${webDir}/rewards_card.mjs`).href);

const { rep_speed, py_speed, py_shaped } = JSON.parse(process.env.PAYLOAD);
const wasm = readFileSync(`${webDir}/pacman_core.wasm`);
const eng = await loadPacman(wasm);

// 1. Core-only WASM reconstruction matches Python RewardObjective step-for-step
const jsSpeed = reconstructCoreRewards(eng, rep_speed);
assert.ok(jsSpeed, "reconstructCoreRewards returned null");
assert.deepEqual(jsSpeed.components, py_speed.components);
assert.equal(jsSpeed.step_total.length, py_speed.step_total.length);
for (let i = 0; i < py_speed.step_total.length; i++) {
    assert.ok(Math.abs(jsSpeed.step_total[i] - py_speed.step_total[i]) < 1e-5, `step ${i} mismatch`);
    for (const c of py_speed.components) {
        assert.ok(Math.abs(jsSpeed.step_components[c][i] - py_speed.step_components[c][i]) < 1e-5, `comp ${c} step ${i} mismatch`);
    }
}

// 2. Forward stepping, backward seeking, and restart reconciliation on shaped rewards
const tlShaped = buildRewardTimeline(py_shaped, "recorded");
const at0 = rewardStateAt(tlShaped, 0);
assert.equal(at0.step, 0);
assert.equal(at0.total, 0);

const forwardStates = [];
for (let k = 0; k <= tlShaped.n; k++) {
    const st = rewardStateAt(tlShaped, k);
    const sumStep = st.rows.reduce((a, r) => a + r.step, 0);
    const sumTot = st.rows.reduce((a, r) => a + r.total, 0);
    assert.ok(Math.abs(sumStep - st.step) < 1e-5, `step reconciliation at k=${k}`);
    assert.ok(Math.abs(sumTot - st.total) < 1e-4, `total reconciliation at k=${k}`);
    forwardStates.push(st);
}

// Seek backward and restart -> exact match with forward pass
for (const k of [15, 7, 1, 0, 20, 5, 0]) {
    const st = rewardStateAt(tlShaped, k);
    assert.equal(st.step, forwardStates[k].step);
    assert.equal(st.total, forwardStates[k].total);
    assert.deepEqual(st.rows, forwardStates[k].rows);
}

// 3. Switching between objectives
const tlSpeed = buildRewardTimeline(jsSpeed, "reconstructed");
assert.notDeepEqual(tlSpeed.components, tlShaped.components);

// 4. Grouped reward events omit zeros, group repetitive steps, preserve chronological order, and clamp to k
const speedEvents = buildRewardEvents(tlSpeed);
assert.ok(speedEvents.length > 0, "expected grouped reward events");
for (let i = 0; i < speedEvents.length; i++) {
    assert.notEqual(speedEvents[i].total, 0, "zero-value event should be omitted");
    if (i > 0) assert.ok(speedEvents[i].k >= speedEvents[i - 1].k, "events must be chronologically sorted");
}
const stepRuns = speedEvents.filter((e) => e.component === "step");
assert.equal(stepRuns.length, 1, "consecutive step penalties should group into 1 streak");
assert.equal(stepRuns[0].startStep, 1);
assert.equal(stepRuns[0].endStep, tlSpeed.n);
assert.equal(stepRuns[0].count, tlSpeed.n);
const mid = rewardEventSummary(tlSpeed, stepRuns[0], 5);
assert.equal(mid.count, 5);
assert.equal(mid.endStep, 5);
assert.ok(Math.abs(mid.total - tlSpeed.cumComp.step[5]) < 1e-6);

// Sum of all grouped event totals equals final cumulative episode reward
const shapedEvents = buildRewardEvents(tlShaped);
const sumGrouped = shapedEvents.reduce((acc, e) => acc + e.total, 0);
assert.ok(Math.abs(sumGrouped - tlShaped.cumTotal[tlShaped.n]) < 1e-4, "grouped events must reconcile with episode total");

assert.equal(valueTone(5), "pos");
assert.equal(valueTone(-0.5), "neg");
assert.equal(valueTone(0), "zero");
assert.equal(formatRewardValue(0), "0.00");
assert.equal(formatRewardValue(10), "+10.00");
assert.equal(formatRewardValue(-0.5), "-0.50");
console.log("JS_OK");
"""
        env = dict(os.environ, WEB_DIR=WEB_DIR, PAYLOAD=payload)
        res = subprocess.run(["node", "--input-type=module", "-e", node_script], capture_output=True, text=True, env=env)
        self.assertEqual(res.returncode, 0, f"Node test failed:\nSTDOUT: {res.stdout}\nSTDERR: {res.stderr}")
        self.assertIn("JS_OK", res.stdout)


class _Lib:
    """A Library stand-in: find() returns one entry with the given provenance (no folder, so no meta.json is read)."""
    def __init__(self, provenance):
        self.provenance = provenance

    def find(self, model_id):
        return {"id": model_id, "provenance": dict(self.provenance), "folder": None}


def _head():
    r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


class RewardSourceExactnessTests(unittest.TestCase):
    """/api/library/reward-source: the historical source is returned when the recorded revision is in history, labelled exact only
    for a clean working tree, and without any revision, hash, path or working-tree flag in the response."""

    def setUp(self):
        from lab import server as S
        self.S = S
        self.head = _head()
        if not self.head:
            self.skipTest("git history unavailable")
        S._REWARD_SOURCE_CACHE.clear()
        self.addCleanup(S._REWARD_SOURCE_CACHE.clear)

    def get(self, **prov):
        return self.S.library_reward_source(_Lib({"git_commit": self.head, **prov}), "local:x")

    def test_clean_dirty_and_unrecorded_working_trees(self):
        for prov, exactness, exact in (({"git_dirty": False}, "exact", True), ({"git_dirty": True}, "uncommitted", False), ({}, "unknown_tree", False)):
            d = self.get(**prov)
            self.assertTrue(d["available"], d)
            self.assertIn("CORE_TERMS", d["source"])
            self.assertEqual((d["exactness"], d["exact"]), (exactness, exact), prov)
            self.assertEqual(d["note"], self.S.REWARD_SOURCE_NOTES[exactness])
            if not exact:
                self.assertIn("may differ", d["note"])
            self.assertFalse({"commit", "source_sha256", "path", "dirty", "hash_verified"} & set(d))
            self.assertNotIn(self.head[:7], json.dumps({k: v for k, v in d.items() if k != "source"}))

    def test_the_source_is_the_committed_bytes_decoded_as_utf8(self):
        raw = subprocess.run(["git", "show", f"{self.head}:skillforge/rewards.py"], cwd=ROOT, capture_output=True).stdout
        self.assertEqual(self.get(git_dirty=False)["source"], raw.decode("utf-8"))

    def test_unknown_revision_is_unavailable_without_leaking_it(self):
        d = self.S.library_reward_source(_Lib({"git_commit": "0" * 40, "git_dirty": False}), "local:x")
        self.assertFalse(d["available"])
        self.assertNotIn("0000000", d["reason"])
        self.assertFalse(self.S.library_reward_source(_Lib({}), "local:x")["available"])

    def test_a_failed_read_is_not_cached(self):
        from unittest import mock
        real = subprocess.run
        with mock.patch.object(self.S.subprocess, "run", side_effect=subprocess.TimeoutExpired("git", 30)):
            d = self.get(git_dirty=False)
        self.assertFalse(d["available"])
        self.assertIn("timed out", d["reason"])
        self.assertNotIn(self.head, self.S._REWARD_SOURCE_CACHE)
        self.assertIs(self.S.subprocess.run, real)
        self.assertTrue(self.get(git_dirty=False)["available"])        # retried, and now cached
        self.assertIn(self.head, self.S._REWARD_SOURCE_CACHE)


class RewardVersionCheckTests(unittest.TestCase):
    """Reconstructed rewards are reported as exact only when the recorded reward-terms version matches this code's."""

    def replay(self, objective, terms_version=None):
        cfg = load_config(None, [f"reward.objective={objective}"])
        exp = {"reward": {"configuration": {"terms_version": terms_version}}} if terms_version else {}
        rep = replay_mod.build(0, [1, 1, 2, 3, 4, 1, 2],
                               {"run": "t", "objective": objective, "training": {"objective": objective, "reward_weights": cfg["reward"]["weights"]}},
                               frame_skip=4)
        rep["telemetry"].pop("rewards")  # historical recordings predate embedded reward telemetry
        if exp:
            rep["experiment"] = exp
        return rep

    def test_matching_recorded_version_is_exact(self):
        r = replay_mod.reconstruct_rewards_from_replay(self.replay("profile_combined", "reward-terms-v3"))
        self.assertTrue(r["available"] and r["exact"], r)

    def test_a_different_recorded_version_is_never_reported(self):
        r = replay_mod.reconstruct_rewards_from_replay(self.replay("profile_combined", "reward-terms-v2"))
        self.assertFalse(r["available"])
        self.assertIn("reward-terms-v2", r["reason"])
        self.assertNotIn("rewards", r)

    def test_unrecorded_shaped_version_is_labelled_not_exact(self):
        r = replay_mod.reconstruct_rewards_from_replay(self.replay("profile_combined"))
        self.assertTrue(r["available"])
        self.assertFalse(r["exact"])
        self.assertIn("may differ", r["note"])

    def test_core_terms_need_no_recorded_version(self):
        r = replay_mod.reconstruct_rewards_from_replay(self.replay("score"))
        self.assertTrue(r["available"] and r["exact"], r)

    def test_browser_store_gives_the_reason_that_applies(self):
        cfg = load_config(None, ["reward.objective=score"])
        score = replay_mod.build(0, [1, 2, 3], {"run": "t", "objective": "score", "training": {"objective": "score", "reward_weights": cfg["reward"]["weights"]}}, frame_skip=4)
        score["telemetry"].pop("rewards")
        shaped = self.replay("profile_combined")
        shaped_reward = replay_mod.reconstruct_rewards_from_replay(shaped)["rewards"]
        script = r"""
import assert from "node:assert/strict";
import { pathToFileURL } from "node:url";
const { createRewardStore, recordedTermsVersion } = await import(pathToFileURL(`${process.env.WEB_DIR}/rewards_card.mjs`).href);
const { score, shaped, shaped_reward } = JSON.parse(process.env.PAYLOAD);
const run = async (opts, replay, ctx) => { const s = createRewardStore(opts); await s.load(replay, ctx); return s.getState(); };
// a score replay without the game engine: not "shaped reward terms"
let st = await run({ hasLab: false }, score, { engine: null });
assert.equal(st.status, "unavailable"); assert.match(st.reason, /game engine did not load/); assert.doesNotMatch(st.reason, /shaped/);
// a shaped replay on the Lab whose server request fails: says so, and is retried (not cached)
globalThis.fetch = async () => { throw new Error("offline"); };
const store = createRewardStore({ hasLab: true });
await store.load(shaped, { engine: null, file: "x.json" });
assert.match(store.getState().reason, /server could not reconstruct/);
let calls = 0;
globalThis.fetch = async () => { calls++; return { ok: true, json: async () => ({ available: true, source: "reconstructed", exact: false, note: "not verified",
    rewards: shaped_reward }) }; };
await store.load(shaped, { engine: null, file: "x.json" });
assert.equal(calls, 1); assert.equal(store.getState().status, "ready"); assert.equal(store.getState().exact, false);
// a shaped replay opened without a server-readable file on the Lab
st = await run({ hasLab: true }, shaped, { engine: null });
assert.match(st.reason, /not opened from a file/);
// shaped, standalone: the existing message
st = await run({ hasLab: false }, shaped, { engine: null });
assert.match(st.reason, /shaped reward terms/);
assert.equal(recordedTermsVersion({ experiment: { reward: { configuration: { terms_version: "reward-terms-v3" } } } }), "reward-terms-v3");
assert.equal(recordedTermsVersion({}), null);
console.log("JS_OK");
"""
        env = dict(os.environ, WEB_DIR=WEB_DIR, PAYLOAD=json.dumps({"score": score, "shaped": shaped, "shaped_reward": shaped_reward}))
        res = subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True, text=True, env=env)
        self.assertEqual(res.returncode, 0, f"STDOUT: {res.stdout}\nSTDERR: {res.stderr}")
        self.assertIn("JS_OK", res.stdout)


if __name__ == "__main__":
    unittest.main()
