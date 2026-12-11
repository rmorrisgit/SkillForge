"""Lab workspace management (lab/workspace.py, /api/workspace/*, /api/clear, python -m lab.workspace; hiding and focus; cross-library combination)
on temporary folders only. (tests/test_workspace.py is the separate developer-workspace suite.) Protection of
registered versions, provenance, referenced, pinned and active runs; previews with plan ids; archive and restore round trips; permanent deletion
behind a plan id and a typed phrase; filters; fresh libraries; queue clearing; the page wiring. Nothing outside the temporary folders is written."""
import contextlib
import hashlib
import io
import json
import os
import shutil
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from unittest import mock

from lab import server as S
from lab import skills as skills_mod
from lab import workspace as W
from skillforge.skills import fixtures
from skillforge.skills.library import Library
from skillforge.skills.runtime import source_hash

OBJ = {"situation": "any", "metric": "pellet_distance_gain"}
OLD = time.time() - 20 * 86400
SRC = {k: f"def act(state):\n    return {i}\n" for i, k in enumerate(["a", "b", "c", "d", "e", "f", "g", "h", "i"])}


def rep(src):
    return {"accepted": True, "status": "accepted", "failed_requirements": [], "source_sha256": source_hash(src), "protocol": {"mode": "global", "protocol_hash": "h"}}


def tree(path):
    """{relative file: sha256} of a directory."""
    out = {}
    for d, _, names in os.walk(path):
        for n in names:
            p = os.path.join(d, n)
            with open(p, "rb") as f:
                out[os.path.relpath(p, path)] = hashlib.sha256(f.read()).hexdigest()
    return out


def age(path, t=OLD):
    for d, _, names in os.walk(path):
        for n in names:
            os.utime(os.path.join(d, n), (t, t))


class Fixture:
    """A temporary repository: docs/, configs/, replays/ and runs/ with one library and several discovery runs."""

    def build(self, tmp):
        self.root = os.path.join(tmp, "repo")
        self.runs = os.path.join(self.root, "runs")
        self.replays = os.path.join(self.root, "replays")
        for d in ("docs", "configs", "knowledge", "replays"):
            os.makedirs(os.path.join(self.root, d))
        self.lib_dir = os.path.join(self.runs, "mylib")
        self.ids = {}
        self.run("A", {"0_v1": ("accepted", fixtures.ALWAYS_UP), "0_v2": ("rejected", SRC["a"])})        # provenance of the registered version
        self.lib = Library(self.lib_dir)
        self.rec = self.lib.register(fixtures.ALWAYS_UP, "up", "d", OBJ, "a", rep(fixtures.ALWAYS_UP),
                                     {"provider": "ollama", "run_id": self.ids["A"], "discovery_run_dir": self.dirs["A"]}, "llm")
        self.run("B", {"0_v1": ("rejected", SRC["b"]), "0_v2": ("duplicate", SRC["c"]), "0_v3": ("malformed_response", SRC["d"])})
        self.run("C", {"0_v1": ("rejected", SRC["e"])})                         # cited by the documentation
        self.run("D", {"0_v1": ("rejected", SRC["f"])})                         # its candidate's source is in a trained model's metadata
        self.run("E", {"0_v1": ("rejected", SRC["g"])}, finished=False, fresh=True)   # still being written
        self.run("F", {"0_v1": ("rejected", SRC["h"])})                         # named by a Lab job
        self.run("G", {"0_v1": ("rejected", SRC["i"])}, mention="H")            # G and H only cite each other
        self.run("H", {"0_v1": ("rejected", SRC["a"] + "#h\n")}, mention="G")
        with open(os.path.join(self.root, "docs", "notes.md"), "w") as f:
            f.write(f"The discovery rate of run {self.ids['C']} was 0/4.\n")
        ppo = os.path.join(self.runs, "ppo_hybrid")
        os.makedirs(ppo)
        with open(os.path.join(ppo, "config.json"), "w") as f:
            json.dump({"train": {}, "reward": {}}, f)
        with open(os.path.join(ppo, "meta.json"), "w") as f:
            json.dump({"hybrid": {"skills": [{"sha256": source_hash(SRC["f"])}]}}, f)
        self.jobs = [{"kind": "library_refine", "name": "refine_x", "status": "queued", "command": f"python -m x --candidate runs/{self.rel['F']}/candidates/0_v1",
                      "args": [], "info": {}}]
        return self

    def run(self, key, cands, finished=True, fresh=False, mention=None):
        if not hasattr(self, "dirs"):
            self.dirs, self.rel = {}, {}
        rid = time.strftime("%Y%m%d-%H%M%S", time.localtime(OLD)) + "-" + hashlib.sha256(key.encode()).hexdigest()[:6]
        d = os.path.join(self.lib_dir, "discovery", rid)
        os.makedirs(os.path.join(d, "candidates"))
        with open(os.path.join(d, "run.json"), "w") as f:
            json.dump({"run_id": rid, "origin": "llm", "config": {"discovery": {"capability_kind": "reactive"}}, "library": self.lib_dir}, f)
        with open(os.path.join(d, "events.jsonl"), "w") as f:
            f.write(json.dumps({"kind": "objective", "t": 0}) + "\n")
        if finished:
            with open(os.path.join(d, "result.json"), "w") as f:
                json.dump({"status": "rejected_budget_exhausted", "run_id": rid, "note": f"see {self.ids[mention]}" if mention and mention in self.ids else ""}, f)
        for n, (outcome, src) in cands.items():
            c = os.path.join(d, "candidates", n)
            os.makedirs(c)
            with open(os.path.join(c, "skill.py"), "w") as f:
                f.write(src)
            with open(os.path.join(c, "candidate.json"), "w") as f:
                json.dump({"candidate_id": n, "outcome": outcome, "sha256": source_hash(src), "objective_index": 0}, f)
            if outcome == "accepted":
                with open(os.path.join(c, "evaluation.json"), "w") as f:
                    json.dump({"accepted": True}, f)
        if not fresh:
            age(d)
        self.ids[key], self.dirs[key] = rid, d
        self.rel[key] = os.path.relpath(d, self.runs).replace(os.sep, "/")
        if key == "H":                                           # G was written first: it names H now
            with open(os.path.join(self.dirs["G"], "result.json"), "w") as f:
                json.dump({"status": "rejected_budget_exhausted", "run_id": self.ids["G"], "note": f"see {rid}"}, f)
            age(self.dirs["G"])

    def ws(self, jobs=None, **kw):
        return W.Workspace(self.runs, jobs=self.jobs if jobs is None else jobs, root=self.root, replay_dirs=[self.replays], **kw)


class Core(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.f = Fixture().build(self.tmp)

    def run_row(self, ws, key):
        return ws.inventory()["runs"][f"run:{self.f.rel[key]}"]

    def test_protection_reasons(self):
        ws = self.f.ws()
        codes = lambda key: {r["code"] for r in self.run_row(ws, key)["reasons"]}
        self.assertIn("provenance", codes("A"))
        self.assertEqual(codes("B"), set())
        self.assertEqual(codes("C"), {"referenced"})
        self.assertEqual(self.run_row(ws, "C")["reasons"][0]["source"], "docs/notes.md")
        self.assertEqual(codes("D"), {"pinned"})
        self.assertEqual(codes("E"), {"active"})
        self.assertEqual(codes("F"), {"active"})
        self.assertEqual(codes("G"), {"referenced"})
        inv = ws.inventory()["entries"]
        lib = next(e for e in inv.values() if e["kind"] == "library")
        self.assertEqual(lib["reasons"][0]["code"], "registered")
        self.assertEqual({r["code"] for r in inv[f"cand:{self.f.rel['A']}:0_v2"]["reasons"]}, {"inherited"})
        self.assertEqual({r["code"] for r in inv[f"cand:{self.f.rel['D']}:0_v1"]["reasons"]}, {"pinned", "inherited"})
        self.assertFalse(inv[f"cand:{self.f.rel['B']}:0_v1"]["protected"])
        listing = ws.listing()
        self.assertEqual(listing["totals"]["runs"], 8)
        self.assertGreater(listing["totals"]["discovery_bytes"], 0)

    def test_preview_skips_protected_and_lists_files(self):
        ws = self.f.ws()
        ids = [f"run:{self.f.rel[k]}" for k in "ABCDEF"] + [next(e for e in ws.inventory()["entries"] if e.startswith("lib:"))]
        p = ws.preview("archive", {"ids": ids})
        self.assertEqual([t["id"] for t in p["targets"]], [f"run:{self.f.rel['B']}"])
        self.assertEqual(len(p["skipped"]), 6)
        self.assertEqual(p["counts"]["entries"], 3)
        self.assertEqual(p["counts"]["by_status"], {"rejected": 1, "duplicate": 1, "invalid": 1})
        self.assertTrue(any(f["path"].endswith("candidates/0_v2/skill.py") for f in p["files"]))
        self.assertEqual(p["counts"]["files"], len(p["files"]))
        self.assertEqual(p["counts"]["bytes"], sum(f["bytes"] for f in p["files"]))
        self.assertIsNone(p["confirm_phrase"])
        self.assertEqual(ws.preview("archive", {"ids": [f"run:{self.f.rel['A']}"]})["plan_id"], None)
        with self.assertRaises(W.WorkspaceError):
            ws.preview("purge", {})

    def test_mutual_references_inside_the_selection_do_not_count(self):
        ws = self.f.ws()
        alone = ws.preview("archive", {"ids": [f"run:{self.f.rel['G']}"]})
        self.assertEqual(alone["counts"]["targets"], 0)
        both = ws.preview("archive", {"ids": [f"run:{self.f.rel['G']}", f"run:{self.f.rel['H']}"]})
        self.assertEqual(both["counts"]["targets"], 2)

    def test_archive_and_restore_round_trip(self):
        before = tree(self.f.dirs["B"])
        ws = self.f.ws()
        sel = {"ids": [f"run:{self.f.rel['B']}"]}
        p = ws.preview("archive", sel)
        with self.assertRaises(W.WorkspaceError) as cm:
            ws.archive(sel, "0" * 24)
        self.assertEqual(cm.exception.status, 409)
        with self.assertRaises(W.WorkspaceError):
            ws.archive(sel, None)
        r = self.f.ws().archive(sel, p["plan_id"], note="old run")
        self.assertFalse(os.path.exists(self.f.dirs["B"]))
        adir = os.path.join(self.f.runs, "_archive", "workspace", r["archive_id"])
        self.assertEqual(tree(os.path.join(adir, "files", *self.f.rel["B"].split("/"))), before)
        rec = json.load(open(os.path.join(adir, "archive.json")))
        self.assertEqual((rec["status"], rec["note"], rec["items"][0]["status"], len(rec["items"][0]["entries"])), ("archived", "old run", "archived", 3))
        cat = skills_mod.Catalogue(self.f.runs)
        self.assertNotIn(self.f.dirs["B"], cat.scan()["runs"])
        self.assertFalse(any(e.get("run_id") == self.f.ids["B"] for e in cat.entries()))
        arch = self.f.ws().archives()
        self.assertEqual((arch["archived_items"], arch["archives"][0]["items"][0]["original"]), (1, self.f.rel["B"]))
        rp = self.f.ws().preview("restore", {"ids": [f"arch:{r['archive_id']}"]})
        self.assertEqual(rp["counts"]["targets"], 1)
        self.f.ws().restore({"ids": [f"arch:{r['archive_id']}"]}, rp["plan_id"])
        self.assertEqual(tree(self.f.dirs["B"]), before)
        rec = json.load(open(os.path.join(adir, "archive.json")))
        self.assertEqual((rec["status"], rec["items"][0]["status"]), ("closed", "restored"))
        self.assertIn(self.f.dirs["B"], skills_mod.Catalogue(self.f.runs).scan()["runs"])

    def test_candidate_archive_restore_and_occupied_destination(self):
        cid = f"cand:{self.f.rel['B']}:0_v2"
        ws = self.f.ws()
        p = ws.preview("archive", {"ids": [cid]})
        r = self.f.ws().archive({"ids": [cid]}, p["plan_id"])
        path = os.path.join(self.f.dirs["B"], "candidates", "0_v2")
        self.assertFalse(os.path.exists(path))
        os.makedirs(path)                                         # something new took the place
        rp = self.f.ws().preview("restore", {"ids": [f"arch:{r['archive_id']}:1"]})
        self.assertEqual((rp["counts"]["targets"], rp["skipped"][0]["reasons"][0]["code"]), (0, "occupied"))
        os.rmdir(path)
        rp = self.f.ws().preview("restore", {"ids": [f"arch:{r['archive_id']}:1"]})
        self.f.ws().restore({"ids": [f"arch:{r['archive_id']}:1"]}, rp["plan_id"])
        self.assertTrue(os.path.isfile(os.path.join(path, "skill.py")))

    def test_permanent_delete_needs_plan_and_phrase(self):
        cid = f"cand:{self.f.rel['B']}:0_v2"
        sel = {"ids": [cid, f"run:{self.f.rel['A']}"]}
        p = self.f.ws().preview("delete", sel)
        self.assertEqual((p["counts"]["targets"], p["confirm_phrase"]), (1, "DELETE 1"))
        with self.assertRaises(W.WorkspaceError):
            self.f.ws().delete(sel, p["plan_id"], "delete")
        with self.assertRaises(W.WorkspaceError):
            self.f.ws().delete(sel, None, "DELETE 1")
        r = self.f.ws().delete(sel, p["plan_id"], "DELETE 1")
        self.assertEqual(r["deleted"], 1)
        self.assertFalse(os.path.exists(os.path.join(self.f.dirs["B"], "candidates", "0_v2")))
        self.assertTrue(os.path.isdir(self.f.dirs["A"]))                        # protected: untouched
        log = [json.loads(x) for x in open(os.path.join(self.f.runs, "_archive", "workspace", "deletions.jsonl"))]
        self.assertEqual((log[0]["items"][0]["id"], log[0]["items"][0]["result"], log[0]["plan_id"]), (cid, "deleted", p["plan_id"]))

    def test_delete_an_archived_item(self):
        sel = {"ids": [f"run:{self.f.rel['B']}"]}
        r = self.f.ws().archive(sel, self.f.ws().preview("archive", sel)["plan_id"])
        dsel = {"ids": [f"arch:{r['archive_id']}"]}
        p = self.f.ws().preview("delete", dsel)
        self.assertEqual(p["counts"]["targets"], 1)
        self.f.ws().delete(dsel, p["plan_id"], p["confirm_phrase"])
        adir = os.path.join(self.f.runs, "_archive", "workspace", r["archive_id"])
        self.assertFalse(os.path.exists(os.path.join(adir, "files", *self.f.rel["B"].split("/"))))
        rec = json.load(open(os.path.join(adir, "archive.json")))
        self.assertEqual((rec["status"], rec["items"][0]["status"]), ("closed", "deleted"))
        self.assertEqual(self.f.ws().preview("restore", dsel)["counts"]["targets"], 0)

    def test_filters(self):
        ws = self.f.ws()
        ids = ws.select({"filter": {"status": ["duplicate"], "older_than_days": 5}})
        self.assertEqual(ids, [f"cand:{self.f.rel['B']}:0_v2"])
        self.assertEqual(ws.select({"filter": {"status": ["duplicate"], "newer_than_days": 5}}), [])
        self.assertEqual(set(ws.select({"filter": {"run": [self.f.ids["B"]]}})), {f"cand:{self.f.rel['B']}:{n}" for n in ("0_v1", "0_v2", "0_v3")})
        runs = ws.select({"filter": {"scope": "runs", "protected": False}})
        self.assertEqual(runs, [f"run:{self.f.rel['B']}"])
        self.assertEqual(ws.select({"filter": {"origin": ["mock"]}}), [])

    def test_fresh_library(self):
        r = self.f.ws().fresh_library("fresh_one")
        root = os.path.join(self.f.runs, "fresh_one")
        self.assertTrue(r["library_id"].startswith("lib-"))
        self.assertEqual((Library(root).skills(), Library(root).library_id()), ([], r["library_id"]))
        self.assertIn(root, skills_mod.Catalogue(self.f.runs).scan()["libraries"])
        for bad in ("fresh_one", "_x", "../x", ""):
            with self.assertRaises(W.WorkspaceError):
                self.f.ws().fresh_library(bad)

    def test_combining_two_capabilities_of_the_same_name_makes_versions(self):
        from lab import capabilities as C
        from skillforge.predictive import reference
        from skillforge.predictive.library import PredictiveLibrary
        for lib, src in (("pa", "margin_escape"), ("pb", "route_planner")):
            PredictiveLibrary(os.path.join(self.f.runs, lib)).register_reference("escape", "d", reference.composed(src), {"source_module": "test"})
        r = C.combine({"selection": [{"library": "pa", "ref": "pred_001@v1"}, {"library": "pb", "ref": "pred_001@v1"}], "target": {"new": "pc"},
                       "freeze": True, "mixed_origins": True}, self.f.runs)
        self.assertEqual([a["to"] for a in r["adopted"]], ["pred_001@v1", "pred_001@v2"])
        self.assertIn("next version of pred_001", r["adopted"][1]["action"])
        self.assertEqual(r["manifest"]["skills"], ["pred_001@v1", "pred_001@v2"])
        rec = PredictiveLibrary(os.path.join(self.f.runs, "pc")).get("pred_001", 2)[0]
        self.assertEqual((rec["lineage"]["derivation"], rec["lineage"]["imported_from"].split("/")[0]),
                         ("imported", PredictiveLibrary(os.path.join(self.f.runs, "pb")).library_id()))

    def test_hiding_protected_history_moves_nothing(self):
        before = {k: tree(self.f.dirs[k]) for k in "AC"}
        ids = [f"run:{self.f.rel['A']}", f"run:{self.f.rel['C']}", f"cand:{self.f.rel['B']}:0_v1"]
        v = self.f.ws().set_view(hide=ids, note="historical")
        self.assertEqual(set(v["hidden"]), set(ids))
        self.assertTrue(all(v["hidden"][i]["protected"] for i in ids[:2]))
        self.assertEqual({k: tree(self.f.dirs[k]) for k in "AC"}, before)
        listing = self.f.ws().listing()
        hidden = {e["id"] for e in listing["entries"] if e["hidden"]}
        self.assertIn(f"cand:{self.f.rel['A']}:0_v2", hidden)                         # a candidate of a hidden run is hidden with it
        self.assertEqual(listing["totals"]["hidden_runs"], 2)
        self.assertIn(self.f.dirs["A"], skills_mod.Catalogue(self.f.runs).scan()["runs"])     # still in the catalogue's sources: only the view hides it
        self.assertEqual(self.f.ws().set_view(unhide=ids)["hidden"], {})

    def test_cli_hide_focus_and_fresh_library(self):
        def cli(*args):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf), mock.patch.object(W, "ROOT", self.f.root):
                code = W.main(["--runs-dir", self.f.runs, "--no-lab", *args])
            return code, buf.getvalue()
        self.assertEqual(cli("hide", "--run", self.f.rel["A"], "--note", "x")[0], 0)
        self.assertIn(f"run:{self.f.rel['A']}", json.loads(cli("--json", "view")[1])["hidden"])
        self.assertEqual(cli("unhide", "--all")[0], 0)
        self.assertEqual(json.loads(cli("--json", "view")[1])["hidden"], {})
        self.assertEqual(cli("fresh-library", "cli_focus", "--focus")[0], 0)
        self.assertEqual(json.loads(cli("--json", "view")[1])["focus"], "cli_focus")
        self.assertEqual(cli("focus", "--clear")[0], 0)
        self.assertIsNone(json.loads(cli("--json", "view")[1])["focus"])
        self.assertEqual(cli("focus", "no_such_lib")[0], 2)

    def test_cli_preview_archive_restore_and_delete(self):
        def cli(*args):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf), mock.patch.object(W, "ROOT", self.f.root):
                code = W.main(["--runs-dir", self.f.runs, "--no-lab", *args])
            return code, buf.getvalue()
        code, text = cli("archive", "--run", self.f.rel["B"])
        self.assertEqual(code, 0)
        self.assertIn("nothing was changed", text)
        self.assertTrue(os.path.isdir(self.f.dirs["B"]))
        code, text = cli("archive", "--run", self.f.rel["B"], "--apply")
        self.assertEqual(code, 0, text)
        self.assertFalse(os.path.exists(self.f.dirs["B"]))
        aid = json.loads(cli("--json", "archives")[1])["archives"][0]["archive_id"]
        self.assertEqual(cli("restore", "--archive", aid, "--apply")[0], 0)
        self.assertTrue(os.path.isdir(self.f.dirs["B"]))
        code, text = cli("delete", "--in-run", self.f.ids["B"], "--status", "duplicate")
        self.assertIn("nothing was deleted", text)
        plan = json.loads(cli("--json", "preview", "delete", "--in-run", self.f.ids["B"], "--status", "duplicate")[1])["plan_id"]
        self.assertEqual(cli("delete", "--in-run", self.f.ids["B"], "--status", "duplicate", "--plan", plan, "--confirm", "DELETE 1")[0], 0)
        self.assertFalse(os.path.exists(os.path.join(self.f.dirs["B"], "candidates", "0_v2")))
        code, text = cli("inventory")
        self.assertIn("discovery runs", text)
        self.assertEqual(cli("fresh-library", "cli_lib")[0], 0)


class Lab(unittest.TestCase):
    """The HTTP API on a real server; the queues are paused so no job runs."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.f = Fixture().build(self.tmp)
        web = os.path.join(self.tmp, "web")
        os.makedirs(os.path.join(web, "replays"))
        for p in (mock.patch.object(S, "RUNS_DIR", self.f.runs), mock.patch.object(S, "WEB_DIR", web)):
            p.start()
            self.addCleanup(p.stop)
        for w in S.WORKERS:
            w.set_paused(True)
            self.addCleanup(w.set_paused, False)
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), S.Handler)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.addCleanup(self.srv.server_close)
        self.addCleanup(self.srv.shutdown)
        self.base = f"http://127.0.0.1:{self.srv.server_address[1]}"

    def call(self, path, body=None):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.base + "/api/" + path, data=data, method="POST" if data is not None else "GET", headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read())

    def error(self, path, body):
        with self.assertRaises(urllib.error.HTTPError) as cm:
            self.call(path, body)
        return cm.exception.code, json.loads(cm.exception.read())["error"]

    def drop(self, worker, job):
        with worker.cond:
            if job in worker.jobs:
                worker.jobs.remove(job)

    def test_archive_restore_delete_over_http(self):
        inv = self.call("workspace/inventory")
        self.assertEqual(inv["totals"]["runs"], 8)
        sel = {"ids": [f"run:{self.f.rel['B']}"]}
        p = self.call("workspace/preview", {"action": "archive", "selection": sel})
        self.assertEqual(p["counts"]["targets"], 1)
        self.assertEqual(self.error("workspace/archive", {"selection": sel})[0], 400)
        r = self.call("workspace/archive", {"selection": sel, "plan_id": p["plan_id"], "note": "x"})
        self.assertFalse(os.path.exists(self.f.dirs["B"]))
        self.assertNotIn(self.f.ids["B"], [x["run_id"] for x in self.call("discovery/runs?limit=all")["runs"]])
        arch = self.call("workspace/archives")
        self.assertEqual(arch["archives"][0]["archive_id"], r["archive_id"])
        rsel = {"ids": [f"arch:{r['archive_id']}"]}
        rp = self.call("workspace/preview", {"action": "restore", "selection": rsel})
        self.call("workspace/restore", {"selection": rsel, "plan_id": rp["plan_id"]})
        self.assertTrue(os.path.isdir(self.f.dirs["B"]))
        dsel = {"ids": [f"cand:{self.f.rel['B']}:0_v3"]}
        dp = self.call("workspace/preview", {"action": "delete", "selection": dsel})
        self.assertEqual(self.error("workspace/delete", {"selection": dsel, "plan_id": dp["plan_id"], "confirm": "yes"})[0], 400)
        self.call("workspace/delete", {"selection": dsel, "plan_id": dp["plan_id"], "confirm": dp["confirm_phrase"]})
        self.assertFalse(os.path.exists(os.path.join(self.f.dirs["B"], "candidates", "0_v3")))
        self.assertEqual(self.error("workspace/fresh-library", {"name": "../x"})[0], 400)
        self.assertTrue(self.call("workspace/fresh-library", {"name": "lab_fresh"})["library_id"].startswith("lib-"))

    def test_lab_jobs_protect_what_they_name(self):
        job = S.Job("library_refine", "refine_x", ["-m", "skillforge.discovery", "library", "refine", "--candidate", f"runs/{self.f.rel['B']}/candidates/0_v1"], "cmd")
        S.DISCOVERY.add(job)
        self.addCleanup(self.drop, S.DISCOVERY, job)
        p = self.call("workspace/preview", {"action": "archive", "selection": {"ids": [f"run:{self.f.rel['B']}"]}})
        self.assertEqual((p["counts"]["targets"], p["skipped"][0]["reasons"][0]["code"]), (0, "active"))

    def test_clear_queues_independently(self):
        jobs = {}
        for name, w in (("train", S.TRAIN), ("discovery", S.DISCOVERY), ("games", S.GAMES)):
            j = S.Job(name, f"{name}_done", [], "cmd")
            j.status = "done"
            w.add(j)
            jobs[name] = j
            self.addCleanup(self.drop, w, j)
        r = self.call("clear", {"queues": ["discovery"]})
        self.assertEqual((r["removed"], r["queues"]), (1, ["discovery"]))
        self.assertIn(jobs["train"], S.TRAIN.jobs)
        self.assertNotIn(jobs["discovery"], S.DISCOVERY.jobs)
        self.assertEqual(self.error("clear", {"queues": ["nope"]})[0], 400)
        self.assertEqual(self.error("clear", {"statuses": ["queued"]})[0], 400)
        self.call("clear", {})                                              # as before: every jobs-API queue, not the Runs page's games
        self.assertNotIn(jobs["train"], S.TRAIN.jobs)
        self.assertIn(jobs["games"], S.GAMES.jobs)
        self.call("clear", {"queues": ["games"], "statuses": ["done"]})
        self.assertNotIn(jobs["games"], S.GAMES.jobs)

    def test_hide_focus_over_http(self):
        rid = f"run:{self.f.rel['A']}"                                     # protected: provenance of the registered version
        before = tree(self.f.dirs["A"])
        v = self.call("workspace/view", {"hide": [rid], "note": "old campaign"})
        self.assertIn(rid, v["hidden"])
        self.assertEqual(tree(self.f.dirs["A"]), before)                    # nothing moved
        cat = self.call("skills")
        a_entries = [e for e in cat["entries"] if e.get("run") == self.f.rel["A"] and e["kind"] == "candidate"]
        self.assertTrue(a_entries and all(e["hidden"] for e in a_entries))
        self.assertFalse(any(e["hidden"] for e in cat["entries"] if e["kind"] == "library"))
        self.assertGreaterEqual(cat["workspace_view"]["hidden"], len(a_entries))
        runs = {r["id"]: r for r in self.call("discovery/runs?limit=all")["runs"]}
        self.assertTrue(runs[rid]["hidden"])
        self.assertEqual(runs[rid]["library"], "mylib")
        lib_id = next(e["id"] for e in cat["entries"] if e["kind"] == "library")
        self.assertEqual(self.call("workspace/view", {"hide": [lib_id]})["refused"][0]["id"], lib_id)
        self.assertNotIn(rid, self.call("workspace/view", {"unhide": [rid]})["hidden"])
        r = self.call("workspace/fresh-library", {"name": "focus_me", "focus": True})
        self.assertTrue(r["focused"])
        self.assertEqual(self.call("capabilities/overview")["workspace_view"]["focus"], "focus_me")
        self.assertEqual(self.call("discovery/runs")["workspace_view"]["focus"], "focus_me")
        self.assertEqual(self.call("skills")["workspace_view"]["focus"], "focus_me")
        self.assertEqual(self.error("workspace/view", {"focus": "nope"})[0], 404)
        self.assertIsNone(self.call("workspace/view", {"focus": None})["focus"])

    def test_combine_versions_of_two_libraries(self):
        other = Library(os.path.join(self.f.runs, "otherlib"))
        other.register(fixtures.FIRST_NEIGHBOUR, "nb", "d", OBJ, "a", rep(fixtures.FIRST_NEIGHBOUR), {"provider": "ollama"}, "llm")
        sources = (tree(self.f.lib_dir), tree(other.root))
        sel = [{"library": "mylib", "ref": "skill_001@v1"}, {"library": "otherlib", "ref": "skill_001@v1"}]
        r = self.call("capabilities/combine", {"selection": sel, "target": {"new": "combo"}, "freeze": True})
        self.assertEqual((r["library"], r["created"], [a["action"] for a in r["adopted"]]), ("combo", True, ["adopted", "adopted"]))
        self.assertEqual((r["manifest"]["production"], len(r["manifest"]["skills"])), (True, 2))
        combo = Library(os.path.join(self.f.runs, "combo"))
        recs = [combo.get(e["skill_id"])[0] for e in combo.skills()]
        self.assertEqual(sorted(x["sha256"] for x in recs), sorted([source_hash(fixtures.ALWAYS_UP), source_hash(fixtures.FIRST_NEIGHBOUR)]))
        self.assertTrue(all(x["lineage"]["imported_from"] for x in recs))
        self.assertEqual((tree(self.f.lib_dir), tree(other.root)), sources)          # the source libraries are only read
        self.assertEqual(sorted(x["lineage"]["imported_from"].split("/")[0] for x in recs), sorted([self.f.lib.library_id(), other.library_id()]))
        again = self.call("capabilities/combine", {"selection": sel, "target": {"library": "combo"}})
        self.assertEqual([a["action"] for a in again["adopted"]], ["same source already in the target"] * 2)
        self.assertEqual(len(combo.skills()), 2)
        self.assertEqual(self.error("capabilities/combine", {"selection": sel, "target": {"new": "combo"}})[0], 409)
        self.assertEqual(self.error("capabilities/combine", {"selection": [{"library": "mylib", "ref": "bad"}], "target": {"new": "c2"}})[0], 400)

    def test_page_wiring(self):
        static = os.path.join(S.LAB_DIR, "static")
        read = lambda n: open(os.path.join(static, n), encoding="utf-8").read()
        for page in ("skills.html", "discovery.html", "capabilities.html", "runs.html"):
            self.assertIn('<script src="workspace.js"></script>', read(page), page)
        js = read("workspace.js")
        for route in ("workspace/archives", "workspace/fresh-library", '"clear"'):
            self.assertIn(route, js)
        for action in ("preview", "archive", "restore", "delete"):             # one dialog for workspace entries and capability sets: ${base}/<action>
            self.assertIn(f'`${{opts.base || "workspace"}}/{action}`', js)
        self.assertIn("workspace/inventory", read("skills.js"))
        self.assertIn("workspace/inventory", read("discovery.js"))
        self.assertIn('queues: ["discovery"]', read("discovery.js"))
        for id_ in ("manage-toggle", "f-age", "f-protected", "f-origin", "archive-list", "m-archive", "m-delete"):
            self.assertIn(f'id="{id_}"', read("skills.html"))
        for id_ in ("runs-manage", "runs-archive", "runs-delete", "clear-finished", "fresh-lib"):
            self.assertIn(f'id="{id_}"', read("discovery.html"))
        self.assertIn('id="queue-finished"', read("runs.html"))


if __name__ == "__main__":
    unittest.main()
