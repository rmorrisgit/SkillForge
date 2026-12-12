"""The Lab capability workspace (lab/capabilities.py and /api/capabilities/*) on a real HTTP server over a temporary runs/ folder: versions and identities,
freezing a manifest from chosen versions, the hybrid training plan, the evaluation job against a PPO run, library export and import (quarantined),
recovery, and the page wiring. No job is run (the queues are paused) and nothing outside the temporary folder is written."""
import io
import json
import os
import shutil
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
import zipfile
from http.server import ThreadingHTTPServer
from unittest import mock

from lab import server as S
from skillforge.skills import fixtures
from skillforge.skills.library import Library
from skillforge.skills.runtime import source_hash

OBJ = {"situation": "any", "metric": "pellet_distance_gain"}


def rep(src):
    return {"accepted": True, "status": "accepted", "failed_requirements": [], "source_sha256": source_hash(src), "protocol": {"mode": "global", "protocol_hash": "h"}}


class Lab(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.runs = os.path.join(self.tmp, "runs")
        self.lib = Library(os.path.join(self.runs, "mylib"))
        self.lib.register(fixtures.ALWAYS_UP, "up", "d", OBJ, "a", rep(fixtures.ALWAYS_UP), {"provider": "ollama"}, "llm")
        self.lib.register(fixtures.FIRST_NEIGHBOUR, "up", "d", OBJ, "a", rep(fixtures.FIRST_NEIGHBOUR), {"provider": "ollama"}, "llm", skill_id="skill_001")
        policy = os.path.join(self.runs, "ppo_std")
        os.makedirs(policy)
        with open(os.path.join(policy, "config.json"), "w") as f:
            json.dump({"mask": {"mode": "stationary"}, "reward": {"objective": "speedrun"}}, f)
        open(os.path.join(policy, "model.zip"), "wb").close()
        for p in (mock.patch.object(S, "RUNS_DIR", self.runs),):
            p.start()
            self.addCleanup(p.stop)
        for w in (S.EVALUATE, S.DISCOVERY, S.TRAIN):
            w.set_paused(True)
            self.addCleanup(w.set_paused, False)
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), S.Handler)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.addCleanup(self.srv.server_close)
        self.addCleanup(self.srv.shutdown)
        self.base = f"http://127.0.0.1:{self.srv.server_address[1]}"

    def call(self, path, body=None, raw=None):
        data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
        req = urllib.request.Request(self.base + "/api/capabilities/" + path, data=data, method="POST" if data is not None else "GET")
        with urllib.request.urlopen(req, timeout=30) as r:
            b = r.read()
            return json.loads(b) if r.headers.get("Content-Type") == "application/json" else b

    def error(self, path, body):
        with self.assertRaises(urllib.error.HTTPError) as cm:
            self.call(path, body)
        return cm.exception.code, json.loads(cm.exception.read())["error"]

    def remove_jobs(self, worker):
        for j in list(worker.jobs):
            worker.remove(j.id)

    def test_versions_manifest_launch_plan_and_evaluation_job(self):
        ov = self.call("overview")
        lib = next(x for x in ov["libraries"] if x["library"] == "mylib")
        self.assertEqual(lib["library_id"], self.lib.library_id())
        vs = lib["skills"][0]["versions"]
        self.assertEqual([(v["version"], v["derivation"]) for v in vs], [(1, "new"), (2, "refined")])
        self.assertEqual(vs[1]["parent"]["version"], 1)
        m = self.call("manifest", {"library": "mylib", "selection": ["skill_001@v1"]})
        self.assertEqual((m["skills"], m["production"]), (["skill_001@v1"], True))
        self.assertTrue(os.path.exists(os.path.join(self.runs, "mylib", "manifests", m["manifest_hash"] + ".json")))
        self.assertEqual(self.error("manifest", {"library": "mylib", "selection": ["skill_001@v7"]})[0], 400)
        self.assertEqual(self.error("manifest", {"library": "../outside", "selection": ["skill_001@v1"]})[0], 404)
        opts = self.call("options")
        self.assertIn(m["id"], [x["id"] for x in opts["manifests"]])
        self.assertEqual([r["run"] for r in opts["policy_runs"]], ["ppo_std"])
        plan = self.call("launch-plan", {"manifest": m["id"], "objective": "speedrun", "timesteps": 1000, "seed": 3, "name": "hyb_test", "skill_obs": True})
        self.assertTrue(plan["ok"], plan["errors"])
        self.assertIn('hybrid.manifest=', plan["command"])
        self.assertIn("hybrid.skill_obs=true", plan["command"])
        job = self.call("evaluate", {"library": "mylib", "ref": "skill_001@v2", "run": "ppo_std", "games": 3})
        self.addCleanup(self.remove_jobs, S.EVALUATE)
        self.assertEqual(job["kind"], "capability_eval")
        self.assertIn("diagnostics.selection_quality", job["command"])
        self.assertIn("--skill", job["command"])
        out = os.path.normpath(os.path.join(S.ROOT, *job["info"]["out"].split("/")))
        self.assertTrue(os.path.normcase(out).startswith(os.path.normcase(os.path.normpath(self.runs))))
        req = json.load(open(os.path.join(out, "lab_request.json")))
        self.assertEqual((req["skill_id"], req["version"], req["sha256"]), ("skill_001", 2, source_hash(fixtures.FIRST_NEIGHBOUR)))
        self.assertEqual(self.error("evaluate", {"library": "mylib", "ref": "skill_001@v2", "run": "nope"})[0], 400)

    def test_evaluation_results_are_listed_by_implementation(self):
        d = os.path.join(self.runs, "diagnostics", "lab_capability_eval", "x")
        os.makedirs(d)
        sha = source_hash(fixtures.ALWAYS_UP)
        with open(os.path.join(d, "selection_quality.json"), "w") as f:
            json.dump({"run": "runs/ppo_std", "checkpoint": "final", "policy_actions": 5, "args": {"seed": 1, "games": 2}, "sources": {"cap@v1": sha},
                       "results": {"cap@v1": {"population": {"overall": {"available_share": 0.2, "different_share_of_candidates": 0.05}},
                                              "targeted": {"simulated_different_decisions": 4, "advantage": {"return": {"mean": -1.0, "lo": -2.0, "hi": 0.5},
                                                                                                             "confident_positive": 0, "confident_negative": 1}}}}}, f)
        rows = self.call(f"evaluations?sha256={sha}")["evaluations"]
        self.assertEqual((len(rows), rows[0]["advantage_mean"], rows[0]["available_share"]), (1, -1.0, 0.2))
        self.assertEqual(self.call("evaluations?sha256=" + "0" * 64)["evaluations"], [])

    def test_export_import_quarantine_and_recover(self):
        data = self.call("export?library=mylib")
        self.assertTrue(zipfile.is_zipfile(io.BytesIO(data)))
        res = self.call("import", raw=data)
        self.assertEqual((res["status"], res["versions"]), ("imported_unverified", ["skill_001@v1", "skill_001@v2"]))
        ov = self.call("overview")
        imported = next(x for x in ov["libraries"] if x["library"] == res["library"])
        self.assertEqual(imported["library_id"], self.lib.library_id())
        self.assertFalse(any(v["usable"] for s in imported["skills"] for v in s["versions"]))
        code, err = self.error("manifest", {"library": res["library"], "selection": ["skill_001@v1"]})
        self.assertEqual(code, 400)
        self.assertIn("validated", err)
        again = self.call("import", raw=data)                                          # a second import is a new folder, never an overwrite
        self.assertNotEqual(again["library"], res["library"])
        os.makedirs(self.lib.skill_dir("skill_001", 3))
        r = self.call("recover", {"library": "mylib"})
        self.assertEqual(r["orphan_versions"], ["skill_001@v3"])
        self.call("recover", {"library": "mylib", "apply": True})
        self.assertTrue(self.call("recover", {"library": "mylib"})["clean"])

    def test_validate_and_refine_are_cli_jobs(self):
        cfg = "configs/discovery.toml"
        res = self.call("import", raw=self.call("export?library=mylib"))
        self.addCleanup(self.remove_jobs, S.DISCOVERY)
        j = self.call("validate", {"library": res["library"], "config": cfg})
        self.assertEqual(j["kind"], "library_validate")
        self.assertIn("library validate", j["command"])
        self.assertEqual(self.error("validate", {"library": res["library"], "config": "configs/../x.toml"})[0], 400)
        self.assertEqual(self.error("refine", {"library": "mylib", "skill_id": "skill_001", "candidate": "nowhere", "config": cfg})[0], 400)

    def test_page_wiring(self):
        static = os.path.join(S.ROOT, "lab", "static")
        read = lambda n: open(os.path.join(static, n), encoding="utf-8").read()
        # the Capabilities page is gone: libraries and capability set creation are in the Skill Library, evaluation has its own page
        self.assertFalse(os.path.exists(os.path.join(static, "capabilities.html")))
        self.assertFalse(os.path.exists(os.path.join(static, "capabilities.js")))
        for n in ("overview.html", "experiments.html", "discovery.html", "library.html", "skills.html", "evaluation.html", "compare.html", "runs.html", "replay.html"):
            self.assertNotIn("/capabilities.html", read(n), n)
        skills_page, evaluation_page = read("skills.html"), read("evaluation.html")
        for src in ("capshared.js", "libraries.js", "capsets.js", "skills.js"):
            self.assertIn(f'<script src="{src}"></script>', skills_page, src)
        for src in ("capshared.js", "evaluation.js"):
            self.assertIn(f'<script src="{src}"></script>', evaluation_page, src)
        libs, evaluation, skills_js = read("libraries.js"), read("evaluation.js"), read("skills.js")
        for route in ("capabilities/overview", "capabilities/manifest", "capabilities/combine", "capabilities/import", "capabilities/validate", "capabilities/recover",
                      "capabilities/refine", "capabilities/export", "discovery/tool-plan", "discovery/tool"):
            self.assertIn(route, libs, route)
        for route in ("capabilities/overview", "capabilities/evaluate", "capabilities/evaluations"):
            self.assertIn(route, evaluation, route)
        for js in (libs, evaluation, read("capshared.js")):
            self.assertNotIn("innerHTML", js)
            self.assertNotIn("capabilities/launch", js)           # training is configured and queued on the Training page only
        self.assertNotIn("t-quick", skills_page + evaluation_page)
        self.assertIn('["libraries", "Libraries"]', skills_js)    # Libraries is a catalogue category, not a page tab
        for id_ in ("lib-menu", "libs-list", "create-set"):
            self.assertIn(f'id="{id_}"', skills_page)
        for id_ in ("e-lib", "e-ver", "e-run", "e-ck", "h-run", "h-ck", "h-set", "eq", "evals"):
            self.assertIn(f'id="{id_}"', evaluation_page)

    def test_legacy_capabilities_links_are_forwarded(self):
        import http.client
        host, port = self.base.split("//")[1].split(":")
        for path, want in (("/capabilities.html", "/skills.html?tab=libraries"),
                           ("/capabilities.html?tab=sets", "/skills.html?view=create"),
                           ("/capabilities.html?tab=sets&library=mylib", "/skills.html?view=create&library=mylib"),
                           ("/capabilities.html?tab=manage", "/skills.html?tab=libraries"),
                           ("/capabilities.html?tab=eval&run=r1", "/evaluation.html?run=r1"),
                           ("/capabilities.html?tab=eval&job=7", "/evaluation.html?job=7")):
            c = http.client.HTTPConnection(host, int(port), timeout=10)
            c.request("GET", path)
            r = c.getresponse()
            r.read()
            self.assertEqual((r.status, r.getheader("Location")), (301, want), path)
            c.close()


if __name__ == "__main__":
    unittest.main()
