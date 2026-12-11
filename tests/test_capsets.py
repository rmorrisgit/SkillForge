"""Capability sets (lab/capsets.py): names that never touch a frozen manifest, references from models and jobs, and archive / restore / delete
of unused sets with the same preview-and-plan discipline as lab/workspace.py. Everything runs on a temporary runs/ tree built from the
test_skills fixture; the real runs/ is never read or written."""
import hashlib, json, os, shutil, sys, tempfile, threading, tomllib, unittest, urllib.request
from http.server import ThreadingHTTPServer
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import test_skills as T                                          # noqa: E402
from lab import capsets as CS                                     # noqa: E402
from lab import server as S                                       # noqa: E402
from skillforge import config as C                                # noqa: E402
from skillforge.skills.library import canonical_json              # noqa: E402


def write_manifest(runs, skills, production=False):
    """A real, hash-verified manifest in the fixture library (the fixture's own abab... manifest has a made-up hash)."""
    body = {"schema": 1, "production": production, "api_version": "2", "language": "skillforge-restricted-python-1", "n_primitive": 5, "action_space_size": 5 + len(skills),
            "primitive_actions": ["noop", "up", "down", "left", "right"], "skill_information": "info",
            "skills": [{"skill_id": sid, "version": 1, "name": name, "origin": origin, "sha256": hashlib.sha256(src.encode()).hexdigest(), "action_index": 5 + i}
                       for i, (sid, name, origin, src) in enumerate(skills)]}
    h = hashlib.sha256(canonical_json(body).encode()).hexdigest()
    body["manifest_hash"] = h
    path = os.path.join(runs, "acceptedlib", "manifests", ("" if production else "nonproduction_") + h + ".json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(body, f, indent=1)
    return h, path


def sha_file(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="sf_capsets_test_")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.runs = T.build_runs(self.tmp)
        with open(os.path.join(os.path.dirname(HERE), "configs", "default.toml"), "rb") as f:
            ppo = set(tomllib.load(f).get("ppo", {}))
        p = mock.patch.object(C, "ppo_arguments", lambda: ppo | {"n_steps", "batch_size", "n_epochs", "gamma", "gae_lambda", "clip_range", "ent_coef", "vf_coef", "max_grad_norm", "learning_rate"})
        p.start()
        self.addCleanup(p.stop)
        T.hybrid_run(self.runs)                                           # hyb_B names the fixture manifest abab...
        self.h1, self.p1 = write_manifest(self.runs, [("diag_001", "diag_flee", "diagnostic", "x")])
        self.h2, self.p2 = write_manifest(self.runs, [("skill_001", "chase_edible", "llm", "y"), ("diag_001", "diag_flee", "diagnostic", "x")])
        self.used_path = next(os.path.join(self.runs, "acceptedlib", "manifests", n) for n in os.listdir(os.path.join(self.runs, "acceptedlib", "manifests")) if "abab" in n)
        self.cs = lambda jobs=None: CS.CapabilitySets(self.runs, jobs=jobs, config_dirs=[])

    def row(self, h, jobs=None):
        return next(r for r in self.cs(jobs).listing()["sets"] if r["manifest_hash"] == h)


class Names(Base):
    def test_a_name_never_touches_the_manifest_or_its_hash(self):
        before = sha_file(self.p1)
        r = self.row(self.h1)
        self.assertFalse(r["custom_name"])
        self.assertIn(self.h1[:8], r["name"])                      # the automatic name carries a short hash, never the whole thing
        self.cs().set_meta(self.h1, "  Flee starter  ", "A single-skill set")
        r = self.row(self.h1)
        self.assertEqual((r["name"], r["description"], r["custom_name"]), ("Flee starter", "A single-skill set", True))
        self.assertEqual(sha_file(self.p1), before)
        self.assertEqual(r["manifest_hash"], self.h1)
        self.assertTrue(r["integrity"]["ok"])
        self.cs().set_meta(self.h1, "", "")
        self.assertFalse(self.row(self.h1)["custom_name"])

    def test_bad_requests_are_refused(self):
        with self.assertRaises(CS.CapsetError):
            self.cs().set_meta("nothex", "x", "")
        with self.assertRaises(CS.CapsetError):
            self.cs().set_meta("f" * 64, "x", "")                  # no such set
        self.cs().set_meta(self.h1, "x" * 500 + "\x00", "d" * 2000)
        r = self.row(self.h1)
        self.assertLessEqual(len(r["name"]), CS.MAX_NAME)
        self.assertLessEqual(len(r["description"]), CS.MAX_DESCRIPTION)
        self.assertNotIn("\x00", r["name"])


class References(Base):
    def test_a_model_that_trained_with_a_set_protects_it(self):
        used = next(r for r in self.cs().listing()["sets"] if "abab" in r["file"])
        self.assertTrue(used["in_use"])
        self.assertEqual([m["name"] for m in used["used"]["models"]], ["hyb_B"])
        self.assertFalse(used["integrity"]["ok"])                  # the fixture's hash is made up: the integrity check says so
        p = self.cs().preview("archive", {"ids": [used["id"]]})
        self.assertEqual((p["targets"], p["plan_id"]), ([], None))
        self.assertEqual(p["skipped"][0]["reasons"][0]["code"], "model")
        with self.assertRaises(CS.CapsetError):
            self.cs().archive({"ids": [used["id"]]}, "anything")
        self.assertTrue(os.path.exists(self.used_path))

    def test_queued_or_running_jobs_and_saved_configs_protect_a_set(self):
        self.assertFalse(self.row(self.h1)["in_use"])
        job = {"status": "queued", "kind": "train", "name": "next_run", "command": ["python"], "args": ["--set", f'hybrid.manifest="runs/acceptedlib/manifests/nonproduction_{self.h1}.json"'], "info": {}}
        r = self.row(self.h1, jobs=[job])
        self.assertEqual((r["in_use"], r["used"]["jobs"][0]["name"]), (True, "next_run"))
        self.assertEqual(self.row(self.h1, jobs=[dict(job, status="done")])["in_use"], False)      # finished jobs do not hold a set
        cfgs = os.path.join(self.tmp, "cfgs")
        os.makedirs(cfgs)
        with open(os.path.join(cfgs, "saved.json"), "w") as f:
            json.dump({"hybrid": {"manifest": f"runs/acceptedlib/manifests/nonproduction_{self.h2}.json"}}, f)
        r = next(x for x in CS.CapabilitySets(self.runs, config_dirs=[cfgs]).listing()["sets"] if x["manifest_hash"] == self.h2)
        self.assertEqual(r["used"]["configs"] and r["reasons"][0]["code"], "config")


class Management(Base):
    def setUp(self):
        super().setUp()
        self.manifest_files = lambda: {n: sha_file(os.path.join(self.runs, "acceptedlib", "manifests", n)) for n in os.listdir(os.path.join(self.runs, "acceptedlib", "manifests"))}

    def test_archive_restore_delete_cycle_leaves_every_other_manifest_untouched(self):
        before = self.manifest_files()
        rid = self.row(self.h1)["id"]
        self.cs().set_meta(self.h1, "Keep my name", "")
        p = self.cs().preview("archive", {"ids": [rid]})
        self.assertEqual((len(p["targets"]), p["counts"]["files"]), (1, 1))
        with self.assertRaises(CS.CapsetError):                    # a plan id is required, and a stale one is refused
            self.cs().archive({"ids": [rid]}, None)
        with self.assertRaises(CS.CapsetError):
            self.cs().archive({"ids": [rid]}, "0" * 24)
        r = self.cs().archive({"ids": [rid]}, p["plan_id"], "test")
        self.assertEqual(r["items"], 1)
        self.assertNotIn(os.path.basename(self.p1), self.manifest_files())
        self.assertEqual(self.cs().listing()["counts"]["archived"], 1)
        arch = self.cs().archived()["archives"][0]["items"][0]
        self.assertEqual((arch["name"], arch["status"]), ("Keep my name", "archived"))
        pr = self.cs().preview("restore", {"ids": [arch["id"]]})
        self.cs().restore({"ids": [arch["id"]]}, pr["plan_id"])
        self.assertEqual(self.manifest_files(), before)            # bytes identical to the original
        # delete (typed phrase; archived first so the permanent step is the archived copy)
        pa = self.cs().preview("archive", {"ids": [rid]})
        self.cs().archive({"ids": [rid]}, pa["plan_id"])
        aid = self.cs().archived()["archives"][0]["items"][0]["id"]
        pd = self.cs().preview("delete", {"ids": [aid]})
        self.assertEqual(pd["confirm_phrase"], "DELETE 1")
        with self.assertRaises(CS.CapsetError):
            self.cs().delete({"ids": [aid]}, pd["plan_id"], "nope")
        out = self.cs().delete({"ids": [aid]}, pd["plan_id"], "DELETE 1")
        self.assertEqual((out["deleted"], out["failed"]), (1, []))
        after = self.manifest_files()
        self.assertNotIn(os.path.basename(self.p1), after)
        self.assertEqual({k: v for k, v in before.items() if k != os.path.basename(self.p1)}, after)
        log = os.path.join(self.runs, "_archive", "workspace", "capability_sets", CS.DELETION_LOG)
        self.assertIn(self.h1, open(log, encoding="utf-8").read())

    def test_a_live_unused_set_can_be_deleted_directly_but_a_used_one_never(self):
        used = next(r for r in self.cs().listing()["sets"] if "abab" in r["file"])
        p = self.cs().preview("delete", {"ids": [self.row(self.h2)["id"], used["id"]]})
        self.assertEqual([t["manifest_hash"] for t in p["targets"]], [self.h2])
        self.assertEqual(len(p["skipped"]), 1)
        self.cs().delete({"ids": [self.row(self.h2)["id"], used["id"]]}, p["plan_id"], p["confirm_phrase"])
        self.assertFalse(os.path.exists(self.p2))
        self.assertTrue(os.path.exists(self.used_path))

    def test_restore_refuses_to_overwrite(self):
        rid = self.row(self.h1)["id"]
        p = self.cs().preview("archive", {"ids": [rid]})
        self.cs().archive({"ids": [rid]}, p["plan_id"])
        shutil.copy(self.p2, self.p1)                              # something else now holds the original name
        aid = self.cs().archived()["archives"][0]["items"][0]["id"]
        pr = self.cs().preview("restore", {"ids": [aid]})
        self.assertEqual((pr["targets"], pr["skipped"][0]["reasons"][0]["code"]), ([], "occupied"))

    def test_archived_sets_still_protected_when_a_model_names_them(self):
        rid = self.row(self.h1)["id"]
        p = self.cs().preview("archive", {"ids": [rid]})
        self.cs().archive({"ids": [rid]}, p["plan_id"])
        aid = self.cs().archived()["archives"][0]["items"][0]["id"]
        job = {"status": "running", "kind": "train", "name": "x", "args": [self.h1], "info": {}}
        pd = CS.CapabilitySets(self.runs, jobs=[job], config_dirs=[]).preview("delete", {"ids": [aid]})
        self.assertEqual((pd["targets"], pd["skipped"][0]["reasons"][0]["code"]), ([], "job"))


class Detail(Base):
    def test_detail_has_everything_the_modal_shows(self):
        d = self.cs().detail(self.row(self.h2)["id"])
        self.assertEqual((d["manifest_hash"], d["skill_count"], d["file_sha256"]), (self.h2, 2, sha_file(self.p2)))
        self.assertTrue(d["integrity"]["checks"][0]["ok"])
        self.assertEqual([a["index"] for a in d["action_map"]], list(range(7)))
        self.assertEqual({s["skill_id"] for s in d["skills"]}, {"skill_001", "diag_001"})
        self.assertTrue(all(len(s["sha256"]) == 64 for s in d["skills"]))
        self.assertIn("allow_non_production=1", d["training_url"])
        self.assertTrue(d["training_url"].startswith("/experiments.html?manifest=man%3Aacceptedlib%3A"))
        self.assertIn("frozen", d["immutable"])

    def test_a_tampered_manifest_fails_its_integrity_check(self):
        d = self.cs().detail(next(r for r in self.cs().listing()["sets"] if "abab" in r["file"])["id"])
        self.assertFalse(d["integrity"]["ok"])
        self.assertFalse(d["integrity"]["checks"][0]["ok"])


class Api(Base):
    def setUp(self):
        super().setUp()
        for name, value in (("RUNS_DIR", self.runs), ("SAVED_DIR", os.path.join(self.tmp, "saved"))):
            p = mock.patch.object(S, name, value)
            p.start()
            self.addCleanup(p.stop)
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), S.Handler)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.addCleanup(self.srv.server_close)
        self.addCleanup(self.srv.shutdown)
        self.base = f"http://127.0.0.1:{self.srv.server_address[1]}/api/capsets"

    def call(self, path, body=None):
        req = urllib.request.Request(self.base + path, data=None if body is None else json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, json.load(r)
        except urllib.error.HTTPError as e:
            return e.code, json.load(e)

    def test_routes_and_training_picker_names(self):
        st, d = self.call("")
        self.assertEqual((st, d["counts"]["sets"], d["counts"]["in_use"]), (200, 3, 1))
        self.assertEqual(self.call("/meta", {"manifest_hash": self.h1, "name": "Picker name"})[0], 200)
        self.assertEqual(self.call("/meta", {"manifest_hash": "zz"})[0], 400)
        self.assertEqual(self.call("/detail?id=man:nope")[0], 404)
        self.assertEqual(self.call("/nothing")[0], 404)
        choice = next(m for m in S.manifest_choices() if m["manifest_hash"] == self.h1)
        self.assertEqual(choice["name"], "Picker name")
        used = next(r for r in self.call("")[1]["sets"] if r["in_use"])
        st, p = self.call("/preview", {"action": "delete", "selection": {"ids": [used["id"]]}})
        self.assertEqual((st, p["plan_id"], p["skipped"][0]["reasons"][0]["code"]), (200, None, "model"))
        st, e = self.call("/archive", {"selection": {"ids": [used["id"]]}, "plan_id": "x"})
        self.assertEqual(st, 400)


class Code(Base):
    """The cards' Code mode reads stored source on demand and never writes."""

    def test_views_variants_and_read_only(self):
        cat = self.cs().cat
        cand = next(e for e in cat.entries() if e["kind"] == "candidate" and e["id"].endswith("0_v1"))
        path = os.path.join(cand["_dir"], "skill.py")
        before = sha_file(path)
        saved, norm, orig = (cat.code(cand["id"], v) for v in ("saved", "normalized", "original"))
        with open(path, encoding="utf-8") as f:
            self.assertEqual(saved["text"], f.read())
        self.assertTrue(norm["text"].endswith("\n") and "\r" not in norm["text"])
        self.assertIn("programmer raw reply", orig["text"])
        self.assertFalse(next(v for v in saved["views"] if v["key"] == "repaired")["available"])
        self.assertEqual(saved["variant"], "original")
        opt = next(e for e in cat.entries() if e["id"].endswith("0_s4_p"))
        self.assertEqual(cat.code(opt["id"])["variant"], "parameter-optimized")
        reg = next(e for e in cat.entries() if e["kind"] == "library" and e["name"] == "chase_edible")
        self.assertEqual(cat.code(reg["id"])["variant"], "registered version")
        with self.assertRaises(Exception):
            cat.code(cand["id"], "not-a-view")
        self.assertEqual(sha_file(path), before)


if __name__ == "__main__":
    unittest.main()
