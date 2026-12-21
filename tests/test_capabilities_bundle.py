"""The tracked capabilities/ collection and the read-only reference_runs/ source.

    .\\.venv\\Scripts\\python -W ignore -m unittest tests.test_capabilities_bundle -v

A fresh checkout is simulated with a temporary repository root that holds a copy of capabilities/ and no runs/ at all; the process
also changes into it, so a relative recorded path cannot find this machine's runs/. No training, no model loading."""
import json, os, shutil, sys, tempfile, unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from diagnostics import reproduce_3cap as r3                      # noqa: E402
from lab import capsets as capsets_mod                            # noqa: E402
from lab import library as L                                      # noqa: E402
from lab import skills as S                                       # noqa: E402
from skillforge.skills import library as SL                       # noqa: E402

CAP = os.path.join(ROOT, "capabilities")
M3 = "runs/scratch/exp001_h60_abstain_escape_h40_mixed/mixed_manifest.json"
M2 = "runs/scratch/exp001_safe_looping_h60_mixed/mixed_manifest.json"
H1, H2, H3 = (r3.EXPECTED_MANIFEST_HASHES[k] for k in ("1cap", "2cap", "3cap"))
HASHES = {"exp_001": "0eff70928a928c606764fbc362fc27f756b054fadaea8cb5be322ec8965d6f9e", "pred_001": "412aa139ec6834e185a5d259328f7d1f60fe75fe86d49d35cd43fc993aa80b4f",
          "pred_002": "cbfdcc6a83320343223bf63a62d16d3ec26dc4403ca26d41c2b0fa30aae28c52"}


class FreshCheckout(unittest.TestCase):
    """tmp/capabilities (a copy) and no tmp/runs."""

    def setUp(self):
        self.tmp = os.path.realpath(tempfile.mkdtemp(prefix="sf_cap_test_", dir=ROOT))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        shutil.copytree(CAP, os.path.join(self.tmp, "capabilities"))
        self.runs = os.path.join(self.tmp, "runs")                  # does not exist: nothing was ever trained here
        cwd = os.getcwd()
        os.chdir(self.tmp)
        self.addCleanup(os.chdir, cwd)
        real = SL.resolve_path
        p = mock.patch.object(SL, "resolve_path", lambda v, root=self.tmp: real(v, root=root))
        p.start()
        self.addCleanup(p.stop)


class TestBundledResolution(FreshCheckout):
    def test_recorded_runs_paths_resolve_to_the_bundled_copies(self):
        p = SL.resolve_path(M3)
        self.assertEqual(os.path.basename(p), f"mixed_{H3}.json")
        self.assertTrue(p.startswith(os.path.join(self.tmp, "capabilities")))
        self.assertTrue(SL.resolve_path("runs/ra_experimental_library").endswith(os.path.join("libraries", "ra_experimental_library")))
        self.assertIsNone(SL.resolve_path("runs/never_existed_library"))
        self.assertIsNone(SL.resolve_path("runs/ra_experimental_library/skills/no_such_skill"))
        # a path from another machine is re-rooted at its runs segment first, then resolved the same way
        foreign_path = "\\".join(("C:", "Users", "someone", "SkillForge", "runs", "scratch", "safe_looping_h60_library"))
        self.assertTrue(SL.resolve_path(foreign_path).endswith("safe_looping_h60_library"))

    def test_a_local_copy_always_wins(self):
        local = os.path.join(self.tmp, "runs", "scratch", "safe_looping_h60_library")
        os.makedirs(local)
        self.assertEqual(os.path.realpath(SL.resolve_path("runs/scratch/safe_looping_h60_library")), os.path.realpath(local))

    def test_historical_one_two_and_three_capability_manifests_verify(self):
        m3, m2 = SL.load_manifest(M3), SL.load_manifest(M2)             # the recorded runs/ paths, as run configs and pipeline configs name them
        self.assertEqual((m3["manifest_hash"], m2["manifest_hash"]), (H3, H2))
        self.assertEqual([f"{r['skill_id']}@v{r['version']}" for r in m3["skills"]], ["exp_001@v1", "pred_001@v1", "pred_002@v1"])
        self.assertEqual([r["action_index"] for r in m3["skills"]], [5, 6, 7])
        self.assertEqual([r["library"] for r in m3["skills"]], ["runs/ra_experimental_library", "runs/scratch/safe_looping_h60_library", "runs/scratch/abstain_escape_h40_library"])
        one = SL.load_manifest(os.path.join("capabilities", "libraries", "ra_experimental_library", "manifests", f"experimental_{H1}.json"))
        self.assertEqual(one["manifest_hash"], H1)

    def test_every_capability_loads_from_its_bundled_library_with_the_recorded_hashes(self):
        for h, n in ((H3, 3), (H2, 2)):
            m = SL.load_manifest(os.path.join("capabilities", "manifests", f"mixed_{h}.json"))
            sources = SL.MixedLibrary().load_sources(m)
            self.assertEqual(len(sources), n)
            for (sid, ver, src), row in zip(sources, m["skills"]):
                self.assertEqual((sid, row["sha256"]), (sid, HASHES[sid]))
                self.assertEqual(SL.source_hash(src), HASHES[sid])

    def test_a_changed_source_is_still_refused(self):
        m = SL.load_manifest(M3)
        skill = os.path.join(self.tmp, "capabilities", "libraries", "abstain_escape_h40_library", "skills", "pred_002", "v1", "skill.py")
        with open(skill, "a", encoding="utf-8", newline="") as f:
            f.write("\n# edited\nX = 1\n")
        with self.assertRaises(SL.RegistrationError):
            SL.MixedLibrary().load_sources(m)

    def test_lineage_resolves_the_recorded_manifest_path_to_the_bundled_copy(self):
        from skillforge import hybrid_pipeline as hp
        manifest = os.path.join(self.tmp, *M3.split("/"))
        self.assertFalse(os.path.exists(manifest))
        self.assertEqual(os.path.normpath(hp.lineage_mod._resolve_path(M3, root=self.tmp)),
                         os.path.normpath(os.path.join(self.tmp, "capabilities", "manifests", f"mixed_{H3}.json")))

    def test_training_hash_reads_the_bundled_manifest(self):
        from skillforge import config as C
        recorded = C.load_config(None, [f'hybrid.manifest="{M3}"', 'hybrid.library="runs/scratch/exp001_h60_abstain_escape_h40_mixed"', 'mask.mode="stationary"'])
        bundled = C.load_config(None, [f'hybrid.manifest="capabilities/manifests/mixed_{H3}.json"', 'hybrid.library="capabilities/manifests"', 'mask.mode="stationary"'])
        self.assertEqual(C.training_hash(recorded), C.training_hash(bundled))      # the hash covers the manifest's hash, not its location


class TestCatalogue(FreshCheckout):
    def catalogue(self):
        return S.Catalogue(runs_dir=self.runs)

    def test_registered_types_follow_source_without_changing_registration(self):
        expected = {"chase_edible": ("reactive", "experimental"), "qwen_danger_avoid": ("reactive", "experimental"),
                    "qwen_nav_endgame": ("predictive", "experimental"), "ra_safe_pellet_0_s1": ("predictive", "experimental"),
                    "safe_looping_h60": ("predictive", "human_reference"), "abstain_escape_h40": ("predictive", "human_reference")}
        cat = self.catalogue()
        entries = {e["name"]: e for e in cat.listing()["entries"] if e["registered"]}
        self.assertEqual(set(entries), set(expected))
        for name, (kind, status) in expected.items():
            e = entries[name]
            detail = cat.detail(e["id"])
            self.assertEqual((e["capability_kind"], e["status"]), (kind, status))
            self.assertEqual(detail["capability_kind"], kind)
            self.assertTrue(detail["source"]["hash_verified"])
            self.assertFalse(e["production_eligible"])
        self.assertEqual(cat.listing()["facets"]["capability_kind"], {"reactive": 2, "predictive": 4})

    def test_a_fresh_checkout_lists_the_bundled_libraries_and_sets(self):
        cat = self.catalogue()
        libs = sorted(cat.rel(d) for d in cat.scan()["libraries"] + cat.scan()["experimental_libraries"])
        self.assertEqual(libs, ["capabilities/libraries/abstain_escape_h40_library", "capabilities/libraries/ra_experimental_library",
                                "capabilities/libraries/safe_looping_h60_library", "capabilities/libraries/stage3_experimental_library"])
        hashes = {m["manifest_hash"] for m in cat.manifests()["manifests"]}
        self.assertTrue({H1, H2, H3} <= hashes)
        self.assertTrue(all(m["bundled"] for m in cat.manifests()["manifests"]))
        entries = [e for e in cat.entries() if e["kind"] == "library"]
        self.assertEqual({e["sha256"] for e in entries} >= set(HASHES.values()), True)
        self.assertTrue(all(e["bundled"] for e in entries))
        self.assertFalse(any(e["production_eligible"] for e in entries))

    def test_mixed_manifest_rows_resolve_through_their_own_libraries_without_flags(self):
        cat = self.catalogue()
        man = next(m for m in cat.manifests()["manifests"] if m["manifest_hash"] == H3)
        d = cat.manifest(man["id"])
        self.assertEqual(d["problems"], [])
        self.assertEqual([s["check"] for s in d["skills"]], ["verified against the library record and its source"] * 3)
        self.assertTrue(all(s["entry_id"] for s in d["skills"]))

    def test_the_explicit_mixed_manifest_name_is_not_flagged_but_other_names_are(self):
        m = {"manifest_hash": H3, "tier": "mixed"}
        self.assertTrue(S.manifest_name_ok("mixed_manifest.json", m))
        self.assertTrue(S.manifest_name_ok(f"mixed_{H3}.json", m))
        self.assertFalse(S.manifest_name_ok("renamed.json", m))
        self.assertFalse(S.manifest_name_ok("mixed_manifest.json", {"manifest_hash": H3, "tier": "experimental"}))      # the relaxation is for mixed sets only
        self.assertFalse(S.manifest_name_ok(f"mixed_{'0' * 64}.json", m))

    def test_a_local_copy_replaces_the_bundled_one_in_the_listing(self):
        shutil.copytree(os.path.join(CAP, "libraries", "ra_experimental_library"), os.path.join(self.runs, "ra_experimental_library"))
        cat = self.catalogue()
        libs = [cat.rel(d) for d in cat.scan()["experimental_libraries"]]
        self.assertIn("ra_experimental_library", libs)
        self.assertNotIn("capabilities/libraries/ra_experimental_library", libs)

    def test_bundled_paths_cannot_escape_and_local_paths_still_resolve(self):
        cat = self.catalogue()
        self.assertTrue(cat._abs("capabilities/manifests").startswith(os.path.join(self.tmp, "capabilities")))
        with self.assertRaises(S.SkillError):
            cat._abs("capabilities/../../outside")
        os.makedirs(os.path.join(self.runs, "scratch"))
        self.assertEqual(cat._abs("scratch"), os.path.join(self.runs, "scratch"))

    def test_bundled_sets_are_listed_verified_and_protected(self):
        sets = capsets_mod.CapabilitySets(runs_dir=self.runs)
        rows = {r["manifest_hash"]: r for r in sets.listing()["sets"]}
        for h in (H1, H2, H3):
            self.assertTrue(rows[h]["bundled"] and rows[h]["protected"], h)
            self.assertTrue(rows[h]["integrity"]["ok"], rows[h]["integrity"])
            plan = sets.preview("delete", {"ids": [rows[h]["id"]]})
            self.assertEqual(plan["targets"], [])
            self.assertIn("bundled", [r["code"] for r in plan["skipped"][0]["reasons"]])
        self.assertTrue(os.path.isfile(os.path.join(self.tmp, "capabilities", "manifests", f"mixed_{H3}.json")))


class TestBundledFiles(unittest.TestCase):
    def test_every_bundled_record_matches_its_source_and_no_machine_paths_remain(self):
        n = 0
        for dp, _, files in os.walk(os.path.join(CAP, "libraries")):
            if "record.json" in files:
                rec = json.load(open(os.path.join(dp, "record.json"), encoding="utf-8"))
                src = open(os.path.join(dp, "skill.py"), encoding="utf-8", newline="").read()
                self.assertEqual(SL.source_hash(src), rec["sha256"], dp)
                n += 1
        self.assertEqual(n, 6)
        for dp, _, files in os.walk(CAP):
            for f in files:
                if f.endswith(".json"):
                    text = open(os.path.join(dp, f), encoding="utf-8").read()
                    self.assertNotRegex(text, r"[A-Za-z]:\\\\Users|[A-Za-z]:/Users|/home/", os.path.join(dp, f))

    def test_the_three_capability_sources_have_one_canonical_copy(self):
        self.assertFalse(os.path.exists(os.path.join(ROOT, "configs", "capabilities")))
        res = r3.check_reproducibility()
        self.assertEqual([c["sha256"] for c in res["capabilities"]], [HASHES["exp_001"], HASHES["pred_001"], HASHES["pred_002"]])
        self.assertFalse([p for p in res["problems"] if p.startswith("capability ")])

    def test_locations_name_only_bundled_targets_that_exist(self):
        data = json.load(open(os.path.join(CAP, "locations.json"), encoding="utf-8"))
        for old, new in data["aliases"].items():
            self.assertTrue(old.startswith("runs/"), old)
            self.assertTrue(os.path.exists(os.path.join(ROOT, *new.split("/"))), new)


class TestReferenceRuns(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="sf_ref_test_")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.runs = os.path.join(self.tmp, "runs")
        self.ref = os.path.join(self.tmp, "reference_runs")
        os.makedirs(self.runs)
        os.makedirs(self.ref)
        from tests.test_library import make_run
        from skillforge import config as C
        self.cfg = C.load_config(None, [])
        make_run(self.ref, "ref_model", self.cfg, checkpoints=(1000,))
        make_run(self.runs, "mine", self.cfg)

    def test_reference_runs_are_listed_next_to_local_ones_and_are_read_only(self):
        lib = L.Library(runs_dir=self.runs, replay_dir=os.path.join(self.tmp, "no_replays"), examples_dir=os.path.join(self.tmp, "no_examples"))
        ids = {e["id"]: e for e in lib.entries()}
        self.assertEqual(sorted(ids), ["local:mine", "reference:ref_model"])
        e = ids["reference:ref_model"]
        self.assertEqual(e["source"], "reference")
        self.assertTrue(e["read_only"])
        self.assertEqual(e["folder"] if e["folder"].endswith("ref_model") else None, e["folder"])
        acts = lib.model_actions(e)
        self.assertFalse(acts["evaluate"]["ok"])
        self.assertFalse(acts["record_replay"]["ok"])
        self.assertIn("read-only", acts["evaluate"]["why"])
        self.assertTrue(lib.model_actions(ids["local:mine"])["evaluate"]["ok"])
        self.assertEqual(lib.get("reference:ref_model")["id"], "reference:ref_model")

    def test_no_reference_folder_means_no_reference_entries(self):
        shutil.rmtree(self.ref)
        lib = L.Library(runs_dir=self.runs, replay_dir=os.path.join(self.tmp, "no_replays"), examples_dir=os.path.join(self.tmp, "no_examples"))
        self.assertEqual([e["id"] for e in lib.entries()], ["local:mine"])


if __name__ == "__main__":
    unittest.main()
