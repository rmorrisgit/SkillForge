"""Capability library lifecycle: versions and lineage, identities, pinned-version manifests, locking and recovery, portable packages with
import quarantine and validation, adoption, manifest-hash verification of trained runs, and the configuration rules of the new protocol."""
import io
import json
import os
import tempfile
import threading
import unittest
import zipfile

from skillforge.skills import fixtures
from skillforge.skills.library import (LOCK_FILE, Library, RegistrationError, capability_ref, load_manifest, make_manifest, parse_selection,
                                       portable_path, resolve_path)
from skillforge.skills.runtime import source_hash
from skillforge.skills import portable

OBJ = {"situation": "any", "metric": "pellet_distance_gain"}
PRED_SCORE = "def score(state, outcome):\n    if outcome.life_lost:\n        return None\n    return outcome.pellets_eaten\n"


def report(source, mode=None, protocol_hash=None, evidence=None, **over):
    r = {"accepted": True, "status": "accepted", "failed_requirements": [], "source_sha256": source_hash(source)}
    if mode:
        r["protocol"] = {"mode": mode, "protocol_hash": protocol_hash, "evidence_level": evidence}
    r.update(over)
    return r


def variant(i, base=fixtures.ALWAYS_UP):
    return f"PARAM_K{i} = {i}\n" + base


class Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = os.path.join(self._tmp.name, "lib")
        self.lib = Library(self.root)

    def tearDown(self):
        self._tmp.cleanup()

    def reg(self, source=fixtures.ALWAYS_UP, name="s", origin="fixture", lib=None, **kw):
        return (lib or self.lib).register(source, name, "desc", OBJ, "always", kw.pop("evaluation", report(source)), kw.pop("provenance", {"run": "t"}), origin, **kw)


class Versions(Base):
    def test_refinement_is_a_new_version_with_lineage_and_the_parent_is_untouched(self):
        v1 = self.reg()
        p1 = os.path.join(self.lib.skill_dir("skill_001", 1), "skill.py")
        before = open(p1, "rb").read(), open(os.path.join(self.lib.skill_dir("skill_001", 1), "record.json"), "rb").read()
        v2 = self.reg(fixtures.FIRST_NEIGHBOUR, skill_id="skill_001", derivation="parameter_optimized", lineage={"base_candidate": "0_s1"})
        self.assertEqual((v2["skill_id"], v2["version"]), ("skill_001", 2))
        self.assertEqual(v2["lineage"]["parent"]["version"], 1)
        self.assertEqual(v2["lineage"]["parent"]["sha256"], v1["sha256"])
        self.assertEqual(v2["lineage"]["derivation"], "parameter_optimized")
        self.assertEqual(v2["lineage"]["base_candidate"], "0_s1")
        self.assertEqual(v1["lineage"], {"derivation": "new", "parent": None})
        after = open(p1, "rb").read(), open(os.path.join(self.lib.skill_dir("skill_001", 1), "record.json"), "rb").read()
        self.assertEqual(before, after)
        vs = self.lib.versions("skill_001")
        self.assertEqual([v["version"] for v in vs], [1, 2])
        self.assertTrue(vs[1]["ref"].endswith("/skill_001@v2"))

    def test_refusals(self):
        self.reg()
        with self.assertRaises(RegistrationError):                                    # identical implementation
            self.reg(skill_id="skill_001")
        with self.assertRaises(RegistrationError):                                    # unknown parent version
            self.reg(fixtures.FIRST_NEIGHBOUR, skill_id="skill_001", parent_version=3)
        with self.assertRaises(RegistrationError):                                    # bad derivation
            self.reg(fixtures.FIRST_NEIGHBOUR, skill_id="skill_001", derivation="magic")
        with self.assertRaises(RegistrationError):                                    # unknown skill
            self.reg(fixtures.FIRST_NEIGHBOUR, skill_id="skill_009")
        self.reg(variant(1), name="g", evaluation=report(variant(1), mode="global", protocol_hash="aa"))
        with self.assertRaises(RegistrationError):                                    # a new version needs the parent's protocol mode
            self.reg(variant(2), skill_id="skill_002", evaluation=report(variant(2), mode="specialist", protocol_hash="bb", evidence="confirmatory"))
        self.assertEqual(self.lib.versions("skill_001")[-1]["version"], 1)

    def test_identity_is_created_once_and_names_every_version(self):
        self.assertIsNone(self.lib.library_id())
        r = self.reg()
        lid = self.lib.library_id()
        self.assertRegex(lid, r"^lib-[0-9a-f]{16}$")
        self.assertEqual(r["identity"], {"library_id": lid, "ref": capability_ref(lid, "skill_001", 1)})
        self.assertEqual(Library(self.root).library_id(create=True), lid)
        other = Library(os.path.join(self._tmp.name, "other"))
        self.assertNotEqual(self.reg(lib=other)["identity"]["ref"], r["identity"]["ref"])     # same skill id, different capability

    def test_provenance_paths_are_repository_relative(self):
        from skillforge.skills.library import REPO_ROOT
        inside = os.path.join(REPO_ROOT, "runs", "x", "discovery", "r1")
        r = self.reg(provenance={"discovery_run_dir": inside, "elsewhere": "C:\\other\\place", "n": 3})
        self.assertEqual(r["provenance"]["discovery_run_dir"], "runs/x/discovery/r1")
        self.assertEqual(r["provenance"]["elsewhere"], "C:\\other\\place")
        self.assertEqual(portable_path("runs/a"), "runs/a")
        self.assertEqual(resolve_path("runs"), os.path.join(REPO_ROOT, "runs"))
        self.assertEqual(resolve_path("Z:\\nowhere\\at\\all"), None)

    def test_selection_parsing(self):
        self.assertEqual(parse_selection("skill_001"), ("skill_001", None))
        self.assertEqual(parse_selection("pred_002@v3"), ("pred_002", 3))
        self.assertEqual(parse_selection(("a", 2)), ("a", 2))
        with self.assertRaises(KeyError):
            parse_selection("../x")


class Manifests(Base):
    def test_manifests_pin_historical_versions_and_combinations(self):
        self.reg()
        self.reg(fixtures.FIRST_NEIGHBOUR, skill_id="skill_001")
        self.reg(variant(3), name="t")
        latest = self.lib.snapshot(allow_non_llm=True)
        self.assertEqual([(r["skill_id"], r["version"]) for r in latest["skills"]], [("skill_001", 2), ("skill_002", 1)])
        old = self.lib.snapshot(["skill_001@v1"], allow_non_llm=True)
        both = self.lib.snapshot(["skill_001@v2", "skill_001@v1", "skill_002"], allow_non_llm=True)
        self.assertEqual([(r["skill_id"], r["version"], r["action_index"]) for r in both["skills"]], [("skill_001", 1, 5), ("skill_001", 2, 6), ("skill_002", 1, 7)])
        self.assertEqual(old["library_id"], self.lib.library_id())
        src = self.lib.load_sources(load_manifest(os.path.join(self.root, "manifests", f"nonproduction_{old['manifest_hash']}.json")))
        self.assertEqual(src[0][2], fixtures.ALWAYS_UP)
        self.reg(variant(4), skill_id="skill_001")                                      # a later version does not change an older manifest
        self.assertEqual(self.lib.load_sources(old)[0][:2], ("skill_001", 1))
        with self.assertRaises(KeyError):
            self.lib.snapshot(["skill_001@v9"], allow_non_llm=True)
        with self.assertRaises(KeyError):
            self.lib.snapshot(["skill_001@v1", "skill_001@v1"], allow_non_llm=True)

    def test_manifests_without_identity_keep_their_hash_and_load(self):
        r = self.reg()
        rows = [{"action_index": 5, "skill_id": "skill_001", "version": 1, "sha256": r["sha256"], "name": "s", "origin": "fixture", "acceptance_mode": None, "profile": None}]
        legacy = make_manifest(rows)
        self.assertNotIn("library_id", legacy)
        self.assertEqual(make_manifest(rows)["manifest_hash"], legacy["manifest_hash"])
        self.assertEqual(self.lib.load_sources(legacy)[0][0], "skill_001")


class Predictive(Base):
    def setUp(self):
        super().setUp()
        from skillforge.predictive.language import compose
        from skillforge.predictive.library import PredictiveLibrary
        self.plib = PredictiveLibrary(os.path.join(self._tmp.name, "pred"))
        self.src = compose(PRED_SCORE)
        self.src2 = compose(PRED_SCORE.replace("pellets_eaten", "pellets_eaten + 1"))

    def test_reference_and_llm_versions(self):
        r1 = self.plib.register_reference("ref", "d", self.src, {"source_module": "x"})
        r2 = self.plib.register_reference("ref", "d2", self.src2, {}, skill_id=r1["skill_id"])
        self.assertEqual((r2["skill_id"], r2["version"], r2["lineage"]["parent"]["version"]), ("pred_001", 2, 1))
        with self.assertRaises(RegistrationError):                                     # a human reference's version is hand-written too
            self.plib.register(self.src, "ref", "d", OBJ, "a", report(self.src, mode="predictive_dev", protocol_hash="p"), {"provider": "ollama"}, "llm",
                               skill_id="pred_001")
        a = self.plib.register(self.src, "cap", "d", OBJ, "a", report(self.src, mode="predictive_ppo_relative", protocol_hash="q", evidence="confirmatory"),
                               {"provider": "ollama"}, "llm")
        self.assertEqual((a["acceptance"]["mode"], a["acceptance"]["evidence_level"]), ("predictive_ppo_relative", "confirmatory"))
        h = self.plib.register(self.src2, "cap", "d", OBJ, "a", report(self.src2, mode="predictive_ppo_relative", protocol_hash="q", evidence="confirmatory"),
                               {}, "human_refined", skill_id=a["skill_id"])
        self.assertEqual((h["origin"], h["version"], h["provenance"]["human_written"]), ("human_reference", 2, True))
        with self.assertRaises(RegistrationError):                                     # a name is a new capability only once
            self.plib.register(self.src2, "cap", "d", OBJ, "a", report(self.src2, mode="predictive_dev"), {"provider": "ollama"}, "llm")
        m, path = self.plib.snapshot(["pred_001@v1", "pred_002@v2"])
        self.assertTrue(os.path.basename(path).startswith("nonproduction_"))
        self.assertEqual([(r["skill_id"], r["version"]) for r in m["skills"]], [("pred_001", 1), ("pred_002", 2)])


class Concurrency(Base):
    def test_concurrent_registrations_get_distinct_ids_and_versions(self):
        errors = []

        def new(i):
            try:
                self.reg(variant(i), name=f"n{i}")
            except Exception as e:                                                      # noqa: BLE001 (collected for the assertion)
                errors.append(e)
        ts = [threading.Thread(target=new, args=(i,)) for i in range(8)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        self.assertEqual(errors, [])
        self.assertEqual(sorted(e["skill_id"] for e in self.lib.skills()), [f"skill_{i:03d}" for i in range(1, 9)])

        def version(i):
            try:
                self.reg(variant(100 + i), skill_id="skill_001")
            except Exception as e:                                                      # noqa: BLE001
                errors.append(e)
        ts = [threading.Thread(target=version, args=(i,)) for i in range(6)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        self.assertEqual(errors, [])
        self.assertEqual([v["version"] for v in self.lib.versions("skill_001")], list(range(1, 8)))
        self.assertFalse(os.path.exists(os.path.join(self.root, LOCK_FILE)))

    def test_a_stale_lock_is_reclaimed(self):
        os.makedirs(self.root, exist_ok=True)
        import socket
        with open(os.path.join(self.root, LOCK_FILE), "w") as f:
            json.dump({"pid": 2 ** 30 + 7, "host": socket.gethostname(), "time": 0}, f)       # no such process
        self.assertEqual(self.reg()["skill_id"], "skill_001")


class Recovery(Base):
    def test_recover_reports_then_removes_only_leftovers(self):
        self.reg()
        os.makedirs(self.lib.skill_dir("skill_001", 2))                                # an interrupted version registration
        os.makedirs(self.lib.skill_dir("skill_001", 1) + ".tmp123")
        os.makedirs(os.path.join(self.root, "skills", "skill_005", "v1"))              # an interrupted new-skill registration
        r = self.lib.recover()
        self.assertEqual((r["orphan_versions"], r["unindexed_skills"], r["clean"]), (["skill_001@v2"], ["skill_005"], False))
        self.assertTrue(os.path.isdir(self.lib.skill_dir("skill_001", 2)))
        r = self.lib.recover(apply=True)
        self.assertFalse(os.path.exists(self.lib.skill_dir("skill_001", 2)))
        self.assertFalse(os.path.exists(os.path.join(self.root, "skills", "skill_005")))
        self.assertEqual(self.lib.get("skill_001", 1)[1], fixtures.ALWAYS_UP)
        self.assertTrue(self.lib.recover()["clean"])


class Packages(Base):
    def setUp(self):
        super().setUp()
        self.reg(evaluation=report(fixtures.ALWAYS_UP, mode="global", protocol_hash="h1"))
        self.reg(fixtures.FIRST_NEIGHBOUR, skill_id="skill_001", evaluation=report(fixtures.FIRST_NEIGHBOUR, mode="global", protocol_hash="h1"))
        self.manifest = self.lib.snapshot(["skill_001@v1"], allow_non_llm=True)
        buf = io.BytesIO()
        self.pkg = portable.export_library(self.root, buf)
        self.data = buf.getvalue()
        self.dest = os.path.join(self._tmp.name, "imported")

    def test_round_trip_keeps_identity_and_bytes_and_quarantines(self):
        rec = portable.import_library(self.data, self.dest)
        self.assertEqual(rec["versions"], ["skill_001@v1", "skill_001@v2"])
        imp = Library(self.dest)
        self.assertEqual(imp.library_id(), self.lib.library_id())
        for v in (1, 2):
            for n in ("skill.py", "record.json"):
                self.assertEqual(open(os.path.join(imp.skill_dir("skill_001", v), n), "rb").read(),
                                 open(os.path.join(self.lib.skill_dir("skill_001", v), n), "rb").read())
        self.assertFalse(imp.usable("skill_001", 1)[0])
        with self.assertRaises(RegistrationError):
            imp.snapshot(allow_non_llm=True)
        m = load_manifest(os.path.join(self.dest, "manifests", f"nonproduction_{self.manifest['manifest_hash']}.json"))
        with self.assertRaises(RegistrationError):                                     # a manifest of unvalidated imports cannot be loaded for training
            imp.load_sources(m)
        with self.assertRaises(portable.PackageError):                                 # never overwrites
            portable.import_library(self.data, self.dest)

    def test_validation_needs_an_accepted_report_under_the_recorded_protocol(self):
        portable.import_library(self.data, self.dest)
        wrong = portable.validate_library(self.dest, lambda rec, src: report(src, mode="global", protocol_hash="OTHER"), keys=["skill_001@v1"])
        self.assertFalse(wrong["skill_001@v1"]["verified"])
        rejected = portable.validate_library(self.dest, lambda rec, src: report(src, mode="global", protocol_hash="h1", accepted=False), keys=["skill_001@v1"])
        self.assertFalse(rejected["skill_001@v1"]["verified"])
        ok = portable.validate_library(self.dest, lambda rec, src: report(src, mode="global", protocol_hash="h1"))
        self.assertTrue(all(r["verified"] for r in ok.values()))
        imp = Library(self.dest)
        self.assertTrue(imp.usable("skill_001", 2)[0])
        self.assertEqual(imp.load_sources(self.manifest)[0][2], fixtures.ALWAYS_UP)
        dest2 = Library(os.path.join(self._tmp.name, "mine"))
        self.reg(variant(7), name="mine", lib=dest2, evaluation=report(variant(7), mode="global", protocol_hash="h1"))
        a = portable.adopt(self.dest, "skill_001@v2", dest2.root)
        self.assertEqual((a["skill_id"], a["lineage"]["derivation"], a["lineage"]["imported_from"]),
                         ("skill_002", "imported", f"{self.lib.library_id()}/skill_001@v2"))
        b = portable.adopt(self.dest, "skill_001@v1", dest2.root, as_version_of="skill_001")
        self.assertEqual((b["skill_id"], b["version"]), ("skill_001", 2))

    def test_unvalidated_versions_cannot_be_adopted(self):
        portable.import_library(self.data, self.dest)
        with self.assertRaises(portable.PackageError):
            portable.adopt(self.dest, "skill_001@v1", os.path.join(self._tmp.name, "x"))

    def test_tampered_or_unsafe_packages_are_refused(self):
        def rewrite(change):
            src = zipfile.ZipFile(io.BytesIO(self.data))
            out = io.BytesIO()
            with zipfile.ZipFile(out, "w") as z:
                for i in src.infolist():
                    name, data = change(i.filename, src.read(i))
                    if name:
                        z.writestr(name, data)
            return out.getvalue()
        bad = [rewrite(lambda n, d: (n, d + b"\n# changed") if n == "skills/skill_001/v1/skill.py" else (n, d)),
               rewrite(lambda n, d: (("../evil.py" if n == "skills/skill_001/v1/skill.py" else n), d)),
               rewrite(lambda n, d: (None if n == "checksums.json" else n, d)),
               b"not a zip"]
        for i, data in enumerate(bad):
            with self.assertRaises(portable.PackageError, msg=str(i)):
                portable.read_package(data)
        self.assertFalse(os.path.exists(self.dest))


class RunManifestVerification(Base):
    def test_evaluation_refuses_a_different_manifest(self):
        from skillforge.evaluate import ManifestMismatch, verify_run_manifest
        self.reg()
        m = self.lib.snapshot(allow_non_llm=True)
        path = os.path.join(self.root, "manifests", f"nonproduction_{m['manifest_hash']}.json")
        run = os.path.join(self._tmp.name, "run")
        os.makedirs(run)
        cfg = {"hybrid": {"manifest": path, "library": self.root}}
        self.assertIsNone(verify_run_manifest(run, {}))
        self.assertEqual(verify_run_manifest(run, cfg), m["manifest_hash"])                # no meta.json: allowed (older runs), with a warning
        with open(os.path.join(run, "meta.json"), "w") as f:
            json.dump({"hybrid": {"manifest_hash": m["manifest_hash"]}}, f)
        self.assertEqual(verify_run_manifest(run, cfg), m["manifest_hash"])
        with open(os.path.join(run, "meta.json"), "w") as f:
            json.dump({"hybrid": {"manifest_hash": "0" * 64}}, f)
        with self.assertRaises(ManifestMismatch):
            verify_run_manifest(run, cfg)


class Configuration(unittest.TestCase):
    def test_single_step_protocol_and_refine_from_are_validated(self):
        from skillforge.discovery import config as dcfg
        cfg = dcfg.load("configs/discovery_predictive_ppo.toml")
        self.assertEqual((cfg["predictive"]["protocol"], cfg["evaluation"]["ppo_relative"]["commits"], cfg["discovery"]["runtime_repair"]),
                         ("ppo_single_step", [1], False))
        with self.assertRaises(dcfg.DiscoveryConfigError):
            dcfg.load("configs/discovery_predictive_ppo.toml", ["evaluation.ppo_relative.commits=[20]", "evaluation.ppo_relative.gate_commit=20"])
        with self.assertRaises(dcfg.DiscoveryConfigError):
            dcfg.load(None, ['predictive.protocol="ppo_single_step"'])                  # needs capability_kind = predictive
        with self.assertRaises(dcfg.DiscoveryConfigError):
            dcfg.load(None, ['discovery.refine_from="../x"'])
        base = dcfg.config_hash(dcfg.load(None))
        self.assertEqual(dcfg.config_hash(dcfg.load(None, ['discovery.refine_from=""'])), base)       # additive key at its default: hash unchanged
        self.assertNotEqual(dcfg.config_hash(dcfg.load(None, ['discovery.refine_from="skill_001@v1"'])), base)

    def test_api_wording_availability_not_override(self):
        from skillforge.discovery.knowledge import Knowledge
        live = Knowledge("K3", protocol="global", goal="speedrun").text("programmer")
        self.assertIn("A skill never takes control by itself", live)
        self.assertNotIn("takes over responsibility for that step", live)
        recorded = Knowledge("K1", protocol="global", goal="speedrun").text("programmer")
        self.assertIn("takes over responsibility for that step", recorded)          # recorded conditions keep the text they had


if __name__ == "__main__":
    unittest.main()
