"""Advanced curriculum: research knowledge (K3R, KP3R), the objective catalogue, origin classes (input_class) and the require_input_class firewall."""
import copy
import json
import os
import tempfile
import unittest

from skillforge.discovery import config as dcfg
from skillforge.discovery import knowledge, mock
from skillforge.discovery.cli import build_workflow
from skillforge.discovery.config import DiscoveryConfigError
from skillforge.discovery.llm import MockProvider
from skillforge.discovery.schemas import parse_objective
from skillforge.discovery.workflow import input_class, load_catalogue
from skillforge.skills.library import Library
from tests.helpers import fast_config, jload, needs_native

FLOORS = {"min_effect_floor": 0.3, "min_coverage_floor": 0.1}
CATALOGUE = os.path.join(dcfg.ROOT, "configs", "objectives", "catalogue")


def _entry(base, cid, **over):
    return dict(base, catalogue={"id": cid, "title": cid, "sources": ["S-test"], "statement": "objective only"}, **over)


def _write_catalogue(directory, entries):
    for name, entry in entries:
        with open(os.path.join(directory, name), "w", encoding="utf-8") as f:
            json.dump(entry, f)
    return directory


class _NoEvaluator:
    """build_workflow needs an evaluator; tests that never reach evaluation must not pay for building scenario sets."""
    def baseline_report(self):
        return {}


def _workflow(tmp, cfg, research=None, library=None):
    cfg["discovery"]["backend"] = "direct"
    return build_workflow(cfg, library or Library(tmp), MockProvider({k: list(v) for k, v in mock.SCRIPT.items()}), research, evaluator=_NoEvaluator())


class InputClassTests(unittest.TestCase):
    def test_every_combination(self):
        self.assertEqual(input_class(False, False), "autonomous")
        self.assertEqual(input_class(True, False), "human_objective")
        self.assertEqual(input_class(False, True), "research_guided")
        self.assertEqual(input_class(True, True), "human_objective_research_guided")
        self.assertEqual(set(dcfg.INPUT_CLASSES), {input_class(a, b) for a in (0, 1) for b in (0, 1)})

    def test_research_bundle_and_sources(self):
        kb = knowledge.load(fast_config(**{"discovery.knowledge": "K3R"}))
        self.assertTrue(kb.research)
        rec = kb.record()
        self.assertTrue(rec["research"])
        self.assertIn("S-szita-2007", rec["knowledge_sources"])
        self.assertEqual(rec["knowledge_sources"], sorted(set(rec["knowledge_sources"])))
        self.assertEqual(len(kb.research_sections()), 12)
        self.assertTrue(all(s.id.startswith("research.md#") for s in kb.research_sections()))

    def test_non_research_bundles_carry_no_research(self):
        for name in ("K0", "K1", "K1R", "K2", "K3", "KP", "KP3"):
            kb = knowledge.load(fast_config(**{"discovery.knowledge": name}))
            self.assertFalse(kb.research, name)
            self.assertEqual(kb.record()["knowledge_sources"], [], name)

    def test_research_text_reaches_only_research_bundles(self):
        k2 = knowledge.load(fast_config(**{"discovery.knowledge": "K2"}))
        k2r = knowledge.load(fast_config(**{"discovery.knowledge": "K3R"}))
        self.assertNotEqual(k2.record()["bundle_sha256"], k2r.record()["bundle_sha256"])


class ConfigTests(unittest.TestCase):
    def test_additive_keys_keep_the_config_hash(self):
        cfg = dcfg.resolve({})
        legacy = copy.deepcopy(cfg)
        for k in dcfg.ADDITIVE_DISCOVERY_DEFAULTS:
            legacy["discovery"].pop(k)
        self.assertEqual(dcfg.config_hash(cfg), dcfg.config_hash(legacy))
        self.assertNotEqual(dcfg.config_hash(cfg), dcfg.config_hash(dcfg.resolve({"discovery": {"require_input_class": "autonomous"}})))

    def test_validation(self):
        with self.assertRaises(DiscoveryConfigError):
            dcfg.resolve({"discovery": {"require_input_class": "mostly_autonomous"}})
        with tempfile.TemporaryDirectory() as empty, self.assertRaises(DiscoveryConfigError):
            dcfg.resolve({"discovery": {"objective_policy": "catalogue", "objective_catalogue": empty}})
        dcfg.resolve({"discovery": {"objective_policy": "catalogue"}})

    def test_shipped_catalogue_is_valid_and_names_no_algorithm(self):
        entries = load_catalogue(CATALOGUE)
        self.assertEqual([n for n, _ in entries], sorted(n for n, _ in entries))
        self.assertGreaterEqual(len(entries), 5)
        for name, entry in entries:
            parse_objective(json.dumps(entry), FLOORS)
            self.assertTrue(entry["catalogue"]["id"] and entry["catalogue"]["sources"], name)


class FirewallTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self._tmp.cleanup()

    def _refused(self, cfg, research=None, fixed=None):
        wf = _workflow(self._tmp.name, cfg, research)
        with self.assertRaises(DiscoveryConfigError):
            wf.run(fixed)
        self.assertFalse(os.path.exists(wf.run_dir))                  # refused before anything was written
        return wf

    def test_autonomous_arm_refuses_research_and_human_objectives(self):
        auto = {"discovery.require_input_class": "autonomous"}
        self.assertEqual(self._refused(fast_config(**auto, **{"discovery.knowledge": "K3R"})).input_class, "research_guided")
        self.assertEqual(self._refused(fast_config(**auto), research={"note": "x"}).input_class, "research_guided")
        self.assertEqual(self._refused(fast_config(**auto), fixed=mock.OBJECTIVE).input_class, "human_objective")
        self.assertEqual(self._refused(fast_config(**auto, **{"discovery.objective_policy": "catalogue"})).input_class, "human_objective")

    def test_research_arm_refuses_an_autonomous_run(self):
        wf = self._refused(fast_config(**{"discovery.require_input_class": "research_guided", "discovery.knowledge": "K2"}))
        self.assertEqual(wf.input_class, "autonomous")


class CatalogueQueueTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.cat = os.path.join(self._tmp.name, "cat")
        os.makedirs(self.cat)

    def tearDown(self):
        self._tmp.cleanup()

    def test_order_and_covered_signatures_are_skipped(self):
        a = _entry(mock.OBJECTIVE, "CAT-A")
        b = _entry(mock.OBJECTIVE, "CAT-B", name="flee", situation="danger_near", metric="danger_distance_gain")
        _write_catalogue(self.cat, [("02_b.json", b), ("01_a.json", a)])
        cfg = fast_config(**{"discovery.objective_policy": "catalogue", "discovery.objective_catalogue": self.cat,
                             "discovery.max_attempts_per_signature": 1})
        lib = Library(os.path.join(self._tmp.name, "lib"))
        wf = _workflow(self._tmp.name, cfg, library=lib)
        self.assertEqual([n for n, _ in wf._catalogue_queue()], ["01_a.json", "02_b.json"])
        lib.attempts = lambda: [{"signature": "any/pellet_distance_gain", "outcome": "rejected"}]   # A is exhausted in this library
        self.assertEqual([n for n, _ in wf._catalogue_queue()], ["02_b.json"])
        self.assertEqual([n for n, _ in wf.catalogue_skipped], ["01_a.json"])

    def test_invalid_entry_stops_the_run(self):
        _write_catalogue(self.cat, [("01_bad.json", _entry(mock.OBJECTIVE, "BAD", metric="not_a_metric"))])
        cfg = fast_config(**{"discovery.objective_policy": "catalogue", "discovery.objective_catalogue": self.cat})
        wf = _workflow(self._tmp.name, cfg)
        with self.assertRaises(DiscoveryConfigError):
            wf.run()


@needs_native
class CatalogueRunTests(unittest.TestCase):
    """One mocked end-to-end run from the catalogue: the curriculum agent is not asked, provenance names the class, sources and entry."""

    def test_catalogue_run_records_traceability(self):
        from tests.test_discovery import make_evaluator, run_workflow, script
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "cat"))
            cat = _write_catalogue(os.path.join(tmp, "cat"), [("01_a.json", _entry(mock.OBJECTIVE, "CAT-A"))])
            cfg = fast_config(**{"discovery.objective_policy": "catalogue", "discovery.objective_catalogue": cat,
                                 "discovery.knowledge": "K3R", "discovery.max_objectives": 3})
            wf, summary, lib, provider = run_workflow(os.path.join(tmp, "lib"), script(), cfg, evaluator=make_evaluator())
            self.assertNotIn("curriculum", provider._counts)
            self.assertEqual(len(summary["objectives"]), 1)                       # bounded by the catalogue, not by max_objectives
            run = jload(os.path.join(wf.run_dir, "run.json"))
            self.assertEqual((run["objective_source"], run["input_class"]), ("catalogue", "human_objective_research_guided"))
            self.assertIn("S-szita-2007", run["knowledge_sources"])
            self.assertEqual(run["objective_catalogue"]["queued"], ["01_a.json"])
            self.assertEqual(jload(os.path.join(wf.run_dir, "objectives", "0", "catalogue_entry.json"))["catalogue"]["id"], "CAT-A")
            self.assertEqual(summary["status"], "accepted")
            prov = lib.get(lib.skills()[0]["skill_id"])[0]["provenance"]
            self.assertEqual((prov["input_class"], prov["objective_catalogue_id"], prov["knowledge_bundle"]),
                             ("human_objective_research_guided", "CAT-A", "K3R"))
            self.assertNotEqual(prov["input_class"], "autonomous")            # a research-bundle skill is never labelled autonomous


if __name__ == "__main__":
    unittest.main()
