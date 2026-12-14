"""The Discovery page's form rules (lab/discovery.py): all six approaches, knowledge bundles and configurations that fit the capability type and the
approach, objective catalogues and objectives that fit the configuration's vocabulary, the frozen-protocol check, and that the generated command
carries exactly the chosen settings. Nothing is written, run or discovered; files are only read from the checkout."""
import hashlib
import json
import os
import shutil
import tempfile
import unittest
from unittest import mock

from lab import discovery as D

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# A frozen protocol file and a failure-evidence file for the form tests, written for this test run only (runs/ holds no such files on a fresh
# installation) and removed afterwards. The protocol's hash belongs to no configuration, so every use of it must be refused.
PROTOCOL_FIXTURE = f"runs/protocol_testfixture_{os.getpid()}.json"
EVIDENCE_FIXTURE = f"runs/_lab/evidence/evidence_testfixture_{os.getpid()}.json"


_CREATED_DIRS = []                       # folders setUpModule made (deepest last), removed again when empty so a fresh runs/ stays empty


def setUpModule():
    from tests.test_ppo_relative import fake_evidence
    for rel, doc in ((PROTOCOL_FIXTURE, {"protocol_hash": "0" * 16, "note": "test fixture"}), (EVIDENCE_FIXTURE, fake_evidence())):
        p = os.path.join(ROOT, *rel.split("/"))
        d, missing = os.path.dirname(p), []
        while not os.path.isdir(d):
            missing.append(d)
            d = os.path.dirname(d)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        _CREATED_DIRS.extend(reversed(missing))
        with open(p, "w", encoding="utf-8") as fh:
            json.dump(doc, fh)


def tearDownModule():
    for rel in (PROTOCOL_FIXTURE, EVIDENCE_FIXTURE):
        p = os.path.join(ROOT, *rel.split("/"))
        if os.path.exists(p):
            os.remove(p)
    for d in reversed(_CREATED_DIRS):
        if os.path.isdir(d) and not os.listdir(d):
            os.rmdir(d)
RESEARCH = "configs/research_findings.example.json"
REACTIVE_OBJECTIVE = "configs/objectives/avoid_ghost_flee.json"


def base(**kw):
    return dict({"model": "qwen2.5-coder:7b", "knowledge": "K1", "search": "independent", "sampling_budget": 6, "shortlist": 2, "capability_type": "reactive"}, **kw)


def sets_in_args(plan):
    args = plan["args"]
    return [args[i + 1] for i, a in enumerate(args) if a == "--set"]


class Options(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.o = D.options(check_models=False)

    def test_every_approach_and_configuration_is_offered_with_a_description(self):
        self.assertEqual([m["key"] for m in self.o["modes"]], ["autonomous", "failure", "knowledge", "human", "catalogue", "combined"])
        self.assertTrue(all(m["help"] for m in self.o["modes"]))
        files = {p["file"] for p in self.o["presets"]}
        on_disk = {f"configs/{n}" for n in os.listdir(os.path.join(ROOT, "configs")) if n.startswith("discovery") and n.endswith(".toml")}
        self.assertEqual(files, on_disk)
        for p in self.o["presets"]:
            self.assertIsNone(p["error"], p["file"])
            self.assertTrue(p["description"], p["file"])
        descs = [p["description"] for p in self.o["presets"]]
        self.assertEqual(len(set(descs)), len(descs))                         # the reactive presets no longer share one template label
        strategic = next(p for p in self.o["presets"] if p["file"].endswith("predictive_strategic.toml"))
        self.assertTrue(strategic["strategic_vocabulary"])
        self.assertEqual(strategic["acceptance"], "predictive_strategic")

    def test_bundles_carry_their_type_research_flag_and_help(self):
        info = self.o["knowledge_info"]
        self.assertEqual(set(info), set(self.o["knowledge"]))
        self.assertEqual({k for k, v in info.items() if v["capability_kind"] == "predictive"}, {"KP", "KP3", "KP3R", "KP4", "KP4R", "KP4C", "KP5"})
        self.assertEqual({k for k, v in info.items() if v["research"]}, {"K3R", "KP3R", "KP4R"})
        self.assertTrue(all(v["help"] for v in info.values()))

    def test_catalogues_and_objectives_state_their_vocabulary(self):
        cats = {c["dir"]: c["vocabulary"] for c in self.o["catalogues"]}
        self.assertEqual(cats.get("configs/objectives/catalogue"), "original")
        self.assertEqual(cats.get("configs/objectives/catalogue_strategic"), "strategic")
        flee = next(o for o in self.o["objectives"] if o["file"] == REACTIVE_OBJECTIVE)
        self.assertEqual(flee["vocabulary"], "original")
        self.assertIn(PROTOCOL_FIXTURE, D.options(check_models=False)["protocol_files"])


class EvidenceSource(unittest.TestCase):
    """The evidence list names each file's source policy (run and checkpoint), so the Model Library can list a model's evidence; older files keep working."""

    def test_source_run_and_checkpoint_are_listed(self):
        rel = f"runs/_lab/evidence/evidence_sourcetest_{os.getpid()}.json"
        p = os.path.join(ROOT, *rel.split("/"))
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump({"primary": "ppo", "games": 4, "seed": 1, "references": [{"name": "ppo", "run": "runs/some_run_s1", "checkpoint": 200000}]}, f)
        self.addCleanup(os.remove, p)
        rows = {r["file"]: r for r in D.evidence_files()}
        self.assertEqual(rows[rel]["source"], {"run": "some_run_s1", "checkpoint": 200000})
        self.assertEqual(rows[rel]["references"], ["runs/some_run_s1"])                       # the existing field is unchanged
        self.assertIsNone(rows[EVIDENCE_FIXTURE]["source"])                                     # a file without references: no source, still listed


class Build(unittest.TestCase):
    def ok(self, **kw):
        p = D.build(base(**kw))
        self.assertTrue(p["ok"], p["errors"])
        self.assertEqual(sets_in_args(p), p["sets"])                         # the command carries exactly the computed settings
        return p

    def refused(self, needle, **kw):
        p = D.build(base(**kw))
        self.assertFalse(p["ok"])
        self.assertTrue(any(needle in e for e in p["errors"]), p["errors"])
        return p

    def test_bundles_must_fit_the_capability_type(self):
        self.refused("for predictive capabilities", knowledge="KP", mode="autonomous")
        p = self.refused("for reactive capabilities", mode="autonomous", capability_type="predictive", config="configs/discovery_predictive.toml")
        self.assertTrue(any("KP" in w for w in p["warnings"]))

    def test_research_bundles_only_where_research_belongs(self):
        for mode, extra in (("autonomous", {}), ("failure", {"evidence": EVIDENCE_FIXTURE}), ("human", {"objective_file": REACTIVE_OBJECTIVE}),
                            ("catalogue", {"objective_catalogue": "configs/objectives/catalogue"})):
            self.refused("carries human gameplay research", mode=mode, knowledge="K3R", **extra)
        p = self.ok(mode="knowledge", knowledge="K3R", research=RESEARCH)
        self.assertEqual(p["args"][-2:], ["--research", RESEARCH])

    def test_catalogue_approach(self):
        p = self.ok(mode="catalogue", knowledge="K3", objective_catalogue="configs/objectives/catalogue_diverse", max_objectives=3)
        self.assertIn('discovery.objective_policy="catalogue"', p["sets"])
        self.assertIn('discovery.objective_catalogue="configs/objectives/catalogue_diverse"', p["sets"])
        self.assertIn("discovery.max_objectives=3", p["sets"])
        p = self.ok(mode="catalogue", objective_catalogue="configs/objectives/catalogue")      # the configured default: only the policy is set
        self.assertIn('discovery.objective_policy="catalogue"', p["sets"])
        self.assertFalse(any(s.startswith("discovery.objective_catalogue") for s in p["sets"]))
        self.refused("vocabulary", mode="catalogue", objective_catalogue="configs/objectives/catalogue_strategic")
        self.refused("objective catalogue", mode="catalogue")
        self.refused("folder under configs/objectives", mode="catalogue", objective_catalogue="configs")
        self.refused("does not take an objective catalogue", mode="autonomous", objective_catalogue="configs/objectives/catalogue")

    def test_combined_approach(self):
        p = self.ok(mode="combined", knowledge="K3R", objective_file=REACTIVE_OBJECTIVE)
        self.assertEqual(p["args"][-2:], ["--objective-file", REACTIVE_OBJECTIVE])
        self.assertNotIn("--research", p["args"])
        p = self.ok(mode="combined", knowledge="K3", objective_file=REACTIVE_OBJECTIVE, research=RESEARCH)
        self.assertIn("--research", p["args"])
        self.assertIn("--objective-file", p["args"])
        self.refused("needs human research", mode="combined", knowledge="K3", objective_file=REACTIVE_OBJECTIVE)
        self.refused("needs an objective", mode="combined", knowledge="K3R")
        self.refused("does not take research findings", mode="human", objective_file=REACTIVE_OBJECTIVE, research=RESEARCH)

    def test_objectives_must_fit_the_configuration_vocabulary(self):
        self.refused("vocabulary", mode="human", capability_type="predictive", config="configs/discovery_predictive_strategic.toml", knowledge="KP3",
                     objective_file=REACTIVE_OBJECTIVE)

    def test_objectives_per_run_runtime_repair_and_protocol_file(self):
        p = self.ok(mode="autonomous", max_objectives=2, runtime_repair=True)
        self.assertIn("discovery.max_objectives=2", p["sets"])
        self.assertIn("discovery.runtime_repair=true", p["sets"])
        p = self.ok(mode="human", objective_file=REACTIVE_OBJECTIVE, max_objectives=5)          # one fixed objective: not a setting of this approach
        self.assertFalse(any(s.startswith("discovery.max_objectives") for s in p["sets"]))
        self.refused("independent sampling", mode="autonomous", search="refine", max_revisions=1, proposals_per_revision=1, runtime_repair=True)
        self.refused("the run would be refused", mode="autonomous", config="configs/discovery_specialist.toml", protocol_file=PROTOCOL_FIXTURE)
        self.refused("reactive acceptance protocols", mode="autonomous", capability_type="predictive", config="configs/discovery_predictive.toml",
                     knowledge="KP", protocol_file=PROTOCOL_FIXTURE)

    def test_the_command_reflects_the_preset_and_every_choice(self):
        p = self.ok(mode="autonomous", config="configs/discovery_specialist.toml", knowledge="K3", backend="direct", sampling_budget=9, shortlist=3)
        self.assertEqual(p["args"][:5], ["-m", "skillforge.discovery", "run", "--config", "configs/discovery_specialist.toml"])
        for s in ('discovery.knowledge="K3"', 'discovery.backend="direct"', "discovery.sampling_budget=9", 'llm.model="qwen2.5-coder:7b"'):
            self.assertIn(s, p["sets"])
        d = self.ok(mode="autonomous")
        self.assertNotIn("--config", d["args"])                              # configs/discovery.toml is the CLI's default


class FormFieldsExist(unittest.TestCase):
    def test_every_budget_field_the_script_reads_has_an_input_on_the_page(self):
        """discovery.js reads and fills $(field.key) for every non-required budget field: a field without an element stops the whole form from loading."""
        import re
        html = open(os.path.join(ROOT, "lab", "static", "discovery.html"), encoding="utf-8").read()
        ids = set(re.findall(r'id="([A-Za-z0-9_-]+)"', html))
        missing = [f["key"] for f in D.BUDGET_FIELDS if not f.get("required") and f["key"] not in ids]
        self.assertEqual(missing, [])


class EvidenceWorkflowPages(unittest.TestCase):
    """Failure evidence is generated in the Model Library (Analyze weaknesses) with the existing Discovery endpoints and queue; Discovery only chooses a file."""

    def read(self, name):
        with open(os.path.join(ROOT, "lab", "static", name), encoding="utf-8") as f:
            return f.read()

    def test_generation_moved_to_the_model_library(self):
        disc_html, disc_js, lib = self.read("discovery.html"), self.read("discovery.js"), self.read("library.js")
        for gone in ('id="ev-run"', 'id="ev-queue"', 'id="evidence-build"'):
            self.assertNotIn(gone, disc_html)
        self.assertNotIn("discovery/tool-plan", disc_js)
        self.assertIn('id="evidence"', disc_html)                                             # the evidence file selector stays
        self.assertIn('href="/library.html"', disc_html)
        for needle in ("discovery/tool-plan", 'api("discovery/tool"', "Analyze weaknesses", "Open in Discovery", "/discovery.html?evidence="):
            self.assertIn(needle, lib)
        self.assertIn('get("evidence")', disc_js)                                             # ?evidence=<file> selects it
        self.assertIn("/library.html?id=", disc_js)                                           # old ?policy=<run> links forward to the Model Library
        for page in ("lab.js", "overview.js"):
            self.assertNotIn("/discovery.html?policy=", self.read(page), page)

    def test_knowledge_bundle_and_failure_evidence_cards(self):
        html = self.read("discovery.html")
        self.assertNotIn("Knowledge and evidence", html)
        self.assertNotIn("Discovery context", html)
        kb = html[html.index('id="sec-inputs"'):html.index('id="sec-evidence"')]
        ev = html[html.index('id="sec-evidence"'):html.index("<!-- ===== Search and agents")]
        self.assertIn('<section class="exp-sec" data-section="Knowledge bundle" id="sec-inputs">', html)
        self.assertIn('<select id="knowledge" aria-label="Knowledge bundle">', kb)              # no separate "Bundle" label
        self.assertIn('<details class="advanced" id="knowledge-box">', kb)                       # Bundle contents: collapsed (no open attribute)
        self.assertIn('id="research"', kb)
        # its own card, directly beneath, shown only for failure-driven discovery
        self.assertRegex(html, r'<section class="exp-sec mode-block" data-mode="failure" data-section="Failure evidence" id="sec-evidence" hidden>')
        for i in ('id="evidence"', 'id="evidence-missing"', 'id="evidence-view"', 'href="/library.html"'):
            self.assertIn(i, ev)
        self.assertNotIn("ev-queue", ev)                                                      # no generation controls on Discovery


class BundleWarningsAndNavigation(unittest.TestCase):
    """Bundle warnings follow what a bundle contains (bundles.toml), not its name; the navigation catalogue fits its own configuration."""

    def test_kp3r_and_kp4_are_not_warned_about_what_they_contain(self):
        for k in ("KP3R", "KP4", "KP4R", "KP4C", "KP3"):
            p = D.build(base(mode="autonomous" if not k.endswith("R") else "knowledge", capability_type="predictive", config="configs/discovery_predictive.toml",
                             knowledge=k, optimize_parameters=True, **({"research": RESEARCH} if k.endswith("R") else {})))
            joined = " ".join(p["warnings"])
            self.assertNotIn("does not describe the predictive reply format", joined, k)
            self.assertNotIn("does not describe them", joined, k)
        p = D.build(base(mode="autonomous", optimize_parameters=True))                     # K1 has no parameter section: the warning is still given
        self.assertTrue(any("does not describe them" in w for w in p["warnings"]), p["warnings"])
        self.assertTrue(D.bundle_content("KP4")["reliability"])
        self.assertFalse(D.bundle_content("KP3")["reliability"])

    def test_navigation_catalogue_fits_the_option_navigation_configuration(self):
        present = mock.patch.object(D, "reference_status", lambda r: {"kind": "reference_model", "name": r.get("name"), "path": r.get("run"),
                                                                     "pinned": bool(r.get("sha256")), "ok": True, "status": "present", "text": "present"})
        present.start()                                      # this test is about the vocabulary; the PPO references are tested in Prerequisites
        self.addCleanup(present.stop)
        cats = {c["dir"]: c for c in D.objective_catalogues()}
        self.assertEqual(cats["configs/objectives/catalogue_navigation"]["vocabulary"], "navigation")
        self.assertEqual(cats["configs/objectives/catalogue_navigation"]["files"], 6)
        p = D.build(base(mode="catalogue", capability_type="predictive", config="configs/discovery_predictive_option_nav.toml", knowledge="KP4",
                         objective_catalogue="configs/objectives/catalogue_navigation", max_objectives=6))
        self.assertTrue(p["ok"], p["errors"])
        p = D.build(base(mode="catalogue", capability_type="predictive", config="configs/discovery_predictive_option_nav.toml", knowledge="KP4",
                         objective_catalogue="configs/objectives/catalogue"))
        self.assertFalse(p["ok"])                                                            # a one-step catalogue does not fit the navigation protocol
        o = D.options(check_models=False)
        self.assertIn("pellet_reach_time_gain", o["navigation"]["metrics"])
        self.assertEqual(o["navigation"]["measures"]["empty_area_steps_reduction"]["measures"], "intended behaviour")
        nav = next(x for x in o["presets"] if x["file"].endswith("option_nav.toml"))
        self.assertEqual((nav["vocabulary"], nav["protocol"]["key"], nav["protocol"]["screen_only"]), ("navigation", "predictive_option_nav", True))
        self.assertEqual(nav["protocol"]["measured_durations"], [1, 5, 20])
        self.assertFalse(nav["strategic_vocabulary"])


class Prerequisites(unittest.TestCase):
    """What a discovery configuration needs beyond the checkout: pinned PPO references are checked by path and model hash, never substituted."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="sf_prereq_")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def run_dir(self, name, model=b"PK\x03\x04model"):
        d = os.path.join(self.tmp, name)
        os.makedirs(d)
        with open(os.path.join(d, "config.json"), "w") as f:
            json.dump({}, f)
        if model is not None:
            with open(os.path.join(d, "model.zip"), "wb") as f:
                f.write(model)
        return d

    def test_a_reference_is_present_missing_or_a_different_model(self):
        d = self.run_dir("ref")
        sha = hashlib.sha256(b"PK\x03\x04model").hexdigest()
        self.assertEqual(D.reference_status({"name": "a", "run": d})["status"], "present")
        self.assertEqual(D.reference_status({"name": "a", "run": d, "sha256": sha})["status"], "present")
        other = D.reference_status({"name": "a", "run": d, "sha256": "0" * 64})
        self.assertEqual((other["ok"], other["status"]), (False, "mismatch"))              # a retrained model under the same path is not used
        self.assertIn("never used in its place", other["text"])
        gone = D.reference_status({"name": "a", "run": os.path.join(self.tmp, "nowhere")})
        self.assertEqual((gone["ok"], gone["status"]), (False, "missing"))
        ck = D.reference_status({"name": "a", "run": d, "checkpoint": 200000})
        self.assertEqual(ck["status"], "missing")                                            # the pinned checkpoint, not the final model

    def test_presets_say_whether_they_can_run_and_how_to_satisfy_them(self):
        missing = lambda r: {"kind": "reference_model", "name": r.get("name"), "path": r.get("run"), "pinned": bool(r.get("sha256")),
                             "ok": False, "status": "missing", "text": "not on this machine"}
        with mock.patch.object(D, "reference_status", missing):
            p = {x["file"]: x["prerequisites"] for x in D.presets() if not x.get("error")}
        self.assertTrue(p["configs/discovery.toml"]["ready"])                                 # needs only the LLM
        self.assertTrue(p["configs/discovery_predictive.toml"]["ready"])
        ppo = p["configs/discovery_ppo_speedrun.toml"]
        self.assertEqual((ppo["ready"], ppo["status"]), (False, "legacy"))                   # pinned research protocol: identifiable, not substituted
        self.assertTrue(ppo["items"] and all(not i["ok"] for i in ppo["items"]))
        self.assertIn("Reference configurations", ppo["how"])                                 # points at the Lab's builder, never at editing the file
        self.assertTrue(any(l[1] == "/experiments.html" for l in ppo["links"]))
        self.assertTrue(any(l[1] == "/discovery.html#refcfg" for l in ppo["links"]))
        self.assertIn("failure", ppo["mode_inputs"])

    def test_a_configuration_with_missing_references_is_never_reported_as_ready(self):
        missing = lambda r: {"kind": "reference_model", "name": r.get("name"), "path": r.get("run"), "pinned": True, "ok": False,
                             "status": "missing", "text": "runs/x/model.zip is not on this machine"}
        with mock.patch.object(D, "reference_status", missing):
            p = D.build(base(mode="autonomous", config="configs/discovery_ppo_relative.toml"))
        self.assertFalse(p["ok"])
        self.assertTrue(any(e.startswith("PPO reference") for e in p["errors"]), p["errors"])
        self.assertFalse(p["prerequisites"]["ready"])
        ok = D.build(base(mode="autonomous"))                                                 # the controller-relative protocol needs no reference
        self.assertTrue(ok["ok"], ok["errors"])
        self.assertTrue(ok["prerequisites"]["ready"] and ok["prerequisites"]["items"] == [])

    def test_a_preset_backend_that_is_not_installed_is_never_queued(self):
        """configs/discovery.toml names the optional CrewAI backend: without it the form uses the direct backend (and says so); asking for CrewAI is refused."""
        with mock.patch.object(D, "crewai_available", return_value=False):
            p = D.build(base(mode="autonomous"))
            self.assertTrue(p["ok"], p["errors"])
            self.assertIn('discovery.backend="direct"', p["sets"])
            self.assertTrue(any("not installed" in w for w in p["warnings"]), p["warnings"])
            q = D.build(base(mode="autonomous", backend="crewai"))
            self.assertFalse(q["ok"])
            self.assertTrue(any("CrewAI backend is not installed" in e for e in q["errors"]), q["errors"])
            self.assertFalse(D.options(check_models=False)["backend_available"]["crewai"])
        with mock.patch.object(D, "crewai_available", return_value=True):
            p = D.build(base(mode="autonomous"))
            self.assertFalse(any(s.startswith("discovery.backend=") for s in p["sets"]))     # the preset's own backend stands


def run_config(plan):
    """The configuration the queued command would run with: its --config and --set arguments through dcfg.load, exactly as
    skillforge.discovery.cli._load does (the CLI is not started)."""
    from skillforge.discovery import config as dcfg
    args = plan["args"]
    config = args[args.index("--config") + 1] if "--config" in args else None
    return dcfg.load(os.path.join(ROOT, config) if config else None, sets_in_args(plan))


class Budgets(unittest.TestCase):
    """Search budgets on the Discovery page: every one reaches the run's configuration, the presets, the backend's own minimums, the estimate."""

    def ok(self, **kw):
        p = D.build(base(**kw))
        self.assertTrue(p["ok"], p["errors"])
        self.assertEqual(sets_in_args(p), p["sets"])
        return p

    def test_options_offer_every_budget_with_its_configured_value_and_the_presets(self):
        from skillforge.discovery import config as dcfg
        o = D.options(check_models=False)
        keys = {f["key"] for f in o["budget_fields"]}
        self.assertTrue({"sampling_budget", "shortlist", "max_revisions", "proposals_per_revision", "duplicate_retries", "max_programmer_calls",
                         "format_retries", "objective_retries", "critic_mode", "critic_reviews_accepted", "optimizer_total_evaluations",
                         "optimizer_max_evaluations", "optimizer_grid", "explore_top_k", "max_tokens", "num_ctx"} <= keys)
        for f in o["budget_fields"]:
            self.assertIsNotNone(D._cfg_value(dcfg.DEFAULTS, f["setting"]), f["setting"])          # a real configuration key
        for p in o["presets"]:
            cfg = dcfg.load(os.path.join(ROOT, p["file"]), [])
            for f in D.BUDGET_FIELDS:
                self.assertEqual(p["defaults"][f["key"]], D._cfg_value(cfg, f["path"]), (p["file"], f["key"]))
        self.assertEqual(set(o["budget_presets"]), {"quick", "extended", "deep"})
        for name, preset in o["budget_presets"].items():
            for search in ("independent", "refine"):
                for k, v in preset[search].items():
                    self.assertIn(k, keys, (name, k))
        for k, v in {**D.BUDGET_PRESETS["extended"]["independent"], **D.BUDGET_PRESETS["extended"]["refine"]}.items():
            self.assertEqual(dcfg.DEFAULTS["discovery"][k], v, k)                                    # Extended is the package default
        q, e, dp = (D.BUDGET_PRESETS[n] for n in ("quick", "extended", "deep"))
        for search in ("independent", "refine"):
            for k in q[search]:
                self.assertLessEqual(q[search][k], e[search][k], k)
                self.assertLessEqual(e[search][k], dp[search][k], k)

    def test_every_independent_budget_reaches_the_run_configuration(self):
        p = self.ok(mode="autonomous", knowledge="K1P", sampling_budget=11, shortlist=4, optimize_parameters=True, optimizer_total_evaluations=13,
                    optimizer_max_evaluations=5, optimizer_grid=7, format_retries=4, objective_retries=5, critic_mode="none",
                    critic_reviews_accepted=False, max_tokens=3000, num_ctx=16384, runtime_repair=True)
        cfg = run_config(p)
        d = cfg["discovery"]
        for k, v in {"sampling_budget": 11, "shortlist": 4, "optimize_parameters": True, "optimizer_total_evaluations": 13, "optimizer_max_evaluations": 5,
                     "optimizer_grid": 7, "format_retries": 4, "objective_retries": 5, "critic_mode": "none", "critic_reviews_accepted": False,
                     "runtime_repair": True, "search": "independent"}.items():
            self.assertEqual(d[k], v, k)
        self.assertEqual((cfg["llm"]["max_tokens"], cfg["llm"]["num_ctx"]), (3000, 16384))

    def test_every_refinement_budget_reaches_the_run_configuration(self):
        p = self.ok(mode="autonomous", search="refine", max_revisions=5, proposals_per_revision=3, duplicate_retries=2, max_programmer_calls=17,
                    format_retries=1, critic_mode="llm", critic_reviews_accepted=False)
        d = run_config(p)["discovery"]
        for k, v in {"search": "refine", "max_revisions": 5, "proposals_per_revision": 3, "duplicate_retries": 2, "max_programmer_calls": 17,
                     "format_retries": 1, "critic_mode": "llm", "critic_reviews_accepted": False}.items():
            self.assertEqual(d[k], v, k)
        p = self.ok(mode="failure", evidence=EVIDENCE_FIXTURE, explore_top_k=6)
        self.assertEqual(run_config(p)["discovery"]["explore_top_k"], 6)

    def test_settings_that_do_not_apply_are_not_sent(self):
        p = self.ok(mode="autonomous", duplicate_retries=4, max_programmer_calls=9, explore_top_k=9, optimizer_grid=9)   # independent, no optimisation
        self.assertFalse(any(s.split("=")[0] in ("discovery.duplicate_retries", "discovery.max_programmer_calls", "discovery.explore_top_k",
                                                 "discovery.optimizer_grid") for s in p["sets"]), p["sets"])
        p = self.ok(mode="human", objective_file=REACTIVE_OBJECTIVE, objective_retries=9)                             # no curriculum agent
        self.assertFalse(any(s.startswith("discovery.objective_retries") for s in p["sets"]))
        legacy = self.ok(mode="autonomous")                                  # a spec without the newer fields: the command of a job queued before them
        paths = {f["path"] for f in D.BUDGET_FIELDS if not f.get("required")}
        self.assertFalse(any(s.split("=")[0] in paths for s in legacy["sets"]), legacy["sets"])

    def test_only_the_backends_minimums_and_no_maximum(self):
        p = self.ok(mode="autonomous", sampling_budget=100000, shortlist=5000, max_tokens=-1, format_retries=0)
        self.assertEqual(run_config(p)["discovery"]["sampling_budget"], 100000)
        for kw, needle in (({"format_retries": -1}, "format retries must be >= 0"), ({"max_tokens": -3}, "reply token limit must be >= -2"),
                           ({"num_ctx": 0}, "context length must be >= 1"), ({"critic_mode": "loud"}, "critic reviews must be one of llm, none"),
                           ({"objective_retries": "2.5"}, "objective retries must be a whole number"),
                           ({"search": "refine", "max_revisions": 1, "proposals_per_revision": 1, "max_programmer_calls": -1}, "programmer call cap must be >= 0")):
            p = D.build(base(mode="autonomous", **kw))
            self.assertFalse(p["ok"])
            self.assertTrue(any(needle in e for e in p["errors"]), (kw, p["errors"]))

    def test_estimate_follows_the_search_loops(self):
        # refinement: rounds = 1 + 3; programmer calls <= rounds * proposals * (1 + duplicate retries) * (1 + format retries) = 4 * 1 * 2 * 3
        b = self.ok(mode="autonomous", search="refine", max_revisions=3, proposals_per_revision=1, duplicate_retries=1, max_programmer_calls=0,
                    format_retries=2, objective_retries=3, critic_mode="llm", critic_reviews_accepted=True, max_objectives=2)["budget"]
        self.assertEqual((b["revision_rounds"], b["proposals_per_round"], b["objectives"]), (4, 1, 2))
        self.assertEqual(b["per_objective"], {"curriculum_calls": 4, "programmer_calls": 24, "critic_calls": 12, "llm_calls": 40, "candidates": 8,
                                              "full_evaluations": 4, "optimizer_evaluations": 0})
        self.assertEqual(b["total"]["llm_calls"], 80)
        self.assertEqual(b["repairs"], {"format_retries": 2, "duplicate_retries": 1, "objective_retries": 3, "runtime_repair": False})
        b = self.ok(mode="autonomous", search="refine", max_revisions=3, proposals_per_revision=1, duplicate_retries=1, max_programmer_calls=10,
                    format_retries=2, critic_mode="none")["budget"]
        self.assertEqual((b["per_objective"]["programmer_calls"], b["per_objective"]["critic_calls"], b["per_objective"]["full_evaluations"]), (10, 0, 4))
        # independent: sampling_budget counts calls; shortlist full evaluations; optimiser min(total, shortlist * per candidate); one advisory review
        b = self.ok(mode="human", objective_file=REACTIVE_OBJECTIVE, knowledge="K1P", sampling_budget=6, shortlist=2, optimize_parameters=True,
                    optimizer_total_evaluations=20, optimizer_max_evaluations=4, format_retries=2, critic_mode="llm", critic_reviews_accepted=True,
                    runtime_repair=True, max_tokens=1000)["budget"]
        self.assertEqual(b["objectives"], 1)
        self.assertEqual(b["per_objective"], {"curriculum_calls": 0, "programmer_calls": 6, "critic_calls": 3, "llm_calls": 9, "candidates": 6,
                                              "full_evaluations": 2, "optimizer_evaluations": 8})
        self.assertEqual((b["shortlist"], b["repairs"]["runtime_repair"], b["repairs"]["objective_retries"], b["max_tokens"]), (2, True, None, 1000))
        cat = os.path.join(ROOT, "configs", "objectives", "catalogue_diverse")
        n = len([f for f in os.listdir(cat) if f.endswith(".json")])
        b = self.ok(mode="catalogue", knowledge="K3", objective_catalogue="configs/objectives/catalogue_diverse", max_objectives=n + 50)["budget"]
        self.assertEqual(b["objectives"], n)                                 # at most the catalogue's objectives


if __name__ == "__main__":
    unittest.main()
