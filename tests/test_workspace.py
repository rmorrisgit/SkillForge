"""Developer workspace: the Discovery page backend (lab/discovery.py), hybrid PPO and saved configurations in the Experiments form,
and the page wiring. Nothing here trains, discovers or contacts an LLM."""
import json
import os
import re
import shutil
import tempfile
import unittest

from lab import discovery as D
from lab import server as S

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATIC = os.path.join(ROOT, "lab", "static")
OBJECTIVE = {"name": "chase_edible", "description": "step toward edible ghosts", "weakness": "few ghosts eaten",
             "situation": "frightened_present", "metric": "frightened_distance_gain", "min_effect": 0.5, "min_coverage": 0.2}


def base(**kw):
    return dict({"model": "qwen2.5-coder:7b", "knowledge": "K1", "search": "independent", "sampling_budget": 8, "shortlist": 2}, **kw)


class DiscoveryForm(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="_test_ws_", dir=ROOT)          # input files must be inside the checkout
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.evidence = os.path.relpath(os.path.join(self.tmp, "evidence.json"), ROOT).replace(os.sep, "/")
        self.research = os.path.relpath(os.path.join(self.tmp, "research.json"), ROOT).replace(os.sep, "/")
        for f in (self.evidence, self.research):
            with open(os.path.join(ROOT, f), "w") as fh:
                json.dump({"note": "test"}, fh)

    def test_autonomous_run_is_the_plain_discovery_command(self):
        p = D.build(base(mode="autonomous"))
        self.assertTrue(p["ok"], p["errors"])
        self.assertEqual(p["args"][:3], ["-m", "skillforge.discovery", "run"])
        self.assertNotIn("--research", p["args"])
        self.assertNotIn("--objective-file", p["args"])
        self.assertFalse(any("evidence" in s for s in p["sets"]))
        self.assertIn('llm.model="qwen2.5-coder:7b"', p["sets"])

    def test_inputs_of_other_modes_never_reach_an_autonomous_run(self):
        for extra in ({"research": self.research}, {"evidence": self.evidence}, {"objective_file": "configs/objectives/avoid_ghost_flee.json"},
                      {"objective": OBJECTIVE}):
            p = D.build(base(mode="autonomous", **extra))
            self.assertFalse(p["ok"], extra)
            self.assertTrue(any("does not take" in e for e in p["errors"]), p["errors"])

    def test_failure_driven_sets_evidence_and_policy(self):
        p = D.build(base(mode="failure", evidence=self.evidence))
        self.assertTrue(p["ok"], p["errors"])
        self.assertIn(f'discovery.evidence="{self.evidence}"', p["sets"])
        self.assertIn('discovery.objective_policy="evidence"', p["sets"])
        self.assertFalse(D.build(base(mode="failure"))["ok"])

    def test_knowledge_guided_passes_research(self):
        p = D.build(base(mode="knowledge", research=self.research))
        self.assertTrue(p["ok"], p["errors"])
        self.assertEqual(p["args"][-2:], ["--research", self.research])

    def test_human_objective_is_validated_by_the_discovery_schema(self):
        p = D.build(base(mode="human", objective=OBJECTIVE))
        self.assertTrue(p["ok"], p["errors"])
        self.assertEqual(p["args"][-2:], ["--objective-file", "runs/_lab/objectives/chase_edible.json"])
        self.assertEqual(p["objective_to_write"]["name"], "chase_edible")
        bad = D.build(base(mode="human", objective=dict(OBJECTIVE, situation="any", metric="danger_distance_gain")))
        self.assertFalse(bad["ok"])
        self.assertTrue(any("only meaningful" in e for e in bad["errors"]), bad["errors"])
        f = D.build(base(mode="human", objective_file="configs/objectives/avoid_ghost_flee.json"))
        self.assertTrue(f["ok"], f["errors"])
        self.assertIsNone(f["objective_to_write"])

    def test_paths_stay_inside_the_checkout_and_the_library_inside_runs(self):
        self.assertFalse(D.build(base(mode="failure", evidence="../x.json"))["ok"])
        self.assertFalse(D.build(base(mode="autonomous", library="configs/lib"))["ok"])
        self.assertFalse(D.build(base(mode="autonomous", library="C:/elsewhere"))["ok"])

    def test_budgets_and_optimisation_go_through_discovery_validation(self):
        p = D.build(base(mode="autonomous", knowledge="K1P", optimize_parameters=True, optimizer_total_evaluations=12))
        self.assertTrue(p["ok"], p["errors"])
        self.assertIn("discovery.optimize_parameters=true", p["sets"])
        self.assertIn("discovery.optimizer_total_evaluations=12", p["sets"])
        self.assertFalse(D.build(base(mode="autonomous", sampling_budget=0))["ok"])
        self.assertFalse(D.build(base(mode="autonomous", search="refine", optimize_parameters=True))["ok"])
        self.assertFalse(D.build(base(mode="autonomous", knowledge="K9"))["ok"])
        self.assertFalse(D.build(base(mode="autonomous", model=""))["ok"])

    def test_predictive_runs_start_from_the_predictive_configuration(self):
        p = D.build(base(mode="human", capability_type="predictive", knowledge="KP", objective_file="configs/objectives/avoid_ghost_flee.json"))
        if not D.native_snapshots():
            self.assertFalse(p["ok"])
            self.assertTrue(any("snapshot" in e for e in p["errors"]), p["errors"])
            return
        self.assertTrue(p["ok"], p["errors"])
        self.assertEqual(p["args"][3:5], ["--config", "configs/discovery_predictive.toml"])
        self.assertEqual(p["library"], "runs/predictive_llm_library")             # the preset's own predictive library, not the references'
        self.assertFalse(any(s.startswith("discovery.capability_kind") for s in p["sets"]))      # already in the preset
        self.assertTrue(any("KP" in w for w in D.build(base(mode="autonomous", capability_type="predictive", config="configs/discovery_predictive.toml"))["warnings"]))

    def test_discovered_capabilities_never_share_a_library_with_hand_written_ones(self):
        lib = os.path.join(self.tmp, "lib")
        os.makedirs(os.path.join(lib, "skills"))
        with open(os.path.join(lib, "library.json"), "w") as f:
            json.dump({"skills": [{"skill_id": "pred_001", "origin": "human_reference"}]}, f)
        rel = os.path.relpath(lib, ROOT).replace(os.sep, "/")
        p = D.build(base(mode="autonomous", library=rel))
        self.assertFalse(p["ok"])                                  # not under runs/, and hand-written: refused either way
        if os.path.isdir(os.path.join(ROOT, "runs", "exp_hybrid", "diagnostic_library")):     # a research-workspace library; absent on a fresh install
            with self.assertRaises(D.DiscoveryError):
                D.tool_plan({"tool": "references", "library": "runs/exp_hybrid/diagnostic_library"})

    def test_tool_plans_use_the_discovery_cli(self):
        r = D.tool_plan({"tool": "references", "library": "runs/_test_ws_refs_never_written"})
        self.assertEqual(r["args"][:3], ["-m", "skillforge.discovery", "predictive-references"])
        with self.assertRaises(D.DiscoveryError):
            D.tool_plan({"tool": "manifest", "library": "runs/no_such_library_here"})
        with self.assertRaises(D.DiscoveryError):
            D.tool_plan({"tool": "something_else"})

    def test_options_come_from_the_discovery_package(self):
        from skillforge.discovery import knowledge
        o = D.options(check_models=False)
        self.assertEqual(o["knowledge"], knowledge.bundle_names())
        self.assertEqual([m["key"] for m in o["modes"]], ["autonomous", "failure", "knowledge", "human", "catalogue", "combined"])
        self.assertIsNone(o["llm"])

    def test_evidence_plan(self):
        with self.assertRaises(D.DiscoveryError):
            D.evidence_plan({"run": "../x"})
        with self.assertRaises(D.DiscoveryError):
            D.evidence_plan({"run": "no_such_run_here"})


class Progress(unittest.TestCase):
    def test_progress_from_events_and_result(self):
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, True)
        with open(os.path.join(d, "run.json"), "w") as f:
            json.dump({"run_id": "r1", "config": {"discovery": {"search": "independent"}}, "objective_source": "fixed"}, f)
        events = [{"kind": "objective", "name": "o", "situation": "danger_near", "metric": "danger_distance_gain", "t": 0.1},
                  {"kind": "duplicate_candidate", "candidate": "0_s2", "t": 1},
                  {"kind": "malformed_response", "candidate": "0_s3", "problems": ["no code"], "t": 2},
                  {"kind": "evaluated", "candidate": "0_s1", "status": "rejected", "last_stage": "dev", "failed": ["coverage"], "t": 3}]
        with open(os.path.join(d, "events.jsonl"), "w") as f:
            f.write("\n".join(json.dumps(e) for e in events) + "\n")
        p = D.run_progress(d)
        self.assertEqual(p["stage"], "evaluating")
        self.assertFalse(p["finished"])
        self.assertEqual(p["counts"]["rejected"], 1)
        self.assertEqual(p["counts"]["code_duplicates"], 1)
        self.assertEqual(p["rejected"][0]["failed"], ["coverage"])
        with open(os.path.join(d, "events.jsonl"), "a") as f:
            f.write(json.dumps({"kind": "finished", "status": "rejected_budget_exhausted", "t": 4}) + "\n")
        with open(os.path.join(d, "result.json"), "w") as f:
            json.dump({"status": "rejected_budget_exhausted", "metrics": {"candidates_total": 3}, "objectives": [{"objective": {"name": "o"}, "status": "rejected"}]}, f)
        p = D.run_progress(d)
        self.assertEqual((p["stage"], p["status"], p["metrics"]["candidates_total"]), ("finished", "rejected_budget_exhausted", 3))
        self.assertEqual(p["accepted"], [])


class ExperimentsForm(unittest.TestCase):
    def setUp(self):
        self.runs = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.runs, True)
        lib = os.path.join(self.runs, "lib")
        os.makedirs(os.path.join(lib, "skills"))
        os.makedirs(os.path.join(lib, "manifests"))
        with open(os.path.join(lib, "library.json"), "w") as f:
            json.dump({"skills": {}}, f)
        self.hash = "ab" * 32
        with open(os.path.join(lib, "manifests", f"nonproduction_{self.hash}.json"), "w") as f:
            json.dump({"manifest_hash": self.hash, "production": False, "skills": [{"skill_id": "s1", "version": 1, "name": "flee"}]}, f)
        self.saved = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.saved, True)
        self.orig = (S.RUNS_DIR, S.SAVED_DIR)
        S.RUNS_DIR, S.SAVED_DIR = self.runs, self.saved
        self.addCleanup(lambda: setattr(S, "RUNS_DIR", self.orig[0]) or setattr(S, "SAVED_DIR", self.orig[1]))
        self.man = next(m["id"] for m in S.manifest_choices() if self.hash in m["id"])

    def spec(self, **kw):
        return dict({"objective": "speedrun", "timesteps": "100000", "seed": "2", "name": "ws_test_run", "weights": {}, "advanced": {}}, **kw)

    def test_standard_run_has_no_hybrid_settings(self):
        p = S.build_run(self.spec())
        self.assertEqual(p["experiment_type"], "standard_ppo")
        self.assertFalse(any(s.startswith("hybrid.") for s in p["sets"]))

    def test_non_production_manifest_needs_the_explicit_opt_in(self):
        p = S.build_run(self.spec(hybrid={"manifest": self.man}))
        self.assertFalse(p["ok"])
        self.assertTrue(any("not a production manifest" in e for e in p["errors"]))
        p = S.build_run(self.spec(hybrid={"manifest": self.man, "allow_non_production": True}))
        self.assertEqual(p["experiment_type"], "hybrid_ppo")
        self.assertIn('mask.mode="stationary"', p["sets"])
        self.assertIn("hybrid.allow_non_production=true", p["sets"])
        self.assertTrue(any(s.startswith("hybrid.manifest=") and self.hash in s for s in p["sets"]))
        self.assertFalse(any("allow_experimental" in s for s in p["sets"]))

    def test_saved_configuration_round_trips_to_the_same_command(self):
        spec = self.spec(advanced={"ppo.ent_coef": "0.02"}, weights={"life_loss": "-3"}, extra_sets="eval.freq=100000",
                         hybrid={"manifest": self.man, "allow_non_production": True})
        r = S.save_config({"name": "my_cfg", "description": "test", "spec": spec})
        self.assertEqual(r["config"]["format"], S.SAVED_FORMAT)
        self.assertNotIn("--name", r["config"]["command"])
        with self.assertRaises(S.ApiError):
            S.save_config({"name": "my_cfg", "spec": spec})                       # never overwritten silently
        S.save_config({"name": "my_cfg", "spec": spec, "overwrite": True})
        loaded = S.load_saved("my_cfg")["spec"]
        self.assertEqual(loaded["hybrid"], {"manifest": self.man, "allow_non_production": True})
        self.assertEqual(sorted(S.build_run(dict(loaded, name="x1"))["sets"]), sorted(S.build_run(dict(spec, name="x1"))["sets"]))
        self.assertEqual([c["name"] for c in S.saved_configs()], ["my_cfg"])
        with self.assertRaises(S.ApiError):
            S.load_saved("../etc")

    def test_skill_observation_options_survive_save_and_load(self):
        for extra in ("hybrid.skill_obs=true", "hybrid.skill_obs=true\nhybrid.skill_obs_outcomes=true", "hybrid.availability_only=true\nhybrid.skill_obs=true"):
            spec = self.spec(hybrid={"manifest": self.man, "allow_non_production": True}, extra_sets=extra)
            plan = S.build_run(dict(spec, name="x2"))
            self.assertTrue(plan["ok"], plan["errors"])
            S.save_config({"name": "obs_cfg", "spec": spec, "overwrite": True})
            loaded = S.load_saved("obs_cfg")["spec"]
            self.assertEqual(loaded["hybrid"], {"manifest": self.man, "allow_non_production": True})
            again = S.build_run(dict(loaded, name="x2"))
            self.assertEqual(sorted(again["sets"]), sorted(plan["sets"]))
            self.assertEqual(again["training_hash"], plan["training_hash"])             # loads as itself, not as a plain hybrid run

    def test_train_experiment_flag_uses_the_saved_configuration(self):
        from skillforge import config as C, train as T
        spec = self.spec(advanced={"ppo.ent_coef": "0.02"}, hybrid={"manifest": self.man, "allow_non_production": True}, extra_sets="hybrid.skill_obs=true")
        S.save_config({"name": "exp_cfg", "spec": spec, "overwrite": True})
        exp = T.load_experiment("exp_cfg", directory=self.saved)
        cfg = C.load_config(None, C.cli_sets(exp["sets"], exp["objective"], exp["timesteps"], exp["seed"]))
        self.assertEqual(cfg, S.build_run(dict(spec, name="x3"))["_config"])
        self.assertTrue(cfg["hybrid"]["skill_obs"])
        self.assertIn("--experiment", T.arg_parser().format_help())
        with self.assertRaises(ValueError):
            T.load_experiment("../etc", directory=self.saved)

    def test_a_saved_command_is_a_valid_cli_invocation_with_the_same_configuration(self):
        import shlex
        from skillforge import config as C, train as T
        for spec in (self.spec(advanced={"ppo.ent_coef": "0.02", "mask.mode": '"stationary"'}, weights={"life_loss": "-3"}),
                     self.spec(hybrid={"manifest": self.man, "allow_non_production": True}, extra_sets="eval.freq=100000")):
            doc = S.save_config({"name": "cli_check", "spec": spec, "overwrite": True})["config"]
            argv = shlex.split(doc["command"])
            self.assertEqual(argv[1:3], ["-m", "skillforge.train"])
            a = T.arg_parser().parse_args(argv[3:])                          # the CLI's own parser accepts it
            cli_cfg = C.load_config(a.config, C.cli_sets(a.sets, a.objective, a.timesteps, a.seed, a.noop_max, a.mask))
            plan = S.build_run(dict(spec, name="cli_check_run"))
            self.assertEqual(cli_cfg, plan["_config"])                          # the Lab validated exactly what the CLI will build


class CompareMetrics(unittest.TestCase):
    def test_unrecorded_values_stay_none_and_recorded_zeros_stay_zero(self):
        from lab import library as L
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, True)
        cfg = {"hybrid": {"manifest": "m.json", "library": "lib"}, "mask": {"mode": "stationary"}}
        with open(os.path.join(d, "hybrid_telemetry.json"), "w") as f:
            json.dump({"steps": 10, "skill_selection_rate": 0.0, "actions": [{"name": a, "chosen": 2} for a in "abcde"] +
                       [{"name": "s1", "chosen": 0, "chosen_rate": 0.0, "available_rate": 0.5}]}, f)
        m = L.run_metrics(d, cfg, None, {"wall_seconds": 12.5})
        self.assertEqual(m["experiment_type"], "hybrid_ppo")
        self.assertEqual(m["training"]["wall_seconds"], 12.5)
        self.assertIsNone(m["training"]["steps_per_second"])                       # not in the summary: not recorded
        t = m["capabilities"]["training"]
        self.assertEqual(t["selection_rate"], 0.0)
        self.assertIsNone(t["mean_interpreter_steps"])
        self.assertEqual(t["skills"], [{"name": "s1", "chosen": 0, "chosen_rate": 0.0, "available_rate": 0.5, "chosen_when_available": None}])
        self.assertIsNone(m["capabilities"]["evaluation"])
        std = L.run_metrics(None, {"mask": {"mode": "none"}}, None, None)
        self.assertEqual((std["experiment_type"], std["capabilities"]), ("standard_ppo", None))


class Sharing(unittest.TestCase):
    def test_portable_paths(self):
        from lab import library as L
        root = L.ROOT
        out = L.portable({"a": os.path.join(root, "runs", "x", "run.json"), "b": "C:\\Elsewhere\\secret\\file.json", "c": "/viewer/?mode=replay",
                          "d": "runs/relative.json", "e": [os.path.join(os.path.expanduser("~"), "notes.txt")]})
        self.assertEqual(out["a"], "runs/x/run.json")
        self.assertEqual(out["b"], "<outside the repository>/file.json")
        self.assertEqual((out["c"], out["d"]), ("/viewer/?mode=replay", "runs/relative.json"))
        self.assertEqual(out["e"], ["<outside the repository>/notes.txt"])

    def test_discovery_run_package_round_trip(self):
        import io
        from lab import skills as SK
        src = tempfile.mkdtemp()
        dst = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, src, True)
        self.addCleanup(shutil.rmtree, dst, True)
        run = os.path.join(src, "lib", "discovery", "r1")
        os.makedirs(os.path.join(run, "candidates", "0_s1"))
        with open(os.path.join(run, "run.json"), "w") as f:
            json.dump({"run_id": "r1", "library": os.path.join(src, "lib"), "config": {"discovery": {"capability_kind": "reactive"}}}, f)
        with open(os.path.join(run, "candidates", "0_s1", "candidate.json"), "w") as f:
            json.dump({"outcome": "rejected", "failed_requirements": ["coverage"]}, f)
        with open(os.path.join(run, "candidates", "0_s1", "skill.py"), "w") as f:
            f.write("def skill(state):\n    return 0\n")
        with open(os.path.join(run, "candidates", "0_s1", "notes.bin"), "wb") as f:
            f.write(b"\x00not a record")                                        # not a discovery record: never exported
        buf = io.BytesIO()
        SK.Catalogue(runs_dir=src).export_run("lib/discovery/r1", buf)
        res = SK.Catalogue(runs_dir=dst).import_run(buf.getvalue())
        self.assertEqual(res["run"], "runs/_library/discovery/r1")
        cat = SK.Catalogue(runs_dir=dst)
        cand = [e for e in cat.entries() if e["kind"] == "candidate"]
        self.assertEqual(len(cand), 1)
        self.assertFalse(cand[0]["production_eligible"])
        self.assertTrue(any("imported" in r for r in cand[0]["reasons"]))
        self.assertFalse(os.path.exists(os.path.join(dst, "_library", "discovery", "r1", "candidates", "0_s1", "notes.bin")))
        # a second import never overwrites; a package with an unexpected member is refused
        self.assertEqual(SK.Catalogue(runs_dir=dst).import_run(buf.getvalue())["run"], "runs/_library/discovery/r1-2")
        import zipfile
        bad = io.BytesIO()
        with zipfile.ZipFile(bad, "w") as z:
            z.writestr("manifest.json", json.dumps({"format": SK.FORMAT_RUN_PACKAGE, "files": {}}))
            z.writestr("run.json", "{}")
            z.writestr("../evil.py", "x")
        with self.assertRaises(SK.SkillError):
            SK.Catalogue(runs_dir=dst).import_run(bad.getvalue())


class LocalReplays(unittest.TestCase):
    def test_recordings_are_indexed_locally_and_freeze_promotes_them(self):
        from lab import library as L
        from skillforge import replay as R
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, True)
        R.add_to_index(d, "bundled.json", "B")
        R.add_to_index(d, "mine.json", "B", R.LOCAL_INDEX)              # titles stay unique across both lists
        self.assertEqual(R.read_index(d, R.LOCAL_INDEX)["replays"], [{"file": "mine.json", "title": "B (2)"}])
        self.assertTrue(L.promote_to_bundled(d, "mine.json"))
        self.assertEqual([e["file"] for e in R.read_index(d)["replays"]], ["bundled.json", "mine.json"])
        self.assertEqual(R.read_index(d, R.LOCAL_INDEX)["replays"], [])
        self.assertFalse(L.promote_to_bundled(d, "mine.json"))

    def test_the_repository_index_lists_only_the_curated_examples(self):
        d = os.path.join(ROOT, "pacman_gym", "web", "replays")
        idx = json.load(open(os.path.join(d, "index.json")))
        self.assertEqual(idx["format"], "skillforge-replay-index/1")
        for e in idx["replays"]:                                       # a curated example (possibly none) is a file next to the index
            self.assertTrue(os.path.isfile(os.path.join(d, e["file"])), e["file"])
        with open(os.path.join(ROOT, ".gitignore")) as f:
            self.assertIn("pacman_gym/web/replays/*.json", f.read())


class Queues(unittest.TestCase):
    def test_heavy_jobs_wait_for_each_other(self):
        self.assertTrue(S.TRAIN.heavy and S.DISCOVERY.heavy and S.EVALUATE.heavy)
        self.assertFalse(S.REPLAY.heavy)
        job = S.Job("train", "x", [], "cmd")
        job.status = "running"
        S.TRAIN.jobs.append(job)
        try:
            self.assertIs(S.heavy_running(exclude=S.DISCOVERY), job)
            self.assertIsNone(S.heavy_running(exclude=S.TRAIN))
            self.assertEqual(S.heavy_status()["running"]["kind"], "train")
        finally:
            S.TRAIN.jobs.remove(job)


class Pages(unittest.TestCase):
    def read(self, name):
        with open(os.path.join(STATIC, name), encoding="utf-8") as f:
            return f.read()

    def test_every_dom_id_the_discovery_script_uses_exists(self):
        html, js = self.read("discovery.html"), self.read("discovery.js")
        ids = set(re.findall(r'\$\("([A-Za-z0-9_-]+)"\)', js)) | set(re.findall(r'val\("([A-Za-z0-9_-]+)"\)', js))
        for i in sorted(ids):
            self.assertIn(f'id="{i}"', html, i)
        for i in re.findall(r'\$\("([A-Za-z0-9_-]+)"\)', self.read("livejobs.js")):          # the jobs monitor lives on the Runs page
            self.assertIn(f'id="{i}"', self.read("runs.html"), i)
        self.assertIn('<script src="livejobs.js"></script>', self.read("runs.html"))
        for i in ("ppo-type", "manifest", "allow-nonprod", "saved", "load-saved", "save-name", "save-desc", "save-config", "run-kind"):
            self.assertIn(f'id="{i}"', self.read("experiments.html"), i)

    def test_new_scripts_build_the_dom_without_html_strings(self):
        for name in ("discovery.js", "livejobs.js", "recorder.js"):
            src = self.read(name)
            for banned in ("innerHTML", "insertAdjacentHTML", "outerHTML", "document.write", "eval("):
                self.assertNotIn(banned, src, f"{name}: {banned}")

    def test_server_routes_exist(self):
        src = open(os.path.join(ROOT, "lab", "server.py"), encoding="utf-8").read()
        for route in ('head == "options"', 'head == "validate"', 'head == "queue"', 'head == "tool"', 'head == "tool-plan"', 'head == "runs"', 'head == "run"',
                      '("GET", "configs")', '("POST", "configs")'):
            self.assertIn(route, src)


if __name__ == "__main__":
    unittest.main()
