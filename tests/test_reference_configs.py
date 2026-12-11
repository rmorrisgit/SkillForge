"""PPO-relative configurations from your own reference models (lab/reference_configs.py; Discovery page, Reference configurations).

Everything runs in a temporary workspace: copies of the shipped protocol templates, two tiny trained reference policies
(tests/reference_fixtures.py), an imported copy of one, and a Hybrid model that must never be offered as a reference. The checkout's
configs/ and runs/ are never written. Freezing runs the discovery CLI's own protocol command."""
import hashlib
import json
import os
import re
import shutil
import tempfile
import tomllib
import unittest

from lab import discovery as D
from lab import reference_configs as RC

ROOT = D.ROOT
TEMPLATES = ("discovery_ppo_relative.toml", "discovery_ppo_speedrun.toml", "discovery_predictive_ppo.toml", "discovery.toml")
WS = None
BEFORE = {}


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def setUpModule():
    global WS
    from tests import reference_fixtures as RF
    WS = tempfile.mkdtemp(prefix="sf_refcfg_ws_")
    os.makedirs(os.path.join(WS, "configs"))
    for t in TEMPLATES:
        shutil.copy(os.path.join(ROOT, "configs", t), os.path.join(WS, "configs", t))
        BEFORE[t] = sha(os.path.join(WS, "configs", t))
    refs = {r["name"]: r["run"] for r in RF.references()}
    for name, run in refs.items():
        shutil.copytree(run, os.path.join(WS, "runs", f"team_{name}"))
    shutil.copytree(refs["speedrun_ppo"], os.path.join(WS, "runs", "_library", "imported", "imp_speedrun"))
    shutil.copytree(refs["speedrun_ppo"], os.path.join(WS, "runs", "team_changed"))
    hy = os.path.join(WS, "runs", "hybrid_x")                     # classified from config.json and meta.json only
    shutil.copytree(refs["score_ppo"], hy)
    with open(os.path.join(hy, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    cfg["hybrid"] = dict(cfg.get("hybrid") or {}, manifest="m.json", library="lib")
    with open(os.path.join(hy, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f)
    with open(os.path.join(hy, "meta.json"), "w", encoding="utf-8") as f:
        json.dump({"hybrid": {"manifest_hash": "ab" * 32, "skills": [{"skill_id": "s1"}]}}, f)


def tearDownModule():
    shutil.rmtree(WS, ignore_errors=True)


def two_refs():
    return [{"name": "score_ppo", "run": "runs/team_score_ppo"}, {"name": "speedrun_ppo", "run": "runs/team_speedrun_ppo"}]


def body(name, template="configs/discovery_ppo_relative.toml", references=None, **kw):
    return dict({"template": template, "name": name, "references": two_refs() if references is None else references}, **kw)


class OverviewTests(unittest.TestCase):
    def test_templates_are_the_shipped_reference_protocols_and_only_standard_ppo_models_are_offered(self):
        ov = RC.overview(WS)
        tpl = {t["file"]: t for t in ov["templates"]}
        self.assertEqual(set(tpl), {"configs/discovery_ppo_relative.toml", "configs/discovery_ppo_speedrun.toml", "configs/discovery_predictive_ppo.toml"})
        self.assertTrue(tpl["configs/discovery_ppo_relative.toml"]["freezable"])
        self.assertFalse(tpl["configs/discovery_predictive_ppo.toml"]["freezable"])
        self.assertEqual([s["name"] for s in tpl["configs/discovery_ppo_relative.toml"]["slots"]], ["score_ppo", "speedrun_ppo"])
        self.assertTrue(tpl["configs/discovery_ppo_relative.toml"]["slots"][0]["primary"])
        cands = {c["run"]: c for c in ov["candidates"]}
        for run in ("runs/team_score_ppo", "runs/team_speedrun_ppo", "runs/_library/imported/imp_speedrun"):
            self.assertTrue(cands[run]["compatible"], run)
        self.assertEqual(cands["runs/_library/imported/imp_speedrun"]["source"], "imported")
        self.assertFalse(cands["runs/hybrid_x"]["compatible"])
        self.assertIn("Hybrid", cands["runs/hybrid_x"]["reason"])
        self.assertEqual(ov["naming"]["config"], "configs/discovery_user_<name>.toml")


class PlanTests(unittest.TestCase):
    def test_a_plan_pins_each_model_by_sha256_and_changes_only_the_references_and_the_evidence(self):
        p = RC.plan(body("t_plan"), WS)
        self.assertTrue(p["ok"], p["errors"])
        self.assertEqual(p["file"], "configs/discovery_user_t_plan.toml")
        for r in p["references"]:                                                  # outside the checkout the runs are written absolute
            self.assertEqual(r["sha256"], sha(os.path.join(r["run"], "model.zip")))
        self.assertFalse(os.path.exists(os.path.join(WS, "configs", "discovery_user_t_plan.toml")))      # a plan writes nothing
        got = tomllib.loads(p["text"])
        with open(os.path.join(WS, "configs", "discovery_ppo_relative.toml"), "rb") as f:
            tpl = tomllib.load(f)
        refs = got["evaluation"]["ppo_relative"].pop("references")
        tpl["evaluation"]["ppo_relative"].pop("references")
        self.assertEqual(got["acceptance"], tpl["acceptance"])                     # thresholds untouched
        self.assertEqual(got["evaluation"], tpl["evaluation"])                     # evaluation settings untouched
        self.assertEqual([r["name"] for r in refs], ["score_ppo", "speedrun_ppo"])
        self.assertTrue(all(re.fullmatch(r"[0-9a-f]{64}", r["sha256"]) for r in refs))
        self.assertEqual((got["discovery"]["evidence"], got["discovery"]["objective_policy"]), ("", "free"))
        self.assertNotEqual(p["protocol_hash"], p["template_protocol_hash"])          # a new protocol, never the template's frozen hash
        self.assertTrue(p["text"].startswith("# "))
        self.assertIn(RC.MARKER, p["text"])

    def test_a_plan_refuses_names_templates_and_models_that_do_not_fit(self):
        cases = {
            "name": body("Bad Name"), "path": body("../x"), "empty": body(""),
            "template": body("t_x", template="configs/discovery.toml"),
            "hybrid": body("t_x", references=[{"name": "score_ppo", "run": "runs/hybrid_x"}]),
            "duplicate": body("t_x", references=[{"name": "score_ppo", "run": "runs/team_score_ppo"}, {"name": "speedrun_ppo", "run": "runs/team_score_ppo"}]),
            "primary": body("t_x", references=[{"name": "speedrun_ppo", "run": "runs/team_speedrun_ppo"}]),
            "unknown run": body("t_x", references=[{"name": "score_ppo", "run": "runs/nothing_here"}]),
            "unknown slot": body("t_x", references=two_refs() + [{"name": "other_ppo", "run": "runs/team_changed"}]),
        }
        for what, b in cases.items():
            p = RC.plan(b, WS)
            self.assertFalse(p["ok"], what)
            self.assertTrue(p["errors"], what)

    def test_leaving_out_a_secondary_reference_is_allowed_and_said(self):
        p = RC.plan(body("t_partial", template="configs/discovery_ppo_speedrun.toml",
                         references=[{"name": "speedrun_ppo", "run": "runs/team_speedrun_ppo"}]), WS)
        self.assertTrue(p["ok"], p["errors"])
        self.assertTrue(any("left out" in w for w in p["warnings"]))
        self.assertEqual(len(tomllib.loads(p["text"])["evaluation"]["ppo_relative"]["references"]), 1)


class SaveTests(unittest.TestCase):
    def test_save_freezes_with_the_discovery_cli_and_never_overwrites(self):
        planned = RC.plan(body("t_frozen"), WS)
        r = RC.save(body("t_frozen", freeze=True), WS)
        cfg_path = os.path.join(WS, "configs", "discovery_user_t_frozen.toml")
        proto = os.path.join(WS, "runs", "protocol_user_t_frozen.json")
        self.assertEqual(r["saved"], "configs/discovery_user_t_frozen.toml")
        self.assertTrue(r["frozen"]["ok"], r["frozen"])
        self.assertEqual(r["frozen"]["protocol_hash"], planned["protocol_hash"])
        with open(proto, encoding="utf-8") as f:
            doc = json.load(f)
        self.assertEqual(doc["protocol_hash"], planned["protocol_hash"])
        self.assertEqual([x["model_sha256"] for x in doc["references"]], [x["sha256"] for x in planned["references"]])
        self.assertTrue(D.prerequisites(D._dcfg().load(cfg_path, []))["ready"])
        before_cfg, before_proto = sha(cfg_path), sha(proto)
        with self.assertRaises(RC.RefConfigError) as cm:                           # the same name again: refused, nothing changes
            RC.save(body("t_frozen", freeze=True), WS)
        self.assertEqual(cm.exception.status, 409)
        with self.assertRaises(RC.RefConfigError) as cm:
            RC.freeze({"config": "configs/discovery_user_t_frozen.toml"}, WS)
        self.assertEqual(cm.exception.status, 409)
        self.assertEqual((sha(cfg_path), sha(proto)), (before_cfg, before_proto))
        ov = RC.overview(WS)
        row = next(c for c in ov["configs"] if c["name"] == "t_frozen")
        self.assertEqual((row["frozen"], row["template"], row["lab_created"], row["ready"]), ("frozen", "configs/discovery_ppo_relative.toml", True, True))
        frozen = next(f for f in ov["frozen"] if f["file"] == "runs/protocol_user_t_frozen.json")
        self.assertTrue(frozen["created_here"])
        self.assertIn("configs/discovery_user_t_frozen.toml", frozen["matches"])
        self.assertNotIn("configs/discovery_user_t_frozen.toml", [t["file"] for t in ov["templates"]])   # yours is never listed as a template
        for t in TEMPLATES:
            self.assertEqual(sha(os.path.join(WS, "configs", t)), BEFORE[t], t)   # templates are never written

    def test_save_then_freeze_later(self):
        r = RC.save(body("t_later"), WS)
        self.assertIsNone(r["frozen"])
        row = next(c for c in RC.user_configs(WS) if c["name"] == "t_later")
        self.assertEqual(row["frozen"], "not_frozen")
        f = RC.freeze({"config": row["file"]}, WS)
        self.assertTrue(f["ok"], f)
        self.assertEqual(next(c for c in RC.user_configs(WS) if c["name"] == "t_later")["frozen"], "frozen")

    def test_a_predictive_template_is_saved_but_its_protocol_is_not_frozen(self):
        r = RC.save(body("t_pred", template="configs/discovery_predictive_ppo.toml", freeze=True,
                         references=[{"name": "speedrun_ppo", "run": "runs/_library/imported/imp_speedrun"}]), WS)
        self.assertTrue(r["frozen"]["skipped"])
        self.assertFalse(os.path.exists(os.path.join(WS, "runs", "protocol_user_t_pred.json")))
        with self.assertRaises(RC.RefConfigError):
            RC.freeze({"config": r["saved"]}, WS)

    def test_a_changed_model_is_reported_and_never_used_in_its_place(self):
        RC.save(body("t_changed", template="configs/discovery_ppo_speedrun.toml", references=[{"name": "speedrun_ppo", "run": "runs/team_changed"}]), WS)
        with open(os.path.join(WS, "runs", "team_changed", "model.zip"), "ab") as f:
            f.write(b"changed")
        row = next(c for c in RC.user_configs(WS) if c["name"] == "t_changed")
        self.assertFalse(row["ready"])
        self.assertEqual(row["references"][0]["status"], "mismatch")
        with self.assertRaises(RC.RefConfigError):
            RC.freeze({"config": row["file"]}, WS)
        self.assertFalse(os.path.exists(os.path.join(WS, "runs", "protocol_user_t_changed.json")))

    def test_only_your_configurations_are_frozen_from_the_lab(self):
        with self.assertRaises(RC.RefConfigError):
            RC.freeze({"config": "configs/discovery_ppo_relative.toml"}, WS)


class PageTests(unittest.TestCase):
    def read(self, name):
        with open(os.path.join(ROOT, "lab", "static", name), encoding="utf-8") as f:
            return f.read()

    def test_every_dom_id_the_script_uses_exists_and_no_html_strings(self):
        html, js = self.read("discovery.html"), self.read("refconfigs.js")
        self.assertIn('<script src="refconfigs.js"></script>', html)
        ids = set(re.findall(r'id="([A-Za-z0-9_-]+)"', html))
        for i in sorted(set(re.findall(r'\$\("([A-Za-z0-9_-]+)"\)', js))):
            self.assertIn(i, ids, i)
        for banned in ("innerHTML", "insertAdjacentHTML", "outerHTML", "document.write", "eval("):
            self.assertNotIn(banned, js)
        self.assertIn("sf:use-config", self.read("discovery.js"))

    def test_the_api_route_answers_with_the_three_kinds_of_file(self):
        from lab import server as S
        ov = S._discovery_route("GET", ["refconfigs"], {}, lambda: {})
        self.assertTrue({"templates", "configs", "frozen", "candidates", "naming"} <= set(ov))
        p = S._discovery_route("POST", ["refconfigs", "plan"], {}, lambda: {"template": "configs/discovery.toml", "name": "x"})
        self.assertFalse(p["ok"])


if __name__ == "__main__":
    unittest.main()
