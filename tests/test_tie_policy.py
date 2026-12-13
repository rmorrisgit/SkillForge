"""discovery.tie_policy (skillforge/predictive/ties.py, tie-abstain-v1): the setting, its knowledge variant, candidate provenance and the Lab form.
The default (lowest_id) must leave every configuration hash, protocol hash, knowledge record and composed source exactly as before."""
import json
import os
import unittest
from types import SimpleNamespace

from lab import discovery as D
from skillforge.discovery import config as dcfg
from skillforge.discovery import knowledge as kn
from skillforge.discovery.schemas import SchemaError
from skillforge.discovery.workflow import DiscoveryWorkflow
from skillforge.predictive import ties
from skillforge.predictive.language import WRAPPER, compose, scoring_part
from skillforge.skills.runtime import compile_skill, source_hash

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRED_CONFIG = os.path.join(ROOT, "configs", "discovery_predictive_option_nav.toml")
SCORE = "HORIZON = 12\n\ndef score(state, outcome):\n    if outcome.game_over:\n        return None\n    return outcome.pellets_eaten\n"
REPLY = json.dumps({"name": "eat", "description": "d", "applicability": "always", "source": SCORE})


class Policy(unittest.TestCase):
    def test_default_leaves_the_source_unchanged_and_abstain_is_a_new_implementation(self):
        src = compose(SCORE)
        self.assertEqual(ties.apply_policy(src, "lowest_id"), src)
        out = ties.apply_policy(src, "abstain")
        self.assertTrue(ties.uses_abstain(out))
        self.assertFalse(ties.uses_abstain(src))
        self.assertNotEqual(source_hash(out), source_hash(src))
        self.assertEqual(compile_skill(out).kind, "predictive")
        self.assertEqual(scoring_part(out), scoring_part(src))                 # the author's part (shown to the programmer) is the same
        self.assertEqual(ties.record_of(out), {"tie_policy": {"policy": "abstain", "version": ties.VERSION}})
        self.assertEqual(ties.record_of(src), {})                               # nothing recorded for the default
        with self.assertRaises(ValueError):
            ties.apply_policy(src, "random")
        with self.assertRaises(ValueError):
            ties.apply_policy("def skill(state):\n    return None\n", "abstain")   # no standard skeleton to replace

    def test_abstain_skeleton_returns_none_only_for_a_shared_best_score(self):
        """Run the skeleton's selection loop with scripted outcomes (the loop is plain restricted Python; predict is replaced by a list)."""
        def pick(wrapper, scores):
            body = wrapper.replace("def skill(state):", "def skill(state):\n    outcomes = OUTCOMES").replace("predict(state, HORIZON, CONTINUATION)", "outcomes")
            env = {"OUTCOMES": [SimpleNamespace(action=a) for a in range(len(scores))], "applies": lambda s: True,
                   "score": lambda s, o: scores[o.action], "HORIZON": 1, "CONTINUATION": "keep"}
            exec(body, env)
            return env["skill"](None)
        for scores, standard, abstain in (([1, 3, 2], 1, 1), ([3, 3, 1], 0, None), ([5, 1, 1], 0, 0), ([None, 2, 2], 1, None), ([None, None], None, None),
                                          ([1, 4, None, 4], 1, None)):
            self.assertEqual(pick(WRAPPER, scores), standard, scores)
            self.assertEqual(pick(ties.WRAPPER_TIE_ABSTAIN, scores), abstain, scores)   # a unique best NOOP (action 0) is still played


class Config(unittest.TestCase):
    def test_default_keeps_config_and_protocol_hashes(self):
        plain = dcfg.load(PRED_CONFIG, [])
        explicit = dcfg.load(PRED_CONFIG, ['discovery.tie_policy="lowest_id"'])
        abstain = dcfg.load(PRED_CONFIG, ['discovery.tie_policy="abstain"'])
        self.assertEqual(plain["discovery"]["tie_policy"], "lowest_id")
        self.assertEqual(dcfg.config_hash(plain), dcfg.config_hash(explicit))
        self.assertNotEqual(dcfg.config_hash(plain), dcfg.config_hash(abstain))        # the run's configuration records the setting
        self.assertEqual(dcfg.protocol_hash(plain, "4"), dcfg.protocol_hash(abstain, "4"))   # acceptance is unchanged: one protocol for both

    def test_invalid_values_and_reactive_runs_are_refused(self):
        with self.assertRaises(dcfg.DiscoveryConfigError):
            dcfg.load(PRED_CONFIG, ['discovery.tie_policy="random"'])
        with self.assertRaises(dcfg.DiscoveryConfigError):
            dcfg.load(None, ['discovery.tie_policy="abstain"'])                # the default config is reactive
        self.assertEqual(dcfg.load(None, [])["discovery"]["tie_policy"], "lowest_id")


class KnowledgeVariant(unittest.TestCase):
    def test_bundle_names_and_default_records_are_unchanged(self):
        self.assertNotIn("variants", kn.bundle_names())
        cfg = dcfg.load(PRED_CONFIG, [])
        self.assertEqual(kn.variants_of(cfg), {})
        rec = kn.load(cfg).record()
        plain = kn.Knowledge(cfg["discovery"]["knowledge"], cfg["discovery"]["knowledge_dir"], kn.protocol_key(cfg), kn.goal_key(cfg)).record()
        self.assertEqual(rec, plain)
        self.assertNotIn("variants", rec)

    def test_abstain_variant_tells_every_kp_bundle_the_abstain_rule(self):
        cfg = dcfg.load(PRED_CONFIG, ['discovery.tie_policy="abstain"'])
        for name in [b for b in kn.bundle_names() if b.startswith("KP")]:
            plain = kn.Knowledge(name, "knowledge/pacman", "predictive_option_nav", "speedrun")
            var = kn.Knowledge(name, "knowledge/pacman", "predictive_option_nav", "speedrun", variants={"tie_policy": "abstain"})
            text = "\n".join(s.text for r in kn.ROLES for s in var.sections(r) + var.tail_sections(r))
            self.assertIn("tie policy: abstain", text, name)
            self.assertNotIn("NOOP first", text, name)
            self.assertIn("NOOP first", "\n".join(s.text for r in kn.ROLES for s in plain.sections(r)), name)
            rec = var.record()
            self.assertEqual(rec["variants"], {"tie_policy": {"value": "abstain", "version": ties.VERSION}})
            self.assertEqual(rec["variant_label"], f"{name}+tie_policy=abstain")
            self.assertNotEqual(rec["bundle_sha256"], plain.record()["bundle_sha256"])
            self.assertEqual(rec["name"], name)
        self.assertEqual(kn.load(cfg).variants["tie_policy"]["value"], "abstain")

    def test_bundles_that_cannot_describe_the_rule_refuse_the_variant(self):
        with self.assertRaises(kn.KnowledgeError):
            kn.Knowledge("K1", "knowledge/pacman", "global", "general", variants={"tie_policy": "abstain"})   # reactive bundle: no predictive section
        with self.assertRaises(kn.KnowledgeError):
            kn.Knowledge("K0", "knowledge/pacman", "global", "general", variants={"tie_policy": "abstain"})
        with self.assertRaises(kn.KnowledgeError):
            kn.Knowledge("KP", "knowledge/pacman", "global", "general", variants={"tie_policy": "other"})


class WorkflowRecording(unittest.TestCase):
    def stub(self, policy):
        return SimpleNamespace(d={"tie_policy": policy}, predictive=True, last_static_failure=False, normalized={},
                               _static_check=lambda s: None, _none_guard=lambda p: p)

    def test_composed_candidates_follow_the_policy_and_record_it(self):
        for policy, expect in (("lowest_id", False), ("abstain", True)):
            wf = self.stub(policy)
            proposal = DiscoveryWorkflow._parse_proposal(wf, REPLY)
            self.assertEqual(ties.uses_abstain(proposal.source), expect, policy)
            rec = DiscoveryWorkflow.normalization_of(wf, proposal.source)
            self.assertEqual(rec, {"tie_policy": {"policy": "abstain", "version": ties.VERSION}} if expect else {})

    def test_pipeline_record_names_a_non_default_policy_only(self):
        from skillforge.discovery.workflow import _pipeline_record
        base = dcfg.load(PRED_CONFIG, [])["discovery"]
        self.assertNotIn("tie_policy", _pipeline_record(base))
        self.assertEqual(_pipeline_record(dict(base, tie_policy="abstain"))["tie_policy"], {"policy": "abstain", "version": ties.VERSION})

    def test_unreadable_score_function_is_still_a_schema_error(self):
        with self.assertRaises(SchemaError):
            DiscoveryWorkflow._parse_proposal(self.stub("abstain"), json.dumps({"name": "x", "description": "d", "applicability": "a", "source": "x = 1\n"}))


class LabForm(unittest.TestCase):
    def spec(self, **kw):
        return dict({"model": "qwen2.5-coder:7b", "knowledge": "KP4", "search": "independent", "sampling_budget": 6, "shortlist": 2,
                     "capability_type": "predictive", "config": "configs/discovery_predictive_option_nav.toml", "mode": "autonomous"}, **kw)

    def test_field_is_offered_and_only_a_non_default_value_reaches_the_command(self):
        fields = {f["key"]: f for f in D.options(check_models=False)["budget_fields"]}
        self.assertEqual(fields["tie_policy"]["choices"], ["lowest_id", "abstain", "abstain_v2"])
        self.assertEqual(fields["tie_policy"]["setting"], "discovery.tie_policy")
        self.assertFalse(any(s.startswith("discovery.tie_policy") for s in D.build(self.spec(tie_policy="lowest_id")).get("sets", [])))
        p = D.build(self.spec(tie_policy="abstain"))
        self.assertIn('discovery.tie_policy="abstain"', p.get("sets", []), p.get("errors"))
        self.assertFalse(D.build(self.spec(tie_policy="sideways"))["ok"])

    def test_html_has_the_control(self):
        html = open(os.path.join(ROOT, "lab", "static", "discovery.html"), encoding="utf-8").read()
        self.assertIn('id="tie_policy"', html)
        self.assertIn('id="tie-policy-wrap"', html)


if __name__ == "__main__":
    unittest.main()
