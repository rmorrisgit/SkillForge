"""LLM configuration and providers, structured-output schemas, skill library and hybrid action contracts.
No native core and no model needed."""
import json
import os
import tempfile
import unittest
import urllib.error

import numpy as np

from skillforge.discovery import config as dcfg
from skillforge.discovery.llm import Agents, CallRecorder, LLMUnavailable, MockProvider, OllamaProvider
from skillforge.discovery.schemas import (SchemaError, extract_json, parse_critique, parse_objective, parse_proposal)
from skillforge.masking import action_mask
from skillforge.skills import fixtures
from skillforge.skills.hybrid import HybridActionSpace
from skillforge.skills.library import Library, RegistrationError, load_manifest, make_manifest, verify_manifest
from skillforge.skills.runtime import source_hash
from tests.helpers import synthetic_raw

def read(path):
    with open(path) as f:
        return f.read()


ACC = dcfg.DEFAULTS["acceptance"]
GOOD_OBJECTIVE = {"name": "Flee Ghost!", "description": "d", "weakness": "w", "situation": "danger_near",
                  "metric": "danger_distance_gain", "min_effect": 0.5, "min_coverage": 0.3}


class ConfigTests(unittest.TestCase):
    def test_shared_model_by_default(self):
        cfg = dcfg.resolve({"llm": {"model": "m1"}})
        self.assertEqual({dcfg.agent_settings(cfg, r)["model"] for r in dcfg.ROLES}, {"m1"})
        self.assertEqual(dcfg.agent_settings(cfg, "critic")["keep_alive"], "10m")        # one model: keep it loaded

    def test_per_agent_overrides(self):
        cfg = dcfg.resolve({"llm": {"model": "general", "temperature": 0.2, "agents": {"programmer": {"model": "coder", "temperature": 0.05, "seed": 7}}}})
        p, c, k = (dcfg.agent_settings(cfg, r) for r in ("programmer", "curriculum", "critic"))
        self.assertEqual((p["model"], p["temperature"], p["seed"]), ("coder", 0.05, 7))
        self.assertEqual((c["model"], c["temperature"], c["seed"]), ("general", 0.2, 1))
        self.assertEqual(k["model"], "general")
        self.assertEqual(p["keep_alive"], "0")                                           # different models: only one resident at a time

    def test_overrides_from_command_line_and_validation(self):
        cfg = dcfg.load(None, ["llm.model=llama", "llm.agents.critic.model=qwen", "discovery.max_revisions=1"])
        self.assertEqual((dcfg.agent_model(cfg, "critic"), dcfg.agent_model(cfg, "programmer")), ("qwen", "llama"))
        self.assertEqual(cfg["discovery"]["max_revisions"], 1)
        for bad in ({"nonsense": {}}, {"llm": {"agents": {"janitor": {}}}}, {"llm": {"agents": {"critic": {"colour": 1}}}},
                    {"discovery": {"provider": "openai"}}, {"discovery": {"max_revisions": -1}}, {"llm": {"typo": 1}}):
            with self.assertRaises(dcfg.DiscoveryConfigError, msg=bad):
                dcfg.resolve(bad)


class FakeResponse:
    def __init__(self, obj):
        self.body = json.dumps(obj).encode()

    def read(self):
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class ProviderTests(unittest.TestCase):
    def settings(self, **kw):
        return dict(dcfg.agent_settings(dcfg.resolve({"llm": {"model": "m"}}), "programmer"), **kw)

    def test_ollama_request_response_and_provenance(self):
        seen = []

        def opener(req, timeout=None):
            seen.append((req.full_url, json.loads(req.data) if req.data else None, timeout))
            if req.full_url.endswith("/api/tags"):
                return FakeResponse({"models": [{"name": "m:latest", "digest": "sha256:abc"}]})
            if req.full_url.endswith("/api/ps"):
                return FakeResponse({"models": [{"name": "m:latest", "size": 123}]})
            return FakeResponse({"message": {"content": "hi"}, "prompt_eval_count": 5, "eval_count": 7, "load_duration": 2_000_000_000})

        r = OllamaProvider(opener).complete(self.settings(model="m"), [{"role": "user", "content": "x"}])
        self.assertEqual((r.text, r.prompt_tokens, r.completion_tokens, r.digest, r.resident_bytes), ("hi", 5, 7, "sha256:abc", 123))
        chat = next(p for u, p, _ in seen if u.endswith("/api/chat"))
        self.assertEqual(chat["options"], {"temperature": 0.2, "num_ctx": 8192, "num_predict": 2048, "seed": 1})
        self.assertFalse(chat["stream"])

    def test_bounded_retries_then_unavailable(self):
        calls, sleeps = [], []

        def opener(req, timeout=None):
            calls.append(req.full_url)
            raise urllib.error.URLError("connection refused")

        with self.assertRaises(LLMUnavailable) as cm:
            OllamaProvider(opener, sleep=sleeps.append).complete(self.settings(max_retries=2), [])
        self.assertEqual(len(calls), 3)                                                  # 1 try + 2 retries, then it stops
        self.assertEqual(sleeps, [2.0, 4.0])
        self.assertIn("ollama serve", str(cm.exception))

    def test_missing_model_is_not_retried_and_nothing_is_pulled(self):
        calls = []

        def opener(req, timeout=None):
            calls.append(req.full_url)
            raise urllib.error.HTTPError(req.full_url, 404, "not found", {}, None)

        with self.assertRaises(LLMUnavailable):
            OllamaProvider(opener, sleep=lambda s: None).complete(self.settings(), [])
        self.assertEqual(len(calls), 1)
        self.assertFalse(any("pull" in c for c in calls))

    def test_no_model_configured(self):
        with self.assertRaises(LLMUnavailable):
            OllamaProvider(lambda *a, **k: None).complete(self.settings(model=""), [])

    def test_recorder_keeps_model_identity_and_settings_per_agent(self):
        cfg = dcfg.resolve({"llm": {"model": "general", "agents": {"programmer": {"model": "coder"}}}})
        agents = Agents(MockProvider({r: ["ok"] for r in dcfg.ROLES}), {r: dcfg.agent_settings(cfg, r) for r in dcfg.ROLES})
        for r in dcfg.ROLES:
            agents.invoke(r, [{"role": "user", "content": "x"}])
        by_role = {c["role"]: c for c in agents.recorder.calls}
        self.assertEqual(by_role["programmer"]["settings"]["model"], "coder")
        self.assertEqual(by_role["critic"]["settings"]["model"], "general")
        self.assertTrue(all(c["ok"] and c["model_digest"] == "mock" for c in agents.recorder.calls))

    def test_failed_calls_are_recorded(self):
        agents = Agents(MockProvider({"critic": [LLMUnavailable("down")]}), {"critic": dcfg.agent_settings(dcfg.resolve({}), "critic")})
        with self.assertRaises(LLMUnavailable):
            agents.invoke("critic", [])
        self.assertFalse(agents.recorder.calls[0]["ok"])


class SchemaTests(unittest.TestCase):
    def test_objective_valid_and_clamped(self):
        o = parse_objective("text\n```json\n" + json.dumps(dict(GOOD_OBJECTIVE, min_effect=0.0, min_coverage=0.0)) + "\n```", ACC)
        self.assertEqual((o.name, o.min_effect, o.min_coverage), ("flee_ghost", ACC["min_effect_floor"], ACC["min_coverage_floor"]))
        self.assertEqual(len(o.adjustments), 2)
        self.assertEqual(o.signature, "danger_near/danger_distance_gain")

    def test_objective_rejections(self):
        for bad in ("no json here", "{broken", json.dumps(dict(GOOD_OBJECTIVE, situation="everywhere")),
                    json.dumps(dict(GOOD_OBJECTIVE, metric="score")), json.dumps(dict(GOOD_OBJECTIVE, min_effect="high")),
                    json.dumps(dict(GOOD_OBJECTIVE, min_effect=99)), json.dumps({}), "[1, 2]", ""):
            with self.assertRaises(SchemaError, msg=bad):
                parse_objective(bad, ACC)

    def test_json_extraction(self):
        self.assertEqual(extract_json('Sure! {"a": {"b": "}"}} trailing'), {"a": {"b": "}"}})
        with self.assertRaises(SchemaError):
            extract_json("nothing")

    def test_proposal(self):
        text = '```json\n{"name": "X y", "description": "d", "applicability": "a"}\n```\n```python\ndef skill(state):\n    return None\n```'
        p = parse_proposal(text)
        self.assertEqual((p.name, p.source), ("x_y", "def skill(state):\n    return None\n"))
        for bad in ("```python\ndef skill(state): pass\n```", '{"name": "a", "description": "d", "applicability": "a"}',
                    text + "\n```python\nx=1\n```", '```json\n{"name": "", "description": "d", "applicability": "a"}\n```\n```python\nx=1\n```'):
            with self.assertRaises(SchemaError):
                parse_proposal(bad)

    def test_critique(self):
        c = parse_critique('{"verdict": "revise", "summary": "s", "issues": ["i"], "instructions": ["do x"]}')
        self.assertEqual((c.verdict, c.instructions), ("revise", ["do x"]))
        for bad in ('{"verdict": "maybe", "summary": "s"}', '{"verdict": "revise"}',
                    '{"verdict": "revise", "summary": "s", "instructions": "do x"}'):
            with self.assertRaises(SchemaError):
                parse_critique(bad)


def fake_report(source, **over):
    base = {"accepted": True, "status": "accepted", "failed_requirements": [], "source_sha256": source_hash(source)}
    base.update(over)
    return base


class LibraryTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.lib = Library(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def register(self, source=fixtures.ALWAYS_UP, name="s", origin="fixture", **kw):
        return self.lib.register(source, name, "desc", {"situation": "any", "metric": "pellet_distance_gain"}, "always",
                                 kw.pop("evaluation", fake_report(source)), {"run": "t"}, origin, **kw)

    def test_registration_stable_ids_hashes_and_versions(self):
        r1 = self.register(name="one")
        r2 = self.register(fixtures.NOOP_SKILL, "two")
        self.assertEqual((r1["skill_id"], r2["skill_id"]), ("skill_001", "skill_002"))
        self.assertEqual(r1["sha256"], source_hash(fixtures.ALWAYS_UP))
        v2 = self.register(fixtures.FIRST_NEIGHBOUR, "one", skill_id="skill_001")
        self.assertEqual((v2["skill_id"], v2["version"]), ("skill_001", 2))
        record, source = self.lib.get("skill_001", 1)
        self.assertEqual(source, fixtures.ALWAYS_UP)
        self.assertEqual(self.lib.get("skill_001")[0]["version"], 2)
        self.assertEqual([e["skill_id"] for e in self.lib.skills()], ["skill_001", "skill_002"])

    def test_refuses_without_acceptance_evidence(self):
        src = fixtures.ALWAYS_UP
        for ev in (None, {}, fake_report(src, accepted=False), fake_report(src, status="rejected"),
                   fake_report(src, failed_requirements=["dev:coverage"]), fake_report(fixtures.NOOP_SKILL)):
            with self.assertRaises(RegistrationError, msg=str(ev)):
                self.register(evaluation=ev)
        with self.assertRaises(RegistrationError):
            self.register("import os\n", evaluation=fake_report("import os\n"))                  # does not compile
        with self.assertRaises(RegistrationError):
            self.register(origin="human")
        self.assertEqual(self.lib.skills(), [])

    def test_manifest_is_frozen_ordered_and_verifiable(self):
        self.register(fixtures.NOOP_SKILL, "b")
        self.register(fixtures.ALWAYS_UP, "a")
        with self.assertRaises(RegistrationError):
            self.lib.snapshot()                                                                  # fixtures are not discoveries
        m = self.lib.snapshot(allow_non_llm=True)
        self.assertEqual([(r["action_index"], r["skill_id"]) for r in m["skills"]], [(5, "skill_001"), (6, "skill_002")])
        self.assertEqual(m["action_space_size"], 7)
        self.assertEqual(self.lib.snapshot(allow_non_llm=True)["manifest_hash"], m["manifest_hash"])
        self.assertFalse(m["production"])
        path = os.path.join(self.lib.root, "manifests", "nonproduction_" + m["manifest_hash"] + ".json")
        self.assertEqual(load_manifest(path), m)
        self.register(fixtures.FIRST_NEIGHBOUR, "c")
        self.assertEqual(len(load_manifest(path)["skills"]), 2)                                  # the frozen file is unaffected by later skills
        tampered = dict(m, skills=m["skills"][::-1])
        with self.assertRaises(RegistrationError):
            verify_manifest(tampered)

    def test_subset_snapshot_and_source_tampering(self):
        self.register(fixtures.NOOP_SKILL, "b")
        self.register(fixtures.ALWAYS_UP, "a")
        m = self.lib.snapshot(enabled=["skill_002"], allow_non_llm=True)
        self.assertEqual([r["skill_id"] for r in m["skills"]], ["skill_002"])
        self.assertEqual(m["skills"][0]["action_index"], 5)
        with open(os.path.join(self.lib.skill_dir("skill_002", 1), "skill.py"), "a") as f:
            f.write("# edited after freezing\n# x\ndef extra(): return 1\n")
        with self.assertRaises(RegistrationError):
            self.lib.load_sources(m)

    def test_orphaned_version_directory_does_not_block_registration(self):
        orphan = self.lib.skill_dir("skill_001", 1)                                              # an interrupted registration left this behind
        os.makedirs(orphan)
        with open(os.path.join(orphan, "skill.py"), "w") as f:
            f.write("half written")
        with open(os.path.join(os.path.dirname(orphan), "v1.tmp123"), "w") as f:
            f.write("stale temp")
        r = self.register()
        self.assertEqual((r["skill_id"], r["version"]), ("skill_001", 1))
        self.assertEqual(read(os.path.join(orphan, "skill.py")), fixtures.ALWAYS_UP)
        self.assertEqual(sorted(os.listdir(os.path.dirname(orphan))), ["v1"])

    def test_failure_while_updating_the_index_leaves_the_library_consistent_and_retryable(self):
        import skillforge.skills.library as library_module
        real = library_module._write_atomic

        def failing(path, text, overwrite=True):
            if path.endswith("library.json"):
                raise OSError("disk full")
            return real(path, text, overwrite)

        library_module._write_atomic = failing
        try:
            with self.assertRaises(OSError):
                self.register(name="first")
        finally:
            library_module._write_atomic = real
        self.assertEqual(self.lib.skills(), [])                                                  # nothing is registered until the index says so
        r = self.register(name="first")                                                          # the retry succeeds with the same id and version
        self.assertEqual((r["skill_id"], r["version"]), ("skill_001", 1))
        self.assertEqual([e["skill_id"] for e in self.lib.skills()], ["skill_001"])
        r2 = self.register(fixtures.NOOP_SKILL, "second")
        self.assertEqual(r2["skill_id"], "skill_002")

    def test_new_version_after_interrupted_new_version(self):
        self.register()
        stale = self.lib.skill_dir("skill_001", 2)
        os.makedirs(stale)
        v2 = self.register(fixtures.FIRST_NEIGHBOUR, "one", skill_id="skill_001")
        self.assertEqual(v2["version"], 2)
        self.assertEqual(read(os.path.join(stale, "skill.py")), fixtures.FIRST_NEIGHBOUR)

    def test_history_summary_for_curriculum(self):
        self.register(name="one")
        self.lib.record_attempt({"objective_name": "x", "signature": "any/pellet_distance_gain", "outcome": "rejected", "reason": "r"})
        h = self.lib.history_summary()
        self.assertEqual(h["accepted_skills"][0]["objective"], "any/pellet_distance_gain")
        self.assertEqual(h["recent_attempts"][0]["outcome"], "rejected")

    def test_files_are_never_overwritten(self):
        self.register()
        d = self.lib.skill_dir("skill_001", 1)
        before = read(os.path.join(d, "skill.py"))
        with self.assertRaises(FileExistsError):
            from skillforge.skills.library import _write_atomic
            _write_atomic(os.path.join(d, "skill.py"), "x", overwrite=False)
        self.assertEqual(read(os.path.join(d, "skill.py")), before)


class HybridTests(unittest.TestCase):
    def space(self, *sources, mask_mode="stationary"):
        return HybridActionSpace([(f"skill_{i + 1:03d}", 1, s) for i, s in enumerate(sources)], "hash", mask_mode)

    def test_action_space_layout_and_names(self):
        sp = self.space(fixtures.ALWAYS_UP, fixtures.NEVER_APPLICABLE, fixtures.NOOP_SKILL)
        self.assertEqual((sp.n_primitive, sp.n_skills, sp.size), (5, 3, 8))
        self.assertEqual([sp.action_name(i) for i in (0, 4, 5, 7)], ["noop", "right", "skill_001@v1", "skill_003@v1"])
        meta = sp.training_metadata()
        self.assertEqual((meta["action_space_size"], len(meta["skills"]), meta["manifest_hash"]), (8, 3, "hash"))

    def test_five_skills_give_ten_actions(self):
        self.assertEqual(self.space(*([fixtures.ALWAYS_UP] * 5)).size, 10)

    def test_mask_combines_primitive_mask_applicability_and_skill_action_legality(self):
        sp = self.space(fixtures.ALWAYS_UP, fixtures.NEVER_APPLICABLE, fixtures.NOOP_SKILL)
        free = sp.resolve(synthetic_raw())
        self.assertEqual(list(free.mask), [True] * 5 + [True, False, True])
        stopped_raw = synthetic_raw(player=(1, 5), direction=2)                                  # stopped against the left wall
        stopped = sp.resolve(stopped_raw)
        self.assertEqual(list(stopped.mask[:5]), list(action_mask(stopped_raw, "stationary")))
        self.assertEqual(list(stopped.mask[5:]), [True, False, False])                           # the NOOP skill is masked like primitive NOOP
        self.assertEqual(stopped.reasons()[7], "primitive_action_masked")
        self.assertEqual(stopped.reasons()[6], "not_applicable")
        self.assertTrue(stopped.mask.any())

    def test_primitive_part_matches_standard_masking_in_every_mode(self):
        for mode in ("none", "stationary"):
            for raw in (synthetic_raw(), synthetic_raw(player=(1, 5), direction=2)):
                res = self.space(fixtures.ALWAYS_UP, mask_mode=mode).resolve(raw)
                self.assertEqual(list(res.mask[:5]), list(action_mask(raw, mode)))

    def test_each_selected_skill_resolves_to_one_primitive_action(self):
        res = self.space(fixtures.ALWAYS_UP, fixtures.FIRST_NEIGHBOUR).resolve(synthetic_raw())
        a = res.resolve(5)
        self.assertEqual((a.kind, a.primitive_action, a.skill_id, a.version), ("skill", 1, "skill_001", 1))
        self.assertEqual(res.resolve(6).primitive_action, 1)                                    # first neighbour in the open is "up"
        p = res.resolve(3)
        self.assertEqual((p.kind, p.primitive_action, p.skill_id), ("primitive", 3, None))

    def test_availability_and_execution_use_one_evaluation(self):
        counter = '''
def skill(state):
    return UP if state.time.ticks % 2 == 0 else DOWN
'''
        sp = self.space(counter)
        calls = []
        real = sp.skills[0].run
        sp.skills[0].run = lambda st, budget: (calls.append(1), real(st, budget))[1]
        res = sp.resolve(synthetic_raw(), ticks=10)
        res.resolve(5)
        res.resolve(5)
        self.assertEqual(len(calls), 1)                                                          # mask and action come from the same run

    def test_masked_selection_is_rejected(self):
        sp = self.space(fixtures.NEVER_APPLICABLE)
        res = sp.resolve(synthetic_raw())
        for bad in (5, 6, -1):
            with self.assertRaises(ValueError):
                res.resolve(bad)

    def test_failing_skill_is_unavailable_not_fatal(self):
        res = self.space("def skill(state):\n    while True:\n        pass\n", fixtures.ALWAYS_UP).resolve(synthetic_raw())
        self.assertEqual(list(res.mask[5:]), [False, True])
        self.assertEqual(res.reasons()[5], "error:budget")

    def test_deterministic_resolution_and_replay_record(self):
        sp = self.space(fixtures.ALWAYS_UP)
        raw = synthetic_raw()
        a, b = sp.resolve(raw), sp.resolve(raw)
        self.assertEqual(list(a.mask), list(b.mask))
        rec = a.replay_step(5, probs=np.full(6, 1 / 6), value=0.5)
        json.dumps(rec)                                                                          # JSON-ready
        self.assertEqual((rec["selected"]["kind"], rec["selected"]["skill_id"], rec["primitive_action_name"], rec["manifest_hash"]),
                         ("skill", "skill_001", "up", "hash"))
        self.assertEqual(len(rec["available"]), 6)

    def test_from_manifest(self):
        with tempfile.TemporaryDirectory() as d:
            lib = Library(d)
            lib.register(fixtures.ALWAYS_UP, "up", "d", {"situation": "any", "metric": "m"}, "a", fake_report(fixtures.ALWAYS_UP), {}, "fixture")
            m = lib.snapshot(allow_non_llm=True)
            with self.assertRaises(ValueError):
                HybridActionSpace.from_manifest(m, lib)                                          # fixtures are not production skills
            sp = HybridActionSpace.from_manifest(m, lib, allow_non_production=True)
            self.assertEqual((sp.size, sp.manifest_hash), (6, m["manifest_hash"]))


if __name__ == "__main__":
    unittest.main()
