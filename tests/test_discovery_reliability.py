"""Regression tests for the discovery-reliability fixes that followed the audit of run 20261207-181319-68f4f5
(qwen2.5-coder:7b, direct backend, rejected_budget_exhausted).

Covered: feedback surviving unreadable replies, authoritative metric semantics in every agent prompt, ghost records passed to
tile helpers, targeted recovery of missing or malformed source, hard bounds on formatting retries, reproducible retry seeds,
separate reporting of malformed replies and structurally invalid implementations, and the recorded call details.
Tests that run the evaluator need the native core; the rest need nothing."""
import json
import os
import tempfile
import unittest

from skillforge.discovery import agents as A
from skillforge.discovery import config as dcfg
from skillforge.discovery import mock
from skillforge.discovery.cli import build_workflow
from skillforge.discovery.evaluator import _count_errors
from skillforge.discovery.llm import Agents, MockProvider, OllamaProvider
from skillforge.discovery.schemas import (METRICS, NO_SOURCE, PROPOSAL_SCHEMA, SITUATIONS, SOURCE_ONLY_SCHEMA, SchemaError,
                                          objective_semantics, parse_objective, parse_proposal)
from skillforge.discovery.workflow import RETRY_SEED_STRIDE, retry_seed
from skillforge.skills.api import api_doc, build_state
from skillforge.skills.library import Library
from skillforge.skills.runtime import compile_skill
from tests.helpers import fast_config, jload, needs_native, synthetic_raw
from tests.test_infrastructure import FakeResponse

ACC = dcfg.DEFAULTS["acceptance"]
FRIGHTENED = parse_objective(json.dumps({
    "name": "improve_frightened_distance_gain", "situation": "frightened_present", "metric": "frightened_distance_gain",
    # the wording the curriculum model produced in the audited run: it contradicts the metric's direction
    "description": "Increase the distance to the nearest frightened ghost when a frightened ghost is present.",
    "weakness": "w", "min_effect": 0.3, "min_coverage": 0.3, "rationale": "avoid ghosts when they are edible"}), ACC)

# the audited run's v2: passes ghost records (not tiles) to nearest()
GHOST_RECORDS_V2 = '''\
def skill(state):
    if not any(ghost.mode == GHOST_FRIGHTENED for ghost in state.ghosts):
        return None
    nearest_frightened = nearest(state, state.player.tile, [ghost for ghost in state.ghosts if ghost.mode == GHOST_FRIGHTENED])
    if nearest_frightened:
        return first_action(state, state.player.tile, nearest_frightened[0])
    return None
'''
GHOST_TILES = GHOST_RECORDS_V2.replace("[ghost for ghost in", "[ghost.tile for ghost in")
META = {"name": "chase_edible", "description": "step toward the nearest frightened ghost", "applicability": "frightened ghost present"}
METADATA_ONLY = "```json\n" + json.dumps(META) + "\n```"                       # what qwen returned for v3 and v4
CODE_ONLY = "```python\ndef skill(state):\n    return None\n```"


def prompt_of(messages):
    return "\n".join(m["content"] for m in messages)


def workflow(tmp, responder, cfg=None, evaluator=object()):
    """A workflow on a scratch library; `evaluator` is a placeholder unless a test needs evaluation."""
    cfg = cfg or fast_config()
    return build_workflow(cfg, Library(tmp), MockProvider(responder), evaluator=evaluator)


# ---------------------------------------------------------------- metric semantics -------------------------------------

class MetricSemanticsTests(unittest.TestCase):
    def test_every_agent_prompt_carries_the_authoritative_definition(self):
        definition = METRICS["frightened_distance_gain"]
        self.assertIn("CLOSER", definition)                                            # direction is explicit at the source
        prompts = {
            "curriculum": A.curriculum_prompt({"baseline": {}}, ACC),
            "programmer": A.programmer_prompt(FRIGHTENED, api_doc(), []),
            "critic": A.critic_prompt(FRIGHTENED, GHOST_RECORDS_V2, "Evaluator status: rejected", api_doc=api_doc()),
        }
        for role, text in prompts.items():
            self.assertIn(json.dumps(definition)[1:-1], text, role)                    # the same text, not a paraphrase
        for role in ("programmer", "critic"):
            self.assertIn(json.dumps(SITUATIONS["frightened_present"])[1:-1], prompts[role], role)
            self.assertIn("follow the metric definition", prompts[role], role)         # it outranks the free-text description

    def test_semantics_come_from_the_single_table(self):
        s = objective_semantics(FRIGHTENED)
        self.assertEqual((s["metric_definition"], s["situation_definition"]),
                         (METRICS["frightened_distance_gain"], SITUATIONS["frightened_present"]))
        self.assertIn("0.3", s["pass_condition"])


# ---------------------------------------------------------------- runtime diagnostics ----------------------------------

class GhostRecordDiagnosticsTests(unittest.TestCase):
    def setUp(self):
        self.state = build_state(synthetic_raw(player=(5, 5), ghosts=[((8, 5), 3), ((20, 20), 1)]))

    def run_skill(self, source):
        return compile_skill(source).run(self.state)

    def test_ghost_records_in_a_target_list(self):
        r = self.run_skill(GHOST_RECORDS_V2)
        self.assertEqual(r.error_kind, "bad_argument")
        for part in ("nearest()", "'targets'", "tuple/list of tiles", "item 0", "record", ".tile"):
            self.assertIn(part, r.error)

    def test_a_ghost_record_as_a_destination(self):
        r = self.run_skill("def skill(state):\n    return first_action(state, state.player.tile, state.ghosts[0])\n")
        self.assertEqual(r.error_kind, "bad_argument")
        for part in ("first_action()", "argument 'b'", "expected a tile", "pass its .tile field"):
            self.assertIn(part, r.error)

    def test_other_bad_values_name_their_type(self):
        r = self.run_skill("def skill(state):\n    return maze_distance(state, 3, (1, 1))\n")
        self.assertIn("maze_distance(): argument 'a'", r.error)
        self.assertIn("got int 3", r.error)
        r = self.run_skill("def skill(state):\n    return step(state, state.player.tile, 9)\n")
        self.assertIn("step(): argument 'action' expected an action id 0..4, got int 9", r.error)

    def test_the_documented_fix_works(self):
        r = self.run_skill(GHOST_TILES)
        self.assertIsNone(r.error_kind)
        self.assertEqual(r.action, 4)                                                  # the frightened ghost is to the right

    def test_api_doc_shows_records_versus_tiles(self):
        doc = api_doc()
        self.assertIn("Ghost records are not tiles", doc)
        self.assertIn("[g.tile for g in state.ghosts if g.frightened]", doc)
        for example in (GHOST_TILES,):
            compile_skill(example)                                                     # the documented pattern is valid language

    def test_identical_runtime_errors_are_counted_once(self):
        errs = [{"state": i, "error": "e1"} for i in (4, 5, 6)] + [{"state": 7, "error": "e2"}, {"state": 9, "error": "e1"}]
        self.assertEqual(_count_errors(errs), [{"error": "e1", "count": 4, "first_state": 4}, {"error": "e2", "count": 1, "first_state": 7}])


# ---------------------------------------------------------------- parsing ----------------------------------------------

class StructuredProposalTests(unittest.TestCase):
    def test_structured_reply_with_source(self):
        p = parse_proposal(json.dumps(dict(META, source="def skill(state):\n    return None\n")))
        self.assertEqual((p.name, p.source), ("chase_edible", "def skill(state):\n    return None\n"))

    def test_fenced_source_inside_json_is_unwrapped(self):
        p = parse_proposal(json.dumps(dict(META, source="```python\ndef skill(state):\n    return 1\n```")))
        self.assertEqual(p.source, "def skill(state):\n    return 1\n")

    def test_markdown_form_still_accepted(self):
        self.assertEqual(parse_proposal(METADATA_ONLY + "\n" + CODE_ONLY).source, "def skill(state):\n    return None\n")

    def test_missing_source_is_named_precisely(self):
        for text in (METADATA_ONLY, json.dumps(dict(META, source="  "))):
            with self.assertRaises(SchemaError) as cm:
                parse_proposal(text)
            self.assertEqual(cm.exception.problems, [NO_SOURCE])


# ---------------------------------------------------------------- formatting retries -----------------------------------

class RetryTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self._tmp.cleanup()

    def ask(self, replies, cfg=None, role="programmer"):
        seen = []

        def responder(r, messages, n):
            seen.append(prompt_of(messages))
            return replies[min(n, len(replies) - 1)]

        wf = workflow(self._tmp.name, responder, cfg)
        os.makedirs(wf.run_dir)
        build = lambda fp: A.programmer_prompt(FRIGHTENED, "API", [], "def skill(state):\n    return None\n",
                                               "Evaluator status: rejected\n\nCritic feedback:\nUse .tile", fp, structured=True)
        parse = parse_proposal if role == "programmer" else None
        try:
            result = wf._ask(role, build, parse, os.path.join(wf.run_dir, "p"), {"candidate": "0_v1"})
        except SchemaError as e:
            result = e
        return wf, result, seen

    def test_missing_code_gets_a_targeted_repair_and_metadata_is_kept(self):
        wf, proposal, seen = self.ask([METADATA_ONLY, json.dumps({"source": "def skill(state):\n    return 2\n"})])
        self.assertEqual((proposal.name, proposal.source), ("chase_edible", "def skill(state):\n    return 2\n"))
        self.assertIn("single key \"source\"", seen[1])
        calls = wf.agents.recorder.calls
        self.assertTrue(calls[0]["structured"])
        self.assertEqual((calls[0]["parse"]["ok"], calls[1]["parse"]["ok"]), (False, True))
        self.assertEqual(calls[1]["parse"]["parsed"]["source"], "def skill(state):\n    return 2\n")

    def test_repair_reply_may_use_a_code_block(self):
        wf, proposal, _ = self.ask([METADATA_ONLY, CODE_ONLY])
        self.assertEqual((proposal.name, proposal.source), ("chase_edible", "def skill(state):\n    return None\n"))

    def test_malformed_json_is_shown_back_with_the_problem(self):
        wf, proposal, seen = self.ask(['{"name": "x", "source": "def skill(state):\n', json.dumps(dict(META, source="def skill(state):\n    return 3\n"))])
        self.assertEqual(proposal.source, "def skill(state):\n    return 3\n")
        self.assertIn("could not be read", seen[1])
        self.assertIn('{"name": "x"', seen[1])                                         # the earlier reply is quoted

    def test_behavioural_feedback_survives_every_retry(self):
        wf, err, seen = self.ask([METADATA_ONLY], fast_config(**{"discovery.format_retries": 2}))
        self.assertIsInstance(err, SchemaError)
        for text in seen:
            self.assertIn("Feedback to address in this revision:\nEvaluator status: rejected", text)
            self.assertIn("Critic feedback:\nUse .tile", text)
            self.assertIn("Your previous version:", text)
            self.assertIn(METRICS["frightened_distance_gain"][:60], text)
        self.assertNotIn("FORMAT PROBLEM", seen[0])
        self.assertTrue(all("FORMAT PROBLEM" in t for t in seen[1:]))

    def test_retry_budget_is_a_hard_limit(self):
        for retries in (0, 1, 3):
            wf, err, seen = self.ask(["I would rather chat."], fast_config(**{"discovery.format_retries": retries}))
            self.assertIsInstance(err, SchemaError)
            self.assertEqual((len(seen), err.attempts, len(wf.agents.recorder.calls)), (retries + 1, retries + 1, retries + 1))

    def test_cut_off_replies_are_reported_as_such(self):
        class Truncating(MockProvider):
            def complete(self, settings, messages, schema=None):
                r = super().complete(settings, messages, schema)
                r.finish_reason = "length"
                return r

        cfg = fast_config(**{"discovery.format_retries": 0})
        wf = build_workflow(cfg, Library(self._tmp.name), Truncating({"programmer": ['{"name": "x", "source": "def sk']}), evaluator=object())
        os.makedirs(wf.run_dir)
        with self.assertRaises(SchemaError) as cm:
            wf._ask("programmer", lambda fp: "p", parse_proposal, os.path.join(wf.run_dir, "p"), {})
        self.assertIn("cut off at the 2048-token limit", cm.exception.problems[0])


class RetrySeedTests(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(retry_seed(1, 0), 1)                                          # first call keeps the configured seed
        seeds = [retry_seed(1, k) for k in range(6)]
        self.assertEqual(len(set(seeds)), 6)
        self.assertEqual(seeds, [1] + [1 + RETRY_SEED_STRIDE * k for k in range(1, 6)])
        self.assertEqual(seeds, [retry_seed(1, k) for k in range(6)])                  # pure function of (seed, attempt)
        self.assertNotEqual(retry_seed(2, 1), retry_seed(1, 1))

    def test_seeds_reach_the_model_and_are_recorded_and_repeat_across_runs(self):
        def run_once(tmp):
            seen_seeds = []

            class Recording(MockProvider):
                def complete(self, settings, messages, schema=None):
                    seen_seeds.append(settings["seed"])
                    return super().complete(settings, messages, schema)

            cfg = fast_config(**{"discovery.format_retries": 2})
            wf = build_workflow(cfg, Library(tmp), Recording({"programmer": ["chat"]}), evaluator=object())
            os.makedirs(wf.run_dir)
            with self.assertRaises(SchemaError):
                wf._ask("programmer", lambda fp: "p", parse_proposal, os.path.join(wf.run_dir, "p"), {})
            return seen_seeds, [(c["seed"], c["settings"]["seed"], c["meta"]["seed"]) for c in wf.agents.recorder.calls]

        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            first, second = run_once(a), run_once(b)
        self.assertEqual(first, second)
        self.assertEqual(first[0], [retry_seed(1, k) for k in range(3)])
        self.assertEqual(first[1], [(s, s, s) for s in first[0]])

    def test_ollama_receives_seed_and_schema(self):
        seen = []

        def opener(req, timeout=None):
            seen.append((req.full_url, json.loads(req.data) if req.data else None))
            if req.full_url.endswith("/api/chat"):
                return FakeResponse({"message": {"content": "{}"}, "prompt_eval_count": 5, "eval_count": 7, "done_reason": "stop"})
            return FakeResponse({"models": []})

        settings = dcfg.agent_settings(dcfg.resolve({"llm": {"model": "m"}}), "programmer")
        agents = Agents(OllamaProvider(opener), {"programmer": settings})
        agents.invoke("programmer", [{"role": "user", "content": "x"}], {}, {"seed": retry_seed(1, 2), "schema": PROPOSAL_SCHEMA})
        chat = next(p for u, p in seen if u.endswith("/api/chat"))
        self.assertEqual((chat["options"]["seed"], chat["format"]), (retry_seed(1, 2), PROPOSAL_SCHEMA))
        call = agents.recorder.calls[0]
        self.assertEqual((call["finish_reason"], call["seed"], call["response"], call["messages"][0]["content"]),
                         ("stop", retry_seed(1, 2), "{}", "x"))
        self.assertEqual(settings["seed"], 1)                                          # the role's configured seed is unchanged
        agents.invoke("programmer", [{"role": "user", "content": "x"}])
        self.assertNotIn("format", [p for u, p in seen if u.endswith("/api/chat")][-1])   # no schema unless asked


# ---------------------------------------------------------------- end-to-end (evaluator) -------------------------------

@needs_native
class WorkflowReliabilityTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self._tmp.cleanup()

    def run_wf(self, programmer, cfg_over=None):
        from tests.test_discovery import make_evaluator
        seen = []

        def responder(role, messages, n):
            seen.append((role, prompt_of(messages)))
            replies = programmer if role == "programmer" else mock.SCRIPT[role]
            return replies[min(n, len(replies) - 1)]

        cfg = fast_config(**dict({"discovery.max_revisions": 2, "discovery.format_retries": 2}, **(cfg_over or {})))
        wf = workflow(self._tmp.name, responder, cfg, make_evaluator())
        return wf, wf.run(), seen

    def test_feedback_and_critique_survive_an_unreadable_revision_and_everything_is_recorded(self):
        wrong = mock._programmer("p", "d", "a", mock.V2_WRONG_DIRECTION)
        wf, summary, seen = self.run_wf([wrong, METADATA_ONLY, CODE_ONLY, wrong])
        cands = summary["objectives"][0]["candidates"]
        self.assertEqual([(c["version"], c["outcome"], c.get("format_retries_used")) for c in cands],
                         [(1, "rejected", 0), (2, "rejected", 1), (3, "duplicate", 0), (4, "duplicate", 0)])
        self.assertEqual(summary["status"], "rejected_budget_exhausted")
        programmer = [t for r, t in seen if r == "programmer"]
        first_try, repair = programmer[1], programmer[2]                               # revision 2: unreadable reply, then the repair
        for text in (first_try, repair):
            self.assertIn("Evaluator status: rejected", text)
            self.assertIn("Critic feedback", text)
            self.assertIn("farthest", text)                                            # v1's code is still the previous version
            self.assertIn(METRICS["pellet_distance_gain"][:50], text)
        self.assertIn("FORMAT PROBLEM", repair)
        self.assertNotIn("FORMAT PROBLEM", first_try)
        critic = [t for r, t in seen if r == "critic"]
        self.assertTrue(all("Ghost records are not tiles" in t and "How to read the evaluator report" in t for t in critic))
        for cid in ("0_v1", "0_v2"):
            self.assertTrue(os.path.exists(os.path.join(wf.run_dir, "candidates", cid, "critique.json")), cid)
        calls = jload(os.path.join(wf.run_dir, "llm_calls.json"))
        for c in calls:
            self.assertTrue({"messages", "response", "seed", "finish_reason", "prompt_tokens", "completion_tokens", "settings", "parse"} <= set(c), c["role"])
        self.assertEqual([c["parse"]["ok"] for c in calls[:2]], [False, True])        # scripted malformed objective, then a valid one
        self.assertEqual(calls[1]["parse"]["parsed"]["metric"], "pellet_distance_gain")   # curriculum output kept, parsed
        run = jload(os.path.join(wf.run_dir, "run.json"))
        self.assertEqual(run["retry_seeds"]["programmer"][:3], [retry_seed(1, k) for k in range(3)])

    def test_rates_distinguish_unreadable_replies_from_invalid_code(self):
        wf, summary, _ = self.run_wf([mock._programmer("p", "d", "a", mock.V1_FORBIDDEN_IMPORT),
                                      mock._programmer("p", "d", "a", mock.V2_WRONG_DIRECTION), "I would rather chat."])
        self.assertEqual(summary["status"], "rejected_malformed_responses")
        m = summary["metrics"]
        self.assertEqual((m["candidates_total"], m["candidates_evaluated"], m["malformed_responses"]), (3, 2, 1))
        self.assertAlmostEqual(m["malformed_response_rate"], 1 / 3)
        self.assertAlmostEqual(m["structurally_valid_rate"], 1 / 2)                    # over evaluated candidates only
        self.assertAlmostEqual(m["invalid_implementation_rate"], 1 / 2)
        self.assertEqual((m["format_retry_calls"], m["behavioural_revisions"]), (2, 1))
        p = m["per_role"]["programmer"]
        self.assertEqual((p["calls"], p["unreadable_replies"], p["retry_calls"], p["truncated_replies"]), (5, 3, 2, 0))
        self.assertEqual(m["per_role"]["curriculum"]["unreadable_replies"], 1)          # the scripted malformed objective reply

    def test_programmer_calls_are_bounded_by_both_budgets(self):
        wf, summary, seen = self.run_wf([mock._programmer("p", "d", "a", mock.V2_WRONG_DIRECTION)] + [METADATA_ONLY] * 50,
                                        {"discovery.max_revisions": 3, "discovery.format_retries": 1})
        n = sum(r == "programmer" for r, _ in seen)
        self.assertLessEqual(n, (1 + 3) * (1 + 1))
        self.assertEqual(n, 1 + 2)                                                     # v1 evaluated; v2 unreadable after 1 retry, then stop

    def test_runtime_errors_are_deduplicated_in_feedback(self):
        from tests.test_discovery import make_evaluator
        report = make_evaluator().evaluate(GHOST_RECORDS_V2, FRIGHTENED, 2, "t")        # the audited run's v2 on the same objective
        dev = report["stages"]["dev"]
        self.assertGreater(dev["errors"], 1)
        self.assertEqual(len(dev["error_counts"]), 1)
        lines = [l for l in report["feedback"].splitlines() if l.startswith("Runtime errors")]
        self.assertEqual(len(lines), 1)
        self.assertEqual(lines[0].count("nearest(): argument 'targets'"), 1)
        self.assertEqual(sum(e["count"] for e in dev["error_counts"]), dev["errors"])
        self.assertIn(f"[x{dev['errors']},", lines[0])
        self.assertFalse(report["accepted"])


if __name__ == "__main__":
    unittest.main()
