"""tie-abstain-v2 (skillforge/predictive/ties.py, Simulator.future_groups): ties abstain only between DIFFERENT simulated futures; inputs with VERIFIED
identical futures count as one option, represented by the lowest legal action id. v1 sources, records and knowledge are unchanged."""
import os
import unittest
from types import SimpleNamespace

from skillforge.discovery import config as dcfg
from skillforge.discovery import knowledge as kn
from skillforge.discovery.workflow import _pipeline_record
from skillforge.predictive import ties
from skillforge.predictive.language import WRAPPER, compose, scoring_part
from skillforge.predictive.simulator import _merged
from skillforge.skills.runtime import compile_skill, source_hash
from skillforge.skills.library import resolve_path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAV = os.path.join(ROOT, "configs", "discovery_predictive_option_nav.toml")
SCORE = "HORIZON = 12\n\ndef score(state, outcome):\n    if outcome.game_over:\n        return None\n    return outcome.pellets_eaten\n"


def pick(wrapper, scores, groups=None):
    """Run a skeleton's selection loop with scripted outcomes (plain restricted Python; predict and future_groups are replaced by lists)."""
    body = (wrapper.replace("predict(state, HORIZON, CONTINUATION)", "OUTCOMES").replace("future_groups(state, HORIZON, CONTINUATION)", "GROUPS"))
    env = {"OUTCOMES": [SimpleNamespace(action=a) for a in range(len(scores))], "GROUPS": groups if groups is not None else list(range(len(scores))),
           "applies": lambda s: True, "score": lambda s, o: scores[o.action], "HORIZON": 1, "CONTINUATION": "keep"}
    exec(body, env)
    return env["skill"](None)


class Skeleton(unittest.TestCase):
    def test_v1_is_unchanged_and_v2_is_a_separate_selectable_implementation(self):
        src = compose(SCORE)
        v1, v2 = ties.apply_policy(src, "abstain"), ties.apply_policy(src, "abstain_v2")
        self.assertEqual(v1, ties.abstain_on_ties(src)[0])                       # v1 output exactly as before
        self.assertIn(ties.WRAPPER_TIE_ABSTAIN, v1)
        self.assertEqual(ties.record_of(v1), {"tie_policy": {"policy": "abstain", "version": "tie-abstain-v1"}})
        self.assertEqual(ties.record_of(v2), {"tie_policy": {"policy": "abstain_v2", "version": "tie-abstain-v2"}})
        self.assertEqual((ties.policy_of(src), ties.policy_of(v1), ties.policy_of(v2)), (None, "abstain", "abstain_v2"))
        self.assertTrue(ties.uses_abstain(v2) and ties.uses_abstain(v1))
        self.assertEqual(len({source_hash(src), source_hash(v1), source_hash(v2)}), 3)
        self.assertEqual(scoring_part(v2), scoring_part(src))
        self.assertEqual(compile_skill(v2).kind, "predictive")
        self.assertEqual(ties.abstain_on_ties_v2(v1)[0], v2)                     # a v1 source re-evaluated under v2 is the same v2 source
        self.assertFalse(ties.abstain_on_ties_v2("def skill(state):\n    return None\n")[1])
        with self.assertRaises(ValueError):
            ties.apply_policy("def skill(state):\n    return None\n", "abstain_v2")
        # the exp_001 v1 source on disk still reads as v1
        path = resolve_path("runs/ra_experimental_library/skills/exp_001/v1/skill.py")
        self.assertIsNotNone(path)
        with open(path, encoding="utf-8") as f:
            self.assertEqual(ties.policy_of(f.read()), "abstain")

    def test_ties_between_identical_futures_do_not_abstain_and_ties_between_different_futures_do(self):
        for scores, groups, v1, v2 in (
                ([3, 3, 3, 1, 3], [0, 0, 0, 3, 0], None, 0),      # NOOP, heading and blocked inputs: one future -> its lowest legal id
                ([1, 3, 3, 1, 3], [0, 1, 1, 3, 1], None, 1),      # the representative is the lowest best-scoring member (1), not NOOP
                ([3, 1, 1, 3, 1], [0, 1, 1, 3, 1], None, None),   # two different futures share the best score: still abstain
                ([3, 3, 3, 3, 3], [0, 1, 2, 3, 4], None, None),   # equal scores without verified equivalence are never merged
                ([2, 5, 2, 1, 2], [0, 1, 0, 3, 0], 1, 1),         # a unique best is played by both
                ([4, 4, 3, 4, 4], [0, 0, 2, 0, 0], None, 0),
                ([None, 2, 2, None, 1], [0, 1, 1, 3, 4], None, 1),
                ([None, None, None, None, None], [0, 1, 2, 3, 4], None, None),
                ([3, 4, 3, 3, 3], [0, 0, 0, 0, 0], 1, 1)):        # a group member scoring higher (score reads outcome.action) is played
            self.assertEqual(pick(ties.WRAPPER_TIE_ABSTAIN, scores), v1, (scores, groups))
            self.assertEqual(pick(ties.WRAPPER_TIE_ABSTAIN_V2, scores, groups), v2, (scores, groups))
            self.assertEqual(pick(WRAPPER, scores), next((a for a, s in enumerate(scores) if s is not None and s == max(x for x in scores if x is not None)), None)
                             if any(s is not None for s in scores) else None)

    def test_merge_needs_identical_observations_up_to_an_identical_native_state(self):
        o, p, q = b"obs", b"other", b"state"
        self.assertTrue(_merged([(o, b"a"), (o, q)], [(o, b"b"), (o, q)]))       # states differ at step 0 (input) and are identical from step 1
        self.assertTrue(_merged([(o, q)], [(o, q)]))
        self.assertFalse(_merged([(o, b"a"), (p, q)], [(o, b"b"), (o, q)]))      # observed something different before merging
        self.assertFalse(_merged([(o, b"a"), (o, b"c")], [(o, b"b"), (o, b"d")]))   # never identical within the replayed steps
        self.assertFalse(_merged([(o, b"a")], [(o, b"b"), (o, q)]))


class Engine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from skillforge.discovery.scenarios import collect_scenarios
        from skillforge.predictive.simulator import Simulator
        cls.scen = collect_scenarios(101, 40, 3, 30, with_snapshots=True)
        cls.sim = Simulator()

    @classmethod
    def tearDownClass(cls):
        cls.sim.close()

    def full_end_state(self, snapshot, first, horizon):
        env = self.sim.env
        env.restore_state(snapshot)
        lives0, level0 = env._obs.lives, env._obs.level
        for t in range(horizon):
            done = env._lib.pm_step(int(first if t == 0 else env._lib.pm_bfs_action()), env.frame_skip, env._pobs)
            if env._obs.lives < lives0 or done or env._obs.level != level0:
                break
        return env.save_state().data

    def test_groups_are_verified_identical_futures_with_a_legal_lowest_representative(self):
        nontrivial = 0
        for s in self.scen:
            _, outs = self.sim.rollouts(s.snapshot, 20, "controller")
            groups = self.sim.future_groups(s.snapshot, 20, "controller", outs)
            by = {o["action"]: o for o in outs}
            self.assertEqual(sorted(groups), sorted(by))                         # exactly the legal actions
            members = {}
            for a, r in groups.items():
                members.setdefault(r, []).append(a)
            for r, ms in members.items():
                self.assertEqual(r, min(ms))
                self.assertIn(r, by)
                strip = lambda o: {k: v for k, v in o.items() if k != "action"}
                for a in ms:
                    self.assertEqual(strip(by[a]), strip(by[r]), (s.index, a, r))
                    self.assertEqual(self.full_end_state(s.snapshot, a, 20), self.full_end_state(s.snapshot, r, 20), (s.index, a, r))   # whole horizon
                nontrivial += len(ms) >= 3
        self.assertGreater(nontrivial, 0, "expected states where a blocked input joins NOOP and the heading")

    def test_v2_only_changes_decisions_where_v1_abstained_on_identical_futures(self):
        from skillforge.predictive.simulator import SimContext
        from skillforge.skills.api import build_state
        src = compose(SCORE)
        v1, v2 = compile_skill(ties.apply_policy(src, "abstain")), compile_skill(ties.apply_policy(src, "abstain_v2"))
        changed = 0
        for s in self.scen:
            state = lambda: build_state(s.raw, s.ticks, "stationary", timers=s.timers, sim=SimContext(self.sim, snapshot=s.snapshot))
            r1, r2 = v1.run(state(), 20000), v2.run(state(), 20000)
            self.assertIsNone(r1.error_kind)
            self.assertIsNone(r2.error_kind, r2.error)
            if r1.usable:
                self.assertEqual(r2.action, r1.action, s.index)                 # a unique best is unchanged
            if not r2.usable:
                self.assertFalse(r1.usable, s.index)                            # v2 abstains only where v1 did
            changed += r2.usable and not r1.usable
        self.assertGreater(changed, 0)


class Selection(unittest.TestCase):
    def test_config_provenance_and_knowledge(self):
        cfg = dcfg.load(NAV, ['discovery.tie_policy="abstain_v2"', 'discovery.knowledge="KP5"'])
        self.assertEqual(_pipeline_record(cfg["discovery"])["tie_policy"], {"policy": "abstain_v2", "version": "tie-abstain-v2"})
        v1cfg = dcfg.load(NAV, ['discovery.tie_policy="abstain"', 'discovery.knowledge="KP5"'])
        self.assertEqual(_pipeline_record(v1cfg["discovery"])["tie_policy"], {"policy": "abstain", "version": "tie-abstain-v1"})
        self.assertEqual(dcfg.protocol_hash(cfg, "4"), dcfg.protocol_hash(v1cfg, "4"))       # acceptance unchanged
        kb = kn.load(cfg)
        rec = kb.record()
        self.assertEqual(rec["variants"], {"tie_policy": {"value": "abstain_v2", "version": "tie-abstain-v2"}})
        self.assertEqual(rec["over_budget"], [])
        text = "\n".join(s.text for r in kn.ROLES for s in kb.sections(r))
        self.assertIn("tie policy: abstain v2", text)
        self.assertIn("count as ONE option", text)
        self.assertNotIn("NOOP first", text)
        self.assertEqual(kn.load(v1cfg).record()["variants"]["tie_policy"]["version"], "tie-abstain-v1")
        with self.assertRaises(kn.KnowledgeError):                                         # bundles without v2 text refuse the setting
            kn.Knowledge("KP4", "knowledge/pacman", "predictive_option_nav", "general", variants={"tie_policy": "abstain_v2"})
        with self.assertRaises(dcfg.DiscoveryConfigError):
            dcfg.load(None, ['discovery.tie_policy="abstain_v2"'])                         # reactive


if __name__ == "__main__":
    unittest.main()
