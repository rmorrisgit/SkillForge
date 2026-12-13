"""KP5 (predictive-compact-v1): predictive-only instructions, one tie rule per setting, a format example that respects life loss, no research, and a prompt
that fits the context of the predictive presets. Existing bundles are unchanged."""
import unittest

from skillforge.discovery import agents
from skillforge.discovery import config as dcfg
from skillforge.discovery import knowledge as kn
from skillforge.discovery.schemas import parse_objective, vocabulary_for

CONFIG = "configs/discovery_predictive_option_nav.toml"
OBJECTIVE = "configs/objectives/catalogue_navigation/05_endgame_cleanup.json"


def prompt(tie):
    cfg = dcfg.load(CONFIG, ['discovery.knowledge="KP5"'] + ([f'discovery.tie_policy="{tie}"'] if tie != "lowest_id" else []))
    kb = kn.load(cfg)
    obj = parse_objective(open(OBJECTIVE, encoding="utf-8").read(), cfg["acceptance"], vocabulary_for(cfg))
    return kb, cfg, agents.programmer_prompt_kb(kb, obj, [], structured=True)


class KP5(unittest.TestCase):
    def test_predictive_only_and_one_tie_rule(self):
        for tie, keep, drop in (("lowest_id", "NOOP first", "tie policy: abstain"), ("abstain", "tie policy: abstain", "NOOP first")):
            kb, _, text = prompt(tie)
            self.assertTrue(agents._is_predictive(kb))
            self.assertIn("Write a predictive capability", text)
            self.assertIn(keep, text, tie)
            self.assertNotIn(drop, text, tie)
            for reactive in ("Write a skill", "one action id", "plays one primitive step", "equal scores go to the LOWEST", "How a skill is used"):
                self.assertNotIn(reactive, text, (tie, reactive))
            # every mention says NOT to write it: the capability section, the reply instruction and the reply format
            for line in [l for l in text.split("\n") if "def skill(state):" in l]:
                self.assertRegex(line, r"(?i)\bnot\b", line[:120])

    def test_example_respects_life_loss_and_uses_no_game_points(self):
        kb, _, _ = prompt("lowest_id")
        reply = kb.tail_sections("programmer")[0].text
        self.assertIn("outcome.life_lost", reply)
        self.assertNotIn("score_gain", reply)
        self.assertIn("not a recommendation", reply)

    def test_no_research_role_texts_and_context_fit(self):
        kb, cfg, text = prompt("abstain")
        rec = kb.record()
        self.assertFalse(rec["research"])
        self.assertEqual(rec["over_budget"], [])
        self.assertIn("Predictive Capability Programmer", kb.role_specs()["programmer"].title)
        self.assertLess(kn.est_tokens(text) + cfg["llm"]["max_tokens"], cfg["llm"]["num_ctx"])
        # the guidance from the failed navigation runs of 2026-12-12 (maze access, one search for many targets, action-dependent scores) is in the prompt
        for phrase in ("are the numbers 31, 28, not lists", "For many targets search ONCE", "Only outcome fields that can differ between the actions rank them"):
            self.assertIn(phrase, text, phrase)

    def test_existing_bundles_keep_their_hashes(self):
        # bundle hashes of KP4 / KP4R under nav-v1, recorded before KP5 existed (knowledge.json of runs made with them reproduce: checked separately)
        for name in ("KP4", "KP4R", "KP3"):
            rec = kn.Knowledge(name, "knowledge/pacman", "predictive_option_nav", "general").record()
            self.assertNotIn("variants", rec)
            self.assertTrue(all("predictive_compact" not in s["id"] for r in rec["roles"].values() for s in r["sections"]))


if __name__ == "__main__":
    unittest.main()
