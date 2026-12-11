"""Knowledge levels K3 / K3R / KP3 / KP3R (docs/KNOWLEDGE.md): the recorded bundles are unchanged, each new bundle differs from its neighbour
only by what it is meant to add, autonomous bundles carry no human strategy, the research text is tagged and sourced, the maze map matches the
engine, and realistic prompts fit the recommended context window."""
import os
import re
import unittest

from skillforge.discovery import agents as agent_mod
from skillforge.discovery import config as dcfg
from skillforge.discovery import knowledge as kn
from tests.helpers import needs_native

ROOT = dcfg.ROOT
SPEEDRUN = os.path.join(ROOT, "configs", "discovery_ppo_speedrun.toml")
ROLES = ("curriculum", "programmer", "critic")
AUTONOMOUS = ("K1", "K1P", "K1R", "K2", "K3", "KP3", "KP4", "KP4C")
RESEARCH = ("K3R", "KP3R", "KP4R")
STRATEGY_DERIVED_FIELDS = ("end_safe_tiles", "end_isolated_pellets", "isolated_pellets_start", "dangerous_near_power_pellet")
RECOMMENDED_NUM_CTX = 20480


def kb(name, path=SPEEDRUN):
    cfg = dcfg.load(path)
    cfg["discovery"]["knowledge"] = name
    return kn.load(cfg)


def ids(k, role):
    return [s.id for s in k.sections(role) + k.tail_sections(role)]


class RecordedBundlesUnchangedTests(unittest.TestCase):
    # bundle_sha256 (first 16 hex digits) of the speedrun configuration, captured from commit ae5b2ec before K3 existed. A change here means a
    # recorded experimental condition changed.
    PINNED = {"K1": "f261d8cc46d49ae8", "K1P": "fc220c2282f26bc6", "K1R": "906442825ddaf067", "K2": "f72de8f05102b9be", "KP": "487b63e037103788"}

    def test_recorded_bundles_keep_their_hashes(self):
        for name, h in self.PINNED.items():
            self.assertEqual(kb(name).record()["bundle_sha256"][:16], h, name)


class LevelStructureTests(unittest.TestCase):
    def test_k3_contains_k2_and_only_adds_mechanics(self):
        for role in ROLES:
            k2 = [i for i in ids(kb("K2"), role) if i != "mechanics.md#Hypotheses (untested)"]   # K2's strategic speculation is dropped
            k3 = ids(kb("K3"), role)
            self.assertEqual([i for i in k3 if i in k2], k2, role)                       # every other K2 section, in order
            self.assertTrue(all(i.startswith("mechanics.md#") for i in k3 if i not in k2), role)
        self.assertNotIn("mechanics.md#Hypotheses (untested)", ids(kb("K3"), "curriculum"))   # strategic speculation is not mechanics

    def test_research_bundles_add_only_research(self):
        for base, research in (("K3", "K3R"), ("KP3", "KP3R")):
            for role in ROLES:
                a, b = ids(kb(base), role), ids(kb(research), role)
                extra = [i for i in b if i not in a]
                missing = [i for i in a if i not in b]
                if base == "KP3" and role != "curriculum":                              # the full outcome table replaces the plain one
                    self.assertEqual(missing, ["predictive.md#Predictive capabilities, plain outcomes"], role)
                    extra.remove("predictive.md#Predictive capabilities")
                else:
                    self.assertEqual(missing, [], (research, role))
                self.assertTrue(extra and all(i.startswith("research.md#") for i in extra), (research, role, extra))

    def test_every_role_of_a_research_bundle_gets_every_research_section(self):
        names = [h for h in kn.split_sections(open(os.path.join(ROOT, "knowledge", "pacman", "research.md"), encoding="utf-8").read())
                 if h.startswith("Research:")]
        self.assertGreaterEqual(len(names), 12)
        for name in RESEARCH:
            for role in ROLES:
                got = [i.split("#", 1)[1] for i in ids(kb(name), role) if i.startswith("research.md#")]
                self.assertEqual(got, names, (name, role))


class IndependenceTests(unittest.TestCase):
    def test_autonomous_bundles_carry_no_research_and_no_strategy_derived_fields(self):
        for name in AUTONOMOUS:
            k = kb(name)
            self.assertFalse(k.research, name)
            for role in ROLES:
                text = k.text(role)
                self.assertNotIn("Research:", text, (name, role))
                for field in STRATEGY_DERIVED_FIELDS:
                    self.assertNotIn(field, text, (name, role, field))

    def test_research_bundles_are_research_guided_and_name_their_sources(self):
        for name in RESEARCH:
            rec = kb(name).record()
            self.assertTrue(rec["research"], name)
            self.assertIn("S-szita-2007", rec["knowledge_sources"])
            self.assertIn("S-robles-lucas-2009", rec["knowledge_sources"])
        for field in STRATEGY_DERIVED_FIELDS:
            self.assertIn(field, kb("KP3R").text("programmer"))

    def test_kp_still_documents_the_derived_fields(self):
        # KP is a recorded condition and is left unchanged; docs/KNOWLEDGE.md reports that its outcome table carries strategy-derived fields.
        self.assertIn("end_safe_tiles", kb("KP").text("programmer"))


class ResearchTextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(os.path.join(ROOT, "knowledge", "pacman", "research.md"), encoding="utf-8") as f:
            cls.sections = {h: t for h, t in kn.split_sections(f.read()).items() if h.startswith("Research:")}
        with open(os.path.join(ROOT, "docs", "KNOWLEDGE.md"), encoding="utf-8") as f:
            cls.doc = f.read()

    def test_every_statement_is_tagged_and_every_section_sourced(self):
        tags = ("[published]", "[practice]", "[engine]", "[repository]", "[hypothesis]")
        for name, text in self.sections.items():
            if name == "Research: evidence tags":
                continue
            bullets = [l for l in text.split("\n") if l.startswith("- ")]
            self.assertTrue(bullets, name)
            for b in bullets:
                self.assertTrue(b[2:].startswith(tags), (name, b[:60]))
            self.assertRegex(text, r"\nSources: \S", name)

    def test_every_source_id_is_documented(self):
        for name, text in self.sections.items():
            for line in text.split("\n"):
                if line.startswith("Sources:"):
                    for sid in (x.strip() for x in line[len("Sources:"):].split(",")):
                        self.assertIn(f"`{sid}`", self.doc, (name, sid))

    def test_no_code_and_no_complete_method(self):
        for name, text in self.sections.items():
            self.assertNotIn("```", text, name)
            self.assertNotIn("def ", text, name)
            self.assertNotRegex(text, r"\b(first_action|distance_map|shortest_path|danger_tiles)\(", name)


@needs_native
class MazeMapTests(unittest.TestCase):
    def test_map_and_junctions_match_the_engine(self):
        from pacman_gym.env import PacmanEnv
        with open(os.path.join(ROOT, "knowledge", "pacman", "mechanics.md"), encoding="utf-8") as f:
            sec = kn.split_sections(f.read())["Maze map"]
        rows = {}
        for line in sec.split("```")[1].split("\n"):
            m = re.match(r"^\s?(\d{1,2}) (.*)$", line)
            if m and len(m.group(1)) <= 2 and not line.startswith("   0"):
                rows[int(m.group(1))] = m.group(2).ljust(28)
        env = PacmanEnv()
        try:
            obs, _ = env.reset()
        finally:
            env.close()
        tiles = obs["tiles"]
        ch = {0: " ", 1: "#", 2: ".", 3: "o", 4: "-"}
        self.assertEqual(sorted(rows), list(range(31)))
        for y in range(31):
            self.assertEqual(rows[y], "".join(ch[int(v)] for v in tiles[y]), y)
        open_ = lambda x, y: 0 <= y < 31 and tiles[y][x % 28] in (0, 2, 3)
        start, seen, stack = (13, 23), {(13, 23)}, [(13, 23)]
        while stack:
            x, y = stack.pop()
            for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
                n = ((x + dx) % 28, y + dy)
                if open_(*n) and n not in seen:
                    seen.add(n)
                    stack.append(n)
        junctions = sorted((t for t in seen if sum(open_((t[0] + dx) % 28, t[1] + dy) for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0))) >= 3),
                           key=lambda t: (t[1], t[0]))
        listed = [tuple(int(v) for v in m) for m in re.findall(r"\((\d+),(\d+)\)", sec.split("Junctions")[1].split("\n")[0])]
        self.assertEqual(listed, junctions)
        self.assertEqual(sum(1 for x in list(range(6)) + list(range(22, 28)) if tiles[14][x] in (2, 3)), 0)   # no pellet in the tunnel zone


class PromptSizeTests(unittest.TestCase):
    """Realistic worst-case prompts (previous code, evaluator feedback, a version table and evidence examples) plus the reply budget fit the
    recommended context window with room to spare; the reply budget is the configured max_tokens."""

    def test_realistic_prompts_fit_the_recommended_window(self):
        import json
        from skillforge.discovery import mock
        from skillforge.discovery.schemas import parse_objective
        obj = parse_objective(json.dumps(mock.OBJECTIVE), {"min_effect_floor": 0.3, "min_coverage_floor": 0.1})
        acc = dcfg.resolve({})["acceptance"]
        ctx = {"baseline": {}, "library": {"accepted_skills": [], "recent_attempts": [{"signature": "x/y"}] * 6}, "research_inputs": {},
               "trajectory_evidence": {"how_to_read": "E" * 2500}}
        navcfg = os.path.join(ROOT, "configs", "discovery_predictive_option_nav.toml")
        for name, path in [(n, SPEEDRUN) for n in ("K3", "K3R", "KP3", "KP3R")] + [(n, navcfg) for n in ("KP3", "KP4", "KP4R", "KP4C")]:
            k = kb(name, path)
            prompts = {"curriculum": agent_mod.curriculum_prompt_kb(k, ctx, acc),
                       "programmer": agent_mod.programmer_prompt_kb(k, obj, [], "x = 1\n" * 60, "F" * 4600, None, structured=True,
                                                                    comparison="C" * 1500, evidence="E" * 1800),
                       "critic": agent_mod.critic_prompt_kb(k, obj, "x = 1\n" * 60, "F" * 4600, None, None, "C" * 1500)}
            for role, p in prompts.items():
                total = kn.est_tokens(p) + 2048
                self.assertLess(total, 0.85 * RECOMMENDED_NUM_CTX, (name, role, total))

    def test_budgets_hold(self):
        for name in ("K3", "K3R", "KP3", "KP3R"):
            self.assertEqual(kb(name).budget_report(), [], name)
        navcfg = os.path.join(ROOT, "configs", "discovery_predictive_option_nav.toml")
        for name in ("KP3", "KP3R", "KP4", "KP4R", "KP4C"):
            self.assertEqual(kb(name, navcfg).budget_report(), [], name)               # under the option-nav protocol section too


class ReliabilityBundleTests(unittest.TestCase):
    NAV = os.path.join(ROOT, "configs", "discovery_predictive_option_nav.toml")

    def test_kp4_family_adds_reliability_and_only_that(self):
        has = lambda k, role, part: any(part in i for i in ids(k, role))
        for name in ("KP4", "KP4R", "KP4C"):
            k = kb(name, self.NAV)
            for role in ("programmer", "critic"):
                for sec in ("fields and metrics", "None, empty collections", "cost limits", "ties and degenerate"):
                    self.assertTrue(has(k, role, sec), (name, role, sec))
            self.assertFalse(has(k, "curriculum", "reliability.md"), name)
            self.assertTrue(has(k, "programmer", "protocol:predictive_option_nav"), name)       # the protocol's own section, not the one-step guide
        base = {"KP4": "KP3", "KP4R": "KP3R"}
        for new, old in base.items():
            for role in ROLES:
                rest = [i for i in ids(kb(new, self.NAV), role) if "reliability.md" not in i]
                self.assertEqual(rest, ids(kb(old, self.NAV), role), (new, role))               # KP4 = KP3 + reliability, KP4R = KP3R + reliability
        c = kb("KP4C", self.NAV)
        self.assertFalse(c.research)
        self.assertFalse(any("mechanics.md" in i or "research.md" in i for r in ROLES for i in ids(c, r)))
        self.assertTrue(kb("KP4R", self.NAV).research)
        self.assertFalse(kb("KP4", self.NAV).research)


class LevelsDesignTests(unittest.TestCase):
    def test_levels_arms_use_one_window_and_state_their_input_class(self):
        from diagnostics import knowledge_pilot as kp
        expected = {("K1", "curriculum"): "autonomous", ("K3", "curriculum"): "autonomous", ("K3R", "curriculum"): "research_guided",
                    ("K1", "flee"): "human_objective", ("K3", "flee"): "human_objective", ("K3R", "flee"): "human_objective_research_guided"}
        for (bundle, mode), cls in expected.items():
            _, cmd = kp.command(bundle, mode, 1, "runs/x", python="py", num_ctx=kp.LEVEL_NUM_CTX, firewall=True)
            self.assertIn(f"discovery.require_input_class={cls}", cmd)
            self.assertIn(f"llm.num_ctx={RECOMMENDED_NUM_CTX}", cmd)
        _, pilot = kp.command("K2", "flee", 1)                                          # the original pilot is unchanged
        self.assertIn("llm.num_ctx=12288", pilot)
        self.assertFalse(any("require_input_class" in c for c in pilot))


if __name__ == "__main__":
    unittest.main()
