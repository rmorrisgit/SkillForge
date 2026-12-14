"""Skill language, state API, execution boundaries and limits. Needs no native core, no LLM."""
import unittest

from skillforge.skills import SkillValidationError, compile_skill, source_hash
from skillforge.skills.api import build_state
from skillforge.skills.lang import MAX_SOURCE_CHARS
from tests.helpers import clone, synthetic_raw


def run(src, raw=None, **kw):
    return compile_skill(src).run(build_state(raw or synthetic_raw(), **kw))


class StateApiTests(unittest.TestCase):
    def test_raw_state_extraction(self):
        raw = synthetic_raw(player=(5, 7), direction=2, ghosts=[((9, 7), 1), ((3, 3), 3)])
        s = build_state(raw, ticks=123)
        self.assertEqual(s.get("player").get("tile"), (5, 7))
        self.assertEqual(s.get("player").get("direction"), 3)             # pacman.c dir 2 (left) -> action LEFT = 3
        g = s.get("ghosts")
        self.assertEqual((g[0].get("tile"), g[0].get("dangerous"), g[0].get("frightened")), ((9, 7), True, False))
        self.assertEqual((g[1].get("tile"), g[1].get("dangerous"), g[1].get("frightened")), ((3, 3), False, True))
        self.assertEqual(s.get("time").get("ticks"), 123)
        self.assertEqual(s.get("pellets_remaining"), 8 + 1)               # eight dots and one power pellet
        self.assertEqual(s.get("power_pellets"), ((3, 3),))
        self.assertEqual(len(s.get("tiles")), 31)
        self.assertEqual(len(s.get("tiles")[0]), 28)

    def test_primitive_action_ids_and_legal_actions(self):
        s = build_state(synthetic_raw(), mask_mode="none")
        self.assertEqual(s.get("legal_actions"), (0, 1, 2, 3, 4))
        walled = synthetic_raw(player=(1, 5), direction=2)                # facing left into the border wall
        s2 = build_state(walled, mask_mode="stationary")
        self.assertTrue(s2.get("player").get("blocked"))
        self.assertNotIn(0, s2.get("legal_actions"))
        self.assertNotIn(3, s2.get("legal_actions"))
        self.assertIn(4, s2.get("legal_actions"))

    def test_state_is_read_only_and_only_immutable_data(self):
        s = build_state(synthetic_raw())
        with self.assertRaises(AttributeError):
            s.player = None
        for src in ("def skill(state):\n    state.player = 1\n    return None",
                    "def skill(state):\n    state.legal_actions.append(1)\n    return None"):
            try:
                r = run(src)
                self.assertIsNotNone(r.error_kind)                       # tuples have no append
            except SkillValidationError:
                pass

    def test_skills_see_no_features_v2_or_future_information(self):
        s = build_state(synthetic_raw())
        self.assertEqual(sorted(s._fields), sorted(["tiles", "maze", "player", "ghosts", "pellets_remaining", "power_pellets",
                                                     "stats", "level", "time", "legal_actions"]))       # API 2 adds `level` (current timing facts only)

    def test_helpers_and_tunnel(self):
        raw = synthetic_raw()
        raw["tiles"][14, 0] = raw["tiles"][14, 27] = 0                    # open tunnel row 14
        s = build_state(raw)
        r = run("def skill(state):\n    return step(state, (0, 14), LEFT) == (27, 14) and RIGHT or None", raw)
        self.assertEqual(r.action, 4)
        r = run("def skill(state):\n    return maze_distance(state, (1, 14), (26, 14)) == 3 and UP or None", raw)
        self.assertEqual(r.action, 1)                                     # 1 -> 0 -> 27 -> 26 through the tunnel
        self.assertEqual(s.get("maze").get("tunnel_rows"), (14,))

    def test_helper_argument_validation(self):
        r = run("def skill(state):\n    return maze_distance(state, (99, 99), (1, 1))")
        self.assertEqual(r.error_kind, "bad_argument")
        r = run("def skill(state):\n    return distance_map(5, (1, 1))")
        self.assertEqual(r.error_kind, "bad_argument")


class ExecutionTests(unittest.TestCase):
    def test_returns_action_or_not_applicable(self):
        self.assertEqual(run("def skill(state):\n    return UP").action, 1)
        r = run("def skill(state):\n    return None")
        self.assertIsNone(r.action)
        self.assertFalse(r.applicable)

    def test_invalid_actions_are_rejected(self):
        for ret in ("9", "-1", "'up'", "True", "1.0", "(1,)", "[1]"):
            r = run(f"def skill(state):\n    return {ret}")
            self.assertEqual(r.error_kind, "invalid_output", ret)
            self.assertFalse(r.usable)

    def test_masked_action_is_not_usable(self):
        raw = synthetic_raw(player=(1, 5), direction=2)                   # stopped: NOOP and LEFT are masked
        r = run("def skill(state):\n    return NOOP", raw)
        self.assertTrue(r.applicable and r.masked and not r.usable)
        self.assertTrue(run("def skill(state):\n    return RIGHT", raw).usable)

    def test_deterministic_and_stateless(self):
        src = "COUNT = 3\ndef skill(state):\n    x = COUNT\n    x += 1\n    return x\n"
        sk = compile_skill(src)
        st = build_state(synthetic_raw())
        self.assertEqual({sk.run(st).action for _ in range(5)}, {4})      # a call cannot change the next call's constants

    def test_no_hidden_state_between_calls(self):
        sk = compile_skill("def skill(state):\n    seen = []\n    seen.append(1)\n    return len(seen)\n")
        st = build_state(synthetic_raw())
        self.assertEqual([sk.run(st).action for _ in range(3)], [1, 1, 1])

    def test_set_iteration_is_order_independent(self):
        sk = compile_skill("def skill(state):\n    for x in {4, 2, 3}:\n        return x\n")
        self.assertEqual(sk.run(build_state(synthetic_raw())).action, 2)

    def test_language_features_work(self):
        src = '''
def best(options):
    return max(options, key=lambda o: (o[1], -o[0]), default=None)

def skill(state):
    pairs = [(a, len(neighbors(state, t))) for a, t in moves(state, state.player.tile)]
    seen = set()
    queue = [state.player.tile]
    while queue:
        t = queue.pop(0)
        if t in seen:
            continue
        seen.add(t)
        if len(seen) > 5:
            break
        queue.extend(neighbors(state, t))
    choice = best(pairs)
    return choice[0] if choice else None
'''
        r = run(src)
        self.assertIsNone(r.error_kind, r.error)
        self.assertIn(r.action, range(5))


class RestrictionTests(unittest.TestCase):
    """Generated code is untrusted: each of these must be refused statically or fail safely at run time."""

    def assertBlocked(self, src):
        try:
            r = run(src)
        except SkillValidationError:
            return
        self.assertIsNotNone(r.error_kind, f"was not blocked: {src!r}")
        self.assertFalse(r.usable)

    def test_imports_and_dangerous_names(self):
        for src in ("import os\ndef skill(state):\n    return None",
                    "from os import system\ndef skill(state):\n    return None",
                    "def skill(state):\n    __import__('os')\n    return None",
                    "def skill(state):\n    open('x.txt')\n    return None",
                    "def skill(state):\n    eval('1')\n    return None",
                    "def skill(state):\n    exec('x=1')\n    return None",
                    "def skill(state):\n    print(1)\n    return None",
                    "def skill(state):\n    getattr(state, 'tiles')\n    return None",
                    "def skill(state):\n    globals()\n    return None",
                    "def skill(state):\n    compile('1', 'x', 'eval')\n    return None"):
            with self.assertRaises(SkillValidationError, msg=src):
                compile_skill(src)

    def test_attribute_escapes(self):
        for src in ("def skill(state):\n    return ().__class__.__bases__",
                    "def skill(state):\n    return state.__dict__",
                    "def skill(state):\n    return state._fields",
                    "def skill(state):\n    return state._host",
                    "def skill(state):\n    return moves.__globals__",
                    "def skill(state):\n    x = [].append.__self__\n    return None"):
            with self.assertRaises(SkillValidationError, msg=src):
                compile_skill(src)

    def test_runtime_escape_attempts_fail_safely(self):
        self.assertBlocked("def skill(state):\n    return state.nonexistent")
        self.assertBlocked("def skill(state):\n    return state['legal_actions'].__len__()")
        self.assertBlocked("def skill(state):\n    return 'abc'.upper()")
        self.assertBlocked("def skill(state):\n    return (1).real")
        self.assertBlocked("def skill(state):\n    f = moves\n    return f.fn")
        self.assertBlocked("def skill(state):\n    return state.legal_actions[99]")
        self.assertBlocked("def skill(state):\n    return len(5)")

    def test_forbidden_constructs(self):
        for src in ("class A:\n    pass\ndef skill(state):\n    return None",
                    "def skill(state):\n    try:\n        return 1\n    except Exception:\n        return None",
                    "def skill(state):\n    with x:\n        pass",
                    "def skill(state):\n    global G\n    return None",
                    "def skill(state):\n    return f'{state}'",
                    "def skill(state):\n    return (yield)",
                    "def skill(state):\n    return 2 ** 3",
                    "def skill(state):\n    return 1 << 3",
                    "def skill(state):\n    def inner():\n        return 1\n    return inner()",
                    "@staticmethod\ndef skill(state):\n    return None",
                    "def skill(state):\n    return (y := 1)",
                    "import sys\nx = sys.exit()\ndef skill(state):\n    return None",
                    "x = open('f')\ndef skill(state):\n    return None",
                    "def skill(state):\n    return None\nskill(None)"):
            with self.assertRaises(SkillValidationError, msg=src):
                compile_skill(src)

    def test_malformed_implementations(self):
        for src in ("", "def skill(state:\n", "x = 1", "def skill():\n    return 1", "def skill(a, b):\n    return 1",
                    "def other(state):\n    return 1", "\x00", "def skill(state):\n    return undefined_name"):
            with self.assertRaises(SkillValidationError, msg=repr(src)):
                compile_skill(src)

    def test_size_limits(self):
        with self.assertRaises(SkillValidationError):
            compile_skill("def skill(state):\n    return None\n" + "# x\n" * MAX_SOURCE_CHARS)
        deep = "def skill(state):\n    return " + "(" * 150 + "1" + ")" * 150
        try:
            compile_skill(deep)
        except SkillValidationError:
            pass                                                         # rejected statically is fine; it must not crash
        with self.assertRaises(SkillValidationError):
            compile_skill("def skill(state):\n    return " + "-" * 300 + "1")

    def test_computational_limits(self):
        r = run("def skill(state):\n    while True:\n        pass")
        self.assertEqual(r.error_kind, "budget")
        r = run("def skill(state):\n    for i in range(1000000):\n        x = i\n    return None")
        self.assertEqual(r.error_kind, "budget")
        r = run("def skill(state):\n    xs = [1]\n    while True:\n        xs = xs + xs")
        self.assertEqual(r.error_kind, "memory")
        r = run("def skill(state):\n    xs = []\n    for i in range(100000):\n        xs.append(i)\n    return None")
        self.assertIn(r.error_kind, ("memory", "budget"))
        r = run("def skill(state):\n    return skill(state)")
        self.assertEqual(r.error_kind, "budget")                         # recursion bounded by the call-depth limit
        r = run("def skill(state):\n    x = 10\n    for i in range(40):\n        x = x * x\n    return None")
        self.assertEqual(r.error_kind, "overflow")
        r = run("def skill(state):\n    return 1 // 0")
        self.assertEqual(r.error_kind, "zero_division")

    def test_helpers_are_charged_so_they_cannot_bypass_the_budget(self):
        sk = compile_skill("def skill(state):\n    for i in range(100000):\n        distance_map(state, (1, 1))\n    return None")
        r = sk.run(build_state(synthetic_raw()), step_budget=20000)
        self.assertEqual(r.error_kind, "budget")

    def test_a_skill_cannot_alter_state_or_other_skills(self):
        raw = synthetic_raw()
        before = clone(raw)
        st = build_state(raw)
        run("def skill(state):\n    x = state.tiles\n    return None", raw)
        for k in raw:
            self.assertTrue((raw[k] == before[k]).all())
        self.assertIsInstance(st.get("tiles"), tuple)

    def test_source_hash_ignores_formatting_noise(self):
        a = "def skill(state):\n    return UP\n"
        self.assertEqual(source_hash(a), source_hash("def skill(state):   \r\n    return UP\r\n\r\n"))
        self.assertNotEqual(source_hash(a), source_hash(a.replace("UP", "DOWN")))


def value(expr, raw=None, **kw):
    """Evaluate an expression inside a skill and return its value (via a helper skill that returns it as the action)."""
    import skillforge.skills.lang as lang
    from skillforge.skills.helpers import BUILTINS, KNOWN_NAMES
    program = lang.compile_program(f"def skill(state):\n    return {expr}\n", BUILTINS, KNOWN_NAMES)
    return lang.run_program(program, BUILTINS, "skill", (build_state(raw or maze_raw(), **kw),))[0]


def maze_raw():
    """Synthetic maze: wall border, a vertical wall at x=10 (rows 10..19), a sealed pocket around (20, 20), open tunnel row 14."""
    raw = synthetic_raw(player=(5, 5), ghosts=[((9, 5), 1)])
    t = raw["tiles"]
    t[19, 20] = t[21, 20] = t[20, 19] = t[20, 21] = 1
    t[14, 0] = t[14, 27] = 0
    return raw


class MazeHelperTests(unittest.TestCase):
    def test_moves_neighbors_and_walkability(self):
        self.assertEqual(value("moves(state, (5, 5))"), ((1, (5, 4)), (2, (5, 6)), (3, (4, 5)), (4, (6, 5))))
        self.assertEqual(value("moves(state, (1, 1))"), ((2, (1, 2)), (4, (2, 1))))                # corner: walls above and left
        self.assertEqual(value("neighbors(state, (1, 1))"), ((1, 2), (2, 1)))
        self.assertEqual(value("moves(state, (0, 0))"), ())                                         # a wall tile has no moves
        self.assertEqual(value("(is_walkable(state, (5, 5)), is_walkable(state, (0, 0)), is_walkable(state, (10, 12)))"), (True, False, False))

    def test_step_opposite_and_action_between(self):
        self.assertEqual(value("(step(state, (5, 5), UP), step(state, (5, 5), RIGHT), step(state, (5, 5), NOOP))"), ((5, 4), (6, 5), (5, 5)))
        self.assertEqual(value("(step(state, (1, 1), LEFT), step(state, (9, 12), RIGHT))"), (None, None))
        self.assertEqual(value("(step(state, (0, 14), LEFT), step(state, (27, 14), RIGHT))"), ((27, 14), (0, 14)))
        self.assertEqual(value("(opposite(UP), opposite(DOWN), opposite(LEFT), opposite(RIGHT), opposite(NOOP))"), (2, 1, 4, 3, 0))
        self.assertEqual(value("(action_between(state, (5, 5), (6, 5)), action_between(state, (5, 5), (7, 5)), action_between(state, (0, 14), (27, 14)))"), (4, None, 3))

    def test_distance_map_and_maze_distance(self):
        self.assertEqual(value("distance_map(state, (5, 5))[5][9]"), 4)
        self.assertEqual(value("distance_map(state, (5, 5))[5][5]"), 0)
        self.assertEqual(value("distance_map(state, ((5, 5), (9, 5)))[5][7]"), 2)                   # nearest of several sources
        self.assertEqual(value("distance_map(state, (5, 5), 2)[5][9]"), -1)                         # beyond the limit
        self.assertEqual(value("distance_map(state, (5, 5))[20][20]"), -1)                          # the sealed pocket is unreachable
        self.assertEqual(value("distance_map(state, (5, 5))[0][0]"), -1)                            # walls are never reached
        self.assertEqual(value("(len(distance_map(state, (5, 5))), len(distance_map(state, (5, 5))[0]))"), (31, 28))
        self.assertEqual(value("maze_distance(state, (9, 15), (11, 15))"), 12)                       # around the wall segment
        self.assertEqual(value("maze_distance(state, (5, 5), (20, 20))"), None)
        self.assertEqual(value("maze_distance(state, (1, 14), (26, 14))"), 3)                       # through the tunnel

    def test_shortest_path_and_first_action(self):
        self.assertEqual(value("len(shortest_path(state, (5, 5), (9, 5)))"), 5)
        self.assertEqual(value("shortest_path(state, (5, 5), (5, 5))"), ((5, 5),))
        self.assertEqual(value("len(shortest_path(state, (9, 15), (11, 15)))"), 13)
        self.assertEqual(value("shortest_path(state, (5, 5), (20, 20))"), None)
        self.assertEqual(value("len(shortest_path(state, (5, 5), (9, 5), ((7, 5),)))"), 7)         # detours around an avoided tile
        self.assertEqual(value("shortest_path(state, (5, 5), (9, 5), ((9, 5),))"), None)            # the goal itself is avoided
        self.assertEqual(value("first_action(state, (5, 5), (9, 5))"), 4)
        self.assertIn(value("first_action(state, (5, 5), (9, 5), ((6, 5),))"), (1, 2))
        self.assertEqual(value("first_action(state, (5, 5), (5, 5))"), None)
        self.assertEqual(value("first_action(state, (5, 5), (20, 20))"), None)
        self.assertEqual(value("first_action(state, (0, 14), (26, 14))"), 3)                         # the tunnel is the short way
        self.assertEqual(value("first_action(state, (5, 5), (9, 5))"), value("first_action(state, (5, 5), (9, 5))"))

    def test_nearest_and_find_tiles_and_manhattan(self):
        self.assertEqual(value("nearest(state, (5, 5), ((9, 5), (5, 7)))"), ((5, 7), 2))
        self.assertEqual(value("nearest(state, (5, 5), ((5, 3), (3, 5)))"), ((5, 3), 2))             # tie: the first target listed
        self.assertEqual(value("nearest(state, (5, 5), ((20, 20),))"), None)
        self.assertEqual(value("nearest(state, (5, 5), ())"), None)
        self.assertEqual(value("(len(find_tiles(state, DOT)), find_tiles(state, DOT)[0], find_tiles(state, POWER_PELLET))"), (8, (2, 2), ((3, 3),)))
        self.assertEqual(value("len(find_tiles(state, WALL)) > 100"), True)
        self.assertEqual(value("manhattan((1, 1), (4, 5))"), 7)

    def test_helper_arguments_are_validated(self):
        import skillforge.skills.lang as lang
        for expr in ("moves(state, (1.0, 1))", "moves(state, (True, 1))", "moves(state, (28, 1))", "moves(state, (1, 31))", "moves(state, [1, 1])",
                     "moves(state, 5)", "step(state, (5, 5), 9)", "step(state, (5, 5), 'up')", "opposite(7)", "find_tiles(state, 'x')",
                     "distance_map(state, (5, 5), -1)", "distance_map(state, ((5, 5), 3))", "nearest(state, (5, 5), 3)", "moves(5, (1, 1))",
                     "shortest_path(state, (5, 5), (9, 5), 4)"):
            with self.assertRaises(lang.SkillRuntimeError, msg=expr) as cm:
                value(expr)
            self.assertEqual(cm.exception.kind, "bad_argument", expr)

    def test_python_builtins(self):
        self.assertEqual(value("sorted([(2, 'b'[0:0] == ''), (1, True)])"), [(1, True), (2, True)])
        self.assertEqual(value("sorted([3, 1, 2], key=lambda v: -v)"), [3, 2, 1])
        self.assertEqual(value("min([2, 1, 1], key=lambda v: v)"), 1)
        self.assertEqual(value("max([(1, 'x'[0:0]), (1, 'y'[0:0])], key=lambda p: p[0])"), (1, ""))   # ties keep the first element
        self.assertEqual(value("max([], default=7)"), 7)
        self.assertEqual(value("(sum([1, 2, 3]), sum([1, 2], 10), len((1, 2)), abs(-4), any([0, 1]), all([1, 0]))"), (6, 13, 2, 4, True, False))
        self.assertEqual(value("(enumerate([5, 6])[1], zip((1, 2), (3, 4))[0], reversed([1, 2, 3]))"), ((1, 6), (1, 3), (3, 2, 1)))
        self.assertEqual(value("(list(range(3)), tuple([1, 2]), sorted(set([3, 1, 3])), dict([((1, 2), 5)]).get((1, 2)))"), ([0, 1, 2], (1, 2), [1, 3], 5))
        self.assertEqual(value("[_ for _ in range(2)]"), [0, 1])                                      # a bare underscore is an ordinary name
        import skillforge.skills.lang as lang
        for expr in ("min()", "max([])", "min([], key=lambda v: v)"):                             # no default=: an empty sequence is still an error
            with self.assertRaises(lang.SkillRuntimeError, msg=expr):
                value(expr)
        for expr in ("range(10 ** 7)", "list(range(2000000))", "min()", "sum([1, (2,)])", "int('3')", "dict([(1,)])"):
            with self.assertRaises((lang.SkillRuntimeError, lang.SkillValidationError), msg=expr):
                value(expr)

    def test_min_max_explicit_default_none(self):
        # regression (builtins-v2): an explicit default=None was taken as "no default", so min()/max() of an empty sequence raised although the
        # static checker recommends exactly this idiom; every default value, None and other falsy values included, is now returned (Python semantics)
        from skillforge.skills.helpers import BUILTINS_VERSION
        self.assertEqual(BUILTINS_VERSION, "builtins-v2")
        for expr, want in (("min([], default=None)", None), ("max([], default=None)", None), ("max([], key=lambda v: v, default=None)", None),
                           ("min([], default=0)", 0), ("max([], default=False)", False), ("min([], default=())", ()),
                           ("min([3, 1], default=None)", 1), ("max([3, 1], key=lambda v: -v, default=None)", 1),
                           ("min([d for d in (4, 2) if d > 9], default=None) is None", True)):
            self.assertEqual(value(expr), want, expr)
        src = '''
def skill(state):
    far = [a for a in state.legal_actions if a > 99]
    best = min(far, default=None)
    if best is None:
        return None
    return best
'''
        r = run(src)                                                  # a whole skill: previously a runtime error "min()/max() of an empty sequence"
        self.assertIsNone(r.error_kind)
        self.assertIsNone(r.action)
        # the behaviour version is recorded with every discovery run (run.json generation_pipeline; not part of any hash)
        from skillforge.discovery import config as dcfg
        from skillforge.discovery.workflow import _pipeline_record
        self.assertEqual(_pipeline_record(dcfg.load("configs/discovery.toml", [])["discovery"])["builtins"], "builtins-v2")

    def test_maze_graph_directly(self):
        from skillforge.skills.maze import MazeGraph, blocked_bytes, to_index
        g = MazeGraph(blocked_bytes(maze_raw()["tiles"]))
        dist, visited = g.bfs([to_index((5, 5))])
        self.assertEqual((dist[to_index((9, 5))], dist[to_index((0, 0))], visited > 100), (4, -1, True))
        self.assertEqual(g.bfs([to_index((0, 0))])[0][to_index((5, 5))], -1)                          # a wall is not a valid source
        self.assertIsNone(g.path(to_index((5, 5)), to_index((0, 0))))
        self.assertTrue(g.walkable(5, 5) and not g.walkable(0, 0) and not g.walkable(-1, 5) and not g.walkable(5, 31))


if __name__ == "__main__":
    unittest.main()
