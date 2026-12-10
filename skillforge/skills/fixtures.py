"""HANDWRITTEN TEST FIXTURES. These are NOT autonomously discovered skills and must never be presented as such.

They exist only to exercise the infrastructure (execution, library, hybrid action contracts, mocked workflow) without
a language model. The library stores them with origin "fixture"; the mock LLM provider tags its scripted skills with
origin "mock"; neither can be enabled in a training manifest unless a test passes allow_non_llm=True."""

ALWAYS_UP = '''\
def skill(state):
    return UP
'''

NEVER_APPLICABLE = '''\
def skill(state):
    return None
'''

# always applicable: takes the first walkable neighbour (up, down, left, right order)
FIRST_NEIGHBOUR = '''\
def skill(state):
    options = moves(state, state.player.tile)
    if not options:
        return None
    return options[0][0]
'''

NOOP_SKILL = '''\
def skill(state):
    return NOOP
'''

FIXTURES = {"always_up": ALWAYS_UP, "never_applicable": NEVER_APPLICABLE, "first_neighbour": FIRST_NEIGHBOUR,
            "noop": NOOP_SKILL}
