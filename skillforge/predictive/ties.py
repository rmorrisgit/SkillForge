"""Generic tie handling for predictive capabilities (tie-abstain-v1 and tie-abstain-v2). Not a default and not part of any frozen protocol.

The standard skeleton (skillforge/predictive/language.py WRAPPER) plays the legal action with the highest score and breaks ties toward the lower
action id, so action 0 (NOOP, which keeps Pac-Man's current heading) wins whenever several actions score the same. That is not wrong in itself:
continuing the current heading can be the right move. What the skeleton cannot express is "no action has a measurable advantage".

tie-abstain-v1 (discovery.tie_policy = "abstain") makes the capability ABSTAIN (return None) when the best score is shared by two or more actions,
so the hybrid policy keeps control in exactly those states. A unique best action, NOOP included, is still played. Its weakness: two INPUTS that
give the same future (NOOP and the current heading while Pac-Man moves; a direction blocked by a wall, which leaves him on his course) always
score the same, so v1 abstains whenever the best move is "keep going", although no different future is tied.

tie-abstain-v2 (discovery.tie_policy = "abstain_v2") abstains only when two or more DIFFERENT simulated futures share the best score. Inputs whose
futures are verified identical (future_groups(): the same engine input, or replayed trajectories that observe the same and reach a byte-identical
native game state; see Simulator.future_groups) count as one option, represented by the lowest legal action id among them that has the best score
(deterministic and legal). Equivalence is never inferred from equal scores or equal outcome summaries alone. Distinct futures with the same best
score still abstain. No tie-break on any outcome field is added: how futures are judged stays the scoring function's job.

    abstain_on_ties(source) -> (new_source, applied: bool)          v1
    abstain_on_ties_v2(source) -> (new_source, applied: bool)       v2

Both transformations replace the standard skeleton text only; a source with a different skill() body is returned unchanged (applied = False).
They change behaviour, so a transformed source is a new implementation with its own hash and must be evaluated as such. v1 sources, their hashes and
every record made with them are unchanged."""
from skillforge.predictive.language import WRAPPER

VERSION = "tie-abstain-v1"
VERSION_V2 = "tie-abstain-v2"

WRAPPER_TIE_ABSTAIN = '''\
def skill(state):
    if not applies(state):
        return None
    best = None
    best_value = None
    tied = False
    for outcome in predict(state, HORIZON, CONTINUATION):
        value = score(state, outcome)
        if value is None:
            continue
        if best_value is None or value > best_value:
            best = outcome.action
            best_value = value
            tied = False
        elif value == best_value:
            tied = True
    if tied:
        return None
    return best
'''

# v2: `groups[a]` is the representative of action a's verified-identical future (future_groups); equal best scores tie only across groups
WRAPPER_TIE_ABSTAIN_V2 = '''\
def skill(state):
    if not applies(state):
        return None
    outcomes = predict(state, HORIZON, CONTINUATION)
    groups = future_groups(state, HORIZON, CONTINUATION)
    best = None
    best_value = None
    tied = False
    for outcome in outcomes:
        value = score(state, outcome)
        if value is None:
            continue
        if best_value is None or value > best_value:
            best = outcome.action
            best_value = value
            tied = False
        elif value == best_value and groups[outcome.action] != groups[best]:
            tied = True
    if tied:
        return None
    return best
'''


def abstain_on_ties(source):
    text = source.replace("\r\n", "\n")
    if WRAPPER not in text:
        return source, False
    return text.replace(WRAPPER, WRAPPER_TIE_ABSTAIN), True


def abstain_on_ties_v2(source):
    """The standard skeleton (or the v1 abstain skeleton, for re-evaluating a v1 source under v2) replaced by the v2 skeleton."""
    text = source.replace("\r\n", "\n")
    for old in (WRAPPER, WRAPPER_TIE_ABSTAIN):
        if old in text:
            return text.replace(old, WRAPPER_TIE_ABSTAIN_V2), True
    return source, False


# discovery.tie_policy: "lowest_id" (default; the standard skeleton, unchanged) | "abstain" (tie-abstain-v1) | "abstain_v2" (tie-abstain-v2)
POLICIES = ("lowest_id", "abstain", "abstain_v2")
DEFAULT_POLICY = "lowest_id"
ABSTAIN_POLICIES = ("abstain", "abstain_v2")
VERSIONS = {"abstain": VERSION, "abstain_v2": VERSION_V2}


def policy_of(source):
    """"abstain_v2", "abstain" or None (the standard skeleton or a reactive source)."""
    if not isinstance(source, str):
        return None
    text = source.replace("\r\n", "\n")
    return "abstain_v2" if WRAPPER_TIE_ABSTAIN_V2 in text else "abstain" if WRAPPER_TIE_ABSTAIN in text else None


def uses_abstain(source):
    """True when a predictive source carries a tie-abstain skeleton (v1 or v2)."""
    return policy_of(source) is not None


def apply_policy(source, policy):
    """The source a discovery run evaluates under `policy`: unchanged for lowest_id; the v1 or v2 abstain skeleton otherwise. Raises ValueError for an
    unknown policy, or when abstain cannot be applied (a composed predictive source always carries the standard skeleton)."""
    if policy not in POLICIES:
        raise ValueError(f"tie policy must be one of {POLICIES}, got {policy!r}")
    if policy == DEFAULT_POLICY:
        return source
    text = source.replace("\r\n", "\n")
    if WRAPPER not in text:
        raise ValueError(f"tie policy {policy} needs the standard predictive skeleton (compose() output)")
    return (abstain_on_ties_v2 if policy == "abstain_v2" else abstain_on_ties)(text)[0]


def record_of(source):
    """{"tie_policy": ...} for candidate and registration provenance when the source uses an abstain skeleton, else {} (nothing recorded for the
    default, so earlier records are unchanged). v1 sources record exactly what they always did."""
    policy = policy_of(source)
    return {"tie_policy": {"policy": policy, "version": VERSIONS[policy]}} if policy else {}
