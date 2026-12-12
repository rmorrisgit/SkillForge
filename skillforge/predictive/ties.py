"""Generic tie handling for predictive capabilities (tie-abstain-v1). Not a default and not part of any frozen protocol.

The standard skeleton (skillforge/predictive/language.py WRAPPER) plays the legal action with the highest score and breaks ties toward the lower
action id, so action 0 (NOOP, which keeps Pac-Man's current heading) wins whenever several actions score the same. That is not wrong in itself:
continuing the current heading can be the right move. What the skeleton cannot express is "no action has a measurable advantage". This variant
makes the capability ABSTAIN (return None) when the best score is shared by two or more actions, so the hybrid policy keeps control in exactly
those states. A unique best action, NOOP included, is still played.

    abstain_on_ties(source) -> (new_source, applied: bool)

The transformation replaces the standard skeleton text only; a source with a different skill() body is returned unchanged (applied = False).
It changes behaviour, so a transformed source is a new implementation with its own hash and must be evaluated as such."""
from skillforge.predictive.language import WRAPPER

VERSION = "tie-abstain-v1"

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


def abstain_on_ties(source):
    text = source.replace("\r\n", "\n")
    if WRAPPER not in text:
        return source, False
    return text.replace(WRAPPER, WRAPPER_TIE_ABSTAIN), True


# discovery.tie_policy: "lowest_id" (default; the standard skeleton, unchanged) | "abstain" (this module's skeleton)
POLICIES = ("lowest_id", "abstain")
DEFAULT_POLICY = "lowest_id"


def uses_abstain(source):
    """True when a predictive source carries the tie-abstain skeleton."""
    return isinstance(source, str) and WRAPPER_TIE_ABSTAIN in source.replace("\r\n", "\n")


def apply_policy(source, policy):
    """The source a discovery run evaluates under `policy`: unchanged for lowest_id; the abstain skeleton for abstain. Raises ValueError for an
    unknown policy, or when abstain cannot be applied (a composed predictive source always carries the standard skeleton)."""
    if policy not in POLICIES:
        raise ValueError(f"tie policy must be one of {POLICIES}, got {policy!r}")
    if policy == DEFAULT_POLICY:
        return source
    out, applied = abstain_on_ties(source)
    if not applied:
        raise ValueError("tie policy abstain needs the standard predictive skeleton (compose() output)")
    return out


def record_of(source):
    """{"tie_policy": ...} for candidate and registration provenance when the source uses the abstain skeleton, else {} (nothing recorded for the
    default, so earlier records are unchanged)."""
    return {"tie_policy": {"policy": "abstain", "version": VERSION}} if uses_abstain(source) else {}
