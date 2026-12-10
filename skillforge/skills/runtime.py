"""Skill compilation and execution: the only way skill source is turned into actions.

    skill = compile_skill(source)            # raises SkillValidationError (static issues)
    result = skill.run(state)                # SkillResult; never raises for skill faults

A skill is `def skill(state): ...` returning one primitive action id (0 noop, 1 up, 2 down, 3 left, 4 right) or None
(not applicable). One call = one primitive environment step. A call has no memory of earlier calls: the program's
constants are frozen and every call starts from a fresh interpreter, so the same state always gives the same result.
The result also says whether the action is allowed by the primitive action mask (state.legal_actions); applicability
for a hybrid policy is therefore a single evaluation (`result.usable`), never a separate "can I apply" call."""
import hashlib
from dataclasses import dataclass

from skillforge.skills.helpers import BUILTINS, KNOWN_NAMES
from skillforge.skills.lang import (DEFAULT_STEP_BUDGET, ENTRY_POINT, SkillRuntimeError, SkillValidationError,
                                    compile_program, run_program)

__all__ = ["SkillResult", "CompiledSkill", "compile_skill", "normalize_source", "source_hash", "code_fingerprint", "SkillValidationError"]


def normalize_source(source):
    """Canonical text used for hashing: LF line ends, no trailing blanks, one final newline."""
    lines = [ln.rstrip() for ln in source.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    return "\n".join(lines).strip("\n") + "\n"


def source_hash(source):
    return hashlib.sha256(normalize_source(source).encode("utf-8")).hexdigest()


def code_fingerprint(source):
    """Hash of the program's syntax tree with docstrings removed: equal for sources that differ only in formatting,
    comments, blank lines, quotes or docstrings, so they behave identically. Falls back to source_hash for text that does
    not parse. Renamed variables give a different fingerprint (behaviour may still be the same)."""
    import ast
    try:
        tree = ast.parse(normalize_source(source))
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return "text:" + source_hash(source)
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if isinstance(body, list) and body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant) \
                and isinstance(body[0].value.value, str):
            node.body = body[1:] or [ast.Pass()]
    return "ast:" + hashlib.sha256(ast.dump(tree, annotate_fields=False, include_attributes=False).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class SkillResult:
    action: object = None       # int 0..4 or None
    steps: int = 0              # interpreter steps used
    error_kind: object = None   # None, or one of the SkillRuntimeError kinds
    error: object = None
    masked: bool = False        # the action is not allowed by the primitive action mask

    @property
    def applicable(self):
        return self.error_kind is None and self.action is not None

    @property
    def usable(self):
        """Applicable and allowed by the primitive mask: what a hybrid policy may select."""
        return self.applicable and not self.masked


class CompiledSkill:
    kind = "reactive"

    def __init__(self, source, program, builtins=BUILTINS):
        self.source = normalize_source(source)
        self.sha256 = source_hash(source)
        self._program = program
        self._builtins = builtins

    def run(self, state, step_budget=DEFAULT_STEP_BUDGET):
        try:
            value, steps = run_program(self._program, self._builtins, ENTRY_POINT, (state,), step_budget)
        except SkillRuntimeError as e:
            return SkillResult(error_kind=e.kind, error=e.message)
        if value is None:
            return SkillResult(None, steps)
        if type(value) is not int or not 0 <= value <= 4:
            return SkillResult(steps=steps, error_kind="invalid_output",
                               error=f"skill returned {value!r}; it must return an action id 0..4 or None")
        return SkillResult(value, steps, masked=value not in state.get("legal_actions"))


def compile_skill(source):
    """Validate and compile skill source. Raises SkillValidationError with every static issue found.
    A source that declares CAPABILITY_KIND = "predictive" (skillforge.predictive.language) is compiled with the predictive builtins (predict());
    every other source compiles exactly as before, so reactive skills cannot call the simulator."""
    from skillforge.predictive.language import compile_predictive, is_predictive
    if is_predictive(source):
        return compile_predictive(source)
    return CompiledSkill(source, compile_program(source, BUILTINS, KNOWN_NAMES))
