"""EXPERIMENTAL: run a scoring function written in the RESTRICTED SKILL LANGUAGE over the outcome facts of a simulated trajectory (skillforge/forward.py).

This is NOT part of the production skill API and does not change it. `CompiledSkill.run` insists that a skill returns an action id 0..4 or None, and reads state attributes
only from `Rec` records; a scoring function returns a number. This module reuses the same validator, the same interpreter (`compile_program` / `run_program`), the same
builtins and the same step and wall-time budgets, and only skips the action check, so everything that makes a skill safe to run (no imports, no I/O, no unbounded loops, a pure
function of its input) holds for a scoring function too. It is a feasibility demonstration for docs/research/PREDICTIVE_HEADROOM.md section 6; adopting it in production
would be an explicit, separate API decision.

    f = compile_score("def skill(f):\\n    return -1000.0 * f.lives_lost + f.pellets_eaten\\n")
    f({"lives_lost": 0, "pellets_eaten": 12})        # -> 12.0

Facts are read as attributes; a misspelled fact is a runtime error (SkillRuntimeError), not a silent zero."""
import math

from skillforge.skills.helpers import BUILTINS, KNOWN_NAMES
from skillforge.skills.lang import ENTRY_POINT, Rec, SkillRuntimeError, SkillValidationError, compile_program, run_program
from skillforge.skills.runtime import normalize_source, source_hash

STEP_BUDGET = 5000          # a scoring function is arithmetic over a handful of numbers; a tighter bound than a skill's 20,000


class ScoreError(RuntimeError):
    pass


class ScoreFunction:
    def __init__(self, source, program):
        self.source, self.sha256, self._program = normalize_source(source), source_hash(source), program
        self.steps = 0

    def __call__(self, facts):
        try:
            value, steps = run_program(self._program, BUILTINS, ENTRY_POINT, (Rec(dict(facts)),), STEP_BUDGET)
        except SkillRuntimeError as e:
            raise ScoreError(f"{e.kind}: {e.message}")
        self.steps = steps
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ScoreError(f"a scoring function must return a finite number, got {value!r}")
        return float(value)


def compile_score(source):
    """Validate and compile. Raises SkillValidationError for everything the skill validator rejects."""
    return ScoreFunction(source, compile_program(source, BUILTINS, KNOWN_NAMES))


__all__ = ["compile_score", "ScoreFunction", "ScoreError", "SkillValidationError"]
