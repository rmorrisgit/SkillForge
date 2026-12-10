"""Environment adapters: the seam between the reusable SkillForge framework and one game or decision problem.

The framework (skill language runtime, parameter optimiser, independent sampling, refinement workflow, knowledge loader, LLM backends, seed ledger, statistics) is meant to
depend on this interface and not on Pac-Man. Pac-Man is the first adapter (skillforge.adapters.pacman). docs/ARCHITECTURE.md lists which modules still import Pac-Man code
directly (the evaluator, scenario collection, counterfactual replay, the skill helper library) and which seam each one should move behind when a second environment arrives.
Nothing here is a plug-in framework: it is the list of things a second environment has to provide, plus a registry."""
from skillforge.adapters.base import EnvironmentAdapter, get, names, register

from skillforge.adapters import pacman as _pacman          # noqa: F401  (registers the "pacman" adapter)

__all__ = ["EnvironmentAdapter", "get", "names", "register"]
