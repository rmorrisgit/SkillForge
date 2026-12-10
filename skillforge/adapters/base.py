"""The minimal environment-adapter interface. Everything a second environment (for example Tetris) must provide for skill discovery and for hybrid PPO.

An adapter answers six questions. Methods that need heavy dependencies import them lazily so that importing the registry costs nothing.

1  skills       what a skill is allowed to see and call: the API document the LLM reads, the compiled-skill runtime, the helper names, how a raw observation becomes a state.
2  actions      the primitive action set (names, count) and which ones are legal in a state. NOT fixed at five: a framework component must ask the adapter.
3  knowledge    where the domain knowledge bundles live (knowledge/<game>/bundles.toml) and which curriculum vocabulary (situations, metrics) exists.
4  environment  how to build a training environment for a resolved config, and how to read the raw observation back from a wrapped one.
5  evidence     gameplay evidence and counterfactual replay: collect branch points from a reference policy's games, replay a branch, summarise an outcome.
6  outcomes     how a branch outcome is interpreted: the progress measure of a reward objective and how the reward counts it (for example pellets across a level change).
"""
from abc import ABC, abstractmethod

_REGISTRY = {}


class EnvironmentAdapter(ABC):
    name = ""

    # -- 1 skills
    @abstractmethod
    def api_doc(self):
        """The text of the skill API document the programmer reads (single live copy)."""

    @abstractmethod
    def compile_skill(self, source):
        """A compiled skill with .run(state, step_budget) -> result(action, usable, error_kind, ...). Raises on structural problems."""

    @abstractmethod
    def helper_names(self):
        """Names of the helper functions a skill may call (used to count helper usage and to flag unknown names)."""

    @abstractmethod
    def build_state(self, raw, ticks=0, mask_mode="stationary", timers=None):
        """The read-only state object a skill receives, built from a raw observation."""

    # -- 2 actions
    @property
    @abstractmethod
    def primitive_action_names(self):
        """Tuple of primitive action names; its length is the number of primitive actions."""

    @property
    def n_primitive(self):
        return len(self.primitive_action_names)

    @abstractmethod
    def legal_actions(self, raw, mask_mode="stationary"):
        """Boolean array over the primitive actions."""

    # -- 3 knowledge
    @property
    @abstractmethod
    def knowledge_dir(self):
        """Repository-relative directory with bundles.toml and the knowledge files."""

    @abstractmethod
    def vocabulary(self):
        """{"situations": {...}, "metrics": {...}, "compatible": {...}}: what an objective may name."""

    # -- 4 environment
    @abstractmethod
    def make_env(self, cfg, noop_max=None, monitor_path=None):
        """One training/evaluation environment for a resolved training config."""

    @abstractmethod
    def raw_observation(self, env):
        """The latest raw observation of a (wrapped) environment."""

    # -- 5 and 6 evidence and outcomes: still behind the Pac-Man modules (docs/ARCHITECTURE.md, "Next seams")
    def progress_accounting(self):
        """Name of the accounting a reward objective uses for branch outcomes. Pac-Man: "reward_wrapper" (dots_eaten plus a fixed amount per level)."""
        return "reward_wrapper"

    # -- capability qualification (experimental tier, skillforge/discovery/capability.py). Optional: an adapter without it cannot qualify capabilities.
    def capability_profile(self):
        """None, or {"intensity": name, "severe": "low"|"high", "bins": [[lo, hi], ...] (None = open), "severe_bins": [...], "neutral_action": expression
        the skill language accepts, "catastrophe": name of the rare costly event}."""
        return None

    def situation_intensity(self, facts):
        """How intense the declared situation is in a state, as a number (None outside any situation). `facts` is the evaluator's StateFacts."""
        raise NotImplementedError

    def neutral_actions(self):
        """Ordered {name: expression} of candidate neutral actions for decoys (capability_v2). The placeholder STATE stands for the skill's state parameter. None of them is
        assumed neutral: diagnostics/make_decoy_v2.py verifies each against the evaluator before a decoy is used."""
        return {}


def register(adapter):
    _REGISTRY[adapter.name] = adapter
    return adapter


def get(name):
    if name not in _REGISTRY:
        raise KeyError(f"unknown environment adapter {name!r}; registered: {sorted(_REGISTRY)}")
    return _REGISTRY[name]


def names():
    return sorted(_REGISTRY)
