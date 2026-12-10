"""The Pac-Man adapter: thin delegation to the existing modules, so nothing about the Pac-Man experiments changes."""
import os

from skillforge.adapters.base import EnvironmentAdapter, register

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class PacmanAdapter(EnvironmentAdapter):
    name = "pacman"

    def api_doc(self):
        from skillforge.skills.api import api_doc
        return api_doc()

    def compile_skill(self, source):
        from skillforge.skills.runtime import compile_skill
        return compile_skill(source)

    def helper_names(self):
        from skillforge.skills.helpers import HELPERS
        return tuple(HELPERS)

    def build_state(self, raw, ticks=0, mask_mode="stationary", timers=None):
        from skillforge.skills.api import build_state
        return build_state(raw, ticks, mask_mode, timers=timers)

    @property
    def primitive_action_names(self):
        from skillforge.skills.api import ACTION_NAMES
        return tuple(ACTION_NAMES)

    def legal_actions(self, raw, mask_mode="stationary"):
        from skillforge.masking import action_mask
        return action_mask(raw, mask_mode)

    @property
    def knowledge_dir(self):
        return "knowledge/pacman"

    def vocabulary(self):
        from skillforge.discovery.schemas import COMPATIBLE, METRICS, SITUATIONS
        return {"situations": SITUATIONS, "metrics": METRICS, "compatible": COMPATIBLE}

    def make_env(self, cfg, noop_max=None, monitor_path=None):
        from skillforge.envs import make_env
        return make_env(cfg, noop_max, monitor_path)

    def raw_observation(self, env):
        from skillforge.envs import raw_observation
        return raw_observation(env)

    def capability_profile(self):
        return {"intensity": "maze distance to the nearest dangerous ghost", "severe": "low",
                "bins": [[0, 2], [3, 3], [4, 8], [9, None]], "severe_bins": [[0, 2]],
                "neutral_action": "NOOP if NOOP in state.legal_actions else state.legal_actions[0]", "catastrophe": "life loss"}

    def situation_intensity(self, facts):
        d = facts.dist("danger")[facts.player]
        return None if d < 0 else int(d)

    def neutral_actions(self):
        return {"keep_going": "NOOP if NOOP in STATE.legal_actions else STATE.legal_actions[0]",
                "hashed_legal": "STATE.legal_actions[(STATE.time.ticks * 31 + STATE.player.tile[0] * 7 + STATE.player.tile[1] * 13) % len(STATE.legal_actions)]"}


PACMAN = register(PacmanAdapter())
