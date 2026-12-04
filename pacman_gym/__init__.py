from gymnasium.envs.registration import register

from .env import PacmanEnv, ACTIONS

register(id="PacmanC-v0", entry_point="pacman_gym.env:PacmanEnv")

__all__ = ["PacmanEnv", "ACTIONS"]
