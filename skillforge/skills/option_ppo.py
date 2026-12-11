"""MaskablePPO for multi-step hybrid PPO (hybrid.max_option_steps > 1): one policy decision may execute a capability for several primitive steps.

The option itself runs inside the environment (skills/hybrid_env.py HybridActions, using the shared executor skills/options.py), so training and
evaluation execute capabilities identically. What PPO must do differently is account for the variable duration k of a decision
(a semi-Markov decision process):

    reward of a decision      R = sum_{i<k} gamma^i r_i            (HybridActions reports it as info["option_discounted_reward"], raw, before scaling)
    bootstrap discount        gamma^k                              instead of gamma, in the TD error and in the GAE recursion
    GAE                       delta_t = R_t + gamma^k_t * V(s_{t+1}) * nonterminal - V(s_t)
                              A_t     = delta_t + gamma^k_t * lambda * nonterminal * A_{t+1}       (lambda per decision)
    time-limit bootstrap      R_t += gamma^k_t * V(terminal observation)   (SB3 adds gamma * V for one-step decisions)
    timesteps                 num_timesteps counts PRIMITIVE environment steps (sum of k), so train.total_timesteps, eval.freq and the learning-rate
                              schedule are in environment steps, matched with standard PPO; rollouts hold n_steps DECISIONS per environment.

With every k = 1 all of this is exactly MaskablePPO (the discount array is gamma everywhere and rewards are not touched), which a test pins.
Reward scaling (normalize.reward, VecNormalize): the decision's discounted reward is scaled with the same running factor VecNormalize applies to the
step reward (normalize_reward); the running return estimate VecNormalize keeps is updated per decision with the undiscounted sum, which only
affects the scale estimate, never the targets' structure.
Nothing here chooses or rewards capability selection: PPO sees the same masked action distribution as single-step hybrid PPO."""
import numpy as np
import torch as th
from gymnasium import spaces
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.buffers import MaskableDictRolloutBuffer, MaskableRolloutBuffer
from sb3_contrib.common.maskable.utils import get_action_masks, is_masking_supported
from stable_baselines3.common.utils import obs_as_tensor
from stable_baselines3.common.vec_env import VecEnvWrapper, VecNormalize

OPTION_PPO_VERSION = "option-ppo-v1"


class _DurationMixin:
    """Per-decision bootstrap discounts (gamma ** k) and duration-aware GAE."""

    def reset(self):
        super().reset()
        self.discounts = np.full((self.buffer_size, self.n_envs), self.gamma, dtype=np.float32)
        self.durations = np.ones((self.buffer_size, self.n_envs), dtype=np.int64)

    def set_last_durations(self, durations, gamma):
        """Durations (primitive steps) of the decisions just added (position pos - 1)."""
        d = np.asarray(durations, dtype=np.int64)
        self.durations[self.pos - 1] = d
        self.discounts[self.pos - 1] = np.power(gamma, d).astype(np.float32)

    def compute_returns_and_advantage(self, last_values, dones):
        last_values = last_values.clone().cpu().numpy().flatten()
        last_gae_lam = 0
        for step in reversed(range(self.buffer_size)):
            if step == self.buffer_size - 1:
                next_non_terminal = 1.0 - dones.astype(np.float32)
                next_values = last_values
            else:
                next_non_terminal = 1.0 - self.episode_starts[step + 1]
                next_values = self.values[step + 1]
            disc = self.discounts[step]
            delta = self.rewards[step] + disc * next_values * next_non_terminal - self.values[step]
            last_gae_lam = delta + disc * self.gae_lambda * next_non_terminal * last_gae_lam
            self.advantages[step] = last_gae_lam
        self.returns = self.advantages + self.values


class OptionRolloutBuffer(_DurationMixin, MaskableRolloutBuffer):
    pass


class OptionDictRolloutBuffer(_DurationMixin, MaskableDictRolloutBuffer):
    pass


def _find_normalize(env):
    while isinstance(env, VecEnvWrapper):
        if isinstance(env, VecNormalize):
            return env
        env = env.venv
    return None


def decision_rewards(rewards, infos, gamma, normalizer=None):
    """The reward array PPO stores for this vector step: the step reward for one-step decisions (unchanged), the discounted option reward
    (scaled like the step reward when VecNormalize scales rewards) for decisions that ran k > 1 primitive steps. Returns (rewards, durations)."""
    rewards = np.array(rewards, dtype=np.float32, copy=True)
    durations = np.ones(len(infos), dtype=np.int64)
    for i, info in enumerate(infos):
        k = int(info.get("option_steps", 1))
        durations[i] = k
        if k > 1:
            raw = np.array([info["option_discounted_reward"]], dtype=np.float64)
            if normalizer is not None and normalizer.norm_reward:
                raw = normalizer.normalize_reward(raw)
            rewards[i] = float(raw[0])
    return rewards, durations


def bootstrap_truncated(rewards, dones, infos, durations, gamma, value_of):
    """Time-limit truncation (not termination): add gamma ** k * V(terminal observation) to the decision's reward, k = the decision's duration
    (SB3 adds gamma * V for one-step decisions). value_of(terminal_observation) -> float. Changes `rewards` in place."""
    for idx, done in enumerate(dones):
        if done and infos[idx].get("terminal_observation") is not None and infos[idx].get("TimeLimit.truncated", False):
            rewards[idx] += (gamma ** int(durations[idx])) * float(value_of(infos[idx]["terminal_observation"]))
    return rewards


class OptionMaskablePPO(MaskablePPO):
    """MaskablePPO whose decisions may last several environment steps (see the module docstring)."""

    def _terminal_value(self, terminal_observation):
        obs = self.policy.obs_to_tensor(terminal_observation)[0]
        with th.no_grad():
            return float(self.policy.predict_values(obs)[0])

    def _setup_model(self):
        if self.rollout_buffer_class is None:
            self.rollout_buffer_class = OptionDictRolloutBuffer if isinstance(self.observation_space, spaces.Dict) else OptionRolloutBuffer
        super()._setup_model()
        self.env_steps = 0

    def collect_rollouts(self, env, callback, rollout_buffer, n_rollout_steps, use_masking=True):
        # sb3_contrib 2.x MaskablePPO.collect_rollouts with the duration accounting marked "option:"
        assert isinstance(rollout_buffer, _DurationMixin), "OptionMaskablePPO needs an OptionRolloutBuffer"
        assert self._last_obs is not None, "No previous observation was provided"
        self.policy.set_training_mode(False)
        n_steps = 0
        action_masks = None
        rollout_buffer.reset()
        if use_masking and not is_masking_supported(env):
            raise ValueError("Environment does not support action masking. Consider using ActionMasker wrapper")
        normalizer = _find_normalize(env)
        callback.on_rollout_start()
        while n_steps < n_rollout_steps:
            with th.no_grad():
                obs_tensor = obs_as_tensor(self._last_obs, self.device)
                if use_masking:
                    action_masks = get_action_masks(env)
                actions, values, log_probs = self.policy(obs_tensor, action_masks=action_masks)
            actions = actions.cpu().numpy()
            new_obs, rewards, dones, infos = env.step(actions)
            rewards, durations = decision_rewards(rewards, infos, self.gamma, normalizer)          # option: discounted option rewards
            self.num_timesteps += int(durations.sum())                                              # option: environment steps, not decisions
            self.env_steps = self.num_timesteps
            callback.update_locals(locals())
            if not callback.on_step():
                return False
            self._update_info_buffer(infos, dones)
            n_steps += 1
            if isinstance(self.action_space, spaces.Discrete):
                actions = actions.reshape(-1, 1)
            bootstrap_truncated(rewards, dones, infos, durations, self.gamma, self._terminal_value)   # option: gamma ** k
            rollout_buffer.add(self._last_obs, actions, rewards, self._last_episode_starts, values, log_probs, action_masks=action_masks)
            rollout_buffer.set_last_durations(durations, self.gamma)                                # option: per-decision discount
            self._last_obs = new_obs
            self._last_episode_starts = dones
        with th.no_grad():
            values = self.policy.predict_values(obs_as_tensor(new_obs, self.device))
        rollout_buffer.compute_returns_and_advantage(last_values=values, dones=dones)
        callback.on_rollout_end()
        return True
