"""Composition of tracking observations, rewards, and termination predicates."""

from __future__ import annotations

import torch

from supermimic.envs.manager_env.mdp import observations, rewards, terminations
from supermimic.envs.manager_env.mdp.rewards import RewardCfg
from supermimic.envs.manager_env.mdp.sensing import SensingCfg, obs_noise
from supermimic.utils.kinematics import Kinematics
from supermimic.utils.motion import MotionLib


class MDP:
    def __init__(self, kin: Kinematics, motion: MotionLib, default_q: torch.Tensor, xi_dim: int,
                 sensing: SensingCfg = SensingCfg(), cfg: RewardCfg = RewardCfg(),
                 observation_terms: dict[str, list[str]] | None = None, observation_functions=None,
                 reward_functions=None, termination_functions=None,
                 policy_observations: observations.PolicyCfg | None = None):  # fmt: skip
        self.kin, self.motion, self.cfg = kin, motion, cfg
        self.reward_functions = {**rewards.DEFAULT_FUNCTIONS, **(reward_functions or {})}
        self.termination_functions = {**terminations.DEFAULT_FUNCTIONS, **(termination_functions or {})}
        self.default_q = default_q
        mid, half = (kin.q_lo + kin.q_hi) / 2, (kin.q_hi - kin.q_lo) / 2
        self.soft_lo, self.soft_hi = mid - half * cfg.soft_limit_factor, mid + half * cfg.soft_limit_factor
        dev = default_q.device
        J = default_q.shape[0]
        self.num_j = J
        self.interface = motion.interface  # MotionLib.set_interface before the MDP is built
        self.obs_err = motion.obs_err
        terms = observation_terms or {}
        policy_terms = tuple(terms.get("policy", observations.POLICY_TERMS))
        critic_terms = tuple(terms.get("critic", observations.CRITIC_TERMS))
        observations.validate_terms("policy", policy_terms)
        observations.validate_terms("critic", critic_terms)
        active_policy, self.policy_columns = observations.policy_layout(
            J, self.interface, self.obs_err, policy_terms,
        )
        configured = observation_functions or {}
        policy_functions = ({name: term.func for name, term in policy_observations.terms.items()}
                            if policy_observations is not None else {})
        policy_functions.update(configured.get("policy", {}))
        critic_functions = configured.get("critic", {})
        self.policy_functions = tuple(policy_functions.get(name, observations.default_observation_function(name))
                                      for name in active_policy)
        self.obs_dim, self.xi_dim = len(self.policy_columns), xi_dim
        self.critic_goal = "reference_goal" in critic_terms
        self.critic_order = tuple(observations.CRITIC_TERMS.index(name) for name in critic_terms
                                  if name != "reference_goal")
        self.critic_functions = tuple(critic_functions.get(name, observations.default_observation_function(name))
                                      for name in critic_terms if name != "reference_goal")
        widths = observations.critic_widths(J, len(kin.tracked_idx), xi_dim)
        self.critic_state_dim = sum(widths[index] for index in self.critic_order)
        policy_widths = observations.policy_term_widths(J, self.interface, self.obs_err)
        noise, center = obs_noise(sensing, policy_widths, active_policy, policy_observations)
        self.obs_noise = noise.to(dev) if noise is not None else None
        self.obs_noise_center = center.to(dev) if center is not None else None
        self.wrists = [j for j, i in enumerate(kin.tracked_idx) if "_wrist_" in kin.body_names[i]]
        assert cfg.w_wrist == cfg.w_wrist_ori == 0 or len(self.wrists) == 2, self.wrists
        assert cfg.wrist_frame in ("world", "pelvis"), cfg.wrist_frame
        # InstantTrack contact reward (training only): tracked-body indices of the feet, set by the trainer
        self.feet: list[int] = []
        # --rate_ref: action scale (action units -> rad) and the leg joints, set by the trainer
        self.alpha: torch.Tensor | None = None
        self.legs: list[int] = []

    obs = observations.obs
    kp_err = observations.kp_err
    add_noise = observations.add_noise
    critic_features = observations.critic_features
    reward = rewards.reward
    termination = terminations.termination
    soft_termination = terminations.soft_termination

    def critic_input_dim(self, goal_dim: int) -> int:
        return self.critic_state_dim + (goal_dim if self.critic_goal else 0)

    def critic_observation(self, S, f, xi, goal):
        state = self.critic_features(S, f, xi)
        return torch.cat((state, goal), -1) if self.critic_goal else state
