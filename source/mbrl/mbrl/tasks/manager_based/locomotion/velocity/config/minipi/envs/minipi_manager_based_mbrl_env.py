# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
MiniPi Manager-Based MBRL Environment.

This environment handles imagination rollouts for the MiniPi 12-DOF lower-body humanoid robot.
Includes gait generator for clock-based bipedal walking.
"""

from __future__ import annotations

import torch
from tensordict import TensorDict

from mbrl.mbrl.envs import ManagerBasedMBRLEnv
from mbrl.tasks.manager_based.locomotion.velocity.mdp.gait import GaitGenerator


class MiniPiManagerBasedMBRLEnv(ManagerBasedMBRLEnv):
    """MBRL environment for MiniPi humanoid robot with gait generator."""

    def load_managers(self):
        """Create gait_generator before ObservationManager needs it."""
        self.gait_generator = GaitGenerator(
            num_envs=self.scene.num_envs, step_dt=self.cfg.sim.dt * self.cfg.decimation, device=self.device)
        super().load_managers()

    def _init_additional_attributes(self):
        """Initialize robot-specific attributes."""
        self.default_joint_pos = self.scene["robot"].data.default_joint_pos[0]
        self.default_joint_vel = self.scene["robot"].data.default_joint_vel[0]
        self.base_velocity = None

    def step(self, action):
        """Step gait generator before environment step."""
        self.gait_generator.step_contact_targets()
        return super().step(action)

    def _reset_idx(self, env_ids):
        """Reset including gait resample."""
        super()._reset_idx(env_ids)
        self.gait_generator.resample_gaits(env_ids)

    def _init_additional_imagination_attributes(self):
        """Initialize imagination-specific attributes for bipedal robot (2 feet)."""
        self.last_air_time = torch.zeros(self.num_imagination_envs, 2, device=self.device)
        self.current_air_time = torch.zeros(self.num_imagination_envs, 2, device=self.device)
        self.last_contact_time = torch.zeros(self.num_imagination_envs, 2, device=self.device)
        self.current_contact_time = torch.zeros(self.num_imagination_envs, 2, device=self.device)
        self.imagination_gait_generator = GaitGenerator(
            num_envs=self.num_imagination_envs, step_dt=self.step_dt, device=self.device)

    def _reset_additional_imagination_attributes(self, env_ids):
        """Reset imagination attributes for specified environments."""
        self.last_air_time[env_ids] = 0.0
        self.current_air_time[env_ids] = 0.0
        self.last_contact_time[env_ids] = 0.0
        self.current_contact_time[env_ids] = 0.0
        self.imagination_gait_generator.resample_gaits(env_ids)

    def imagination_step(self, rollout_action, state_history, action_history):
        """Step imagination gait generator before imagination step."""
        self.imagination_gait_generator.step_contact_targets()
        return super().imagination_step(rollout_action, state_history, action_history)

    def get_imagination_observation(self, state_history, action_history, observation_noise=True):
        """Construct observation from imagination state history (56 dims)."""
        obs_base_lin_vel = self.imagination_state_normalizer.inverse(state_history[:, -1])[:, 0:3]
        obs_base_ang_vel = self.imagination_state_normalizer.inverse(state_history[:, -1])[:, 3:6]
        obs_projected_gravity = self.imagination_state_normalizer.inverse(state_history[:, -1])[:, 6:9]
        obs_joint_pos = self.imagination_state_normalizer.inverse(state_history[:, -1])[:, 9:21]
        obs_joint_vel = self.imagination_state_normalizer.inverse(state_history[:, -1])[:, 21:33]
        self.obs_last_action = self.imagination_action_normalizer.inverse(action_history[:, -1])

        if observation_noise:
            obs_base_lin_vel += 2 * (torch.rand_like(obs_base_lin_vel) - 0.5) * 0.1
            obs_base_ang_vel += 2 * (torch.rand_like(obs_base_ang_vel) - 0.5) * 0.2
            obs_projected_gravity += 2 * (torch.rand_like(obs_projected_gravity) - 0.5) * 0.05
            obs_joint_pos += 2 * (torch.rand_like(obs_joint_pos) - 0.5) * 0.01
            obs_joint_vel += 2 * (torch.rand_like(obs_joint_vel) - 0.5) * 1.5

        obs = torch.cat([
            obs_base_lin_vel, obs_base_ang_vel, obs_projected_gravity,
            self.base_velocity, obs_joint_pos, obs_joint_vel, self.obs_last_action,
            # Gait observations (8 dims)
            self.imagination_gait_generator.gaits,
            torch.stack([self.imagination_gait_generator.first_foot_swing_height_target,
                         self.imagination_gait_generator.second_foot_swing_height_target], dim=1),
            torch.stack([self.imagination_gait_generator.gait_indices,
                         self.imagination_gait_generator.swing_height_indices], dim=1),
        ], dim=1)
        obs = TensorDict({"policy": obs}, batch_size=[self.num_imagination_envs], device=self.device)
        self.last_obs = obs
        return obs

    def _parse_imagination_states(self, imagination_states_denormalized):
        """Parse denormalized imagination states into named components."""
        base_lin_vel = imagination_states_denormalized[:, 0:3]
        base_ang_vel = imagination_states_denormalized[:, 3:6]
        projected_gravity = imagination_states_denormalized[:, 6:9]
        joint_pos = imagination_states_denormalized[:, 9:21]
        joint_vel = imagination_states_denormalized[:, 21:33]
        joint_torque = imagination_states_denormalized[:, 33:45]

        parsed_imagination_states = {
            "base_lin_vel": base_lin_vel,
            "base_ang_vel": base_ang_vel,
            "projected_gravity": projected_gravity,
            "joint_pos": joint_pos,
            "joint_vel": joint_vel,
            "joint_torque": joint_torque,
        }
        return parsed_imagination_states

    def _parse_extensions(self, extensions):
        """Parse extension outputs (placeholder)."""
        if extensions is None:
            return None
        parsed_extensions = {}
        return parsed_extensions

    def _parse_contacts(self, contacts):
        """Parse contact predictions for MiniPi (4 contacts: 2 calf + 2 foot)."""
        calf_contact = torch.sigmoid(contacts[:, 0:2]).round() if contacts is not None else None
        foot_contact = torch.sigmoid(contacts[:, 2:4]).round() if contacts is not None else None

        parsed_contacts = {
            "calf_contact": calf_contact,
            "foot_contact": foot_contact,
        }
        return parsed_contacts

    def _parse_terminations(self, terminations):
        """Parse termination predictions."""
        parsed_terminations = torch.sigmoid(terminations).squeeze(-1).round().bool() if terminations is not None else None
        return parsed_terminations

    def _compute_imagination_reward_terms(self, parsed_imagination_states, rollout_action, parsed_extensions, parsed_contacts):
        """Compute reward terms during imagination rollout."""
        base_lin_vel = parsed_imagination_states["base_lin_vel"]
        base_ang_vel = parsed_imagination_states["base_ang_vel"]
        projected_gravity = parsed_imagination_states["projected_gravity"]
        joint_pos = parsed_imagination_states["joint_pos"]
        joint_vel = parsed_imagination_states["joint_vel"]
        joint_torque = parsed_imagination_states["joint_torque"]
        # joint_vel is at obs indices [12:24] in the 48-dim base obs (before gait dims)
        joint_acc = (joint_vel - self.last_obs["policy"][:, 12:24]) / self.step_dt
        foot_contact = parsed_contacts["foot_contact"]

        lin_vel_error = torch.sum(torch.square(self.base_velocity[:, :2] - base_lin_vel[:, :2]), dim=1)
        ang_vel_error = torch.square(self.base_velocity[:, 2] - base_ang_vel[:, 2])

        track_lin_vel_xy_exp = torch.exp(-lin_vel_error / 0.25)
        track_ang_vel_z_exp = torch.exp(-ang_vel_error / 0.25)
        dof_acc_l2 = torch.sum(torch.square(joint_acc), dim=1)
        action_rate_l2 = torch.sum(torch.square(self.obs_last_action - rollout_action), dim=1)

        # Bipedal air time calculation (2 feet, threshold=0.4)
        if foot_contact is not None:
            first_contact = (self.current_contact_time > 0.0) * (self.current_contact_time < (self.step_dt + 1.0e-8))
            feet_air_time = torch.sum((self.last_air_time - 0.4) * first_contact, dim=1) * (
                torch.norm(self.base_velocity[:, :2], dim=1) > 0.1
            )

            is_contact = foot_contact.bool()
            is_first_contact = (self.current_air_time > 0) * is_contact
            is_first_detached = (self.current_contact_time > 0) * ~is_contact
            self.last_air_time = torch.where(
                is_first_contact,
                self.current_air_time + self.step_dt,
                self.last_air_time,
            )
            self.current_air_time = torch.where(
                ~is_contact, self.current_air_time + self.step_dt, 0.0
            )
            self.last_contact_time = torch.where(
                is_first_detached,
                self.current_contact_time + self.step_dt,
                self.last_contact_time,
            )
            self.current_contact_time = torch.where(
                is_contact, self.current_contact_time + self.step_dt, 0.0
            )
        else:
            feet_air_time = torch.zeros(self.num_imagination_envs, device=self.device)

        flat_orientation_l2 = torch.sum(torch.square(projected_gravity[:, :2]), dim=1)

        # tracking_contacts_shaped_force approximation:
        # swing phase (desired_contact > 0) with ground contact = penalty
        if foot_contact is not None:
            desired_swing = (self.imagination_gait_generator.desired_contact_states > 0).float()
            tracking_contacts_force = torch.sum(desired_swing * foot_contact, dim=1)
        else:
            tracking_contacts_force = torch.zeros(self.num_imagination_envs, device=self.device)

        # Zero placeholders for rewards that require body-level state not available in imagination
        termination_penalty = torch.zeros(self.num_imagination_envs, device=self.device)
        feet_slide = torch.zeros(self.num_imagination_envs, device=self.device)
        feet_distance = torch.zeros(self.num_imagination_envs, device=self.device)
        dof_pos_limits = torch.zeros(self.num_imagination_envs, device=self.device)
        tracking_feet_swing_height = torch.zeros(self.num_imagination_envs, device=self.device)
        tracking_contacts_vel = torch.zeros(self.num_imagination_envs, device=self.device)

        self.imagination_reward_per_step = {
            "track_lin_vel_xy_exp": track_lin_vel_xy_exp,
            "track_ang_vel_z_exp": track_ang_vel_z_exp,
            "feet_air_time": feet_air_time,
            "termination_penalty": termination_penalty,
            "flat_orientation_l2": flat_orientation_l2,
            "dof_acc_l2": dof_acc_l2,
            "action_rate_l2": action_rate_l2,
            "feet_slide": feet_slide,
            "feet_distance": feet_distance,
            "dof_pos_limits": dof_pos_limits,
            "tracking_feet_swing_height": tracking_feet_swing_height,
            "tracking_contacts_shaped_force": tracking_contacts_force,
            "tracking_contacts_shaped_vel": tracking_contacts_vel,
        }
        # Reconstruct last_obs with gait dims (56 total)
        last_obs = torch.cat([
            base_lin_vel, base_ang_vel, projected_gravity,
            self.base_velocity, joint_pos, joint_vel, rollout_action,
            self.imagination_gait_generator.gaits,
            torch.stack([self.imagination_gait_generator.first_foot_swing_height_target,
                         self.imagination_gait_generator.second_foot_swing_height_target], dim=1),
            torch.stack([self.imagination_gait_generator.gait_indices,
                         self.imagination_gait_generator.swing_height_indices], dim=1),
        ], dim=1)
        self.last_obs = TensorDict({"policy": last_obs}, batch_size=[self.num_imagination_envs], device=self.device)
