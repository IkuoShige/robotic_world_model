from envs.base import BaseEnv
import torch
from tensordict import TensorDict

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../../source/mbrl/mbrl/tasks/manager_based/locomotion/velocity/mdp"))
from gait import GaitGenerator


class MiniPiFlatEnv(BaseEnv):
    """Environment for MiniPi 12-DOF bipedal robot (lower-body humanoid) with gait generator."""

    def _init_additional_imagination_attributes(self):
        # Bipedal robot has 2 feet
        self.last_air_time = torch.zeros(self.num_envs, 2, device=self.device)
        self.current_air_time = torch.zeros(self.num_envs, 2, device=self.device)
        self.last_contact_time = torch.zeros(self.num_envs, 2, device=self.device)
        self.current_contact_time = torch.zeros(self.num_envs, 2, device=self.device)
        self.gait_generator = GaitGenerator(
            num_envs=self._num_envs, step_dt=self._step_dt, device=self.device)

    def _reset_additional_imagination_attributes(self, env_ids):
        self.last_air_time[env_ids] = 0.0
        self.current_air_time[env_ids] = 0.0
        self.last_contact_time[env_ids] = 0.0
        self.current_contact_time[env_ids] = 0.0
        self.gait_generator.resample_gaits(env_ids)

    def _init_imagination_command(self):
        r = torch.empty(self.num_envs, device=self.device)
        self.base_velocity = torch.zeros(self.num_envs, 3, device=self.device)
        self.is_standing_env = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.base_velocity[:, 0] = r.uniform_(0.0, 1.0)      # Forward only
        self.base_velocity[:, 1] = r.uniform_(-0.5, 0.5)    # Lateral
        self.base_velocity[:, 2] = r.uniform_(-1.0, 1.0)    # Yaw
        self.is_standing_env[:] = r.uniform_(0.0, 1.0) <= 0.02
        standing_env_ids = self.is_standing_env.nonzero(as_tuple=False).flatten()
        self.base_velocity[standing_env_ids, :] = 0.0
        self.gait_generator.resample_gaits(torch.arange(self._num_envs, device=self.device))

    def _reset_imagination_command(self, env_ids):
        r = torch.empty(len(env_ids), device=self.device)
        self.base_velocity[env_ids, 0] = r.uniform_(0.0, 1.0)      # Forward only
        self.base_velocity[env_ids, 1] = r.uniform_(-0.5, 0.5)    # Lateral
        self.base_velocity[env_ids, 2] = r.uniform_(-1.0, 1.0)    # Yaw
        self.is_standing_env[env_ids] = r.uniform_(0.0, 1.0) <= 0.02
        standing_env_ids = self.is_standing_env.nonzero(as_tuple=False).flatten()
        self.base_velocity[standing_env_ids, :] = 0.0
        self.gait_generator.resample_gaits(env_ids)

    def get_imagination_observation(self, state_history, action_history):
        state_history_denormalized, action_history_denormalized = self.dataset.denormalize(
            state_history[:, -1], action_history[:, -1]
        )
        obs_base_lin_vel = state_history_denormalized[:, 0:3]
        obs_base_ang_vel = state_history_denormalized[:, 3:6]
        obs_projected_gravity = state_history_denormalized[:, 6:9]
        obs_joint_pos = state_history_denormalized[:, 9:21]
        obs_joint_vel = state_history_denormalized[:, 21:33]
        self.obs_last_action = action_history_denormalized
        if self.observation_noise:
            obs_base_lin_vel += 2 * (torch.rand_like(obs_base_lin_vel) - 0.5) * 0.1
            obs_base_ang_vel += 2 * (torch.rand_like(obs_base_ang_vel) - 0.5) * 0.2
            obs_projected_gravity += 2 * (torch.rand_like(obs_projected_gravity) - 0.5) * 0.05
            obs_joint_pos += 2 * (torch.rand_like(obs_joint_pos) - 0.5) * 0.01
            obs_joint_vel += 2 * (torch.rand_like(obs_joint_vel) - 0.5) * 1.5
        obs = torch.cat(
            [
                obs_base_lin_vel,
                obs_base_ang_vel,
                obs_projected_gravity,
                self.base_velocity,
                obs_joint_pos,
                obs_joint_vel,
                self.obs_last_action,
                # Gait observations (8 dims)
                self.gait_generator.gaits,
                torch.stack([self.gait_generator.first_foot_swing_height_target,
                             self.gait_generator.second_foot_swing_height_target], dim=1),
                torch.stack([self.gait_generator.gait_indices,
                             self.gait_generator.swing_height_indices], dim=1),
            ],
            dim=1,
        )
        obs = TensorDict({"policy": obs}, batch_size=[self.num_envs], device=self.device)
        self.last_obs = obs
        return obs

    def _parse_imagination_states(self, imagination_states_denormalized):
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
        if extensions is None:
            return None
        parsed_extensions = {}
        return parsed_extensions

    def _parse_contacts(self, contacts):
        # MiniPi contact: 2 calf + 2 ankle_roll = 4 total
        # Calf contacts are undesired, ankle_roll contacts are foot contacts
        calf_contact = torch.sigmoid(contacts[:, 0:2]).round() if contacts is not None else None
        foot_contact = torch.sigmoid(contacts[:, 2:4]).round() if contacts is not None else None

        parsed_contacts = {
            "calf_contact": calf_contact,
            "foot_contact": foot_contact,
        }
        return parsed_contacts

    def _parse_terminations(self, terminations):
        parsed_terminations = (
            torch.sigmoid(terminations).squeeze(-1).round().bool() if terminations is not None else None
        )
        return parsed_terminations

    def _compute_imagination_reward_terms(
        self, parsed_imagination_states, rollout_action, parsed_extensions, parsed_contacts
    ):
        # Step gait generator at the beginning of reward computation
        self.gait_generator.step_contact_targets()

        base_lin_vel = parsed_imagination_states["base_lin_vel"]
        base_ang_vel = parsed_imagination_states["base_ang_vel"]
        projected_gravity = parsed_imagination_states["projected_gravity"]
        joint_pos = parsed_imagination_states["joint_pos"]
        joint_vel = parsed_imagination_states["joint_vel"]
        joint_torque = parsed_imagination_states["joint_torque"]
        # joint_vel is at obs indices [12:24] in the 48-dim base obs (before gait dims)
        joint_acc = (joint_vel - self.last_obs["policy"][:, 12:24]) / self._step_dt
        foot_contact = parsed_contacts["foot_contact"]

        lin_vel_error = torch.sum(torch.square(self.base_velocity[:, :2] - base_lin_vel[:, :2]), dim=1)
        ang_vel_error = torch.square(self.base_velocity[:, 2] - base_ang_vel[:, 2])

        track_lin_vel_xy_exp = torch.exp(-lin_vel_error / 0.25)
        track_ang_vel_z_exp = torch.exp(-ang_vel_error / 0.25)
        dof_acc_l2 = torch.sum(torch.square(joint_acc), dim=1)
        action_rate_l2 = torch.sum(torch.square(self.obs_last_action - rollout_action), dim=1)

        # Bipedal air time calculation (2 feet, threshold=0.4)
        if foot_contact is not None:
            first_contact = (self.current_contact_time > 0.0) * (
                self.current_contact_time < (self._step_dt + 1.0e-8)
            )
            feet_air_time = torch.sum((self.last_air_time - 0.4) * first_contact, dim=1) * (
                torch.norm(self.base_velocity[:, :2], dim=1) > 0.1
            )

            is_contact = foot_contact.bool()
            is_first_contact = (self.current_air_time > 0) * is_contact
            is_first_detached = (self.current_contact_time > 0) * ~is_contact
            self.last_air_time = torch.where(
                is_first_contact,
                self.current_air_time + self._step_dt,
                self.last_air_time,
            )
            self.current_air_time = torch.where(~is_contact, self.current_air_time + self._step_dt, 0.0)
            self.last_contact_time = torch.where(
                is_first_detached,
                self.current_contact_time + self._step_dt,
                self.last_contact_time,
            )
            self.current_contact_time = torch.where(is_contact, self.current_contact_time + self._step_dt, 0.0)
        else:
            feet_air_time = torch.zeros(self.num_envs, device=self.device)

        flat_orientation_l2 = torch.sum(torch.square(projected_gravity[:, :2]), dim=1)

        # tracking_contacts_shaped_force approximation:
        # swing phase (desired_contact > 0) with ground contact = penalty
        if foot_contact is not None:
            desired_swing = (self.gait_generator.desired_contact_states > 0).float()
            tracking_contacts_force = torch.sum(desired_swing * foot_contact, dim=1)
        else:
            tracking_contacts_force = torch.zeros(self.num_envs, device=self.device)

        # Zero placeholders for rewards that require body-level state not available in imagination
        termination_penalty = torch.zeros(self.num_envs, device=self.device)
        feet_slide = torch.zeros(self.num_envs, device=self.device)
        feet_distance = torch.zeros(self.num_envs, device=self.device)
        dof_pos_limits = torch.zeros(self.num_envs, device=self.device)
        tracking_feet_swing_height = torch.zeros(self.num_envs, device=self.device)
        tracking_contacts_vel = torch.zeros(self.num_envs, device=self.device)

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
        last_obs = torch.cat(
            [base_lin_vel, base_ang_vel, projected_gravity, self.base_velocity, joint_pos, joint_vel, rollout_action,
             self.gait_generator.gaits,
             torch.stack([self.gait_generator.first_foot_swing_height_target,
                          self.gait_generator.second_foot_swing_height_target], dim=1),
             torch.stack([self.gait_generator.gait_indices,
                          self.gait_generator.swing_height_indices], dim=1)],
            dim=1,
        )
        self.last_obs = TensorDict({"policy": last_obs}, batch_size=[self.num_envs], device=self.device)

    def _apply_interval_events(self, imagination_states_denormalized, parsed_imagination_states, event_ids):
        if len(event_ids) == 0:
            imagination_states, _ = self.dataset.normalize(imagination_states_denormalized, None)
        else:
            base_lin_vel = parsed_imagination_states["base_lin_vel"]
            velocity_range = {"x": (-0.5, 0.5), "y": (-0.5, 0.5)}
            r = torch.empty(len(event_ids), device=self.device)
            base_lin_vel[event_ids, 0] += r.uniform_(*velocity_range["x"])
            base_lin_vel[event_ids, 1] += r.uniform_(*velocity_range["y"])
            imagination_states_denormalized[event_ids, 0:3] = base_lin_vel[event_ids, 0:3]
            imagination_states, _ = self.dataset.normalize(imagination_states_denormalized, None)
        return imagination_states

    @property
    def state_dim(self):
        return 45

    @property
    def observation_dim(self):
        return 56

    @property
    def action_dim(self):
        return 12
