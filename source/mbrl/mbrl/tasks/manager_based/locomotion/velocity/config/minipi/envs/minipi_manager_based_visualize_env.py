# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
MiniPi Manager-Based Visualization Environment.

This environment handles visualization of imagination rollouts for the MiniPi robot.
"""

from __future__ import annotations

import torch

from mbrl.mbrl.envs import ManagerBasedVisualizeEnv
from .minipi_manager_based_mbrl_env import MiniPiManagerBasedMBRLEnv
from mbrl.mbrl.envs.mdp.events import reset_joints_to_specified, reset_root_velocity_to_specified
from isaaclab.utils.math import quat_apply


class MiniPiManagerBasedVisualizeEnv(ManagerBasedVisualizeEnv, MiniPiManagerBasedMBRLEnv):
    """Visualization environment for MiniPi humanoid robot."""

    def step(self, action):
        """Step gait generator before visualize environment step."""
        self.gait_generator.step_contact_targets()
        return ManagerBasedVisualizeEnv.step(self, action)

    def _reset_imagination_sim(self, parsed_imagination_states):
        """Reset simulation state based on imagination state predictions."""
        base_lin_vel = parsed_imagination_states["base_lin_vel"]
        base_ang_vel = parsed_imagination_states["base_ang_vel"]
        joint_pos = parsed_imagination_states["joint_pos"]
        joint_pos += self.default_joint_pos
        joint_vel = parsed_imagination_states["joint_vel"]
        joint_vel += self.default_joint_vel

        root_quat_w = self.scene["robot"].data.root_quat_w[self.env_ids_imagination]

        base_lin_vel_w = quat_apply(root_quat_w, base_lin_vel)
        base_ang_vel_w = quat_apply(root_quat_w, base_ang_vel)

        velocities = torch.cat([base_lin_vel_w, base_ang_vel_w], dim=1)

        reset_joints_to_specified(self, self.env_ids_imagination, joint_pos, joint_vel)
        reset_root_velocity_to_specified(self, self.env_ids_imagination, velocities)
