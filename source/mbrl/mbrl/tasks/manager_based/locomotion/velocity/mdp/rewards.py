from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor
from isaaclab.utils.math import quat_rotate_inverse, yaw_quat

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def joint_pos_stand_still(
    env: ManagerBasedRLEnv, command_name: str, threshold: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Penalize joint position error from default on the articulation."""
    # extract the used quantities (to enable type-hinting)
    asset = env.scene[asset_cfg.name]
    # compute out of limits constraints
    command = torch.norm(env.command_manager.get_command(command_name), dim=1)
    return torch.sum(torch.abs(asset.data.joint_pos - asset.data.default_joint_pos), dim=1) * (command < threshold)


def feet_distance(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, min_dist: float = 0.115
) -> torch.Tensor:
    """Penalize feet being too close (crossing prevention for bipeds).

    This computes the lateral distance between the two feet in the yaw-aligned frame
    and penalizes when feet are closer than ``min_dist``.
    """
    asset = env.scene[asset_cfg.name]
    feet_pos = asset.data.body_pos_w[:, asset_cfg.body_ids, :]  # (N, 2, 3)
    feet_diff = feet_pos[:, 0, :] - feet_pos[:, 1, :]
    root_quat = asset.data.root_quat_w
    feet_diff_yaw = quat_rotate_inverse(yaw_quat(root_quat), feet_diff)
    lateral_dist = torch.abs(feet_diff_yaw[:, 1])
    return torch.clamp(min_dist - lateral_dist, min=0.0)


def foot_clearance(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, target_height: float, std: float, tanh_mult: float
) -> torch.Tensor:
    """Reward the swinging feet for clearing a specified height off the ground"""
    asset = env.scene[asset_cfg.name]
    foot_z_target_error = torch.square(asset.data.body_pos_w[:, asset_cfg.body_ids, 2] - target_height)
    foot_velocity_tanh = torch.tanh(tanh_mult * torch.norm(asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2], dim=2))
    return torch.exp(-torch.sum(foot_z_target_error * foot_velocity_tanh, dim=1) / std)


def tracking_feet_swing_height(
    env: ManagerBasedRLEnv, std: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Reward tracking swing height targets during swing phase.

    During swing phase (desired_contact > 0), reward the foot for reaching the
    target swing height from the gait generator.
    """
    asset = env.scene[asset_cfg.name]
    # Foot heights: (N, 2)
    foot_heights = asset.data.body_pos_w[:, asset_cfg.body_ids, 2]
    # Swing targets: (N, 2)
    swing_targets = torch.stack([
        env.gait_generator.first_foot_swing_height_target,
        env.gait_generator.second_foot_swing_height_target,
    ], dim=1)
    # Swing mask: positive desired_contact means swing phase
    swing_mask = (env.gait_generator.desired_contact_states > 0).float()
    # Height error
    height_error = torch.square(foot_heights - swing_targets)
    # Reward: exp(-error/std^2) only during swing
    reward = torch.exp(-height_error / (std ** 2)) * swing_mask
    return torch.sum(reward, dim=1)


def tracking_contacts_shaped_force(
    env: ManagerBasedRLEnv, gait_force_sigma: float, sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces")
) -> torch.Tensor:
    """Penalize ground contact forces during swing phase.

    During swing phase, the feet should not be in contact with the ground.
    Penalizes based on the magnitude of contact forces.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    # Net contact forces: (N, num_bodies, 3)
    net_forces = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, :]
    force_magnitude = torch.norm(net_forces, dim=-1)  # (N, 2)
    # Swing mask
    swing_mask = (env.gait_generator.desired_contact_states > 0).float()
    # Penalty: swing_mask * (1 - exp(-force^2 / sigma))
    penalty = swing_mask * (1.0 - torch.exp(-torch.square(force_magnitude) / gait_force_sigma))
    return torch.sum(penalty, dim=1)


def tracking_contacts_shaped_vel(
    env: ManagerBasedRLEnv, gait_vel_sigma: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Penalize foot velocity during stance phase.

    During stance phase, the feet should be stationary on the ground.
    Penalizes based on the magnitude of foot velocities.
    """
    asset = env.scene[asset_cfg.name]
    # Foot velocities: (N, 2, 3)
    foot_vel = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :]
    vel_magnitude = torch.norm(foot_vel, dim=-1)  # (N, 2)
    # Stance mask: negative desired_contact means stance phase
    stance_mask = (env.gait_generator.desired_contact_states <= 0).float()
    # Penalty: stance_mask * (1 - exp(-vel^2 / sigma))
    penalty = stance_mask * (1.0 - torch.exp(-torch.square(vel_magnitude) / gait_vel_sigma))
    return torch.sum(penalty, dim=1)
