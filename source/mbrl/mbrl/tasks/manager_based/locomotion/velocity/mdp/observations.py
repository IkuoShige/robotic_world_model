from __future__ import annotations

import torch
from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers.manager_base import ManagerTermBase
from isaaclab.managers.manager_term_cfg import ObservationTermCfg
from isaaclab.sensors import Camera, Imu, RayCaster, RayCasterCamera, TiledCamera

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv

# Compatibility shim for isaaclab versions without io_descriptors
# These decorators are used for metadata/introspection only and don't affect functionality
try:
    from isaaclab.envs.utils.io_descriptors import (
        generic_io_descriptor,
        record_body_names,
        record_dtype,
        record_joint_names,
        record_joint_pos_offsets,
        record_joint_vel_offsets,
        record_shape,
    )
except ImportError:
    # Provide dummy implementations for older isaaclab versions
    def generic_io_descriptor(*args, **kwargs):
        """Pass-through decorator for isaaclab < 2.2 compatibility."""
        def decorator(func):
            return func
        return decorator

    # Dummy record functions (not used when decorator is pass-through)
    record_body_names = None
    record_dtype = None
    record_joint_names = None
    record_joint_pos_offsets = None
    record_joint_vel_offsets = None
    record_shape = None


@generic_io_descriptor(
    observation_type="RootState", on_inspect=[record_shape, record_dtype]
)
def over_orientation(env: ManagerBasedEnv, limit_angle: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Bad orientation.
    
    Note: This function is typically used as a termination condition.
    
    Args:
        env: The environment.
        limit_angle: The limit angle in radians.
        asset_cfg: The RigidObject associated with this observation.

    Returns:
        A boolean tensor indicating whether the orientation is bad.
    """
    # extract the used quantities (to enable type-hinting)
    asset: RigidObject = env.scene[asset_cfg.name]
    return torch.acos(-asset.data.projected_gravity_b[:, 2]).abs().unsqueeze(-1) > limit_angle


@generic_io_descriptor(observation_type="BodyState", on_inspect=[record_shape, record_dtype, record_body_names])
def body_height_w(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """The height of bodies of an Articulation.

    Note: Only the bodies configured in :attr:`asset_cfg.body_ids` will have their poses returned.

    Args:
        env: The environment.
        asset_cfg: The Articulation associated with this observation.

    Returns:
        The height of the bodies of the Articulation. Output is stacked horizontally per body.
    """
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    return asset.data.body_pos_w[:, asset_cfg.body_ids, 2]


@generic_io_descriptor(observation_type="BodyState", on_inspect=[record_shape, record_dtype, record_body_names])
def body_lin_vel_w_norm(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """The linear velocity of bodies of an Articulation.

    Note: Only the bodies configured in :attr:`asset_cfg.body_ids` will have their poses returned.

    Args:
        env: The environment.
        asset_cfg: The Articulation associated with this observation.

    Returns:
        The linear velocity of bodies of an Articulation. Output is stacked horizontally per body.
    """
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    return torch.norm(asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2], dim=2)


@generic_io_descriptor(observation_type="JointState", on_inspect=[record_shape, record_dtype, record_joint_names])
def joint_effort(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """The applied torque/effort of joints of an Articulation.

    This is the torque computed by the actuator model and applied to the joints.

    Args:
        env: The environment.
        asset_cfg: The Articulation associated with this observation.

    Returns:
        The applied torque of the joints. Shape is (num_envs, num_joints).
    """
    asset: Articulation = env.scene[asset_cfg.name]
    return asset.data.applied_torque[:, asset_cfg.joint_ids]


def gait_params(env: ManagerBasedEnv) -> torch.Tensor:
    """Gait parameters: freq, offset, duration, swing_height. Shape: (N, 4)."""
    return env.gait_generator.gaits


def gait_swing_targets(env: ManagerBasedEnv) -> torch.Tensor:
    """Swing height targets for each foot. Shape: (N, 2)."""
    return torch.stack([
        env.gait_generator.first_foot_swing_height_target,
        env.gait_generator.second_foot_swing_height_target,
    ], dim=1)


def gait_clock(env: ManagerBasedEnv) -> torch.Tensor:
    """Gait phase indices: gait_indices and swing_height_indices. Shape: (N, 2)."""
    return torch.stack([
        env.gait_generator.gait_indices,
        env.gait_generator.swing_height_indices,
    ], dim=1)
