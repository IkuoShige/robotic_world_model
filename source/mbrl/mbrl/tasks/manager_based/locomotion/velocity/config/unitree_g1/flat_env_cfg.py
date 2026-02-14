# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
Unitree G1 Humanoid Robot Environment Configuration.

G1 is a full humanoid robot from Unitree. For locomotion tasks, we use 12 DOF for the legs:
- Left leg: hip_yaw, hip_roll, hip_pitch, knee, ankle_pitch, ankle_roll
- Right leg: hip_yaw, hip_roll, hip_pitch, knee, ankle_pitch, ankle_roll
"""

from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

# Try to import from Isaac Lab tasks, fallback to base if not available
try:
    from isaaclab_tasks.manager_based.locomotion.velocity.velocity_env_cfg import (
        LocomotionVelocityRoughEnvCfg,
        ObservationsCfg,
        RewardsCfg,
    )
    HAS_BASE_CFG = True
except ImportError:
    HAS_BASE_CFG = False
    from isaaclab.envs import ManagerBasedRLEnvCfg as LocomotionVelocityRoughEnvCfg
    ObservationsCfg = None
    RewardsCfg = None

from mbrl.mbrl.envs.mdp.commands import UniformVelocityCommand_Visualize, SampleUniformVelocityCommand
import mbrl.tasks.manager_based.locomotion.velocity.mdp as mdp


@configclass
class G1FlatEnvCfg(LocomotionVelocityRoughEnvCfg):
    """Base configuration for G1 flat terrain environment."""

    def __post_init__(self):
        if HAS_BASE_CFG:
            super().__post_init__()
            # Override for flat terrain
            self.scene.terrain.terrain_type = "plane"
            self.scene.terrain.terrain_generator = None
            # No height scan for flat terrain
            self.scene.height_scanner = None
            if hasattr(self.observations, 'policy') and hasattr(self.observations.policy, 'height_scan'):
                self.observations.policy.height_scan = None
            # No terrain curriculum
            if hasattr(self, 'curriculum') and hasattr(self.curriculum, 'terrain_levels'):
                self.curriculum.terrain_levels = None

            # G1-specific rewards for bipedal locomotion
            if hasattr(self, 'rewards'):
                self.rewards.flat_orientation_l2.weight = -5.0
                self.rewards.dof_torques_l2.weight = -2.5e-5
                self.rewards.feet_air_time.weight = 0.25  # Reduced for bipedal


@configclass
class G1FlatEnvCfg_INIT(G1FlatEnvCfg):
    """Initialization configuration for data collection."""

    def __post_init__(self):
        super().__post_init__()
        if HAS_BASE_CFG:
            # Relaxed rewards for initial exploration
            if hasattr(self, 'rewards'):
                self.rewards.flat_orientation_l2.weight = 0.0
                self.rewards.dof_torques_l2.weight = -1.0e-5
                self.rewards.feet_air_time.weight = 0.125


@configclass
class ObservationsCfg_PRETRAIN(ObservationsCfg if HAS_BASE_CFG else object):
    """Observation configuration for G1 pretraining.

    Inherits from ObservationsCfg to keep the 'policy' observation group
    required by RslRlVecEnvWrapper.
    """

    @configclass
    class SystemStateCfg(ObsGroup):
        """System state observations."""
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        joint_pos = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel)
        joint_torque = ObsTerm(func=mdp.joint_effort)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class SystemActionCfg(ObsGroup):
        """Action observations."""
        pred_actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class SystemExtensionCfg(ObsGroup):
        """Extension observations (placeholder)."""
        pass

    @configclass
    class SystemContactCfg(ObsGroup):
        """Contact observations for G1 (2 thigh/knee + 2 foot)."""
        # Thigh/knee contacts (undesired)
        thigh_contact = ObsTerm(
            func=mdp.body_contact,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*knee.*|.*thigh.*"),
                "threshold": 1.0
            }
        )
        # Foot contacts
        foot_contact = ObsTerm(
            func=mdp.body_contact,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*ankle.*|.*foot.*"),
                "threshold": 1.0
            }
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class SystemTerminationCfg(ObsGroup):
        """Termination observations."""
        base_contact = ObsTerm(
            func=mdp.body_contact,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names="pelvis|torso"),
                "threshold": 1.0
            }
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    # Observation groups
    system_state: SystemStateCfg = SystemStateCfg()
    system_action: SystemActionCfg = SystemActionCfg()
    system_contact: SystemContactCfg = SystemContactCfg()
    system_termination: SystemTerminationCfg = SystemTerminationCfg()


@configclass
class G1FlatEnvCfg_PRETRAIN(G1FlatEnvCfg):
    """Pretraining configuration for dynamics model learning."""
    observations: ObservationsCfg_PRETRAIN = ObservationsCfg_PRETRAIN()

    def __post_init__(self):
        super().__post_init__()
        if HAS_BASE_CFG:
            # 4096 envs recommended for 24GB VRAM with MBRL
            # Can try 6144 if memory allows, or reduce to 2048 if OOM
            self.scene.num_envs = 4096


@configclass
class G1FlatEnvCfg_FINETUNE(G1FlatEnvCfg_PRETRAIN):
    """Finetuning configuration with imagination rollouts."""

    def __post_init__(self) -> None:
        super().__post_init__()
        if HAS_BASE_CFG:
            self.scene.num_envs = 10
            self.scene.env_spacing = 2.5
            # Disable randomization for finetuning
            if hasattr(self.observations, 'policy'):
                self.observations.policy.enable_corruption = False
            # Override commands
            if hasattr(self.commands, 'base_velocity'):
                self.commands.base_velocity.class_type = SampleUniformVelocityCommand


@configclass
class G1FlatEnvCfg_VISUALIZE(G1FlatEnvCfg_PRETRAIN):
    """Visualization configuration."""

    def __post_init__(self):
        super().__post_init__()
        if HAS_BASE_CFG:
            # Small scene for visualization
            self.scene.num_envs = 10
            self.scene.env_spacing = 2.5
            # Disable randomization
            if hasattr(self.observations, 'policy'):
                self.observations.policy.enable_corruption = False
            # Remove pushing events
            if hasattr(self.events, 'base_external_force_torque'):
                self.events.base_external_force_torque = None
            if hasattr(self.events, 'push_robot'):
                self.events.push_robot = None
            # Override commands
            if hasattr(self.commands, 'base_velocity'):
                self.commands.base_velocity.class_type = UniformVelocityCommand_Visualize
                self.commands.base_velocity.resampling_time_range = (2.0, 2.0)
            # Override reset
            if hasattr(self.events, 'reset_base'):
                self.events.reset_base.func = mdp.reset_root_state_uniform_visualize
                self.events.reset_base.params = {
                    "pose_range": {"x": (-0.0, 0.0), "y": (-0.0, 0.0), "yaw": (1.57, 1.57)},
                    "velocity_range": {
                        "x": (-0.0, 0.0), "y": (-0.0, 0.0), "z": (-0.0, 0.0),
                        "roll": (-0.0, 0.0), "pitch": (-0.0, 0.0), "yaw": (-0.0, 0.0),
                    }
                }
            if hasattr(self.events, 'reset_robot_joints'):
                self.events.reset_robot_joints.func = mdp.reset_joints_by_scale_visualize
