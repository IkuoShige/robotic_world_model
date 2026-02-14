# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
MiniPi 12-DOF Lower-body Humanoid Robot Environment Configuration.

MiniPi is a lower-body only humanoid robot from HighTorque with 12 DOF (6 per leg):
- Left leg: l_hip_pitch, l_hip_roll, l_thigh, l_calf, l_ankle_pitch, l_ankle_roll
- Right leg: r_hip_pitch, r_hip_roll, r_thigh, r_calf, r_ankle_pitch, r_ankle_roll
"""

import os

from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
import isaaclab.sim as sim_utils
from isaaclab.sim.converters import UrdfConverterCfg
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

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
    # Placeholder - will need to be configured when Isaac Lab is set up
    from isaaclab.envs import ManagerBasedRLEnvCfg as LocomotionVelocityRoughEnvCfg
    ObservationsCfg = None
    RewardsCfg = None

from mbrl.mbrl.envs.mdp.commands import UniformVelocityCommand_Visualize, SampleUniformVelocityCommand
import mbrl.tasks.manager_based.locomotion.velocity.mdp as mdp


##
# MiniPi Robot Configuration
##

# Get the path to the URDF file
# Path from: source/mbrl/mbrl/tasks/manager_based/locomotion/velocity/config/minipi/
# To: robotic_world_model/assets/robots/minipi/ (9 levels up)
_MINIPI_ASSETS_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../../../../../../../../../assets/robots/minipi")
)

MINIPI_LEGS_ACTUATOR_CFG = ImplicitActuatorCfg(
    joint_names_expr=[".*_hip_pitch.*", ".*_hip_roll.*", ".*thigh.*", ".*calf.*"],
    effort_limit_sim=20.0,
    velocity_limit_sim=21.0,
    stiffness=20.0,
    damping=0.5,
    armature=0.01,
)
"""Configuration for MiniPi leg actuators (hip_pitch, hip_roll, thigh, calf)."""

MINIPI_FEET_ACTUATOR_CFG = ImplicitActuatorCfg(
    joint_names_expr=[".*ankle_pitch.*", ".*ankle_roll.*"],
    effort_limit_sim=20.0,
    velocity_limit_sim=21.1,
    stiffness=20.0,
    damping=0.5,
    armature=0.01,
)
"""Configuration for MiniPi feet actuators (ankle_pitch, ankle_roll)."""

MINIPI_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        asset_path=os.path.join(_MINIPI_ASSETS_DIR, "urdf/pi_12dof_release_v1.urdf"),
        activate_contact_sensors=True,
        fix_base=False,
        joint_drive=UrdfConverterCfg.JointDriveCfg(
            drive_type="force",
            target_type="position",
            gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(
                stiffness=0.0,  # Controlled by actuators
                damping=0.0,    # Controlled by actuators
            ),
        ),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True,
            solver_position_iteration_count=4,
            solver_velocity_iteration_count=0,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.3453),  # Base height
        joint_pos={
            ".*hip_pitch.*": 0.0,
            ".*hip_roll.*": 0.0,
            ".*thigh.*": 0.0,
            ".*calf.*": 0.0,
            ".*ankle_pitch.*": 0.0,
            ".*ankle_roll.*": 0.0,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={"legs": MINIPI_LEGS_ACTUATOR_CFG, "feet": MINIPI_FEET_ACTUATOR_CFG},
)
"""Configuration for MiniPi 12-DOF lower-body humanoid robot."""


@configclass
class MiniPiRewards:
    """Reward configuration for MiniPi biped walking (Pi_Isaaclab gait-based)."""

    # === Positive rewards (task) ===
    # Yaw-frame velocity tracking (H1/G1 pattern)
    track_lin_vel_xy_exp = RewTerm(
        func=mdp.track_lin_vel_xy_yaw_frame_exp,
        weight=1.0, params={"command_name": "base_velocity", "std": 0.5})
    track_ang_vel_z_exp = RewTerm(
        func=mdp.track_ang_vel_z_world_exp,
        weight=2.0, params={"command_name": "base_velocity", "std": 0.5})

    # Biped feet_air_time (H1 pattern: alternating single-foot stance reward)
    feet_air_time = RewTerm(
        func=mdp.feet_air_time_positive_biped,
        weight=0.75, params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*ankle_roll.*"),
            "threshold": 0.4})

    # === Negative rewards (penalties) ===
    termination_penalty = RewTerm(func=mdp.is_terminated, weight=-200.0)
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-30.0)
    dof_acc_l2 = RewTerm(func=mdp.joint_acc_l2, weight=-2.5e-7)
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.01)

    # Feet slide penalty (H1 pattern)
    feet_slide = RewTerm(func=mdp.feet_slide, weight=-0.25, params={
        "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*ankle_roll.*"),
        "asset_cfg": SceneEntityCfg("robot", body_names=".*ankle_roll.*")})

    # Feet distance penalty (Pi_Isaaclab: prevent leg crossing)
    feet_distance = RewTerm(func=mdp.feet_distance, weight=-100.0, params={
        "asset_cfg": SceneEntityCfg("robot", body_names=".*ankle_roll.*"),
        "min_dist": 0.115})

    # Ankle joint limit penalty (H1 pattern)
    dof_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-1.0, params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=".*ankle.*")})

    # === Gait-based rewards (Pi_Isaaclab) ===
    # Swing height tracking (strongest walking signal)
    tracking_feet_swing_height = RewTerm(
        func=mdp.tracking_feet_swing_height, weight=5.0, params={
            "std": 0.05,
            "asset_cfg": SceneEntityCfg("robot", body_names=".*ankle_roll.*")})

    # Penalize contact forces during swing phase
    tracking_contacts_shaped_force = RewTerm(
        func=mdp.tracking_contacts_shaped_force, weight=-2.0, params={
            "gait_force_sigma": 100.0,
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*ankle_roll.*")})

    # Penalize foot velocity during stance phase
    tracking_contacts_shaped_vel = RewTerm(
        func=mdp.tracking_contacts_shaped_vel, weight=-2.0, params={
            "gait_vel_sigma": 0.5,
            "asset_cfg": SceneEntityCfg("robot", body_names=".*ankle_roll.*")})


@configclass
class MiniPiFlatEnvCfg(LocomotionVelocityRoughEnvCfg):
    """Base configuration for MiniPi flat terrain environment."""

    rewards: MiniPiRewards = MiniPiRewards()

    def __post_init__(self):
        if HAS_BASE_CFG:
            super().__post_init__()

            # Set MiniPi robot
            self.scene.robot = MINIPI_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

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

            # Action scale: 0.25 for biped (Pi_Isaaclab, base is 0.5)
            self.actions.joint_pos.scale = 0.25

            # === Events: biped walking pattern (H1/G1) ===
            # Disable push and mass randomization (biped is inherently unstable)
            self.events.push_robot = None
            self.events.add_base_mass = None

            # No joint position randomization on reset (H1 pattern)
            self.events.reset_robot_joints.params["position_range"] = (1.0, 1.0)

            # Zero initial velocity on reset (H1 pattern)
            self.events.reset_base.params = {
                "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)},
                "velocity_range": {
                    "x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0),
                    "roll": (0.0, 0.0), "pitch": (0.0, 0.0), "yaw": (0.0, 0.0)},
            }

            # Fix body_names for base_external_force_torque
            self.events.base_external_force_torque.params["asset_cfg"].body_names = ["base_link"]

            # Fix termination body_names
            self.terminations.base_contact.params["sensor_cfg"].body_names = "base_link"

            # === Command ranges: safe for biped (H1/G1 pattern) ===
            self.commands.base_velocity.ranges.lin_vel_x = (0.0, 1.0)     # Forward only
            self.commands.base_velocity.ranges.lin_vel_y = (-0.5, 0.5)    # Lateral
            self.commands.base_velocity.ranges.ang_vel_z = (-1.0, 1.0)    # Yaw

            # === Gait observations appended to policy group (8 dims at end) ===
            if hasattr(self.observations, 'policy'):
                self.observations.policy.gait_params = ObsTerm(func=mdp.gait_params)
                self.observations.policy.gait_swing_targets = ObsTerm(func=mdp.gait_swing_targets)
                self.observations.policy.gait_clock = ObsTerm(func=mdp.gait_clock)


@configclass
class MiniPiFlatEnvCfg_INIT(MiniPiFlatEnvCfg):
    """Initialization configuration for data collection."""

    def __post_init__(self):
        super().__post_init__()
        if HAS_BASE_CFG:
            # Relaxed rewards for initial exploration
            if hasattr(self, 'rewards'):
                self.rewards.flat_orientation_l2.weight = 0.0
                self.rewards.feet_air_time.weight = 0.125
                # Disable gait rewards for init stage (initial exploration)
                self.rewards.tracking_feet_swing_height.weight = 0.0
                self.rewards.tracking_contacts_shaped_force.weight = 0.0
                self.rewards.tracking_contacts_shaped_vel.weight = 0.0


@configclass
class ObservationsCfg_PRETRAIN(ObservationsCfg if HAS_BASE_CFG else object):
    """Observation configuration for MiniPi pretraining.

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
        """Contact observations for MiniPi (2 calf + 2 ankle_roll)."""
        # Calf contacts (undesired)
        calf_contact = ObsTerm(
            func=mdp.body_contact,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*calf.*"),
                "threshold": 1.0
            }
        )
        # Foot contacts (ankle_roll)
        foot_contact = ObsTerm(
            func=mdp.body_contact,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*ankle_roll.*"),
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
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names="base_link"),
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
class MiniPiFlatEnvCfg_PRETRAIN(MiniPiFlatEnvCfg):
    """Pretraining configuration for dynamics model learning."""
    observations: ObservationsCfg_PRETRAIN = ObservationsCfg_PRETRAIN()

    def __post_init__(self):
        super().__post_init__()
        if HAS_BASE_CFG:
            # 4096 envs recommended for 24GB VRAM with MBRL
            # Can try 6144 if memory allows, or reduce to 2048 if OOM
            self.scene.num_envs = 4096


@configclass
class MiniPiFlatEnvCfg_FINETUNE(MiniPiFlatEnvCfg_PRETRAIN):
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
class MiniPiFlatEnvCfg_VISUALIZE(MiniPiFlatEnvCfg_PRETRAIN):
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
