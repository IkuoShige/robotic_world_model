# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
RSL-RL PPO configuration for Unitree G1 humanoid robot (legs only for locomotion).
"""

from isaaclab.utils import configclass

# Try to import base runner config
try:
    from rsl_rl.runners import OnPolicyRunnerCfg
    HAS_RSL_RL = True
except ImportError:
    HAS_RSL_RL = False
    OnPolicyRunnerCfg = object

from isaaclab_rl.rsl_rl import RslRlPpoActorCriticCfg

from mbrl.rl.rsl_rl import (
    RslRlSystemDynamicsCfg,
    RslRlNormalizerCfg,
    RslRlMbrlImaginationCfg,
    RslRlMbrlPpoAlgorithmCfg,
)


@configclass
class G1FlatPPORunnerCfg(OnPolicyRunnerCfg if HAS_RSL_RL else object):
    """Base PPO runner configuration for G1."""
    seed: int = 42
    device: str = "cuda:0"
    num_steps_per_env: int = 24
    max_iterations: int = 1500
    save_interval: int = 50
    experiment_name: str = "g1_flat"
    empirical_normalization: bool = False
    run_name: str = ""
    resume: bool = False
    clip_actions: float = 1.0

    # Policy network configuration
    policy: RslRlPpoActorCriticCfg = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_hidden_dims=[256, 256, 256],
        critic_hidden_dims=[256, 256, 256],
        activation="elu",
    )

    # Observation groups mapping
    obs_groups: dict = None  # Will be set to {"policy": ["policy"], "critic": ["policy"]}

    def __post_init__(self):
        if HAS_RSL_RL:
            super().__post_init__()
        # Default obs_groups if not set
        if self.obs_groups is None:
            self.obs_groups = {"policy": ["policy"], "critic": ["policy"]}

    # Logger settings
    logger: str = "tensorboard"
    neptune_project: str = "isaaclab"
    wandb_project: str = "isaaclab"

    # Checkpoint settings
    load_run: str = ".*"
    load_checkpoint: str = "model_.*.pt"


@configclass
class G1FlatPPOPretrainRunnerCfg(G1FlatPPORunnerCfg):
    """Pretrain configuration for G1 dynamics model learning."""
    class_name: str = "MBPOOnPolicyRunner"

    system_dynamics = RslRlSystemDynamicsCfg(
        ensemble_size=1,
        history_horizon=32,
        architecture_config={
            "type": "rnn",
            "rnn_type": "gru",
            "rnn_num_layers": 2,
            "rnn_hidden_size": 256,
            "state_mean_shape": [128],
            "state_logstd_shape": [128],
            "extension_shape": [128],
            "contact_shape": [128],
            "termination_shape": [128],
        },
        freeze_auxiliary=False,
    )

    # G1 state normalization (45-dim state for 12 leg joints)
    imagination = RslRlMbrlImaginationCfg(
        num_envs=0,
        num_steps_per_env=0,
        max_episode_length=0,
        command_resample_interval_range=None,
        uncertainty_penalty_weight=-0.0,
        state_normalizer=RslRlNormalizerCfg(
            mean=[
                # base_lin_vel (3)
                0.0, 0.0, 0.0,
                # base_ang_vel (3)
                0.0, 0.0, 0.0,
                # projected_gravity (3)
                0.0, 0.0, -1.0,
                # joint_pos (12): hip_yaw, hip_roll, hip_pitch, knee, ankle_pitch, ankle_roll (L, R)
                0.0, 0.0, -0.1, 0.3, -0.2, 0.0, 0.0, 0.0, -0.1, 0.3, -0.2, 0.0,
                # joint_vel (12)
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                # joint_torque (12)
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ],
            std=[
                # base_lin_vel (3)
                0.5, 0.5, 0.1,
                # base_ang_vel (3)
                0.3, 0.3, 0.5,
                # projected_gravity (3)
                0.02, 0.02, 0.04,
                # joint_pos (12)
                0.2, 0.2, 0.3, 0.3, 0.2, 0.1, 0.2, 0.2, 0.3, 0.3, 0.2, 0.1,
                # joint_vel (12)
                1.0, 1.0, 1.5, 2.0, 1.0, 0.5, 1.0, 1.0, 1.5, 2.0, 1.0, 0.5,
                # joint_torque (12)
                15.0, 15.0, 20.0, 25.0, 15.0, 10.0, 15.0, 15.0, 20.0, 25.0, 15.0, 10.0,
            ],
        ),
        action_normalizer=RslRlNormalizerCfg(
            mean=[0.0] * 12,
            std=[1.0] * 12,
        )
    )

    algorithm = RslRlMbrlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        policy_learning_rate=1.0e-3,
        system_dynamics_learning_rate=1.0e-3,
        system_dynamics_weight_decay=0.0,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        system_dynamics_forecast_horizon=8,
        system_dynamics_loss_weights={
            "state": 1.0, "sequence": 1.0, "bound": 1.0, "kl": 0.1,
            "extension": 1.0, "contact": 1.0, "termination": 1.0
        },
        system_dynamics_num_mini_batches=20,
        system_dynamics_mini_batch_size=5000,
        system_dynamics_replay_buffer_size=1000,
        system_dynamics_num_eval_trajectories=100,
        system_dynamics_len_eval_trajectory=400,
        system_dynamics_eval_traj_noise_scale=[0.1, 0.2, 0.4, 0.5, 0.8],
    )

    run_name = "pretrain"
    load_system_dynamics = False
    system_dynamics_load_path = None
    # Warmup iterations to fill replay buffer before system dynamics training
    # Should be > 0 to ensure buffer has data before evaluation
    system_dynamics_warmup_iterations = 50
    system_dynamics_num_visualizations = 4
    system_dynamics_state_idx_dict = {
        r"$v$\n$[m/s]$": [0, 1, 2],
        r"$\omega$\n$[rad/s]$": [3, 4, 5],
        r"$g$\n$[1]$": [6, 7, 8],
        r"$q$\n$[rad]$": [9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20],
        r"$\dot{q}$\n$[rad/s]$": [21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32],
        r"$\tau$\n$[Nm]$": [33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44],
    }
    pca_obs_buf_size = 10000

    def __post_init__(self):
        if HAS_RSL_RL:
            super().__post_init__()
        self.max_iterations = 2000


@configclass
class G1FlatPPOFinetuneRunnerCfg(G1FlatPPOPretrainRunnerCfg):
    """Finetune configuration with imagination rollouts."""
    resume = True
    load_run = ""  # Set to actual run directory
    load_system_dynamics = True
    system_dynamics_load_path = None  # Set to actual model path
    system_dynamics_warmup_iterations = 500
    run_name = "finetune"

    def __post_init__(self):
        super().__post_init__()
        # Enable imagination rollouts
        self.imagination.num_envs = 8192
        self.imagination.num_steps_per_env = 24
        self.imagination.max_episode_length = 256
        self.imagination.command_resample_interval_range = [100, 120]
        self.imagination.uncertainty_penalty_weight = -0.0


@configclass
class G1FlatPPOVisualizeRunnerCfg(G1FlatPPOPretrainRunnerCfg):
    """Visualization configuration."""
    resume = True
    load_system_dynamics = True
    system_dynamics_load_path = None  # Set to actual model path
    run_name = "visualize"
