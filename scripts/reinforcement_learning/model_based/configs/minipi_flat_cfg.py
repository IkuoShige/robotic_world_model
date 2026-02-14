from .base_cfg import BaseConfig
from dataclasses import dataclass, asdict, field
from typing import List, Dict


@dataclass
class MiniPiFlatConfig(BaseConfig):
    """Configuration for MiniPi 12-DOF bipedal robot (lower-body humanoid)."""
    experiment_name: str = "offline_minipi"

    @dataclass
    class ExperimentConfig(BaseConfig.ExperimentConfig):
        environment: str = "minipi_flat"

    @dataclass
    class EnvironmentConfig(BaseConfig.EnvironmentConfig):
        reward_term_weights: Dict[str, float] = field(default_factory=lambda: {
            "track_lin_vel_xy_exp": 1.0,
            "track_ang_vel_z_exp": 2.0,
            "feet_air_time": 0.75,
            "termination_penalty": -200.0,
            "flat_orientation_l2": -30.0,
            "dof_acc_l2": -2.5e-7,
            "action_rate_l2": -0.01,
            "feet_slide": -0.25,
            "feet_distance": -100.0,
            "dof_pos_limits": -1.0,
            "tracking_feet_swing_height": 5.0,
            "tracking_contacts_shaped_force": -2.0,
            "tracking_contacts_shaped_vel": -2.0,
        })
        uncertainty_penalty_weight: float = -1.0
        command_resample_interval_range: List[int] | None = field(default_factory=lambda: [100, 120])
        event_interval_range: List[int] = field(default_factory=lambda: [48, 96])

    @dataclass
    class DataConfig(BaseConfig.DataConfig):
        dataset_root: str = "assets"
        dataset_folder: str = "data_minipi"
        batch_data_size: int = 10000
        state_idx_dict: Dict[str, List[int]] = field(default_factory=lambda: {
            r"$v$\n$[m/s]$": [0, 1, 2],
            r"$\omega$\n$[rad/s]$": [3, 4, 5],
            r"$g$\n$[1]$": [6, 7, 8],
            r"$q$\n$[rad]$": [9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20],
            r"$\dot{q}$\n$[rad/s]$": [21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32],
            r"$\tau$\n$[Nm]$": [33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44],
        })
        # MiniPi normalization parameters (to be calibrated from real data)
        state_data_mean: List[float] = field(default_factory=lambda: [
            0.0, 0.0, 0.0,  # lin_vel
            0.0, 0.0, 0.0,  # ang_vel
            0.0, 0.0, -1.0,  # gravity
            # joint_pos (12 joints): hip_pitch, hip_roll, thigh, calf, ankle_pitch, ankle_roll (L/R)
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            # joint_vel (12 joints)
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            # joint_torque (12 joints)
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ])
        state_data_std: List[float] = field(default_factory=lambda: [
            0.5, 0.5, 0.1,  # lin_vel
            0.3, 0.3, 0.5,  # ang_vel
            0.02, 0.02, 0.04,  # gravity
            # joint_pos (12 joints)
            0.2, 0.1, 0.2, 0.3, 0.2, 0.1, 0.2, 0.1, 0.2, 0.3, 0.2, 0.1,
            # joint_vel (12 joints)
            1.5, 1.0, 1.5, 2.0, 1.5, 1.0, 1.5, 1.0, 1.5, 2.0, 1.5, 1.0,
            # joint_torque (12 joints)
            10.0, 5.0, 5.0, 10.0, 6.0, 3.0, 10.0, 5.0, 5.0, 10.0, 6.0, 3.0,
        ])
        action_data_mean: List[float] = field(default_factory=lambda: [0.0] * 12)
        action_data_std: List[float] = field(default_factory=lambda: [1.0] * 12)

    @dataclass
    class ModelArchitectureConfig(BaseConfig.ModelArchitectureConfig):
        history_horizon: int = 32
        forecast_horizon: int = 8
        ensemble_size: int = 5
        contact_dim: int = 4  # 2 calf + 2 ankle_roll (bipedal)
        termination_dim: int = 1
        architecture_config: Dict[str, object] = field(default_factory=lambda: {
            "type": "rnn",
            "rnn_type": "gru",
            "rnn_num_layers": 2,
            "rnn_hidden_size": 256,
            "state_mean_shape": [128],
            "state_logstd_shape": [128],
            "extension_shape": [128],
            "contact_shape": [128],
            "termination_shape": [128],
        })
        resume_path: str | None = "assets/models/pretrain_rnn_ens_minipi.pt"

    @dataclass
    class PolicyArchitectureConfig(BaseConfig.PolicyArchitectureConfig):
        observation_dim: int = 56
        action_dim: int = 12
        resume_path: str | None = None

    @dataclass
    class PolicyAlgorithmConfig(BaseConfig.PolicyAlgorithmConfig):
        learning_rate: float = 1.0e-4
        entropy_coef: float = 0.0001

    @dataclass
    class PolicyTrainingConfig(BaseConfig.PolicyTrainingConfig):
        save_interval: int = 50
        max_iterations: int = 500

    experiment_config: ExperimentConfig = field(default_factory=ExperimentConfig)
    environment_config: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    data_config: DataConfig = field(default_factory=DataConfig)
    model_architecture_config: ModelArchitectureConfig = field(default_factory=ModelArchitectureConfig)
    policy_architecture_config: PolicyArchitectureConfig = field(default_factory=PolicyArchitectureConfig)
    policy_algorithm_config: PolicyAlgorithmConfig = field(default_factory=PolicyAlgorithmConfig)
    policy_training_config: PolicyTrainingConfig = field(default_factory=PolicyTrainingConfig)
