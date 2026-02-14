"""Collect RWM training data using a Pi_Isaaclab trained policy.

This is a backup data collection method for when the online pretraining
(MBPOOnPolicyRunner) does not produce good walking gaits.

It deploys a Pi_Isaaclab trained policy in the Isaac Sim environment and
records the following data per step:
    state (45): [base_lin_vel(3), base_ang_vel(3), projected_gravity(3),
                 joint_pos_rel(12), joint_vel_rel(12), joint_torque(12)]
    action (12): action targets
    contact (4): [l_calf, r_calf, l_ankle_roll, r_ankle_roll]
    termination (1): base_link contact

Output: CSV file with 62 columns, saved to --output_dir.

Usage:
    source /workspace/.venv/bin/activate
    cd /workspace/robotic_world_model/scripts/reinforcement_learning/rsl_rl
    python collect_data_from_pi.py --headless --num_envs 4096 \\
        --policy_path /workspace/Pi_Isaaclab/LeggedLab/logs/pai_flat/2026-02-10_10-50-37/model_9999.pt \\
        --num_steps 5000 \\
        --output_dir assets/data_minipi
"""

import argparse
import os
import sys

# Bootstrap isaaclab paths
import isaaclab_bootstrap  # noqa: F401

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Collect RWM data from Pi_Isaaclab policy.")
parser.add_argument("--headless", action="store_true", default=False)
parser.add_argument("--num_envs", type=int, default=4096)
parser.add_argument("--policy_path", type=str, required=True,
                    help="Path to Pi_Isaaclab trained model checkpoint.")
parser.add_argument("--num_steps", type=int, default=5000,
                    help="Number of environment steps to collect.")
parser.add_argument("--output_dir", type=str, default="assets/data_minipi",
                    help="Output directory for CSV file (relative to repo root).")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest follows after sim launch."""

import numpy as np
import torch

# Add Pi_Isaaclab to path for env imports
sys.path.insert(0, "/workspace/Pi_Isaaclab/LeggedLab")

from legged_lab.envs.pai.pai_env import PaiEnv
from legged_lab.envs.pai.pai_config import PaiFlatEnvCfg

from isaaclab.managers import SceneEntityCfg


def load_pi_policy(policy_path: str, device: str):
    """Load a Pi_Isaaclab trained policy (actor only)."""
    from rsl_rl.modules import ActorCritic

    checkpoint = torch.load(policy_path, map_location=device, weights_only=False)
    model_state = checkpoint["model_state_dict"]

    # Infer network dimensions from state dict
    actor_input_dim = model_state["actor.0.weight"].shape[1]
    actor_hidden_dims = []
    critic_hidden_dims = []
    for key in model_state:
        if key.startswith("actor.") and key.endswith(".weight") and "output" not in key:
            actor_hidden_dims.append(model_state[key].shape[0])
        if key.startswith("critic.") and key.endswith(".weight") and "output" not in key:
            critic_hidden_dims.append(model_state[key].shape[0])

    # Output dim from last layer
    actor_output_keys = [k for k in model_state if "output" in k and "actor" in k or k == "std"]
    action_dim = model_state["std"].shape[0] if "std" in model_state else 12

    actor_critic = ActorCritic(
        num_actor_obs=actor_input_dim,
        num_critic_obs=actor_input_dim,  # doesn't matter for inference
        num_actions=action_dim,
        actor_hidden_dims=actor_hidden_dims,
        critic_hidden_dims=critic_hidden_dims,
    ).to(device)
    actor_critic.load_state_dict(model_state, strict=False)
    actor_critic.eval()
    return actor_critic


def main():
    device = "cuda:0"

    # Create environment
    env_cfg = PaiFlatEnvCfg()
    env_cfg.scene.num_envs = args_cli.num_envs
    env = PaiEnv(cfg=env_cfg, hedless=args_cli.headless)

    # Load policy
    policy = load_pi_policy(args_cli.policy_path, device)

    # Resolve contact body IDs for RWM data format
    calf_cfg = SceneEntityCfg(name="contact_sensor", body_names=".*calf.*")
    calf_cfg.resolve(env.scene)
    ankle_cfg = SceneEntityCfg(name="contact_sensor", body_names=".*ankle_roll.*")
    ankle_cfg.resolve(env.scene)
    base_cfg = SceneEntityCfg(name="contact_sensor", body_names="base_link")
    base_cfg.resolve(env.scene)

    num_envs = env.num_envs
    num_steps = args_cli.num_steps
    all_data = []

    print(f"[INFO] Collecting {num_steps} steps from {num_envs} envs...")

    # Initial observation
    actor_obs, _ = env.compute_observations()

    for step in range(num_steps):
        # Get action from policy
        with torch.no_grad():
            actions = policy.act_inference(actor_obs)

        # Step environment
        actor_obs, _, _, _ = env.step(actions)

        # Extract RWM state (45-dim):
        robot = env.robot
        base_lin_vel = robot.data.root_lin_vel_b          # (N, 3)
        base_ang_vel = robot.data.root_ang_vel_b          # (N, 3)
        projected_gravity = robot.data.projected_gravity_b # (N, 3)
        joint_pos_rel = robot.data.joint_pos - robot.data.default_joint_pos  # (N, 12)
        joint_vel_rel = robot.data.joint_vel - robot.data.default_joint_vel  # (N, 12)
        joint_torque = robot.data.applied_torque           # (N, 12)

        state = torch.cat([
            base_lin_vel, base_ang_vel, projected_gravity,
            joint_pos_rel, joint_vel_rel, joint_torque
        ], dim=-1)  # (N, 45)

        # Contact data (4-dim): [l_calf, r_calf, l_ankle_roll, r_ankle_roll]
        net_forces = env.contact_sensor.data.net_forces_w_history
        calf_contact = (torch.norm(net_forces[:, 0, calf_cfg.body_ids], dim=-1) > 1.0).float()
        ankle_contact = (torch.norm(net_forces[:, 0, ankle_cfg.body_ids], dim=-1) > 1.0).float()
        contact = torch.cat([calf_contact, ankle_contact], dim=-1)  # (N, 4)

        # Termination (1-dim): base_link contact
        base_contact = (torch.norm(net_forces[:, 0, base_cfg.body_ids], dim=-1) > 1.0).float()
        termination = base_contact.max(dim=-1, keepdim=True)[0]  # (N, 1)

        # Combine: [state(45), action(12), contact(4), termination(1)] = 62 cols
        row = torch.cat([state, actions, contact, termination], dim=-1)
        all_data.append(row.cpu().numpy())

        if (step + 1) % 500 == 0:
            print(f"  Step {step + 1}/{num_steps}")

    # Stack and save
    data = np.concatenate(all_data, axis=0)  # (num_steps * num_envs, 62)
    print(f"[INFO] Collected data shape: {data.shape}")

    # Save to output directory
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
    output_dir = os.path.join(repo_root, args_cli.output_dir)
    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, "state_action_data_0.csv")
    np.savetxt(csv_path, data, delimiter=",", fmt="%.6f")
    print(f"[INFO] Saved CSV to {csv_path} ({data.shape[0]} rows, {data.shape[1]} cols)")


if __name__ == "__main__":
    main()
    simulation_app.close()
