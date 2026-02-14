"""Compute normalization parameters (mean/std) from CSV replay buffer data.

Usage:
    python compute_normalization.py --csv_path assets/data_minipi/state_action_data_0.csv

The CSV is expected to have columns:
    [state(45), action(12), contact(4), termination(1)] = 62 columns total

Output: Prints Python list literals suitable for pasting into config files.
"""

import argparse
import numpy as np


def main():
    parser = argparse.ArgumentParser(description="Compute normalization params from CSV data.")
    parser.add_argument("--csv_path", type=str, required=True, help="Path to CSV data file.")
    parser.add_argument("--state_dim", type=int, default=45, help="State dimension.")
    parser.add_argument("--action_dim", type=int, default=12, help="Action dimension.")
    parser.add_argument("--eps", type=float, default=1e-6, help="Epsilon added to std.")
    args = parser.parse_args()

    data = np.loadtxt(args.csv_path, delimiter=",")
    print(f"Loaded data: {data.shape[0]} rows, {data.shape[1]} columns")

    state = data[:, :args.state_dim]
    action = data[:, args.state_dim:args.state_dim + args.action_dim]

    state_mean = state.mean(axis=0)
    state_std = state.std(axis=0) + args.eps
    action_mean = action.mean(axis=0)
    action_std = action.std(axis=0) + args.eps

    def fmt(arr):
        return "[" + ", ".join(f"{v:.6f}" for v in arr) + "]"

    print("\n# ===== State normalization =====")
    print(f"# state_dim = {args.state_dim}")
    print(f"state_data_mean = {fmt(state_mean)}")
    print(f"state_data_std  = {fmt(state_std)}")
    print(f"\n# ===== Action normalization =====")
    print(f"# action_dim = {args.action_dim}")
    print(f"action_data_mean = {fmt(action_mean)}")
    print(f"action_data_std  = {fmt(action_std)}")

    # Also print grouped breakdown for readability
    print("\n# ===== Grouped state breakdown =====")
    labels = [
        ("base_lin_vel", 0, 3),
        ("base_ang_vel", 3, 6),
        ("projected_gravity", 6, 9),
        ("joint_pos", 9, 21),
        ("joint_vel", 21, 33),
        ("joint_torque", 33, 45),
    ]
    for name, s, e in labels:
        if e <= args.state_dim:
            print(f"# {name} ({e - s})")
            print(f"#   mean: {fmt(state_mean[s:e])}")
            print(f"#   std:  {fmt(state_std[s:e])}")


if __name__ == "__main__":
    main()
