"""Clock-based gait generator for bipedal walking.

Ported from Pi_Isaaclab gait generator. No IsaacLab dependency.
"""

from __future__ import annotations

import torch


class GaitGenerator:
    """Clock-based gait generator for bipedal walking.

    Generates desired contact states and swing height targets based on a clock signal.
    The gait is parameterized by frequency, phase offset, duty cycle (stance duration),
    and swing height. Each environment samples its own gait parameters.
    """

    def __init__(
        self,
        num_envs: int,
        step_dt: float,
        device: str | torch.device,
        freq_range: tuple[float, float] = (1.0, 2.0),
        offset: float = 0.5,
        duration_range: tuple[float, float] = (0.5, 0.5),
        swing_height_range: tuple[float, float] = (0.05, 0.1),
    ):
        self.num_envs = num_envs
        self.step_dt = step_dt
        self.device = device
        self.freq_range = freq_range
        self.offset = offset
        self.duration_range = duration_range
        self.swing_height_range = swing_height_range

        # Gait parameters: (N, 4) - freq, offset, duration, swing_height
        self.gaits = torch.zeros(num_envs, 4, device=device)

        # Desired contact states: (N, 2) - positive=swing, negative=stance
        self.desired_contact_states = torch.zeros(num_envs, 2, device=device)

        # Phase indices: [0, 1)
        self.gait_indices = torch.zeros(num_envs, device=device)
        self.swing_height_indices = torch.zeros(num_envs, device=device)

        # Swing height targets per foot
        self.first_foot_swing_height_target = torch.zeros(num_envs, device=device)
        self.second_foot_swing_height_target = torch.zeros(num_envs, device=device)

        # Initialize all environments
        self.resample_gaits(torch.arange(num_envs, device=device))

    def resample_gaits(self, env_ids: torch.Tensor):
        """Resample gait parameters for specified environments and reset phase indices."""
        n = len(env_ids)
        if n == 0:
            return

        r = torch.empty(n, device=self.device)

        # Sample frequency
        self.gaits[env_ids, 0] = r.uniform_(self.freq_range[0], self.freq_range[1])
        # Fixed offset for biped (0.5 = alternating legs)
        self.gaits[env_ids, 1] = self.offset
        # Sample stance duration ratio
        self.gaits[env_ids, 2] = r.uniform_(self.duration_range[0], self.duration_range[1])
        # Sample swing height
        self.gaits[env_ids, 3] = r.uniform_(self.swing_height_range[0], self.swing_height_range[1])

        # Reset phase indices
        self.gait_indices[env_ids] = 0.0
        self.swing_height_indices[env_ids] = 0.0

    def step_contact_targets(self):
        """Advance gait clock by step_dt and update desired contact states and swing targets."""
        freq = self.gaits[:, 0]
        offset = self.gaits[:, 1]
        duration = self.gaits[:, 2]
        swing_height = self.gaits[:, 3]

        # Advance gait phase
        self.gait_indices = torch.fmod(self.gait_indices + self.step_dt * freq, 1.0)
        # Swing height phase runs at 2x frequency
        self.swing_height_indices = torch.fmod(self.swing_height_indices + self.step_dt * freq * 2.0, 1.0)

        # Foot 1 phase (no offset)
        foot1_phase = self.gait_indices
        # Foot 2 phase (with offset, typically 0.5 for biped)
        foot2_phase = torch.fmod(self.gait_indices + offset, 1.0)

        # Contact state: positive = swing, negative = stance
        # swing when phase > duration (stance ratio)
        self.desired_contact_states[:, 0] = self._phase_to_contact(foot1_phase, duration)
        self.desired_contact_states[:, 1] = self._phase_to_contact(foot2_phase, duration)

        # Swing height targets using sinusoidal profile
        # Foot 1: sin based on swing_height_indices (no offset)
        foot1_swing_phase = self.swing_height_indices
        # Foot 2: sin based on swing_height_indices + 0.5 offset
        foot2_swing_phase = torch.fmod(self.swing_height_indices + 0.5, 1.0)

        self.first_foot_swing_height_target = swing_height * torch.sin(foot1_swing_phase * torch.pi).clamp(min=0.0)
        self.second_foot_swing_height_target = swing_height * torch.sin(foot2_swing_phase * torch.pi).clamp(min=0.0)

    @staticmethod
    def _phase_to_contact(phase: torch.Tensor, duration: torch.Tensor) -> torch.Tensor:
        """Convert phase to contact state. Positive = swing, negative = stance."""
        # When phase < duration: stance (negative value)
        # When phase >= duration: swing (positive value)
        # Smooth transition: map to [-1, 1] range
        return (phase - duration) / (1.0 - duration + 1e-8) * (phase >= duration).float() + \
               (phase - duration) / (duration + 1e-8) * (phase < duration).float()
