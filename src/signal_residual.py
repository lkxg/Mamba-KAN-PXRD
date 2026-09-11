"""Local signal statistics and a learned-convolution capacity control."""
from __future__ import annotations

import math

import torch
from torch import nn


class LocalSignalResidual1D(nn.Module):
    """Project one raw-signal window per frontend token into a residual."""

    def __init__(
        self,
        *,
        signal_length: int,
        token_length: int,
        out_dim: int,
        mode: str = "peak_stats",
        hidden_dim: int = 32,
        init_scale: float = 0.0,
    ) -> None:
        super().__init__()
        if signal_length <= 0 or not 0 < token_length <= signal_length:
            raise ValueError("require 0 < token_length <= signal_length")
        if out_dim <= 0 or hidden_dim <= 0:
            raise ValueError("out_dim and hidden_dim must be positive")
        if mode not in {"peak_stats", "conv_control"}:
            raise ValueError("mode must be peak_stats or conv_control")
        if not math.isfinite(init_scale):
            raise ValueError("init_scale must be finite")

        self.signal_length = int(signal_length)
        self.token_length = int(token_length)
        self.mode = mode
        token_indices = torch.arange(self.token_length)
        starts = token_indices * self.signal_length // self.token_length
        ends = (
            (token_indices + 1) * self.signal_length + self.token_length - 1
        ) // self.token_length
        lengths = ends - starts
        self.window_size = int(lengths.max())
        offsets = torch.arange(self.window_size)
        valid = offsets.unsqueeze(0) < lengths.unsqueeze(1)
        indices = starts.unsqueeze(1) + offsets.unsqueeze(0)
        positions = (
            2.0 * offsets.float().unsqueeze(0)
            / (lengths - 1).clamp_min(1).float().unsqueeze(1)
            - 1.0
        )
        positions = positions.masked_fill(~valid | (lengths == 1).unsqueeze(1), 0.0)
        self.register_buffer(
            "window_indices", indices.clamp_max(self.signal_length - 1), persistent=False
        )
        self.register_buffer("window_valid", valid, persistent=False)
        self.register_buffer("window_lengths", lengths, persistent=False)
        self.register_buffer("window_positions", positions, persistent=False)

        self.project = nn.Sequential(
            nn.Linear(4, int(hidden_dim)),
            nn.GELU(),
            nn.Linear(int(hidden_dim), int(out_dim)),
            nn.LayerNorm(int(out_dim)),
        )
        self.scale = nn.Parameter(torch.tensor(float(init_scale)))
        self.conv = (
            nn.Conv1d(1, 4, kernel_size=self.window_size, stride=self.window_size)
            if mode == "conv_control"
            else None
        )

    def extract_features(self, signal: torch.Tensor) -> torch.Tensor:
        """Return max, mean, relative centroid, contrast, or four learned features."""
        if signal.ndim != 2 or signal.shape[1] != self.signal_length:
            raise ValueError(
                f"expected signal shape (B, {self.signal_length}), got {tuple(signal.shape)}"
            )
        windows = signal.float()[:, self.window_indices].clamp_min(0.0)
        windows = windows.masked_fill(~self.window_valid.unsqueeze(0), 0.0)
        if self.conv is not None:
            packed = windows.flatten(start_dim=1).unsqueeze(1)
            return self.conv(packed).transpose(1, 2)

        maximum = windows.amax(dim=-1)
        mean = windows.sum(dim=-1) / self.window_lengths.float().unsqueeze(0)
        normalizer = torch.where(maximum > 0, maximum, torch.ones_like(maximum))
        weights = windows / normalizer.unsqueeze(-1)
        mass = weights.sum(dim=-1).clamp_min(1.0)
        centroid = (
            weights * self.window_positions.float().unsqueeze(0)
        ).sum(dim=-1) / mass
        contrast = maximum - mean
        return torch.stack((maximum, mean, centroid, contrast), dim=-1)

    def forward(self, signal: torch.Tensor) -> torch.Tensor:
        residual = self.project(self.extract_features(signal))
        return self.scale.to(dtype=residual.dtype) * residual
