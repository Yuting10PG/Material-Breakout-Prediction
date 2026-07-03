from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn


class _CausalConvBlock(nn.Module):
    """
    Single TCN block: two dilated causal 1-D convolutions with a residual connection.

    Causality is enforced by applying symmetric Conv1d padding and then trimming the
    right (future) side — the standard approach from Bai et al. (2018).
    BatchNorm + ReLU + Dropout are applied after each convolution.
    A 1×1 projection is used when the channel dimension changes.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int,
        dropout: float,
    ) -> None:
        super().__init__()
        # Amount of right-side padding to trim for causality
        pad = (kernel_size - 1) * dilation

        self.conv1 = nn.Conv1d(
            in_channels, out_channels, kernel_size, padding=pad, dilation=dilation
        )
        self.conv2 = nn.Conv1d(
            out_channels, out_channels, kernel_size, padding=pad, dilation=dilation
        )
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.downsample = (
            nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else None
        )
        self._pad = pad

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C_in, T)
        out = self.conv1(x)
        if self._pad > 0:
            out = out[:, :, : -self._pad]  # trim right → causal
        out = self.bn1(out)
        out = self.relu(out)
        out = self.dropout(out)

        out = self.conv2(out)
        if self._pad > 0:
            out = out[:, :, : -self._pad]
        out = self.bn2(out)
        out = self.relu(out)
        out = self.dropout(out)

        res = self.downsample(x) if self.downsample is not None else x
        return self.relu(out + res)


class TCNClassifier(nn.Module):
    """
    Lightweight TCN binary classifier for breakout-within-horizon prediction.

    Each block doubles the dilation (1, 2, 4, …) to grow the receptive field
    exponentially without adding depth.

    Args:
        n_features:  number of input sensor channels.
        channels:    output channel sizes for each TCN block.
        kernel_size: convolution kernel size (default 3).
        dropout:     dropout probability (default 0.2).

    Input shape:  (batch, seq_len, n_features)
    Output shape: (batch,) — raw logit; apply sigmoid for probability.
    """

    def __init__(
        self,
        n_features: int,
        channels: Tuple[int, ...] = (32, 64),
        kernel_size: int = 3,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()

        blocks: List[nn.Module] = []
        in_ch = n_features
        for i, out_ch in enumerate(channels):
            dilation = 2 ** i  # exponentially growing receptive field
            blocks.append(
                _CausalConvBlock(in_ch, out_ch, kernel_size, dilation, dropout)
            )
            in_ch = out_ch

        self.tcn = nn.Sequential(*blocks)
        self.fc = nn.Linear(in_ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F) → transpose to (B, F, T) for Conv1d
        out = self.tcn(x.permute(0, 2, 1))
        out = out[:, :, -1]  # representation at the final (most recent) time step
        return self.fc(out).squeeze(-1)

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Return sigmoid-transformed probability (no gradient tracking)."""
        return torch.sigmoid(self.forward(x))
