"""
Temporal Convolutional Network (TCN) for Multivariate Time Series Forecasting.
Reference: Bai et al., "An Empirical Evaluation of Generic Convolutional and
Recurrent Networks for Sequence Modeling" (2018), https://arxiv.org/abs/1803.01271

Uses exponentially dilated causal 1D convolutions with residual connections and
reversible instance normalization (RevIN) to achieve a receptive field spanning
the full lookback window while preserving strict temporal causality.
"""

from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn as nn


class Chomp1d(nn.Module):
    """Trim trailing padding to enforce strict causal convolution."""

    def __init__(self, chomp_size: int) -> None:
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, :, :-self.chomp_size].contiguous() if self.chomp_size > 0 else x


class TemporalBlock(nn.Module):
    """Two-layer dilated causal Conv1D residual block."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        padding = (kernel_size - 1) * dilation
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding, dilation=dilation),
            Chomp1d(padding),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(out_channels, out_channels, kernel_size, padding=padding, dilation=dilation),
            Chomp1d(padding),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.downsample = (
            nn.Conv1d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels
            else nn.Identity()
        )
        self.norm = nn.GroupNorm(num_groups=8, num_channels=out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.net(x) + self.downsample(x))


class TCNForecaster(nn.Module):
    """
    Multivariate TCN Forecaster with RevIN and direct multi-horizon projection.

    With kernel_size=3 and 5 dilated blocks (d = 1, 2, 4, 8, 16), the effective
    receptive field is 1 + 2 * (3 - 1) * (1 + 2 + 4 + 8 + 16) = 125 > seq_len (96).
    """

    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        n_vars: int,
        n_mark: int = 0,
        channels: Sequence[int] = (128, 128, 128, 128, 128),
        kernel_size: int = 3,
        dropout: float = 0.15,
        use_norm: bool = True,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.n_vars = n_vars
        self.n_mark = n_mark
        self.use_norm = use_norm

        in_dim = n_vars + n_mark
        layers = []
        for idx, out_ch in enumerate(channels):
            in_ch = in_dim if idx == 0 else channels[idx - 1]
            dilation = 2 ** idx
            layers.append(
                TemporalBlock(
                    in_channels=in_ch,
                    out_channels=out_ch,
                    kernel_size=kernel_size,
                    dilation=dilation,
                    dropout=dropout,
                )
            )
        self.tcn = nn.Sequential(*layers)
        self.channel_proj = nn.Conv1d(channels[-1], n_vars, kernel_size=1)
        self.horizon_proj = nn.Linear(seq_len, pred_len)

    def forward(
        self, x: torch.Tensor, x_mark: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        # x: (B, L, N)
        if self.use_norm:
            means = x.mean(dim=1, keepdim=True).detach()
            x_in = x - means
            stdev = torch.sqrt(torch.var(x_in, dim=1, keepdim=True, unbiased=False) + 1e-5).detach()
            x_in = x_in / stdev
        else:
            x_in = x
            means = stdev = None

        if self.n_mark > 0 and x_mark is not None and x_mark.numel() > 0:
            h = torch.cat([x_in, x_mark], dim=-1)
        else:
            h = x_in

        h = h.permute(0, 2, 1)        # (B, N + M, L)
        h = self.tcn(h)               # (B, C, L)
        h = self.channel_proj(h)      # (B, N, L)
        out = self.horizon_proj(h).permute(0, 2, 1)  # (B, H, N)

        if self.use_norm and means is not None and stdev is not None:
            out = out * stdev + means
        return out
