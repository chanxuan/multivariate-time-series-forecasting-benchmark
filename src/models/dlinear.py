"""
DLinear: Are Transformers Effective for Time Series Forecasting? (AAAI 2023)
Paper: https://arxiv.org/abs/2205.13504

Decomposes each input series into a moving-average trend component and a
residual seasonal component, then applies linear temporal projections to each
before summing them into the forecast.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


class MovingAverage(nn.Module):
    """Edge-replicated moving average filter for trend extraction."""

    def __init__(self, kernel_size: int = 25) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, N)
        pad_left = (self.kernel_size - 1) // 2
        pad_right = self.kernel_size - 1 - pad_left
        front = x[:, :1, :].repeat(1, pad_left, 1)
        end = x[:, -1:, :].repeat(1, pad_right, 1)
        padded = torch.cat([front, x, end], dim=1)
        return self.avg(padded.permute(0, 2, 1)).permute(0, 2, 1)


class SeriesDecomposition(nn.Module):
    """Additive seasonal-trend series decomposition block."""

    def __init__(self, kernel_size: int = 25) -> None:
        super().__init__()
        self.moving_avg = MovingAverage(kernel_size)

    def forward(self, x: torch.Tensor):
        trend = self.moving_avg(x)
        seasonal = x - trend
        return seasonal, trend


class DLinear(nn.Module):
    """Decomposition-Linear model for long-term multivariate forecasting."""

    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        n_vars: int,
        kernel_size: int = 25,
        individual: bool = False,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.n_vars = n_vars
        self.individual = individual
        self.decomposition = SeriesDecomposition(kernel_size)

        if self.individual:
            self.linear_seasonal = nn.ModuleList(
                [nn.Linear(seq_len, pred_len) for _ in range(n_vars)]
            )
            self.linear_trend = nn.ModuleList(
                [nn.Linear(seq_len, pred_len) for _ in range(n_vars)]
            )
            for layer in list(self.linear_seasonal) + list(self.linear_trend):
                layer.weight = nn.Parameter(
                    (1.0 / seq_len) * torch.ones(pred_len, seq_len)
                )
        else:
            self.linear_seasonal = nn.Linear(seq_len, pred_len)
            self.linear_trend = nn.Linear(seq_len, pred_len)
            self.linear_seasonal.weight = nn.Parameter(
                (1.0 / seq_len) * torch.ones(pred_len, seq_len)
            )
            self.linear_trend.weight = nn.Parameter(
                (1.0 / seq_len) * torch.ones(pred_len, seq_len)
            )

    def forward(
        self, x: torch.Tensor, x_mark: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        del x_mark
        seasonal, trend = self.decomposition(x)
        seasonal = seasonal.permute(0, 2, 1)  # (B, N, L)
        trend = trend.permute(0, 2, 1)        # (B, N, L)

        if self.individual:
            out_s = torch.stack(
                [self.linear_seasonal[i](seasonal[:, i, :]) for i in range(self.n_vars)],
                dim=1,
            )
            out_t = torch.stack(
                [self.linear_trend[i](trend[:, i, :]) for i in range(self.n_vars)],
                dim=1,
            )
        else:
            out_s = self.linear_seasonal(seasonal)
            out_t = self.linear_trend(trend)

        return (out_s + out_t).permute(0, 2, 1)  # (B, H, N)
