"""
Vanilla Temporal Transformer Forecaster.
Reference: Vaswani et al., "Attention Is All You Need" (NeurIPS 2017).

Follows the classical time-step tokenization paradigm: each timestamp t in the
lookback window is projected into a d_model token (combining multivariate values,
sinusoidal positional encoding, and calendar marks), processed by temporal
multi-head self-attention layers, and projected directly to the forecast horizon.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn


class SinusoidalPositionalEncoding(nn.Module):
    """Fixed sinusoidal positional encoding over the temporal axis."""

    def __init__(self, d_model: int, max_len: int = 2048) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pe[:, : x.size(1), :]


class VanillaTransformer(nn.Module):
    """Temporal-attention Transformer baseline with RevIN and direct forecast head."""

    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        n_vars: int,
        n_mark: int = 0,
        d_model: int = 256,
        n_heads: int = 8,
        d_ff: int = 512,
        e_layers: int = 3,
        dropout: float = 0.1,
        use_norm: bool = True,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.n_vars = n_vars
        self.n_mark = n_mark
        self.use_norm = use_norm

        self.value_embed = nn.Linear(n_vars, d_model)
        self.mark_embed = nn.Linear(n_mark, d_model) if n_mark > 0 else None
        self.pos_embed = SinusoidalPositionalEncoding(d_model)
        self.embed_drop = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=e_layers,
            norm=nn.LayerNorm(d_model),
            enable_nested_tensor=False,
        )

        # Direct multi-horizon head avoids autoregressive drift
        self.temporal_proj = nn.Linear(seq_len, pred_len)
        self.output_proj = nn.Linear(d_model, n_vars)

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

        h = self.value_embed(x_in) + self.pos_embed(x_in)
        if self.mark_embed is not None and x_mark is not None and x_mark.numel() > 0:
            h = h + self.mark_embed(x_mark)
        h = self.embed_drop(h)

        h = self.encoder(h)  # (B, L, d_model)
        h = self.temporal_proj(h.permute(0, 2, 1)).permute(0, 2, 1)  # (B, H, d_model)
        out = self.output_proj(h)  # (B, H, N)

        if self.use_norm and means is not None and stdev is not None:
            out = out * stdev + means
        return out
