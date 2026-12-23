"""
Unified Model Registry for the Multivariate Time Series Forecasting Benchmark.

Provides a single interface `model(x, x_mark) -> y_pred` across all 5 architectures:
1. DLinear      (AAAI 2023) - Moving-average decomposition + linear temporal mapping
2. TCN          (Bai 2018)  - Dilated causal 1D convolutional residual network
3. Transformer  (2017)      - Vanilla temporal-axis self-attention encoder
4. PatchTST     (ICLR 2023) - Channel-independent patched Transformer (official impl)
5. iTransformer (ICLR 2024) - Inverted variate-as-token Transformer (official impl)
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn

from .dlinear import DLinear
from .tcn import TCNForecaster
from .transformer import VanillaTransformer
from .vendor.PatchTST.net import Model as _PatchTSTModel
from .vendor.iTransformer.net import Model as _iTransformerModel

ALL_MODELS = ["DLinear", "TCN", "Transformer", "PatchTST", "iTransformer"]


class _PatchTSTAdapter(nn.Module):
    def __init__(self, cfg: Dict[str, Any]) -> None:
        super().__init__()
        self.net = _PatchTSTModel(SimpleNamespace(**cfg))

    def forward(
        self, x: torch.Tensor, x_mark: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        del x_mark
        return self.net(x)


class _iTransformerAdapter(nn.Module):
    def __init__(self, cfg: Dict[str, Any]) -> None:
        super().__init__()
        self.net = _iTransformerModel(SimpleNamespace(**cfg))

    def forward(
        self, x: torch.Tensor, x_mark: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        return self.net(x, x_mark, None, None)


def get_model_config(
    model_name: str,
    dataset_name: str,
    seq_len: int,
    pred_len: int,
    n_vars: int,
    n_mark: int,
) -> Dict[str, Any]:
    """Return canonical architecture hyperparameters for a given model and dataset."""
    del dataset_name
    if model_name == "DLinear":
        return {
            "seq_len": seq_len,
            "pred_len": pred_len,
            "n_vars": n_vars,
            "kernel_size": 25,
            "individual": False,
        }
    if model_name == "TCN":
        return {
            "seq_len": seq_len,
            "pred_len": pred_len,
            "n_vars": n_vars,
            "n_mark": n_mark,
            "channels": [128, 128, 128, 128, 128],
            "kernel_size": 3,
            "dropout": 0.15,
            "use_norm": True,
        }
    if model_name == "Transformer":
        return {
            "seq_len": seq_len,
            "pred_len": pred_len,
            "n_vars": n_vars,
            "n_mark": n_mark,
            "d_model": 256,
            "n_heads": 8,
            "d_ff": 512,
            "e_layers": 3,
            "dropout": 0.1,
            "use_norm": True,
        }
    if model_name == "PatchTST":
        return {
            "enc_in": n_vars,
            "seq_len": seq_len,
            "pred_len": pred_len,
            "e_layers": 3,
            "n_heads": 16,
            "d_model": 128,
            "d_ff": 256,
            "dropout": 0.2,
            "fc_dropout": 0.2,
            "head_dropout": 0.0,
            "patch_len": 16,
            "stride": 8,
            "padding_patch": "end",
            "revin": True,
            "individual": False,
            "affine": False,
            "subtract_last": False,
            "decomposition": False,
            "kernel_size": 25,
        }
    if model_name == "iTransformer":
        return {
            "enc_in": n_vars,
            "seq_len": seq_len,
            "pred_len": pred_len,
            "d_model": 512,
            "d_ff": 512,
            "e_layers": 3,
            "n_heads": 8,
            "factor": 1,
            "embed": "timeF",
            "freq": "h",
            "output_attention": False,
            "dropout": 0.1,
            "activation": "gelu",
            "use_norm": True,
            "class_strategy": "projection",
        }
    raise ValueError(f"Unknown model '{model_name}'. Available: {ALL_MODELS}")


def build_model(
    model_name: str,
    dataset_name: str,
    seq_len: int,
    pred_len: int,
    n_vars: int,
    n_mark: int,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Instantiate a benchmark model and return (model, config_dict)."""
    cfg = get_model_config(model_name, dataset_name, seq_len, pred_len, n_vars, n_mark)
    if model_name == "DLinear":
        model: nn.Module = DLinear(**cfg)
    elif model_name == "TCN":
        model = TCNForecaster(**cfg)
    elif model_name == "Transformer":
        model = VanillaTransformer(**cfg)
    elif model_name == "PatchTST":
        model = _PatchTSTAdapter(cfg)
    elif model_name == "iTransformer":
        model = _iTransformerAdapter(cfg)
    else:
        raise ValueError(f"Unknown model '{model_name}'")
    return model, cfg
