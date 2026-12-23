"""
Forecasting Evaluation Metrics & Diagnostic Error Decomposition.

Computes:
- Global MSE and MAE across all samples, forecast horizons, and variates
- Horizon-segmented MSE: Near (first 1/3), Mid (middle 1/3), Far (final 1/3)
- Spectral MSE decomposition via Parseval's theorem (rFFT):
  Low-frequency trend/seasonal error vs. high-frequency fluctuation error
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import torch


@torch.no_grad()
def evaluate_loader(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    pred_len: int,
    use_amp: bool = True,
    collect_sample_indices: Optional[np.ndarray] = None,
) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
    """Evaluate a forecasting model on a DataLoader and optionally collect sample curves."""
    model.eval()
    total_sq = 0.0
    total_abs = 0.0
    total_cnt = 0

    h1 = pred_len // 3
    h2 = (2 * pred_len) // 3
    near_sq = mid_sq = far_sq = 0.0
    near_cnt = mid_cnt = far_cnt = 0
    low_sq = high_sq = 0.0
    freq_cnt = 0
    low_cut = max(2, pred_len // 12 + 1)

    sample_set = set(collect_sample_indices.tolist()) if collect_sample_indices is not None else None
    sample_x, sample_y, sample_p, sample_idx = [], [], [], []
    global_offset = 0

    amp_enabled = use_amp and (device.type == "cuda")

    for xb, yb, xm in loader:
        bsz = xb.size(0)
        xb_d = xb.to(device, non_blocking=True)
        yb_d = yb.to(device, non_blocking=True)
        xm_d = xm.to(device, non_blocking=True) if xm.numel() > 0 else None

        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
            y_hat = model(xb_d, xm_d)
        y_hat = y_hat.float()

        diff = y_hat - yb_d
        sq = diff * diff

        total_sq += float(sq.sum().item())
        total_abs += float(diff.abs().sum().item())
        total_cnt += sq.numel()

        near_sq += float(sq[:, :h1, :].sum().item())
        near_cnt += sq[:, :h1, :].numel()
        mid_sq += float(sq[:, h1:h2, :].sum().item())
        mid_cnt += sq[:, h1:h2, :].numel()
        far_sq += float(sq[:, h2:, :].sum().item())
        far_cnt += sq[:, h2:, :].numel()

        # Parseval spectral power decomposition along forecast horizon
        diff_f = torch.fft.rfft(diff, dim=1)
        n_freq = diff_f.size(1)
        w = torch.full((1, n_freq, 1), 2.0, device=device, dtype=diff.dtype)
        w[:, 0, :] = 1.0
        if pred_len % 2 == 0:
            w[:, -1, :] = 1.0
        power = (diff_f.real ** 2 + diff_f.imag ** 2) * w / (float(pred_len) ** 2)
        low_sq += float(power[:, :low_cut, :].sum().item())
        high_sq += float(power[:, low_cut:, :].sum().item())
        freq_cnt += bsz * diff.size(2)

        if sample_set is not None:
            for local_i in range(bsz):
                g_i = global_offset + local_i
                if g_i in sample_set:
                    sample_idx.append(g_i)
                    sample_x.append(xb[local_i].numpy())
                    sample_y.append(yb[local_i].numpy())
                    sample_p.append(y_hat[local_i].cpu().numpy())

        global_offset += bsz

    metrics = {
        "mse": total_sq / total_cnt,
        "mae": total_abs / total_cnt,
        "near_mse": near_sq / max(1, near_cnt),
        "mid_mse": mid_sq / max(1, mid_cnt),
        "far_mse": far_sq / max(1, far_cnt),
        "lowfreq_mse": low_sq / max(1, freq_cnt),
        "highfreq_mse": high_sq / max(1, freq_cnt),
    }

    collected: Dict[str, np.ndarray] = {}
    if sample_idx:
        collected["sample_indices"] = np.array(sample_idx, dtype=np.int32)
        collected["x_hist_norm"] = np.stack(sample_x, axis=0).astype(np.float32)
        collected["y_true_norm"] = np.stack(sample_y, axis=0).astype(np.float32)
        collected["y_pred_norm"] = np.stack(sample_p, axis=0).astype(np.float32)

    return metrics, collected
