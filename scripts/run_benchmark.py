"""
Unified Benchmark Runner for Multivariate Time Series Forecasting.

Trains and evaluates any subset of {DLinear, TCN, Transformer, PatchTST, iTransformer}
on {weather, electricity} across forecasting horizons H in {96, 192, 336, 720}
under a strictly matched training and evaluation protocol.

Usage:
    python scripts/run_benchmark.py --models DLinear TCN Transformer --datasets weather electricity
    python scripts/run_benchmark.py --models PatchTST iTransformer --datasets weather --horizons 96 --save_predictions
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dataset import load_dataset
from src.metrics import evaluate_loader
from src.models import ALL_MODELS, build_model


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def select_sample_indices(n_test: int, n_samples: int = 8) -> np.ndarray:
    """Deterministically pick evenly spaced test window indices for visualization."""
    margin = max(1, n_test // 10)
    return np.linspace(margin, n_test - margin - 1, n_samples, dtype=np.int32)


def train_and_evaluate(
    model_name: str,
    dataset_name: str,
    pred_len: int,
    data_root: str,
    out_dir: Path,
    auto_download: bool = False,
    save_predictions: bool = False,
    overwrite: bool = False,
    device: torch.device | None = None,
) -> dict:
    metrics_dir = out_dir / "metrics"
    preds_dir = out_dir / "predictions"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    if save_predictions:
        preds_dir.mkdir(parents=True, exist_ok=True)

    exp_id = f"{model_name}_{dataset_name}_H{pred_len}"
    metrics_path = metrics_dir / f"{exp_id}.json"
    pred_path = preds_dir / f"{exp_id}.npz"

    if metrics_path.exists() and not overwrite and (not save_predictions or pred_path.exists()):
        print(f"[SKIP] {exp_id} already exists.", flush=True)
        return json.loads(metrics_path.read_text(encoding="utf-8"))

    cfg = json.loads((ROOT / "configs" / f"{dataset_name}.json").read_text(encoding="utf-8"))
    tr = cfg["training"]
    seq_len = int(cfg["seq_len"])
    seed = int(cfg["seed"])

    set_seed(seed)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    bundle = load_dataset(
        dataset_name=dataset_name,
        data_root=data_root,
        seq_len=seq_len,
        pred_len=pred_len,
        batch_size=tr["batch_size"],
        auto_download=auto_download,
    )

    model, model_args = build_model(
        model_name=model_name,
        dataset_name=dataset_name,
        seq_len=seq_len,
        pred_len=pred_len,
        n_vars=bundle.n_vars,
        n_mark=bundle.n_mark,
    )
    model = model.to(device)
    n_params = count_params(model)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=tr["lr"], weight_decay=tr["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=tr["epochs"], eta_min=tr["lr"] * 0.05
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    if use_amp:
        torch.cuda.reset_peak_memory_stats(device)

    print(
        f"[START] {exp_id} | params={n_params:,} | samples=({bundle.n_train}, {bundle.n_val}, {bundle.n_test}) | device={device}",
        flush=True,
    )

    best_val = float("inf")
    best_epoch = 0
    best_state = None
    epoch_logs = []
    t0 = time.perf_counter()

    for ep in range(1, tr["epochs"] + 1):
        ep_start = time.perf_counter()
        model.train()
        total_loss = 0.0
        n_batches = 0

        for xb, yb, xm in bundle.train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            xm_d = xm.to(device, non_blocking=True) if xm.numel() > 0 else None

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                pred = model(xb, xm_d)
                loss = F.mse_loss(pred, yb)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=tr["grad_clip"])
            scaler.step(optimizer)
            scaler.update()

            total_loss += float(loss.detach().item())
            n_batches += 1

        scheduler.step()
        train_loss = total_loss / max(1, n_batches)
        assert math.isfinite(train_loss), f"Non-finite training loss in {exp_id}: {train_loss}"

        val_metrics, _ = evaluate_loader(model, bundle.val_loader, device, pred_len, use_amp=use_amp)
        val_mse = val_metrics["mse"]

        if val_mse < best_val - 1e-6:
            best_val = val_mse
            best_epoch = ep
            best_state = copy.deepcopy(model.state_dict())

        ep_sec = round(time.perf_counter() - ep_start, 2)
        epoch_logs.append(
            {
                "epoch": ep,
                "train_mse": round(train_loss, 6),
                "val_mse": round(val_mse, 6),
                "best_epoch": best_epoch,
                "seconds": ep_sec,
            }
        )
        print(
            f"  {exp_id} ep {ep:02d}/{tr['epochs']} | train={train_loss:.5f} | val={val_mse:.5f} | best={best_val:.5f}@{best_epoch} ({ep_sec:.2f}s)",
            flush=True,
        )

        if ep - best_epoch >= tr["patience"]:
            break

    elapsed_sec = round(time.perf_counter() - t0, 2)
    assert best_state is not None
    model.load_state_dict(best_state, strict=True)

    sample_idx = select_sample_indices(bundle.n_test, n_samples=8) if save_predictions else None
    test_metrics, collected = evaluate_loader(
        model,
        bundle.test_loader,
        device,
        pred_len,
        use_amp=use_amp,
        collect_sample_indices=sample_idx,
    )

    peak_mib = (
        round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1) if use_amp else 0.0
    )

    record = {
        "exp_id": exp_id,
        "model": model_name,
        "dataset": bundle.name,
        "seq_len": seq_len,
        "pred_len": pred_len,
        "seed": seed,
        "params": n_params,
        "n_samples": [bundle.n_train, bundle.n_val, bundle.n_test],
        "best_epoch": best_epoch,
        "val_mse": best_val,
        "test_metrics": test_metrics,
        "elapsed_sec": elapsed_sec,
        "peak_allocated_mib": peak_mib,
        "training": tr,
        "model_args": model_args,
        "epochs": epoch_logs,
    }
    metrics_path.write_text(json.dumps(record, indent=2), encoding="utf-8")

    if save_predictions and collected:
        np.savez_compressed(
            pred_path,
            sample_indices=collected["sample_indices"],
            feature_names=np.array(bundle.feature_names),
            x_hist_norm=collected["x_hist_norm"],
            y_true_norm=collected["y_true_norm"],
            y_pred_norm=collected["y_pred_norm"],
            x_hist_phys=bundle.inverse_transform(collected["x_hist_norm"]),
            y_true_phys=bundle.inverse_transform(collected["y_true_norm"]),
            y_pred_phys=bundle.inverse_transform(collected["y_pred_norm"]),
        )

    print(
        f"[DONE] {exp_id} | test_mse={test_metrics['mse']:.5f} | test_mae={test_metrics['mae']:.5f} | time={elapsed_sec:.1f}s | peak={peak_mib:.1f} MiB",
        flush=True,
    )

    del model, optimizer, scheduler, bundle
    gc.collect()
    if use_amp:
        torch.cuda.empty_cache()

    return record


def main() -> None:
    parser = argparse.ArgumentParser(description="Multivariate Time Series Forecasting Benchmark")
    parser.add_argument("--models", nargs="+", default=ALL_MODELS, choices=ALL_MODELS)
    parser.add_argument("--datasets", nargs="+", default=["weather", "electricity"], choices=["weather", "electricity"])
    parser.add_argument("--horizons", nargs="+", type=int, default=[96, 192, 336, 720])
    parser.add_argument("--data_root", type=str, default=str(ROOT / "datasets"))
    parser.add_argument("--out_dir", type=str, default=str(ROOT / "results"))
    parser.add_argument("--auto_download", action="store_true")
    parser.add_argument("--save_predictions", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    for dataset_name in args.datasets:
        for horizon in args.horizons:
            for model_name in args.models:
                train_and_evaluate(
                    model_name=model_name,
                    dataset_name=dataset_name,
                    pred_len=horizon,
                    data_root=args.data_root,
                    out_dir=out_dir,
                    auto_download=args.auto_download,
                    save_predictions=args.save_predictions and (horizon == 96),
                    overwrite=args.overwrite,
                )


if __name__ == "__main__":
    main()
