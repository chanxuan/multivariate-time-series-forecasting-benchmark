"""
Standardized Computational Efficiency Profiler.

Measures trainable parameter count, forward inference latency (ms/batch),
throughput (samples/sec), and peak GPU memory (MiB) for all 5 models under
identical batch_size=32, FP16 AMP, and CUDA-synchronized timing.
"""

from __future__ import annotations

import csv
import gc
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models import ALL_MODELS, build_model

DATASET_SPECS = {
    "weather": {"pretty": "Weather", "n_vars": 21, "n_mark": 4},
    "electricity": {"pretty": "Electricity", "n_vars": 321, "n_mark": 4},
}


def profile_model(
    model_name: str,
    dataset_name: str,
    pred_len: int,
    seq_len: int = 96,
    batch_size: int = 32,
    warmup: int = 15,
    iters: int = 60,
) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    spec = DATASET_SPECS[dataset_name]

    model, _ = build_model(
        model_name=model_name,
        dataset_name=dataset_name,
        seq_len=seq_len,
        pred_len=pred_len,
        n_vars=spec["n_vars"],
        n_mark=spec["n_mark"],
    )
    model = model.to(device)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    x = torch.randn(batch_size, seq_len, spec["n_vars"], device=device)
    xm = torch.randn(batch_size, seq_len, spec["n_mark"], device=device)
    y = torch.randn(batch_size, pred_len, spec["n_vars"], device=device)

    # 1. Inference profiling
    model.eval()
    if use_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    with torch.no_grad():
        for _ in range(warmup):
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                _ = model(x, xm)
        if use_cuda:
            torch.cuda.synchronize(device)

        t0 = time.perf_counter()
        for _ in range(iters):
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                _ = model(x, xm)
        if use_cuda:
            torch.cuda.synchronize(device)
        inf_sec = (time.perf_counter() - t0) / iters

    inf_peak_mib = (
        round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1) if use_cuda else 0.0
    )

    # 2. Single training step profiling (forward + backward)
    model.train()
    if use_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    for _ in range(5):
        model.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
            out = model(x, xm)
            loss = torch.nn.functional.mse_loss(out, y)
        loss.backward()
    if use_cuda:
        torch.cuda.synchronize(device)

    t0 = time.perf_counter()
    train_iters = 25
    for _ in range(train_iters):
        model.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
            out = model(x, xm)
            loss = torch.nn.functional.mse_loss(out, y)
        loss.backward()
    if use_cuda:
        torch.cuda.synchronize(device)
    train_step_ms = round(((time.perf_counter() - t0) / train_iters) * 1000.0, 2)
    train_peak_mib = (
        round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1) if use_cuda else 0.0
    )

    inf_ms = round(inf_sec * 1000.0, 2)
    throughput = round(batch_size / inf_sec, 1)

    del model, x, xm, y
    gc.collect()
    if use_cuda:
        torch.cuda.empty_cache()

    return {
        "dataset": spec["pretty"],
        "horizon": pred_len,
        "model": model_name,
        "params": params,
        "infer_ms_per_batch": inf_ms,
        "infer_samples_per_sec": throughput,
        "train_step_ms": train_step_ms,
        "infer_peak_mib": inf_peak_mib,
        "train_peak_mib": train_peak_mib,
        "gpu": torch.cuda.get_device_name(0) if use_cuda else "CPU",
    }


def main() -> None:
    rows = []
    for ds in ("weather", "electricity"):
        for h in (96, 720):
            for model_name in ALL_MODELS:
                row = profile_model(model_name, ds, h)
                rows.append(row)
                print(
                    f"{row['dataset']:11s} H={h:<3d} {model_name:12s} | "
                    f"params={row['params']:>9,d} | inf={row['infer_ms_per_batch']:6.2f} ms | "
                    f"train_step={row['train_step_ms']:6.2f} ms | vram={row['train_peak_mib']:6.1f} MiB",
                    flush=True,
                )

    out_csv = ROOT / "results" / "efficiency_profile.csv"
    out_json = ROOT / "results" / "efficiency_profile.json"
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    out_json.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"Saved efficiency profile -> {out_csv}", flush=True)


if __name__ == "__main__":
    main()
