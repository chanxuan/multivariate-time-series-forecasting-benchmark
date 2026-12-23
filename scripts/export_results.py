"""
Aggregate per-run JSON metric files into a unified CSV summary table.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models import ALL_MODELS

DATASET_ORDER = {"Weather": 0, "Electricity": 1}
MODEL_ORDER = {m: i for i, m in enumerate(ALL_MODELS)}


def main() -> None:
    metrics_dir = ROOT / "results" / "metrics"
    rows = []
    for path in sorted(metrics_dir.glob("*.json")):
        rec = json.loads(path.read_text(encoding="utf-8"))
        tm = rec["test_metrics"]
        rows.append(
            {
                "dataset": rec["dataset"],
                "horizon": int(rec["pred_len"]),
                "model": rec["model"],
                "seed": int(rec["seed"]),
                "seq_len": int(rec["seq_len"]),
                "params": int(rec["params"]),
                "best_epoch": int(rec["best_epoch"]),
                "val_mse": round(float(rec["val_mse"]), 6),
                "test_mse": round(float(tm["mse"]), 6),
                "test_mae": round(float(tm["mae"]), 6),
                "near_mse": round(float(tm["near_mse"]), 6),
                "mid_mse": round(float(tm["mid_mse"]), 6),
                "far_mse": round(float(tm["far_mse"]), 6),
                "lowfreq_mse": round(float(tm["lowfreq_mse"]), 6),
                "highfreq_mse": round(float(tm["highfreq_mse"]), 6),
                "elapsed_sec": round(float(rec["elapsed_sec"]), 2),
                "peak_allocated_mib": round(float(rec["peak_allocated_mib"]), 1),
            }
        )

    rows.sort(
        key=lambda r: (
            DATASET_ORDER.get(r["dataset"], 99),
            r["horizon"],
            MODEL_ORDER.get(r["model"], 99),
        )
    )

    out_csv = ROOT / "results" / "benchmark_summary.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Exported {len(rows)} benchmark records -> {out_csv}")
    for ds in ("Weather", "Electricity"):
        print(f"\n=== {ds} (4-Horizon Mean) ===")
        for m in ALL_MODELS:
            sub = [r for r in rows if r["dataset"] == ds and r["model"] == m]
            if not sub:
                continue
            avg_mse = sum(r["test_mse"] for r in sub) / len(sub)
            avg_mae = sum(r["test_mae"] for r in sub) / len(sub)
            print(f"  {m:12s} ({len(sub)}/4 horizons): Avg MSE={avg_mse:.4f}, Avg MAE={avg_mae:.4f}")


if __name__ == "__main__":
    main()
