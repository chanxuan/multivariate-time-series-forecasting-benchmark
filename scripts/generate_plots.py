"""
Generate publication-grade benchmark visualizations for README.md and README_zh.md.

Produces 5 high-resolution PNG figures in assets/:
1. metrics_comparison.png        - Multi-horizon MSE & MAE curves (Weather & Electricity)
2. forecast_weather_H96.png      - Actual vs. Predicted physical-unit trajectories on Weather
3. forecast_electricity_H96.png  - Actual vs. Predicted physical-unit trajectories on Electricity
4. efficiency_vs_accuracy.png    - Pareto frontier: Inference Latency & VRAM vs. Average MSE
5. error_decomposition.png       - Horizon-segmented (Near/Mid/Far) & Spectral (Low/High freq) MSE
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
RESULTS = ROOT / "results"

MODELS = ["DLinear", "TCN", "Transformer", "PatchTST", "iTransformer"]
HORIZONS = [96, 192, 336, 720]

PALETTE = {
    "DLinear": "#4C72B0",       # Steel Blue
    "TCN": "#DD8452",           # Warm Orange
    "Transformer": "#8172B3",   # Muted Purple
    "PatchTST": "#55A868",      # Emerald Green
    "iTransformer": "#C44E52",  # Crimson Red
}

MARKERS = {
    "DLinear": "o",
    "TCN": "s",
    "Transformer": "^",
    "PatchTST": "D",
    "iTransformer": "P",
}


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.edgecolor": "#CCCCCC",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": "#E5E7EB",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#DDDDDD",
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 220,
        }
    )


def plot_metrics_comparison(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.8), sharex=True)
    panels = [
        (0, 0, "Weather", "test_mse", "Weather (21 vars) — Test MSE"),
        (0, 1, "Weather", "test_mae", "Weather (21 vars) — Test MAE"),
        (1, 0, "Electricity", "test_mse", "Electricity (321 vars) — Test MSE"),
        (1, 1, "Electricity", "test_mae", "Electricity (321 vars) — Test MAE"),
    ]
    x_pos = np.arange(len(HORIZONS))

    for r, c, ds, col, title in panels:
        ax = axes[r, c]
        sub_ds = df[df["dataset"] == ds]
        for m in MODELS:
            sub = sub_ds[sub_ds["model"] == m].set_index("horizon").reindex(HORIZONS)
            vals = sub[col].values
            if np.all(np.isnan(vals)):
                continue
            ax.plot(
                x_pos,
                vals,
                label=m,
                color=PALETTE[m],
                marker=MARKERS[m],
                linewidth=2.3,
                markersize=7,
            )
        ax.set_title(title, pad=8)
        ax.set_xticks(x_pos)
        ax.set_xticklabels([f"H={h}" for h in HORIZONS])
        ax.set_ylabel("MSE" if "mse" in col else "MAE")
        if r == 1:
            ax.set_xlabel("Forecast Horizon (steps)")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=len(MODELS),
        bbox_to_anchor=(0.5, 0.995),
        fontsize=10.5,
    )
    fig.suptitle(
        "Multi-Horizon Forecasting Performance Across Baseline Architectures (L = 96)",
        fontsize=14,
        fontweight="bold",
        y=1.035,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.945])
    out = ASSETS / "metrics_comparison.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def _load_predictions(dataset_key: str, horizon: int = 96):
    preds = {}
    for m in MODELS:
        p = RESULTS / "predictions" / f"{m}_{dataset_key}_H{horizon}.npz"
        if p.exists():
            preds[m] = np.load(p, allow_pickle=True)
    return preds


def plot_forecast_curves(
    dataset_key: str,
    title_prefix: str,
    channel_specs: list[tuple[str | int, str]],
    sample_slot: int,
    out_name: str,
    unit_step_label: str,
) -> None:
    preds = _load_predictions(dataset_key, horizon=96)
    if not preds:
        print(f"[WARN] No prediction files found for {dataset_key}, skipping {out_name}")
        return

    ref = next(iter(preds.values()))
    feature_names = [str(f) for f in ref["feature_names"].tolist()]
    x_hist = ref["x_hist_phys"][sample_slot]  # (96, N)
    y_true = ref["y_true_phys"][sample_slot]  # (96, N)
    L, H = x_hist.shape[0], y_true.shape[0]
    t_hist = np.arange(-L + 1, 1)
    t_fut = np.arange(1, H + 1)

    fig, axes = plt.subplots(len(channel_specs), 1, figsize=(13.5, 4.3 * len(channel_specs)), sharex=True)
    if len(channel_specs) == 1:
        axes = [axes]

    for ax, (ch_key, y_label) in zip(axes, channel_specs):
        if isinstance(ch_key, str):
            ch_idx = feature_names.index(ch_key) if ch_key in feature_names else 0
            ch_name = feature_names[ch_idx]
        else:
            ch_idx = ch_key
            ch_name = feature_names[ch_idx]

        # Plot history and ground truth
        ax.plot(t_hist, x_hist[:, ch_idx], color="#6B7280", linewidth=1.8, label="History (Lookback L=96)")
        ax.plot(
            np.concatenate([[0], t_fut]),
            np.concatenate([[x_hist[-1, ch_idx]], y_true[:, ch_idx]]),
            color="#111827",
            linewidth=2.4,
            label="Ground Truth",
            zorder=10,
        )

        # Plot each model
        for m in MODELS:
            if m not in preds:
                continue
            y_hat = preds[m]["y_pred_phys"][sample_slot, :, ch_idx]
            mae_ch = float(np.mean(np.abs(y_hat - y_true[:, ch_idx])))
            ax.plot(
                t_fut,
                y_hat,
                color=PALETTE[m],
                linewidth=1.85,
                alpha=0.9,
                linestyle="--" if m in ("DLinear", "TCN", "Transformer") else "-",
                label=f"{m} (MAE={mae_ch:.2f})",
                zorder=6 if m in ("PatchTST", "iTransformer") else 4,
            )

        ax.axvline(0, color="#374151", linestyle=":", linewidth=1.3)
        ax.axvspan(0, H, color="#F3F4F6", alpha=0.45, zorder=0)
        ax.set_title(f"{title_prefix} — Channel: {ch_name}", pad=6)
        ax.set_ylabel(y_label)
        ax.legend(loc="best", ncol=2, fontsize=8.6, framealpha=0.92)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[-1].set_xlabel(f"Relative Time Step ({unit_step_label}; 0 = Forecast Origin)")
    fig.suptitle(
        f"{title_prefix} Test-Set Forecast Comparison (L = 96 -> H = 96, Physical Units)",
        fontsize=13.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    out = ASSETS / out_name
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_efficiency_vs_accuracy(df_bench: pd.DataFrame, df_eff: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.6))

    for ax, ds in zip(axes, ("Weather", "Electricity")):
        avg_mse = (
            df_bench[df_bench["dataset"] == ds]
            .groupby("model")["test_mse"]
            .mean()
            .to_dict()
        )
        sub_eff = df_eff[(df_eff["dataset"] == ds) & (df_eff["horizon"] == 96)].set_index("model")

        xs, ys, ms_list = [], [], []
        for m in MODELS:
            if m not in avg_mse or m not in sub_eff.index:
                continue
            lat = float(sub_eff.loc[m, "infer_ms_per_batch"])
            mse = float(avg_mse[m])
            vram = float(sub_eff.loc[m, "train_peak_mib"])
            params = int(sub_eff.loc[m, "params"])
            xs.append(lat)
            ys.append(mse)
            ms_list.append(m)

            size = 120 + 0.35 * vram if ds == "Electricity" else 140 + 2.2 * vram
            ax.scatter(
                lat,
                mse,
                s=size,
                color=PALETTE[m],
                alpha=0.85,
                edgecolors="#111827",
                linewidth=1.2,
                zorder=5,
            )
            param_str = f"{params/1e6:.2f}M" if params >= 1e6 else f"{params/1e3:.0f}K"
            offset_x, offset_y = 10, 10
            if ds == "Weather":
                offsets = {
                    "DLinear": (10, 10),
                    "TCN": (10, 8),
                    "Transformer": (12, 6),
                    "iTransformer": (-145, -14),
                    "PatchTST": (14, 10),
                }
                offset_x, offset_y = offsets.get(m, (10, 10))
            else:
                offsets = {
                    "DLinear": (10, 10),
                    "TCN": (10, 10),
                    "Transformer": (10, 6),
                    "PatchTST": (-78, 22),
                    "iTransformer": (14, 8),
                }
                offset_x, offset_y = offsets.get(m, (10, 10))
            ax.annotate(
                f"{m}\n({param_str}, {lat:.1f}ms, {vram:.0f}MiB)",
                (lat, mse),
                xytext=(offset_x, offset_y),
                textcoords="offset points",
                fontsize=8.6,
                fontweight="bold",
                color="#1F2937",
            )

        # Compute & plot lower-left Pareto frontier
        pts = sorted(zip(xs, ys))
        pareto_x, pareto_y = [], []
        best_y = float("inf")
        for px, py in pts:
            if py < best_y:
                pareto_x.append(px)
                pareto_y.append(py)
                best_y = py
        if len(pareto_x) >= 2:
            ax.plot(pareto_x, pareto_y, linestyle="--", color="#9CA3AF", linewidth=1.4, zorder=2, label="Pareto Frontier")

        ax.set_xscale("log")
        ax.set_title(f"{ds} — Efficiency vs. 4-Horizon Avg MSE", pad=8)
        ax.set_xlabel("Inference Latency (ms / batch of 32, log scale)  ← Faster")
        ax.set_ylabel("4-Horizon Average Test MSE  ← More Accurate")
        ax.margins(x=0.25, y=0.20)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle(
        "Accuracy–Latency–Memory Trade-Off (RTX 4060 GPU, FP16 AMP; Bubble Size ∝ Peak Training VRAM)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out = ASSETS / "efficiency_vs_accuracy.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_error_decomposition(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.6))
    x = np.arange(len(MODELS))
    width = 0.25

    # Top row: Near / Mid / Far horizon MSE at H=96
    for col_idx, ds in enumerate(("Weather", "Electricity")):
        ax = axes[0, col_idx]
        sub = df[(df["dataset"] == ds) & (df["horizon"] == 96)].set_index("model").reindex(MODELS)
        ax.bar(x - width, sub["near_mse"], width, label="Near (Steps 1–32)", color="#60A5FA")
        ax.bar(x, sub["mid_mse"], width, label="Mid (Steps 33–64)", color="#2563EB")
        ax.bar(x + width, sub["far_mse"], width, label="Far (Steps 65–96)", color="#1E3A8A")
        ax.set_title(f"{ds} (H = 96) — Horizon-Segmented Error Growth")
        ax.set_xticks(x)
        ax.set_xticklabels(MODELS, rotation=12)
        ax.set_ylabel("Test MSE")
        ax.legend(fontsize=8.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Bottom row: Low-Freq vs High-Freq Spectral MSE at H=720
    for col_idx, ds in enumerate(("Weather", "Electricity")):
        ax = axes[1, col_idx]
        sub = df[(df["dataset"] == ds) & (df["horizon"] == 720)].set_index("model").reindex(MODELS)
        low = sub["lowfreq_mse"].values
        high = sub["highfreq_mse"].values
        ax.bar(x, low, width=0.52, label="Low-Freq Trend / Seasonal MSE", color="#F59E0B")
        ax.bar(x, high, width=0.52, bottom=low, label="High-Freq Fluctuation MSE", color="#64748B")
        for i, (lv, hv) in enumerate(zip(low, high)):
            total = lv + hv
            pct = 100.0 * lv / total if total > 0 else 0.0
            ax.text(i, total + 0.008, f"{total:.3f}\n({pct:.0f}% low)", ha="center", va="bottom", fontsize=8.4)
        ax.set_title(f"{ds} (H = 720) — Spectral Error Decomposition (rFFT)")
        ax.set_xticks(x)
        ax.set_xticklabels(MODELS, rotation=12)
        ax.set_ylabel("Test MSE (Parseval Sum)")
        ax.set_ylim(0, max(low + high) * 1.22)
        ax.legend(fontsize=8.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle(
        "Diagnostic Error Analysis: Temporal Horizon Degradation & Frequency Spectrum Breakdown",
        fontsize=13.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    out = ASSETS / "error_decomposition.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def main() -> None:
    setup_style()
    ASSETS.mkdir(parents=True, exist_ok=True)
    df_bench = pd.read_csv(RESULTS / "benchmark_summary.csv")
    df_eff = pd.read_csv(RESULTS / "efficiency_profile.csv")

    plot_metrics_comparison(df_bench)
    plot_forecast_curves(
        dataset_key="weather",
        title_prefix="Weather",
        channel_specs=[("T (degC)", "Temperature (°C)"), ("rh (%)", "Relative Humidity (%)")],
        sample_slot=2,
        out_name="forecast_weather_H96.png",
        unit_step_label="10-min intervals",
    )
    plot_forecast_curves(
        dataset_key="electricity",
        title_prefix="Electricity",
        channel_specs=[("OT", "Load (kW)"), ("181", "Load (kW)")],
        sample_slot=3,
        out_name="forecast_electricity_H96.png",
        unit_step_label="hourly intervals",
    )
    plot_efficiency_vs_accuracy(df_bench, df_eff)
    plot_error_decomposition(df_bench)


if __name__ == "__main__":
    main()
