"""
Standard Multivariate Time Series Dataset Loader.

Strictly follows the Time-Series-Library (TSLib) chronological split and
leak-free preprocessing protocol:
- Weather (weather.csv): 21 meteorological channels, 10-min intervals, 70/10/20 split
- Electricity (electricity.csv): 321 client load channels, hourly intervals, 70/10/20 split

StandardScaler is fitted EXCLUSIVELY on the training split to prevent look-ahead
data leakage. Returns the fitted scaler and channel names so predictions can be
inverse-transformed back to original physical units for visualization.
"""

from __future__ import annotations

import os
import urllib.request
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

HF_MIRROR_BASE = (
    "https://huggingface.co/datasets/pkr7098/time-series-forecasting-datasets/resolve/main"
)

DATASET_FILES = {
    "weather": "weather.csv",
    "electricity": "electricity.csv",
}


def extract_time_features(dates: pd.DatetimeIndex) -> np.ndarray:
    """Extract 4-dimensional cyclical calendar features normalized to [-0.5, 0.5]."""
    hour = dates.hour.values / 23.0 - 0.5
    dow = dates.dayofweek.values / 6.0 - 0.5
    dom = (dates.day.values - 1.0) / 30.0 - 0.5
    doy = (dates.dayofyear.values - 1.0) / 365.0 - 0.5
    return np.stack([hour, dow, dom, doy], axis=1).astype(np.float32)


def ensure_dataset_file(dataset_name: str, data_root: str, auto_download: bool = False) -> str:
    """Verify dataset file exists locally, or download from public mirror if enabled."""
    key = dataset_name.lower()
    if key not in DATASET_FILES:
        raise ValueError(f"Unsupported dataset '{dataset_name}'. Choose from: {list(DATASET_FILES)}")

    filename = DATASET_FILES[key]
    filepath = os.path.join(data_root, filename)
    if os.path.exists(filepath) and os.path.getsize(filepath) > 1024:
        return filepath

    if not auto_download:
        raise FileNotFoundError(
            f"Dataset file not found: {filepath}\n"
            f"Place {filename} in '{data_root}' or pass --auto_download to fetch it automatically."
        )

    os.makedirs(data_root, exist_ok=True)
    url = f"{HF_MIRROR_BASE}/{filename}"
    print(f"Downloading {filename} -> {filepath} ...", flush=True)
    urllib.request.urlretrieve(url, filepath)
    size_mb = os.path.getsize(filepath) / (1024 * 1024)
    print(f"Downloaded {filename} ({size_mb:.2f} MB).", flush=True)
    return filepath


class SlidingWindowDataset(Dataset):
    """Contiguous sliding-window dataset returning (x_hist, y_future, x_time_marks)."""

    def __init__(
        self,
        data: np.ndarray,
        seq_len: int,
        pred_len: int,
        time_mark: Optional[np.ndarray] = None,
    ) -> None:
        self.data = np.ascontiguousarray(data, dtype=np.float32)
        self.time_mark = (
            np.ascontiguousarray(time_mark, dtype=np.float32) if time_mark is not None else None
        )
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.n_samples = len(self.data) - seq_len - pred_len + 1

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int):
        s_end = idx + self.seq_len
        y_end = s_end + self.pred_len
        x = torch.from_numpy(self.data[idx:s_end])
        y = torch.from_numpy(self.data[s_end:y_end])
        xm = (
            torch.from_numpy(self.time_mark[idx:s_end])
            if self.time_mark is not None
            else torch.empty(0, dtype=torch.float32)
        )
        return x, y, xm


class FastWindowLoader:
    """
    Vectorized sliding-window batch loader.

    Produces mathematically identical (x_hist, y_future, x_time_marks) batches
    to a PyTorch DataLoader over SlidingWindowDataset while eliminating
    per-sample Python collate overhead via vectorized tensor indexing.
    """

    def __init__(
        self,
        data: np.ndarray,
        seq_len: int,
        pred_len: int,
        batch_size: int,
        shuffle: bool = False,
        drop_last: bool = False,
        time_mark: Optional[np.ndarray] = None,
    ) -> None:
        self.data = torch.from_numpy(np.ascontiguousarray(data, dtype=np.float32))
        self.time_mark = (
            torch.from_numpy(np.ascontiguousarray(time_mark, dtype=np.float32))
            if time_mark is not None
            else None
        )
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.n_samples = len(data) - seq_len - pred_len + 1
        self._x_offsets = torch.arange(seq_len, dtype=torch.long)
        self._y_offsets = torch.arange(seq_len, seq_len + pred_len, dtype=torch.long)
        self._empty_mark = torch.empty(0, dtype=torch.float32)

    def __len__(self) -> int:
        if self.drop_last:
            return self.n_samples // self.batch_size
        return (self.n_samples + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        if self.shuffle:
            order = torch.randperm(self.n_samples)
        else:
            order = torch.arange(self.n_samples, dtype=torch.long)

        limit = (
            (self.n_samples // self.batch_size) * self.batch_size
            if self.drop_last
            else self.n_samples
        )
        for start in range(0, limit, self.batch_size):
            idx = order[start : start + self.batch_size]
            x = self.data[idx.unsqueeze(1) + self._x_offsets]
            y = self.data[idx.unsqueeze(1) + self._y_offsets]
            if self.time_mark is not None:
                xm = self.time_mark[idx.unsqueeze(1) + self._x_offsets]
            else:
                xm = self._empty_mark
            yield x, y, xm


@dataclass
class TimeSeriesDataBundle:
    name: str
    seq_len: int
    pred_len: int
    n_vars: int
    n_mark: int
    feature_names: List[str]
    scaler: StandardScaler
    train_loader: FastWindowLoader
    val_loader: FastWindowLoader
    test_loader: FastWindowLoader
    n_train: int
    n_val: int
    n_test: int

    def inverse_transform(self, arr: np.ndarray) -> np.ndarray:
        """Inverse-transform a standardized (..., N) array back to physical scale."""
        orig_shape = arr.shape
        flat = arr.reshape(-1, orig_shape[-1])
        inv = self.scaler.inverse_transform(flat)
        return inv.reshape(orig_shape).astype(np.float32)


def load_dataset(
    dataset_name: str,
    data_root: str = "./datasets",
    seq_len: int = 96,
    pred_len: int = 96,
    batch_size: int = 32,
    num_workers: int = 0,
    auto_download: bool = False,
) -> TimeSeriesDataBundle:
    """Load Weather or Electricity dataset with strict 70/10/20 chronological split."""
    del num_workers
    key = dataset_name.lower()
    filepath = ensure_dataset_file(key, data_root=data_root, auto_download=auto_download)

    df_raw = pd.read_csv(filepath)
    dates = pd.to_datetime(df_raw["date"])
    marks_all = extract_time_features(pd.DatetimeIndex(dates))
    feature_names = list(df_raw.columns[1:])
    values_all = df_raw.iloc[:, 1:].values.astype(np.float32)

    n_total = len(values_all)
    num_train = int(n_total * 0.7)
    num_test = int(n_total * 0.2)
    num_val = n_total - num_train - num_test

    # Fit StandardScaler strictly on training segment to avoid leakage
    scaler = StandardScaler()
    scaler.fit(values_all[:num_train])
    scaled = scaler.transform(values_all).astype(np.float32)

    # Boundary indices (including seq_len lookback context for val/test first windows)
    b1_tr, b2_tr = 0, num_train
    b1_va, b2_va = num_train - seq_len, num_train + num_val
    b1_te, b2_te = n_total - num_test - seq_len, n_total

    train_loader = FastWindowLoader(
        scaled[b1_tr:b2_tr],
        seq_len,
        pred_len,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        time_mark=marks_all[b1_tr:b2_tr],
    )
    val_loader = FastWindowLoader(
        scaled[b1_va:b2_va],
        seq_len,
        pred_len,
        batch_size=batch_size * 2,
        shuffle=False,
        drop_last=False,
        time_mark=marks_all[b1_va:b2_va],
    )
    test_loader = FastWindowLoader(
        scaled[b1_te:b2_te],
        seq_len,
        pred_len,
        batch_size=batch_size * 2,
        shuffle=False,
        drop_last=False,
        time_mark=marks_all[b1_te:b2_te],
    )

    pretty_name = "Weather" if key == "weather" else "Electricity"
    return TimeSeriesDataBundle(
        name=pretty_name,
        seq_len=seq_len,
        pred_len=pred_len,
        n_vars=values_all.shape[1],
        n_mark=marks_all.shape[1],
        feature_names=feature_names,
        scaler=scaler,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        n_train=train_loader.n_samples,
        n_val=val_loader.n_samples,
        n_test=test_loader.n_samples,
    )
