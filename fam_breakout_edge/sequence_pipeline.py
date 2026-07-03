from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

TARGET_COL = "FAM_Breakout"
TIME_COL = "time"
LABEL_COL = "label"


def detect_base_features(
    df: pd.DataFrame,
    extra_exclude: Optional[List[str]] = None,
) -> List[str]:
    """Return usable feature column names, excluding time/target/label columns."""
    exclude = {TIME_COL, TARGET_COL, LABEL_COL}
    if extra_exclude:
        exclude.update(extra_exclude)
    return [c for c in df.columns if c not in exclude]


def coerce_numerics(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    """Coerce listed columns to numeric; non-parseable values become NaN."""
    out = df.copy()
    for col in cols:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def resample_to_interval(
    df: pd.DataFrame,
    time_col: str = TIME_COL,
    target_col: str = TARGET_COL,
    interval_sec: int = 1,
) -> pd.DataFrame:
    """
    Resample DataFrame to a fixed time interval.

    Feature columns are aggregated with mean.
    The target column (if present) is aggregated with max to preserve any breakout flag
    that falls within an interval.
    Remaining gaps are forward-filled then back-filled.
    """
    df = df.copy()
    df[time_col] = pd.to_datetime(df[time_col], errors="coerce")
    df = df.dropna(subset=[time_col])
    df = df.sort_values(time_col)
    df = df.set_index(time_col)

    rule = f"{interval_sec}s"
    has_target = target_col in df.columns

    if has_target:
        target_series = df[target_col]
        feature_df = df.drop(columns=[target_col])
    else:
        feature_df = df

    # Mean aggregate feature columns
    resampled = feature_df.resample(rule).mean()

    # Max aggregate target so any breakout in the interval is preserved
    if has_target:
        resampled_target = (
            target_series.resample(rule).max().fillna(0).clip(0, 1)
        )
        resampled[target_col] = resampled_target.reindex(resampled.index, fill_value=0)

    # Fill gaps introduced by resampling
    resampled = resampled.ffill().bfill()
    return resampled.reset_index()


def build_horizon_labels(
    df: pd.DataFrame,
    target_col: str = TARGET_COL,
    time_col: str = TIME_COL,
    horizon_sec: int = 30,
) -> pd.DataFrame:
    """
    For each row assign a binary label: 1 if FAM_Breakout occurs within the next
    *horizon_sec* seconds (strictly after the current timestamp), else 0.

    No future leakage: the label for row *i* only looks at rows i+1 onward.
    Assumes the DataFrame is sorted by time (call resample_to_interval first).
    """
    df = df.copy()
    df[time_col] = pd.to_datetime(df[time_col], errors="coerce")
    df = df.sort_values(time_col).reset_index(drop=True)

    target = pd.to_numeric(df[target_col], errors="coerce").fillna(0).astype(int).values
    # Explicitly cast to datetime64[us] to ensure consistent microsecond resolution.
    # pandas 2+ defaults to datetime64[us] rather than ns, so casting here makes the
    # timedelta arithmetic reliable regardless of the pandas version in use.
    times = df[time_col].values.astype("datetime64[us]")
    horizon = np.timedelta64(int(horizon_sec), "s")

    labels = np.zeros(len(df), dtype=np.int32)
    n = len(df)

    for i in range(n):
        t_end = times[i] + horizon
        j = i + 1
        while j < n and times[j] <= t_end:
            if target[j] == 1:
                labels[i] = 1
                break
            j += 1

    df[LABEL_COL] = labels
    return df


def build_sequences(
    df: pd.DataFrame,
    feature_cols: List[str],
    label_col: str = LABEL_COL,
    lookback_steps: int = 60,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build sliding-window sequence tensors for TCN input.

    The label for each sample is taken from the *last* row in its window, i.e.
    "at the current moment (end of the lookback window), does a breakout occur
    within the next horizon_sec seconds?"

    Returns:
        X: float32 array of shape (N, lookback_steps, n_features)
        y: int32 array of shape (N,)
    """
    features = df[feature_cols].values.astype(np.float32)
    labels = df[label_col].values.astype(np.int32)

    n = len(df)
    if n < lookback_steps:
        return (
            np.empty((0, lookback_steps, len(feature_cols)), dtype=np.float32),
            np.empty((0,), dtype=np.int32),
        )

    n_samples = n - lookback_steps + 1
    X = np.empty((n_samples, lookback_steps, len(feature_cols)), dtype=np.float32)
    y = np.empty((n_samples,), dtype=np.int32)

    for i in range(n_samples):
        X[i] = features[i : i + lookback_steps]
        y[i] = labels[i + lookback_steps - 1]  # label at end of window

    return X, y


class SequencePreprocessor:
    """
    Stores training-set feature statistics for consistent mean/std standardization
    at both training and inference time.

    Fit only on training sequences to prevent data leakage.
    """

    def __init__(self, feature_cols: List[str]) -> None:
        self.feature_cols: List[str] = list(feature_cols)
        self.mean_: Optional[np.ndarray] = None
        self.std_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray) -> "SequencePreprocessor":
        """
        Compute mean and std from training sequences.
        X shape: (N, T, F) — statistics are pooled over the N and T axes per feature F.
        """
        flat = X.reshape(-1, X.shape[-1])
        self.mean_ = flat.mean(axis=0).astype(np.float32)
        self.std_ = flat.std(axis=0).astype(np.float32)
        # Avoid division by zero for constant features
        self.std_ = np.where(self.std_ < 1e-8, 1.0, self.std_).astype(np.float32)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Standardize sequences using fitted statistics."""
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("SequencePreprocessor must be fitted before transform.")
        return ((X - self.mean_) / self.std_).astype(np.float32)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    def to_dict(self) -> Dict:
        return {
            "feature_cols": self.feature_cols,
            "mean": self.mean_.tolist() if self.mean_ is not None else None,
            "std": self.std_.tolist() if self.std_ is not None else None,
        }

    @classmethod
    def from_dict(cls, d: Dict) -> "SequencePreprocessor":
        obj = cls(d["feature_cols"])
        if d.get("mean") is not None:
            obj.mean_ = np.array(d["mean"], dtype=np.float32)
        if d.get("std") is not None:
            obj.std_ = np.array(d["std"], dtype=np.float32)
        return obj
