from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, Iterable, List, Sequence

import numpy as np
import pandas as pd


TARGET_COL = "FAM_Breakout"
TIME_COL = "time"


@dataclass
class FeatureConfig:
    base_features: List[str]
    rolling_window: int = 6


def detect_base_features(df: pd.DataFrame) -> List[str]:
    return [c for c in df.columns if c not in {TIME_COL, TARGET_COL}]


def _to_numeric_df(df: pd.DataFrame, cols: Sequence[str]) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for col in cols:
        out[col] = pd.to_numeric(df[col], errors="coerce")
    return out


def build_features_offline(df: pd.DataFrame, config: FeatureConfig) -> pd.DataFrame:
    base = _to_numeric_df(df, config.base_features)
    feat = pd.DataFrame(index=df.index)

    for col in config.base_features:
        series = base[col]
        roll = series.rolling(window=config.rolling_window, min_periods=1)

        feat[f"{col}__cur"] = series
        feat[f"{col}__mean"] = roll.mean()
        feat[f"{col}__std"] = roll.std(ddof=0).fillna(0.0)
        feat[f"{col}__min"] = roll.min()
        feat[f"{col}__max"] = roll.max()
        feat[f"{col}__delta"] = series.diff().fillna(0.0)

    return feat


class OnlineFeatureBuilder:
    def __init__(self, config: FeatureConfig):
        self.config = config
        self.buffer: Dict[str, Deque[float]] = {
            col: deque(maxlen=config.rolling_window) for col in config.base_features
        }
        self.prev_values: Dict[str, float] = {col: np.nan for col in config.base_features}

    def transform_one(self, row: Dict[str, object]) -> Dict[str, float]:
        features: Dict[str, float] = {}

        for col in self.config.base_features:
            raw_val = row.get(col, np.nan)
            val = pd.to_numeric(pd.Series([raw_val]), errors="coerce").iloc[0]
            val = float(val) if pd.notna(val) else np.nan

            self.buffer[col].append(val)
            arr = np.array(self.buffer[col], dtype=float)
            valid = arr[~np.isnan(arr)]

            cur = val
            mean = float(np.mean(valid)) if len(valid) else np.nan
            std = float(np.std(valid)) if len(valid) else 0.0
            min_val = float(np.min(valid)) if len(valid) else np.nan
            max_val = float(np.max(valid)) if len(valid) else np.nan

            prev = self.prev_values[col]
            delta = float(cur - prev) if pd.notna(cur) and pd.notna(prev) else 0.0

            features[f"{col}__cur"] = cur
            features[f"{col}__mean"] = mean
            features[f"{col}__std"] = std
            features[f"{col}__min"] = min_val
            features[f"{col}__max"] = max_val
            features[f"{col}__delta"] = delta

            self.prev_values[col] = cur

        return features


def ensure_feature_order(feature_df: pd.DataFrame, ordered_feature_names: Iterable[str]) -> pd.DataFrame:
    ordered = list(ordered_feature_names)
    out = feature_df.copy()
    for col in ordered:
        if col not in out.columns:
            out[col] = np.nan
    return out[ordered]
