from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch

from sequence_pipeline import (
    TIME_COL,
    SequencePreprocessor,
    coerce_numerics,
    resample_to_interval,
)
from tcn_model import TCNClassifier

try:
    from influxdb_client import InfluxDBClient

    HAS_INFLUXDB = True
except ImportError:
    HAS_INFLUXDB = False


# ---------------------------------------------------------------------------
# Config / model loading
# ---------------------------------------------------------------------------


def load_config(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_bundle(bundle_path: str):
    """Load TCN model bundle saved by train_fam_breakout_tcn.py."""
    bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)

    mcfg = bundle["model_config"]
    model = TCNClassifier(
        n_features=mcfg["n_features"],
        channels=tuple(mcfg["channels"]),
        kernel_size=mcfg["kernel_size"],
        dropout=mcfg.get("dropout", 0.2),
    )
    model.load_state_dict(bundle["model_state"])
    model.eval()

    preprocessor = SequencePreprocessor.from_dict(bundle["preprocessor"])
    pipeline_config = bundle["pipeline_config"]
    feature_cols: List[str] = bundle["feature_cols"]
    threshold: float = float(bundle["threshold"])

    return model, preprocessor, pipeline_config, feature_cols, threshold


# ---------------------------------------------------------------------------
# InfluxDB query
# ---------------------------------------------------------------------------


def query_influxdb(
    client: "InfluxDBClient",
    org: str,
    bucket: str,
    measurement: str,
    fields: List[str],
    lookback_sec: int,
    tag_filters: Optional[Dict[str, str]] = None,
) -> pd.DataFrame:
    """
    Query the most recent *lookback_sec* seconds from InfluxDB.

    Returns a DataFrame with column `time` and one column per requested field.
    Returns an empty DataFrame if the query yields no data.
    """
    field_filter = " or ".join([f'r["_field"] == "{f}"' for f in fields])

    tag_clause = ""
    if tag_filters:
        parts = [f'r["{k}"] == "{v}"' for k, v in tag_filters.items()]
        tag_clause = "\n  |> filter(fn: (r) => " + " and ".join(parts) + ")"

    query = (
        f'from(bucket: "{bucket}")\n'
        f"  |> range(start: -{lookback_sec}s)\n"
        f'  |> filter(fn: (r) => r["_measurement"] == "{measurement}")\n'
        f"  |> filter(fn: (r) => {field_filter})"
        f"{tag_clause}\n"
        f'  |> pivot(rowKey:["_time"], columnKey: ["_field"], valueColumn: "_value")\n'
    )

    query_api = client.query_api()
    result = query_api.query_data_frame(query=query, org=org)

    if isinstance(result, list):
        if not result:
            return pd.DataFrame()
        result = pd.concat(result, ignore_index=True)

    if result.empty or "_time" not in result.columns:
        return pd.DataFrame()

    result = result.rename(columns={"_time": TIME_COL})
    # InfluxDB returns timezone-aware timestamps; strip tz for consistency with training
    result[TIME_COL] = pd.to_datetime(result[TIME_COL], utc=True).dt.tz_convert(None)

    keep = [TIME_COL] + [f for f in fields if f in result.columns]
    return result[keep].copy()


# ---------------------------------------------------------------------------
# Preprocessing for a single inference pass
# ---------------------------------------------------------------------------


def preprocess_window(
    df: pd.DataFrame,
    feature_cols: List[str],
    preprocessor: SequencePreprocessor,
    resample_sec: int,
    lookback_steps: int,
) -> Optional[np.ndarray]:
    """
    Convert a raw InfluxDB DataFrame into a normalised sequence tensor ready
    for TCN inference.

    Returns an ndarray of shape (1, lookback_steps, n_features), or None if
    insufficient data is available.
    """
    if df.empty:
        return None

    # Ensure every expected feature column is present (fill with NaN if absent)
    for col in feature_cols:
        if col not in df.columns:
            df = df.copy()
            df[col] = np.nan

    df = coerce_numerics(df, feature_cols)
    df = resample_to_interval(df, interval_sec=resample_sec)

    if len(df) < lookback_steps:
        return None

    window = df[feature_cols].tail(lookback_steps).values.astype(np.float32)
    seq = window[np.newaxis, :, :]  # (1, T, F)
    return preprocessor.transform(seq)


# ---------------------------------------------------------------------------
# Output helper
# ---------------------------------------------------------------------------


def append_result(output_path: Path, record: Dict) -> None:
    write_header = not output_path.exists()
    pd.DataFrame([record]).to_csv(output_path, mode="a", header=write_header, index=False)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Online FAM breakout inference using InfluxDB as real-time data source"
    )
    p.add_argument(
        "--config",
        default="./config_inference_influxdb.json",
        help="Path to JSON config file",
    )
    p.add_argument(
        "--once",
        action="store_true",
        help="Run a single inference pass then exit (useful for testing)",
    )
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    args = parse_args()

    if not HAS_INFLUXDB:
        raise ImportError(
            "influxdb-client is not installed. "
            "Run: pip install influxdb-client"
        )

    cfg = load_config(args.config)

    bundle_path = cfg.get("model", "./artifacts/fam_breakout_tcn.pt")
    print(f"Loading TCN model from {bundle_path} …")
    model, preprocessor, pipeline_config, feature_cols, bundle_threshold = load_bundle(
        bundle_path
    )

    lookback_sec: int = pipeline_config["lookback_sec"]
    resample_sec: int = pipeline_config["resample_sec"]
    lookback_steps: int = pipeline_config["lookback_steps"]
    horizon_sec: int = pipeline_config["horizon_sec"]

    # Config can override the bundle's threshold
    threshold = float(cfg["threshold"]) if cfg.get("threshold") else bundle_threshold
    poll_sec = int(cfg.get("poll_sec", 2))

    output_path = Path(
        cfg.get("output", "./artifacts/fam_breakout_influxdb_predictions.csv")
    ).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # InfluxDB connection params
    influx_cfg: Dict = cfg["influxdb"]
    url: str = influx_cfg["url"]
    token: str = influx_cfg["token"]
    org: str = influx_cfg["org"]
    bucket: str = influx_cfg["bucket"]
    measurement: str = influx_cfg.get("measurement", "process_live")
    tag_filters: Optional[Dict[str, str]] = influx_cfg.get("tag_filters") or None

    # Fields to query from InfluxDB (defaults to model's feature list)
    query_fields: List[str] = cfg.get("query_fields") or feature_cols

    print(f"Connecting to InfluxDB: {url}")
    client = InfluxDBClient(url=url, token=token, org=org)

    print(f"Writing predictions to  : {output_path}")
    print(f"Decision threshold      : {threshold:.4f}")
    print(
        f"Lookback: {lookback_sec}s | Resample: {resample_sec}s | Horizon: {horizon_sec}s"
    )
    print("Starting inference loop (Ctrl+C to stop) …")

    while True:
        try:
            raw_df = query_influxdb(
                client,
                org,
                bucket,
                measurement,
                query_fields,
                lookback_sec,
                tag_filters,
            )

            ts_now = datetime.now(timezone.utc).isoformat()

            if raw_df.empty:
                print(
                    f"[{datetime.now().strftime('%H:%M:%S')}] "
                    "No data returned from InfluxDB — waiting …"
                )
                if args.once:
                    break
                time.sleep(poll_sec)
                continue

            seq = preprocess_window(
                raw_df, feature_cols, preprocessor, resample_sec, lookback_steps
            )

            if seq is None:
                print(
                    f"[{datetime.now().strftime('%H:%M:%S')}] "
                    f"Insufficient data after resampling "
                    f"({len(raw_df)} raw rows, need {lookback_steps} steps) — waiting …"
                )
                if args.once:
                    break
                time.sleep(poll_sec)
                continue

            x_tensor = torch.tensor(seq)  # (1, T, F)
            with torch.no_grad():
                risk_score = float(model.predict_proba(x_tensor)[0].item())
            alarm = int(risk_score >= threshold)

            record = {
                TIME_COL: ts_now,
                "risk_score": round(risk_score, 6),
                "alarm": alarm,
            }
            append_result(output_path, record)
            print(
                f"time={ts_now}  risk_score={risk_score:.4f}  alarm={alarm}"
            )

            if args.once:
                break
            time.sleep(poll_sec)

        except KeyboardInterrupt:
            print("Stopped by user.")
            break
        except Exception as exc:
            print(f"Inference loop warning: {exc}")
            if args.once:
                break
            time.sleep(poll_sec)

    client.close()


if __name__ == "__main__":
    main()
