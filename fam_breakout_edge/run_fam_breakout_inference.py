from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import pandas as pd

from pipeline_common import FeatureConfig, OnlineFeatureBuilder, TIME_COL, ensure_feature_order


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run online FAM breakout inference from process CSV")
    parser.add_argument(
        "--config",
        default="",
        help="Optional JSON config path; values can override CLI args",
    )
    parser.add_argument(
        "--model",
        default="./artifacts/fam_breakout_model.joblib",
        help="Path to trained model bundle",
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Input process CSV path (appended over time)",
    )
    parser.add_argument(
        "--output",
        default="./artifacts/fam_breakout_online_predictions.csv",
        help="Output predictions CSV path",
    )
    parser.add_argument("--poll-sec", type=int, default=2, help="Polling interval in seconds")
    parser.add_argument(
        "--reset-output",
        action="store_true",
        help="Delete existing output file before start",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run only one pass for currently available new rows",
    )
    return parser.parse_args()


def apply_config_overrides(args: argparse.Namespace) -> argparse.Namespace:
    if not args.config:
        return args

    config_path = Path(args.config).resolve()
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    for key in ["model", "input", "output", "poll_sec", "reset_output", "once"]:
        if key in cfg and cfg[key] not in [None, ""]:
            setattr(args, key, cfg[key])

    return args


def main() -> None:
    args = parse_args()
    args = apply_config_overrides(args)

    model_bundle = joblib.load(Path(args.model).resolve())
    model = model_bundle["model"]
    feature_names = model_bundle["feature_names"]
    medians = model_bundle["train_medians"]
    threshold = float(model_bundle.get("threshold", 0.5))

    config_dict = model_bundle["feature_config"]
    feature_config = FeatureConfig(
        base_features=config_dict["base_features"],
        rolling_window=int(config_dict["rolling_window"]),
    )
    builder = OnlineFeatureBuilder(feature_config)

    input_path = Path(args.input).resolve()
    output_path = Path(args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if args.reset_output and output_path.exists():
        output_path.unlink()

    processed_rows = 0
    print(f"Monitoring input: {input_path}")
    print(f"Writing output: {output_path}")
    print(f"Decision threshold: {threshold:.4f}")

    while True:
        try:
            if not input_path.exists():
                time.sleep(args.poll_sec)
                continue

            df = pd.read_csv(input_path)
            if processed_rows >= len(df):
                time.sleep(args.poll_sec)
                continue

            new_rows = df.iloc[processed_rows:].copy()
            write_mode = "a" if output_path.exists() else "w"
            write_header = not output_path.exists()

            outputs = []
            for _, row in new_rows.iterrows():
                row_dict = row.to_dict()
                feat_row = builder.transform_one(row_dict)
                feat_df = pd.DataFrame([feat_row])
                feat_df = ensure_feature_order(feat_df, feature_names)
                feat_df = feat_df.fillna(medians).fillna(0.0)

                risk_score = float(model.predict_proba(feat_df)[0, 1])
                alarm = int(risk_score >= threshold)

                outputs.append(
                    {
                        TIME_COL: row_dict.get(TIME_COL, ""),
                        "risk_score": round(risk_score, 6),
                        "alarm": alarm,
                    }
                )

            out_df = pd.DataFrame(outputs)
            out_df.to_csv(output_path, mode=write_mode, header=write_header, index=False)

            for rec in outputs[-5:]:
                print(
                    f"time={rec[TIME_COL]} risk_score={rec['risk_score']:.4f} alarm={rec['alarm']}"
                )

            processed_rows = len(df)
            if args.once:
                print("Run-once mode complete.")
                break
            time.sleep(args.poll_sec)

        except KeyboardInterrupt:
            print("Stopped by user.")
            break
        except Exception as exc:
            print(f"Inference loop warning: {exc}")
            time.sleep(args.poll_sec)


if __name__ == "__main__":
    main()
