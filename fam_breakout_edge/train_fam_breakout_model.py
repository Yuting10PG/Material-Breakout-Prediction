from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, fbeta_score, precision_recall_curve, roc_auc_score

from pipeline_common import (
    FeatureConfig,
    TARGET_COL,
    TIME_COL,
    build_features_offline,
    detect_base_features,
    ensure_feature_order,
)


def pick_threshold_for_recall(y_true: np.ndarray, y_prob: np.ndarray, beta: float = 2.0) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    if len(thresholds) == 0:
        return 0.5

    f_scores = []
    for p, r in zip(precision[:-1], recall[:-1]):
        if p == 0 and r == 0:
            f_scores.append(0.0)
        else:
            f_scores.append((1 + beta**2) * p * r / (beta**2 * p + r))

    best_idx = int(np.argmax(f_scores))
    return float(thresholds[best_idx])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train lightweight FAM breakout predictor")
    parser.add_argument(
        "--input",
        default="../20260106_merged_labeled_data.csv",
        help="Path to labeled CSV",
    )
    parser.add_argument(
        "--out-dir",
        default="./artifacts",
        help="Output directory for model artifacts",
    )
    parser.add_argument("--rolling-window", type=int, default=6, help="Rolling window size")
    parser.add_argument(
        "--time-test-ratio",
        type=float,
        default=0.2,
        help="Last ratio of samples used as time-based test",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    input_path = Path(args.input).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path)
    if TARGET_COL not in df.columns:
        raise ValueError(f"Missing target column: {TARGET_COL}")

    if TIME_COL in df.columns:
        df[TIME_COL] = pd.to_datetime(df[TIME_COL], errors="coerce")
        df = df.sort_values(TIME_COL).reset_index(drop=True)

    base_features = detect_base_features(df)
    feature_config = FeatureConfig(base_features=base_features, rolling_window=args.rolling_window)

    feature_df = build_features_offline(df, feature_config)
    y = pd.to_numeric(df[TARGET_COL], errors="coerce").fillna(0).astype(int)

    split_idx = int(len(df) * (1 - args.time_test_ratio))
    split_idx = max(1, min(split_idx, len(df) - 1))

    X_train = feature_df.iloc[:split_idx].copy()
    y_train = y.iloc[:split_idx].copy()
    X_test = feature_df.iloc[split_idx:].copy()
    y_test = y.iloc[split_idx:].copy()

    medians = X_train.median(numeric_only=True).to_dict()
    X_train = X_train.fillna(medians)
    X_test = X_test.fillna(medians)

    feature_names = list(X_train.columns)
    X_train = ensure_feature_order(X_train, feature_names)
    X_test = ensure_feature_order(X_test, feature_names)

    model = RandomForestClassifier(
        n_estimators=120,
        max_depth=8,
        min_samples_leaf=5,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    y_prob = model.predict_proba(X_test)[:, 1]
    threshold = pick_threshold_for_recall(y_test.to_numpy(), y_prob, beta=2.0)
    y_pred = (y_prob >= threshold).astype(int)

    auc = roc_auc_score(y_test, y_prob) if len(np.unique(y_test)) > 1 else float("nan")
    report = classification_report(y_test, y_pred, digits=4)

    print("=== FAM Breakout Model Validation (Time-based Split) ===")
    print(f"Train size: {len(X_train)} | Test size: {len(X_test)}")
    print(f"Positive rate train: {y_train.mean():.4f} | test: {y_test.mean():.4f}")
    print(f"AUC: {auc:.4f}")
    print(f"Threshold (F2-optimal): {threshold:.4f}")
    print("Classification Report:")
    print(report)

    model_bundle = {
        "model": model,
        "feature_names": feature_names,
        "feature_config": {
            "base_features": base_features,
            "rolling_window": args.rolling_window,
        },
        "train_medians": medians,
        "threshold": threshold,
        "metrics": {
            "auc": auc,
            "f2_test": fbeta_score(y_test, y_pred, beta=2.0),
            "positive_rate_train": float(y_train.mean()),
            "positive_rate_test": float(y_test.mean()),
        },
    }

    bundle_path = out_dir / "fam_breakout_model.joblib"
    joblib.dump(model_bundle, bundle_path)

    importance_df = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": model.feature_importances_,
        }
    ).sort_values("importance", ascending=False)
    importance_df.to_csv(out_dir / "feature_importance.csv", index=False)

    print(f"Saved model bundle: {bundle_path}")
    print(f"Saved importance: {out_dir / 'feature_importance.csv'}")


if __name__ == "__main__":
    main()
