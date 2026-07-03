from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    fbeta_score,
    precision_recall_curve,
    roc_auc_score,
)

from sequence_pipeline import (
    LABEL_COL,
    TARGET_COL,
    TIME_COL,
    SequencePreprocessor,
    build_horizon_labels,
    build_sequences,
    coerce_numerics,
    detect_base_features,
    resample_to_interval,
)
from tcn_model import TCNClassifier


# ---------------------------------------------------------------------------
# Threshold selection
# ---------------------------------------------------------------------------

def pick_f2_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Return the probability threshold that maximises F2 score (recall-weighted)."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    if len(thresholds) == 0:
        return 0.5

    beta = 2.0
    best_f2 = -1.0
    best_thr = 0.5

    for p, r, t in zip(precision[:-1], recall[:-1], thresholds):
        denom = beta ** 2 * p + r
        if denom == 0:
            continue
        f2 = (1 + beta ** 2) * p * r / denom
        if f2 > best_f2:
            best_f2 = f2
            best_thr = float(t)

    return best_thr


# ---------------------------------------------------------------------------
# Training / evaluation helpers
# ---------------------------------------------------------------------------

def train_epoch(
    model: TCNClassifier,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    X: torch.Tensor,
    y: torch.Tensor,
    batch_size: int,
    device: torch.device,
) -> float:
    model.train()
    indices = torch.randperm(len(X))
    total_loss = 0.0
    n_batches = 0

    for start in range(0, len(X), batch_size):
        idx = indices[start : start + batch_size]
        xb = X[idx].to(device)
        yb = y[idx].to(device).float()

        optimizer.zero_grad()
        loss = criterion(model(xb), yb)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(n_batches, 1)


@torch.no_grad()
def predict_proba_batched(
    model: TCNClassifier,
    X: torch.Tensor,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    probs: list[np.ndarray] = []
    for start in range(0, len(X), batch_size):
        xb = X[start : start + batch_size].to(device)
        probs.append(model.predict_proba(xb).cpu().numpy())
    return np.concatenate(probs, axis=0)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train TCN-based FAM breakout predictor")
    p.add_argument(
        "--input",
        default="../20260106_merged_labeled_data.csv",
        help="Path to labeled CSV (must contain 'time' and 'FAM_Breakout' columns)",
    )
    p.add_argument("--out-dir", default="./artifacts", help="Directory for saved artifacts")
    p.add_argument(
        "--lookback-sec",
        type=int,
        default=60,
        help="Lookback window length in seconds (default 60)",
    )
    p.add_argument(
        "--horizon-sec",
        type=int,
        default=30,
        help="Prediction horizon in seconds — label=1 if breakout within next N seconds (default 30)",
    )
    p.add_argument(
        "--resample-sec",
        type=int,
        default=1,
        help="Resample interval in seconds (default 1)",
    )
    p.add_argument(
        "--channels",
        default="32,64",
        help="TCN hidden channel sizes per block, comma-separated (default '32,64')",
    )
    p.add_argument("--kernel-size", type=int, default=3, help="Conv1d kernel size (default 3)")
    p.add_argument("--dropout", type=float, default=0.2, help="Dropout rate (default 0.2)")
    p.add_argument("--epochs", type=int, default=30, help="Training epochs (default 30)")
    p.add_argument("--batch-size", type=int, default=128, help="Mini-batch size (default 128)")
    p.add_argument("--lr", type=float, default=1e-3, help="Adam learning rate (default 1e-3)")
    p.add_argument(
        "--time-test-ratio",
        type=float,
        default=0.2,
        help="Fraction of (time-ordered) samples held out for testing (default 0.2)",
    )
    p.add_argument(
        "--device",
        default="cpu",
        help="Compute device: 'cpu' or 'cuda' (default 'cpu')",
    )
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    input_path = Path(args.input).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Load and sort data
    # ------------------------------------------------------------------
    print(f"Loading data from {input_path} …")
    df = pd.read_csv(input_path)

    if TARGET_COL not in df.columns:
        raise ValueError(f"Missing target column '{TARGET_COL}' in input CSV.")
    if TIME_COL not in df.columns:
        raise ValueError(f"Missing time column '{TIME_COL}' in input CSV.")

    df[TIME_COL] = pd.to_datetime(df[TIME_COL], errors="coerce")
    df = df.sort_values(TIME_COL).reset_index(drop=True)

    # ------------------------------------------------------------------
    # 2. Feature detection and numeric coercion
    # ------------------------------------------------------------------
    base_features = detect_base_features(df)
    print(f"Detected {len(base_features)} base feature columns: {base_features}")

    df = coerce_numerics(df, base_features)

    # ------------------------------------------------------------------
    # 3. Resample to fixed interval and build future-horizon labels
    # ------------------------------------------------------------------
    df = resample_to_interval(df, interval_sec=args.resample_sec)
    df = build_horizon_labels(df, horizon_sec=args.horizon_sec)

    pos_rate = df[LABEL_COL].mean()
    print(
        f"After resampling: {len(df)} rows | "
        f"horizon label positive rate: {pos_rate:.4f} "
        f"({df[LABEL_COL].sum()} positives)"
    )

    # ------------------------------------------------------------------
    # 4. Build sliding-window sequences
    # ------------------------------------------------------------------
    lookback_steps = max(1, args.lookback_sec // args.resample_sec)
    X, y = build_sequences(df, feature_cols=base_features, lookback_steps=lookback_steps)
    print(f"Built {len(X)} sequences | positives: {int(y.sum())} ({100 * y.mean():.2f}%)")

    if len(X) == 0:
        raise ValueError(
            "No sequences could be built — dataset is too short for the chosen lookback window."
        )

    # ------------------------------------------------------------------
    # 5. Time-based train/test split
    # ------------------------------------------------------------------
    split_idx = int(len(X) * (1 - args.time_test_ratio))
    split_idx = max(1, min(split_idx, len(X) - 1))

    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    print(f"Train: {len(X_train)} samples | Test: {len(X_test)} samples")
    print(
        f"Positive rate — train: {y_train.mean():.4f} | test: {y_test.mean():.4f}"
    )

    # ------------------------------------------------------------------
    # 6. Standardize (fit on training set only)
    # ------------------------------------------------------------------
    preprocessor = SequencePreprocessor(feature_cols=base_features)
    X_train_norm = preprocessor.fit_transform(X_train)
    X_test_norm = preprocessor.transform(X_test)

    # ------------------------------------------------------------------
    # 7. Build model
    # ------------------------------------------------------------------
    channels = tuple(int(c.strip()) for c in args.channels.split(","))
    device = torch.device(
        args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"
    )
    if device.type != args.device:
        print(f"CUDA not available — falling back to CPU.")

    n_features = len(base_features)
    model = TCNClassifier(
        n_features=n_features,
        channels=channels,
        kernel_size=args.kernel_size,
        dropout=args.dropout,
    ).to(device)

    # Class-imbalance: up-weight positive class
    pos_count = int(y_train.sum())
    neg_count = len(y_train) - pos_count
    pos_weight = torch.tensor(
        [neg_count / max(pos_count, 1)], dtype=torch.float32, device=device
    )
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    X_tr = torch.tensor(X_train_norm)
    y_tr = torch.tensor(y_train, dtype=torch.float32)

    # ------------------------------------------------------------------
    # 8. Train
    # ------------------------------------------------------------------
    print(f"\n=== Training TCN ({args.epochs} epochs, device={device}) ===")
    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(
            model, optimizer, criterion, X_tr, y_tr, args.batch_size, device
        )
        scheduler.step()
        if epoch % 5 == 0 or epoch == 1:
            print(f"  Epoch {epoch:03d}/{args.epochs}  loss={loss:.4f}")

    # ------------------------------------------------------------------
    # 9. Evaluate on held-out test set
    # ------------------------------------------------------------------
    X_te = torch.tensor(X_test_norm)
    y_prob = predict_proba_batched(model, X_te, args.batch_size, device)

    threshold = pick_f2_threshold(y_test, y_prob)
    y_pred = (y_prob >= threshold).astype(int)

    auc = (
        roc_auc_score(y_test, y_prob) if len(np.unique(y_test)) > 1 else float("nan")
    )
    pr_auc = (
        average_precision_score(y_test, y_prob)
        if len(np.unique(y_test)) > 1
        else float("nan")
    )
    f2 = fbeta_score(y_test, y_pred, beta=2.0)
    report = classification_report(y_test, y_pred, digits=4)

    print("\n=== FAM Breakout TCN Validation (Time-based Split) ===")
    print(f"Train size: {len(X_train)} | Test size: {len(X_test)}")
    print(
        f"Positive rate — train: {y_train.mean():.4f} | test: {y_test.mean():.4f}"
    )
    print(f"ROC AUC : {auc:.4f}")
    print(f"PR  AUC : {pr_auc:.4f}")
    print(f"F2      : {f2:.4f}")
    print(f"Threshold (F2-optimal): {threshold:.4f}")
    print("Classification Report:")
    print(report)

    # ------------------------------------------------------------------
    # 10. Save artifact bundle
    # ------------------------------------------------------------------
    model_config = {
        "n_features": n_features,
        "channels": list(channels),
        "kernel_size": args.kernel_size,
        "dropout": args.dropout,
    }
    pipeline_config = {
        "lookback_sec": args.lookback_sec,
        "horizon_sec": args.horizon_sec,
        "resample_sec": args.resample_sec,
        "lookback_steps": lookback_steps,
    }
    metrics = {
        "roc_auc": float(auc) if not np.isnan(auc) else None,
        "pr_auc": float(pr_auc) if not np.isnan(pr_auc) else None,
        "f2": float(f2),
        "threshold": float(threshold),
        "positive_rate_train": float(y_train.mean()),
        "positive_rate_test": float(y_test.mean()),
    }

    bundle = {
        "model_state": model.cpu().state_dict(),
        "model_config": model_config,
        "preprocessor": preprocessor.to_dict(),
        "pipeline_config": pipeline_config,
        "feature_cols": base_features,
        "threshold": threshold,
        "metrics": metrics,
    }

    bundle_path = out_dir / "fam_breakout_tcn.pt"
    torch.save(bundle, bundle_path)
    print(f"\nSaved model bundle : {bundle_path}")

    # Save validation metrics as human-readable JSON
    metrics_path = out_dir / "tcn_validation_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved validation metrics : {metrics_path}")


if __name__ == "__main__":
    main()
