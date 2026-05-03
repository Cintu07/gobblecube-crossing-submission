"""Intent: LightGBM classifier.
Trajectory: separate XGBoost regressors per (horizon, intent_class),
blended at inference by predicted intent probability.

Writes intent_xgb.pkl.
"""

from __future__ import annotations

import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss
from xgboost import XGBRegressor
from xgboost import XGBClassifier

from predict import _engineered_features, _make_features, _as_2d

DATA = Path(__file__).parent / "data"
MODEL_PATH = Path(__file__).parent / "intent_xgb.pkl"
HORIZONS = ["bbox_500ms", "bbox_1000ms", "bbox_1500ms", "bbox_2000ms"]
HORIZONS_FRAMES = [8, 15, 23, 30]
FW, FH = 1920.0, 1080.0

REQUEST_FIELDS = [
    "ped_id", "frame_w", "frame_h",
    "time_of_day", "weather", "location", "ego_available",
    "bbox_history", "ego_speed_history", "ego_yaw_history",
    "requested_at_frame",
]


def row_to_request(row: pd.Series) -> dict:
    return {k: row[k] for k in REQUEST_FIELDS}


def featurize(df: pd.DataFrame) -> np.ndarray:
    n = len(df)
    sample = _engineered_features(row_to_request(df.iloc[0]))
    X = np.empty((n, len(sample)), dtype=np.float32)
    X[0] = sample
    for i in range(1, n):
        X[i] = _engineered_features(row_to_request(df.iloc[i]))
    return X


def featurize_traj(df: pd.DataFrame) -> np.ndarray:
    n = len(df)
    sample = _make_features(row_to_request(df.iloc[0])).ravel()
    X = np.empty((n, len(sample)), dtype=np.float32)
    X[0] = sample
    for i in range(1, n):
        X[i] = _make_features(row_to_request(df.iloc[i])).ravel()
    return X


def cv_prediction(row, horizon_frames):
    hist = _as_2d(row["bbox_history"])
    cx = (hist[:, 0] + hist[:, 2]) * 0.5
    cy = (hist[:, 1] + hist[:, 3]) * 0.5
    vx = float(np.diff(cx[-5:]).mean())
    vy = float(np.diff(cy[-5:]).mean())
    return cx[-1] + vx * horizon_frames, cy[-1] + vy * horizon_frames


def traj_targets(df: pd.DataFrame) -> dict:
    targets = {h: [] for h in HORIZONS}
    for _, row in df.iterrows():
        for h_key, h_frames in zip(HORIZONS, HORIZONS_FRAMES):
            bbox = np.asarray(row[h_key], dtype=np.float64)
            true_cx = (bbox[0] + bbox[2]) * 0.5
            true_cy = (bbox[1] + bbox[3]) * 0.5
            cv_cx, cv_cy = cv_prediction(row, h_frames)
            targets[h_key].append([true_cx - cv_cx, true_cy - cv_cy])
    return {k: np.array(v, dtype=np.float32) for k, v in targets.items()}


def train_traj_model(Xt, y, Xt_dev, y_dev):
    reg = XGBRegressor(
        n_estimators=500,
        max_depth=4,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        n_jobs=-1,
        multi_strategy="multi_output_tree",
    )
    reg.fit(Xt, y, eval_set=[(Xt_dev, y_dev)], verbose=False)
    return reg



def main() -> None:
    print("Loading train + dev...")
    train = pd.read_parquet(DATA / "train.parquet")
    dev   = pd.read_parquet(DATA / "dev.parquet")
    print(f"  train: {len(train):,}   dev: {len(dev):,}")
    print(f"  positive rates: train {train.will_cross_2s.mean():.3f}, dev {dev.will_cross_2s.mean():.3f}")

    y_train = train["will_cross_2s"].to_numpy(dtype=np.int32)
    y_dev   = dev["will_cross_2s"].to_numpy(dtype=np.int32)

    # ── Intent: XGBoost on sequence (160-d) + engineered (20-d) = 180 features
    print("\nFeaturizing intent (seq 160 + engineered 20 = 180 features)...")
    t0 = time.time()
    Xseq_train = featurize_traj(train)
    Xseq_dev   = featurize_traj(dev)
    Xeng_train = featurize(train)
    Xeng_dev   = featurize(dev)
    X_train = np.concatenate([Xseq_train, Xeng_train], axis=1)
    X_dev   = np.concatenate([Xseq_dev,   Xeng_dev],   axis=1)
    print(f"  {time.time()-t0:.1f}s  shape: {X_train.shape}")

    print("Training XGBoost intent classifier...")
    t0 = time.time()
    clf = XGBClassifier(
        n_estimators=800,
        max_depth=5,
        learning_rate=0.02,
        subsample=0.8,
        colsample_bytree=0.5,
        min_child_weight=5,
        tree_method="hist",
        n_jobs=-1,
        eval_metric="logloss",
    )
    clf.fit(X_train, y_train, eval_set=[(X_dev, y_dev)], verbose=False)
    print(f"  {time.time()-t0:.1f}s")
    dev_probs = clf.predict_proba(X_dev)[:, 1]
    ll = log_loss(y_dev, np.clip(dev_probs, 1e-6, 1 - 1e-6))
    print(f"  dev log-loss: {ll:.4f}")

    # ── Trajectory: intent-conditioned ──────────────────────────────────────
    print("\nFeaturizing trajectory (160-d sequence)...")
    t0 = time.time()
    Xt_train = featurize_traj(train)
    Xt_dev   = featurize_traj(dev)
    print(f"  {time.time()-t0:.1f}s  shape: {Xt_train.shape}")

    print("Building trajectory targets (CV residuals)...")
    t0 = time.time()
    tgt_train = traj_targets(train)
    tgt_dev   = traj_targets(dev)
    print(f"  {time.time()-t0:.1f}s")

    # split train by intent class
    mask_pos = y_train == 1
    mask_neg = y_train == 0
    print(f"\n  positives: {mask_pos.sum()}  negatives: {mask_neg.sum()}")

    print("\nTraining intent-conditioned trajectory regressors...")
    traj_models = {"crossing": {}, "not_crossing": {}, "blended": {}}
    blended_ades = []

    for h_key, h_frames in zip(HORIZONS, HORIZONS_FRAMES):
        t0 = time.time()
        y_tr = tgt_train[h_key]
        y_dv = tgt_dev[h_key]

        # model for crossing pedestrians
        reg_pos = train_traj_model(
            Xt_train[mask_pos], y_tr[mask_pos],
            Xt_dev, y_dv,
        )
        # model for non-crossing pedestrians
        reg_neg = train_traj_model(
            Xt_train[mask_neg], y_tr[mask_neg],
            Xt_dev, y_dv,
        )

        # blended ADE on dev using predicted intent probs as mixing weight
        pred_pos = reg_pos.predict(Xt_dev)  # (N, 2)
        pred_neg = reg_neg.predict(Xt_dev)  # (N, 2)
        alpha = dev_probs.reshape(-1, 1)     # (N, 1)
        blended_res = alpha * pred_pos + (1 - alpha) * pred_neg

        cv_preds = np.array([cv_prediction(row, h_frames) for _, row in dev.iterrows()])
        pred_abs = cv_preds + blended_res
        true_abs = np.array([
            [(np.asarray(row[h_key])[0] + np.asarray(row[h_key])[2]) * 0.5,
             (np.asarray(row[h_key])[1] + np.asarray(row[h_key])[3]) * 0.5]
            for _, row in dev.iterrows()
        ])
        ade = float(np.hypot(pred_abs[:, 0] - true_abs[:, 0],
                             pred_abs[:, 1] - true_abs[:, 1]).mean())
        blended_ades.append(ade)
        traj_models["crossing"][h_key]     = reg_pos
        traj_models["not_crossing"][h_key] = reg_neg
        print(f"  {h_key}: blended ADE={ade:.1f}px  ({time.time()-t0:.1f}s)")

    print(f"  mean blended ADE: {np.mean(blended_ades):.1f}px")

    print(f"\nSaving -> {MODEL_PATH}")
    with open(MODEL_PATH, "wb") as f:
        pickle.dump({
            "intent": clf,
            "traj": traj_models,
            "model_type": "conditioned",
        }, f)
    print("Done.")


if __name__ == "__main__":
    main()
    sys.exit(0)
