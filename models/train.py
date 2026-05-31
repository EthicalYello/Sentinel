"""
acoustiq/models/train.py

Trains the niche models for each vector and reports cross-validated AUC.

In the prototype, the model and its outputs are baked into
data/processed/risk_surface.parquet via data/ingest.py. This script is
provided for completeness — it demonstrates the modelling methodology
without changing the live risk surface.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
MODELS.mkdir(parents=True, exist_ok=True)


def train_one_vector(vector_code: str, features_df: pd.DataFrame, risk_df: pd.DataFrame):
    """Train a logistic regression niche model for one vector."""
    # Build training data: features × currently_established label
    present = risk_df[
        (risk_df["pathogen"] == vector_code) & (risk_df["year"] == "present")
    ][["province_name", "currently_established", "suitability_prob"]]

    df = features_df.merge(present, on="province_name", how="inner")

    feature_cols = [
        "mean_temp_c",
        "summer_max_c",
        "winter_min_c",
        "annual_precip_mm",
        "relative_humidity_pct",
        "lat",
    ]
    X = df[feature_cols].values
    y = df["currently_established"].values

    if y.sum() < 2 or (y == 0).sum() < 2:
        print(f"  Skipping {vector_code} — too few positives or negatives")
        return None, None

    # Leave-one-out cross-validation
    loo = LeaveOneOut()
    y_pred_proba = np.zeros(len(y))
    for train_idx, test_idx in loo.split(X):
        clf = LogisticRegression(class_weight="balanced", max_iter=1000)
        clf.fit(X[train_idx], y[train_idx])
        y_pred_proba[test_idx] = clf.predict_proba(X[test_idx])[:, 1]

    auc = roc_auc_score(y, y_pred_proba)

    # Final model on all data
    final = LogisticRegression(class_weight="balanced", max_iter=1000)
    final.fit(X, y)
    joblib.dump(final, MODELS / f"{vector_code}_model.joblib")

    return auc, final


def main():
    features = pd.read_parquet(PROCESSED / "italy_features.parquet")
    risk = pd.read_parquet(PROCESSED / "risk_surface.parquet")

    print("Training niche models with leave-one-out cross-validation...")
    vectors = risk["pathogen"].unique()
    for vc in vectors:
        auc, model = train_one_vector(vc, features, risk)
        if auc is not None:
            print(f"  {vc:25s} AUC = {auc:.3f}")


if __name__ == "__main__":
    main()
