#!/usr/bin/env python3
"""Fit the Karimi L2 marker signature and transfer it to another cohort."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler


FEATURES = ["rank_cd8", "rank_cd4", "rank_dna", "rank_endothelial"]
FORBIDDEN_FEATURE_TOKENS = ("cd20", "survival", "event", "outcome")
SEED = 20260815


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require_columns(frame: pd.DataFrame, columns: list[str], label: str) -> None:
    missing = sorted(set(columns).difference(frame.columns))
    if missing:
        raise ValueError(f"{label} is missing columns: {missing}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-tiles", type=Path, required=True)
    parser.add_argument("--target-tiles", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for feature in FEATURES:
        lowered = feature.lower()
        if any(token in lowered for token in FORBIDDEN_FEATURE_TOKENS):
            raise RuntimeError(f"Outcome/CD20-associated feature is forbidden: {feature}")

    source = pd.read_parquet(args.source_tiles)
    target = pd.read_parquet(args.target_tiles)
    identifiers = ["patient_id", "roi_id", "tile_id"]
    require_columns(source, [*identifiers, "is_l2", *FEATURES], "source table")
    require_columns(target, [*identifiers, *FEATURES], "target table")
    source = source.dropna(subset=["patient_id", "is_l2", *FEATURES]).copy()
    target = target.dropna(subset=["patient_id", "roi_id", *FEATURES]).copy()
    source["is_l2"] = source["is_l2"].astype(int)
    if set(source["is_l2"].unique()) != {0, 1}:
        raise ValueError("is_l2 must contain both binary classes")
    patient_count = source["patient_id"].nunique()
    if args.folds < 2 or args.folds > patient_count:
        raise ValueError(f"--folds must be between 2 and {patient_count}")

    x = source[FEATURES].to_numpy(float)
    y = source["is_l2"].to_numpy(int)
    groups = source["patient_id"].astype(str).to_numpy()
    splitter = GroupKFold(n_splits=args.folds)
    oof = np.full(len(source), np.nan)
    fold_rows = []
    for fold, (train, test) in enumerate(splitter.split(x, y, groups), start=1):
        scaler = StandardScaler().fit(x[train])
        model = LogisticRegression(
            class_weight="balanced",
            C=1.0,
            solver="lbfgs",
            max_iter=2000,
            random_state=SEED,
        ).fit(scaler.transform(x[train]), y[train])
        probability = model.predict_proba(scaler.transform(x[test]))[:, 1]
        oof[test] = probability
        fold_rows.append({
            "fold": fold,
            "training_tiles": int(len(train)),
            "test_tiles": int(len(test)),
            "test_patients": int(len(set(groups[test]))),
            "test_l2_tiles": int(y[test].sum()),
            "roc_auc": float(roc_auc_score(y[test], probability)),
            "average_precision": float(average_precision_score(y[test], probability)),
        })
    if np.isnan(oof).any():
        raise RuntimeError("Not every source tile received an out-of-fold score")

    scaler = StandardScaler().fit(x)
    model = LogisticRegression(
        class_weight="balanced",
        C=1.0,
        solver="lbfgs",
        max_iter=2000,
        random_state=SEED,
    ).fit(scaler.transform(x), y)
    source_prevalence = float(y.mean())
    target_score = model.decision_function(
        scaler.transform(target[FEATURES].to_numpy(float))
    )
    target["l2_signature_score"] = target_score
    target["l2_signature_rank_within_roi"] = target.groupby(
        ["patient_id", "roi_id"], observed=True
    )["l2_signature_score"].rank(pct=True, method="average")
    target["signature_high_primary"] = (
        target["l2_signature_rank_within_roi"] >= 1.0 - source_prevalence
    )

    source_output = source[identifiers + ["is_l2"]].copy()
    source_output["oof_probability"] = oof
    source_output["oof_rank_within_roi"] = source_output.groupby(
        ["patient_id", "roi_id"], observed=True
    )["oof_probability"].rank(pct=True, method="average")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    source_output.to_parquet(
        args.output_dir / "source_grouped_oof_scores.parquet", index=False
    )
    target[identifiers + [
        "l2_signature_score",
        "l2_signature_rank_within_roi",
        "signature_high_primary",
    ]].to_parquet(args.output_dir / "target_signature_scores.parquet", index=False)
    pd.DataFrame(fold_rows).to_csv(
        args.output_dir / "source_grouped_cv_folds.csv", index=False
    )
    metadata = {
        "random_seed": SEED,
        "features": FEATURES,
        "source_l2_prevalence": source_prevalence,
        "source_tiles": int(len(source)),
        "source_patients": int(source["patient_id"].nunique()),
        "source_l2_tiles": int(y.sum()),
        "grouped_oof_roc_auc": float(roc_auc_score(y, oof)),
        "grouped_oof_average_precision": float(average_precision_score(y, oof)),
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "logistic_intercept": float(model.intercept_[0]),
        "logistic_coefficients": dict(zip(FEATURES, model.coef_[0].tolist())),
        "primary_threshold_rule": "top within-ROI score fraction equal to source L2 prevalence",
        "cd20_used": False,
        "survival_or_outcome_used": False,
        "input_sha256": {
            "source_tiles": sha256(args.source_tiles),
            "target_tiles": sha256(args.target_tiles),
        },
    }
    (args.output_dir / "frozen_signature.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
