#!/usr/bin/env python3
"""Bootstrap, spatial-randomization, and continuous-context robustness tests."""

from __future__ import annotations

import argparse
import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter

from analyze_context_survival import (
    PRIMARY_FRACTION,
    fit_context_model,
    standardized,
)


PRIMARY_ADJUSTMENTS = ["age_per_5_years", "sex_female", "mgmt_methylated"]
SEED = 20260816


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clinical", type=Path, required=True)
    parser.add_argument("--tiles", type=Path, required=True)
    parser.add_argument("--cells", type=Path, required=True)
    parser.add_argument("--roi-totals", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    parser.add_argument("--permutation-replicates", type=int, default=1000)
    return parser.parse_args()


def require_columns(frame: pd.DataFrame, columns: set[str], label: str) -> None:
    missing = sorted(columns.difference(frame.columns))
    if missing:
        raise ValueError(f"{label} is missing columns: {missing}")


def load_inputs(args: argparse.Namespace):
    clinical = pd.read_csv(args.clinical, dtype={"subject_id": str})
    tiles = pd.read_parquet(args.tiles)
    cells = pd.read_parquet(args.cells)
    totals = pd.read_csv(args.roi_totals, dtype={"subject_id": str})
    require_columns(clinical, {
        "subject_id", "survival_months", "event", "age_years",
        "sex_female", "mgmt_methylated",
    }, "clinical table")
    require_columns(tiles, {
        "subject_id", "roi_id", "tile_id", "signature_rank",
    }, "tile table")
    require_columns(cells, {
        "subject_id", "roi_id", "tile_id", "cell_id", "cd20_higher",
    }, "cell table")
    require_columns(totals, {
        "subject_id", "roi_id", "roi_total_cells",
    }, "ROI-total table")

    for frame in (tiles, cells, totals):
        frame["subject_id"] = frame["subject_id"].astype(str)
        frame["roi_id"] = frame["roi_id"].astype(str)
    tiles = tiles.reset_index(drop=True)
    if tiles.duplicated(["subject_id", "roi_id", "tile_id"]).any():
        raise ValueError("Tile identifiers are not unique")
    if totals.duplicated(["subject_id", "roi_id"]).any():
        raise ValueError("ROI totals are not unique")
    if not tiles["signature_rank"].between(0, 1).all():
        raise ValueError("signature_rank must be in [0, 1]")
    if (totals["roi_total_cells"] <= 0).any():
        raise ValueError("roi_total_cells must be positive")

    tiles["tile_index"] = np.arange(len(tiles), dtype=np.int64)
    totals = totals.reset_index(drop=True)
    totals["roi_group"] = np.arange(len(totals), dtype=np.int64)
    subject_order = sorted(totals["subject_id"].unique())
    subject_map = {subject: index for index, subject in enumerate(subject_order)}
    totals["subject_index"] = totals["subject_id"].map(subject_map).astype(int)
    cells = cells.merge(
        tiles[["subject_id", "roi_id", "tile_id", "tile_index", "signature_rank"]],
        on=["subject_id", "roi_id", "tile_id"],
        how="left",
        validate="many_to_one",
    ).merge(
        totals[["subject_id", "roi_id", "roi_group", "subject_index"]],
        on=["subject_id", "roi_id"],
        how="left",
        validate="many_to_one",
    )
    if cells[["tile_index", "signature_rank", "roi_group", "subject_index"]].isna().any().any():
        raise ValueError("Some cell records did not map to a tile and ROI")
    cells["tile_index"] = cells["tile_index"].astype(np.int64)
    cells["roi_group"] = cells["roi_group"].astype(np.int64)
    cells["subject_index"] = cells["subject_index"].astype(np.int64)
    cells["cd20_higher"] = cells["cd20_higher"].astype(bool)
    clinical = clinical.drop_duplicates("subject_id").copy()
    clinical["age_per_5_years"] = clinical["age_years"] / 5.0
    return clinical, tiles, cells, totals


def patient_burdens(
    inside_by_tile: np.ndarray,
    cells: pd.DataFrame,
    totals: pd.DataFrame,
) -> pd.DataFrame:
    n_rois = len(totals)
    n_subjects = int(totals["subject_index"].max()) + 1
    roi_group = cells["roi_group"].to_numpy(np.int64)
    cell_inside = inside_by_tile[cells["tile_index"].to_numpy(np.int64)]
    higher = cells["cd20_higher"].to_numpy(bool)
    higher_total = np.bincount(
        roi_group, weights=higher.astype(float), minlength=n_rois
    )
    higher_inside = np.bincount(
        roi_group, weights=(higher & cell_inside).astype(float), minlength=n_rois
    )
    higher_outside = higher_total - higher_inside
    denominator = totals["roi_total_cells"].to_numpy(float)
    roi_subject = totals["subject_index"].to_numpy(np.int64)
    roi_counts = np.bincount(roi_subject, minlength=n_subjects)
    inside = np.bincount(
        roi_subject, weights=higher_inside / denominator, minlength=n_subjects
    ) / roi_counts
    outside = np.bincount(
        roi_subject, weights=higher_outside / denominator, minlength=n_subjects
    ) / roi_counts
    lookup = totals[["subject_id", "subject_index"]].drop_duplicates().sort_values(
        "subject_index"
    )
    return lookup.assign(
        higher_inside_fraction=inside,
        higher_outside_fraction=outside,
    )[["subject_id", "higher_inside_fraction", "higher_outside_fraction"]]


def model_data(clinical: pd.DataFrame, burden: pd.DataFrame) -> pd.DataFrame:
    data = clinical.merge(burden, on="subject_id", validate="one_to_one")
    data["higher_inside_z"] = standardized(data["higher_inside_fraction"])
    data["higher_outside_z"] = standardized(data["higher_outside_fraction"])
    return data


def bootstrap(data: pd.DataFrame, replicates: int) -> tuple[pd.DataFrame, dict]:
    complete_columns = [
        "survival_months", "event", "higher_inside_z", "higher_outside_z",
        *PRIMARY_ADJUSTMENTS,
    ]
    complete = data.dropna(subset=complete_columns).reset_index(drop=True)
    rng = np.random.default_rng(SEED)
    rows = []
    for replicate in range(replicates):
        sampled = complete.iloc[
            rng.integers(0, len(complete), len(complete))
        ].copy()
        try:
            result, _ = fit_context_model(
                sampled, PRIMARY_ADJUSTMENTS, run_ph_test=False
            )
            rows.append({
                "replicate": replicate,
                "converged": True,
                "contrast_hr_ratio": result["contrast_hr_ratio"],
            })
        except Exception as error:
            rows.append({"replicate": replicate, "converged": False, "error": str(error)})
    frame = pd.DataFrame(rows)
    values = frame.loc[frame["converged"], "contrast_hr_ratio"].to_numpy(float)
    summary = {
        "requested_replicates": replicates,
        "converged_replicates": int(len(values)),
        "median": float(np.median(values)),
        "percentile_ci_low": float(np.quantile(values, 0.025)),
        "percentile_ci_high": float(np.quantile(values, 0.975)),
        "fraction_below_1": float(np.mean(values < 1.0)),
    }
    return frame, summary


def random_niches(
    clinical: pd.DataFrame,
    tiles: pd.DataFrame,
    cells: pd.DataFrame,
    totals: pd.DataFrame,
    observed_inside: np.ndarray,
    replicates: int,
) -> tuple[pd.DataFrame, dict]:
    observed_data = model_data(
        clinical, patient_burdens(observed_inside, cells, totals)
    )
    observed_result, _ = fit_context_model(observed_data, PRIMARY_ADJUSTMENTS)
    observed_log_hr = observed_result["contrast_log_hr"]
    groups = [
        group["tile_index"].to_numpy(np.int64)
        for _, group in tiles.groupby(["subject_id", "roi_id"], observed=True, sort=False)
    ]
    counts = [int(observed_inside[index].sum()) for index in groups]
    rng = np.random.default_rng(SEED + 1)
    rows = []
    for replicate in range(replicates):
        permuted = np.zeros(len(tiles), dtype=bool)
        for indices, count in zip(groups, counts):
            if count:
                permuted[rng.choice(indices, size=count, replace=False)] = True
        try:
            data = model_data(clinical, patient_burdens(permuted, cells, totals))
            result, _ = fit_context_model(
                data, PRIMARY_ADJUSTMENTS, run_ph_test=False
            )
            rows.append({
                "replicate": replicate,
                "converged": True,
                "contrast_log_hr": result["contrast_log_hr"],
                "contrast_hr_ratio": result["contrast_hr_ratio"],
            })
        except Exception as error:
            rows.append({"replicate": replicate, "converged": False, "error": str(error)})
    frame = pd.DataFrame(rows)
    null = frame.loc[frame["converged"], "contrast_log_hr"].to_numpy(float)
    lower = (1.0 + float(np.sum(null <= observed_log_hr))) / (len(null) + 1.0)
    upper = (1.0 + float(np.sum(null >= observed_log_hr))) / (len(null) + 1.0)
    summary = {
        "requested_replicates": replicates,
        "converged_replicates": int(len(null)),
        "observed_contrast_log_hr": observed_log_hr,
        "observed_contrast_hr_ratio": observed_result["contrast_hr_ratio"],
        "null_median": float(np.median(null)),
        "null_2p5": float(np.quantile(null, 0.025)),
        "null_97p5": float(np.quantile(null, 0.975)),
        "p_one_sided_protective": lower,
        "p_two_sided": float(min(1.0, 2.0 * min(lower, upper))),
    }
    return frame, summary


def continuous_context(
    clinical: pd.DataFrame,
    cells: pd.DataFrame,
    totals: pd.DataFrame,
) -> pd.DataFrame:
    higher = cells.loc[cells["cd20_higher"]].copy()
    roi = higher.groupby(["subject_id", "roi_id"], observed=True).agg(
        higher_cells=("cell_id", "size"),
        context_score_sum=("signature_rank", "sum"),
    ).reset_index()
    roi = totals.merge(roi, on=["subject_id", "roi_id"], how="left", validate="one_to_one")
    roi[["higher_cells", "context_score_sum"]] = roi[
        ["higher_cells", "context_score_sum"]
    ].fillna(0.0)
    roi["higher_fraction"] = roi["higher_cells"] / roi["roi_total_cells"]
    roi["centered_context_mass"] = (
        roi["context_score_sum"] - 0.5 * roi["higher_cells"]
    ) / roi["roi_total_cells"]
    patient = roi.groupby("subject_id", observed=True).agg(
        higher_total_fraction=("higher_fraction", "mean"),
        centered_context_mass=("centered_context_mass", "mean"),
        higher_cells=("higher_cells", "sum"),
        context_score_sum=("context_score_sum", "sum"),
    ).reset_index()
    patient["mean_context_rank"] = (
        patient["context_score_sum"] / patient["higher_cells"].replace(0, np.nan)
    )
    data = clinical.merge(patient, on="subject_id", validate="one_to_one")
    data["higher_total_z"] = standardized(data["higher_total_fraction"])
    data["centered_context_mass_z"] = standardized(data["centered_context_mass"])
    data["mean_context_rank_z"] = standardized(data["mean_context_rank"])
    rows = []
    for label, term in [
        ("continuous context mass", "centered_context_mass_z"),
        ("mean context rank among CD20-high cells", "mean_context_rank_z"),
    ]:
        columns = ["survival_months", "event", "higher_total_z", term, *PRIMARY_ADJUSTMENTS]
        fit_data = data[columns].dropna().copy()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = CoxPHFitter().fit(
                fit_data, duration_col="survival_months", event_col="event"
            )
        row = model.summary.loc[term]
        rows.append({
            "analysis": label,
            "term": term,
            "adjusted_for_total_cd20_higher_burden": True,
            "n": int(len(fit_data)),
            "events": int(fit_data["event"].sum()),
            "hr": float(np.exp(row["coef"])),
            "ci_low": float(np.exp(row["coef lower 95%"])),
            "ci_high": float(np.exp(row["coef upper 95%"])),
            "p_two_sided": float(row["p"]),
        })
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    if args.bootstrap_replicates < 1 or args.permutation_replicates < 1:
        raise ValueError("Replicate counts must be positive")
    clinical, tiles, cells, totals = load_inputs(args)
    observed_inside = tiles["signature_rank"].to_numpy(float) >= 1.0 - PRIMARY_FRACTION
    primary_data = model_data(
        clinical, patient_burdens(observed_inside, cells, totals)
    )
    primary, minimum_ph_p = fit_context_model(primary_data, PRIMARY_ADJUSTMENTS)
    primary["minimum_ph_p"] = minimum_ph_p
    boot, boot_summary = bootstrap(primary_data, args.bootstrap_replicates)
    permutation, permutation_summary = random_niches(
        clinical, tiles, cells, totals, observed_inside, args.permutation_replicates
    )
    continuous = continuous_context(clinical, cells, totals)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    primary_data.to_csv(args.output_dir / "primary_patient_burdens.csv", index=False)
    boot.to_csv(args.output_dir / "patient_bootstrap.csv", index=False)
    permutation.to_csv(args.output_dir / "within_roi_random_niches.csv", index=False)
    continuous.to_csv(args.output_dir / "continuous_context_models.csv", index=False)
    summary = {
        "primary_fraction": PRIMARY_FRACTION,
        "primary_model": primary,
        "patient_bootstrap": boot_summary,
        "within_roi_random_niches": permutation_summary,
        "random_seed": SEED,
        "input_sha256": {
            "clinical": sha256(args.clinical),
            "tiles": sha256(args.tiles),
            "cells": sha256(args.cells),
            "roi_totals": sha256(args.roi_totals),
        },
    }
    (args.output_dir / "robustness_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
