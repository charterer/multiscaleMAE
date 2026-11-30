#!/usr/bin/env python3
"""Historical August 2026 cross-panel model, NOT the current manuscript model.

Use analyze_local_proximity.py for the November 2026 revision.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.statistics import proportional_hazard_test


EXPOSURE = "candidate_near_fraction_consensus_z"
COVARIATES = [
    "age_per_5_years",
    "sex_female",
    "mgmt_methylated",
    "candidate_fraction_z_consensus_z",
    "cd8_fraction_z_consensus_z",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fit_model(frame: pd.DataFrame) -> tuple[dict[str, object], pd.DataFrame]:
    data = frame.copy()
    data["age_per_5_years"] = data["age_years"] / 5.0
    columns = ["survival_months", "event", EXPOSURE, *COVARIATES]
    complete = data[columns].dropna().copy()
    model = CoxPHFitter().fit(
        complete, duration_col="survival_months", event_col="event"
    )
    row = model.summary.loc[EXPOSURE]
    ph = proportional_hazard_test(model, complete, time_transform="rank")
    result = {
        "n": int(len(complete)),
        "events": int(complete["event"].sum()),
        "hazard_ratio": float(np.exp(row["coef"])),
        "ci_low": float(np.exp(row["coef lower 95%"])),
        "ci_high": float(np.exp(row["coef upper 95%"])),
        "z": float(row["z"]),
        "p_two_sided": float(row["p"]),
        "concordance_index": float(model.concordance_index_),
        "minimum_proportional_hazards_p": float(ph.summary["p"].min()),
    }
    coefficients = model.summary.reset_index().rename(
        columns={"covariate": "term", "exp(coef)": "hazard_ratio"}
    )
    return result, coefficients


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--expected", type=Path)
    args = parser.parse_args()

    frame = pd.read_csv(args.input, dtype={"subject_id": str})
    required = {
        "subject_id", "survival_months", "event", "age_years", "sex_female",
        "mgmt_methylated", EXPOSURE, "candidate_fraction_z_consensus_z",
        "cd8_fraction_z_consensus_z",
    }
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Input is missing columns: {missing}")
    if frame["subject_id"].duplicated().any():
        raise ValueError("Each subject must occur exactly once")

    result, coefficients = fit_model(frame)
    checks: dict[str, bool] = {}
    if args.expected:
        expected = json.loads(args.expected.read_text())
        for key in ["hazard_ratio", "ci_low", "ci_high", "p_two_sided"]:
            checks[key] = bool(np.isclose(result[key], expected[key], atol=1e-8, rtol=0))
        if not all(checks.values()):
            raise RuntimeError(f"Expected-result check failed: {checks}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    coefficients.to_csv(args.output_dir / "cd20_cd8_spatial_cox_coefficients.csv", index=False)
    summary = {
        "exposure": (
            "standardized cross-panel fraction of selected CD20+ cells within "
            "16 um of a CD8+ cell"
        ),
        "covariates": COVARIATES,
        "input_sha256": sha256(args.input),
        "result": result,
        "expected_result_checks": checks,
    }
    (args.output_dir / "cd20_cd8_spatial_survival_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
