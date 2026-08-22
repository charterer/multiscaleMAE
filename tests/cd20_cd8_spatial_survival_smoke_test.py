#!/usr/bin/env python3
"""Synthetic smoke test for the external CD20/CD8 Cox model."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    repository = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repository / "external_validation"))
    from analyze_cd20_cd8_spatial_survival import fit_model

    rng = np.random.default_rng(20260822)
    n = 100
    proximity = rng.normal(size=n)
    cd20 = rng.normal(size=n)
    cd8 = rng.normal(size=n)
    linear_predictor = -0.55 * proximity + 0.15 * cd20 + 0.10 * cd8
    frame = pd.DataFrame({
        "subject_id": [f"M{index:03d}" for index in range(n)],
        "survival_months": rng.exponential(np.exp(-linear_predictor) * 18),
        "event": rng.binomial(1, 0.9, size=n),
        "age_years": rng.normal(62, 9, size=n),
        "sex_female": rng.binomial(1, 0.45, size=n),
        "mgmt_methylated": rng.binomial(1, 0.4, size=n),
        "candidate_near_fraction_consensus_z": proximity,
        "candidate_fraction_z_consensus_z": cd20,
        "cd8_fraction_z_consensus_z": cd8,
    })
    result, coefficients = fit_model(frame)
    assert result["n"] == n
    assert result["ci_low"] < result["hazard_ratio"] < result["ci_high"]
    assert result["hazard_ratio"] < 1
    assert "candidate_near_fraction_consensus_z" in set(coefficients["term"])
    print("CD20/CD8 spatial-survival smoke test passed")


if __name__ == "__main__":
    main()
