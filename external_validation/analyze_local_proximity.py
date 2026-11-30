#!/usr/bin/env python3
"""Reproduce the revision's separate-panel, locally adjusted UVA survival models."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import numpy as np
import pandas as pd
from local_proximity import prepare_data, fit_panels


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--clinical", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--scan", action="store_true", help="Fit the complete 2-panel x 15-radius family and apply Holm correction")
    p.add_argument("--diagnostics", action="store_true", help="Rank PH tests and leave-one-patient-out refits")
    p.add_argument("--adjust-b-count", action="store_true", help="Add the documented B-cell abundance sensitivity covariate")
    p.add_argument("--expected", type=Path, help="Compare with a CSV of expected aggregate model results")
    args = p.parse_args()
    features = pd.read_csv(args.features, dtype={"patient_id": str})
    clinical = pd.read_csv(args.clinical, dtype={"patient_id": str})
    data, covariates = prepare_data(features, clinical, args.adjust_b_count)
    results, coefficients, ph, loo = fit_panels(data, covariates, args.scan, args.diagnostics)
    if args.expected:
        expected = pd.read_csv(args.expected)
        keys = ["panel", "radius_um"]
        check = results.merge(expected, on=keys, suffixes=("", "_expected"), validate="one_to_one")
        if len(check) != len(expected):
            raise ValueError("Expected-result rows are missing from the current run")
        for col in ["n", "events", "hr", "ci_low", "ci_high", "p", "p_holm_30"]:
            if col in expected:
                if col not in results:
                    raise ValueError(f"Expected {col}, but this run did not calculate it")
                np.testing.assert_allclose(check[col], check[col+"_expected"], rtol=1e-5, atol=1e-7, err_msg=col)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output_dir / "survival.csv", index=False)
    coefficients.to_csv(args.output_dir / "coefficients.csv", index=False)
    if ph:
        pd.concat(ph, ignore_index=True).to_csv(args.output_dir / "proportional_hazards.csv", index=False)
        loo.to_csv(args.output_dir / "leave_one_patient_out.csv", index=False)
    manifest = {
        "features_sha256": hashlib.sha256(args.features.read_bytes()).hexdigest(),
        "clinical_sha256": hashlib.sha256(args.clinical.read_bytes()).hexdigest(),
        "score": "(observed near-CD8 candidates - locally expected near-CD8 candidates) / assessable candidates",
        "effect_unit": "10 percentage points", "covariates": covariates,
        "ties": "Efron", "penalizer": 0, "complete_cases": "within each panel/radius",
        "correction": "Holm across all 30 documented panel/radius comparisons" if args.scan else "nominal p values; no correction from an incomplete family",
        "packages": {n: importlib.metadata.version(n) for n in ["numpy", "pandas", "scipy", "lifelines", "statsmodels"]},
        "input_patient_panel_radius_rows": len(data), "fitted_models": len(results),
        "interpretation": "exploratory follow-up; the two panels contain overlapping patients"
    }
    (args.output_dir / "provenance.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
