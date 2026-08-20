#!/usr/bin/env python3
"""Reproduce contextual Cox models and nearby-fraction sensitivity analyses."""

from __future__ import annotations

import argparse
import hashlib
import json
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.statistics import proportional_hazard_test
from scipy.stats import norm


PRIMARY_FRACTION = 0.04460093896713615
EXPECTED_FRACTIONS = (0.025, 0.035, PRIMARY_FRACTION, 0.055, 0.065)
MODEL_SPECS = {
    "Primary adjustment": ["age_per_5_years", "sex_female", "mgmt_methylated"],
    "Mauldin et al. adjustment": [
        "age_per_5_years", "kps_high", "resection_str",
        "resection_gtr", "mgmt_methylated",
    ],
    "Full adjustment": [
        "age_per_5_years", "sex_female", "kps_high", "resection_str",
        "resection_gtr", "mgmt_methylated",
    ],
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def standardized(series: pd.Series) -> pd.Series:
    scale = float(series.std(ddof=0))
    if not np.isfinite(scale) or scale == 0:
        raise ValueError(f"Cannot standardize {series.name}: scale={scale}")
    return (series - float(series.mean())) / scale


def fit_context_model(
    data: pd.DataFrame,
    adjustments: list[str],
    run_ph_test: bool = True,
) -> tuple[dict, float]:
    inside = "higher_inside_z"
    outside = "higher_outside_z"
    columns = ["survival_months", "event", inside, outside, *adjustments]
    fit_data = data[columns].dropna().copy().reset_index(drop=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = CoxPHFitter().fit(
            fit_data, duration_col="survival_months", event_col="event"
        )
        ph = (
            proportional_hazard_test(model, fit_data, time_transform="rank")
            if run_ph_test else None
        )
    difference = float(model.params_[inside] - model.params_[outside])
    variance = float(
        model.variance_matrix_.loc[inside, inside]
        + model.variance_matrix_.loc[outside, outside]
        - 2.0 * model.variance_matrix_.loc[inside, outside]
    )
    se = float(np.sqrt(max(variance, 0.0)))
    z_value = difference / se
    result = {
        "n": int(len(fit_data)),
        "events": int(fit_data["event"].sum()),
        "inside_hr": float(np.exp(model.params_[inside])),
        "inside_ci_low": float(np.exp(model.confidence_intervals_.loc[inside].iloc[0])),
        "inside_ci_high": float(np.exp(model.confidence_intervals_.loc[inside].iloc[1])),
        "inside_p_two_sided": float(model.summary.loc[inside, "p"]),
        "outside_hr": float(np.exp(model.params_[outside])),
        "outside_ci_low": float(np.exp(model.confidence_intervals_.loc[outside].iloc[0])),
        "outside_ci_high": float(np.exp(model.confidence_intervals_.loc[outside].iloc[1])),
        "outside_p_two_sided": float(model.summary.loc[outside, "p"]),
        "contrast_log_hr": difference,
        "contrast_hr_ratio": float(np.exp(difference)),
        "contrast_ci_low": float(np.exp(difference - 1.96 * se)),
        "contrast_ci_high": float(np.exp(difference + 1.96 * se)),
        "contrast_se": se,
        "contrast_z": z_value,
        "contrast_p_two_sided": float(2.0 * norm.sf(abs(z_value))),
    }
    minimum_ph_p = float(ph.summary["p"].min()) if ph is not None else np.nan
    return result, minimum_ph_p


def prepare_fraction(frame: pd.DataFrame) -> pd.DataFrame:
    data = frame.copy()
    data["age_per_5_years"] = data["age_years"] / 5.0
    data["kps_high"] = (data["kps"] > 70).astype(float)
    data["resection_str"] = (data["resection_code"] == 1).astype(float)
    data["resection_gtr"] = (data["resection_code"] == 2).astype(float)
    data["higher_inside_z"] = standardized(data["higher_inside_fraction"])
    data["higher_outside_z"] = standardized(data["higher_outside_fraction"])
    return data


def make_figure(results: pd.DataFrame, output: Path) -> None:
    colors = {
        "Primary adjustment": "#2b6cb0",
        "Mauldin et al. adjustment": "#8b1e3f",
        "Full adjustment": "#2f855a",
    }
    fig, ax = plt.subplots(figsize=(6.8, 4.7))
    for label in MODEL_SPECS:
        group = results.loc[results["model"] == label].sort_values("context_fraction")
        ax.errorbar(
            100.0 * group["context_fraction"],
            group["contrast_hr_ratio"],
            yerr=np.vstack([
                group["contrast_hr_ratio"] - group["contrast_ci_low"],
                group["contrast_ci_high"] - group["contrast_hr_ratio"],
            ]),
            marker="o",
            linewidth=1.5,
            capsize=3,
            color=colors[label],
            label=label,
        )
    ax.axhline(1.0, color="0.45", linestyle="--", linewidth=1)
    ax.axvline(100.0 * PRIMARY_FRACTION, color="0.55", linestyle=":", linewidth=1.2)
    ax.set_yscale("log")
    ax.set_xlabel("Tiles assigned to signature-high regions (%)")
    ax.set_ylabel("HR ratio: CD20-higher inside / outside")
    ax.set_xticks(100.0 * np.asarray(EXPECTED_FRACTIONS))
    ax.set_xticklabels(["2.5", "3.5", "4.46", "5.5", "6.5"])
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "context_fraction_sensitivity.png", dpi=300, bbox_inches="tight")
    fig.savefig(output / "context_fraction_sensitivity.pdf", bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--expected", type=Path,
        help="Optional JSON containing the primary result expected from the release table.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frame = pd.read_csv(args.input, dtype={"subject_id": str})
    required = {
        "subject_id", "context_fraction", "survival_months", "event",
        "age_years", "sex_female", "mgmt_methylated", "kps",
        "resection_code", "higher_inside_fraction", "higher_outside_fraction",
    }
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Input is missing columns: {missing}")
    if frame.duplicated(["subject_id", "context_fraction"]).any():
        raise ValueError("Each subject/fraction pair must be unique")
    observed = np.sort(frame["context_fraction"].unique())
    if len(observed) != len(EXPECTED_FRACTIONS) or not np.allclose(
        observed, np.sort(EXPECTED_FRACTIONS), atol=1e-12
    ):
        raise ValueError(
            f"Expected fractions {EXPECTED_FRACTIONS}; observed {observed.tolist()}"
        )

    rows = []
    for fraction in EXPECTED_FRACTIONS:
        data = prepare_fraction(
            frame.loc[np.isclose(frame["context_fraction"], fraction)].copy()
        )
        for label, adjustments in MODEL_SPECS.items():
            result, minimum_ph_p = fit_context_model(data, adjustments)
            result.update({
                "context_fraction": fraction,
                "context_percent": 100.0 * fraction,
                "primary_fraction": bool(np.isclose(fraction, PRIMARY_FRACTION)),
                "model": label,
                "adjustments": "|".join(adjustments),
                "minimum_ph_p": minimum_ph_p,
            })
            rows.append(result)
    results = pd.DataFrame(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output_dir / "context_fraction_models.csv", index=False)
    make_figure(results, args.output_dir)

    primary = results.loc[
        results["primary_fraction"] & results["model"].eq("Primary adjustment")
    ].iloc[0]
    checks = {}
    if args.expected:
        expected = json.loads(args.expected.read_text())
        tolerances = expected.get("absolute_tolerances", {})
        for key in ("contrast_hr_ratio", "contrast_ci_low", "contrast_ci_high", "contrast_p_two_sided"):
            tolerance = float(tolerances.get(key, 1e-8))
            checks[key] = bool(np.isclose(primary[key], expected[key], atol=tolerance, rtol=0))
        if not all(checks.values()):
            raise RuntimeError(f"Primary-result reproduction failed: {checks}")
    primary_models = results.loc[results["model"].eq("Primary adjustment")]
    summary = {
        "status": "post-signal robustness analysis; not a preregistration",
        "input_sha256": sha256(args.input),
        "tested_fractions": list(EXPECTED_FRACTIONS),
        "primary_fraction": PRIMARY_FRACTION,
        "primary_result": primary.to_dict(),
        "expected_result_checks": checks,
        "same_direction_at_all_tested_fractions": bool(
            (primary_models["contrast_hr_ratio"] < 1).all()
        ),
        "significant_at_primary_and_broader_fractions": bool(
            (primary_models.loc[
                primary_models["context_fraction"] >= PRIMARY_FRACTION,
                "contrast_p_two_sided",
            ] < 0.05).all()
        ),
        "narrower_fractions_attenuated": bool(
            (primary_models.loc[
                primary_models["context_fraction"] < PRIMARY_FRACTION,
                "contrast_p_two_sided",
            ] >= 0.05).all()
        ),
    }
    (args.output_dir / "reproduction_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(results.to_string(index=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
