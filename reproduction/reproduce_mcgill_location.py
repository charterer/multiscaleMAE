"""Fit the McGill CD20-high B cell location models from the Source Data archive."""

import argparse
import csv
import io
from math import erfc, exp, sqrt
from pathlib import Path
import sys
import zipfile

import numpy as np


COVARIATES = ("age", "sex", "mgmt")
LOCATIONS = ("high_inside_L2", "high_outside_L2", "high_unmapped")


def read_table(archive, path):
    with archive.open(path) as source:
        return list(csv.DictReader(io.TextIOWrapper(source, encoding="utf-8-sig")))


def fit_cox(times, events, features):
    """Cox regression with Efron ties. Return coefficients and their covariance."""
    x = np.asarray(features, dtype=float)
    time = np.asarray(times, dtype=float)
    event = np.asarray(events, dtype=int)
    if not np.isfinite(x).all() or not np.isfinite(time).all():
        raise ValueError("All predictors and survival times must be finite")
    if not np.isin(event, [0, 1]).all() or not event.any():
        raise ValueError("Expected binary event indicators and at least one event")
    sd = x.std(axis=0)
    if np.any(sd == 0):
        raise ValueError("Constant predictor in the fitted sample")
    x = (x - x.mean(axis=0)) / sd
    order = np.argsort(-time)
    x, time, event = x[order], time[order], event[order]
    observed = np.flatnonzero(event)
    event_total = x[observed].sum(axis=0)

    # Each row describes the risk set for one observed event. For a group of
    # d tied events, remove fractions 0/d through (d-1)/d of their risk weights.
    risk = (time[None, :] >= time[observed, None]).astype(float)
    for t in np.unique(time[observed]):
        tied = (time == t) & (event == 1)
        count = tied.sum()
        if count > 1:
            risk[time[observed] == t] -= np.outer(np.arange(count) / count, tied)

    beta = np.zeros(x.shape[1])
    for _ in range(100):
        weights = risk * np.exp(x @ beta)[None, :]
        weights /= weights.sum(axis=1, keepdims=True)
        mean = weights @ x
        information = x.T @ (weights.sum(axis=0)[:, None] * x) - mean.T @ mean
        step = np.linalg.solve(information, event_total - mean.sum(axis=0))
        # Limit the largest change in the linear predictor per iteration.
        beta += step / max(1.0, np.abs(x @ step).max() / 1.5)
        if np.max(np.abs(step)) < 1e-10:
            return beta / sd, np.linalg.inv(information) / np.outer(sd, sd)
    raise RuntimeError("Cox model did not converge after 100 iterations")


def estimates(rows, flags):
    """Use the full cohort SDs for both the primary and sensitivity models."""
    estimated = {r["patient_id"] for r in flags if r["estimated_survival_time"] == "1"}
    ids = [r["patient_id"] for r in rows]
    flag_ids = [r["patient_id"] for r in flags]
    if len(set(ids)) != len(ids) or len(set(flag_ids)) != len(flag_ids) or set(ids) != set(flag_ids):
        raise ValueError("Expected one row per patient and matching IDs in the two tables")
    complete = [r for r in rows if all(r[key] for key in COVARIATES)]
    measured = [r for r in complete if r["patient_id"] not in estimated]
    columns = COVARIATES + LOCATIONS
    inside, outside = map(columns.index, LOCATIONS[:2])

    for sample, patients in (("main", complete), ("exclude_estimated", measured)):
        beta, cov = fit_cox(
            [r["os_days"] for r in patients],
            [r["os_event"] for r in patients],
            [[r[key] for key in columns] for r in patients],
        )
        # The contrast compares the same absolute change at both locations.
        difference = beta[inside] - beta[outside]
        variance = cov[inside, inside] + cov[outside, outside] - 2 * cov[inside, outside]
        contrast_p = erfc(abs(difference) / sqrt(2 * variance))
        for index in (inside, outside):
            location = columns[index]
            sd = np.std([float(r[location]) for r in rows], ddof=1)
            log_hr = beta[index] * sd
            se = sqrt(cov[index, index]) * sd
            margin = 1.9599639845 * se
            yield (sample, len(patients), location, sd, exp(log_hr),
                   exp(log_hr - margin), exp(log_hr + margin),
                   erfc(abs(log_hr / se) / sqrt(2)), contrast_p)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Source Data.zip or example_input.zip")
    args = parser.parse_args()
    with zipfile.ZipFile(args.archive) as archive:
        patients = read_table(archive, "Karimi/Fig7_Patient_burdens.csv")
        flags = read_table(archive, "Survival_sensitivity/Survival_time_flags.csv")
    writer = csv.writer(sys.stdout)
    writer.writerow(["sample", "n", "location", f"SD_in_{len(patients)}", "hr_per_SD",
                     "lower95", "upper95", "p", "Wald_p_equal_absolute_change"])
    writer.writerows(estimates(patients, flags))


if __name__ == "__main__":
    main()
