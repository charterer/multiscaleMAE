"""Patient-level UVA proximity analysis for Fig. 8 and Supplementary Fig. 14.

This starts from accepted cell measurements, not raw fluorescence. Cell calling,
artifact exclusion and radius-specific availability are upstream inputs. See
README.md for the exact boundary between those steps and these calculations.
"""
from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.exceptions import ConvergenceWarning, ConvergenceError
from lifelines.statistics import proportional_hazard_test
from statsmodels.stats.multitest import multipletests

PANELS = ("panel1", "panel2")
SCAN_RADII = (16, 32, 48, 64, 80, 96, 128, 160, 192, 224, 256, 320, 384, 448, 512)
COVARIATES = ["age5", "kps_hi", "subtotal", "gross", "mgmt_methylated", "cd8_abundance"]
COUNTS = ["n", "k", "expected", "n_b", "n_eligible", "n_cd8", "n_cd8_measurable"]


def require_columns(frame, columns):
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing columns: {missing}")


def binary(series, name, allow_missing=False):
    """Parse booleans explicitly: the string 'False' must never become True."""
    mapped = series.map(lambda v: {"true": 1, "false": 0, "1": 1, "0": 0}.get(v.lower(), v)
                        if isinstance(v, str) else v)
    values = pd.to_numeric(mapped, errors="raise")
    if (not allow_missing and values.isna().any()) or not values.dropna().isin([0, 1]).all():
        raise ValueError(f"{name} must contain 0/1 or true/false" + (" (missing allowed)" if allow_missing else ""))
    return values


def validate_ids(frame, columns):
    for col in columns:
        if frame[col].isna().any() or frame[col].astype(str).str.strip().eq("").any():
            raise ValueError(f"Missing identifier in {col}")


def local_expected(xy, eligible, near, targets, grid_width=256.0):
    """Expected number of target sites near CD8, averaged over four grid origins.

    Reference nuclei include the target nucleus when it is eligible, matching
    the reported analysis. A target's own CD8 expression is NOT a neighbor;
    distinct-cell neighbor identification is required upstream.
    """
    xy = np.asarray(xy, dtype=float)
    eligible, near, targets = [np.asarray(v, dtype=bool) for v in (eligible, near, targets)]
    if xy.shape != (len(eligible), 2) or not np.isfinite(xy).all() or grid_width <= 0:
        raise ValueError("Expected finite N-by-2 coordinates and a positive grid width")
    if not (len(near) == len(targets) == len(eligible)) or np.any(targets & ~eligible):
        raise ValueError("Targets must be a subset of eligible reference nuclei")
    expected = 0.0
    half = grid_width / 2
    for offset in [(0, 0), (0, half), (half, 0), (half, half)]:
        cells = np.floor((xy + offset) / grid_width).astype(np.int64)
        _, index = np.unique(cells, axis=0, return_inverse=True)
        total = np.bincount(index, weights=eligible)
        positive = np.bincount(index, weights=eligible & near)
        target_index = index[targets]
        expected += np.sum(positive[target_index] / total[target_index]) / 4
    return float(expected)


def measure_fields(frame, grid_width=256.0):
    """Summarize accepted nuclei once per field and neighbor radius."""
    ids = ["panel", "patient_id", "field", "nucleus_label", "radius_um"]
    flags = ["CD20_measurable", "source_assisted", "image_supported", "neighbor_known",
             "CD8_positive", "CD8_measurable"]
    require_columns(frame, ids + flags + ["near_CD8", "x_um", "y_um"])
    a = frame.copy()
    validate_ids(a, ids)
    if a.duplicated(ids).any():
        raise ValueError("Duplicate nucleus within a field/radius")
    if not a.panel.isin(PANELS).all():
        raise ValueError("The reported analysis accepts panel1 and panel2 only")
    if a.groupby(["panel", "field"]).patient_id.nunique().gt(1).any():
        raise ValueError("A field cannot belong to multiple patients")
    a["radius_um"] = pd.to_numeric(a.radius_um, errors="raise")
    if not np.isfinite(a.radius_um).all() or a.radius_um.le(0).any():
        raise ValueError("Radii must be positive and finite")
    for col in flags:
        a[col] = binary(a[col], col).astype(bool)
    a["near_CD8"] = binary(a.near_CD8, "near_CD8", allow_missing=True)
    if not a.neighbor_known.eq(a.near_CD8.notna()).all():
        raise ValueError("Unavailable neighborhoods must have missing near_CD8, not zero")
    if (a.image_supported & ~a.source_assisted).any():
        raise ValueError("image_supported must be a subset of source_assisted")
    if (a.CD8_positive & ~a.CD8_measurable).any():
        raise ValueError("CD8-positive nuclei must have assessable CD8")
    rows = []
    for key, g in a.groupby(["panel", "patient_id", "field", "radius_um"], sort=True):
        universe = (g.CD20_measurable | g.source_assisted).to_numpy()
        eligible = universe & g.neighbor_known.to_numpy()
        targets = eligible & g.image_supported.to_numpy()
        near = g.near_CD8.eq(1).to_numpy()
        expected = local_expected(g[["x_um", "y_um"]], eligible, near, targets, grid_width)
        rows.append(dict(zip(["panel", "patient_id", "field", "radius_um"], key),
                         n=int(targets.sum()), k=int((targets & near).sum()), expected=expected,
                         n_b=int(g.image_supported.sum()), n_eligible=int(universe.sum()),
                         n_cd8=int(g.CD8_positive.sum()), n_cd8_measurable=int(g.CD8_measurable.sum())))
    return pd.DataFrame(rows, columns=["panel", "patient_id", "field", "radius_um", *COUNTS])


def aggregate_fields(fields):
    """Pool counts across fields within patient; patients with zero targets remain."""
    keys = ["panel", "patient_id", "radius_um"]
    require_columns(fields, keys + ["field", *COUNTS])
    if fields.duplicated(keys + ["field"]).any():
        raise ValueError("Duplicate field/radius")
    data = fields.groupby(keys, as_index=False)[COUNTS].sum()
    data["observed_fraction"] = data.k / data.n.replace(0, np.nan)
    data["expected_fraction"] = data.expected / data.n.replace(0, np.nan)
    data["score"] = data.observed_fraction - data.expected_fraction
    data["cd8_abundance"] = np.log1p(10000 * data.n_cd8 / data.n_cd8_measurable.replace(0, np.nan))
    data["b_abundance"] = np.log1p(10000 * data.n_b / data.n_eligible.replace(0, np.nan))
    return data


def validate_patient_features(features):
    cols = ["panel", "patient_id", "radius_um", "n", "k", "expected", "cd8_abundance"]
    require_columns(features, cols)
    a = features.copy()
    validate_ids(a, cols[:3])
    if a.duplicated(cols[:3]).any():
        raise ValueError("Each patient/panel/radius must occur once")
    if not a.panel.isin(PANELS).all():
        raise ValueError("Only panel1 and panel2 belong to this reported analysis")
    for col in cols[2:]:
        a[col] = pd.to_numeric(a[col], errors="raise")
    for col in ["radius_um", "n", "k", "expected"]:
        if not np.isfinite(a[col]).all():
            raise ValueError(f"{col} must be finite")
    if a.radius_um.le(0).any() or a[["n", "k", "expected"]].lt(0).any().any():
        raise ValueError("Radii must be positive; counts nonnegative")
    if (a[["n", "k"]] % 1).ne(0).any().any():
        raise ValueError("n and k must be integer counts")
    if (a.k > a.n).any() or (a.expected > a.n + 1e-8).any():
        raise ValueError("Observed and expected counts cannot exceed assessable candidates")
    if np.isinf(a.cd8_abundance).any() or a.cd8_abundance.dropna().lt(0).any():
        raise ValueError("cd8_abundance must be log1p of a nonnegative rate, or missing")
    # Zero candidates mean undefined proximity, not zero enrichment.
    a["score"] = (a.k - a.expected) / a.n.replace(0, np.nan)
    return a


def prepare_data(features, clinical, adjust_b_count=False):
    features = validate_patient_features(features)
    clinical_cols = ["patient_id", "survival_months", "event", "age_years", "kps",
                     "resection_code", "mgmt_methylated"]
    require_columns(clinical, clinical_cols)
    c = clinical[clinical_cols].copy()
    validate_ids(c, ["patient_id"])
    if c.patient_id.duplicated().any():
        raise ValueError("Clinical table must contain one row per patient")
    for col in clinical_cols[1:]:
        c[col] = pd.to_numeric(c[col], errors="raise")
        if np.isinf(c[col]).any():
            raise ValueError(f"Infinite value in {col}")
    for col in ["event", "mgmt_methylated"]:
        c[col] = binary(c[col], col, allow_missing=True)
    if not c.resection_code.dropna().isin([0, 1, 2]).all():
        raise ValueError("resection_code must be 0 (biopsy), 1 (subtotal), 2 (gross total), or missing")
    if c.survival_months.dropna().le(0).any() or c.age_years.dropna().le(0).any():
        raise ValueError("Follow-up and age must be positive")
    if not c.kps.dropna().between(0, 100).all():
        raise ValueError("KPS must be between 0 and 100")
    c["age5"] = c.age_years / 5
    # Preserve missing covariates when making indicators.
    c["kps_hi"] = c.kps.gt(70).where(c.kps.notna()).astype(float)
    c["subtotal"] = c.resection_code.eq(1).where(c.resection_code.notna()).astype(float)
    c["gross"] = c.resection_code.eq(2).where(c.resection_code.notna()).astype(float)
    if not features.patient_id.isin(c.patient_id).all():
        raise ValueError("Every imaging patient must have a clinical row (missing values are allowed)")
    data = features.merge(c, on="patient_id", validate="many_to_one")
    data["x"] = data.score / .1
    covariates = list(COVARIATES)
    if adjust_b_count:
        require_columns(data, ["b_abundance"])
        data["b_abundance"] = pd.to_numeric(data.b_abundance, errors="raise")
        if np.isinf(data.b_abundance).any() or data.b_abundance.dropna().lt(0).any():
            raise ValueError("b_abundance must be a nonnegative log1p rate, or missing")
        covariates += ["b_abundance"]
    return data, covariates


def fit_complete(data, covariates):
    cols = ["survival_months", "event", "x", *covariates]
    q = data[cols].dropna().copy()
    if len(q) < 2 or q.event.sum() == 0 or any(q[c].nunique() < 2 for c in ["x", *covariates]):
        raise ValueError("Model has insufficient data or a constant predictor")
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model = CoxPHFitter(penalizer=0).fit(q, "survival_months", "event",
                                            fit_options={"precision": 1e-10, "max_steps": 500})
    r = model.summary.loc["x"]
    result = dict(n=len(q), events=int(q.event.sum()), hr=float(r["exp(coef)"]),
                  ci_low=float(r["exp(coef) lower 95%"]), ci_high=float(r["exp(coef) upper 95%"]),
                  p=float(r.p))
    if not np.isfinite(list(result.values())).all():
        raise ValueError("Non-finite model result")
    return result, model, q


def fit_panels(data, covariates, scan=False, diagnostics=False):
    """Fit separate panels, preserving the complete 30-slot radius family."""
    panels = PANELS if scan else tuple(p for p in PANELS if p in set(data.panel))
    radii = SCAN_RADII if scan else (64,)
    wanted = {(p, r) for p in panels for r in radii}
    if scan and set(data[["panel", "radius_um"]].itertuples(index=False, name=None)) != wanted:
        raise ValueError("--scan requires exactly both panels and all 15 documented radii")
    rows, coefficients, ph_rows, loo_rows = [], [], [], []
    for panel in panels:
        for radius in radii:
            g = data[(data.panel == panel) & (data.radius_um == radius)].copy()
            g = g.set_index("patient_id", verify_integrity=True)
            meta = dict(panel=panel, radius_um=radius)
            result, model, q = fit_complete(g, covariates)
            rows.append(dict(**meta, **result))
            cf = model.summary.reset_index().rename(columns={"covariate": "term"})
            coefficients.append(cf.assign(**meta))
            if diagnostics:
                ph = proportional_hazard_test(model, q, time_transform="rank").summary.reset_index()
                ph_rows.append(ph.rename(columns={"index": "term"}).assign(**meta))
                for patient_id in q.index:
                    try:
                        res, _, _ = fit_complete(q.drop(index=patient_id), covariates)
                        loo_rows.append(dict(**meta, omitted_patient_id=patient_id, status="ok", **res))
                    except (ValueError, ArithmeticError, ConvergenceWarning, ConvergenceError) as exc:
                        loo_rows.append(dict(**meta, omitted_patient_id=patient_id, status="failed", reason=str(exc)))
    results = pd.DataFrame(rows)
    if results.empty:
        raise ValueError("No 64-micrometer panel data found")
    if scan:
        assert len(results) == 30
        results["p_holm_30"] = multipletests(results.p, method="holm")[1]
    return results, pd.concat(coefficients, ignore_index=True), ph_rows, pd.DataFrame(loo_rows)
