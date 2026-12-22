# UVA B-cell proximity and survival

This folder contains the November 2026 revision's **panel-specific local
proximity analysis**. The older 16-µm cross-panel model is retained for
historical reproduction and is not the current manuscript result.

## What the current score measures

Within each retained field, determine which accepted B-cell candidates have a
**distinct** CD8-positive cell within 64 µm. For each candidate, estimate the
background proportion of eligible nuclei with such a neighbor in the same
256 × 256 µm square. Average four grid placements, offset by (0,0), (0,128),
(128,0) and (128,128) µm. Pool counts within each patient and panel:

```
score = (observed near-CD8 candidates - expected near-CD8 candidates)
        / assessable candidates
```

A score of 0.10 means 10 percentage points more candidates have a CD8-positive
neighbor than expected locally. It is not a CD8 cell count or marker brightness.
Patients, not fields or cells, are the statistical units. Zero assessable
candidates give an undefined score, not zero enrichment.

Reference nuclei have an assessable neighborhood and either measurable CD20
or membership in the frozen source-assisted candidate set. Eligible candidate
nuclei are included in the reference set, matching the reported calculation.
A cell's own CD8 expression never counts as a distinct neighbor.

## Scope and provenance

Inputs are **frozen nucleus measurements and candidate calls** from the
accepted processed images. This release does not reimplement spectral unmixing,
artifact adjudication or candidate classification. Supplementary Methods and
Supplementary Figure 16 describe those procedures and their limitations. The
current image-supported calls differ from the historical count-matched calls.

The reported panels contain 2,374 fields, with 72 excluded and 2,302 retained.
There are 8,022 accepted candidates in panel 1 and 14,083 in panel 2 before
radius-specific availability and clinical exclusions. The 64-µm adjusted
models include 60 and 59 overlapping patients in separately stained sections.
They are not two independent validation cohorts. TLS is excluded from this
reported comparison; its exclusion does not reduce historical correction
families for other analyses.

Direct proximity does not use an encoder. In the final manuscript, both SCME
and LTME models were trained from scratch on cleaned tissue. None of the 20
panel-1/panel-2 B-cell SCME clusters had a nominal survival association
(all primary p values at least 0.11). The commands below reproduce the
proximity analysis; they do not rerun those separate training and cluster
survival analyses. Earlier frozen-encoder results remain historical.

## Install and test

```bash
conda env create -f external_validation/environment.yml
conda activate multiscalemae-validation
python tests/local_proximity_test.py
```

Synthetic tests cover the spatial expectation, field isolation, missingness,
zero-candidate patients, effect units, complete correction family and an
independent Efron Cox implementation. No patient data are needed for tests.

## Build scores from accepted measurements

The input CSV has one row per retained nucleus and radius. Include **all
reference nuclei**, not just B-cell candidates.

| Column | Meaning |
| --- | --- |
| `panel, patient_id, field, nucleus_label, radius_um` | Unique row key; panel is `panel1` or `panel2` |
| `x_um, y_um` | Coordinates on the 1-µm analysis grid |
| `CD20_measurable` | Availability under frozen field/pixel checks |
| `source_assisted` | Frozen broader candidate membership |
| `image_supported` | Frozen primary candidate membership; a subset of source-assisted |
| `neighbor_known` | CD8-neighbor status is evaluable at this radius |
| `near_CD8` | 1 for a distinct CD8-positive neighbor, 0 for assessable absence, blank if unknown |
| `CD8_positive, CD8_measurable` | Frozen CD8 call and availability |

Boolean columns accept 0/1 or true/false. Do not turn unavailable measurements
into negative calls. The upstream radius rule requires the field edge to be
at least the radius away, and either a detected distinct CD8 neighbor within
that radius or no unavailable CD8 area/nucleus within it. Grid coordinates were
`(native_center + 0.5) * resized_dimension / native_dimension`. Neighbor
distances and availability use calibrated upstream measurements, not display
pixels.

```bash
python external_validation/build_local_proximity.py \
  --measurements /path/to/accepted_nucleus_measurements.csv \
  --output-dir outputs/current_uva_scores
```

This writes field counts, patient features and input hashes without accessing
survival. For large inputs, process disjoint fields separately, concatenate
the field-count tables, and call `aggregate_fields` across all fields per
patient. Do not average scores from separate processing batches.

## Fit the reported model

Alternatively start with a compact patient-feature CSV:

`panel, patient_id, radius_um, n, k, expected, cd8_abundance`

- `n`: assessable candidate count.
- `k`: observed count with a distinct CD8-positive neighbor.
- `expected`: summed local expected count, potentially fractional.
- `cd8_abundance`: `log1p(10000 * CD8_positive_count / CD8_measurable_count)`,
  pooling counts over all retained fields in that patient/panel.

The separate clinical CSV has one row per patient:

`patient_id, survival_months, event, age_years, kps, resection_code, mgmt_methylated`

`event` is 1 for an observed survival endpoint and 0 for censoring. Resection
codes are 0 biopsy, 1 subtotal and 2 gross total. MGMT is 0 unmethylated or 1
methylated. Missing covariates remain missing, including when indicators are
created. Original preparation retained one record with uncertain vital status
as censored at supplied follow-up and examined alternatives separately. Do not
infer endpoint status from survival time or blanket-fill unknown statuses.

```bash
python external_validation/analyze_local_proximity.py \
  --features /path/to/patient_features.csv \
  --clinical /path/to/clinical.csv \
  --output-dir outputs/current_uva_64um \
  --diagnostics \
  --expected external_validation/source_data/expected_local_proximity_64um.csv
```

Models use continuous score per 10 percentage points, age per five years,
KPS >70 versus ≤70, subtotal/gross-total indicators, MGMT and overall CD8
abundance. They use unpenalized Cox regression, Efron ties, two-sided Wald p
values and 95% CIs. Each panel uses its complete cases. Outputs include all
coefficients, estimates, software/input provenance and optional rank PH tests
and leave-one-patient-out refits. Keep individual-record diagnostic outputs in
the authorized analysis environment.

For additional B-cell abundance adjustment, include `b_abundance` as
`log1p(10000 * candidate_count / eligible_nuclei_count)` and add
`--adjust-b-count`. Do not use the primary expected-results file for that
sensitivity model.

## Full distance correction

The exploratory family includes both panels at 16, 32, 48, 64, 80, 96, 128,
160, 192, 224, 256, 320, 384, 448 and 512 µm: 30 estimable comparisons.
Larger attempted radii lacked sufficient available tissue; their coverage
limitations are reported in the manuscript, not treated as successful tests.

```bash
python external_validation/analyze_local_proximity.py \
  --features /path/to/all_15_radii_patient_features.csv \
  --clinical /path/to/clinical.csv \
  --output-dir outputs/current_uva_scan \
  --scan \
  --expected external_validation/source_data/expected_local_proximity_scan.csv
```

The command requires the complete documented family and stops on a failed
fit rather than silently reducing the correction denominator. For panel 1,
Holm-adjusted p values are approximately 0.0511 at 64 µm, 0.00981 at 80 µm
and 0.0539 at 96 µm. The 64-µm result is not significant at 0.05 after this
correction. These are exploratory associations, not proof of a mechanism or
independent validation of a selected cluster.

## Data access

No new individual-level inputs are distributed. Obtain UVA data and accepted
measurements under the applicable data-use arrangement. The manuscript's
Source Data provide aggregate results; forest-plot estimates cannot reconstruct
an individual-level Cox model. The expected-results CSVs here contain only
aggregate model estimates. Synthetic tests run without patient data.

## Historical August 2026 analysis

This command reproduces an **older, different** 16-µm cross-panel model:

```bash
python external_validation/analyze_cd20_cd8_spatial_survival.py \
  --input external_validation/source_data/cd20_cd8_spatial_survival_input.csv \
  --output-dir outputs/historical_uva_august_2026 \
  --expected external_validation/source_data/expected_cd20_cd8_spatial_result.json
```

Its candidate ranking, pooled exposure and covariates differ from the current
analysis. The old table cannot reproduce the revision's results.
`audit_event_status_sensitivity.py` and the original
`tests/cd20_cd8_spatial_survival_smoke_test.py` also refer to that historical
model.
