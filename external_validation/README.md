# B cell proximity to CD8-positive cells in UVA glioblastoma sections

These scripts calculate the proximity measure in Fig. 8b, fit the survival
models in Fig. 8d and repeat the analysis at the distances in Supplementary
Fig. 14. Run commands from the repository root.

## Proximity score

For each B cell candidate, we asked whether a **distinct** CD8-positive
cell lay within 64 µm. To estimate how often that would occur locally, we
calculated the fraction of eligible nuclei with such a neighbor in the same
256 × 256 µm square. We averaged four grid placements with offsets of
(0, 0), (0, 128), (128, 0) and (128, 128) µm. We then pooled counts by
patient separately for each panel.

```
score = (observed count − sum of local expected probabilities) / assessable candidates
```

A score of 0.10 means the observed percentage exceeds the local expectation
by ten percentage points. A patient with no assessable candidates has a
missing score.

Reference nuclei must have an assessable neighborhood and either measurable
CD20 or membership in the broader candidate set. Eligible candidate nuclei
are included among the reference nuclei. CD8 staining on the candidate
itself does not count as a neighbor.

## Study population

The inputs are measurements from accepted fields after staining correction
and candidate identification. See the Supplementary Methods and Supplementary
Fig. 16 for these steps. Of 2,374 fields, 2,302 were retained. There were
8,022 candidates in panel 1 and 14,083 in panel 2 before applying the distance
and clinical eligibility criteria. The adjusted 64 µm models used 60 patients
in panel 1 and 59 in panel 2. Many patients contributed to both panels.
The smaller TLS panel was excluded from this comparison.

The proximity score depends on staining and position. Training the image
models is a separate analysis. See the [training instructions](../README.md#uva-training)
for the four panel and scale combinations. None of the 20 SCME clusters
had an adjusted survival association at nominal p < 0.05.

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

The input CSV has one row per retained nucleus and radius. Include all
reference nuclei as well as the candidate calls.

| Column | Meaning |
| --- | --- |
| `panel, patient_id, field, nucleus_label, radius_um` | Unique row key. Panel is `panel1` or `panel2` |
| `x_um, y_um` | Coordinates on the 1-µm analysis grid |
| `CD20_measurable` | Availability under frozen field/pixel checks |
| `source_assisted` | Membership in the broader candidate set |
| `image_supported` | Image-supported candidate, a subset of the broader set |
| `neighbor_known` | CD8-neighbor status is evaluable at this radius |
| `near_CD8` | 1 for a distinct CD8-positive neighbor, 0 for assessable absence, blank if unknown |
| `CD8_positive, CD8_measurable` | Frozen CD8 call and availability |

Boolean columns accept 0/1 or true/false. Do not turn unavailable measurements
into negative calls. The field edge must be
at least one radius away. Within that radius the candidate needs either a
distinct CD8-positive neighbor or complete CD8 coverage to count as assessable. Grid coordinates were
`(native_center + 0.5) * resized_dimension / native_dimension`. Neighbor
distances and availability use calibrated upstream measurements, not display
pixels.

```bash
python external_validation/build_local_proximity.py \
  --measurements /path/to/accepted_nucleus_measurements.csv \
  --output-dir outputs/uva_scores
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
  --output-dir outputs/uva_64um \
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
At larger radii fewer candidates had a fully visible neighborhood.
Supplementary Fig. 14 reports the drop in coverage through 512 µm.

```bash
python external_validation/analyze_local_proximity.py \
  --features /path/to/all_15_radii_patient_features.csv \
  --clinical /path/to/clinical.csv \
  --output-dir outputs/uva_scan \
  --scan \
  --expected external_validation/source_data/expected_local_proximity_scan.csv
```

All 30 models must fit for the correction to run. For panel 1,
Holm-adjusted p values are approximately 0.0511 at 64 µm, 0.00981 at 80 µm
and 0.0539 at 96 µm. The 64-µm result is not significant at 0.05 after this
correction. The distance analysis was exploratory.

## Data access

The [reference tables](source_data/README.md) contain the aggregate model
estimates. The paper's Source Data include the plotted patient percentages
and imaging summaries. Fitting the adjusted UVA models also requires
clinical records and linked imaging features from the original investigators.

## Earlier 16 µm analysis

The earlier pooled analysis used a different candidate definition, exposure
and covariates. The following command requires the corresponding authorized
input table. It cannot reproduce Fig. 8d.

```bash
python external_validation/analyze_cd20_cd8_spatial_survival.py \
  --input /path/to/pooled_features.csv \
  --output-dir outputs/pooled_16um \
  --expected external_validation/source_data/expected_cd20_cd8_spatial_result.json
```

The input contains one row per subject with a study code (`subject_id`),
follow-up (`survival_months`), endpoint indicator (`event`), `age_years`,
`sex_female`, `mgmt_methylated` and three standardized imaging measurements.
These were the fraction of selected candidates near CD8-positive cells
(`candidate_near_fraction_consensus_z`), the total candidate fraction
(`candidate_fraction_z_consensus_z`) and the CD8-positive fraction
(`cd8_fraction_z_consensus_z`).

Two source records lacked endpoint status. One entered the pooled complete-case
model as censored. Treating that record as an event or excluding it gave hazard
ratios of 0.61 and 0.62, respectively. To repeat the check, supply the input
file and the relevant study code to `audit_event_status_sensitivity.py` using
`--input` and `--subject-id`. The synthetic test for this model is
`tests/cd20_cd8_spatial_survival_smoke_test.py`.
