# Independent Mauldin et al. validation

This directory reproduces the patient-level survival model used to validate the
CD20/CD8 spatial finding in an independent multiplex-immunofluorescence cohort
of 77 patients with IDH-wild-type glioblastoma.

The image analysis was deliberately separated from the outcome analysis. In
each of two antibody panels, tissue-eligible nuclei were ranked by the CD20
staining around them. The number retained per patient was fixed from the CD20
density and classified tissue area reported by the original investigators.
Relative CD20-high and CD20-low states were defined at the median CD20 value
within each panel without using CD8, position, clinical variables, or survival.
CD8+ cells were called independently, and the primary spatial measurement was
the fraction of selected CD20+ cells within 16 µm of a CD8+ cell.

The two panel-specific spatial measurements were standardized and averaged to
form the cross-panel exposure. The Cox model adjusts for age, sex, MGMT, the
overall fraction of selected CD20+ cells, and the overall fraction of CD8+
cells. The raw images supplied by the original investigators are not
redistributed; the deidentified patient-level table needed to reproduce the
reported survival estimate is included. The source-data README also documents
a sensitivity analysis for the uncertain event status in one complete-case
record.

## Reproduce the reported model

From the repository root:

```bash
conda env create -f external_validation/environment.yml
conda activate multiscalemae-validation
python external_validation/analyze_cd20_cd8_spatial_survival.py \
  --input external_validation/source_data/cd20_cd8_spatial_survival_input.csv \
  --output-dir outputs/external_validation \
  --expected external_validation/source_data/expected_cd20_cd8_spatial_result.json
```

The command writes the full Cox coefficient table and a JSON summary containing
the input checksum, sample and event counts, hazard ratio, 95% confidence
interval, two-sided p value, concordance index, proportional-hazards diagnostic,
and machine-readable checks against the manuscript result.

The public table begins with all 77 subjects. The adjusted model uses the 60
subjects with complete age, sex, and MGMT data, matching the manuscript.

## Interpretation

A hazard ratio below one for `candidate_near_fraction_consensus_z` means that
patients with a larger fraction of local CD20/CD8 neighborhoods had longer
survival after accounting for the overall fractions of both cell populations
and the listed clinical variables. This is a spatial association and does not
show that B cells activate CD8+ T cells.
