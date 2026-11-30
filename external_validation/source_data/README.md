# Aggregate current results and historical inputs

`expected_local_proximity_64um.csv` contains the two aggregate estimates for the
current 64-µm proximity score. `expected_local_proximity_scan.csv` contains the
30 aggregate panel/distance estimates and their Holm-adjusted p values.
These contain no patient-level rows. They are reference outputs, not model inputs.

The other files in this directory belong to the **historical August 2026
16-µm cross-panel analysis**. They do not encode the current cell calls, local
expectation, panel-specific predictors or adjustment set. See the parent README
for current input schemas and for instructions to reproduce the historical result.

## Historical source table

`cd20_cd8_spatial_survival_input.csv` contains the deidentified patient-level
values used in the cross-panel Mauldin et al. Cox model. Subject labels were
replaced with sequential `M###` identifiers. Each subject appears once.

`expected_cd20_cd8_spatial_result.json` records the historical August 2026 estimate and is
used as a machine-readable regression test by
`analyze_cd20_cd8_spatial_survival.py`.

Column definitions:

- `candidate_near_fraction_consensus_z`: standardized cross-panel fraction of
  selected CD20+ cells within 16 µm of a CD8+ cell.
- `candidate_fraction_z_consensus_z`: standardized cross-panel total burden of
  selected CD20+ cells.
- `cd8_fraction_z_consensus_z`: standardized cross-panel total CD8-positive
  cell fraction.
- `event`: 1 = observed survival endpoint and 0 = censored.
- `tls_present`: reported tertiary lymphoid structure status; supplied for the
  historical sensitivity analyses but not used in the primary model.

The original clinical workbook contained two blank event-status values, which
are encoded as censored in this derived table. Only one of those records
(`M062`) enters the historical complete-case model. Treating `M062` as an event or
excluding it leaves the association significant (HR 0.61, p = 0.019 and HR
0.62, p = 0.025, respectively). This can be checked with:

```bash
python external_validation/audit_event_status_sensitivity.py \
  --input external_validation/source_data/cd20_cd8_spatial_survival_input.csv
```
