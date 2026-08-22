# External-validation source data

`cd20_cd8_spatial_survival_input.csv` contains the deidentified patient-level
values used in the cross-panel Mauldin et al. Cox model. Subject labels were
replaced with sequential `M###` identifiers. Each subject appears once.

`expected_cd20_cd8_spatial_result.json` records the manuscript estimate and is
used as a machine-readable regression test by
`analyze_cd20_cd8_spatial_survival.py`.

Column definitions:

- `candidate_near_fraction_consensus_z`: standardized cross-panel fraction of
  CD20-localized cells within 16 µm of a CD8-positive cell.
- `candidate_fraction_z_consensus_z`: standardized cross-panel total burden of
  CD20-localized cells.
- `cd8_fraction_z_consensus_z`: standardized cross-panel total CD8-positive
  cell burden.
- `event`: 1 = death and 0 = censored.
- `tls_present`: reported tertiary lymphoid structure status; supplied for the
  manuscript sensitivity analyses but not used in the primary model.
