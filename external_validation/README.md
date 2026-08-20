# Independent Mauldin et al. validation

This directory contains the compact workflow used to test whether the spatial
pattern associated with Karimi L2 transfers to the independent Mauldin et al.
multiplex-immunofluorescence cohort.

The analysis has two separable stages:

1. `fit_l2_signature.py` trains a four-marker classifier of Karimi L2 tiles
   using patient-grouped cross-validation, then applies the frozen classifier to
   the shared Mauldin et al. markers. CD20, survival, and clinical variables are
   not model features. The primary spatial fraction is inherited from the
   prevalence of L2 in Karimi rather than selected against Mauldin et al.
   survival.
2. `analyze_context_survival.py` fits the joint Cox model used in the manuscript
   and repeats it at nearby spatial fractions. The two exposures are the
   patient-level burden of CD20-high cells inside and outside signature-high
   regions. Their coefficient difference tests whether location modifies the
   survival association.

The raw Mauldin et al. images are not redistributed. The deidentified table in
`source_data/context_survival_input.csv` is sufficient to reproduce the survival
models and cutoff sensitivity reported with the manuscript.

## Reproduce the reported survival results

Create the small statistical environment once, then run from the repository
root:

```bash
conda env create -f external_validation/environment.yml
conda activate multiscalemae-validation
python external_validation/analyze_context_survival.py \
  --input external_validation/source_data/context_survival_input.csv \
  --output-dir outputs/external_validation \
  --expected external_validation/source_data/expected_primary_result.json
```

The command writes:

- `context_fraction_models.csv`: coefficient estimates, 95% confidence
  intervals, two-sided p values, and proportional-hazards diagnostics;
- `context_fraction_sensitivity.png`: the contextual HR ratio at each tested
  fraction and under each clinical adjustment;
- `reproduction_summary.json`: input checksum and exact primary-result checks.

The primary spatial fraction is 4.4600939%, equal to the source-cohort L2
prevalence. The additional fractions (2.5%, 3.5%, 5.5%, and 6.5%) were fixed
before their results were inspected. This was a post-signal robustness analysis,
not a preregistration.

## Refit and transfer the spatial signature

Prepare two Parquet files with these columns:

| Table | Required columns |
|---|---|
| Karimi source tiles | `patient_id`, `roi_id`, `tile_id`, `is_l2`, `rank_cd8`, `rank_cd4`, `rank_dna`, `rank_endothelial` |
| Mauldin et al. target tiles | `patient_id`, `roi_id`, `tile_id`, `rank_cd8`, `rank_cd4`, `rank_dna`, `rank_endothelial` |

Marker values are within-image percentile ranks. `rank_endothelial` maps CD31
in Karimi to CD34 in Mauldin et al.; `rank_dna` maps DNA1 to DAPI. Then run:

```bash
python external_validation/fit_l2_signature.py \
  --source-tiles /path/to/karimi_tiles.parquet \
  --target-tiles /path/to/mauldin_tiles.parquet \
  --output-dir outputs/signature_transfer
```

This writes grouped out-of-fold source predictions, frozen model parameters,
and target tile scores/ranks. The script deliberately refuses feature names
containing `CD20`, `survival`, `event`, or `outcome`.

## Spatial robustness analyses

`analyze_spatial_robustness.py` implements the 2,000-sample patient bootstrap,
1,000 within-image random-niche test, and continuous-context analysis reported
in the supplement. It accepts four portable tables:

- a clinical CSV with `subject_id`, survival, age, sex, and MGMT;
- a tile Parquet file with `subject_id`, `roi_id`, `tile_id`, and
  `signature_rank`;
- a cell Parquet file mapping CD20-high state assignments to those tiles; and
- an ROI-total CSV supplying the number of tissue-eligible cells used as the
  denominator.

Run `python external_validation/analyze_spatial_robustness.py --help` for the
complete command. Tile- and cell-level Mauldin et al. tables are not
redistributed because the images were supplied directly by the original
investigators, but the full analysis code and the patient-level values
underlying the reported Cox models are included.

## Statistical interpretation

For each patient and spatial fraction, inside and outside burdens are
standardized separately across patients. Both are included in one Cox model.
The reported contextual HR ratio is:

```text
exp(beta_inside - beta_outside)
```

A ratio below one means that the CD20-high burden is more protective (or less
harmful) inside signature-high regions than outside them. It is not a direct
comparison of patients with versus without B cells, and the analysis does not
claim that B cells themselves create the spatial context.
