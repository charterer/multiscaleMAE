# Reference estimates for the UVA analyses

The CSV files contain aggregate Cox model results. Each row corresponds to
one panel and one distance. The hazard ratio is for a ten percentage point
increase in observed minus locally expected proximity.

- `expected_local_proximity_64um.csv` contains the two estimates in Fig. 8d.
- `expected_local_proximity_scan.csv` contains 15 distances per panel and
  Holm-adjusted p values across all 30 comparisons.

Use the `--expected` option in the [analysis guide](../README.md) to compare
a new run against these results. Fitting the models requires the individual
imaging features and clinical records obtained through the study investigators.

The JSON file `expected_cd20_cd8_spatial_result.json` contains the estimate
for the earlier 16 µm analysis that pooled both panels. It uses a different
exposure and adjustment set. It is included for comparison with that earlier
model only.
