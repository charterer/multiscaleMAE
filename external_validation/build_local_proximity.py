#!/usr/bin/env python3
"""Build local proximity scores from frozen, accepted nucleus measurements."""
import argparse
import hashlib
import json
from pathlib import Path
import pandas as pd
from local_proximity import measure_fields, aggregate_fields


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--measurements", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--grid-width", type=float, default=256.0)
    args = p.parse_args()
    inputs = pd.read_csv(args.measurements, dtype={"patient_id": str, "field": str, "nucleus_label": str})
    fields = measure_fields(inputs, args.grid_width)
    patients = aggregate_fields(fields)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fields.to_csv(args.output_dir / "field_counts.csv", index=False)
    patients.to_csv(args.output_dir / "patient_features.csv", index=False)
    (args.output_dir / "measurement_provenance.json").write_text(json.dumps({
        "input_sha256": hashlib.sha256(args.measurements.read_bytes()).hexdigest(),
        "grid_width_um": args.grid_width,
        "grid_shifts": [[0, 0], [0, args.grid_width/2], [args.grid_width/2, 0], [args.grid_width/2]*2],
        "field_radius_rows": len(fields), "patient_radius_rows": len(patients),
        "pooling": "sum counts across retained fields within each patient and panel",
        "cell_calling": "frozen upstream input; no classification or cleanup performed here"
    }, indent=2) + "\n")
    print(f"Wrote {len(fields)} field/radius rows and {len(patients)} patient/radius rows")


if __name__ == "__main__":
    main()
