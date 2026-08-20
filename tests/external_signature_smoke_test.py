#!/usr/bin/env python3
"""Synthetic smoke test for the cross-cohort signature-transfer command."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd


FEATURES = ["rank_cd8", "rank_cd4", "rank_dna", "rank_endothelial"]


def make_source(rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for patient in range(10):
        for tile in range(20):
            is_l2 = int(tile < 5)
            shift = 0.25 if is_l2 else -0.25
            values = rng.normal(0.5 + shift, 0.08, size=4).clip(0, 1)
            rows.append({
                "patient_id": f"S{patient:02d}",
                "roi_id": f"S{patient:02d}_R1",
                "tile_id": tile,
                "is_l2": is_l2,
                **dict(zip(FEATURES, values)),
            })
    return pd.DataFrame(rows)


def make_target(rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for patient in range(4):
        for tile in range(30):
            values = rng.uniform(0, 1, size=4)
            rows.append({
                "patient_id": f"T{patient:02d}",
                "roi_id": f"T{patient:02d}_R1",
                "tile_id": tile,
                **dict(zip(FEATURES, values)),
            })
    return pd.DataFrame(rows)


def main() -> None:
    repository = Path(__file__).resolve().parents[1]
    rng = np.random.default_rng(11)
    with tempfile.TemporaryDirectory(prefix="signature_transfer_smoke_") as temp:
        temp = Path(temp)
        source_path = temp / "source.parquet"
        target_path = temp / "target.parquet"
        output = temp / "output"
        make_source(rng).to_parquet(source_path, index=False)
        make_target(rng).to_parquet(target_path, index=False)
        subprocess.run([
            sys.executable,
            str(repository / "external_validation" / "fit_l2_signature.py"),
            "--source-tiles", str(source_path),
            "--target-tiles", str(target_path),
            "--output-dir", str(output),
        ], check=True, stdout=subprocess.DEVNULL)
        metadata = json.loads((output / "frozen_signature.json").read_text())
        assert metadata["cd20_used"] is False
        assert metadata["survival_or_outcome_used"] is False
        assert np.isclose(metadata["source_l2_prevalence"], 0.25)
        target = pd.read_parquet(output / "target_signature_scores.parquet")
        assert len(target) == 120
        assert target["l2_signature_rank_within_roi"].between(0, 1).all()
    print("Cross-cohort signature-transfer smoke test passed")


if __name__ == "__main__":
    main()
