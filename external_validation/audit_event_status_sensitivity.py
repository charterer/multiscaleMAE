#!/usr/bin/env python3
"""Test the external model against the one uncertain complete-case event status."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from analyze_cd20_cd8_spatial_survival import fit_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--subject-id", default="M062")
    args = parser.parse_args()

    frame = pd.read_csv(args.input, dtype={"subject_id": str})
    if int(frame["subject_id"].eq(args.subject_id).sum()) != 1:
        raise ValueError(f"Expected one row for {args.subject_id}")

    as_event = frame.copy()
    as_event.loc[as_event["subject_id"].eq(args.subject_id), "event"] = 1
    excluded = frame.loc[~frame["subject_id"].eq(args.subject_id)].copy()
    output = {
        "as_released_censored": fit_model(frame)[0],
        f"{args.subject_id}_as_event": fit_model(as_event)[0],
        f"{args.subject_id}_excluded": fit_model(excluded)[0],
    }
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
