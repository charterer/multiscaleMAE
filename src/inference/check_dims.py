#!/usr/bin/env python3
"""Report shapes and dtypes for NumPy arrays in an embedding directory."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    files = sorted(args.path.glob("*.npy"))
    if not files:
        raise FileNotFoundError(f"No .npy files in {args.path}")
    for path in files:
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        print(f"{path.name}\tshape={array.shape}\tdtype={array.dtype}")


if __name__ == "__main__":
    main()
