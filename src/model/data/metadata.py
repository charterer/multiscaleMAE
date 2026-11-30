"""Portable channel-metadata and normalization helpers for image datasets."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def resolve_metadata_path(
    data_root: str | Path,
    explicit_path: str | Path | None,
    candidates: tuple[str, ...],
) -> Path:
    if explicit_path:
        path = Path(explicit_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        return path
    root = Path(data_root).expanduser().resolve()
    for directory in (root, root.parent):
        for name in candidates:
            path = directory / name
            if path.is_file():
                return path
    searched = ", ".join(str(root / name) for name in candidates)
    raise FileNotFoundError(
        f"Channel metadata was not found. Pass an explicit path; searched {searched}"
    )


def load_channel_names(path: str | Path) -> list[str]:
    names = [line.strip() for line in Path(path).read_text().splitlines() if line.strip()]
    if not names:
        raise ValueError(f"No channel names found in {path}")
    if len(set(names)) != len(names):
        raise ValueError(f"Duplicate channel names found in {path}")
    return names


def load_channel_indices(path: str | Path, names: list[str]) -> list[int]:
    frame = pd.read_csv(path)
    required = {"marker", "channel"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    if frame["marker"].isna().any() or frame["marker"].duplicated().any():
        raise ValueError("Marker names must be present and unique")
    values = pd.to_numeric(frame["channel"], errors="raise").to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any() or (values != np.floor(values)).any():
        raise ValueError("Channel indices must be finite non-negative integers")
    mapping = dict(zip(frame["marker"].astype(str), values.astype(int)))
    absent = [name for name in names if name not in mapping]
    if absent:
        raise ValueError(f"Markers absent from {path}: {absent}")
    indices = [mapping[name] for name in names]
    if len(set(indices)) != len(indices):
        raise ValueError("Selected markers must map to distinct channels")
    if min(indices) < 0:
        raise ValueError("Channel indices must be zero based and non-negative")
    return indices


def safe_standard_deviation(values: np.ndarray) -> np.ndarray:
    """Replace non-finite and zero standard deviations with one."""
    values = np.asarray(values, dtype=float)
    return np.where(np.isfinite(values) & (values > 0), values, 1.0)
