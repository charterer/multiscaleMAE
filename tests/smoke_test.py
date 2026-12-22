#!/usr/bin/env python3
"""Small CPU smoke test for portable LTME and SCME dataset loading."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from torchvision import transforms
import zarr

from model.data.imc_dataset_ltme import (
    CANVASDataset as LTMEDataset,
    SlidesDataset as LTMESlides,
)
from model.data.imc_dataset_scme import (
    CANVASDataset as SCMEDataset,
    SlidesDataset as SCMESlides,
)


def write_metadata(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "common_channels.txt").write_text("CD20\nCD8\n")
    pd.DataFrame({"marker": ["CD20", "CD8"], "channel": [0, 1]}).to_csv(
        root / "channels.csv", index=False
    )


def write_image(root: Path, pipeline: str) -> None:
    image = root / "image_001"
    (image / "tiles").mkdir(parents=True)
    rng = np.random.default_rng(7)
    zarr.save(str(image / "data.zarr"), rng.random((2, 96, 96), dtype=np.float32))
    if pipeline == "LTME":
        pd.DataFrame({"h": [0, 32], "w": [0, 32]}).to_csv(
            image / "tiles" / "positions_32.csv"
        )
    else:
        boundary = json.dumps([[30, 30], [31, 30], [31, 31], [30, 31]])
        pd.DataFrame({
            "h": [24, 40],
            "w": [24, 40],
            "celltype": ["B cell", "T cell"],
            "boundary": [boundary, boundary],
        }).to_csv(image / "tiles" / "positions_16.csv")


def exercise(root: Path, pipeline: str) -> None:
    write_metadata(root)
    write_image(root, pipeline)
    norm=root/"normalization.json"
    norm.write_text(json.dumps(dict(channels=["CD20","CD8"],mean=[.5,.5],std=[.2,.2])))
    transform = transforms.Compose([transforms.ToTensor(), transforms.Resize((224, 224))])
    if pipeline == "LTME":
        dataset = LTMESlides(
            root,
            normalization_path=norm,
            tile_size=32,
            transform=transform,
            dataset_class=LTMEDataset,
        )
    else:
        dataset = SCMESlides(
            root,
            normalization_path=norm,
            tile_size=16,
            transform=transform,
            dataset_class=SCMEDataset,
        )
    image, label = dataset[0]
    assert image.shape == (2, 224, 224), image.shape
    assert label == "image_001", label
    assert np.isfinite(np.asarray(image)).all()


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="multiscalemae_smoke_") as temp:
        base = Path(temp)
        exercise(base / "ltme", "LTME")
        exercise(base / "scme", "SCME")
    print("LTME and SCME dataset smoke tests passed")


if __name__ == "__main__":
    main()
