"""Read prepared UVA training tiles and their training-set normalization."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
import zarr

from model.data.normalization import load


class TrainingTiles(Dataset):
    """Read only the training split of a panel's corrected tile store."""

    def __init__(self, path, config, normalization_path, pipeline, transform):
        group = zarr.open_group(str(path), mode="r")
        if not group.attrs.get("complete", False):
            raise ValueError("Incomplete training store")
        self.common_channel_names = config["channels"]
        if group.attrs["channels"] != self.common_channel_names:
            raise ValueError("Marker order differs from the selected UVA panel")
        path = Path(normalization_path)
        if sha256(path.read_bytes()).hexdigest() != config["normalization_sha256"]:
            raise ValueError("Normalization file differs from the selected training run")
        record, (mean, std) = load(path, self.common_channel_names)
        size = {"SCME": 16, "LTME": 64}[pipeline]
        tiles = group["tiles"]
        expected = (config["training_tiles"], len(self.common_channel_names), size, size)
        if tiles.shape != expected or tiles.dtype != np.uint8:
            raise ValueError(f"Expected uint8 training tiles of shape {expected}")
        if record["training_tiles"] != len(tiles):
            raise ValueError("Training count differs from normalization record")
        self.normalization_record = record
        self.mean = torch.as_tensor(mean, dtype=torch.float32)
        self.std = torch.as_tensor(std, dtype=torch.float32)
        self.transform = transform
        self.tiles = tiles[:]

    def __len__(self):
        return len(self.tiles)

    def __getitem__(self, index):
        image = self.transform(self.tiles[index].transpose(1, 2, 0))
        return (image - self.mean) / self.std, 0
