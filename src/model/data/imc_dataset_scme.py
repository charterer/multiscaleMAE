"""SCME dataset loader for cell-centered multiplex-image tiles."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch.utils.data as data
import zarr

from model.data.metadata import (
    load_channel_indices,
    load_channel_names,
    resolve_metadata_path,
    safe_standard_deviation,
)
from model.data.slide_dataset_scme import SlideDataset


class NPYDataset(SlideDataset):
    def __init__(self, root_path=None, tile_size=None, transform=None, lazy=True):
        super().__init__(root_path, tile_size, transform)
        self.slide = self.read_slide(root_path, lazy)

    def read_slide(self, file_path, lazy=True):
        numpy_path = Path(file_path) / "data" / "core.npy"
        return np.load(
            numpy_path,
            mmap_mode="r" if lazy else None,
            allow_pickle=False,
        )

    def read_region(self, pos_x, pos_y, width, height):
        region = self.slide[
            :, int(pos_x):int(pos_x + width), int(pos_y):int(pos_y + height)
        ].copy()
        return np.moveaxis(region, 0, -1).swapaxes(0, 1)

    def get_slide_dimensions(self):
        return self.slide.shape[1:3]


class ZarrDataset(NPYDataset):
    def read_slide(self, file_path, lazy=True):
        return zarr.open(str(Path(file_path) / "data.zarr"), mode="r")


class CANVASDataset(ZarrDataset):
    def __init__(
        self,
        root_path,
        tile_size,
        common_channel_names,
        transform=None,
        lazy=True,
        channel_map_path=None,
    ):
        super().__init__(root_path, tile_size, transform, lazy)
        self.common_channel_names = common_channel_names
        self.channel_idx = load_channel_indices(
            channel_map_path, common_channel_names
        )

    def __getitem__(self, index):
        image, _, _, _, _ = super().__getitem__(index)
        image = image[self.channel_idx, :, :]
        return image, Path(self.root_path).name


class CANVASDatasetWithLocation(CANVASDataset):
    def __getitem__(self, index):
        image, sample_label = super().__getitem__(index)
        return image, (
            sample_label,
            self.tile_pos[index],
            self.celltypes[index],
            self.boundary[index],
        )


class SlidesDataset(data.Dataset):
    """Concatenate all preprocessed SCME images under one data root."""

    def __init__(
        self,
        slides_root_path=None,
        tile_size=None,
        transform=None,
        dataset_class=None,
        use_normalization=True,
        channel_names_path=None,
        channel_map_path=None,
    ):
        self.slides_root_path = Path(slides_root_path).expanduser().resolve()
        self.tile_size = tile_size
        self.transform = transform
        self.use_normalization = use_normalization
        self.channel_names_path = resolve_metadata_path(
            self.slides_root_path,
            channel_names_path,
            ("common_channels.txt", "channels.txt"),
        )
        self.channel_map_path = resolve_metadata_path(
            self.slides_root_path, channel_map_path, ("channels.csv",)
        )
        self.common_channel_names = load_channel_names(self.channel_names_path)
        slide_ids = self.get_slide_paths()
        if not slide_ids:
            raise FileNotFoundError(
                f"No image directories containing data.zarr in {self.slides_root_path}"
            )
        self.slides_dict, self.lengths = self.get_slides(
            slide_ids, dataset_class
        )
        self.mean = None
        self.std = None
        if self.use_normalization:
            self.mean, self.std = self.get_normalization_stats()

    def _locate(self, index):
        if index < 0:
            index += len(self)
        for slide_index, slide in enumerate(self.slides_dict.values()):
            if index < self.lengths[slide_index]:
                return slide, index
            index -= self.lengths[slide_index]
        raise IndexError(index)

    def __getitem__(self, index):
        slide, local_index = self._locate(index)
        image, label = slide[local_index]
        if self.use_normalization and self.mean is not None:
            image = (image - self.mean) / self.std
        return image, label

    def __len__(self):
        return sum(self.lengths)

    def get_slide_paths(self):
        return sorted(
            path.name for path in self.slides_root_path.iterdir()
            if path.is_dir() and not path.name.startswith(".")
            and (path / "data.zarr").exists()
        )

    def get_slides(self, slide_ids, dataset_class):
        if dataset_class is None:
            raise ValueError("dataset_class is required")
        slides = {}
        lengths = []
        for slide_id in slide_ids:
            slide = dataset_class(
                self.slides_root_path / slide_id,
                self.tile_size,
                self.common_channel_names,
                self.transform,
                channel_map_path=self.channel_map_path,
            )
            slides[slide_id] = slide
            lengths.append(len(slide))
        return slides, lengths

    def get_normalization_stats(self):
        stats_path = self.slides_root_path / "stats"
        mean_path = stats_path / "mean.npy"
        std_path = stats_path / "std.npy"
        if mean_path.is_file() and std_path.is_file():
            mean = np.load(mean_path)
            std = np.load(std_path)
        else:
            channel_count = len(self.common_channel_names)
            mean_sum = np.zeros(channel_count, dtype=float)
            std_sum = np.zeros(channel_count, dtype=float)
            counts = np.zeros(channel_count, dtype=float)
            rng = np.random.default_rng(42)
            sample_size = min(1000, len(self))
            indices = rng.choice(len(self), size=sample_size, replace=False)
            for index in indices:
                slide, local_index = self._locate(int(index))
                image, _ = slide[local_index]
                channel_means = np.asarray(image.mean(axis=(1, 2)), dtype=float)
                channel_stds = np.asarray(image.std(axis=(1, 2)), dtype=float)
                usable = np.isfinite(channel_means) & np.isfinite(channel_stds)
                usable &= (channel_means != 0) | (channel_stds != 0)
                mean_sum[usable] += channel_means[usable]
                std_sum[usable] += channel_stds[usable]
                counts[usable] += 1
            mean = np.divide(mean_sum, counts, out=np.zeros_like(mean_sum), where=counts > 0)
            std = np.divide(std_sum, counts, out=np.ones_like(std_sum), where=counts > 0)
            mean = mean[:, None, None]
            std = safe_standard_deviation(std)[:, None, None]
            stats_path.mkdir(parents=True, exist_ok=True)
            np.save(mean_path, mean)
            np.save(std_path, std)
        expected = (len(self.common_channel_names), 1, 1)
        if mean.shape != expected or std.shape != expected:
            raise ValueError(
                f"Normalization arrays must have shape {expected}; got {mean.shape} and {std.shape}"
            )
        return mean, safe_standard_deviation(std)
