"""Regression tests for the generic trainer and each UVA panel and scale."""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch
from torchvision import transforms
import zarr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from model.data.augmentation import channel_augment, make_transform
from model.data.uva import TrainingTiles
from model.main_pretrain import get_args_parser
from model.pretrain_uva import training_args


def test_default_and_custom_log_gain():
    parser = get_args_parser()
    base = ["--normalization_path", "normalization.json"]
    assert parser.parse_args(base).channel_jitter_sigma == 0.3
    assert parser.parse_args(base + ["--channel_jitter_sigma", "0.14"]).channel_jitter_sigma == 0.14
    image = torch.ones(128, 5, 5)
    torch.manual_seed(53)
    expected = torch.normal(torch.zeros(128), torch.ones(128) * 0.3)
    torch.manual_seed(53)
    torch.testing.assert_close(channel_augment(image), image * expected.exp()[:, None, None])
    assert torch.equal(channel_augment(image, 0), image)


@pytest.mark.parametrize("bad", [-1., float("nan"), float("inf")])
def test_invalid_jitter(bad):
    with pytest.raises(ValueError):
        make_transform("SCME", channel_jitter_sigma=bad)


@pytest.mark.parametrize("panel,scale,epochs,warmup,sigma", [
    ("panel1", "SCME", 600, 40, 0.2),
    ("panel2", "SCME", 600, 20, 0.1),
    ("panel1", "LTME", 550, 40, 0.2),
    ("panel2", "LTME", 300, 20, 0.1),
])
def test_panel_training(tmp_path, panel, scale, epochs, warmup, sigma):
    path = tmp_path / "training.zarr"
    args = training_args(panel, scale, path, tmp_path, world_size=4)
    assert (args.epochs, args.warmup_epochs, args.channel_jitter_sigma) == (epochs, warmup, sigma)
    assert (args.lr, args.batch_size, args.mask_ratio) == (5e-5, 32, 0.75)
    assert args.seed == (20261128 if scale == "SCME" else 20261117)
    assert args.tile_size == (16 if scale == "SCME" else 64)
    assert args.augmentation == "fixed_scale"

    config = args.uva_config.copy()
    norm_path = Path(args.normalization_path)
    assert hashlib.sha256(norm_path.read_bytes()).hexdigest() == config["normalization_sha256"]
    norm = json.loads(norm_path.read_text())
    assert norm["training_tiles"] == config["training_tiles"]
    assert norm["channels"] == config["channels"]
    # Keep the actual normalization and use a single synthetic tile.
    config["training_tiles"] = norm["training_tiles"] = 1
    norm_path = tmp_path / "normalization.json"
    norm_path.write_text(json.dumps(norm))
    config["normalization_sha256"] = hashlib.sha256(norm_path.read_bytes()).hexdigest()
    image = np.random.default_rng(9).integers(0, 256, (7, args.tile_size, args.tile_size),
                                              dtype=np.uint8)
    store = zarr.open_group(str(path), mode="w")
    store.attrs.update(dict(complete=True, channels=config["channels"]))
    store.create_dataset("tiles", data=image[None])
    transform = make_transform(scale, args.input_size, args.augmentation, args.channel_jitter_sigma)
    dataset = TrainingTiles(path, config, norm_path, scale, transform)
    for seed in (3, 5, 17):
        # Independent replay of flip, quarter turn, gain and normalization in order.
        torch.manual_seed(seed)
        expected = transforms.ToTensor()(image.transpose(1, 2, 0))
        expected = transforms.Resize((224, 224))(expected)
        for dim in (-1, -2):
            if torch.rand(1) < 0.5:
                expected = expected.flip(dim)
        expected = torch.rot90(expected, int(torch.randint(0, 4, ())), (-2, -1))
        gain = torch.normal(torch.zeros(7), torch.full((7,), sigma)).exp()
        expected *= gain[:, None, None]
        expected -= torch.tensor(norm["mean"])[:, None, None]
        expected /= torch.tensor(norm["std"])[:, None, None]
        torch.manual_seed(seed)
        torch.testing.assert_close(dataset[0][0], expected, atol=0, rtol=0)

    store.attrs["channels"] = config["channels"][::-1]
    with pytest.raises(ValueError, match="Marker order"):
        TrainingTiles(path, config, norm_path, scale, transform)
    store.attrs["channels"] = config["channels"]
    norm_path.write_text("{}")
    with pytest.raises(ValueError, match="Normalization file"):
        TrainingTiles(path, config, norm_path, scale, transform)


def test_invalid_world_size(tmp_path):
    with pytest.raises(ValueError, match="effective batch"):
        training_args("panel1", "SCME", tmp_path, tmp_path, world_size=3)
