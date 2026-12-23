"""Run one UVA model using its original preprocessing and training settings."""

import argparse
import json
import os
from pathlib import Path

from model.main_pretrain import get_args_parser, main
from model.data.augmentation import validate_sigma


SETTINGS = Path(__file__).resolve().parents[2] / "reproduction" / "uva"


def training_args(panel, pipeline, data_path, output_dir, world_size):
    folder = SETTINGS / pipeline / panel
    config = json.loads((folder / "TRAINING_CONFIG.json").read_text())
    if config["panel"] != panel or config["augmentation"] != "fixed_scale":
        raise ValueError("Unexpected UVA panel or augmentation")
    if config["initialization"] != "random_from_scratch":
        raise ValueError("UVA training requires random initialization")
    if world_size <= 0 or config["effective_batch"] % world_size:
        raise ValueError("The number of processes must divide the effective batch size")

    # Reuse the model parser and training loop, including checkpoint metadata.
    args = get_args_parser().parse_args([
        "--pipeline", pipeline,
        "--normalization_path", str(folder / "normalization.json"),
        "--data_path", str(data_path),
        "--output_dir", str(output_dir),
    ])
    for field in ("epochs", "warmup_epochs", "augmentation", "model", "input_size",
                  "seed", "mask_ratio", "weight_decay", "lr", "min_lr", "blr", "norm_pix_loss"):
        setattr(args, field, config[field])
    args.channel_jitter_sigma = validate_sigma(config["channel_jitter_sigma"])
    args.batch_size = config["effective_batch"] // world_size
    args.tile_size = {"SCME": 16, "LTME": 64}[pipeline]
    args.num_workers = 2
    args.uva_config = config
    args.uva_panel = panel
    return args


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", required=True, choices=["panel1", "panel2"])
    parser.add_argument("--pipeline", required=True, choices=["LTME", "SCME"])
    parser.add_argument("--data_path", type=Path, required=True, help="Path to training.zarr")
    parser.add_argument("--output_dir", type=Path, required=True)
    run_args = parser.parse_args()
    if "WORLD_SIZE" not in os.environ:
        parser.error("Launch with torchrun to enable the distributed sampler")
    args = training_args(**vars(run_args), world_size=int(os.environ["WORLD_SIZE"]))
    if not run_args.data_path.is_dir():
        parser.error("Supply the panel's training.zarr directory")
    run_args.output_dir.mkdir(parents=True, exist_ok=True)
    if any(run_args.output_dir.glob("checkpoint-*.pth")):
        parser.error("Choose a new output directory to keep earlier checkpoints")
    main(args)


if __name__ == "__main__":
    run()
