#!/usr/bin/env python3
"""Convert multiplex TIFFs to Zarr and generate LTME or SCME tile positions."""

from __future__ import annotations

import argparse
from pathlib import Path

from scipy.io import loadmat
import tifffile as tf

from preprocessing.io import ltme_qptiff_to_zarr, scme_qptiff_to_zarr
from preprocessing.tile import ltme_gen_tiles, scme_gen_tiles


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tile-size", type=int, required=True)
    parser.add_argument("--pipeline", choices=("LTME", "SCME"), required=True)
    parser.add_argument(
        "--cell-annotation-dir",
        type=Path,
        help="Directory of per-image MATLAB annotations; required for SCME.",
    )
    parser.add_argument(
        "--mode",
        choices=("full", "subsample"),
        default="full",
        help="SCME sampling mode; ignored for LTME.",
    )
    parser.add_argument("--boundary-index-base",type=int,choices=[0,1],default=1,help="Use 1 for MATLAB boundaries; 0 replays the archived coordinate offset")
    parser.add_argument("--seed",type=int,default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.input_dir.is_dir():
        raise FileNotFoundError(args.input_dir)
    if args.pipeline == "SCME" and not (
        args.cell_annotation_dir and args.cell_annotation_dir.is_dir()
    ):
        raise ValueError("SCME requires a valid --cell-annotation-dir")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    inputs = sorted(
        path for path in args.input_dir.iterdir()
        if path.suffix.lower() in {".tif", ".tiff"}
    )
    if not inputs:
        raise FileNotFoundError(f"No TIFF files found in {args.input_dir}")

    for input_file in inputs:
        image_id = input_file.stem
        image_output = args.output_dir / image_id
        print(f"Processing {input_file.name} with the {args.pipeline} pipeline")
        if args.pipeline == "SCME":
            annotation = args.cell_annotation_dir / f"{image_id}.mat"
            if not annotation.is_file():
                raise FileNotFoundError(annotation)
            mat_data = loadmat(annotation)
            zarr_array = scme_qptiff_to_zarr(
                input_file, args.output_dir, mat_data
            )
            image = tf.imread(input_file)
            scme_gen_tiles(
                image,
                zarr_array,
                mat_data,
                args.tile_size,
                image_output,
                f"{image_id}.png",
                args.mode,
                boundary_index_base=args.boundary_index_base,seed=args.seed,
            )
        else:
            zarr_array = ltme_qptiff_to_zarr(input_file, args.output_dir)
            ltme_gen_tiles(zarr_array, args.tile_size, image_output)
        print(f"Finished {input_file.name}")


if __name__ == "__main__":
    main()
