# Multi-scale masked-autoencoder analysis of multiplexed images

This repository contains the code used for the manuscript **“A multi-scale
self-supervised AI model to characterize the heterogeneity of the brain tumor
microenvironment.”** It learns representations directly from multiplexed image
tiles at two physical scales:

- **LTME:** 64 × 64 µm local tumor-microenvironment tiles.
- **SCME:** 16 × 16 µm tiles centered on cells. Cell detections position the
  tiles, and provided cell labels can be used to balance the training sample;
  cell boundaries and labels are not supplied to the model itself.

The model is a ViT-Large masked autoencoder. Both tile types are resized to
224 × 224 model pixels, 75% of patches are masked during training, and separate
models are trained for the two scales.

## Repository layout

```text
src/preprocessing/       image conversion and LTME/SCME tile generation
src/model/               masked-autoencoder training and reconstruction
src/inference/           embedding extraction and clustering
src/analysis/            discovery-cohort analysis notebooks
external_validation/     independent-cohort signature transfer and survival tests
```

## Installation

The exact software environment is recorded in `environment.yml`:

```bash
conda env create -f environment.yml
conda activate multiscalemae
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
```

The original analyses were run with Python 3.10, PyTorch 1.13, CUDA 11.7, and
NVIDIA GPUs. Preprocessing and the supplied statistical reproduction can run on
CPU; pretraining and embedding extraction require a CUDA GPU.

## Input organization

Preprocessed data are stored as one directory per image:

```text
DATA_ROOT/
├── channels.csv
├── common_channels.txt
├── image_001/
│   ├── data.zarr/
│   └── tiles/positions_64.csv
└── image_002/
    ├── data.zarr/
    └── tiles/positions_64.csv
```

`channels.csv` must contain `marker` and zero-based integer `channel` columns.
`common_channels.txt` contains one marker name per line in the order supplied to
the model. Both paths can also be passed explicitly to the training and
inference commands.

## Core workflow

Example launch scripts are portable templates: all input and output paths are
supplied through environment variables or command-line arguments, and no
institution-specific paths are embedded in the code.

1. Convert multiplex TIFF images to Zarr and generate tiles with
   `src/preprocessing/run_preprocessing.sh`.
2. Train either the LTME or SCME model with `src/model/pretrain.sh`.
3. Extract embeddings and cluster them with
   `src/inference/canvas_base_run.sh`.
4. Reproduce the discovery-cohort summaries with the notebooks in
   `src/analysis/`.

For example:

```bash
PIPELINE=LTME \
DATA_PATH=/path/to/tiles \
OUTPUT_DIR=/path/to/checkpoints \
EPOCHS=550 \
NPROC_PER_NODE=4 \
bash src/model/pretrain.sh

PIPELINE=LTME \
MODEL_PATH=/path/to/checkpoints/checkpoint-549.pth \
DATA_PATH=/path/to/tiles \
SAVE_PATH=/path/to/embeddings \
bash src/inference/canvas_base_run.sh
```

## Independent validation

The `external_validation/` directory contains a compact, command-line workflow
for the independent Mauldin et al. cohort. It documents the frozen
Karimi-to-Mauldin spatial signature, the outcome-blind definition of the two
CD20 states, the contextual Cox model, and the nearby-fraction sensitivity
analysis. The included deidentified analysis table is sufficient to reproduce
the reported survival estimates without access to the raw images.

See [`external_validation/README.md`](external_validation/README.md) for exact
commands and input schemas.

## Data availability

The Karimi et al. imaging and survival data are available at
[Zenodo](https://doi.org/10.5281/zenodo.7884599). The Mauldin et al. multiplex
images were supplied by the original investigators and are not redistributed
here. The code accepts portable tabular inputs, and the deidentified values
underlying the external validation survival analyses are included in
`external_validation/source_data/`.

## Reproducibility notes

- Random seeds and the source-derived 4.4601% primary spatial fraction are
  recorded in the external-validation outputs.
- CD20 measurements and survival outcomes are excluded from the transferred
  spatial signature.
- The primary Cox adjustment is age, sex, and MGMT; the Mauldin et al. clinical
  adjustment and a fuller adjustment are reported as sensitivity analyses.
- Analysis failures propagate as non-zero process exits so failed batch jobs do
  not appear successful.

## License

See `LICENSE`.
