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

## Independent-cohort follow-up

The November 2026 revision uses a **separate analysis for each UVA panel**.
For each patient, the proximity score is the percentage of B-cell candidates
with a distinct CD8-positive neighbor minus the percentage expected from
eligible nuclei in the same local tissue. The principal radius is 64 µm.
Models adjust for age, performance status, resection, MGMT and overall CD8
abundance. The two stained panels contain overlapping patients.

See [`external_validation/README.md`](external_validation/README.md) for
measurement, survival, diagnostic and full 30-comparison correction commands.
The current calculation is independent of MAE encoder weights. The reported
historical B-cell SCME clustering used cleaned crops with earlier frozen
encoders; neighborhood LTME models were trained from scratch on cleaned tissue.
A fresh SCME survival result is not included in this release.

The older 16-µm cross-panel model remains available for historical
reproducibility. Its table, script and expected result **do not reproduce the
current manuscript** and are explicitly labeled in the external-validation
README. No old model output has been relabeled as a new result.

## Data availability

The McGill imaging and survival data are available at
[Zenodo](https://doi.org/10.5281/zenodo.7884599). The UVA images and clinical
records were provided under a data-use agreement and are not redistributed by
this update. Current-model code accepts documented tabular inputs, which must
be obtained under the applicable access arrangements. Only aggregate expected
model estimates and synthetic tests have been added publicly. Existing legacy
source tables are retained as historical artifacts.

## Reproducibility notes

- The reported UVA comparison is exploratory; overlapping panels are not two
  independent patient cohorts.
- Cell calls, accepted fields and artifact masks are fixed upstream inputs.
  These scripts neither infer new cell identities nor choose them using survival.
- Models use continuous proximity scores, with HRs per 10 percentage points;
  no patient high/low cutoff is used for the current proximity analysis.
- The complete documented radius family contains 30 panel/distance models.
  The code refuses to label a smaller scan as the full correction.
- Failed fits raise errors rather than silently dropping tests.

## License

See `LICENSE`.
