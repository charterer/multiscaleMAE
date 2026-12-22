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

A Linux/CUDA core environment is recorded in `environment.yml`. The same core packages can be installed in a Python3.10 virtual environment
with `pip install -r requirements-core.txt`. The older
specification is archived in `environments/legacy_environment.yml`; it had
incompatible NumPy/Python pins and should not be used for a new installation:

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
2. Supply ordered normalization statistics from the training images, then train
   with `src/model/pretrain.sh`. Use 128-µm LTME or 20-µm SCME training tiles
   for the historical random-crop recipe. Inference uses full 64-µm or 16-µm tiles.
3. Extract embeddings and cluster them with
   `src/inference/canvas_base_run.sh`.
4. The notebooks in `src/analysis/` are historical exploratory analyses. They
   contain older tests and figures and are not an end-to-end reproduction of
   every result in the revised manuscript.

For example:

```bash
PIPELINE=LTME \
DATA_PATH=/path/to/training_tiles \
NORMALIZATION_PATH=/path/to/training_normalization.json \
OUTPUT_DIR=/path/to/checkpoints \
EPOCHS=550 \
NPROC_PER_NODE=4 \
bash src/model/pretrain.sh

PIPELINE=LTME \
MODEL_PATH=/path/to/checkpoints/checkpoint-549.pth \
DATA_PATH=/path/to/inference_tiles \
NORMALIZATION_PATH=/path/to/training_normalization.json \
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
The current calculation is independent of MAE encoder weights. The final
manuscript reports B-cell SCME models trained from scratch on cleaned tissue:
none of the 20 panel-1/panel-2 clusters had a nominal survival association
(all primary p values at least 0.11). Those completed training and survival
runs are separate from the proximity commands in this repository. The earlier
frozen-encoder results are historical results, not the final SCME result.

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

## Audited revision release

See [RELEASE.md](RELEASE.md) for the code-audit scope, validation and revision
provenance. The main McGill B-cell location models and the check excluding
estimated survival times can also be reproduced from the manuscript's
`Source Data 3-6.zip`:

```bash
python reproduction/reproduce_mcgill_location.py '/path/to/Source Data 3-6.zip'
```

This command reads the supplied archive and writes the four model estimates
to standard output. It requires NumPy. The expected aggregate estimates are in
`reproduction/expected_mcgill_location.csv`.

### Audit corrections and historical compatibility

The audited core requires explicit marker order and normalization. It refuses
silent reuse of existing converted images or embeddings. For a new run, create
normalization before training and pass the same JSON to training and inference:

```bash
python -m model.data.normalization --pipeline LTME --tile_size 128 \
  --data_path /path/to/training_tiles \
  --channel_names_path /path/to/channels.txt \
  --channel_map_path /path/to/channels.csv \
  --output /path/to/training_normalization.json
```

Archived `mean.npy` and `std.npy` can be imported with `--mean_path` and
`--std_path`. Supplying archived parameters reproduces their stated processing;
it does not prove that historical training and inference used identical inputs.
The historical McGill training and analysis stores used different saved
normalization arrays, and some additional-marker images also differed.
Replaying all analyzed LTMEs with training statistics retained 453 of 490
original L2 tiles. The main GBM B-cell survival estimate remained approximately
HR 0.50, but cluster assignments overall were sensitive to this change,
particularly in brain metastases. These checks kept the original model and
centroids fixed; they are not independent validation or a new clustering result.
New core runs do not replace the saved manuscript models, labels or results.

MATLAB boundary indices are one-based. New SCME conversion subtracts one before
mapping them to image coordinates. `--boundary-index-base 0` exists only to
replay the historical missing-subtraction behavior. Existing positions are
preserved. The optional 21-to-24-channel consolidator now recognizes the CD8
alias, but is not the 37-channel McGill processing pipeline.

The default training augmentation restores the archived random-rotation and
random-crop recipe. `--augmentation fixed_window` is a different experiment.
Generic cluster IDs need not match archived manuscript labels. Run
`python -m pytest tests_core_audit.py tests_model_audit.py` for regression checks, and
`python tests/smoke_test.py` for the dataset smoke check. The historical PyTorch
1.13/timm 0.3.2 combination is required for model checks. A compatibility bridge
restores a removed collections alias without changing model operations or
checkpoint keys. The pinned environment passes dependency checks, 22 regression
tests, both dataset smoke checks and the training/inference help commands.
Model tests exercise the real encoder and decoder. A separate statistical
environment is documented in `external_validation/`.
