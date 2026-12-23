# Multi-scale analysis of the brain tumor microenvironment

Code for *A multi-scale self-supervised AI model to characterize the heterogeneity of the brain tumor microenvironment*.

The two masked autoencoders learn from multiplexed images at different scales.
A local tumor microenvironment (LTME) covers 64 × 64 µm. A cell-centered
microenvironment (SCME) covers 16 × 16 µm around a detected cell. The smaller
window can include staining from nearby cells. Neither model receives cell
boundaries or cell labels as input.

## Reproducing the survival analyses

| Analysis | Inputs | Instructions |
| --- | --- | --- |
| McGill, Fig. 7 | Two tables in the paper's Source Data | [Location models](#mcgill-location-models) |
| UVA, Fig. 8b,d and Supplementary Fig. 14 | Accepted measurements or patient features, plus clinical records for the survival models | [Proximity analysis](external_validation/README.md) |
| UVA, training on corrected images | Prepared training tiles from each panel and scale | [Panel settings](#uva-training) |

### McGill location models

With Python 3 and NumPy, run the following from the repository root.
Use the path to the compressed archive supplied with the manuscript.

```bash
python reproduction/reproduce_mcgill_location.py '/path/to/Source Data.zip' > estimates.csv
```

The four rows give the hazard ratios for CD20-high B cells inside L2 and
elsewhere in mapped tissue, first in 83 patients and then in 76 after excluding
estimated survival times. Compare them with
[expected_mcgill_location.csv](reproduction/expected_mcgill_location.csv).
The model includes both locations and the fraction in unmapped tissue.
The hazard ratios use the standard deviation for each location. The Wald
test compares the same absolute increase at the two locations.

### UVA proximity to CD8-positive cells

For each patient we measured how often B cell candidates had a distinct
CD8-positive neighbor within 64 µm and subtracted the proportion expected
from nearby nuclei. This calculation uses cell positions and staining directly.
The two panels include many of the same patients. The [analysis guide](external_validation/README.md)
covers both panels, the distance analysis and the data needed to fit the models.
Synthetic tests can run without patient data.

## Image models

Both models use ViT-Large, a 224 × 224 pixel input and a masking ratio of
0.75. Training and embedding extraction require an NVIDIA GPU. The software
environment targets Linux, Python 3.10, PyTorch 1.13 and CUDA 11.7.

```bash
conda env create -f environment.yml
conda activate multiscalemae
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
```

A Python 3.10 virtual environment with `pip install -r requirements-core.txt`
is another option. The separate survival analysis environment is described
in [external_validation](external_validation/README.md).

### UVA training

Each [training configuration](reproduction/uva) records the marker order,
normalization, random seed, learning rate and schedule. The two panels were
trained separately at both scales. The random gain for each channel is
`exp(Z)`, where Z is a normal draw with mean zero and the SD below. The gain
is constant across a tile for that channel. It is applied during training
after spatial augmentation and before normalization.

| Panel | Log gain SD | Warm-up epochs | SCME epochs | LTME epochs |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.2 | 40 | 600 | 550 |
| 2 | 0.1 | 20 | 600 | 300 |

Use the original corrected training split. The input is a Zarr group with a
`tiles` array of uint8 values in the order tile, channel, row, column. Each
tile has seven channels and is 16 × 16 pixels for SCME or 64 × 64 for LTME.
The group attributes are `complete=true` and the ordered list `channels`.
The loader checks the channel order, shape, training count and normalization
file against the selected run. It reads the training split only.

```bash
UVA_PANEL=panel1 PIPELINE=SCME NPROC_PER_NODE=4 \
DATA_PATH=/path/to/panel1/scme/training.zarr \
OUTPUT_DIR=/path/to/panel1/scme/checkpoints \
bash src/model/pretrain.sh
```

Choose `panel1` or `panel2` and `SCME` or `LTME`. Each run needs its own
input and output directory. The effective batch size is 128, divided equally
among the training processes. The panel settings take precedence over generic
training defaults. Training starts with random weights and uses the final epoch.
The input tiles, field selection and staining corrections are upstream of this
command. The clustering and survival analyses are separate steps.

### Training on other images

The scripts in [src/preprocessing](src/preprocessing) convert multiplex TIFF
images to Zarr and generate tile positions. Set `INPUT_TIFF_DIR`, `OUTPUT_DIR`
and `PIPELINE` for `src/preprocessing/run_preprocessing.sh`. SCME also
requires `CELL_ANNOTATION_DIR`. For the original McGill crop procedure set
`TILE_SIZE=128` for LTME training or `TILE_SIZE=20` for SCME training.
Use 64 or 16, respectively, for inference on images sampled at 1 µm per pixel.

Each image directory contains `data.zarr` and a `tiles` directory. At the
data root, provide `channels.csv` with columns `marker` and zero-based
`channel`, and `common_channels.txt` with one marker per line in model order.
The example below estimates normalization from training images. Use the
same channels and training statistics for inference.

```bash
python -m model.data.normalization --pipeline LTME --tile_size 128 \
  --data_path /path/to/training_tiles \
  --channel_names_path /path/to/training_tiles/common_channels.txt \
  --channel_map_path /path/to/training_tiles/channels.csv \
  --output /path/to/training_normalization.json

PIPELINE=LTME DATA_PATH=/path/to/training_tiles \
NORMALIZATION_PATH=/path/to/training_normalization.json \
OUTPUT_DIR=/path/to/checkpoints EPOCHS=1601 NPROC_PER_NODE=8 \
bash src/model/pretrain.sh

PIPELINE=LTME MODEL_PATH=/path/to/checkpoints/checkpoint-1600.pth \
DATA_PATH=/path/to/inference_tiles \
NORMALIZATION_PATH=/path/to/training_normalization.json \
SAVE_PATH=/path/to/embeddings bash src/inference/canvas_base_run.sh
```

The McGill LTME schedule ran for 1,601 epochs with an effective batch size of
256. The analysis used checkpoint 1600. The SCME schedule specified 1,001
epochs and the analysis used checkpoint 600. Both used 40 warm-up epochs.

For generic training, `CHANNEL_JITTER_SIGMA` defaults to 0.3, the default
in the original public trainer. Set it to zero to disable the random intensity changes.
See [model and data notes](RELEASE.md) for the original input differences,
sensitivity analyses and interpretation of new cluster labels.

## Data and tests

McGill images and clinical data are available on
[Zenodo](https://doi.org/10.5281/zenodo.7884599). The manuscript describes
how to request the additional marker channels. Access to the UVA images,
cell measurements and clinical records is governed by the UVA–NYU data
agreement. Contact the original investigators about access.

Run the following in the image environment after setting `PYTHONPATH` as above.

```bash
python -m pytest tests_core_audit.py tests_model_audit.py tests/test_training_settings.py
python tests/smoke_test.py
```

See [LICENSE](LICENSE) for the software license.
