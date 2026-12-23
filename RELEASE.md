# Model and data notes

## McGill images

The original training and analysis stores used different normalization
arrays. Some additional marker images also differed. Applying the saved
training statistics to all analyzed LTMEs retained 453 of the 490 original
L2 tiles. The hazard ratio for CD20-high B cells in L2 remained close to
0.50. Overall cluster assignments were more sensitive to normalization,
especially in brain metastases. These comparisons used the original encoder
and cluster centers. The Source Data include results for both the change
in normalization and the change in input images.

The original SCME conversion read one-based MATLAB boundary indices without
subtracting one. Correcting the offset changed the CD20 group for 18 of
1,491 glioblastoma B cells. No B cell changed L2 membership. The converter
now uses one-based indices by default. Set `--boundary-index-base 0` only
to reproduce the earlier indexing.

The optional converter for 21-channel inputs recognizes the CD8 alias.
The McGill analysis used a different, 37-channel image pipeline.

## Training and inference

The generic trainer retains the original random crop, rotation and channel
gain settings. The UVA trainer uses fixed physical windows, flips, quarter
turns and the [recorded panel settings](reproduction/uva). The two procedures
sample different areas of tissue.

Normalization is stored with the model. The normalization utility also accepts
archived arrays via `--mean_path` and `--std_path`. For a new analysis, retain
the channel order, normalization and checkpoint together.

The training loop handles an incomplete gradient accumulation group at the
end of an epoch. The original runs used one batch per update. Embedding
extraction includes the final partial batch. Clustering saves the fitted
centers and hashes of the input files. Cluster numbers can change after
refitting. L2 refers to the original McGill solution.

## Scope of the analysis scripts

The [notebooks](src/analysis) document the exploratory McGill analyses.
The [McGill script](reproduction/reproduce_mcgill_location.py) fits the
location models from the tables provided with the paper. The
[UVA scripts](external_validation/README.md) begin with accepted measurements
or patient features. Image review, staining correction and candidate
identification are described in the Supplementary Methods.

The earlier 16 µm analysis combined panels and used different cell definitions
and clinical covariates. The paper reports separate models for the two panels
and evaluates proximity relative to the local tissue.
