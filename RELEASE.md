# Audited code for manuscript revision 3-6

This release combines the panel-specific UVA proximity analysis in commit
`941fcd3cb2896dbd959af3c901789e411dd95355` with the core-code audit corrections
in `04eed1dea51c34f8a6748517ad1deb81304082ec`. The final documentation records
the completed fresh-SCME result. A small reproduction script also reads the
revision's Source Data to check the McGill B-cell location models.

## Corrections

- Correct CD8 channel aliases in the optional 21-to-24-channel converter,
  MATLAB cell-center indexing, LTME mask dimensions and TIFF output names.
- Require explicit marker order and training normalization, record these
  with checkpoints, and reject stale converted images or embedding outputs.
- Fix gradient accumulation, including a final partial group, and embedding
  export with a short final batch.
- Save clustering outputs to their requested paths with centers and input
  hashes, without silently overwriting another run.
- Restore the archived training crop recipe and provide compatible pinned
  dependencies for the historical model implementation.

These fixes do not replace the manuscript's saved models, original cluster
labels or main survival estimates. The archived training used accumulation
of one, so its results were unaffected by the accumulation defect. The
optional channel converter is separate from the archived 37-channel McGill
image pipeline. Input-normalization and cell-center sensitivities are
reported in the manuscript and Source Data.

## Verification

The November 30 audit of this unchanged core-code commit passed 22 regression
tests, both SCME/LTME dataset smoke checks, dependency validation and three
command-help checks in a clean Python 3.10 environment. Tests exercised the
actual MAE encoder, decoder and gradients. A checkpoint replay reproduced
eight archived McGill LTME feature vectors with a maximum absolute difference
of 0.00000477.

The UVA proximity release reproduced all 30 archived model estimates and
119 leave-one-patient-out fits. Its nine synthetic tests cover local
expectation, missingness, field isolation, effect units, the correction
family and comparison with an independent Efron Cox implementation.

The release check also verifies that the McGill script matches the four
aggregate rows in `reproduction/expected_mcgill_location.csv`, using
`Source Data 3-6.zip` supplied separately with the manuscript.

## Scope

The core commands support image conversion, tiling, training, embedding
extraction and clustering. The UVA reproduction starts from accepted nucleus
measurements or patient features. It does not perform the original spectral
unmixing, image review or candidate adjudication. Historical analysis
notebooks are retained as history, not described as a complete executable
reproduction of every revised figure or sensitivity analysis.

This update adds code, documentation, tests and aggregate estimates. It does
not redistribute UVA images, clinical records, individual cell measurements,
model checkpoints, private working history or correspondence.
