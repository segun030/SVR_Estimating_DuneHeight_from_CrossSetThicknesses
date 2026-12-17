# Support Vector Regression for Dune-Height Estimation

This repository provides a reproducible Python implementation of the support vector
regression (SVR) approach described in:

> Abatan, O., and Weislogel, A. (2020). "Paleohydrology and Machine-Assisted
> Estimation of Paleogeomorphology of Fluvial Channels of the Lower Middle
> Pennsylvanian Allegheny Formation, Birch River, WV."
> *Frontiers in Earth Science*, 7:361.
> https://doi.org/10.3389/feart.2019.00361

The model predicts dune height from measured cross-set thickness using an RBF
SVR, following the publication's preprocessing and hyperparameter choices:

- normalize inputs and targets with `MinMaxScaler`
- RBF kernel
- `C=10`
- `epsilon=0.01`
- `gamma=0.8`
- report RMSE and R-squared

## Repository layout

```text
data/
  example_cross_set_data.csv  # synthetic demonstration data
  README.md                   # data format and provenance guidance
docs/
  reproducibility.md
scripts/
  train_model.py
src/dune_svr/
  pipeline.py
tests/
  test_pipeline.py
```

## Installation

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

## Run the example

The bundled CSV is synthetic and is included only to demonstrate the pipeline.
It is not the field or flume dataset used in the publication.

```bash
python scripts/train_model.py \
  --input data/example_cross_set_data.csv \
  --feature cross_set_thickness_mm \
  --target dune_height_mm \
  --output outputs/svr_model.joblib
```

The script prints training and held-out test metrics and writes the fitted
pipeline to `outputs/svr_model.joblib`.

## Using publication or field data

Place tabular cross-set and dune-height measurements in `data/` and document
their source and units in `data/README.md`. Do not claim publication reproduction
until the original supplementary data and the exact train/test split are used.
See `docs/reproducibility.md` for the intended workflow and limitations.