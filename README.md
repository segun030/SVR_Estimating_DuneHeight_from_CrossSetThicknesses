# Support Vector Regression for Dune-Height Estimation

**Publication:** Abatan and Weislogel (2020), *Frontiers in Earth Science* 7:361.

This repository provides a Python implementation of the support vector
regression (SVR) approach described in:

> Abatan, O., and Weislogel, A. (2020). "Paleohydrology and Machine-Assisted
> Estimation of Paleogeomorphology of Fluvial Channels of the Lower Middle
> Pennsylvanian Allegheny Formation, Birch River, WV."
> *Frontiers in Earth Science*, 7:361.
> https://doi.org/10.3389/feart.2019.00361

By default, the workflow uses the publication's reported best RBF settings
(`C=10`, `epsilon=0.01`, and `gamma=0.8`). If you pass a region column with
`--region`, it instead runs an independent SVR grid search for each region.
That search compares linear, polynomial, and RBF kernels; applies MinMax
scaling inside each CV fold; selects parameters by cross-validated MSE; and
reports held-out test metrics for each region.

The optional search explores `C` values from 0.1 to 100, epsilon values from
0.01 to 0.5, and gamma values from 0.5 to 0.8 for polynomial and RBF kernels.

## Repository layout

```text
data/
  example_cross_set_data.csv  # synthetic demonstration data with two regions
  README.md                   # data format and provenance
docs/
  Paleohydrology_and_Machine-Assisted_Estimation.pdf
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
  --output-dir outputs/region_models
```

The `--region` argument is optional. Omit it to use the publication's reported
settings for one model using all rows; provide it to tune and fit separate
models by region.

For a separate grid search per region:

```bash
python scripts/train_model.py \
  --input data/example_cross_set_data.csv \
  --region region \
  --output-dir outputs/region_models
```

The script writes one fitted model per region and a `metrics.csv` summary under
`outputs/region_models/`. Hyperparameters are tuned only on each region's
training split; the held-out test split is reserved for final evaluation.

## Using publication or field data

Place tabular cross-set and dune-height measurements in `data/` and document
their source and units in `data/README.md`. To tune independently by region,
include a region column and pass its name with `--region`. Do not claim
publication reproduction until the original supplementary data, search
details, and exact train/test split are used. See `docs/reproducibility.md`
for details.