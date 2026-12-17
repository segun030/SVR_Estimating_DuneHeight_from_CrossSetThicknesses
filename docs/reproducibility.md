# Reproducibility

## Publication method

The target article used flume measurements reported by Leclair (2002) and
Leclair and Bridge (2001). Multiple regression was used first to identify
statistically significant relationships, and SVR was then used to improve
dune-height estimation from cross-set thickness. The article reported an RBF
SVR with `C=10`, `epsilon=0.01`, and `gamma=0.8`, after normalizing both variables
to the interval [0, 1] with `MinMaxScaler`.

## Implemented baseline

By default, the training script uses the paper's reported RBF settings
(`C=10`, `epsilon=0.01`, and `gamma=0.8`) on the full CSV as one dataset. When
the optional `--region` column is supplied, the script instead separates
observations and runs an independent grid search and fit for each region. It
holds out a test split first, then selects kernel and hyperparameters by
cross-validated mean squared error on the training portion only. This prevents
test observations and cross-validation folds from leaking into feature or
target normalization: `MinMaxScaler` is fitted within each CV fold by the
scikit-learn pipeline.

The searched kernels are linear, polynomial, and RBF. Candidate `C` values are
0.1, 1, 10, and 100; epsilon values are 0.01, 0.1, 0.2, 0.3, 0.4, and 0.5;
gamma values are 0.5, 0.6, 0.7, and 0.8 for polynomial and RBF kernels. These
discrete candidate values operationalize the ranges stated in the paper. They
are configurable in `src/dune_svr/pipeline.py` as `SVR_PARAMETER_GRID`.

The paper reports `C=10`, `epsilon=0.01`, and `gamma=0.8` as its selected
Gaussian/RBF settings. The repository's per-region search is an extension for
regional variability; it does not claim that the original study tuned separate
models by region. The command writes each region's fitted pipeline and a
`metrics.csv` containing selected parameters, CV RMSE, and held-out test scores.

## What remains to be supplied

- the original flume training dataset
- the original field cross-set measurements
- the exact publication train/test construction
- the exact grid-search candidate arrays and validation procedure, if different
- any supplementary equations or post-processing used for channel depth

Do not compare metrics in this repository with the publication until those
inputs and procedures are explicitly reproduced.

## Channel-depth relationship

The paper notes that dune height can be used to estimate bankfull depth through
`6 < d/hm < 10`, while other estimates are based on channel-bar thickness.
The repository should keep those estimates separate: this baseline predicts
dune height, not channel depth, and it does not apply a published channel-depth
scaling by default.
