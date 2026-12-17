# Reproducibility

## Publication method

The target article used flume measurements reported by Leclair (2002) and
Leclair and Bridge (2001). Multiple regression was used first to identify
statistically significant relationships, and SVR was then used to improve
dune-height estimation from cross-set thickness. The article reported an RBF
SVR with `C=10`, `epsilon=0.01`, and `gamma=0.8`, after normalizing both variables
to the interval [0, 1] with `MinMaxScaler`.

## Implemented baseline

This repository implements the RBF-SVR model and inverse-normalizes predictions
back to the target units. The train/test split is explicit and configurable.
The current model is a two-dimensional one-feature implementation:
cross-set thickness is the predictor and dune height is the target.

## What remains to be supplied

- the original flume training dataset
- the original field cross-set measurements
- the exact publication train/test construction
- any supplementary equations or post-processing used for channel depth

Do not compare metrics in this repository with the publication until those
inputs and procedures are explicitly reproduced.

## Channel-depth relationship

The paper notes that dune height can be used to estimate bankfull depth through
`6 < d/hm < 10`, while other estimates are based on channel-bar thickness.
The repository should keep those estimates separate: this baseline predicts
dune height, not channel depth, and it does not apply a published channel-depth
scaling by default.
