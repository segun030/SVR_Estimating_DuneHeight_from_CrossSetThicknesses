# Data

`example_cross_set_data.csv` contains **synthetic demonstration data** generated
for a small, runnable example. It is not field data and must not be interpreted
as a publication result.

For publication-reproducible work, add a CSV with the following columns:

| Column | Description |
| --- | --- |
| `region` | Optional region identifier; pass `--region region` to tune and fit each value independently |
| `cross_set_thickness_mm` | Preserved cross-set thickness in millimetres |
| `dune_height_mm` | Dune height in millimetres |

When a region column is provided with `--region`, each region must have at
least five observations for the holdout and cross-validation workflow. Without
`--region`, all rows are treated as one dataset and the publication's reported
SVR settings are used without grid search. Record the exact source, data
provenance, preprocessing, train/test split, and units for each real dataset.
If the published supplementary files become available, preserve their original
filenames and checksums here.
