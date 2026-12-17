import argparse
import json
from pathlib import Path
from urllib.parse import quote

import pandas as pd

from dune_svr import DuneSVR


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the publication SVR settings or search separately by region."
    )
    parser.add_argument("--input", required=True, help="CSV containing the measurements")
    parser.add_argument("--feature", default="cross_set_thickness_mm")
    parser.add_argument("--target", default="dune_height_mm")
    parser.add_argument("--region", help="Column identifying regions for separate grid searches")
    parser.add_argument("--output-dir", default="outputs/region_models")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--cv-folds", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data = pd.read_csv(args.input)

    required = {args.feature, args.target}
    if args.region:
        required.add(args.region)
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")
    if data[list(required)].isna().any().any():
        raise ValueError("The region, feature, and target inputs must not contain missing values.")
    if args.cv_folds < 2:
        raise ValueError("--cv-folds must be at least 2.")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    if args.region:
        region_groups = data.groupby(args.region, sort=True)
    else:
        region_groups = [("all", data)]

    for region, rows in region_groups:
        model = DuneSVR(
            test_size=args.test_size,
            random_state=args.random_state,
            cv_folds=args.cv_folds,
        )
        x = rows[args.feature].to_numpy(dtype=float)
        y = rows[args.target].to_numpy(dtype=float)
        if args.region:
            metrics, _, _ = model.grid_search_and_evaluate(x, y)
        else:
            metrics, _, _ = model.fit_and_evaluate(x, y)

        model_path = output_dir / f"{quote(str(region), safe='')}.joblib"
        model.save(str(model_path))
        result = {
            "region": str(region),
            **metrics,
            "cv_rmse": model.cv_rmse_,
            "best_params": json.dumps(model.best_params_, sort_keys=True),
            "model_path": model_path.name,
        }
        results.append(result)
        print(f"Region: {region}")
        if model.cv_rmse_ is not None:
            print(f"  CV RMSE: {model.cv_rmse_:.6g}")
        else:
            print("  Using the publication's reported SVR settings (no grid search)")
        print(f"  test RMSE: {metrics['rmse']:.6g}")
        print(f"  test R-squared: {metrics['r2']:.6g}")
        print(f"  best parameters: {result['best_params']}")
        print(f"  saved model: {model_path}")

    pd.DataFrame(results).to_csv(output_dir / "metrics.csv", index=False)
    print(f"Saved metrics: {output_dir / 'metrics.csv'}")


if __name__ == "__main__":
    main()
