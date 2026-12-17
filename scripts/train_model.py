import argparse
from pathlib import Path

import pandas as pd

from dune_svr import DuneSVR


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate an RBF-SVR dune-height model."
    )
    parser.add_argument("--input", required=True, help="CSV containing the measurements")
    parser.add_argument("--feature", default="cross_set_thickness_mm")
    parser.add_argument("--target", default="dune_height_mm")
    parser.add_argument("--output", default="outputs/svr_model.joblib")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data = pd.read_csv(args.input)

    missing = {args.feature, args.target}.difference(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")

    model = DuneSVR(
        test_size=args.test_size,
        random_state=args.random_state,
    )
    metrics, y_test, predictions = model.fit_and_evaluate(
        data[args.feature].to_numpy(),
        data[args.target].to_numpy(),
    )

    print("Held-out test metrics:")
    for name, value in metrics.items():
        print(f"{name}: {value:.6g}")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(output))
    print(f"Saved model: {output}")


if __name__ == "__main__":
    main()
