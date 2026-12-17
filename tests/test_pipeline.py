import numpy as np
import pandas as pd

from dune_svr import DuneSVR
from scripts.train_model import main


def test_fit_predict_inverse_scales() -> None:
    cross_set = np.array([10.0, 15.0, 20.0, 25.0, 30.0, 35.0])
    dune_height = 2.9 * cross_set

    model = DuneSVR(test_size=0.25, random_state=7).fit(
        cross_set,
        dune_height,
    )
    predictions = model.predict(np.array([12.0, 32.0]))

    assert predictions.shape == (2,)
    assert np.isfinite(predictions).all()
    assert np.mean(predictions) > 0


def test_fit_and_evaluate_requires_enough_data() -> None:
    model = DuneSVR()

    try:
        model.fit_and_evaluate(
            np.array([1.0, 2.0, 3.0, 4.0]),
            np.array([2.0, 4.0, 6.0, 8.0]),
        )
    except ValueError as error:
        assert "At least five observations" in str(error)
    else:
        raise AssertionError("Expected fewer-than-five-observation validation")


def test_grid_search_tunes_and_evaluates() -> None:
    cross_set = np.array([10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0])
    dune_height = 2.9 * cross_set
    model = DuneSVR(test_size=0.25, random_state=7, cv_folds=2)

    metrics, y_test, predictions = model.grid_search_and_evaluate(
        cross_set,
        dune_height,
    )

    assert model.best_params_ is not None
    assert model.best_params_["kernel"] in {"linear", "poly", "rbf"}
    assert model.best_params_["C"] in {0.1, 1, 10, 100}
    assert metrics["n_test"] == len(y_test) == len(predictions)
    assert metrics["cv_rmse"] >= 0


def test_training_script_fits_separate_model_per_region(
    monkeypatch, tmp_path
) -> None:
    data = pd.DataFrame(
        {
            "region": ["North"] * 8 + ["South"] * 8,
            "cross_set_thickness_mm": list(range(10, 18)) * 2,
            "dune_height_mm": [value * 2.9 for value in range(10, 18)]
            + [value * 3.5 for value in range(10, 18)],
        }
    )
    input_path = tmp_path / "measurements.csv"
    output_dir = tmp_path / "models"
    data.to_csv(input_path, index=False)
    monkeypatch.setattr(
        "sys.argv",
        [
            "train_model.py",
            "--input",
            str(input_path),
            "--region",
            "region",
            "--output-dir",
            str(output_dir),
            "--cv-folds",
            "2",
        ],
    )

    main()

    assert (output_dir / "North.joblib").is_file()
    assert (output_dir / "South.joblib").is_file()
    metrics = pd.read_csv(output_dir / "metrics.csv")
    assert set(metrics["region"]) == {"North", "South"}
    assert metrics["best_params"].nunique() >= 1
    north = DuneSVR.load(str(output_dir / "North.joblib"))
    south = DuneSVR.load(str(output_dir / "South.joblib"))
    north_target_max = north.model.named_steps["estimator"].transformer_.data_max_[0]
    south_target_max = south.model.named_steps["estimator"].transformer_.data_max_[0]
    assert north_target_max != south_target_max


def test_region_column_is_optional(monkeypatch, tmp_path) -> None:
    data = pd.DataFrame(
        {
            "cross_set_thickness_mm": range(10, 18),
            "dune_height_mm": [value * 2.9 for value in range(10, 18)],
        }
    )
    input_path = tmp_path / "measurements.csv"
    output_dir = tmp_path / "models"
    data.to_csv(input_path, index=False)
    monkeypatch.setattr(
        "sys.argv",
        [
            "train_model.py",
            "--input",
            str(input_path),
            "--output-dir",
            str(output_dir),
            "--cv-folds",
            "2",
        ],
    )

    main()

    assert (output_dir / "all.joblib").is_file()
    metrics = pd.read_csv(output_dir / "metrics.csv")
    assert metrics["region"].tolist() == ["all"]
    assert pd.isna(metrics.loc[0, "cv_rmse"])
    model = DuneSVR.load(str(output_dir / "all.joblib"))
    assert model.best_params_ == {
        "kernel": "rbf",
        "C": 10.0,
        "epsilon": 0.01,
        "gamma": 0.8,
    }
