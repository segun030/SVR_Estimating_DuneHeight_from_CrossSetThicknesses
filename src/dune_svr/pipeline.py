from __future__ import annotations

from dataclasses import dataclass

import joblib
import numpy as np
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.svm import SVR


SVR_PARAMETER_GRID = [
    {
        "estimator__regressor__kernel": ["linear"],
        "estimator__regressor__C": [0.1, 1, 10, 100],
        "estimator__regressor__epsilon": [0.01, 0.1, 0.2, 0.3, 0.4, 0.5],
    },
    {
        "estimator__regressor__kernel": ["poly", "rbf"],
        "estimator__regressor__C": [0.1, 1, 10, 100],
        "estimator__regressor__epsilon": [0.01, 0.1, 0.2, 0.3, 0.4, 0.5],
        "estimator__regressor__gamma": [0.5, 0.6, 0.7, 0.8],
    },
]


@dataclass
class DuneSVR:
    """SVR workflow for dune-height estimation and per-dataset grid search."""

    c: float = 10.0
    epsilon: float = 0.01
    gamma: float = 0.8
    test_size: float = 0.2
    random_state: int = 42
    cv_folds: int = 5

    def __post_init__(self) -> None:
        self.model = self._build_pipeline(self.c, self.epsilon, self.gamma, "rbf")
        self.best_params_: dict[str, float | str] = {
            "kernel": "rbf",
            "C": self.c,
            "epsilon": self.epsilon,
            "gamma": self.gamma,
        }
        self.cv_rmse_: float | None = None

    @staticmethod
    def _build_pipeline(
        c: float, epsilon: float, gamma: float, kernel: str
    ) -> Pipeline:
        return Pipeline(
            [
                ("feature_scaler", MinMaxScaler()),
                (
                    "estimator",
                    TransformedTargetRegressor(
                        regressor=SVR(
                            kernel=kernel,
                            C=c,
                            epsilon=epsilon,
                            gamma=gamma,
                        ),
                        transformer=MinMaxScaler(),
                    ),
                ),
            ]
        )

    def fit(self, x: np.ndarray, y: np.ndarray) -> "DuneSVR":
        x = np.asarray(x, dtype=float).reshape(-1, 1)
        y = np.asarray(y, dtype=float).reshape(-1)
        self.model.fit(x, y)
        self.best_params_ = {
            "kernel": "rbf",
            "C": self.c,
            "epsilon": self.epsilon,
            "gamma": self.gamma,
        }
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float).reshape(-1, 1)
        return self.model.predict(x)

    def grid_search_and_evaluate(
        self, x: np.ndarray, y: np.ndarray
    ) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
        """Tune on training folds, then report metrics on an untouched test split."""
        x = np.asarray(x, dtype=float).reshape(-1, 1)
        y = np.asarray(y, dtype=float).reshape(-1)

        if len(x) < 5:
            raise ValueError("At least five observations are required per region.")
        if not 0 < self.test_size < 1:
            raise ValueError("test_size must be greater than 0 and less than 1.")

        x_train, x_test, y_train, y_test = train_test_split(
            x,
            y,
            test_size=self.test_size,
            random_state=self.random_state,
        )
        n_splits = min(self.cv_folds, len(x_train))
        if n_splits < 2:
            raise ValueError("At least two training observations are required for CV.")

        search = GridSearchCV(
            estimator=self._build_pipeline(self.c, self.epsilon, self.gamma, "rbf"),
            param_grid=SVR_PARAMETER_GRID,
            scoring="neg_mean_squared_error",
            cv=KFold(n_splits=n_splits, shuffle=True, random_state=self.random_state),
            n_jobs=-1,
            refit=True,
        )
        search.fit(x_train, y_train)
        self.model = search.best_estimator_
        self.best_params_ = {
            key.removeprefix("estimator__regressor__"): value
            for key, value in search.best_params_.items()
        }
        self.cv_rmse_ = float(np.sqrt(-search.best_score_))
        predictions = self.predict(x_test)

        metrics = {
            "rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
            "r2": float(r2_score(y_test, predictions)),
            "cv_rmse": self.cv_rmse_,
            "n_train": float(len(x_train)),
            "n_test": float(len(x_test)),
        }
        return metrics, y_test, predictions

    def fit_and_evaluate(
        self, x: np.ndarray, y: np.ndarray
    ) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
        x = np.asarray(x, dtype=float).reshape(-1, 1)
        y = np.asarray(y, dtype=float).reshape(-1)

        if len(x) < 5:
            raise ValueError("At least five observations are required.")

        x_train, x_test, y_train, y_test = train_test_split(
            x,
            y,
            test_size=self.test_size,
            random_state=self.random_state,
        )
        self.fit(x_train, y_train)
        predictions = self.predict(x_test)

        metrics = {
            "rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
            "r2": float(r2_score(y_test, predictions)),
            "n_train": float(len(x_train)),
            "n_test": float(len(x_test)),
        }
        return metrics, y_test, predictions

    def save(self, path: str) -> None:
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str) -> "DuneSVR":
        return joblib.load(path)
