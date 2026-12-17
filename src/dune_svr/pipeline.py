from __future__ import annotations

from dataclasses import dataclass

import joblib
import numpy as np
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVR


@dataclass
class DuneSVR:
    """Reproducible RBF-SVR pipeline for dune-height estimation."""

    c: float = 10.0
    epsilon: float = 0.01
    gamma: float = 0.8
    test_size: float = 0.2
    random_state: int = 42

    def __post_init__(self) -> None:
        self.feature_scaler = MinMaxScaler()
        self.target_scaler = MinMaxScaler()
        self.model = SVR(
            kernel="rbf",
            C=self.c,
            epsilon=self.epsilon,
            gamma=self.gamma,
        )

    def fit(self, x: np.ndarray, y: np.ndarray) -> "DuneSVR":
        x = np.asarray(x, dtype=float).reshape(-1, 1)
        y = np.asarray(y, dtype=float).reshape(-1, 1)
        x_scaled = self.feature_scaler.fit_transform(x)
        y_scaled = self.target_scaler.fit_transform(y).ravel()
        self.model.fit(x_scaled, y_scaled)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float).reshape(-1, 1)
        x_scaled = self.feature_scaler.transform(x)
        y_scaled = self.model.predict(x_scaled).reshape(-1, 1)
        return self.target_scaler.inverse_transform(y_scaled).ravel()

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
