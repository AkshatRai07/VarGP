"""Abstract base interface for all nuclear mass Gaussian Process models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import numpy as np


@dataclass
class GPPrediction:
    mean: np.ndarray
    std: np.ndarray
    cov: np.ndarray | None = None


class BaseMassGP(ABC):
    """Common interface so stationary and non-stationary GPs share evaluation & plots."""

    name: str

    @abstractmethod
    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        y_err: np.ndarray | None = None,
    ) -> "BaseMassGP":
        """Fit the GP on training coordinates (Z, N) and residuals."""

    @abstractmethod
    def predict(
        self,
        X_test: np.ndarray,
        *,
        return_cov: bool = False,
    ) -> GPPrediction:
        """Predict posterior mean and uncertainty at test coordinates (Z, N)."""

    @abstractmethod
    def hyperparameters(self) -> dict[str, float | str | None]:
        """Return a JSON-serializable summary of learned hyperparameters."""
