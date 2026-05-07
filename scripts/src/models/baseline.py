"""Baseline linear regression model for CO2 prediction.

Provides a simple baseline to validate the data pipeline and establish
a performance floor for the ResNet18 model.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


class LinearRegressionBaseline:
    """Linear regression baseline for CO2 prediction.

    Flattens all image features and applies simple linear regression.
    """

    def __init__(self):
        """Initialize baseline model."""
        self.model = LinearRegression()
        self.is_fitted = False

    def _prepare_features(
        self, images: List[torch.Tensor] | np.ndarray
    ) -> np.ndarray:
        """Flatten images into feature vectors.

        Args:
            images: List of (3, H, W) tensors or (N, 3, H, W) array

        Returns:
            (N, features) numpy array
        """
        if isinstance(images, list):
            # Convert list of tensors to numpy
            arrays = [img.numpy() if isinstance(img, torch.Tensor) else img
                      for img in images]
            stacked = np.stack(arrays)
        else:
            stacked = images

        # Flatten: (N, 3, H, W) -> (N, 3*H*W)
        n_samples = stacked.shape[0]
        return stacked.reshape(n_samples, -1)

    def fit(
        self,
        X_train: List[torch.Tensor] | np.ndarray,
        y_train: List[float] | np.ndarray,
    ) -> None:
        """Fit the baseline model.

        Args:
            X_train: Training images
            y_train: Training CO2 values
        """
        X_features = self._prepare_features(X_train)
        y = np.array(y_train)

        self.model.fit(X_features, y)
        self.is_fitted = True

    def predict(
        self, X: List[torch.Tensor] | np.ndarray
    ) -> np.ndarray:
        """Make predictions.

        Args:
            X: Input images

        Returns:
            Predicted CO2 values
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before prediction")

        X_features = self._prepare_features(X)
        return self.model.predict(X_features)

    def evaluate(
        self,
        X_test: List[torch.Tensor] | np.ndarray,
        y_test: List[float] | np.ndarray,
    ) -> dict:
        """Evaluate model on test data.

        Args:
            X_test: Test images
            y_test: Test CO2 values

        Returns:
            Dict with mae, rmse, r2 metrics
        """
        y_pred = self.predict(X_test)
        y_true = np.array(y_test)

        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        r2 = r2_score(y_true, y_pred)

        return {
            "mae": float(mae),
            "rmse": float(rmse),
            "r2": float(r2),
        }

    def save(self, path: str | Path) -> None:
        """Save model parameters."""
        import pickle

        with open(path, "wb") as f:
            pickle.dump(self.model, f)

    @classmethod
    def load(cls, path: str | Path) -> "LinearRegressionBaseline":
        """Load model parameters."""
        import pickle

        instance = cls()
        with open(path, "rb") as f:
            instance.model = pickle.load(f)
        instance.is_fitted = True
        return instance


class SimpleNeuralBaseline(nn.Module):
    """Simple neural network baseline.

    A tiny network for comparison with ResNet18.
    """

    def __init__(self, input_size: int = 3 * 256 * 256, hidden_size: int = 128):
        """Initialize simple neural baseline.

        Args:
            input_size: Flattened input size
            hidden_size: Hidden layer size
        """
        super().__init__()

        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor (B, 3, H, W)

        Returns:
            Predictions (B, 1)
        """
        return self.net(x).squeeze(-1)
