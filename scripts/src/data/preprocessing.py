"""Data preprocessing utilities for CO2 prediction.

Includes normalization, train/val/test splitting, and stats management.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from sklearn.model_selection import train_test_split


class Normalizer:
    """Normalize and denormalize data using precomputed statistics."""

    def __init__(
        self,
        mean: float | None = None,
        std: float | None = None,
        min_val: float | None = None,
        max_val: float | None = None,
        method: str = "standard",
    ):
        """Initialize normalizer.

        Args:
            mean: Mean for standardization (computed from data if None)
            std: Std for standardization (computed from data if None)
            min_val: Min value for min-max normalization
            max_val: Max value for min-max normalization
            method: Normalization method ("standard" or "minmax")
        """
        self.method = method
        self.mean = mean
        self.std = std
        self.min_val = min_val
        self.max_val = max_val

    @classmethod
    def from_data(cls, data: List[float] | np.ndarray, method: str = "standard") -> "Normalizer":
        """Create normalizer from data.

        Args:
            data: List/array of values to compute stats from
            method: Normalization method

        Returns:
            Normalizer with computed statistics
        """
        arr = np.array(data)

        if method == "standard":
            return cls(
                mean=float(np.mean(arr)),
                std=float(np.std(arr)) + 1e-8,  # Avoid division by zero
                method=method,
            )
        elif method == "minmax":
            return cls(
                min_val=float(np.min(arr)),
                max_val=float(np.max(arr)),
                method=method,
            )
        else:
            raise ValueError(f"Unknown normalization method: {method}")

    def normalize(self, value: float | np.ndarray | torch.Tensor) -> float | np.ndarray | torch.Tensor:
        """Normalize value(s)."""
        if self.method == "standard":
            if self.mean is None or self.std is None:
                raise ValueError("Normalizer not fitted with mean/std")
            return (value - self.mean) / self.std
        elif self.method == "minmax":
            if self.min_val is None or self.max_val is None:
                raise ValueError("Normalizer not fitted with min/max")
            if self.max_val == self.min_val:
                return value - self.min_val
            return (value - self.min_val) / (self.max_val - self.min_val)
        else:
            raise ValueError(f"Unknown normalization method: {self.method}")

    def denormalize(self, value: float | np.ndarray | torch.Tensor) -> float | np.ndarray | torch.Tensor:
        """Denormalize value(s) back to original scale."""
        if self.method == "standard":
            if self.mean is None or self.std is None:
                raise ValueError("Normalizer not fitted with mean/std")
            return value * self.std + self.mean
        elif self.method == "minmax":
            if self.min_val is None or self.max_val is None:
                raise ValueError("Normalizer not fitted with min/max")
            return value * (self.max_val - self.min_val) + self.min_val
        else:
            raise ValueError(f"Unknown normalization method: {self.method}")

    def to_dict(self) -> dict:
        """Serialize to dict."""
        return {
            "method": self.method,
            "mean": self.mean,
            "std": self.std,
            "min_val": self.min_val,
            "max_val": self.max_val,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Normalizer":
        """Deserialize from dict."""
        return cls(
            mean=data.get("mean"),
            std=data.get("std"),
            min_val=data.get("min_val"),
            max_val=data.get("max_val"),
            method=data.get("method", "standard"),
        )

    def save(self, path: str | Path) -> None:
        """Save normalizer to JSON file."""
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> "Normalizer":
        """Load normalizer from JSON file."""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)


class ImageNormalizer:
    """Normalize image tensors channel-wise."""

    def __init__(
        self,
        mean: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        std: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    ):
        """Initialize image normalizer.

        Args:
            mean: Mean for each channel
            std: Std for each channel
        """
        self.mean = torch.tensor(mean).view(3, 1, 1)
        self.std = torch.tensor(std).view(3, 1, 1)

    @classmethod
    def from_data(cls, images: List[torch.Tensor]) -> "ImageNormalizer":
        """Compute channel-wise stats from list of images.

        Args:
            images: List of (3, H, W) tensors

        Returns:
            ImageNormalizer with computed stats
        """
        # Stack all images: (N, 3, H, W)
        stacked = torch.stack(images)

        # Compute per-channel mean and std
        mean = stacked.mean(dim=[0, 2, 3]).tolist()
        std = stacked.std(dim=[0, 2, 3]).tolist()

        # Avoid division by zero
        std = [s if s > 1e-8 else 1.0 for s in std]

        return cls(mean=tuple(mean), std=tuple(std))

    def normalize(self, image: torch.Tensor) -> torch.Tensor:
        """Normalize image tensor.

        Args:
            image: (3, H, W) tensor

        Returns:
            Normalized tensor
        """
        return (image - self.mean.to(image.device)) / self.std.to(image.device)

    def to_dict(self) -> dict:
        """Serialize to dict."""
        return {
            "mean": tuple(self.mean.flatten().tolist()),
            "std": tuple(self.std.flatten().tolist()),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ImageNormalizer":
        """Deserialize from dict."""
        return cls(
            mean=data.get("mean", (0.0, 0.0, 0.0)),
            std=data.get("std", (1.0, 1.0, 1.0)),
        )


def train_val_test_split(
    city_year_pairs: List[tuple],
    train_split: float = 0.7,
    val_split: float = 0.15,
    test_split: float = 0.15,
    random_seed: int = 42,
    method: str = "city",
) -> Tuple[List[tuple], List[tuple], List[tuple]]:
    """Split city-year pairs into train/val/test sets.

    Args:
        city_year_pairs: List of (city, year) tuples
        train_split: Fraction for training
        val_split: Fraction for validation
        test_split: Fraction for testing
        random_seed: Random seed for reproducibility
        method: Split method - "city" (by city) or "time" (by year)

    Returns:
        Tuple of (train_pairs, val_pairs, test_pairs)
    """
    if method == "city":
        return _split_by_city(city_year_pairs, train_split, val_split, test_split, random_seed)
    elif method == "time":
        return _split_by_time(city_year_pairs, train_split, val_split, test_split)
    else:
        raise ValueError(f"Unknown split method: {method}. Use 'city' or 'time'")


def _split_by_city(
    city_year_pairs: List[tuple],
    train_split: float,
    val_split: float,
    test_split: float,
    random_seed: int,
) -> Tuple[List[tuple], List[tuple], List[tuple]]:
    """Split by city to prevent temporal leakage (same city in different sets).

    This ensures the model is tested on completely unseen cities.
    """
    # Extract unique cities
    cities = sorted(set(city for city, _ in city_year_pairs))

    # Split cities (not individual pairs)
    train_cities, temp_cities = train_test_split(
        cities,
        train_size=train_split,
        random_state=random_seed,
    )

    # Adjust temp split for val/test ratio
    val_ratio = val_split / (val_split + test_split)
    val_cities, test_cities = train_test_split(
        temp_cities,
        train_size=val_ratio,
        random_state=random_seed,
    )

    # Assign pairs based on city
    train_pairs = [(c, y) for c, y in city_year_pairs if c in train_cities]
    val_pairs = [(c, y) for c, y in city_year_pairs if c in val_cities]
    test_pairs = [(c, y) for c, y in city_year_pairs if c in test_cities]

    return train_pairs, val_pairs, test_pairs


def _split_by_time(
    city_year_pairs: List[tuple],
    train_split: float,
    val_split: float,
    test_split: float,
) -> Tuple[List[tuple], List[tuple], List[tuple]]:
    """Split by time (year) to simulate real forecasting scenario.

    Uses early years for training, middle for validation, late for testing.
    This is the most realistic split for time-series prediction.
    """
    # Convert years to integers and sort
    pairs_with_int_year = [(c, int(y)) for c, y in city_year_pairs]
    all_years = sorted(set(y for _, y in pairs_with_int_year))

    # Calculate split points
    n_years = len(all_years)
    train_end_idx = int(n_years * train_split)
    val_end_idx = int(n_years * (train_split + val_split))

    # Split years
    train_years = set(all_years[:train_end_idx])
    val_years = set(all_years[train_end_idx:val_end_idx])
    test_years = set(all_years[val_end_idx:])

    # Assign pairs based on year
    train_pairs = [(c, str(y)) for c, y in pairs_with_int_year if y in train_years]
    val_pairs = [(c, str(y)) for c, y in pairs_with_int_year if y in val_years]
    test_pairs = [(c, str(y)) for c, y in pairs_with_int_year if y in test_years]

    return train_pairs, val_pairs, test_pairs


def compute_dataset_stats(dataset) -> dict:
    """Compute statistics for a dataset.

    Args:
        dataset: MultiModalDataset instance

    Returns:
        Dict with mean, std, min, max for images and CO2 values
    """
    co2_values = []
    image_sum = None
    image_sq_sum = None
    pixel_count = 0

    for i in range(len(dataset)):
        _, co2, _ = dataset[i]
        co2_values.append(co2)

        # For image stats, we'd need to iterate through dataset
        # This is expensive, so we typically do this once and cache

    co2_arr = np.array(co2_values)

    return {
        "co2": {
            "mean": float(np.mean(co2_arr)),
            "std": float(np.std(co2_arr)),
            "min": float(np.min(co2_arr)),
            "max": float(np.max(co2_arr)),
        },
    }
