"""Multi-modal dataset for CO2 prediction.

Loads TIF files (light, NO2, population) and CO2 labels from Excel.
Each modality maintains its native resolution.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, List, Tuple

import numpy as np
import pandas as pd
import rasterio
import torch
from torch import Tensor
from torch.utils.data import Dataset


# Native resolution for each modality
MODALITY_SHAPES = {
    "light": (512, 512),
    "no2": (128, 128),
    "population": (256, 256),
}


class MultiModalDataset(Dataset):
    """Dataset for multi-modal CO2 prediction.

    Input: 3 modalities at native resolutions (no resizing)
    Output: CO2 emissions value (regression)
    """

    MODALITY_DIRS = {
        "light": "light_data",
        "no2": "NO2_data",
        "population": "population_data",
    }

    def __init__(
        self,
        base_dir: str | Path,
        city_year_pairs: List[tuple],
        co2_mapping: Dict[tuple, float],
        transform: Callable[[Tensor], Tensor] | None = None,
        normalize_co2: bool = True,
    ):
        """Initialize dataset.

        Args:
            base_dir: Base data directory path
            city_year_pairs: List of (city, year) tuples
            co2_mapping: Dict mapping (city, year) to CO2 values
            transform: Optional transform for data augmentation
            normalize_co2: Whether to normalize CO2 values
        """
        self.base_dir = Path(base_dir)
        self.city_year_pairs = city_year_pairs
        self.co2_mapping = co2_mapping
        self.transform = transform
        self.normalize_co2 = normalize_co2

        # Pre-compute file paths
        self.samples = self._build_samples()

        # Compute CO2 normalization stats if needed
        if self.normalize_co2 and len(self.samples) > 0:
            co2_values = [s["co2"] for s in self.samples]
            self.co2_mean = np.mean(co2_values)
            self.co2_std = np.std(co2_values)
        else:
            self.co2_mean = 0.0
            self.co2_std = 1.0

    def _build_samples(self) -> List[dict]:
        """Build list of valid samples with file paths."""
        samples = []

        for city, year in self.city_year_pairs:
            if (city, year) not in self.co2_mapping:
                continue  # Skip if no CO2 label

            # Build paths for each modality
            modalities = {}
            all_exist = True

            for mod_name, mod_dir in self.MODALITY_DIRS.items():
                file_path = self.base_dir / mod_dir / city / f"{year}.tif"
                if not file_path.exists():
                    all_exist = False
                    break
                modalities[mod_name] = file_path

            if all_exist:
                samples.append({
                    "city": city,
                    "year": year,
                    "co2": self.co2_mapping[(city, year)],
                    "paths": modalities,
                })

        return samples

    def _load_tif(self, path: Path) -> np.ndarray:
        """Load single-band TIF file as numpy array.

        Args:
            path: Path to TIF file

        Returns:
            2D numpy array of shape (H, W)
        """
        with rasterio.open(path) as src:
            data = src.read(1)  # Read first band
            # Handle nodata values
            if src.nodata is not None:
                data = np.where(data == src.nodata, 0, data)
            return data

    def _normalize_modality(self, arr: np.ndarray, mod_name: str) -> np.ndarray:
        """Normalize a modality array.

        Uses percentile clipping to handle outliers, then scales to [0, 1].

        Args:
            arr: Input array
            mod_name: Modality name (for potential modality-specific normalization)

        Returns:
            Normalized array
        """
        # Clip extreme values (1st and 99th percentiles)
        p1, p99 = np.percentile(arr, [1, 99])
        clipped = np.clip(arr, p1, p99)

        # Scale to [0, 1]
        if p99 > p1:  # Avoid division by zero
            normalized = (clipped - p1) / (p99 - p1)
        else:
            normalized = np.zeros_like(arr)

        return normalized

    def __len__(self) -> int:
        """Return dataset size."""
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[Dict[str, Tensor], float, dict]:
        """Get a single sample.

        Args:
            idx: Sample index

        Returns:
            Tuple of (modality_dict, co2_value, metadata)
            - modality_dict: Dict with keys "light", "no2", "population", each (1, H, W)
            - co2_value: Float CO2 emissions value
            - metadata: Dict with city, year info
        """
        sample = self.samples[idx]
        modalities = {}

        # Load each modality at its native resolution
        for mod_name in ["light", "no2", "population"]:
            data = self._load_tif(sample["paths"][mod_name])
            normalized = self._normalize_modality(data, mod_name)

            # Convert to tensor and add channel dimension: (1, H, W)
            tensor = torch.from_numpy(normalized).float().unsqueeze(0)
            modalities[mod_name] = tensor

        # Apply transform if provided (same transform to all modalities)
        if self.transform is not None:
            for mod_name in modalities:
                modalities[mod_name] = self.transform(modalities[mod_name])

        # Normalize CO2 value
        if self.normalize_co2:
            co2_value = (float(sample["co2"]) - self.co2_mean) / (self.co2_std + 1e-8)
        else:
            co2_value = float(sample["co2"])

        metadata = {
            "city": sample["city"],
            "year": sample["year"],
            "co2_raw": float(sample["co2"]),  # Store original value
        }

        return modalities, co2_value, metadata


class MultiModalDatasetLegacy(Dataset):
    """Legacy dataset that resizes all modalities to same size.

    Use this for comparison with the original approach.
    """

    MODALITY_DIRS = {
        "light": "light_data",
        "no2": "NO2_data",
        "population": "population_data",
    }

    def __init__(
        self,
        base_dir: str | Path,
        city_year_pairs: List[tuple],
        co2_mapping: Dict[tuple, float],
        target_size: int = 256,
        transform: Callable[[Tensor], Tensor] | None = None,
        normalize_co2: bool = True,
    ):
        """Initialize dataset.

        Args:
            base_dir: Base data directory path
            city_year_pairs: List of (city, year) tuples
            co2_mapping: Dict mapping (city, year) to CO2 values
            target_size: Size to resize all modalities to (H, W)
            transform: Optional transform for data augmentation
            normalize_co2: Whether to normalize CO2 values
        """
        self.base_dir = Path(base_dir)
        self.city_year_pairs = city_year_pairs
        self.co2_mapping = co2_mapping
        self.target_size = target_size
        self.transform = transform
        self.normalize_co2 = normalize_co2

        # Pre-compute file paths
        self.samples = self._build_samples()

        # Compute CO2 normalization stats if needed
        if self.normalize_co2 and len(self.samples) > 0:
            co2_values = [s["co2"] for s in self.samples]
            self.co2_mean = np.mean(co2_values)
            self.co2_std = np.std(co2_values)
        else:
            self.co2_mean = 0.0
            self.co2_std = 1.0

    def _build_samples(self) -> List[dict]:
        """Build list of valid samples with file paths."""
        samples = []

        for city, year in self.city_year_pairs:
            if (city, year) not in self.co2_mapping:
                continue

            modalities = {}
            all_exist = True

            for mod_name, mod_dir in self.MODALITY_DIRS.items():
                file_path = self.base_dir / mod_dir / city / f"{year}.tif"
                if not file_path.exists():
                    all_exist = False
                    break
                modalities[mod_name] = file_path

            if all_exist:
                samples.append({
                    "city": city,
                    "year": year,
                    "co2": self.co2_mapping[(city, year)],
                    "paths": modalities,
                })

        return samples

    def _load_tif(self, path: Path) -> np.ndarray:
        """Load single-band TIF file as numpy array."""
        with rasterio.open(path) as src:
            data = src.read(1)
            if src.nodata is not None:
                data = np.where(data == src.nodata, 0, data)
            return data

    def _resize_array(self, arr: np.ndarray, target_size: int) -> np.ndarray:
        """Resize numpy array using bilinear interpolation."""
        from skimage.transform import resize as skimage_resize

        return skimage_resize(
            arr,
            (target_size, target_size),
            order=1,
            preserve_range=True,
            anti_aliasing=True,
        )

    def __len__(self) -> int:
        """Return dataset size."""
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[Tensor, float, dict]:
        """Get a single sample (legacy format)."""
        sample = self.samples[idx]
        modalities = []

        for mod_name in ["light", "no2", "population"]:
            data = self._load_tif(sample["paths"][mod_name])
            resized = self._resize_array(data, self.target_size)
            modalities.append(resized)

        # Stack modalities as channels: (3, H, W)
        image = np.stack(modalities, axis=0)

        # Normalize each modality independently
        for i in range(3):
            channel_data = image[i]
            p1, p99 = np.percentile(channel_data, [1, 99])
            channel_data = np.clip(channel_data, p1, p99)
            if p99 > p1:
                channel_data = (channel_data - p1) / (p99 - p1)
            image[i] = channel_data

        image = torch.from_numpy(image).float()

        if self.transform is not None:
            image = self.transform(image)

        if self.normalize_co2:
            co2_value = (float(sample["co2"]) - self.co2_mean) / (self.co2_std + 1e-8)
        else:
            co2_value = float(sample["co2"])

        metadata = {
            "city": sample["city"],
            "year": sample["year"],
            "co2_raw": float(sample["co2"]),
        }

        return image, co2_value, metadata


def load_co2_labels(excel_path: str | Path) -> Dict[tuple, float]:
    """Load CO2 labels from Excel file.

    Expected format:
    - First column: city names (format "City, Province" or just "City")
    - Other columns: Years (2005, 2006, etc.)
    - Values: CO2 emissions

    Args:
        excel_path: Path to CO2_data.xlsx

    Returns:
        Dict mapping (city_name, year) to CO2 value
    """
    df = pd.read_excel(excel_path, engine="openpyxl")

    city_col = df.columns[0]
    year_columns = df.columns[1:]

    mapping = {}

    for _, row in df.iterrows():
        city_raw = row[city_col]
        if isinstance(city_raw, str) and "," in city_raw:
            city_name = city_raw.split(",")[0].strip()
        else:
            city_name = str(city_raw).strip()

        for col in year_columns:
            year = str(col)
            co2_value = row[col]

            if pd.notna(co2_value):
                mapping[(city_name, year)] = float(co2_value)

    return mapping


def get_all_city_years(base_dir: str | Path) -> List[tuple]:
    """Get all possible (city, year) pairs from data directory.

    Args:
        base_dir: Base data directory

    Returns:
        List of (city, year) tuples where all modalities exist
    """
    base_path = Path(base_dir)
    city_years = []

    light_dir = base_path / "light_data"

    if not light_dir.exists():
        return []

    for city_dir in light_dir.iterdir():
        if not city_dir.is_dir():
            continue

        city = city_dir.name
        for tif_file in city_dir.glob("*.tif"):
            year = tif_file.stem
            city_years.append((city, year))

    return sorted(city_years)
