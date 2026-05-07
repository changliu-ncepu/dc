#!/usr/bin/env python
"""Run baseline linear regression model.

Establishes performance floor and validates data pipeline.

Usage:
    python scripts/02_baseline.py
"""

from pathlib import Path
import sys

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
import yaml
from tqdm import tqdm

from src.data.dataset import MultiModalDatasetLegacy, get_all_city_years, load_co2_labels
from src.data.preprocessing import train_val_test_split
from src.models.baseline import LinearRegressionBaseline
from src.utils.metrics import mae, rmse, r2_score


def load_config(config_path: str = "config.yaml") -> dict:
    """Load configuration from YAML file."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    """Run baseline experiment."""
    print("=" * 60)
    print("BASELINE EXPERIMENT: Linear Regression")
    print("=" * 60)

    config = load_config()
    data_config = config["data"]
    prep_config = config["preprocessing"]

    base_dir = Path(data_config["base_dir"])
    target_size = prep_config["target_size"]

    # Load data
    print("\nLoading data...")
    co2_mapping = load_co2_labels(base_dir / data_config["co2_file"])
    all_pairs = get_all_city_years(base_dir)

    print(f"  Total city-year pairs: {len(all_pairs)}")
    print(f"  CO2 labels loaded: {len(co2_mapping)}")

    # Split data
    train_pairs, val_pairs, test_pairs = train_val_test_split(
        all_pairs,
        train_split=prep_config["train_split"],
        val_split=prep_config["val_split"],
        test_split=prep_config["test_split"],
        random_seed=prep_config["random_seed"],
    )

    print(f"\nData split:")
    print(f"  Train: {len(train_pairs)}")
    print(f"  Val:   {len(val_pairs)}")
    print(f"  Test:  {len(test_pairs)}")

    # Create datasets
    train_dataset = MultiModalDatasetLegacy(
        base_dir=base_dir,
        city_year_pairs=train_pairs,
        co2_mapping=co2_mapping,
        target_size=target_size,
    )

    test_dataset = MultiModalDatasetLegacy(
        base_dir=base_dir,
        city_year_pairs=test_pairs,
        co2_mapping=co2_mapping,
        target_size=target_size,
    )

    print(f"\nTrain samples: {len(train_dataset)}")
    print(f"Test samples:  {len(test_dataset)}")

    # Prepare data for sklearn
    print("\nPreparing features...")
    X_train = []
    y_train = []

    for i in tqdm(range(len(train_dataset)), desc="Loading train"):
        img, co2, _ = train_dataset[i]
        X_train.append(img)
        y_train.append(co2)

    X_test = []
    y_test = []

    for i in tqdm(range(len(test_dataset)), desc="Loading test"):
        img, co2, _ = test_dataset[i]
        X_test.append(img)
        y_test.append(co2)

    # Train baseline
    print("\nTraining linear regression baseline...")
    baseline = LinearRegressionBaseline()
    baseline.fit(X_train, y_train)

    # Evaluate
    print("\nEvaluating...")
    train_metrics = baseline.evaluate(X_train, y_train)
    test_metrics = baseline.evaluate(X_test, y_test)

    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    print(f"\nTraining set:")
    print(f"  MAE:  {train_metrics['mae']:.4f}")
    print(f"  RMSE: {train_metrics['rmse']:.4f}")
    print(f"  R²:   {train_metrics['r2']:.4f}")

    print(f"\nTest set:")
    print(f"  MAE:  {test_metrics['mae']:.4f}")
    print(f"  RMSE: {test_metrics['rmse']:.4f}")
    print(f"  R²:   {test_metrics['r2']:.4f}")

    # Save baseline
    baseline_path = Path("checkpoints") / "baseline.pkl"
    baseline_path.parent.mkdir(exist_ok=True)
    baseline.save(baseline_path)
    print(f"\nBaseline saved to: {baseline_path}")

    print("\n" + "=" * 60)
    print("Baseline complete!")
    print("=" * 60)

    return 0


if __name__ == "__main__":
    exit(main())
