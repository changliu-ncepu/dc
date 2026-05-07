#!/usr/bin/env python
"""Evaluation script for multi-resolution CO2 prediction model.

Usage:
    python scripts/04_evaluate_multires.py [--checkpoint CHECKPOINT] [--split {val,test}]
"""

import argparse
from pathlib import Path
import sys

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
import yaml
from torch import autocast
from torch.utils.data import DataLoader

from src.data.dataset import MultiModalDataset, get_all_city_years, load_co2_labels
from src.data.preprocessing import train_val_test_split
from src.models.multires_co2 import create_model
from src.training.trainer_multires import collate_multires
from src.utils.metrics import compute_all_metrics, plot_predictions, plot_per_city_errors


def load_config(config_path: str = "config.yaml") -> dict:
    """Load configuration from YAML file."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Evaluate multi-resolution CO2 prediction model")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config file")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to model checkpoint")
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"], help="Data split to evaluate")
    parser.add_argument("--output", type=str, default=None, help="Output directory for plots")
    parser.add_argument("--batch-size", type=int, default=None, help="Batch size for evaluation")
    return parser.parse_args()


def get_checkpoint_path(config: dict, arg_path: str | None) -> Path:
    """Determine checkpoint path.

    Args:
        config: Configuration dict
        arg_path: Path from command line argument

    Returns:
        Path to checkpoint
    """
    if arg_path:
        return Path(arg_path)

    default_path = Path(config["checkpointing"]["save_dir"]) / "best_model.pt"
    if not default_path.exists():
        raise FileNotFoundError(
            f"No checkpoint found at {default_path}. "
            "Please specify --checkpoint or train a model first."
        )
    return default_path


def get_device() -> torch.device:
    """Get evaluation device."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using CUDA: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("Using CPU")
    return device


def main():
    """Run evaluation."""
    args = parse_args()
    config = load_config(args.config)

    data_config = config["data"]
    prep_config = config["preprocessing"]
    train_config = config["training"]
    model_config = config["model"]
    hw_config = config["hardware"]

    print("=" * 60)
    print(f"MULTI-RESOLUTION CO2 PREDICTION MODEL EVALUATION ({args.split.upper()} SET)")
    print("=" * 60)
    print("\nModality resolutions:")
    print("  Light:      512 x 512")
    print("  NO2:        128 x 128")
    print("  Population: 256 x 256")

    # Get checkpoint path
    checkpoint_path = get_checkpoint_path(config, args.checkpoint)
    print(f"\nLoading checkpoint: {checkpoint_path}")

    # Device
    device = get_device()

    # Load data
    print("\nLoading data...")
    base_dir = Path(data_config["base_dir"])
    co2_mapping = load_co2_labels(base_dir / data_config["co2_file"])
    all_pairs = get_all_city_years(base_dir)

    # Split data
    split_method = prep_config.get("split_method", "city")
    print(f"Splitting data by: {split_method}")

    train_pairs, val_pairs, test_pairs = train_val_test_split(
        all_pairs,
        train_split=prep_config["train_split"],
        val_split=prep_config["val_split"],
        test_split=prep_config["test_split"],
        random_seed=prep_config["random_seed"],
        method=split_method,
    )

    # Select split
    if args.split == "val":
        eval_pairs = val_pairs
    else:
        eval_pairs = test_pairs

    print(f"Evaluating on {len(eval_pairs)} samples")

    # Create dataset and loader (multi-resolution, no target_size)
    eval_dataset = MultiModalDataset(
        base_dir=base_dir,
        city_year_pairs=eval_pairs,
        co2_mapping=co2_mapping,
        normalize_co2=True,
    )

    batch_size = args.batch_size or train_config["batch_size"]
    eval_loader = DataLoader(
        eval_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=hw_config["num_workers"],
        pin_memory=hw_config["pin_memory"],
        collate_fn=collate_multires,
    )

    # Load multi-resolution model
    model = create_model(
        base_features=model_config.get("base_features", 32),
        dropout=model_config.get("dropout", 0.3),
    )

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    print("\nModel loaded successfully")

    # Print checkpoint info
    if "epoch" in checkpoint:
        print(f"Trained for {checkpoint['epoch']} epochs")

    # Evaluate
    print("\nRunning inference...")
    all_predictions = []
    all_targets = []
    all_metadata = []

    with torch.no_grad():
        for modalities, co2_values, metadata in eval_loader:
            # Move modalities to device
            light = modalities["light"].to(device)
            no2 = modalities["no2"].to(device)
            population = modalities["population"].to(device)

            # Forward pass
            if hw_config.get("mixed_precision", True):
                with autocast(device_type=device.type):
                    predictions = model(light, no2, population)
            else:
                predictions = model(light, no2, population)

            all_predictions.append(predictions.cpu())
            all_targets.append(co2_values)
            all_metadata.extend(metadata)

    all_predictions = torch.cat(all_predictions).numpy()
    all_targets = torch.cat(all_targets).numpy()

    # Denormalize predictions and targets
    co2_mean = eval_dataset.co2_mean
    co2_std = eval_dataset.co2_std

    predictions_denorm = all_predictions * co2_std + co2_mean
    targets_denorm = all_targets * co2_std + co2_mean

    # Compute metrics on denormalized values
    metrics = compute_all_metrics(targets_denorm, predictions_denorm)

    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    print(f"\nMAE:  {metrics['mae']:.4f}")
    print(f"RMSE: {metrics['rmse']:.4f}")
    print(f"R²:   {metrics['r2']:.4f}")
    print(f"MAPE: {metrics['mape']:.2f}%")

    # Checkpoint metrics if available
    if "metrics" in checkpoint:
        print(f"\nCheckpoint metrics (validation):")
        for key, value in checkpoint["metrics"].items():
            print(f"  {key}: {value:.4f}")

    # Save plots
    output_dir = Path(args.output) if args.output else Path(config["checkpointing"]["save_dir"])
    output_dir.mkdir(exist_ok=True)

    # Predictions vs actual
    plot_path = output_dir / f"{args.split}_predictions.png"
    plot_predictions(
        targets_denorm,
        predictions_denorm,
        save_path=plot_path,
        title=f"CO₂ Prediction Results ({args.split.upper()} Set) - Multi-Resolution",
    )

    # Per-city errors
    city_error_path = output_dir / f"{args.split}_per_city_errors.png"
    cities = [m["city"] for m in all_metadata]
    plot_per_city_errors(
        cities,
        targets_denorm,
        predictions_denorm,
        save_path=city_error_path,
    )

    # Save predictions with details
    predictions_path = output_dir / f"{args.split}_predictions.txt"
    with open(predictions_path, "w") as f:
        f.write("City\tYear\tActual\tPredicted\tError\n")
        for metadata, actual, pred in zip(all_metadata, targets_denorm, predictions_denorm):
            city = metadata["city"]
            year = metadata["year"]
            error = abs(actual - pred)
            f.write(f"{city}\t{year}\t{actual:.2f}\t{pred:.2f}\t{error:.2f}\n")

    print(f"\nPredictions saved to: {predictions_path}")

    print("\n" + "=" * 60)
    print("Evaluation complete!")
    print("=" * 60)

    return 0


if __name__ == "__main__":
    exit(main())
