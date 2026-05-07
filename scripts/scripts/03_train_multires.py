#!/usr/bin/env python
"""Training script for multi-resolution CO2 prediction model.

Each modality (light, NO2, population) maintains its native resolution.

Usage:
    python scripts/03_train_multires.py [--config CONFIG] [--epochs EPOCHS]
"""

import argparse
from pathlib import Path
import sys

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
import yaml
from torch.utils.data import DataLoader

from src.data.dataset import MultiModalDataset, get_all_city_years, load_co2_labels
from src.data.preprocessing import train_val_test_split
from src.models.multires_co2 import create_model
from src.training.trainer_multires import collate_multires, create_trainer_multires
from src.utils.metrics import plot_training_history


def load_config(config_path: str = "config.yaml") -> dict:
    """Load configuration from YAML file."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Train multi-resolution CO2 prediction model")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config file")
    parser.add_argument("--epochs", type=int, default=None, help="Number of epochs (overrides config)")
    parser.add_argument("--batch-size", type=int, default=None, help="Batch size (overrides config)")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate (overrides config)")
    parser.add_argument("--device", type=str, default=None, help="Device to train on (auto if not specified)")
    parser.add_argument("--base-features", type=int, default=None, help="Base features for model")
    parser.add_argument("--dropout", type=float, default=None, help="Dropout rate")
    parser.add_argument("--model", type=str, default=None, help="Model variant (multires_co2, multires_co2_large)")
    return parser.parse_args()


def get_device(device_arg: str | None = None) -> torch.device:
    """Get training device.

    Args:
        device_arg: Optional device argument from command line

    Returns:
        torch.device
    """
    if device_arg:
        return torch.device(device_arg)

    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using CUDA device: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        device = torch.device("cpu")
        print("Using CPU")

    return device


def main():
    """Run training."""
    args = parse_args()
    config = load_config(args.config)

    # Override config with command line arguments
    if args.epochs is not None:
        config["training"]["epochs"] = args.epochs
    if args.batch_size is not None:
        config["training"]["batch_size"] = args.batch_size
    if args.lr is not None:
        config["training"]["learning_rate"] = args.lr

    data_config = config["data"]
    prep_config = config["preprocessing"]
    train_config = config["training"]
    model_config = config["model"]
    hw_config = config["hardware"]

    print("=" * 60)
    print("MULTI-RESOLUTION CO2 PREDICTION MODEL TRAINING")
    print("=" * 60)
    print("\nModality resolutions:")
    print("  Light:      512 x 512")
    print("  NO2:        128 x 128")
    print("  Population: 256 x 256")

    # Device
    device = get_device(args.device)

    # Load data
    print("\nLoading data...")
    base_dir = Path(data_config["base_dir"])
    co2_mapping = load_co2_labels(base_dir / data_config["co2_file"])
    all_pairs = get_all_city_years(base_dir)

    print(f"  Total city-year pairs: {len(all_pairs)}")
    print(f"  CO2 labels loaded: {len(co2_mapping)}")

    # Split data
    split_method = prep_config.get("split_method", "city")
    print(f"\nSplitting data by: {split_method}")

    train_pairs, val_pairs, test_pairs = train_val_test_split(
        all_pairs,
        train_split=prep_config["train_split"],
        val_split=prep_config["val_split"],
        test_split=prep_config["test_split"],
        random_seed=prep_config["random_seed"],
        method=split_method,
    )

    # Show year ranges for each split
    if split_method == "time":
        train_years = sorted(set(y for _, y in train_pairs))
        val_years = sorted(set(y for _, y in val_pairs))
        test_years = sorted(set(y for _, y in test_pairs))
        print(f"\nYear ranges:")
        print(f"  Train: {train_years[0]}-{train_years[-1]} ({len(train_years)} years)")
        print(f"  Val:   {val_years[0]}-{val_years[-1]} ({len(val_years)} years)")
        print(f"  Test:  {test_years[0]}-{test_years[-1]} ({len(test_years)} years)")

    print(f"\nData split:")
    print(f"  Train: {len(train_pairs)}")
    print(f"  Val:   {len(val_pairs)}")
    print(f"  Test:  {len(test_pairs)}")

    # Create datasets (no target_size needed for multi-resolution)
    train_dataset = MultiModalDataset(
        base_dir=base_dir,
        city_year_pairs=train_pairs,
        co2_mapping=co2_mapping,
        normalize_co2=True,
    )

    # Create validation dataset with training stats
    val_dataset = MultiModalDataset(
        base_dir=base_dir,
        city_year_pairs=val_pairs,
        co2_mapping=co2_mapping,
        normalize_co2=True,
    )
    # Use training set statistics for validation
    val_dataset.co2_mean = train_dataset.co2_mean
    val_dataset.co2_std = train_dataset.co2_std

    print(f"\nDataset sizes:")
    print(f"  Train: {len(train_dataset)}")
    print(f"  Val:   {len(val_dataset)}")
    print(f"CO2 stats (from train): mean={train_dataset.co2_mean:.2f}, std={train_dataset.co2_std:.2f}")

    # Create data loaders with custom collate function
    train_loader = DataLoader(
        train_dataset,
        batch_size=train_config["batch_size"],
        shuffle=True,
        num_workers=hw_config["num_workers"],
        pin_memory=hw_config["pin_memory"],
        drop_last=False,
        collate_fn=collate_multires,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=train_config["batch_size"],
        shuffle=False,
        num_workers=hw_config["num_workers"],
        pin_memory=hw_config["pin_memory"],
        collate_fn=collate_multires,
    )

    # Create model
    model_name = args.model or model_config.get("multires_name", "multires_co2")
    print(f"\nCreating model: {model_name}")

    base_features = args.base_features or model_config.get("base_features", 32)
    dropout = args.dropout or model_config.get("dropout", 0.3)

    model = create_model(
        model_name=model_name,
        base_features=base_features,
        dropout=dropout,
    )

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Base features: {base_features}")
    print(f"  Dropout: {dropout}")
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")

    # Create trainer
    trainer = create_trainer_multires(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        learning_rate=train_config["learning_rate"],
        weight_decay=train_config["weight_decay"],
        device=device,
        checkpoint_dir=config["checkpointing"]["save_dir"],
        gradient_accumulation_steps=train_config["gradient_accumulation_steps"],
        mixed_precision=hw_config["mixed_precision"],
        early_stopping_patience=train_config["early_stopping_patience"],
    )

    # Train
    print("\n" + "=" * 60)
    print("Starting training...")
    print("=" * 60 + "\n")

    history = trainer.train(train_config["epochs"])

    # Save history
    trainer.save_history()

    # Plot training curves
    plot_path = Path(config["checkpointing"]["save_dir"]) / "training_history_multires.png"
    plot_training_history(history, save_path=plot_path)

    print("\n" + "=" * 60)
    print("Training complete!")
    print("=" * 60)
    print(f"\nBest validation loss: {trainer.best_val_loss:.4f}")
    print(f"Model saved to: {Path(config['checkpointing']['save_dir']) / 'best_model.pt'}")
    print(f"History saved to: {Path(config['checkpointing']['save_dir']) / 'history.json'}")

    return 0


if __name__ == "__main__":
    exit(main())
