"""Training pipeline for multi-resolution CO2 prediction model.

Handles the new data format where each modality has its own resolution.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import torch
import torch.nn as nn
from torch.amp import autocast, GradScaler
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from tqdm import tqdm


def collate_multires(batch: List) -> tuple:
    """Collate function for multi-resolution batches.

    Args:
        batch: List of (modality_dict, co2_value, metadata) tuples

    Returns:
        Tuple of (batched_modalities, co2_tensor, metadata_list)
        - batched_modalities: Dict with keys "light", "no2", "population"
        - co2_tensor: (B,) tensor
        - metadata_list: List of metadata dicts
    """
    modalities_batch = {"light": [], "no2": [], "population": []}
    co2_batch = []
    metadata_batch = []

    for modalities, co2_value, metadata in batch:
        modalities_batch["light"].append(modalities["light"])
        modalities_batch["no2"].append(modalities["no2"])
        modalities_batch["population"].append(modalities["population"])
        co2_batch.append(co2_value)
        metadata_batch.append(metadata)

    # Stack each modality into a batch
    batched = {
        "light": torch.stack(modalities_batch["light"]),
        "no2": torch.stack(modalities_batch["no2"]),
        "population": torch.stack(modalities_batch["population"]),
    }
    co2_tensor = torch.tensor(co2_batch, dtype=torch.float32)

    return batched, co2_tensor, metadata_batch


class TrainerMultiRes:
    """Trainer for multi-resolution CO2 prediction model.

    Handles training loop, validation, checkpointing, and early stopping.
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module,
        device: str | torch.device = "cuda",
        checkpoint_dir: str | Path = "checkpoints",
        gradient_accumulation_steps: int = 1,
        mixed_precision: bool = True,
        early_stopping_patience: int = 10,
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
    ):
        """Initialize trainer.

        Args:
            model: Model to train (must accept light, no2, population separately)
            train_loader: Training data loader
            val_loader: Validation data loader
            optimizer: Optimizer
            criterion: Loss function
            device: Device to train on
            checkpoint_dir: Directory for saving checkpoints
            gradient_accumulation_steps: Steps for gradient accumulation
            mixed_precision: Use mixed precision training
            early_stopping_patience: Epochs to wait for improvement
            scheduler: Optional learning rate scheduler
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.criterion = criterion.to(device)
        self.device = device
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(exist_ok=True)
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.mixed_precision = mixed_precision
        self.early_stopping_patience = early_stopping_patience
        self.scheduler = scheduler

        self.scaler = GradScaler() if mixed_precision else None
        self.history: Dict[str, List[float]] = {
            "train_loss": [],
            "val_loss": [],
            "val_mae": [],
            "val_rmse": [],
            "val_r2": [],
            "learning_rate": [],
        }
        self.best_val_loss = float("inf")
        self.epochs_without_improvement = 0

    def _train_epoch(self, epoch: int) -> float:
        """Train for one epoch.

        Args:
            epoch: Current epoch number

        Returns:
            Average training loss
        """
        self.model.train()
        total_loss = 0.0
        self.optimizer.zero_grad()

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch} [Train]")
        for batch_idx, (modalities, co2_values, _) in enumerate(pbar):
            # Move each modality to device
            light = modalities["light"].to(self.device)
            no2 = modalities["no2"].to(self.device)
            population = modalities["population"].to(self.device)
            co2_values = co2_values.to(self.device)

            # Forward pass
            if self.mixed_precision:
                with autocast(device_type=self.device.type):
                    predictions = self.model(light, no2, population)
                    loss = self.criterion(predictions, co2_values)
                    loss = loss / self.gradient_accumulation_steps
            else:
                predictions = self.model(light, no2, population)
                loss = self.criterion(predictions, co2_values)
                loss = loss / self.gradient_accumulation_steps

            # Backward pass
            if self.mixed_precision:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()

            # Update weights
            if (batch_idx + 1) % self.gradient_accumulation_steps == 0:
                if self.mixed_precision:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()
                self.optimizer.zero_grad()

            total_loss += loss.item() * self.gradient_accumulation_steps
            pbar.set_postfix({"loss": loss.item() * self.gradient_accumulation_steps})

        return total_loss / len(self.train_loader)

    @torch.no_grad()
    def _validate(self) -> Dict[str, float]:
        """Run validation.

        Returns:
            Dict with validation metrics
        """
        self.model.eval()
        total_loss = 0.0
        all_predictions = []
        all_targets = []

        for modalities, co2_values, _ in tqdm(self.val_loader, desc="Validation"):
            light = modalities["light"].to(self.device)
            no2 = modalities["no2"].to(self.device)
            population = modalities["population"].to(self.device)
            co2_values = co2_values.to(self.device)

            if self.mixed_precision:
                with autocast(device_type=self.device.type):
                    predictions = self.model(light, no2, population)
                    loss = self.criterion(predictions, co2_values)
            else:
                predictions = self.model(light, no2, population)
                loss = self.criterion(predictions, co2_values)

            total_loss += loss.item()
            all_predictions.append(predictions.cpu())
            all_targets.append(co2_values.cpu())

        # Compute metrics
        all_predictions = torch.cat(all_predictions).numpy()
        all_targets = torch.cat(all_targets).numpy()

        from src.utils.metrics import mae, rmse, r2_score

        metrics = {
            "loss": total_loss / len(self.val_loader),
            "mae": mae(all_targets, all_predictions),
            "rmse": rmse(all_targets, all_predictions),
            "r2": r2_score(all_targets, all_predictions),
        }

        return metrics

    def train(self, num_epochs: int) -> Dict[str, List[float]]:
        """Run full training loop.

        Args:
            num_epochs: Number of epochs to train

        Returns:
            Training history
        """
        print(f"Training on device: {self.device}")
        print(f"Mixed precision: {self.mixed_precision}")
        print(f"Gradient accumulation: {self.gradient_accumulation_steps}")
        print(f"Effective batch size: {self.train_loader.batch_size * self.gradient_accumulation_steps}")

        for epoch in range(1, num_epochs + 1):
            # Train
            train_loss = self._train_epoch(epoch)

            # Validate
            val_metrics = self._validate()

            # Update scheduler
            current_lr = self.optimizer.param_groups[0]["lr"]
            if self.scheduler is not None:
                if isinstance(self.scheduler, ReduceLROnPlateau):
                    self.scheduler.step(val_metrics["loss"])
                else:
                    self.scheduler.step()
                current_lr = self.optimizer.param_groups[0]["lr"]

            # Log history
            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_metrics["loss"])
            self.history["val_mae"].append(val_metrics["mae"])
            self.history["val_rmse"].append(val_metrics["rmse"])
            self.history["val_r2"].append(val_metrics["r2"])
            self.history["learning_rate"].append(current_lr)

            # Print summary
            print(f"\nEpoch {epoch}/{num_epochs}")
            print(f"  Train Loss: {train_loss:.4f}")
            print(f"  Val Loss:   {val_metrics['loss']:.4f}")
            print(f"  Val MAE:    {val_metrics['mae']:.4f}")
            print(f"  Val RMSE:   {val_metrics['rmse']:.4f}")
            print(f"  Val R²:     {val_metrics['r2']:.4f}")
            print(f"  LR:         {current_lr:.6f}")

            # Checkpointing
            if val_metrics["loss"] < self.best_val_loss:
                self.best_val_loss = val_metrics["loss"]
                self.epochs_without_improvement = 0
                self._save_checkpoint(epoch, val_metrics)
                print(f"  * New best model saved!")
            else:
                self.epochs_without_improvement += 1
                print(f"  No improvement for {self.epochs_without_improvement} epochs")

            # Early stopping
            if self.epochs_without_improvement >= self.early_stopping_patience:
                print(f"\nEarly stopping triggered after {epoch} epochs")
                break

        return self.history

    def _save_checkpoint(self, epoch: int, metrics: Dict[str, float]) -> None:
        """Save model checkpoint.

        Args:
            epoch: Current epoch
            metrics: Validation metrics
        """
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "metrics": metrics,
            "history": self.history,
        }

        if self.scaler is not None:
            checkpoint["scaler_state_dict"] = self.scaler.state_dict()

        save_path = self.checkpoint_dir / "best_model.pt"
        torch.save(checkpoint, save_path)

    def save_history(self) -> None:
        """Save training history to JSON."""
        history_path = self.checkpoint_dir / "history.json"
        with open(history_path, "w") as f:
            json.dump(self.history, f, indent=2)


def create_trainer_multires(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    learning_rate: float = 0.001,
    weight_decay: float = 1e-4,
    **kwargs,
) -> TrainerMultiRes:
    """Create trainer for multi-resolution model with default optimizer and criterion.

    Args:
        model: Model to train
        train_loader: Training data loader
        val_loader: Validation data loader
        learning_rate: Learning rate
        weight_decay: Weight decay for AdamW
        **kwargs: Additional arguments for TrainerMultiRes

    Returns:
        Configured TrainerMultiRes instance
    """
    optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    criterion = nn.MSELoss()
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)

    return TrainerMultiRes(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        criterion=criterion,
        scheduler=scheduler,
        **kwargs,
    )
