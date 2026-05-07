"""Evaluation metrics and visualization for CO2 prediction.

Includes MAE, RMSE, R², and plotting utilities.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import torch


def mae(y_true: np.ndarray | torch.Tensor, y_pred: np.ndarray | torch.Tensor) -> float:
    """Mean Absolute Error.

    Args:
        y_true: Ground truth values
        y_pred: Predicted values

    Returns:
        MAE value
    """
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.detach().cpu().numpy()
    if isinstance(y_pred, torch.Tensor):
        y_pred = y_pred.detach().cpu().numpy()

    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: np.ndarray | torch.Tensor, y_pred: np.ndarray | torch.Tensor) -> float:
    """Root Mean Squared Error.

    Args:
        y_true: Ground truth values
        y_pred: Predicted values

    Returns:
        RMSE value
    """
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.detach().cpu().numpy()
    if isinstance(y_pred, torch.Tensor):
        y_pred = y_pred.detach().cpu().numpy()

    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def r2_score(y_true: np.ndarray | torch.Tensor, y_pred: np.ndarray | torch.Tensor) -> float:
    """R² (coefficient of determination) score.

    Args:
        y_true: Ground truth values
        y_pred: Predicted values

    Returns:
        R² value
    """
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.detach().cpu().numpy()
    if isinstance(y_pred, torch.Tensor):
        y_pred = y_pred.detach().cpu().numpy()

    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)

    if ss_tot == 0:
        return 0.0

    return float(1.0 - (ss_res / ss_tot))


def mape(y_true: np.ndarray | torch.Tensor, y_pred: np.ndarray | torch.Tensor) -> float:
    """Mean Absolute Percentage Error.

    Args:
        y_true: Ground truth values
        y_pred: Predicted values

    Returns:
        MAPE value (as percentage)
    """
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.detach().cpu().numpy()
    if isinstance(y_pred, torch.Tensor):
        y_pred = y_pred.detach().cpu().numpy()

    # Avoid division by zero
    mask = y_true != 0
    if not np.any(mask):
        return float("inf")

    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def compute_all_metrics(
    y_true: np.ndarray | torch.Tensor,
    y_pred: np.ndarray | torch.Tensor,
) -> Dict[str, float]:
    """Compute all regression metrics.

    Args:
        y_true: Ground truth values
        y_pred: Predicted values

    Returns:
        Dict with mae, rmse, r2, mape
    """
    return {
        "mae": mae(y_true, y_pred),
        "rmse": rmse(y_true, y_pred),
        "r2": r2_score(y_true, y_pred),
        "mape": mape(y_true, y_pred),
    }


def plot_predictions(
    y_true: np.ndarray | torch.Tensor | List,
    y_pred: np.ndarray | torch.Tensor | List,
    save_path: Optional[str | Path] = None,
    title: str = "CO2 Prediction Results",
) -> plt.Figure:
    """Create predictions vs actual scatter plot.

    Args:
        y_true: Ground truth values
        y_pred: Predicted values
        save_path: Optional path to save figure
        title: Plot title

    Returns:
        Matplotlib figure
    """
    if isinstance(y_true, (torch.Tensor, list)):
        y_true = np.array(y_true)
    if isinstance(y_pred, (torch.Tensor, list)):
        y_pred = np.array(y_pred)

    if isinstance(y_true, torch.Tensor):
        y_true = y_true.detach().cpu().numpy()
    if isinstance(y_pred, torch.Tensor):
        y_pred = y_pred.detach().cpu().numpy()

    fig, ax = plt.subplots(figsize=(8, 8))

    # Scatter plot
    ax.scatter(y_true, y_pred, alpha=0.6, s=30, edgecolors="k", linewidths=0.5)

    # Perfect prediction line
    min_val = min(np.min(y_true), np.min(y_pred))
    max_val = max(np.max(y_true), np.max(y_pred))
    ax.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=2, label="Perfect Prediction")

    # Compute metrics
    metrics = compute_all_metrics(y_true, y_pred)

    # Labels and title
    ax.set_xlabel("Actual CO₂ Emissions", fontsize=12)
    ax.set_ylabel("Predicted CO₂ Emissions", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")

    # Add metrics text box
    textstr = f"MAE:  {metrics['mae']:.2f}\nRMSE: {metrics['rmse']:.2f}\nR²:   {metrics['r2']:.4f}"
    ax.text(
        0.05, 0.95, textstr,
        transform=ax.transAxes,
        fontsize=10,
        verticalalignment="top",
        bbox={"boxstyle": "round", "facecolor": "wheat", "alpha": 0.5},
    )

    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right")

    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Plot saved to: {save_path}")

    return fig


def plot_training_history(
    history: Dict[str, List[float]],
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Plot training history curves.

    Args:
        history: Dict with train_loss, val_loss, val_mae, val_rmse, val_r2
        save_path: Optional path to save figure

    Returns:
        Matplotlib figure
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    epochs = range(1, len(history["train_loss"]) + 1)

    # Loss
    axes[0, 0].plot(epochs, history["train_loss"], "b-", label="Train Loss", linewidth=2)
    axes[0, 0].plot(epochs, history["val_loss"], "r-", label="Val Loss", linewidth=2)
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Loss (MSE)")
    axes[0, 0].set_title("Training and Validation Loss")
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # MAE
    axes[0, 1].plot(epochs, history["val_mae"], "g-", linewidth=2)
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("MAE")
    axes[0, 1].set_title("Validation Mean Absolute Error")
    axes[0, 1].grid(True, alpha=0.3)

    # RMSE
    axes[1, 0].plot(epochs, history["val_rmse"], "m-", linewidth=2)
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("RMSE")
    axes[1, 0].set_title("Validation Root Mean Squared Error")
    axes[1, 0].grid(True, alpha=0.3)

    # R²
    axes[1, 1].plot(epochs, history["val_r2"], "c-", linewidth=2)
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylabel("R²")
    axes[1, 1].set_title("Validation R² Score")
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Training history plot saved to: {save_path}")

    return fig


def plot_per_city_errors(
    cities: List[str],
    y_true: np.ndarray | torch.Tensor | List,
    y_pred: np.ndarray | torch.Tensor | List,
    save_path: Optional[str | Path] = None,
    top_n: int = 15,
) -> plt.Figure:
    """Plot MAE per city to identify problematic cities.

    Args:
        cities: List of city names for each sample
        y_true: Ground truth values
        y_pred: Predicted values
        save_path: Optional path to save figure
        top_n: Number of top cities to show

    Returns:
        Matplotlib figure
    """
    if isinstance(y_true, (torch.Tensor, list)):
        y_true = np.array(y_true)
    if isinstance(y_pred, (torch.Tensor, list)):
        y_pred = np.array(y_pred)

    if isinstance(y_true, torch.Tensor):
        y_true = y_true.detach().cpu().numpy()
    if isinstance(y_pred, torch.Tensor):
        y_pred = y_pred.detach().cpu().numpy()

    # Compute per-city MAE
    city_errors = {}
    city_counts = {}

    for city, true_val, pred_val in zip(cities, y_true, y_pred):
        error = abs(true_val - pred_val)
        if city not in city_errors:
            city_errors[city] = 0
            city_counts[city] = 0
        city_errors[city] += error
        city_counts[city] += 1

    # Average error per city
    for city in city_errors:
        city_errors[city] /= city_counts[city]

    # Sort by error
    sorted_cities = sorted(city_errors.items(), key=lambda x: x[1], reverse=True)
    top_cities = sorted_cities[:top_n]

    fig, ax = plt.subplots(figsize=(10, 6))

    cities_plot = [c[0] for c in top_cities]
    errors_plot = [c[1] for c in top_cities]

    ax.barh(cities_plot, errors_plot, color="steelblue", edgecolor="black")
    ax.set_xlabel("Mean Absolute Error", fontsize=12)
    ax.set_ylabel("City", fontsize=12)
    ax.set_title(f"Top {top_n} Cities by Prediction Error", fontsize=14, fontweight="bold")
    ax.invert_yaxis()
    ax.grid(True, axis="x", alpha=0.3)

    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Per-city error plot saved to: {save_path}")

    return fig
