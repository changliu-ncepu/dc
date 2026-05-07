"""ResNet18-based model for CO2 prediction.

Uses torchvision ResNet18 with modified first conv layer and
regression head for single-value output.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models


class ResNet18CO2(nn.Module):
    """ResNet18 model for CO2 emissions regression.

    Input: (3, H, W) tensor with modalities as channels
    Output: Single CO2 prediction value
    """

    def __init__(
        self,
        pretrained: bool = False,
        dropout: float = 0.5,
        input_channels: int = 3,
    ):
        """Initialize ResNet18 CO2 model.

        Args:
            pretrained: Whether to use pretrained weights (from ImageNet)
            dropout: Dropout probability before final layer
            input_channels: Number of input channels (default 3 for RGB-like)
        """
        super().__init__()

        # Load ResNet18
        if pretrained:
            weights = models.ResNet18_Weights.IMAGENET1K_V1
            backbone = models.resnet18(weights=weights)
        else:
            backbone = models.resnet18(weights=None)

        # Modify first conv layer if input channels != 3
        if input_channels != 3:
            # Original: nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
            backbone.conv1 = nn.Conv2d(
                input_channels, 64,
                kernel_size=7,
                stride=2,
                padding=3,
                bias=False,
            )

        # Remove the original classification head
        self.features = nn.Sequential(*list(backbone.children())[:-1])

        # Custom regression head
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(backbone.fc.in_features, 256),
            nn.ReLU(),
            nn.Dropout(dropout / 2),
            nn.Linear(256, 1),
        )

        self._initialize_weights()

    def _initialize_weights(self) -> None:
        """Initialize custom head weights."""
        for module in self.head.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor (B, C, H, W)

        Returns:
            Predictions (B,)
        """
        features = self.features(x)  # (B, 512, 1, 1)
        output = self.head(features)  # (B, 1)
        return output.squeeze(-1)  # (B,)

    def save_checkpoint(self, path: str | Path, epoch: int, **kwargs) -> None:
        """Save model checkpoint.

        Args:
            path: Save path
            epoch: Current epoch number
            **kwargs: Additional info to save
        """
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.state_dict(),
            **kwargs,
        }
        torch.save(checkpoint, path)

    @classmethod
    def load_checkpoint(cls, path: str | Path, **kwargs) -> "ResNet18CO2":
        """Load model from checkpoint.

        Args:
            path: Checkpoint path
            **kwargs: Arguments for model __init__

        Returns:
            Loaded model
        """
        model = cls(**kwargs)
        checkpoint = torch.load(path, map_location="cpu")
        model.load_state_dict(checkpoint["model_state_dict"])
        return model


class ResNet34CO2(nn.Module):
    """ResNet34 variant for experimentation."""

    def __init__(
        self,
        pretrained: bool = False,
        dropout: float = 0.5,
        input_channels: int = 3,
    ):
        """Initialize ResNet34 CO2 model."""
        super().__init__()

        if pretrained:
            weights = models.ResNet34_Weights.IMAGENET1K_V1
            backbone = models.resnet34(weights=weights)
        else:
            backbone = models.resnet34(weights=None)

        if input_channels != 3:
            backbone.conv1 = nn.Conv2d(
                input_channels, 64,
                kernel_size=7,
                stride=2,
                padding=3,
                bias=False,
            )

        self.features = nn.Sequential(*list(backbone.children())[:-1])

        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(backbone.fc.in_features, 256),
            nn.ReLU(),
            nn.Dropout(dropout / 2),
            nn.Linear(256, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        features = self.features(x)
        output = self.head(features)
        return output.squeeze(-1)


def create_model(model_name: str = "resnet18", **kwargs) -> nn.Module:
    """Create model by name.

    Args:
        model_name: Model type ("resnet18", "resnet34")
        **kwargs: Arguments for model constructor

    Returns:
        Model instance
    """
    models_dict = {
        "resnet18": ResNet18CO2,
        "resnet34": ResNet34CO2,
    }

    if model_name not in models_dict:
        raise ValueError(f"Unknown model: {model_name}. Choose from {list(models_dict.keys())}")

    return models_dict[model_name](**kwargs)
