"""Multi-resolution model for CO2 prediction.

Each modality (light, NO2, population) maintains its native resolution:
- Light: 512 x 512
- NO2: 128 x 128
- Population: 256 x 256

Each modality has its own encoder branch, then features are fused.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models


class ModalityEncoder(nn.Module):
    """CNN encoder for a single modality.

    Uses a lightweight ResNet-like architecture to extract features.
    """

    def __init__(
        self,
        input_channels: int = 1,
        base_features: int = 32,
        dropout: float = 0.3,
    ):
        """Initialize modality encoder.

        Args:
            input_channels: Number of input channels (1 for single-band TIF)
            base_features: Base number of feature maps
            dropout: Dropout probability
        """
        super().__init__()

        # Initial conv
        self.conv1 = nn.Conv2d(input_channels, base_features, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(base_features)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # Encoder blocks
        self.layer1 = self._make_layer(base_features, base_features * 2, num_blocks=2, stride=1)
        self.layer2 = self._make_layer(base_features * 2, base_features * 4, num_blocks=2, stride=2)
        self.layer3 = self._make_layer(base_features * 4, base_features * 8, num_blocks=2, stride=2)
        self.layer4 = self._make_layer(base_features * 8, base_features * 16, num_blocks=2, stride=2)

        self.dropout = nn.Dropout(dropout)

        # Adaptive pooling to get fixed-size feature vector regardless of input size
        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, 1))

        # Output feature dimension
        self.output_dim = base_features * 16

    def _make_layer(
        self,
        in_channels: int,
        out_channels: int,
        num_blocks: int,
        stride: int,
    ) -> nn.Sequential:
        """Create a residual layer."""
        layers = []

        # First block with stride
        layers.append(ResidualBlock(in_channels, out_channels, stride=stride))

        # Remaining blocks with stride=1
        for _ in range(num_blocks - 1):
            layers.append(ResidualBlock(out_channels, out_channels, stride=1))

        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor (B, 1, H, W) - can be any size

        Returns:
            Feature vector (B, output_dim)
        """
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.dropout(x)
        x = self.adaptive_pool(x)  # (B, C, 1, 1)
        x = x.view(x.size(0), -1)  # (B, C)

        return x


class ResidualBlock(nn.Module):
    """Basic residual block with two convolutions."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
    ):
        """Initialize residual block."""
        super().__init__()

        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        # Shortcut connection
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with residual connection."""
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out += self.shortcut(x)
        out = self.relu(out)

        return out


class MultiResolutionCO2(nn.Module):
    """Multi-resolution CO2 prediction model.

    Each modality is encoded at its native resolution, then features are fused.
    """

    # Modality resolutions (height, width)
    MODALITY_SHAPES = {
        "light": (512, 512),
        "no2": (128, 128),
        "population": (256, 256),
    }

    def __init__(
        self,
        base_features: int = 32,
        dropout: float = 0.3,
        fusion_dim: int = 256,
    ):
        """Initialize multi-resolution CO2 model.

        Args:
            base_features: Base number of feature maps in encoders
            dropout: Dropout probability
            fusion_dim: Dimension of fusion layer
        """
        super().__init__()

        # Separate encoder for each modality
        self.light_encoder = ModalityEncoder(
            input_channels=1,
            base_features=base_features,
            dropout=dropout / 2,  # Less dropout in encoders
        )

        self.no2_encoder = ModalityEncoder(
            input_channels=1,
            base_features=base_features,
            dropout=dropout / 2,
        )

        self.population_encoder = ModalityEncoder(
            input_channels=1,
            base_features=base_features,
            dropout=dropout / 2,
        )

        # Feature fusion: concat all features -> (3 * base_features * 16)
        total_features = 3 * base_features * 16

        # Fusion head
        self.fusion = nn.Sequential(
            nn.Linear(total_features, fusion_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, fusion_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout / 2),
            nn.Linear(fusion_dim // 2, 1),
        )

        self._initialize_weights()

    def _initialize_weights(self) -> None:
        """Initialize fusion layer weights."""
        for module in self.fusion.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(
        self,
        light: torch.Tensor,
        no2: torch.Tensor,
        population: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            light: Light data (B, 1, 512, 512)
            no2: NO2 data (B, 1, 128, 128)
            population: Population data (B, 1, 256, 256)

        Returns:
            CO2 predictions (B,)
        """
        # Encode each modality separately
        light_feat = self.light_encoder(light)      # (B, 512)
        no2_feat = self.no2_encoder(no2)            # (B, 512)
        pop_feat = self.population_encoder(population)  # (B, 512)

        # Concatenate features
        combined = torch.cat([light_feat, no2_feat, pop_feat], dim=1)  # (B, 1536)

        # Fuse and predict
        output = self.fusion(combined)  # (B, 1)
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
    def load_checkpoint(cls, path: str | Path, **kwargs) -> "MultiResolutionCO2":
        """Load model from checkpoint.

        Args:
            path: Checkpoint path
            **kwargs: Arguments for model __init__

        Returns:
            Loaded model
        """
        model = cls(**kwargs)
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        return model


class MultiResolutionCO2Large(nn.Module):
    """Larger variant with more features."""

    def __init__(
        self,
        base_features: int = 64,
        dropout: float = 0.3,
        fusion_dim: int = 512,
    ):
        """Initialize large multi-resolution CO2 model."""
        super().__init__()

        # Separate encoder for each modality
        self.light_encoder = ModalityEncoder(
            input_channels=1,
            base_features=base_features,
            dropout=dropout / 2,
        )

        self.no2_encoder = ModalityEncoder(
            input_channels=1,
            base_features=base_features,
            dropout=dropout / 2,
        )

        self.population_encoder = ModalityEncoder(
            input_channels=1,
            base_features=base_features,
            dropout=dropout / 2,
        )

        total_features = 3 * base_features * 16

        # Deeper fusion head
        self.fusion = nn.Sequential(
            nn.Linear(total_features, fusion_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, fusion_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout / 2),
            nn.Linear(fusion_dim, fusion_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout / 4),
            nn.Linear(fusion_dim // 2, 1),
        )

    def forward(
        self,
        light: torch.Tensor,
        no2: torch.Tensor,
        population: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass."""
        light_feat = self.light_encoder(light)
        no2_feat = self.no2_encoder(no2)
        pop_feat = self.population_encoder(population)

        combined = torch.cat([light_feat, no2_feat, pop_feat], dim=1)
        output = self.fusion(combined)
        return output.squeeze(-1)


def create_model(
    model_name: str = "multires_co2",
    **kwargs,
) -> nn.Module:
    """Create model by name.

    Args:
        model_name: Model type ("multires_co2", "multires_co2_large")
        **kwargs: Arguments for model constructor

    Returns:
        Model instance
    """
    models_dict = {
        "multires_co2": MultiResolutionCO2,
        "multires_co2_large": MultiResolutionCO2Large,
    }

    if model_name not in models_dict:
        raise ValueError(f"Unknown model: {model_name}. Choose from {list(models_dict.keys())}")

    return models_dict[model_name](**kwargs)
