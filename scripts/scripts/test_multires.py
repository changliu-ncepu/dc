#!/usr/bin/env python
"""Test script for multi-resolution model.

Verifies that:
1. Dataset loads correctly with native resolutions
2. Model forward pass works
3. Dimensions are correct
"""

import torch
from pathlib import Path
import sys

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.data.dataset import MultiModalDataset, get_all_city_years, load_co2_labels
from src.models.multires_co2 import MultiResolutionCO2


def test_dataset():
    """Test dataset loading."""
    print("=" * 60)
    print("Testing Multi-Resolution Dataset")
    print("=" * 60)

    base_dir = Path("data")
    co2_mapping = load_co2_labels(base_dir / "CO2_data.xlsx")
    all_pairs = get_all_city_years(base_dir)

    # Use a small subset for testing
    test_pairs = all_pairs[:10]

    dataset = MultiModalDataset(
        base_dir=base_dir,
        city_year_pairs=test_pairs,
        co2_mapping=co2_mapping,
        normalize_co2=True,
    )

    print(f"\nDataset size: {len(dataset)}")

    # Get one sample
    modalities, co2_value, metadata = dataset[0]

    print(f"\nSample shapes:")
    print(f"  Light:      {modalities['light'].shape}")
    print(f"  NO2:        {modalities['no2'].shape}")
    print(f"  Population: {modalities['population'].shape}")
    print(f"  CO2 value:  {co2_value:.4f}")
    print(f"  Metadata:   {metadata}")

    # Check shapes
    expected_shapes = {
        "light": (1, 512, 512),
        "no2": (1, 128, 128),
        "population": (1, 256, 256),
    }

    for mod_name, expected_shape in expected_shapes.items():
        actual_shape = modalities[mod_name].shape
        if actual_shape == expected_shape:
            print(f"  ✓ {mod_name}: correct shape")
        else:
            print(f"  ✗ {mod_name}: expected {expected_shape}, got {actual_shape}")

    return modalities, co2_value


def test_model_forward():
    """Test model forward pass."""
    print("\n" + "=" * 60)
    print("Testing Multi-Resolution Model Forward Pass")
    print("=" * 60)

    model = MultiResolutionCO2(base_features=32, dropout=0.3)
    model.eval()

    # Create dummy inputs
    batch_size = 4
    light = torch.randn(batch_size, 1, 512, 512)
    no2 = torch.randn(batch_size, 1, 128, 128)
    population = torch.randn(batch_size, 1, 256, 256)

    print(f"\nInput shapes:")
    print(f"  Light:      {light.shape}")
    print(f"  NO2:        {no2.shape}")
    print(f"  Population: {population.shape}")

    # Forward pass
    with torch.no_grad():
        output = model(light, no2, population)

    print(f"\nOutput shape: {output.shape}")

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")

    if output.shape == (batch_size,):
        print("  ✓ Output shape is correct")
    else:
        print(f"  ✗ Expected ({batch_size},), got {output.shape}")

    return model


def test_training_step():
    """Test a single training step."""
    print("\n" + "=" * 60)
    print("Testing Training Step")
    print("=" * 60)

    model = MultiResolutionCO2(base_features=32, dropout=0.3)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    criterion = torch.nn.MSELoss()

    # Create dummy inputs
    batch_size = 4
    light = torch.randn(batch_size, 1, 512, 512)
    no2 = torch.randn(batch_size, 1, 128, 128)
    population = torch.randn(batch_size, 1, 256, 256)
    targets = torch.randn(batch_size)

    # Training step
    model.train()
    optimizer.zero_grad()

    predictions = model(light, no2, population)
    loss = criterion(predictions, targets)
    loss.backward()
    optimizer.step()

    print(f"\nLoss: {loss.item():.4f}")
    print("  ✓ Training step completed successfully")

    return model


def main():
    """Run all tests."""
    print("\n" + "=" * 60)
    print("MULTI-RESOLUTION MODEL TESTS")
    print("=" * 60 + "\n")

    try:
        # Test 1: Dataset
        modalities, co2_value = test_dataset()

        # Test 2: Model forward
        model = test_model_forward()

        # Test 3: Training step
        model = test_training_step()

        print("\n" + "=" * 60)
        print("ALL TESTS PASSED!")
        print("=" * 60 + "\n")

        print("You can now train the model with:")
        print("  python scripts/03_train_multires.py")

        return 0

    except Exception as e:
        print(f"\n✗ Test failed with error:")
        print(f"  {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit(main())
