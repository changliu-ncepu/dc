#!/usr/bin/env python
"""Validate CO2 prediction dataset.

This script checks:
- All TIF files exist for expected city-year pairs
- Excel file contains city columns
- Data completeness percentage

Usage:
    python scripts/01_validate_data.py
"""

from pathlib import Path
import sys

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import yaml

from src.data.validation import DataValidator


def load_config(config_path: str = "config.yaml") -> dict:
    """Load configuration from YAML file."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    """Run data validation."""
    config = load_config()
    data_config = config["data"]

    validator = DataValidator(
        base_dir=data_config["base_dir"],
        light_dir=data_config["light_dir"],
        no2_dir=data_config["no2_dir"],
        population_dir=data_config["population_dir"],
        co2_file=data_config["co2_file"],
    )

    result = validator.validate()
    validator.print_report(result)

    if not result.is_complete:
        print("WARNING: Dataset is incomplete. Missing files may cause training issues.")
        return 1

    print("Dataset validation complete. All files present.")
    return 0


if __name__ == "__main__":
    exit(main())
