"""Data validation utilities for CO2 prediction dataset.

Validates:
- TIF files exist for all city-year pairs
- Excel columns match city names
- Handles directory name variations (polulation_data vs population_data)
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Set

import pandas as pd


@dataclass
class ValidationResult:
    """Results of data validation."""

    total_expected: int = 0
    total_found: int = 0
    missing_files: Dict[str, List[str]] = field(default_factory=dict)
    completeness_percentage: float = 0.0
    city_year_pairs: List[tuple] = field(default_factory=list)

    @property
    def is_complete(self) -> bool:
        """Check if all expected files are present."""
        return self.total_expected == self.total_found


class DataValidator:
    """Validate CO2 prediction dataset completeness."""

    # Expected years in the dataset
    YEARS = [str(year) for year in range(2005, 2020)]  # 2005-2019

    # Directory name variations to handle
    POPULATION_DIR_VARIATIONS = ["population_data", "polulation_data"]

    def __init__(
        self,
        base_dir: str | Path,
        light_dir: str = "light_data",
        no2_dir: str = "NO2_data",
        population_dir: str | None = None,
        co2_file: str = "CO2_data.xlsx",
    ):
        """Initialize validator.

        Args:
            base_dir: Base data directory path
            light_dir: Light data subdirectory name
            no2_dir: NO2 data subdirectory name
            population_dir: Population data subdirectory name (auto-detected if None)
            co2_file: CO2 Excel file name
        """
        self.base_dir = Path(base_dir)
        self.light_dir_name = light_dir
        self.no2_dir_name = no2_dir
        self.co2_file_path = self.base_dir / co2_file

        # Auto-detect population directory if not specified
        if population_dir is None:
            self.population_dir_name = self._find_population_dir()
        else:
            self.population_dir_name = population_dir

        # Full paths
        self.light_dir = self.base_dir / self.light_dir_name
        self.no2_dir = self.base_dir / self.no2_dir_name
        self.population_dir = self.base_dir / self.population_dir_name

        # Load city list from directories
        self.cities = self._get_cities_from_directory(self.light_dir)

    def _find_population_dir(self) -> str:
        """Find population directory, handling common typos."""
        for variant in self.POPULATION_DIR_VARIATIONS:
            path = self.base_dir / variant
            if path.exists():
                return variant
        # Default to first option if none found
        return self.POPULATION_DIR_VARIATIONS[0]

    def _get_cities_from_directory(self, directory: Path) -> List[str]:
        """Extract city names from directory structure."""
        if not directory.exists():
            return []
        return [d.name for d in directory.iterdir() if d.is_dir()]

    def _check_modality_completeness(
        self, modality_dir: Path, modality_name: str
    ) -> Dict[str, List[str]]:
        """Check completeness for one modality.

        Returns:
            Dict mapping city name to list of missing years
        """
        missing = {}

        for city in self.cities:
            city_dir = modality_dir / city
            city_missing = []

            for year in self.YEARS:
                expected_file = city_dir / f"{year}.tif"
                if not expected_file.exists():
                    city_missing.append(year)

            if city_missing:
                missing[city] = city_missing

        return missing

    def _load_co2_data(self) -> pd.DataFrame:
        """Load CO2 Excel data."""
        return pd.read_excel(self.co2_file_path, engine="openpyxl")

    def validate(self) -> ValidationResult:
        """Run full validation.

        Returns:
            ValidationResult with completeness report
        """
        result = ValidationResult()

        # Expected files: cities × years × 3 modalities
        files_per_city = len(self.YEARS) * 3
        result.total_expected = len(self.cities) * files_per_city

        # Check each modality
        modalities = [
            (self.light_dir, "light"),
            (self.no2_dir, "NO2"),
            (self.population_dir, "population"),
        ]

        for modality_dir, modality_name in modalities:
            if not modality_dir.exists():
                result.missing_files[modality_name] = ["DIRECTORY_NOT_FOUND"]
                continue

            missing = self._check_modality_completeness(modality_dir, modality_name)
            if missing:
                for city, years in missing.items():
                    key = f"{modality_name}/{city}"
                    result.missing_files[key] = years

        # Calculate found files
        missing_count = sum(
            len(years) for years in result.missing_files.values()
            if isinstance(years, list) and years != ["DIRECTORY_NOT_FOUND"]
        )
        result.total_found = result.total_expected - missing_count
        result.completeness_percentage = (
            result.total_found / result.total_expected * 100
            if result.total_expected > 0
            else 0
        )

        # Generate all city-year pairs (only for complete data)
        for city in self.cities:
            for year in self.YEARS:
                # Check if all modalities exist for this pair
                if all(
                    (modality_dir / city / f"{year}.tif").exists()
                    for modality_dir in [self.light_dir, self.no2_dir, self.population_dir]
                ):
                    result.city_year_pairs.append((city, year))

        return result

    def validate_excel_columns(self) -> dict:
        """Validate Excel file column headers.

        Returns:
            Dict with validation results
        """
        try:
            df = self._load_co2_data()
            columns = df.columns.tolist()

            # Check if columns match "City_Province" format
            city_provinces = [col for col in columns if "_" in col and col != "Unnamed"]

            return {
                "success": True,
                "total_columns": len(columns),
                "city_province_columns": len(city_provinces),
                "sample_columns": columns[:5],
                "years_in_data": df.iloc[:, 0].tolist() if len(df) > 0 else [],
            }
        except Exception as e:
            return {"success": False, "error": str(e)}

    def get_city_year_to_co2(self) -> Dict[tuple, float]:
        """Map (city, year) pairs to CO2 values.

        Returns:
            Dict mapping (city_name, year) to CO2 value
        """
        df = self._load_co2_data()

        # Assume first column is years, rest are cities
        year_column = df.columns[0]
        city_columns = df.columns[1:]

        mapping = {}

        for _, row in df.iterrows():
            year = str(row[year_column])
            for col in city_columns:
                # Handle "City_Province" format
                city_name = col.split("_")[0] if "_" in col else col
                co2_value = row[col]

                if pd.notna(co2_value):
                    mapping[(city_name, year)] = float(co2_value)

        return mapping

    def print_report(self, result: ValidationResult) -> None:
        """Print validation report to console."""
        print("\n" + "=" * 60)
        print("DATA VALIDATION REPORT")
        print("=" * 60)

        print(f"\nBase directory: {self.base_dir}")
        print(f"Cities found: {len(self.cities)}")
        print(f"Years expected: {len(self.YEARS)} ({self.YEARS[0]}-{self.YEARS[-1]})")
        print(f"Expected files per city: {len(self.YEARS) * 3} (light + NO2 + population)")

        print(f"\nModalities:")
        print(f"  - Light:     {self.light_dir_name} ({'OK' if self.light_dir.exists() else 'MISSING'})")
        print(f"  - NO2:       {self.no2_dir_name} ({'OK' if self.no2_dir.exists() else 'MISSING'})")
        print(f"  - Population: {self.population_dir_name} ({'OK' if self.population_dir.exists() else 'MISSING'})")

        print(f"\nFile completeness:")
        print(f"  - Expected:  {result.total_expected}")
        print(f"  - Found:     {result.total_found}")
        print(f"  - Complete:  {result.completeness_percentage:.1f}%")

        if result.missing_files:
            print(f"\nMissing files:")
            for key, missing in sorted(result.missing_files.items()):
                if missing == ["DIRECTORY_NOT_FOUND"]:
                    print(f"  - {key}: Directory not found")
                else:
                    print(f"  - {key}: {len(missing)} files missing ({missing})")

        print(f"\nValid city-year pairs: {len(result.city_year_pairs)}")

        # Excel validation
        excel_info = self.validate_excel_columns()
        if excel_info.get("success"):
            print(f"\nExcel file: {self.co2_file_path.name}")
            print(f"  - Total columns: {excel_info['total_columns']}")
            print(f"  - City_Province columns: {excel_info['city_province_columns']}")
        else:
            print(f"\nExcel file error: {excel_info.get('error', 'Unknown')}")

        print("\n" + "=" * 60 + "\n")
