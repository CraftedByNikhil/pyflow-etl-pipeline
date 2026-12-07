from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    import logging


class PyFlowError(Exception):
    """Base custom exception for PyFlow errors."""


class ConfigError(PyFlowError):
    """Exception raised for configuration errors."""


class ExtractionError(PyFlowError):
    """Exception raised for data extraction errors."""


class TransformationError(PyFlowError):
    """Exception raised for data transformation errors."""


class ValidationError(PyFlowError):
    """Exception raised for data validation errors."""


class LoadError(PyFlowError):
    """Exception raised for data loading errors."""


def validate_before_load(
    df: pd.DataFrame,
    required_columns: list[str],
    non_null_columns: list[str] | None = None,
    numeric_ranges: dict[str, tuple[float, float]] | None = None,
    logger: logging.Logger | None = None,
) -> bool:
    if logger is None:
        from pyflow.utils import get_logger

        logger = get_logger()

    if df is None or df.empty:
        raise ValidationError("Cannot load empty dataset.")

    missing_cols = [col for col in required_columns if col not in df.columns]
    if missing_cols:
        raise ValidationError(f"Missing required columns: {missing_cols}")

    if non_null_columns:
        for col in non_null_columns:
            if col in df.columns and df[col].isna().any():
                null_count = int(df[col].isna().sum())
                raise ValidationError(f"Column '{col}' contains {null_count} null values.")

    if numeric_ranges:
        for col, (min_val, max_val) in numeric_ranges.items():
            if col in df.columns:
                out_of_bounds = df[col].dropna()
                invalid = out_of_bounds[(out_of_bounds < min_val) | (out_of_bounds > max_val)]
                if not invalid.empty:
                    raise ValidationError(
                        f"Column '{col}' has {len(invalid)} values outside [{min_val}, {max_val}]."
                    )

    logger.info("Pre-load validation passed for %d rows.", len(df))
    return True