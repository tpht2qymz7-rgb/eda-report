"""Utilities for loading tabular datasets and summarizing their structure."""

from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd
from pandas.api.types import (
    is_bool_dtype,
    is_datetime64_any_dtype,
    is_numeric_dtype,
    is_object_dtype,
    is_string_dtype,
)


def load_data(path: str) -> pd.DataFrame:
    """Load a CSV or Excel dataset and apply lightweight type inference."""
    file_path = Path(path)
    suffix = file_path.suffix.lower()

    if suffix == ".csv":
        df = pd.read_csv(file_path)
    elif suffix in {".xls", ".xlsx", ".xlsm", ".xlsb", ".ods"}:
        df = pd.read_excel(file_path)
    else:
        raise ValueError(f"Unsupported file type: {suffix or 'unknown'}")

    return _infer_dataframe_types(df)


def get_overview(df: pd.DataFrame) -> dict:
    """Return high-level dataset metadata for formatting or reporting."""
    return {
        "shape": df.shape,
        "columns": {column: str(dtype) for column, dtype in df.dtypes.items()},
        "missing_values": df.isna().sum().to_dict(),
        "memory_usage": int(df.memory_usage(deep=True).sum()),
    }


def get_missing_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Return missingness counts and percentages for each column."""
    missing_count = df.isna().sum()
    row_count = len(df)
    missing_pct = (missing_count / row_count * 100) if row_count else 0.0

    return pd.DataFrame(
        {
            "column_name": df.columns,
            "missing_count": missing_count.values,
            "missing_pct": missing_pct.values if hasattr(missing_pct, "values") else 0.0,
            "dtype": [str(dtype) for dtype in df.dtypes],
        }
    )


def detect_column_types(df: pd.DataFrame) -> dict[str, list[str]]:
    """Classify DataFrame columns into numeric, categorical, text, and datetime."""
    classifications: dict[str, list[str]] = {
        "numeric": [],
        "categorical": [],
        "text": [],
        "datetime": [],
    }

    row_count = max(len(df), 1)

    for column in df.columns:
        series = df[column]

        if is_datetime64_any_dtype(series):
            classifications["datetime"].append(column)
            continue

        if is_numeric_dtype(series) and not is_bool_dtype(series):
            classifications["numeric"].append(column)
            continue

        if is_bool_dtype(series):
            classifications["categorical"].append(column)
            continue

        if is_object_dtype(series) or is_string_dtype(series):
            parsed = _coerce_datetime_safely(series)
            if parsed.notna().sum() == series.notna().sum() and series.notna().any():
                classifications["datetime"].append(column)
                continue

            non_null = series.dropna()
            unique_count = non_null.nunique(dropna=True)
            unique_ratio = unique_count / row_count

            if unique_count <= min(20, row_count) or unique_ratio <= 0.5:
                classifications["categorical"].append(column)
            else:
                classifications["text"].append(column)

    return classifications


def _infer_dataframe_types(df: pd.DataFrame) -> pd.DataFrame:
    """Apply best-effort datetime and numeric inference to object columns."""
    converted = df.copy()

    for column in converted.columns:
        series = converted[column]

        if not (is_object_dtype(series) or is_string_dtype(series)):
            continue

        non_null = series.dropna()
        if non_null.empty:
            continue

        datetime_series = _coerce_datetime_safely(series)
        if datetime_series.notna().sum() == series.notna().sum():
            converted[column] = datetime_series
            continue

        numeric_series = pd.to_numeric(series, errors="coerce")
        if numeric_series.notna().sum() == series.notna().sum():
            converted[column] = numeric_series

    return converted


def _coerce_datetime_safely(series: pd.Series) -> pd.Series:
    """Attempt datetime parsing without surfacing pandas fallback warnings."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return pd.to_datetime(series, errors="coerce")
