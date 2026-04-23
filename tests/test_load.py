"""Tests for dataset loading and summary helpers."""

from __future__ import annotations

from pathlib import Path

from eda_report.load import (
    detect_column_types,
    get_missing_summary,
    get_overview,
    load_data,
)


SAMPLE_PATH = Path("sample_data/sample.csv")


def test_load_csv() -> None:
    df = load_data(str(SAMPLE_PATH))

    assert df.shape == (20, 8)


def test_get_overview() -> None:
    df = load_data(str(SAMPLE_PATH))

    overview = get_overview(df)

    assert set(overview) == {"shape", "columns", "missing_values", "memory_usage"}
    assert overview["shape"] == (20, 8)
    assert isinstance(overview["columns"], dict)
    assert isinstance(overview["missing_values"], dict)
    assert isinstance(overview["memory_usage"], int)


def test_missing_summary() -> None:
    df = load_data(str(SAMPLE_PATH))

    summary = get_missing_summary(df)

    assert list(summary.columns) == [
        "column_name",
        "missing_count",
        "missing_pct",
        "dtype",
    ]
    assert len(summary) == df.shape[1]


def test_detect_types() -> None:
    df = load_data(str(SAMPLE_PATH))

    column_types = detect_column_types(df)

    assert column_types["numeric"] == [
        "age",
        "income",
        "education_years",
        "experience_years",
        "satisfaction_score",
        "performance_score",
    ]
    assert column_types["categorical"] == ["gender", "department"]
    assert column_types["text"] == []
    assert column_types["datetime"] == []
