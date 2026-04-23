"""Tests for EDA visualization functions."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from eda_report.load import load_data
from eda_report.visualize import (
    generate_all_plots,
    plot_boxplots,
    plot_categorical_bars,
    plot_correlation_heatmap,
    plot_histograms,
    plot_scatter_matrix,
)

SAMPLE_PATH = Path("sample_data/sample.csv")


@pytest.fixture(scope="module")
def df() -> pd.DataFrame:
    return load_data(str(SAMPLE_PATH))


# ---------------------------------------------------------------------------
# plot_histograms
# ---------------------------------------------------------------------------


class TestPlotHistograms:
    def test_returns_path(self, df: pd.DataFrame, tmp_path: Path) -> None:
        path = plot_histograms(df, output_dir=str(tmp_path))
        assert isinstance(path, str)
        assert path.endswith("histograms.png")

    def test_file_created(self, df: pd.DataFrame, tmp_path: Path) -> None:
        path = plot_histograms(df, output_dir=str(tmp_path))
        assert Path(path).exists()
        assert Path(path).stat().st_size > 0

    def test_specified_columns(self, df: pd.DataFrame, tmp_path: Path) -> None:
        path = plot_histograms(df, columns=["age", "income"], output_dir=str(tmp_path))
        assert Path(path).exists()

    def test_single_column(self, df: pd.DataFrame, tmp_path: Path) -> None:
        path = plot_histograms(df, columns=["age"], output_dir=str(tmp_path))
        assert Path(path).exists()

    def test_no_numeric_columns_returns_path(self, df: pd.DataFrame, tmp_path: Path) -> None:
        cat_df = pd.DataFrame({"x": ["a", "b"], "y": ["c", "d"]})
        # Non-numeric columns produce empty series; the function handles it gracefully
        path = plot_histograms(cat_df, columns=["x"], output_dir=str(tmp_path))
        assert Path(path).exists()

    def test_custom_figsize(self, df: pd.DataFrame, tmp_path: Path) -> None:
        path = plot_histograms(df, output_dir=str(tmp_path), figsize=(6, 5))
        assert Path(path).exists()


# ---------------------------------------------------------------------------
# plot_boxplots
# ---------------------------------------------------------------------------


class TestPlotBoxplots:
    def test_returns_path(self, df: pd.DataFrame, tmp_path: Path) -> None:
        path = plot_boxplots(df, output_dir=str(tmp_path))
        assert isinstance(path, str)
        assert path.endswith("boxplots.png")

    def test_file_created(self, df: pd.DataFrame, tmp_path: Path) -> None:
        path = plot_boxplots(df, output_dir=str(tmp_path))
        assert Path(path).exists()
        assert Path(path).stat().st_size > 0

    def test_specified_columns(self, df: pd.DataFrame, tmp_path: Path) -> None:
        path = plot_boxplots(df, columns=["age", "income"], output_dir=str(tmp_path))
        assert Path(path).exists()

    def test_single_column(self, df: pd.DataFrame, tmp_path: Path) -> None:
        path = plot_boxplots(df, columns=["age"], output_dir=str(tmp_path))
        assert Path(path).exists()

    def test_no_numeric_columns_returns_path(self, tmp_path: Path) -> None:
        cat_df = pd.DataFrame({"x": ["a", "b"], "y": ["c", "d"]})
        # Non-numeric columns produce empty series; the function handles it gracefully
        path = plot_boxplots(cat_df, columns=["x"], output_dir=str(tmp_path))
        assert Path(path).exists()

    def test_custom_figsize(self, df: pd.DataFrame, tmp_path: Path) -> None:
        path = plot_boxplots(df, output_dir=str(tmp_path), figsize=(8, 4))
        assert Path(path).exists()


# ---------------------------------------------------------------------------
# plot_correlation_heatmap
# ---------------------------------------------------------------------------


class TestCorrelationHeatmap:
    def test_returns_path(self, df: pd.DataFrame, tmp_path: Path) -> None:
        path = plot_correlation_heatmap(df, output_dir=str(tmp_path))
        assert isinstance(path, str)
        assert path.endswith("correlation_heatmap.png")

    def test_file_created(self, df: pd.DataFrame, tmp_path: Path) -> None:
        path = plot_correlation_heatmap(df, output_dir=str(tmp_path))
        assert Path(path).exists()
        assert Path(path).stat().st_size > 0

    def test_spearman_method(self, df: pd.DataFrame, tmp_path: Path) -> None:
        path = plot_correlation_heatmap(df, method="spearman", output_dir=str(tmp_path))
        assert Path(path).exists()

    def test_kendall_method(self, df: pd.DataFrame, tmp_path: Path) -> None:
        path = plot_correlation_heatmap(df, method="kendall", output_dir=str(tmp_path))
        assert Path(path).exists()

    def test_no_numeric_columns_raises(self) -> None:
        cat_df = pd.DataFrame({"x": ["a", "b"], "y": ["c", "d"]})
        with pytest.raises(ValueError, match="No numeric columns"):
            plot_correlation_heatmap(cat_df)

    def test_custom_figsize(self, df: pd.DataFrame, tmp_path: Path) -> None:
        path = plot_correlation_heatmap(df, output_dir=str(tmp_path), figsize=(6, 6))
        assert Path(path).exists()


# ---------------------------------------------------------------------------
# plot_scatter_matrix
# ---------------------------------------------------------------------------


class TestScatterMatrix:
    def test_returns_path(self, df: pd.DataFrame, tmp_path: Path) -> None:
        path = plot_scatter_matrix(df, output_dir=str(tmp_path))
        assert isinstance(path, str)
        assert path.endswith("scatter_matrix.png")

    def test_file_created(self, df: pd.DataFrame, tmp_path: Path) -> None:
        path = plot_scatter_matrix(df, output_dir=str(tmp_path))
        assert Path(path).exists()
        assert Path(path).stat().st_size > 0

    def test_specified_columns(self, df: pd.DataFrame, tmp_path: Path) -> None:
        path = plot_scatter_matrix(
            df, columns=["age", "income", "education_years"], output_dir=str(tmp_path)
        )
        assert Path(path).exists()

    def test_single_column(self, df: pd.DataFrame, tmp_path: Path) -> None:
        path = plot_scatter_matrix(df, columns=["age"], output_dir=str(tmp_path))
        assert Path(path).exists()

    def test_no_numeric_columns_raises(self) -> None:
        cat_df = pd.DataFrame({"x": ["a", "b"], "y": ["c", "d"]})
        with pytest.raises(ValueError, match="No numeric columns"):
            plot_scatter_matrix(cat_df)

    def test_custom_figsize(self, df: pd.DataFrame, tmp_path: Path) -> None:
        path = plot_scatter_matrix(df, output_dir=str(tmp_path), figsize=(10, 8))
        assert Path(path).exists()


# ---------------------------------------------------------------------------
# plot_categorical_bars
# ---------------------------------------------------------------------------


class TestCategoricalBars:
    def test_returns_path(self, df: pd.DataFrame, tmp_path: Path) -> None:
        path = plot_categorical_bars(df, output_dir=str(tmp_path))
        assert isinstance(path, str)
        assert path.endswith("categorical_bars.png")

    def test_file_created(self, df: pd.DataFrame, tmp_path: Path) -> None:
        path = plot_categorical_bars(df, output_dir=str(tmp_path))
        assert Path(path).exists()
        assert Path(path).stat().st_size > 0

    def test_specified_columns(self, df: pd.DataFrame, tmp_path: Path) -> None:
        path = plot_categorical_bars(
            df, columns=["gender", "department"], output_dir=str(tmp_path)
        )
        assert Path(path).exists()

    def test_single_column(self, df: pd.DataFrame, tmp_path: Path) -> None:
        path = plot_categorical_bars(df, columns=["gender"], output_dir=str(tmp_path))
        assert Path(path).exists()

    def test_no_categorical_columns_raises(self) -> None:
        num_df = pd.DataFrame({"x": [1, 2, 3], "y": [4, 5, 6]})
        with pytest.raises(ValueError, match="No categorical columns"):
            plot_categorical_bars(num_df)

    def test_custom_figsize(self, df: pd.DataFrame, tmp_path: Path) -> None:
        path = plot_categorical_bars(df, output_dir=str(tmp_path), figsize=(8, 6))
        assert Path(path).exists()


# ---------------------------------------------------------------------------
# generate_all_plots
# ---------------------------------------------------------------------------


class TestGenerateAllPlots:
    def test_returns_dict(self, df: pd.DataFrame, tmp_path: Path) -> None:
        result = generate_all_plots(df, output_dir=str(tmp_path))
        assert isinstance(result, dict)

    def test_expected_keys(self, df: pd.DataFrame, tmp_path: Path) -> None:
        result = generate_all_plots(df, output_dir=str(tmp_path))
        expected = {
            "histograms",
            "boxplots",
            "correlation_heatmap",
            "scatter_matrix",
            "categorical_bars",
        }
        assert set(result) == expected

    def test_all_files_exist(self, df: pd.DataFrame, tmp_path: Path) -> None:
        result = generate_all_plots(df, output_dir=str(tmp_path))
        for name, path in result.items():
            assert not path.startswith("error:"), f"{name} failed: {path}"
            assert Path(path).exists(), f"{name} file missing: {path}"
            assert Path(path).stat().st_size > 0, f"{name} file is empty"

    def test_output_dir_created(self, df: pd.DataFrame, tmp_path: Path) -> None:
        nested = tmp_path / "nested" / "plots"
        result = generate_all_plots(df, output_dir=str(nested))
        assert nested.is_dir()
        for path in result.values():
            assert Path(path).exists()

    def test_mixed_dataframe_no_crash(self, tmp_path: Path) -> None:
        mixed = pd.DataFrame(
            {
                "num": [1.0, 2.0, 3.0],
                "cat": ["a", "b", "c"],
                "text": ["hello", "world", "foo"],
            }
        )
        result = generate_all_plots(mixed, output_dir=str(tmp_path))
        assert isinstance(result, dict)
