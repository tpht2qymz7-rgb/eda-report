"""Tests for the EDA report generation module."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from eda_report.load import load_data
from eda_report.report import (
    generate_html_report,
    generate_markdown_report,
)

SAMPLE_PATH = Path("sample_data/sample.csv")


@pytest.fixture(scope="module")
def df() -> pd.DataFrame:
    return load_data(str(SAMPLE_PATH))


# ---------------------------------------------------------------------------
# generate_markdown_report
# ---------------------------------------------------------------------------


class TestGenerateMarkdownReport:
    def test_creates_md_file(self, df: pd.DataFrame, tmp_path: Path) -> None:
        """The markdown report file is created at the expected path."""
        path = generate_markdown_report(df, output_dir=str(tmp_path), language="zh")
        assert Path(path).exists()
        assert path.endswith("eda_report.md")

    def test_contains_all_top_level_sections(self, df: pd.DataFrame, tmp_path: Path) -> None:
        """Every major section heading is present in the report."""
        path = generate_markdown_report(df, output_dir=str(tmp_path), language="zh")
        content = Path(path).read_text(encoding="utf-8")

        # "可视化" is only included when plots are provided
        expected_sections = [
            "数据概览",
            "描述性统计",
            "数据质量",
            "正态性检验",
            "相关性分析",
            "假设检验",
        ]
        for section in expected_sections:
            assert section in content, f"Section heading {section!r} not found"

    def test_contains_data_overview_tables(self, df: pd.DataFrame, tmp_path: Path) -> None:
        """The data overview section contains shape info and column details."""
        path = generate_markdown_report(df, output_dir=str(tmp_path), language="zh")
        content = Path(path).read_text(encoding="utf-8")

        assert "行数" in content
        assert "列数" in content
        assert "内存占用" in content
        assert "列名" in content
        assert "数据类型" in content
        assert "前5行数据" in content

    def test_contains_descriptive_stats(self, df: pd.DataFrame, tmp_path: Path) -> None:
        """Descriptive statistics table is rendered."""
        path = generate_markdown_report(df, output_dir=str(tmp_path), language="zh")
        content = Path(path).read_text(encoding="utf-8")

        stat_labels = ["age", "income", "mean", "std", "skew", "kurtosis"]
        for label in stat_labels:
            assert label in content

    def test_contains_data_quality(self, df: pd.DataFrame, tmp_path: Path) -> None:
        """Data quality section contains missing-value and dtype information."""
        path = generate_markdown_report(df, output_dir=str(tmp_path), language="zh")
        content = Path(path).read_text(encoding="utf-8")

        assert "缺失" in content
        assert "列类型分布" in content

    def test_contains_normality_test(self, df: pd.DataFrame, tmp_path: Path) -> None:
        """Normality test results table is present."""
        path = generate_markdown_report(df, output_dir=str(tmp_path), language="zh")
        content = Path(path).read_text(encoding="utf-8")

        assert "Shapiro-Wilk" in content
        assert "is_normal" in content or "statistic" in content

    def test_contains_correlation_analysis(self, df: pd.DataFrame, tmp_path: Path) -> None:
        """Correlation matrix is included."""
        path = generate_markdown_report(df, output_dir=str(tmp_path), language="zh")
        content = Path(path).read_text(encoding="utf-8")

        assert "Pearson" in content
        assert "相关系数矩阵" in content

    def test_contains_hypothesis_tests(self, df: pd.DataFrame, tmp_path: Path) -> None:
        """All three hypothesis tests are included."""
        path = generate_markdown_report(df, output_dir=str(tmp_path), language="zh")
        content = Path(path).read_text(encoding="utf-8")

        assert "配对 t 检验" in content
        assert "satisfaction_score vs performance_score" in content
        assert "独立样本 t 检验" in content
        assert "income by gender" in content
        assert "卡方检验" in content
        assert "gender vs department" in content

    def test_hypothesis_tests_have_values(self, df: pd.DataFrame, tmp_path: Path) -> None:
        """Hypothesis test results contain actual numeric values."""
        path = generate_markdown_report(df, output_dir=str(tmp_path), language="zh")
        content = Path(path).read_text(encoding="utf-8")

        # All three should have p-values and significance markers
        assert "p 值" in content
        assert "统计量" in content
        assert "significant" in content or "显著" in content

    def test_plots_included_when_provided(self, df: pd.DataFrame, tmp_path: Path) -> None:
        """When a plots dict is given, images are referenced in the report."""
        plots = {
            "histogram": "/tmp/plots/hist.png",
            "heatmap": "/tmp/plots/heatmap.png",
        }
        path = generate_markdown_report(df, output_dir=str(tmp_path), plots=plots, language="zh")
        content = Path(path).read_text(encoding="utf-8")

        assert "hist.png" in content
        assert "heatmap.png" in content
        assert "直方图" in content

    def test_visualization_section_skipped_without_plots(
        self, df: pd.DataFrame, tmp_path: Path
    ) -> None:
        """When no plots dict is given, the visualisation section is absent."""
        path = generate_markdown_report(df, output_dir=str(tmp_path), plots=None, language="zh")
        content = Path(path).read_text(encoding="utf-8")

        # The heading for visualisation should not exist when plots is None.
        assert "可视化" not in content

    def test_output_dir_created(self, df: pd.DataFrame, tmp_path: Path) -> None:
        """The output directory is created if it does not exist."""
        nested = tmp_path / "some" / "nested" / "dir"
        path = generate_markdown_report(df, output_dir=str(nested), language="zh")
        assert Path(path).parent.exists()
        assert Path(path).exists()

    def test_timestamp_in_report(self, df: pd.DataFrame, tmp_path: Path) -> None:
        """A generation timestamp is included in the report."""
        path = generate_markdown_report(df, output_dir=str(tmp_path), language="zh")
        content = Path(path).read_text(encoding="utf-8")
        assert "生成时间" in content


# ---------------------------------------------------------------------------
# generate_html_report
# ---------------------------------------------------------------------------


class TestGenerateHTMLReport:
    def test_creates_html_file(self, df: pd.DataFrame, tmp_path: Path) -> None:
        """The HTML report file is created at the expected path."""
        path = generate_html_report(df, output_dir=str(tmp_path), language="zh")
        assert Path(path).exists()
        assert path.endswith("eda_report.html")

    def test_contains_html_structure(self, df: pd.DataFrame, tmp_path: Path) -> None:
        """The HTML file has proper HTML document structure."""
        path = generate_html_report(df, output_dir=str(tmp_path), language="zh")
        content = Path(path).read_text(encoding="utf-8")

        assert "<!DOCTYPE html>" in content
        assert "<html" in content
        assert "</html>" in content
        assert "<head>" in content
        assert "<body>" in content
        assert "<title>EDA 报告</title>" in content or "EDA" in content

    def test_contains_markdown_content(self, df: pd.DataFrame, tmp_path: Path) -> None:
        """Key content from the markdown report survives into HTML."""
        path = generate_html_report(df, output_dir=str(tmp_path), language="zh")
        content = Path(path).read_text(encoding="utf-8")

        assert "数据概览" in content
        assert "描述性统计" in content
        assert "正态性检验" in content
        assert "相关性分析" in content
        assert "假设检验" in content

    def test_plot_images_in_html(self, df: pd.DataFrame, tmp_path: Path) -> None:
        """Plot images appear as img tags in the HTML output."""
        plots = {
            "histogram": "/tmp/plots/hist.png",
            "heatmap": "/tmp/plots/heatmap.png",
        }
        path = generate_html_report(df, output_dir=str(tmp_path), plots=plots, language="zh")
        content = Path(path).read_text(encoding="utf-8")

        assert "/tmp/plots/hist.png" in content
        assert "/tmp/plots/heatmap.png" in content

    def test_output_dir_created(self, df: pd.DataFrame, tmp_path: Path) -> None:
        """The output directory is created for HTML reports as well."""
        nested = tmp_path / "html" / "reports"
        path = generate_html_report(df, output_dir=str(nested), language="zh")
        assert Path(path).parent.exists()
        assert Path(path).exists()
