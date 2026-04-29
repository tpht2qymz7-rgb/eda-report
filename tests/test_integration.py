"""Integration tests for the full EDA report pipeline (Hermes orchestrated)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

SAMPLE_CSV = str(Path(__file__).parent.parent / "sample_data" / "sample.csv")
EXPECTED_SUBCOMMANDS = ["describe", "normality", "correlate", "ttest", "report"]


# ---------------------------------------------------------------------------
# CLI smoke tests — each subcommand runs without error
# ---------------------------------------------------------------------------


def _run_cli(*args: str) -> subprocess.CompletedProcess:
    """Run ``python3 -m eda_report.cli`` with *args* and return result."""
    cmd = [sys.executable, "-m", "eda_report.cli", *args]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=30)


class TestCLIDescribe:
    def test_runs(self) -> None:
        result = _run_cli("describe", SAMPLE_CSV)
        assert result.returncode == 0, result.stderr
        assert "Descriptive Statistics" in result.stdout
        # Should show numeric columns
        for col in ("age", "income", "education_years", "experience_years"):
            assert col in result.stdout

    def test_specific_columns(self) -> None:
        result = _run_cli("describe", SAMPLE_CSV, "--columns", "age,income")
        assert result.returncode == 0, result.stderr
        assert "age" in result.stdout
        assert "income" in result.stdout
        # These should NOT appear
        assert "education_years" not in result.stdout

    def test_missing_file(self) -> None:
        result = _run_cli("describe", "/nonexistent.csv")
        assert result.returncode != 0


class TestCLINormality:
    def test_runs(self) -> None:
        result = _run_cli("normality", SAMPLE_CSV)
        assert result.returncode == 0, result.stderr
        assert "Normality Test" in result.stdout
        assert "is_normal" in result.stdout or "statistic" in result.stdout

    def test_specific_columns(self) -> None:
        result = _run_cli("normality", SAMPLE_CSV, "--columns", "age")
        assert result.returncode == 0, result.stderr


class TestCLICorrelate:
    def test_runs_default(self) -> None:
        result = _run_cli("correlate", SAMPLE_CSV)
        assert result.returncode == 0, result.stderr
        assert "Correlation Matrix" in result.stdout

    def test_with_method_and_columns(self) -> None:
        result = _run_cli(
            "correlate", SAMPLE_CSV, "--method", "spearman",
            "--columns", "age,income",
        )
        assert result.returncode == 0, result.stderr
        assert "age" in result.stdout
        assert "income" in result.stdout

    def test_invalid_columns(self) -> None:
        result = _run_cli("correlate", SAMPLE_CSV, "--columns", "age")
        assert result.returncode != 0


class TestCLITTEst:
    def test_runs(self) -> None:
        result = _run_cli(
            "ttest", SAMPLE_CSV, "--col1", "satisfaction_score",
            "--col2", "performance_score",
        )
        assert result.returncode == 0, result.stderr
        assert "T-Test" in result.stdout
        assert "statistic" in result.stdout or "significant" in result.stdout


class TestCLIReport:
    def test_markdown_report(self, tmp_path: Path) -> None:
        result = _run_cli(
            "report", SAMPLE_CSV, "--output-dir", str(tmp_path),
            "--format", "md", "--lang", "zh",
        )
        assert result.returncode == 0, result.stderr
        md_file = tmp_path / "eda_report.md"
        assert md_file.exists(), f"Report not found at {md_file}"
        content = md_file.read_text()
        # Check key sections exist
        assert "数据概览" in content
        assert "描述性统计" in content
        assert "数据质量" in content
        assert "正态性检验" in content
        assert "相关性分析" in content
        assert "假设检验" in content
        # Check plot images are embedded
        assert ".png" in content

    def test_html_report(self, tmp_path: Path) -> None:
        result = _run_cli(
            "report", SAMPLE_CSV, "--output-dir", str(tmp_path),
            "--format", "html", "--lang", "zh",
        )
        assert result.returncode == 0, result.stderr
        html_file = tmp_path / "eda_report.html"
        assert html_file.exists()
        content = html_file.read_text()
        assert "<html" in content.lower() or "<!DOCTYPE" in content
        assert "数据概览" in content

    def test_both_formats(self, tmp_path: Path) -> None:
        result = _run_cli(
            "report", SAMPLE_CSV, "--output-dir", str(tmp_path),
            "--format", "both", "--lang", "zh",
        )
        assert result.returncode == 0, result.stderr
        assert (tmp_path / "eda_report.md").exists()
        assert (tmp_path / "eda_report.html").exists()

    def test_plots_generated(self, tmp_path: Path) -> None:
        result = _run_cli(
            "report", SAMPLE_CSV, "--output-dir", str(tmp_path),
            "--format", "md",
        )
        assert result.returncode == 0, result.stderr
        # Check that plot files were created and reported in stdout
        assert "histograms" in result.stdout
        assert "boxplots" in result.stdout
        assert "heatmap" in result.stdout or "correlation" in result.stdout
        assert (tmp_path / "histograms.png").exists()
        assert (tmp_path / "boxplots.png").exists()


# ---------------------------------------------------------------------------
# Full pipeline: load → stats → visualize → report via Python API
# ---------------------------------------------------------------------------


class TestFullPipeline:
    """Test the complete EDA pipeline programmatically (not via CLI)."""

    @pytest.fixture
    def df(self) -> pd.DataFrame:
        from eda_report.load import load_data
        return load_data(SAMPLE_CSV)

    def test_load_to_report(self, df: pd.DataFrame, tmp_path: Path) -> None:
        """Exercise the full pipeline: load → stats → visualize → report."""
        # ---- 1. Load ----
        assert len(df) > 0
        assert list(df.columns)

        # ---- 2. Stats ----
        from eda_report.stats import (
            chi_square_test,
            correlation_matrix,
            describe_numeric,
            test_normality,
            ttest_two_sample,
        )

        desc = describe_numeric(df)
        assert not desc.empty, "describe_numeric returned empty"
        assert "age" in desc["column"].values or "income" in desc["column"].values

        norm = test_normality(df)
        assert not norm.empty
        assert "column" in norm.columns
        assert "is_normal" in norm.columns

        corr = correlation_matrix(df)
        assert not corr.empty

        ttest_result = ttest_two_sample(df, "satisfaction_score", "performance_score")
        assert isinstance(ttest_result, dict)
        assert "significant" in ttest_result

        chi2 = chi_square_test(df, "gender", "department")
        assert isinstance(chi2, dict)
        assert "significant" in chi2

        # ---- 3. Visualize ----
        from eda_report.visualize import generate_all_plots
        plots = generate_all_plots(df, output_dir=str(tmp_path / "plots"))
        assert isinstance(plots, dict)
        assert len(plots) > 0
        for name, path in plots.items():
            assert Path(path).exists(), f"Plot {name} not found at {path}"

        # ---- 4. Report ----
        from eda_report.report import generate_markdown_report
        md_path = generate_markdown_report(
            df, output_dir=str(tmp_path), plots=plots, language="zh",
        )
        md_file = Path(md_path)
        assert md_file.exists()
        content = md_file.read_text()
        assert "数据概览" in content
        assert "描述性统计" in content
        assert "假设检验" in content
