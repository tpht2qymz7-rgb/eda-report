"""Command-line interface for the ``eda_report`` package."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, Sequence

import pandas as pd
from tqdm import tqdm

from eda_report.config import load_config
from eda_report.load import load_data
from eda_report.report import generate_html_report, generate_markdown_report
from eda_report.stats import (
    correlation_matrix,
    describe_numeric,
    test_normality,
    ttest_two_sample,
)
from eda_report.visualize import generate_all_plots

LOGGER = logging.getLogger(__name__)


def main(argv: Sequence[str] | None = None) -> None:
    """Parse CLI arguments and dispatch to the requested subcommand."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    _configure_logging(args.verbose)

    if not hasattr(args, "func"):
        parser.print_help()
        return

    args.func(args)


def _build_parser() -> argparse.ArgumentParser:
    """Build and return the top-level argument parser."""
    parser = argparse.ArgumentParser(
        prog="eda-report",
        description="Run exploratory data analysis tasks from the command line.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="count",
        default=0,
        help="Increase verbosity. Repeat for more detail.",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Path to YAML config file.",
    )

    subparsers = parser.add_subparsers(dest="command")

    describe_parser = subparsers.add_parser(
        "describe",
        help="Run descriptive statistics on numeric columns.",
    )
    describe_parser.add_argument("path", help="Path to the CSV file.")
    describe_parser.add_argument(
        "--columns",
        help="Comma-separated list of columns to describe.",
    )
    describe_parser.set_defaults(func=_handle_describe)

    normality_parser = subparsers.add_parser(
        "normality",
        help="Run Shapiro-Wilk normality tests.",
    )
    normality_parser.add_argument("path", help="Path to the CSV file.")
    normality_parser.add_argument(
        "--columns",
        help="Comma-separated list of columns to test.",
    )
    normality_parser.set_defaults(func=_handle_normality)

    correlate_parser = subparsers.add_parser(
        "correlate",
        help="Run correlation analysis on numeric columns or a selected pair.",
    )
    correlate_parser.add_argument("path", help="Path to the CSV file.")
    correlate_parser.add_argument(
        "--method",
        choices=("pearson", "spearman", "kendall"),
        default="pearson",
        help="Correlation method to use.",
    )
    correlate_parser.add_argument(
        "--columns",
        help="Comma-separated pair of columns, for example: age,income",
    )
    correlate_parser.set_defaults(func=_handle_correlate)

    ttest_parser = subparsers.add_parser(
        "ttest",
        help="Run a paired two-sample t-test on two columns.",
    )
    ttest_parser.add_argument("path", help="Path to the CSV file.")
    ttest_parser.add_argument("--col1", required=True, help="First column name.")
    ttest_parser.add_argument("--col2", required=True, help="Second column name.")
    ttest_parser.set_defaults(func=_handle_ttest)

    report_parser = subparsers.add_parser(
        "report",
        help="Generate a full EDA report and plots.",
    )
    report_parser.add_argument("path", help="Path to the CSV file.")
    report_parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory where reports and plots will be written.",
    )
    report_parser.add_argument(
        "--format",
        choices=("md", "html", "both"),
        default=None,
        help="Report format to generate.",
    )
    report_parser.add_argument(
        "--lang",
        choices=("en", "zh"),
        default=None,
        help="Report language (English or Chinese).",
    )
    report_parser.add_argument(
        "--title",
        default=None,
        help="Custom report title.",
    )
    report_parser.set_defaults(func=_handle_report)

    return parser


def _configure_logging(verbose: int) -> None:
    """Configure logging based on the requested verbosity level."""
    level = logging.WARNING
    if verbose == 1:
        level = logging.INFO
    elif verbose >= 2:
        level = logging.DEBUG

    logging.basicConfig(level=level, format="%(levelname)s: %(message)s")


def _handle_describe(args: argparse.Namespace) -> None:
    """Run descriptive statistics and print the results."""
    df = _load_dataframe(args.path)
    columns = _parse_column_list(args.columns)

    result = describe_numeric(df, columns=columns)
    _print_section("Descriptive Statistics", result)


def _handle_normality(args: argparse.Namespace) -> None:
    """Run normality tests and print the results."""
    df = _load_dataframe(args.path)
    columns = _parse_column_list(args.columns)

    result = test_normality(df, columns=columns)
    _print_section("Normality Test", result)


def _handle_correlate(args: argparse.Namespace) -> None:
    """Run correlation analysis and print the resulting matrix."""
    df = _load_dataframe(args.path)
    selected_columns = _parse_required_pair(args.columns) if args.columns else None

    analysis_df = df[selected_columns].copy() if selected_columns else df
    result = correlation_matrix(analysis_df, method=args.method)

    title = f"Correlation Matrix ({args.method})"
    _print_section(title, result)


def _handle_ttest(args: argparse.Namespace) -> None:
    """Run a paired t-test and print the result."""
    df = _load_dataframe(args.path)
    result = ttest_two_sample(df, args.col1, args.col2)

    output = pd.DataFrame([result])
    _print_section("Two-Sample T-Test", output)


def _handle_report(args: argparse.Namespace) -> None:
    """Generate plots and report files, then print their paths."""
    # Load config (with CLI overrides)
    cfg = load_config(args.config)
    output_dir = args.output_dir or cfg["report"]["output_dir"]
    fmt = args.format or cfg["report"]["output_format"]
    lang = args.lang or cfg["report"]["language"]
    title = args.title or cfg["report"]["title"]

    df = _load_dataframe(args.path)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    LOGGER.info("Generating plots in %s", output_dir)
    plots = generate_all_plots(df, output_dir=str(output_path))

    report_paths: list[str] = []
    if fmt in {"md", "both"}:
        report_paths.append(
            generate_markdown_report(
                df, output_dir=str(output_path), plots=plots,
                language=lang, report_title=title,
            )
        )
    if fmt in {"html", "both"}:
        report_paths.append(
            generate_html_report(
                df, output_dir=str(output_path), plots=plots,
                language=lang, report_title=title,
            )
        )

    print("Generated plots:")
    _print_mapping(plots)
    print()
    print("Generated reports:")
    for path in report_paths:
        print(path)


def _load_dataframe(path: str) -> pd.DataFrame:
    """Load the dataset and emit verbose context when requested."""
    LOGGER.info("Loading dataset from %s", path)
    df = load_data(path)
    LOGGER.info("Loaded %s rows and %s columns", df.shape[0], df.shape[1])
    return df


def _parse_column_list(value: str | None) -> list[str] | None:
    """Parse a comma-separated column list."""
    if value is None:
        return None

    columns = [item.strip() for item in value.split(",") if item.strip()]
    return columns or None


def _parse_required_pair(value: str) -> list[str]:
    """Parse and validate a comma-separated pair of column names."""
    columns = _parse_column_list(value)
    if columns is None or len(columns) != 2:
        raise SystemExit("--columns for correlate must contain exactly two columns, e.g. age,income")
    return columns


def _print_section(title: str, result: pd.DataFrame) -> None:
    """Print a titled DataFrame result to stdout."""
    print(title)
    print("=" * len(title))

    if result.empty:
        print("No results.")
        return

    show_index = not isinstance(result.index, pd.RangeIndex)
    print(result.to_string(index=show_index))


def _print_mapping(mapping: dict[str, Any]) -> None:
    """Print key-value pairs on separate lines."""
    for key, value in mapping.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
