#!/usr/bin/env python3
"""
End-to-End EDA Pipeline Demo
============================
Single entry point that runs the complete EDA pipeline:
  Load Data → Profile → Analyze → Visualize → Report

Usage:
  python3 run_pipeline.py                          # uses default config
  python3 run_pipeline.py --data path/to/file.csv   # custom data
  python3 run_pipeline.py --lang zh                 # Chinese report
  python3 run_pipeline.py --title "My Report"       # custom title
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

from tqdm import tqdm

from eda_report.config import load_config
from eda_report.load import load_data, get_overview
from eda_report.report import generate_html_report, generate_markdown_report
from eda_report.stats import (
    chi_square_test,
    correlation_matrix,
    describe_numeric,
    test_normality,
    ttest_independent,
    ttest_two_sample,
)
from eda_report.visualize import generate_all_plots

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
LOGGER = logging.getLogger("pipeline")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="End-to-end EDA Pipeline: CSV → complete analysis report.",
    )
    parser.add_argument("--data", default=None, help="Path to CSV file (overrides config)")
    parser.add_argument("--config", default=None, help="Path to YAML config file")
    parser.add_argument("--output-dir", default=None, help="Output directory")
    parser.add_argument("--lang", choices=("en", "zh"), default=None, help="Report language")
    parser.add_argument("--title", default=None, help="Report title")
    parser.add_argument("--format", choices=("md", "html", "both"), default=None, help="Output format")
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose debug output")
    return parser.parse_args()


def print_separator(title: str) -> None:
    width = 60
    print(f"\n{'=' * width}")
    print(f"  {title}")
    print(f"{'=' * width}\n")


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # Resolve parameters: CLI > config > defaults
    data_path = args.data or cfg["data"]["sample_file"]
    output_dir = args.output_dir or cfg["report"]["output_dir"]
    lang = args.lang or cfg["report"]["language"]
    title = args.title or cfg["report"]["title"]
    fmt = args.format or cfg["report"]["output_format"]

    total_start = time.time()

    # ── Step 1: Load ────────────────────────────────────────────────────────
    print_separator("STEP 1: Load Data")
    LOGGER.info("Loading dataset from: %s", data_path)
    df = load_data(data_path)
    overview = get_overview(df)
    LOGGER.info("Loaded %s rows × %s columns (%.1f KB)",
                overview["shape"][0], overview["shape"][1],
                overview["memory_usage"] / 1024)
    print(f"  Columns: {', '.join(df.columns)}")

    # ── Step 2: Profile ────────────────────────────────────────────────────
    print_separator("STEP 2: Data Profile")
    col_types = {
        "numeric": [],
        "categorical": [],
        "text": [],
        "datetime": [],
    }

    from eda_report.load import detect_column_types
    col_types = detect_column_types(df)
    for cat, cols in col_types.items():
        if cols:
            print(f"  {cat:12s}: {', '.join(cols)}")

    missing = df.isna().sum()
    missing = missing[missing > 0]
    if not missing.empty:
        print(f"\n  Missing values detected:")
        for col, count in missing.items():
            print(f"    {col}: {count} ({count / len(df) * 100:.1f}%)")
    else:
        print(f"\n  No missing values detected.")

    # ── Step 3: Analyze ────────────────────────────────────────────────────
    print_separator("STEP 3: Statistical Analysis")

    # Descriptive stats
    print("  Descriptive Statistics:")
    desc = describe_numeric(df)
    for _, row in desc.iterrows():
        print(f"    {row['column']:20s} mean={row['mean']:>10.2f}  "
              f"std={row['std']:>8.2f}  skew={row['skew']:>6.2f}  "
              f"kurtosis={row['kurtosis']:>6.2f}")

    # Normality
    norm = test_normality(df)
    normal_cols = norm[norm["is_normal"] == True]["column"].tolist()
    if normal_cols:
        print(f"\n  Normally distributed: {', '.join(normal_cols)}")
    else:
        print(f"\n  No columns follow a normal distribution (p < 0.05)")

    # Correlation
    print(f"\n  Correlation Matrix ({cfg['analysis']['correlation_method']}):")
    corr = correlation_matrix(df, method=cfg["analysis"]["correlation_method"])
    if not corr.empty:
        for col in corr.columns:
            top_corr = corr[col].drop(col).abs().idxmax() if len(corr) > 1 else "-"
            top_val = corr[col].drop(col).abs().max() if len(corr) > 1 else 0
            if top_corr != "-":
                print(f"    {col:20s} → most correlated with: {top_corr:20s} (r={top_val:.3f})")

    # Hypothesis tests
    if cfg["analysis"]["hypothesis_tests"]:
        print(f"\n  Hypothesis Tests:")

        # Paired t-test
        t_paired = ttest_two_sample(df, "satisfaction_score", "performance_score")
        print(f"    Paired t-test (satisfaction vs performance): "
              f"t={t_paired['statistic']:.3f}, p={t_paired['p_value']:.4f}, "
              f"{'significant' if t_paired['significant'] else 'not significant'}")

        # Independent t-test (if gender column exists)
        if "gender" in df.columns and "income" in df.columns:
            try:
                t_ind = ttest_independent(df, "income", "gender", "Male", "Female")
                print(f"    Independent t-test (income: Male vs Female): "
                      f"t={t_ind['statistic']:.3f}, p={t_ind['p_value']:.4f}, "
                      f"{'significant' if t_ind['significant'] else 'not significant'}")
            except (ValueError, KeyError):
                pass

        # Chi-square
        if "gender" in df.columns and "department" in df.columns:
            chi2 = chi_square_test(df, "gender", "department")
            print(f"    Chi-square test (gender vs department): "
                  f"χ²={chi2['statistic']:.3f}, p={chi2['p_value']:.4f}, "
                  f"{'significant' if chi2['significant'] else 'not significant'}")

    # ── Step 4: Visualize ─────────────────────────────────────────────────
    print_separator("STEP 4: Visualization")
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    plots = generate_all_plots(df, output_dir=str(output_path))
    for name, path in plots.items():
        file_size = Path(path).stat().st_size / 1024 if Path(path).exists() else 0
        print(f"  {name:25s} → {path} ({file_size:.0f} KB)")

    # ── Step 5: Report ─────────────────────────────────────────────────────
    print_separator("STEP 5: Report Generation")
    report_paths = []
    if fmt in {"md", "both"}:
        path = generate_markdown_report(
            df, output_dir=str(output_path), plots=plots,
            language=lang, report_title=title,
        )
        report_paths.append(path)
        LOGGER.info("Markdown report: %s", path)

    if fmt in {"html", "both"}:
        path = generate_html_report(
            df, output_dir=str(output_path), plots=plots,
            language=lang, report_title=title,
        )
        report_paths.append(path)
        LOGGER.info("HTML report: %s", path)

    # ── Summary ────────────────────────────────────────────────────────────
    elapsed = time.time() - total_start
    print_separator("PIPELINE COMPLETE")
    print(f"  Input:      {data_path}")
    print(f"  Rows:       {overview['shape'][0]}")
    print(f"  Columns:    {overview['shape'][1]}")
    print(f"  Plots:      {len(plots)} generated")
    print(f"  Reports:    {len(report_paths)} generated")
    for rp in report_paths:
        rel = Path(rp).relative_to(Path.cwd())
        print(f"              {rel}")
    print(f"  Language:   {lang}")
    print(f"  Time:       {elapsed:.1f}s")


if __name__ == "__main__":
    main()
