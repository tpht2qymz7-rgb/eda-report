"""Markdown and HTML report generation for exploratory data analysis.

Provides ``generate_markdown_report`` and ``generate_html_report`` to
produce a structured EDA report covering data overview, descriptive
statistics, data quality, normality tests, correlation analysis,
hypothesis tests, and visualisations.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from eda_report.load import get_missing_summary, get_overview
from eda_report.stats import (
    chi_square_test,
    correlation_matrix,
    describe_numeric,
    test_normality,
    ttest_independent,
    ttest_two_sample,
)

# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------


def _fmt(val: Any, decimals: int = 4) -> str:
    """Format a numeric value to *decimals* places, or return str."""
    if isinstance(val, float):
        return f"{val:.{decimals}f}"
    return str(val)


def _df_to_markdown(df: pd.DataFrame, decimals: int = 4) -> str:
    """Convert a DataFrame to a Markdown table with numeric formatting."""
    out = df.copy()
    for col in out.select_dtypes(include="float").columns:
        out[col] = out[col].apply(lambda v: _fmt(v, decimals))
    return out.to_markdown(index=False, numalign="right", stralign="left")


# ---------------------------------------------------------------------------
# Section builders
# ---------------------------------------------------------------------------


def _section_data_overview(df: pd.DataFrame) -> str:
    """Build the data overview section."""
    rows, cols = df.shape
    overview = get_overview(df)

    lines = [
        "## 1. 数据概览",
        "",
        f"- **行数 (样本数)**: {rows}",
        f"- **列数 (特征数)**: {cols}",
        f"- **内存占用**: {_fmt(overview['memory_usage'] / 1024, 1)} KB",
        "",
        "### 列名与数据类型",
        "",
    ]

    dtype_info = pd.DataFrame(
        {
            "列名": df.columns,
            "数据类型": [str(dt) for dt in df.dtypes.values],
            "非空计数": df.notna().sum().values,
            "唯一值": [df[c].nunique() for c in df.columns],
        }
    )
    lines.append(_df_to_markdown(dtype_info))
    lines.append("")

    lines.append("### 前5行数据")
    lines.append("")
    lines.append(_df_to_markdown(df.head()))
    lines.append("")

    return "\n".join(lines)


def _section_descriptive_stats(df: pd.DataFrame) -> str:
    """Build the descriptive statistics section."""
    lines = [
        "## 2. 描述性统计",
        "",
    ]
    desc = describe_numeric(df)
    if desc.empty:
        lines.append("（无数值型列可描述）")
    else:
        lines.append(_df_to_markdown(desc))
    lines.append("")
    return "\n".join(lines)


def _section_data_quality(df: pd.DataFrame) -> str:
    """Build the data quality section."""
    lines = [
        "## 3. 数据质量",
        "",
    ]

    # Missing summary
    missing = get_missing_summary(df)
    total_missing = missing["missing_count"].sum()
    lines.append(f"- **总缺失单元格数**: {total_missing}")
    if total_missing > 0:
        lines.append(f"- **缺失率**: {_fmt(total_missing / (df.shape[0] * df.shape[1]) * 100)}%")
    lines.append("")

    if total_missing > 0:
        has_missing = missing[missing["missing_count"] > 0]
        if not has_missing.empty:
            lines.append("### 缺失值详情")
            lines.append("")
            lines.append(_df_to_markdown(has_missing))
            lines.append("")

    # Column types
    overview = get_overview(df)
    col_types = overview["columns"]
    lines.append("### 列类型分布")
    lines.append("")
    type_counts = pd.Series(list(col_types.values())).value_counts()
    for dtype, count in type_counts.items():
        lines.append(f"- **{dtype}**: {count}")
    lines.append("")

    return "\n".join(lines)


def _section_normality(df: pd.DataFrame) -> str:
    """Build the normality test section."""
    lines = [
        "## 4. 正态性检验 (Shapiro-Wilk)",
        "",
    ]
    norm = test_normality(df)
    if norm.empty:
        lines.append("（无可测试的数值型列）")
    else:
        lines.append(_df_to_markdown(norm))
        lines.append("")
        normal_cols = norm[norm["is_normal"] == True]["column"].tolist()
        if normal_cols:
            lines.append(f"- 符合正态分布的列: {', '.join(normal_cols)}")
        else:
            lines.append("- 所有列均不满足正态分布 (p < 0.05)")
    lines.append("")
    return "\n".join(lines)


def _section_correlation(df: pd.DataFrame, plots: dict[str, str] | None) -> str:
    """Build the correlation analysis section."""
    lines = [
        "## 5. 相关性分析",
        "",
    ]
    corr = correlation_matrix(df)
    if corr.empty:
        lines.append("（无可计算相关性的数值型列）")
    else:
        lines.append("### Pearson 相关系数矩阵")
        lines.append("")
        lines.append(_df_to_markdown(corr.reset_index().rename(columns={"index": ""})))
        lines.append("")

        # Heatmap image
        if plots and "heatmap" in plots:
            rel_path = _relative_plot_path(plots["heatmap"])
            lines.append("### 热力图")
            lines.append("")
            lines.append(f"![相关性热力图]({rel_path})")
            lines.append("")

    return "\n".join(lines)


def _section_hypothesis_tests(df: pd.DataFrame) -> str:
    """Build the hypothesis tests section."""
    lines = [
        "## 6. 假设检验",
        "",
    ]

    # ---- 6.1 Paired t-test: satisfaction_score vs performance_score ----
    lines.append("### 6.1 配对 t 检验: satisfaction_score vs performance_score")
    lines.append("")
    try:
        t_paired = ttest_two_sample(df, "satisfaction_score", "performance_score")
        lines.append(
            _format_test_result(
                {
                    "统计量 (statistic)": t_paired["statistic"],
                    "p 值 (p_value)": t_paired["p_value"],
                    "均值差 (mean_diff)": t_paired["mean_diff"],
                    "样本数 (n)": t_paired["n"],
                    "是否显著 (significant)": t_paired["significant"],
                }
            )
        )
    except Exception as exc:
        lines.append(f"  > 检验失败: {exc}")
    lines.append("")

    # ---- 6.2 Independent t-test: income by gender ----
    lines.append("### 6.2 独立样本 t 检验: income by gender (Male vs Female)")
    lines.append("")
    try:
        t_ind = ttest_independent(
            df, column="income", group_col="gender", group1="Male", group2="Female"
        )
        lines.append(
            _format_test_result(
                {
                    "Male 均值 (group1_mean)": t_ind["group1_mean"],
                    "Female 均值 (group2_mean)": t_ind["group2_mean"],
                    "统计量 (statistic)": t_ind["statistic"],
                    "p 值 (p_value)": t_ind["p_value"],
                    "是否显著 (significant)": t_ind["significant"],
                    "Levene 统计量": t_ind["levene_statistic"],
                    "Levene p 值": t_ind["levene_p_value"],
                    "方差齐性 (equal_variance)": t_ind["equal_variance"],
                }
            )
        )
    except Exception as exc:
        lines.append(f"  > 检验失败: {exc}")
    lines.append("")

    # ---- 6.3 Chi-square: gender vs department ----
    lines.append("### 6.3 卡方检验: gender vs department")
    lines.append("")
    try:
        chi2 = chi_square_test(df, "gender", "department")
        lines.append(
            _format_test_result(
                {
                    "统计量 (statistic)": chi2["statistic"],
                    "p 值 (p_value)": chi2["p_value"],
                    "自由度 (dof)": chi2["dof"],
                    "期望频数最小值 (expected_min)": chi2["expected_min"],
                    "期望频数最大值 (expected_max)": chi2["expected_max"],
                    "是否显著 (significant)": chi2["significant"],
                }
            )
        )
    except Exception as exc:
        lines.append(f"  > 检验失败: {exc}")
    lines.append("")

    return "\n".join(lines)


def _section_visualization(plots: dict[str, str] | None) -> str:
    """Build the visualisation section from the *plots* dict."""
    if not plots:
        return ""

    lines = [
        "## 7. 可视化",
        "",
    ]

    name_labels = {
        "histogram": "直方图",
        "boxplot": "箱线图",
        "correlation_heatmap": "相关性热力图",
        "pairplot": "分布矩阵图",
        "missing_heatmap": "缺失值热力图",
    }

    for name, path in plots.items():
        label = name_labels.get(name, name)
        rel_path = _relative_plot_path(path)
        lines.append(f"### {label}")
        lines.append("")
        lines.append(f"![{label}]({rel_path})")
        lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _format_test_result(data: dict[str, Any]) -> str:
    """Format a test-result dict as a compact Markdown table."""
    rows = []
    for key, val in data.items():
        if isinstance(val, bool):
            display = "是 ✓" if val else "否 ✗"
        else:
            display = _fmt(val) if isinstance(val, float) else str(val)
        rows.append(f"| {key} | {display} |")
    return "| 指标 | 值 |\n| --- | --- |\n" + "\n".join(rows)


def _relative_plot_path(absolute_path: str) -> str:
    """Convert an absolute plot path to a relative path for Markdown."""
    p = Path(absolute_path)
    # If the path is inside the output directory, try to make it relative
    # so the markdown remains portable.
    try:
        return str(p.relative_to(Path.cwd()))
    except ValueError:
        return str(p)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# English section builders
# ---------------------------------------------------------------------------


TEMPLATES: dict[str, dict[str, str]] = {
    "en": {
        "title": "EDA Report",
        "generated": "Generated",
        "overview_title": "1. Data Overview",
        "rows": "Rows (samples)",
        "cols": "Columns (features)",
        "memory": "Memory usage",
        "column_name": "Column",
        "dtype": "Data Type",
        "non_null": "Non-Null Count",
        "unique": "Unique Values",
        "head": "First 5 Rows",
        "desc_title": "2. Descriptive Statistics",
        "no_numeric": "(No numeric columns to describe)",
        "quality_title": "3. Data Quality",
        "total_missing": "Total missing cells",
        "missing_rate": "Missing rate",
        "missing_detail": "Missing Value Details",
        "dtype_dist": "Column Type Distribution",
        "norm_title": "4. Normality Test (Shapiro-Wilk)",
        "no_numeric_norm": "(No numeric columns to test)",
        "normal_cols": "Columns following a normal distribution",
        "no_normal": "No columns follow a normal distribution (p < 0.05)",
        "corr_title": "5. Correlation Analysis",
        "no_numeric_corr": "(No numeric columns for correlation)",
        "corr_matrix": "Pearson Correlation Matrix",
        "heatmap": "Heatmap",
        "hypothesis_title": "6. Hypothesis Tests",
        "test_paired": "6.1 Paired t-test",
        "test_independent": "6.2 Independent t-test",
        "test_chisquare": "6.3 Chi-Square Test",
        "test_failed": "Test failed",
        "viz_title": "7. Visualization",
    },
    "zh": {
        "title": "EDA 报告",
        "generated": "生成时间",
        "overview_title": "1. 数据概览",
        "rows": "行数 (样本数)",
        "cols": "列数 (特征数)",
        "memory": "内存占用",
        "column_name": "列名",
        "dtype": "数据类型",
        "non_null": "非空计数",
        "unique": "唯一值",
        "head": "前5行数据",
        "desc_title": "2. 描述性统计",
        "no_numeric": "（无数值型列可描述）",
        "quality_title": "3. 数据质量",
        "total_missing": "总缺失单元格数",
        "missing_rate": "缺失率",
        "missing_detail": "缺失值详情",
        "dtype_dist": "列类型分布",
        "norm_title": "4. 正态性检验 (Shapiro-Wilk)",
        "no_numeric_norm": "（无可测试的数值型列）",
        "normal_cols": "符合正态分布的列",
        "no_normal": "所有列均不满足正态分布 (p < 0.05)",
        "corr_title": "5. 相关性分析",
        "no_numeric_corr": "（无可计算相关性的数值型列）",
        "corr_matrix": "Pearson 相关系数矩阵",
        "heatmap": "热力图",
        "hypothesis_title": "6. 假设检验",
        "test_paired": "6.1 配对 t 检验",
        "test_independent": "6.2 独立样本 t 检验",
        "test_chisquare": "6.3 卡方检验",
        "test_failed": "检验失败",
        "viz_title": "7. 可视化",
    },
}

VIZ_LABELS: dict[str, dict[str, str]] = {
    "en": {
        "histogram": "Histograms",
        "boxplot": "Boxplots",
        "correlation_heatmap": "Correlation Heatmap",
        "pairplot": "Scatter Matrix",
        "missing_heatmap": "Missing Value Heatmap",
        "categorical_bars": "Categorical Bar Charts",
    },
    "zh": {
        "histogram": "直方图",
        "boxplot": "箱线图",
        "correlation_heatmap": "相关性热力图",
        "pairplot": "分布矩阵图",
        "missing_heatmap": "缺失值热力图",
        "categorical_bars": "分类柱状图",
    },
}

TEST_LABELS: dict[str, dict[str, str]] = {
    "en": {
        "statistic": "Statistic",
        "p_value": "p-value",
        "significant": "Significant",
        "yes": "Yes ✓",
        "no": "No ✗",
        "mean_diff": "Mean Difference",
        "sample_size": "Sample Size (n)",
        "group1_mean": "Group 1 Mean",
        "group2_mean": "Group 2 Mean",
        "levene_stat": "Levene Statistic",
        "levene_p": "Levene p-value",
        "equal_var": "Equal Variance",
        "dof": "Degrees of Freedom",
        "expected_min": "Expected Min",
        "expected_max": "Expected Max",
    },
    "zh": {
        "statistic": "统计量",
        "p_value": "p 值",
        "significant": "是否显著",
        "yes": "是 ✓",
        "no": "否 ✗",
        "mean_diff": "均值差",
        "sample_size": "样本数 (n)",
        "group1_mean": "Group1 均值",
        "group2_mean": "Group2 均值",
        "levene_stat": "Levene 统计量",
        "levene_p": "Levene p 值",
        "equal_var": "方差齐性",
        "dof": "自由度",
        "expected_min": "期望频数最小值",
        "expected_max": "期望频数最大值",
    },
}


def _t(lang: str, key: str) -> str:
    """Translate *key* into *lang*."""
    return TEMPLATES.get(lang, TEMPLATES["en"]).get(key, key)


def _vl(lang: str, key: str) -> str:
    return VIZ_LABELS.get(lang, VIZ_LABELS["en"]).get(key, key)


def _tl(lang: str, key: str) -> str:
    return TEST_LABELS.get(lang, TEST_LABELS["en"]).get(key, key)


def generate_markdown_report(
    df: pd.DataFrame,
    output_dir: str = "output",
    plots: dict[str, str] | None = None,
    language: str = "en",
    report_title: str | None = None,
) -> str:
    """Generate a complete EDA markdown report and write it to disk.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataset.
    output_dir : str
        Directory to write the report file into.  Created if necessary.
    plots : dict[str, str] or None
        Optional mapping of plot names to absolute file paths for embedded
        images (e.g. ``{"histogram": "/tmp/plots/hist.png"}``).
    language : str
        ``"en"`` or ``"zh"``.
    report_title : str or None
        Custom report title.  Falls back to the template default.

    Returns
    -------
    str
        Absolute file path of the written report (``output_dir/eda_report.md``).
    """
    t = lambda k: _t(language, k)

    out_path = Path(output_dir).expanduser().resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    sections = [
        f"# {report_title or t('title')}",
        "",
        f"*{t('generated')}: {pd.Timestamp.now():%Y-%m-%d %H:%M:%S}*",
        "",
        _section_data_overview_lang(df, language),
        _section_descriptive_stats_lang(df, language),
        _section_data_quality_lang(df, language),
        _section_normality_lang(df, language),
        _section_correlation_lang(df, plots, language),
        _section_hypothesis_tests_lang(df, language),
        _section_visualization_lang(plots, language),
    ]

    report = "\n".join(sections)

    report_file = out_path / "eda_report.md"
    report_file.write_text(report, encoding="utf-8")
    return str(report_file)


def generate_html_report(
    df: pd.DataFrame,
    output_dir: str = "output",
    plots: dict[str, str] | None = None,
    language: str = "en",
    report_title: str | None = None,
) -> str:
    """Generate an HTML EDA report (converted from markdown).

    Parameters
    ----------
    df : pd.DataFrame
        Input dataset.
    output_dir : str
        Directory to write the report file into.  Created if necessary.
    plots : dict[str, str] or None
        Optional mapping of plot names to absolute file paths for embedded
        image tags.
    language : str
        ``"en"`` or ``"zh"``.
    report_title : str or None
        Custom report title.

    Returns
    -------
    str
        Absolute file path of the written report (``output_dir/eda_report.html``).
    """
    t = lambda k: _t(language, k)
    markdown_text = generate_markdown_report(
        df, output_dir=output_dir, plots=plots,
        language=language, report_title=report_title,
    )

    # Try to use the ``markdown`` library; fall back to simple HTML wrapping.
    try:
        import markdown as md_lib  # type: ignore[import-untyped]

        body = md_lib.markdown(
            Path(markdown_text).read_text(encoding="utf-8"),
            extensions=["tables", "fenced_code"],
        )
    except ImportError:
        raw = Path(markdown_text).read_text(encoding="utf-8")
        body = _manual_markdown_to_html(raw)

    html_lang = "zh-CN" if language == "zh" else "en"
    html = f"""<!DOCTYPE html>
<html lang="{html_lang}">
<head>
<meta charset="utf-8">
<title>{report_title or t('title')}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
         max-width: 960px; margin: 2em auto; padding: 0 1em; color: #333; }}
  h1, h2, h3 {{ color: #1a1a2e; }}
  table {{ border-collapse: collapse; width: 100%; margin: 1em 0; }}
  th, td {{ border: 1px solid #ccc; padding: 0.5em; text-align: right; }}
  th {{ background: #f0f0f0; text-align: center; }}
  img {{ max-width: 100%; height: auto; }}
  blockquote {{ border-left: 4px solid #ddd; margin-left: 0; padding-left: 1em; color: #666; }}
</style>
</head>
<body>
{body}
</body>
</html>"""

    out_path = Path(output_dir).expanduser().resolve()
    out_path.mkdir(parents=True, exist_ok=True)
    html_file = out_path / "eda_report.html"
    html_file.write_text(html, encoding="utf-8")
    return str(html_file)


# ---------------------------------------------------------------------------
# Language-aware section builders
# ---------------------------------------------------------------------------


def _section_data_overview_lang(df: pd.DataFrame, language: str) -> str:
    t = lambda k: _t(language, k)
    rows, cols = df.shape
    overview = get_overview(df)

    lines = [
        f"## {t('overview_title')}",
        "",
        f"- **{t('rows')}**: {rows}",
        f"- **{t('cols')}**: {cols}",
        f"- **{t('memory')}**: {_fmt(overview['memory_usage'] / 1024, 1)} KB",
        "",
        f"### {t('column_name')} & {t('dtype')}",
        "",
    ]
    dtype_info = pd.DataFrame(
        {
            t("column_name"): df.columns,
            t("dtype"): [str(dt) for dt in df.dtypes.values],
            t("non_null"): df.notna().sum().values,
            t("unique"): [df[c].nunique() for c in df.columns],
        }
    )
    lines.append(_df_to_markdown(dtype_info))
    lines.append("")
    lines.append(f"### {t('head')}")
    lines.append("")
    lines.append(_df_to_markdown(df.head()))
    lines.append("")
    return "\n".join(lines)


def _section_descriptive_stats_lang(df: pd.DataFrame, language: str) -> str:
    t = lambda k: _t(language, k)
    lines = [f"## {t('desc_title')}", ""]
    desc = describe_numeric(df)
    if desc.empty:
        lines.append(t("no_numeric"))
    else:
        lines.append(_df_to_markdown(desc))
    lines.append("")
    return "\n".join(lines)


def _section_data_quality_lang(df: pd.DataFrame, language: str) -> str:
    t = lambda k: _t(language, k)
    lines = [f"## {t('quality_title')}", ""]
    missing = get_missing_summary(df)
    total_missing = missing["missing_count"].sum()
    lines.append(f"- **{t('total_missing')}**: {total_missing}")
    if total_missing > 0:
        lines.append(f"- **{t('missing_rate')}**: {_fmt(total_missing / (df.shape[0] * df.shape[1]) * 100)}%")
    lines.append("")
    if total_missing > 0:
        has_missing = missing[missing["missing_count"] > 0]
        if not has_missing.empty:
            lines.append(f"### {t('missing_detail')}")
            lines.append("")
            lines.append(_df_to_markdown(has_missing))
            lines.append("")
    overview = get_overview(df)
    col_types = overview["columns"]
    lines.append(f"### {t('dtype_dist')}")
    lines.append("")
    type_counts = pd.Series(list(col_types.values())).value_counts()
    for dtype, count in type_counts.items():
        lines.append(f"- **{dtype}**: {count}")
    lines.append("")
    return "\n".join(lines)


def _section_normality_lang(df: pd.DataFrame, language: str) -> str:
    t = lambda k: _t(language, k)
    lines = [f"## {t('norm_title')}", ""]
    norm = test_normality(df)
    if norm.empty:
        lines.append(t("no_numeric_norm"))
    else:
        lines.append(_df_to_markdown(norm))
        lines.append("")
        normal_cols = norm[norm["is_normal"] == True]["column"].tolist()
        if normal_cols:
            lines.append(f"- {t('normal_cols')}: {', '.join(normal_cols)}")
        else:
            lines.append(f"- {t('no_normal')}")
    lines.append("")
    return "\n".join(lines)


def _section_correlation_lang(
    df: pd.DataFrame, plots: dict[str, str] | None, language: str
) -> str:
    t = lambda k: _t(language, k)
    vl = lambda k: _vl(language, k)
    lines = [f"## {t('corr_title')}", ""]
    corr = correlation_matrix(df)
    if corr.empty:
        lines.append(t("no_numeric_corr"))
    else:
        lines.append(f"### {t('corr_matrix')}")
        lines.append("")
        lines.append(_df_to_markdown(corr.reset_index().rename(columns={"index": ""})))
        lines.append("")
        if plots and "correlation_heatmap" in plots:
            rel_path = _relative_plot_path(plots["correlation_heatmap"])
            lines.append(f"### {vl('correlation_heatmap')}")
            lines.append("")
            lines.append(f"![{vl('correlation_heatmap')}]({rel_path})")
            lines.append("")
    return "\n".join(lines)


def _section_hypothesis_tests_lang(df: pd.DataFrame, language: str) -> str:
    t = lambda k: _t(language, k)
    tl = lambda k: _tl(language, k)
    lines = [f"## {t('hypothesis_title')}", ""]

    # Paired t-test
    lines.append(f"### {t('test_paired')}: satisfaction_score vs performance_score")
    lines.append("")
    try:
        res = ttest_two_sample(df, "satisfaction_score", "performance_score")
        lines.append(
            _format_test_result_lang({
                tl("statistic"): res["statistic"],
                tl("p_value"): res["p_value"],
                tl("mean_diff"): res["mean_diff"],
                tl("sample_size"): res["n"],
                tl("significant"): res["significant"],
            }, language)
        )
    except Exception as exc:
        lines.append(f"  > {t('test_failed')}: {exc}")
    lines.append("")

    # Independent t-test
    lines.append(f"### {t('test_independent')}: income by gender (Male vs Female)")
    lines.append("")
    try:
        res = ttest_independent(
            df, column="income", group_col="gender", group1="Male", group2="Female"
        )
        lines.append(
            _format_test_result_lang({
                tl("group1_mean"): res["group1_mean"],
                tl("group2_mean"): res["group2_mean"],
                tl("statistic"): res["statistic"],
                tl("p_value"): res["p_value"],
                tl("significant"): res["significant"],
                tl("levene_stat"): res["levene_statistic"],
                tl("levene_p"): res["levene_p_value"],
                tl("equal_var"): res["equal_variance"],
            }, language)
        )
    except Exception as exc:
        lines.append(f"  > {t('test_failed')}: {exc}")
    lines.append("")

    # Chi-square test
    lines.append(f"### {t('test_chisquare')}: gender vs department")
    lines.append("")
    try:
        res = chi_square_test(df, "gender", "department")
        lines.append(
            _format_test_result_lang({
                tl("statistic"): res["statistic"],
                tl("p_value"): res["p_value"],
                tl("dof"): res["dof"],
                tl("expected_min"): res["expected_min"],
                tl("expected_max"): res["expected_max"],
                tl("significant"): res["significant"],
            }, language)
        )
    except Exception as exc:
        lines.append(f"  > {t('test_failed')}: {exc}")
    lines.append("")
    return "\n".join(lines)


def _section_visualization_lang(
    plots: dict[str, str] | None, language: str
) -> str:
    if not plots:
        return ""
    t = lambda k: _t(language, k)
    vl = lambda k: _vl(language, k)
    lines = [f"## {t('viz_title')}", ""]
    for name, path in plots.items():
        label = vl(name) or name
        rel_path = _relative_plot_path(path)
        lines.append(f"### {label}")
        lines.append("")
        lines.append(f"![{label}]({rel_path})")
        lines.append("")
    return "\n".join(lines)


def _format_test_result_lang(data: dict[str, Any], language: str) -> str:
    tl = lambda k: _tl(language, k)
    rows = []
    for key, val in data.items():
        if isinstance(val, bool):
            display = tl("yes") if val else tl("no")
        else:
            display = _fmt(val) if isinstance(val, float) else str(val)
        rows.append(f"| {key} | {display} |")
    return "| Metric | Value |\n| --- | --- |\n" + "\n".join(rows)


def _manual_markdown_to_html(text: str) -> str:
    """Minimal markdown-to-HTML conversion (fallback)."""
    import html as html_mod

    lines = text.split("\n")
    out: list[str] = []
    in_table = False

    for line in lines:
        if line.startswith("# "):
            out.append(f"<h1>{line[2:]}</h1>")
        elif line.startswith("## "):
            out.append(f"<h2>{line[3:]}</h2>")
        elif line.startswith("### "):
            out.append(f"<h3>{line[4:]}</h3>")
        elif line.startswith("| ") and "|" in line:
            if not in_table:
                in_table = True
                out.append("<table>")
            cols = [
                f"<{'th' if out[-1].startswith('<tr') else 'td'}>{c.strip()}</{'th' if out[-1].startswith('<tr') else 'td'}>"
                for c in line.split("|")[1:-1]
            ]
            # Skip separator lines (|---|)
            if all("-" in c for c in line.split("|")[1:-1] if c.strip()):
                continue
            out.append(f"<tr>{''.join(cols)}</tr>")
        else:
            if in_table:
                out.append("</table>")
                in_table = False
            if line.startswith("!"):
                # Image markdown: ![alt](path)
                if "(" in line and ")" in line:
                    alt = line[line.index("[") + 1 : line.index("]")]
                    src = line[line.index("(") + 1 : line.index(")")]
                    out.append(f'<img src="{html_mod.escape(src)}" alt="{html_mod.escape(alt)}">')
                else:
                    out.append(html_mod.escape(line))
            elif line.startswith("- "):
                out.append(f"<li>{line[2:]}</li>")
            elif line.strip() == "":
                out.append("<br>")
            elif line.startswith("**") and line.endswith("**"):
                out.append(f"<strong>{line[2:-2]}</strong>")
            else:
                out.append(f"<p>{html_mod.escape(line)}</p>")

    if in_table:
        out.append("</table>")

    return "\n".join(out)
