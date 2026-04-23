"""Statistical analysis functions built on scipy and statsmodels."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

from eda_report.load import detect_column_types


def describe_numeric(
    df: pd.DataFrame, columns: list[str] | None = None
) -> pd.DataFrame:
    """Return extended descriptive statistics for numeric columns.

    Includes count, mean, std, min, 25%/50%/75% quantiles, max, skew,
    and kurtosis.  Auto-detects numeric columns when *columns* is ``None``.

    Parameters
    ----------
    df : pd.DataFrame
        Input data.
    columns : list[str] or None
        Specific numeric columns to describe.  Auto-detected when ``None``.

    Returns
    -------
    pd.DataFrame
        Descriptive statistics indexed by column name.
    """
    if columns is None:
        col_types = detect_column_types(df)
        columns = col_types["numeric"]

    if not columns:
        return pd.DataFrame()

    result = {}
    for col in columns:
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        if len(series) == 0:
            continue
        desc = series.describe()
        desc["skew"] = float(sp_stats.skew(series))
        desc["kurtosis"] = float(sp_stats.kurtosis(series, fisher=True))
        result[col] = desc

    if not result:
        return pd.DataFrame()
    return pd.DataFrame(result).T.rename_axis("column").reset_index()


def test_normality(
    df: pd.DataFrame, columns: list[str] | None = None
) -> pd.DataFrame:
    """Apply the Shapiro-Wilk test for normality on each numeric column.

    Parameters
    ----------
    df : pd.DataFrame
        Input data.
    columns : list[str] or None
        Columns to test.  Auto-detects numeric columns when ``None``.

    Returns
    -------
    pd.DataFrame
        Columns: ``column``, ``statistic``, ``p_value``, ``is_normal``.
    """
    if columns is None:
        col_types = detect_column_types(df)
        columns = col_types["numeric"]

    rows: list[dict[str, Any]] = []
    for col in columns:
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        if len(series) < 3:
            rows.append(
                {
                    "column": col,
                    "statistic": np.nan,
                    "p_value": np.nan,
                    "is_normal": False,
                }
            )
            continue
        statistic, p_value = sp_stats.shapiro(series)
        rows.append(
            {
                "column": col,
                "statistic": float(statistic),
                "p_value": float(p_value),
                "is_normal": bool(float(p_value) > 0.05),
            }
        )

    result = pd.DataFrame(rows)
    result["is_normal"] = result["is_normal"].astype(bool)
    return result


def correlation_matrix(df: pd.DataFrame, method: str = "pearson") -> pd.DataFrame:
    """Compute pairwise correlation matrix for numeric columns.

    Parameters
    ----------
    df : pd.DataFrame
        Input data.
    method : str
        Correlation method: ``"pearson"`` (default), ``"spearman"``, or
        ``"kendall"``.

    Returns
    -------
    pd.DataFrame
        Correlation matrix.
    """
    col_types = detect_column_types(df)
    numeric_cols = col_types["numeric"]
    return df[numeric_cols].corr(method=method)


def correlation_test(
    df: pd.DataFrame, col1: str, col2: str, method: str = "pearson"
) -> dict[str, Any]:
    """Test the correlation between two columns for significance.

    Parameters
    ----------
    df : pd.DataFrame
        Input data.
    col1 : str
        First column name.
    col2 : str
        Second column name.
    method : str
        ``"pearson"`` (default) or ``"spearman"``.

    Returns
    -------
    dict
        With keys: ``column1``, ``column2``, ``method``, ``r``, ``p_value``,
        ``significant``.
    """
    series1 = pd.to_numeric(df[col1], errors="coerce")
    series2 = pd.to_numeric(df[col2], errors="coerce")
    valid = series1.notna() & series2.notna()

    if method == "spearman":
        r, p_value = sp_stats.spearmanr(series1[valid], series2[valid])
    else:
        r, p_value = sp_stats.pearsonr(series1[valid], series2[valid])

    return {
        "column1": col1,
        "column2": col2,
        "method": method,
        "r": r,
        "p_value": p_value,
        "significant": bool(p_value < 0.05),
    }


def ttest_one_sample(
    df: pd.DataFrame, column: str, popmean: float
) -> dict[str, Any]:
    """Perform a one-sample t-test comparing *column* to a population mean.

    Parameters
    ----------
    df : pd.DataFrame
        Input data.
    column : str
        Numeric column to test.
    popmean : float
        Hypothesised population mean.

    Returns
    -------
    dict
        With keys: ``column``, ``popmean``, ``statistic``, ``p_value``,
        ``significant``, ``mean``, ``n``.
    """
    series = pd.to_numeric(df[column], errors="coerce").dropna()
    statistic, p_value = sp_stats.ttest_1samp(series, popmean)

    return {
        "column": column,
        "popmean": popmean,
        "statistic": statistic,
        "p_value": p_value,
        "significant": bool(p_value < 0.05),
        "mean": float(series.mean()),
        "n": int(len(series)),
    }


def ttest_two_sample(df: pd.DataFrame, col1: str, col2: str) -> dict[str, Any]:
    """Paired t-test comparing two columns from the same subjects.

    Parameters
    ----------
    df : pd.DataFrame
        Input data.
    col1 : str
        First column (e.g. pre-test).
    col2 : str
        Second column (e.g. post-test).

    Returns
    -------
    dict
        With keys: ``col1``, ``col2``, ``statistic``, ``p_value``,
        ``significant``, ``mean_diff``, ``n``.
    """
    series1 = pd.to_numeric(df[col1], errors="coerce")
    series2 = pd.to_numeric(df[col2], errors="coerce")
    valid = series1.notna() & series2.notna()
    x = series1[valid]
    y = series2[valid]

    # Handle identical columns / zero-variance case
    diff = x - y
    if diff.std() == 0:
        return {
            "col1": col1,
            "col2": col2,
            "statistic": 0.0,
            "p_value": 1.0,
            "significant": False,
            "mean_diff": 0.0,
            "n": int(len(x)),
        }
    statistic, p_value = sp_stats.ttest_rel(x, y)

    return {
        "col1": col1,
        "col2": col2,
        "statistic": float(statistic),
        "p_value": float(p_value),
        "significant": bool(float(p_value) < 0.05),
        "mean_diff": float(diff.mean()),
        "n": int(len(x)),
    }


def ttest_independent(
    df: pd.DataFrame,
    column: str,
    group_col: str,
    group1: str,
    group2: str,
) -> dict[str, Any]:
    """Independent two-sample t-test with a Levene variance check.

    Parameters
    ----------
    df : pd.DataFrame
        Input data.
    column : str
        Numeric column to compare across groups.
    group_col : str
        Column containing group labels.
    group1 : str
        Label of the first group.
    group2 : str
        Label of the second group.

    Returns
    -------
    dict
        With keys: ``column``, ``group_col``, ``group1``, ``group2``,
        ``group1_n``, ``group2_n``, ``group1_mean``, ``group2_mean``,
        ``statistic``, ``p_value``, ``significant``,
        ``levene_statistic``, ``levene_p_value``,
        ``equal_variance`` (Levene *p* > 0.05).
    """
    if group1 not in df[group_col].values or group2 not in df[group_col].values:
        raise ValueError(
            f"Group labels {group1!r} and/or {group2!r} not found in column {group_col!r}"
        )
    series = pd.to_numeric(df[column], errors="coerce")
    g1 = series[df[group_col] == group1].dropna()
    g2 = series[df[group_col] == group2].dropna()

    # Levene test for equal variance
    levene_stat, levene_p = sp_stats.levene(g1, g2)
    equal_var = bool(levene_p > 0.05)

    # Welch's t-test is used when equal_var is False
    statistic, p_value = sp_stats.ttest_ind(g1, g2, equal_var=equal_var)

    return {
        "column": column,
        "group_col": group_col,
        "group1": group1,
        "group2": group2,
        "group1_n": int(len(g1)),
        "group2_n": int(len(g2)),
        "group1_mean": float(g1.mean()),
        "group2_mean": float(g2.mean()),
        "statistic": float(statistic),
        "p_value": float(p_value),
        "significant": bool(float(p_value) < 0.05),
        "levene_statistic": float(levene_stat),
        "levene_p_value": float(levene_p),
        "equal_variance": bool(equal_var),
    }


def chi_square_test(df: pd.DataFrame, col1: str, col2: str) -> dict[str, Any]:
    """Perform a chi-square test of independence between two categorical columns.

    Parameters
    ----------
    df : pd.DataFrame
        Input data.
    col1 : str
        First categorical column.
    col2 : str
        Second categorical column.

    Returns
    -------
    dict
        With keys: ``col1``, ``col2``, ``statistic``, ``p_value``,
        ``significant``, ``dof``, ``expected_min``, ``expected_max``.
    """
    if col1 not in df or col2 not in df:
        raise ValueError(f"Columns {col1!r} and {col2!r} must exist in the DataFrame.")

    contingency = pd.crosstab(df[col1], df[col2])
    statistic, p_value, dof, expected = sp_stats.chi2_contingency(contingency)

    return {
        "col1": col1,
        "col2": col2,
        "statistic": statistic,
        "p_value": p_value,
        "significant": bool(p_value < 0.05),
        "dof": int(dof),
        "expected_min": float(expected.min()),
        "expected_max": float(expected.max()),
    }
