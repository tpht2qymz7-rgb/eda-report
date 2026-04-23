"""Tests for statistical analysis helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from eda_report.load import load_data
from eda_report.stats import (
    chi_square_test,
    correlation_matrix,
    correlation_test,
    describe_numeric,
    test_normality,
    ttest_independent,
    ttest_one_sample,
    ttest_two_sample,
)

SAMPLE_PATH = Path("sample_data/sample.csv")


@pytest.fixture(scope="module")
def df() -> pd.DataFrame:
    return load_data(str(SAMPLE_PATH))


# ---------------------------------------------------------------------------
# describe_numeric
# ---------------------------------------------------------------------------


class TestDescribeNumeric:
    def test_default_columns(self, df: pd.DataFrame) -> None:
        result = describe_numeric(df)
        expected_cols = {
            "age",
            "income",
            "education_years",
            "experience_years",
            "satisfaction_score",
            "performance_score",
        }
        assert set(result["column"]) == expected_cols

    def test_specified_columns(self, df: pd.DataFrame) -> None:
        result = describe_numeric(df, columns=["age", "income"])
        assert list(result["column"]) == ["age", "income"]

    def test_output_columns(self, df: pd.DataFrame) -> None:
        result = describe_numeric(df, columns=["age"])
        expected_metrics = {
            "count",
            "mean",
            "std",
            "min",
            "25%",
            "50%",
            "75%",
            "max",
            "skew",
            "kurtosis",
            "column",
        }
        assert set(result.columns) == expected_metrics

    def test_skew_kurtosis_values(self, df: pd.DataFrame) -> None:
        result = describe_numeric(df, columns=["age"])
        row = result.iloc[0]
        assert isinstance(row["skew"], float)
        assert isinstance(row["kurtosis"], float)
        assert not np.isnan(row["mean"])

    def test_empty_dataframe(self) -> None:
        empty = pd.DataFrame({"a": []})
        result = describe_numeric(empty)
        assert result.empty

    def test_no_numeric_columns(self) -> None:
        df_cat = pd.DataFrame({"x": ["a", "b"], "y": ["c", "d"]})
        result = describe_numeric(df_cat)
        assert result.empty


# ---------------------------------------------------------------------------
# test_normality
# ---------------------------------------------------------------------------


class TestNormality:
    def test_default_columns(self, df: pd.DataFrame) -> None:
        result = test_normality(df)
        expected_cols = {
            "age",
            "income",
            "education_years",
            "experience_years",
            "satisfaction_score",
            "performance_score",
        }
        assert set(result["column"]) == expected_cols

    def test_output_columns(self, df: pd.DataFrame) -> None:
        result = test_normality(df, columns=["age"])
        assert set(result.columns) == {"column", "statistic", "p_value", "is_normal"}

    def test_is_normal_bool(self, df: pd.DataFrame) -> None:
        result = test_normality(df, columns=["age"])
        is_normal = result.iloc[0]["is_normal"]
        # pandas stores as np.bool_ in numpy 2.x; check it behaves like bool
        assert is_normal in (True, False)

    def test_statistic_range(self, df: pd.DataFrame) -> None:
        result = test_normality(df, columns=["age"])
        assert 0 < result.iloc[0]["statistic"] <= 1.0

    def test_small_sample(self) -> None:
        small = pd.DataFrame({"x": [1.0, 2.0]})
        result = test_normality(small, columns=["x"])
        assert result.iloc[0]["is_normal"] is False or result.iloc[0]["is_normal"] == False
        assert np.isnan(result.iloc[0]["statistic"])


# ---------------------------------------------------------------------------
# correlation_matrix
# ---------------------------------------------------------------------------


class TestCorrelationMatrix:
    def test_shape(self, df: pd.DataFrame) -> None:
        result = correlation_matrix(df)
        assert result.shape == (6, 6)

    def test_diagonal_is_one(self, df: pd.DataFrame) -> None:
        result = correlation_matrix(df)
        assert np.allclose(np.diag(result), 1.0)

    def test_is_symmetric(self, df: pd.DataFrame) -> None:
        result = correlation_matrix(df)
        assert np.allclose(result, result.T)

    def test_spearman_method(self, df: pd.DataFrame) -> None:
        result = correlation_matrix(df, method="spearman")
        assert np.allclose(np.diag(result), 1.0)

    def test_invalid_method(self, df: pd.DataFrame) -> None:
        with pytest.raises(ValueError):
            correlation_matrix(df, method="unknown")


# ---------------------------------------------------------------------------
# correlation_test
# ---------------------------------------------------------------------------


class TestCorrelationTest:
    def test_output_keys(self, df: pd.DataFrame) -> None:
        result = correlation_test(df, "age", "income")
        assert set(result) == {
            "column1",
            "column2",
            "method",
            "r",
            "p_value",
            "significant",
        }

    def test_pearson_r_range(self, df: pd.DataFrame) -> None:
        result = correlation_test(df, "age", "income", method="pearson")
        assert -1.0 <= result["r"] <= 1.0

    def test_spearman(self, df: pd.DataFrame) -> None:
        result = correlation_test(df, "age", "income", method="spearman")
        assert result["method"] == "spearman"
        assert -1.0 <= result["r"] <= 1.0

    def test_significant_bool(self, df: pd.DataFrame) -> None:
        result = correlation_test(df, "age", "income")
        assert isinstance(result["significant"], bool)

    def test_self_correlation(self, df: pd.DataFrame) -> None:
        result = correlation_test(df, "age", "age")
        assert result["significant"] is False or result["p_value"] > 0


# ---------------------------------------------------------------------------
# ttest_one_sample
# ---------------------------------------------------------------------------


class TestOneSampleTTest:
    def test_output_keys(self, df: pd.DataFrame) -> None:
        result = ttest_one_sample(df, "age", popmean=35)
        assert set(result) == {
            "column",
            "popmean",
            "statistic",
            "p_value",
            "significant",
            "mean",
            "n",
        }

    def test_n_count(self, df: pd.DataFrame) -> None:
        result = ttest_one_sample(df, "age", popmean=35)
        assert result["n"] == len(df)

    def test_popmean_equal_mean(self, df: pd.DataFrame) -> None:
        mean_age = df["age"].mean()
        result = ttest_one_sample(df, "age", popmean=mean_age)
        assert result["significant"] is False
        assert result["p_value"] > 0.05

    def test_popmean_far_from_mean(self, df: pd.DataFrame) -> None:
        result = ttest_one_sample(df, "age", popmean=999)
        assert result["significant"] is True


# ---------------------------------------------------------------------------
# ttest_two_sample
# ---------------------------------------------------------------------------


class TestTwoSampleTTest:
    def test_output_keys(self, df: pd.DataFrame) -> None:
        result = ttest_two_sample(df, "satisfaction_score", "performance_score")
        assert set(result) == {
            "col1",
            "col2",
            "statistic",
            "p_value",
            "significant",
            "mean_diff",
            "n",
        }

    def test_n_count(self, df: pd.DataFrame) -> None:
        result = ttest_two_sample(df, "satisfaction_score", "performance_score")
        assert result["n"] == len(df)

    def test_same_column(self, df: pd.DataFrame) -> None:
        result = ttest_two_sample(df, "age", "age")
        assert result["statistic"] == 0.0
        assert result["p_value"] == 1.0
        assert result["significant"] is False


# ---------------------------------------------------------------------------
# ttest_independent
# ---------------------------------------------------------------------------


class TestIndependentTTest:
    def test_output_keys(self, df: pd.DataFrame) -> None:
        result = ttest_independent(
            df, column="income", group_col="gender", group1="Male", group2="Female"
        )
        assert set(result) == {
            "column",
            "group_col",
            "group1",
            "group2",
            "group1_n",
            "group2_n",
            "group1_mean",
            "group2_mean",
            "statistic",
            "p_value",
            "significant",
            "levene_statistic",
            "levene_p_value",
            "equal_variance",
        }

    def test_group_counts(self, df: pd.DataFrame) -> None:
        result = ttest_independent(
            df, column="income", group_col="gender", group1="Male", group2="Female"
        )
        assert result["group1_n"] > 0
        assert result["group2_n"] > 0

    def test_equal_variance_bool(self, df: pd.DataFrame) -> None:
        result = ttest_independent(
            df, column="income", group_col="gender", group1="Male", group2="Female"
        )
        assert isinstance(result["equal_variance"], bool)

    def test_unknown_group(self, df: pd.DataFrame) -> None:
        with pytest.raises(ValueError):
            ttest_independent(
                df,
                column="income",
                group_col="gender",
                group1="Male",
                group2="NonExistent",
            )


# ---------------------------------------------------------------------------
# chi_square_test
# ---------------------------------------------------------------------------


class TestChiSquare:
    def test_output_keys(self, df: pd.DataFrame) -> None:
        result = chi_square_test(df, "gender", "department")
        assert set(result) == {
            "col1",
            "col2",
            "statistic",
            "p_value",
            "significant",
            "dof",
            "expected_min",
            "expected_max",
        }

    def test_dof_non_negative(self, df: pd.DataFrame) -> None:
        result = chi_square_test(df, "gender", "department")
        assert result["dof"] >= 0

    def test_statistic_non_negative(self, df: pd.DataFrame) -> None:
        result = chi_square_test(df, "gender", "department")
        assert result["statistic"] >= 0

    def test_missing_column(self, df: pd.DataFrame) -> None:
        with pytest.raises(ValueError, match="must exist"):
            chi_square_test(df, "gender", "nonexistent")
