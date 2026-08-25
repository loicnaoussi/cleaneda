from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cleaneda.report.report import EDAReport


@pytest.fixture
def profiled_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "age": [20, 30, 40, np.nan],
            "score": [1.0, 2.0, 3.0, 4.0],
            "city": ["Paris", "Paris", "Lyon", "Lyon"],
        }
    )


class TestColumnSummary:
    def test_summary_has_one_row_per_column(self, profiled_df: pd.DataFrame) -> None:
        report = EDAReport().analyze(profiled_df)
        summary = report.summary()
        assert list(summary["name"]) == ["age", "score", "city"]

    def test_missing_count_and_ratio(self, profiled_df: pd.DataFrame) -> None:
        report = EDAReport().analyze(profiled_df)
        age = report.columns_["age"]
        assert age.missing == 1
        assert age.missing_ratio == pytest.approx(0.25)

    def test_n_unique(self, profiled_df: pd.DataFrame) -> None:
        report = EDAReport().analyze(profiled_df)
        assert report.columns_["city"].n_unique == 2

    def test_summary_before_analyze_raises(self) -> None:
        with pytest.raises(RuntimeError):
            EDAReport().summary()

    def test_n_rows_and_n_columns(self, profiled_df: pd.DataFrame) -> None:
        report = EDAReport().analyze(profiled_df)
        assert report.n_rows_ == 4
        assert report.n_columns_ == 3


class TestDistributionStats:
    def test_numeric_column_gets_descriptive_stats(self, profiled_df: pd.DataFrame) -> None:
        report = EDAReport().analyze(profiled_df)
        stats = report.columns_["score"].stats
        assert stats["mean"] == pytest.approx(2.5)
        assert stats["min"] == pytest.approx(1.0)
        assert stats["max"] == pytest.approx(4.0)

    def test_categorical_column_gets_top_values(self, profiled_df: pd.DataFrame) -> None:
        report = EDAReport().analyze(profiled_df)
        stats = report.columns_["city"].stats
        assert stats["top_values"] == {"Paris": 2, "Lyon": 2}

    def test_all_missing_column_gets_empty_stats(self) -> None:
        df = pd.DataFrame({"empty": [np.nan, np.nan, np.nan]})
        report = EDAReport().analyze(df)
        assert report.columns_["empty"].stats == {}


class TestCorrelation:
    def test_correlation_matrix_over_numeric_columns(self) -> None:
        df = pd.DataFrame({"a": [1, 2, 3, 4], "b": [4, 3, 2, 1], "c": ["x", "y", "x", "y"]})
        report = EDAReport().analyze(df)
        assert list(report.correlation_.columns) == ["a", "b"]
        assert report.correlation_.loc["a", "b"] == pytest.approx(-1.0)

    def test_fewer_than_two_numeric_columns_gives_empty_matrix(self) -> None:
        df = pd.DataFrame({"a": [1, 2, 3], "city": ["x", "y", "z"]})
        report = EDAReport().analyze(df)
        assert report.correlation_.empty

    def test_correlation_method_is_configurable(self) -> None:
        df = pd.DataFrame({"a": [1, 2, 3, 4, 5], "b": [1, 4, 9, 16, 25]})
        pearson = EDAReport(correlation_method="pearson").analyze(df).correlation_
        spearman = EDAReport(correlation_method="spearman").analyze(df).correlation_
        assert pearson.loc["a", "b"] < spearman.loc["a", "b"]


class TestMissingness:
    def test_sorted_worst_first(self) -> None:
        df = pd.DataFrame(
            {
                "mostly_ok": [1, 2, np.nan, 4],
                "mostly_missing": [np.nan, np.nan, np.nan, 4],
            }
        )
        report = EDAReport().analyze(df)
        assert list(report.missingness_.index) == ["mostly_missing", "mostly_ok"]

    def test_no_missing_values(self) -> None:
        df = pd.DataFrame({"a": [1, 2, 3]})
        report = EDAReport().analyze(df)
        assert report.missingness_["missing"].sum() == 0
