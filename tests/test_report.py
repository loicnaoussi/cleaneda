from __future__ import annotations

from pathlib import Path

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


class TestCompare:
    def test_row_count_change(self) -> None:
        before = pd.DataFrame({"a": [1, 2, 3, 4]})
        after = pd.DataFrame({"a": [1, 2, 3]})
        report = EDAReport().compare(before, after)
        assert report.diff_["n_rows_before"] == 4
        assert report.diff_["n_rows_after"] == 3
        assert report.diff_["rows_removed"] == 1

    def test_columns_added_and_removed(self) -> None:
        before = pd.DataFrame({"a": [1, 2], "old_col": [1, 2]})
        after = pd.DataFrame({"a": [1, 2], "new_col": [1, 2]})
        report = EDAReport().compare(before, after)
        assert report.diff_["columns_removed"] == ["old_col"]
        assert report.diff_["columns_added"] == ["new_col"]

    def test_per_column_missingness_and_dtype_change(self) -> None:
        before = pd.DataFrame({"a": ["1", "2", None]})
        after = pd.DataFrame({"a": [1, 2, 3]})
        report = EDAReport().compare(before, after)
        col_diff = report.diff_["columns"]["a"]
        assert col_diff["missing_ratio_before"] == pytest.approx(1 / 3)
        assert col_diff["missing_ratio_after"] == pytest.approx(0.0)
        assert col_diff["dtype_before"] != col_diff["dtype_after"]

    def test_before_and_after_are_full_reports(self) -> None:
        before = pd.DataFrame({"a": [1, 2, 3]})
        after = pd.DataFrame({"a": [1, 2]})
        report = EDAReport().compare(before, after)
        assert isinstance(report.before_, EDAReport)
        assert isinstance(report.after_, EDAReport)
        assert report.before_.n_rows_ == 3
        assert report.after_.n_rows_ == 2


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


class TestToHtml:
    def test_writes_a_file_with_expected_sections(
        self, profiled_df: pd.DataFrame, tmp_path: Path
    ) -> None:
        report = EDAReport().analyze(profiled_df)
        out_path = report.to_html(tmp_path / "report.html")
        html = out_path.read_text(encoding="utf-8")
        assert "Column summary" in html
        assert "Missingness" in html
        assert "Distributions" in html
        assert "score" in html  # a distribution chart title mentions the column

    def test_correlation_section_omitted_with_one_numeric_column(
        self, tmp_path: Path
    ) -> None:
        df = pd.DataFrame({"a": [1, 2, 3], "city": ["x", "y", "z"]})
        report = EDAReport().analyze(df)
        out_path = report.to_html(tmp_path / "report.html")
        html = out_path.read_text(encoding="utf-8")
        assert "Correlations" not in html

    def test_compare_report_renders_before_after_table(self, tmp_path: Path) -> None:
        before = pd.DataFrame({"a": [1, 2, None, 4]})
        after = pd.DataFrame({"a": [1, 2, 4]})
        report = EDAReport().compare(before, after)
        out_path = report.to_html(tmp_path / "report.html")
        html = out_path.read_text(encoding="utf-8")
        assert "Column changes" in html
        assert "Column summary" not in html

    def test_to_html_before_analyze_raises(self, tmp_path: Path) -> None:
        with pytest.raises(RuntimeError):
            EDAReport().to_html(tmp_path / "report.html")
