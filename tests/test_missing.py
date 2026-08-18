from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError

from cleaneda.missing.imputer import MissingValueHandler


class TestAutoStrategy:
    def test_numeric_gets_median_categorical_gets_mode(self) -> None:
        df = pd.DataFrame(
            {
                "age": [20, 30, 40, np.nan],
                "city": ["Paris", "Paris", "Lyon", np.nan],
            }
        )
        result = MissingValueHandler().fit_transform(df)
        assert result["age"].iloc[3] == pytest.approx(30.0)  # median of [20,30,40]
        assert result["city"].iloc[3] == "Paris"
        assert result.isna().sum().sum() == 0

    def test_boolean_column_gets_mode_not_median(self) -> None:
        # Booleans are numeric as far as pandas is concerned, but a mean/median
        # fill value can't be written back into a boolean column.
        df = pd.DataFrame({"flag": pd.array([True, False, None, True], dtype="boolean")})
        handler = MissingValueHandler().fit(df)
        assert handler.column_plan_["flag"]["strategy"] == "mode"
        result = handler.transform(df)
        assert result["flag"].isna().sum() == 0
        assert bool(result["flag"].iloc[2])  # mode of [True, False, True] is True

    def test_high_missing_ratio_drops_column(self) -> None:
        df = pd.DataFrame(
            {
                "mostly_missing": [1, np.nan, np.nan, np.nan],
                "ok_col": [1, 2, 3, 4],
            }
        )
        handler = MissingValueHandler(auto_drop_column_threshold=0.5).fit(df)
        assert handler.column_plan_["mostly_missing"]["strategy"] == "drop_column"
        result = handler.transform(df)
        assert "mostly_missing" not in result.columns
        assert "ok_col" in result.columns


class TestExplicitStrategies:
    def test_mean_median_constant(self) -> None:
        df = pd.DataFrame({"a": [1.0, 2.0, np.nan], "b": [1.0, 2.0, np.nan]})
        handler = MissingValueHandler(
            column_strategies={"a": "mean", "b": "constant"},
            column_constants={"b": -1},
        ).fit(df)
        result = handler.transform(df)
        assert result["a"].iloc[2] == pytest.approx(1.5)
        assert result["b"].iloc[2] == -1

    def test_knn_imputation(self) -> None:
        df = pd.DataFrame(
            {
                "x": [1.0, 2.0, 3.0, 4.0, np.nan],
                "y": [1.1, 2.1, 3.1, 4.1, 4.9],
            }
        )
        handler = MissingValueHandler(
            column_strategies={"x": "knn", "y": "knn"}, knn_neighbors=2
        ).fit(df)
        result = handler.transform(df)
        assert result["x"].isna().sum() == 0
        assert result["x"].iloc[4] == pytest.approx(4.0, abs=0.5)

    def test_drop_rows(self) -> None:
        df = pd.DataFrame({"id": [1, 2, 3], "critical": [1.0, np.nan, 3.0]})
        result = MissingValueHandler(column_strategies={"critical": "drop_rows"}).fit_transform(df)
        assert len(result) == 2
        assert result["critical"].isna().sum() == 0

    def test_drop_column_explicit(self) -> None:
        df = pd.DataFrame({"id": [1, 2, 3], "junk": [np.nan, np.nan, np.nan]})
        result = MissingValueHandler(
            column_strategies={"junk": "drop_column"}
        ).fit_transform(df)
        assert "junk" not in result.columns

    def test_unknown_strategy_raises(self) -> None:
        df = pd.DataFrame({"a": [1, 2]})
        with pytest.raises(ValueError, match="Unknown strategy"):
            MissingValueHandler(strategy="bogus").fit(df)  # type: ignore[arg-type]

    def test_mean_on_non_numeric_raises(self) -> None:
        df = pd.DataFrame({"a": ["x", "y", None]})
        with pytest.raises(ValueError, match="not numeric"):
            MissingValueHandler(column_strategies={"a": "mean"}).fit(df)


class TestFittedStateIsReusable:
    def test_fill_values_from_fit_are_reused_on_new_data(self) -> None:
        train = pd.DataFrame({"age": [10.0, 20.0, 30.0]})
        handler = MissingValueHandler(strategy="median").fit(train)
        assert handler.column_plan_["age"]["fill_value"] == pytest.approx(20.0)

        new_data = pd.DataFrame({"age": [np.nan, 5.0]})
        result = handler.transform(new_data)
        # Uses the fill value learned from `train` (20.0), not a median of `new_data`.
        assert result["age"].iloc[0] == pytest.approx(20.0)

    def test_transform_before_fit_raises(self) -> None:
        df = pd.DataFrame({"a": [1, np.nan]})
        with pytest.raises(NotFittedError):
            MissingValueHandler().transform(df)
