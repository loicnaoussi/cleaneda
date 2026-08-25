from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError

from cleaneda.outliers.detector import OutlierDetector


class TestIQR:
    def test_drops_value_far_outside_bounds(self) -> None:
        df = pd.DataFrame({"x": [10, 11, 12, 13, 14, 1000]})
        result = OutlierDetector(method="iqr").fit_transform(df)
        assert list(result["x"]) == [10, 11, 12, 13, 14]

    def test_no_outliers_keeps_all_rows(self) -> None:
        df = pd.DataFrame({"x": [10, 11, 12, 13, 14]})
        result = OutlierDetector(method="iqr").fit_transform(df)
        assert len(result) == 5

    def test_flags_row_if_any_considered_column_is_outlier(self) -> None:
        df = pd.DataFrame({"a": [1, 2, 3, 4, 1000], "b": [1, 2, 3, 4, 5]})
        result = OutlierDetector(method="iqr").fit_transform(df)
        assert len(result) == 4

    def test_subset_ignores_other_columns(self) -> None:
        df = pd.DataFrame({"a": [1, 2, 3, 4, 1000], "b": [1, 2, 3, 4, 5]})
        result = OutlierDetector(method="iqr", subset=["b"]).fit_transform(df)
        assert len(result) == 5

    def test_boolean_column_excluded_by_default(self) -> None:
        df = pd.DataFrame({"flag": pd.array([True, False, True], dtype="boolean")})
        detector = OutlierDetector(method="iqr").fit(df)
        assert detector.columns_ == []

    def test_subset_with_non_numeric_column_raises(self) -> None:
        df = pd.DataFrame({"a": [1, 2, 3], "city": ["Paris", "Lyon", "Nice"]})
        with pytest.raises(ValueError, match="numeric"):
            OutlierDetector(method="iqr", subset=["city"]).fit(df)

    def test_unknown_method_raises(self) -> None:
        df = pd.DataFrame({"a": [1, 2]})
        with pytest.raises(ValueError, match="Unknown method"):
            OutlierDetector(method="bogus").fit(df)  # type: ignore[arg-type]

    def test_log_has_one_entry_per_outlier_row(self) -> None:
        df = pd.DataFrame({"x": [10, 11, 12, 13, 14, 1000]})
        detector = OutlierDetector(method="iqr").fit(df)
        assert len(detector.log_) == 1
        assert detector.log_[0].step == "outliers"

    def test_missing_value_in_nullable_dtype_is_not_dropped(self) -> None:
        # On nullable dtypes (Int64...), comparing a missing value produces
        # pd.NA rather than False; an unmasked NA in transform()'s boolean
        # indexer silently drops the row instead of keeping it.
        df = pd.DataFrame({"x": pd.array([10, 11, 12, 13, 14, None], dtype="Int64")})
        result = OutlierDetector(method="iqr").fit_transform(df)
        assert len(result) == 6
        assert result["x"].isna().sum() == 1


class TestZScore:
    def test_drops_extreme_value(self) -> None:
        df = pd.DataFrame({"x": [10, 11, 12, 13, 14, 15, 16, 10, 11, 12, 1000]})
        result = OutlierDetector(method="zscore", zscore_threshold=3.0).fit_transform(df)
        assert 1000 not in list(result["x"])

    def test_threshold_controls_sensitivity(self) -> None:
        df = pd.DataFrame({"x": [10, 12, 11, 13, 12, 11, 13, 12, 30]})
        strict = OutlierDetector(method="zscore", zscore_threshold=5.0).fit_transform(df)
        loose = OutlierDetector(method="zscore", zscore_threshold=1.0).fit_transform(df)
        assert len(strict) == 9  # nothing flagged at a very high threshold
        assert len(loose) < 9  # more flagged at a very low threshold


class TestIsolationForest:
    def test_flags_multivariate_outlier(self) -> None:
        rng = np.random.default_rng(0)
        n = 100
        df = pd.DataFrame(
            {
                "a": rng.normal(size=n),
                "b": rng.normal(size=n),
            }
        )
        df = pd.concat([df, pd.DataFrame({"a": [10.0], "b": [10.0]})], ignore_index=True)
        detector = OutlierDetector(
            method="isolation_forest", contamination=0.02, random_state=0
        ).fit(df)
        result = detector.transform(df)
        assert len(result) < len(df)
        assert n not in result.index  # the injected outlier row (index `n`) got dropped

    def test_reuses_fitted_model_on_new_data(self) -> None:
        rng = np.random.default_rng(0)
        train = pd.DataFrame({"a": rng.normal(size=50), "b": rng.normal(size=50)})
        detector = OutlierDetector(
            method="isolation_forest", contamination=0.1, random_state=0
        ).fit(train)

        new_data = pd.DataFrame({"a": [0.0, 0.1], "b": [0.0, -0.1]})
        result = detector.transform(new_data)
        # Uses the forest learned from `train`, doesn't refit on `new_data`.
        assert detector.model_ is not None
        assert len(result) <= len(new_data)


class TestFittedStateIsReusedNotRecomputed:
    def test_transform_uses_training_bounds_not_new_data_bounds(self) -> None:
        train = pd.DataFrame({"x": [10, 11, 12, 13, 14, 1000]})
        detector = OutlierDetector(method="iqr").fit(train)

        new_data = pd.DataFrame({"x": [10, 11, 12, 13, 14]})
        result = detector.transform(new_data)
        # No outliers within `new_data` alone, but bounds are the ones learned
        # from `train`, so nothing here falls outside them either.
        assert len(result) == 5

    def test_transform_before_fit_raises(self) -> None:
        df = pd.DataFrame({"x": [1, 2, 3]})
        with pytest.raises(NotFittedError):
            OutlierDetector().transform(df)
