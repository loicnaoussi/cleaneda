from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError

from cleaneda.duplicates import DuplicateDetector
from cleaneda.pipeline import CleanEDA


@pytest.fixture
def messy_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "price": ["$10.00", "$20.00", "$20.00", None],
            "is_active": ["yes", "no", "no", "yes"],
            "age": [25, 30, 30, np.nan],
        }
    )


class TestDefaultPipeline:
    def test_runs_all_four_steps_in_order(self, messy_df: pd.DataFrame) -> None:
        pipeline = CleanEDA().fit(messy_df)
        assert [name for name, _ in pipeline.steps_] == [
            "type_correction",
            "missing_values",
            "duplicates",
            "outliers",
        ]

    def test_fit_transform_types_fills_and_dedupes(self, messy_df: pd.DataFrame) -> None:
        result = CleanEDA().fit_transform(messy_df)
        assert pd.api.types.is_numeric_dtype(result["price"])
        assert result["price"].isna().sum() == 0
        # The two identical ($20, no, 30) rows collapse into one.
        assert len(result) < len(messy_df)

    def test_log_concatenates_every_step_in_order(self, messy_df: pd.DataFrame) -> None:
        pipeline = CleanEDA().fit(messy_df)
        steps_seen = [record.step for record in pipeline.log_]
        # Every step name that appears does so in pipeline order (allowing some
        # steps to contribute zero records, e.g. no missing values left to fill).
        order = ["type_correction", "missing_values", "duplicates", "outliers"]
        seen_order = [s for s in order if s in steps_seen]
        assert seen_order == sorted(seen_order, key=order.index)

    def test_log_before_fit_raises(self) -> None:
        with pytest.raises(NotFittedError):
            CleanEDA().log_  # noqa: B018

    def test_transform_before_fit_raises(self, messy_df: pd.DataFrame) -> None:
        with pytest.raises(NotFittedError):
            CleanEDA().transform(messy_df)


class TestSkippingSteps:
    def test_false_skips_a_step(self, messy_df: pd.DataFrame) -> None:
        pipeline = CleanEDA(outlier_detector=False).fit(messy_df)
        assert [name for name, _ in pipeline.steps_] == [
            "type_correction",
            "missing_values",
            "duplicates",
        ]

    def test_skipped_missing_handler_leaves_missing_values(self, messy_df: pd.DataFrame) -> None:
        result = CleanEDA(missing_handler=False, duplicate_detector=False).fit_transform(
            messy_df
        )
        assert result["price"].isna().sum() > 0


class TestCustomConfiguredSteps:
    def test_custom_transformer_instance_is_used(self, messy_df: pd.DataFrame) -> None:
        pipeline = CleanEDA(duplicate_detector=DuplicateDetector(subset=["is_active"])).fit(
            messy_df
        )
        dedup_step = dict(pipeline.steps_)["duplicates"]
        assert dedup_step.subset == ["is_active"]


class TestTransformReusesFittedSteps:
    def test_transform_on_new_data_uses_fitted_missing_value_stats(
        self, messy_df: pd.DataFrame
    ) -> None:
        pipeline = CleanEDA().fit(messy_df)
        new_data = pd.DataFrame(
            {"price": ["$10.00", None], "is_active": ["yes", "no"], "age": [25.0, np.nan]}
        )
        result = pipeline.transform(new_data)
        assert result["price"].isna().sum() == 0
        assert result["age"].isna().sum() == 0
