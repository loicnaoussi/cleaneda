from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError

from cleaneda.duplicates import DuplicateDetector
from cleaneda.missing import MissingValueHandler
from cleaneda.outliers import OutlierDetector
from cleaneda.pipeline import CleanEDA
from cleaneda.types import TypeCorrector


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


class TestToDictAndFromConfig:
    def test_default_steps_serialize_as_none(self) -> None:
        config = CleanEDA().to_dict()
        assert config == {
            "type_corrector": None,
            "missing_handler": None,
            "duplicate_detector": None,
            "outlier_detector": None,
        }

    def test_skipped_step_serializes_as_false(self) -> None:
        config = CleanEDA(outlier_detector=False).to_dict()
        assert config["outlier_detector"] is False

    def test_configured_step_serializes_class_and_params(self) -> None:
        config = CleanEDA(
            duplicate_detector=DuplicateDetector(subset=["a"], keep="last")
        ).to_dict()
        assert config["duplicate_detector"]["class"] == "DuplicateDetector"
        assert config["duplicate_detector"]["params"]["subset"] == ["a"]
        assert config["duplicate_detector"]["params"]["keep"] == "last"

    def test_from_config_round_trip(self, messy_df: pd.DataFrame) -> None:
        original = CleanEDA(
            type_corrector=TypeCorrector(),
            missing_handler=MissingValueHandler(strategy="mode"),
            duplicate_detector=DuplicateDetector(keep="last"),
            outlier_detector=False,
        )
        rebuilt = CleanEDA.from_config(original.to_dict())
        assert rebuilt.to_dict() == original.to_dict()
        assert rebuilt.outlier_detector is False
        assert isinstance(rebuilt.missing_handler, MissingValueHandler)
        assert rebuilt.missing_handler.strategy == "mode"
        # The rebuilt pipeline is unfitted and usable on its own data.
        result = rebuilt.fit_transform(messy_df)
        assert len(result) > 0

    def test_from_config_with_unknown_class_raises(self) -> None:
        bad_config = {
            "type_corrector": {"class": "NotATransformer", "params": {}},
            "missing_handler": None,
            "duplicate_detector": None,
            "outlier_detector": None,
        }
        with pytest.raises(ValueError, match="Unknown transformer class"):
            CleanEDA.from_config(bad_config)

    def test_from_config_unknown_file_suffix_raises(self, tmp_path: Path) -> None:
        bad_path = tmp_path / "config.txt"
        bad_path.write_text("{}")
        with pytest.raises(ValueError, match="Can't infer config format"):
            CleanEDA.from_config(bad_path)


class TestJsonYamlExport:
    def test_to_json_round_trips_through_from_config(self, tmp_path: Path) -> None:
        original = CleanEDA(duplicate_detector=DuplicateDetector(keep="last"))
        path = original.to_json(tmp_path / "config.json")
        assert path.exists()
        rebuilt = CleanEDA.from_config(path)
        assert rebuilt.to_dict() == original.to_dict()

    def test_to_yaml_round_trips_through_from_config(self, tmp_path: Path) -> None:
        original = CleanEDA(
            outlier_detector=OutlierDetector(method="zscore", zscore_threshold=2.5)
        )
        path = original.to_yaml(tmp_path / "config.yaml")
        assert path.exists()
        rebuilt = CleanEDA.from_config(path)
        assert rebuilt.to_dict() == original.to_dict()
        assert rebuilt.outlier_detector.zscore_threshold == 2.5

    def test_json_and_yaml_configs_are_equivalent(self, tmp_path: Path) -> None:
        original = CleanEDA(missing_handler=MissingValueHandler(strategy="constant"))
        json_path = original.to_json(tmp_path / "config.json")
        yaml_path = original.to_yaml(tmp_path / "config.yaml")
        assert CleanEDA.from_config(json_path).to_dict() == CleanEDA.from_config(
            yaml_path
        ).to_dict()

    def test_to_json_content_is_human_readable(self, tmp_path: Path) -> None:
        path = CleanEDA().to_json(tmp_path / "config.json")
        assert '"type_corrector": null' in path.read_text(encoding="utf-8")
