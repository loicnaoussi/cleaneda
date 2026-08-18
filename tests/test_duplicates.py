from __future__ import annotations

import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError

from cleaneda.duplicates.detector import DuplicateDetector


class TestExactDuplicates:
    def test_keep_first_drops_later_occurrences(self) -> None:
        df = pd.DataFrame({"a": [1, 1, 2, 2, 3], "b": ["x", "x", "y", "y", "z"]})
        result = DuplicateDetector(keep="first").fit_transform(df)
        assert len(result) == 3
        assert list(result["a"]) == [1, 2, 3]

    def test_keep_last_drops_earlier_occurrences(self) -> None:
        df = pd.DataFrame({"a": [1, 1, 2], "id": [10, 11, 12]})
        result = DuplicateDetector(subset=["a"], keep="last").fit_transform(df)
        assert list(result["id"]) == [11, 12]

    def test_keep_false_drops_every_occurrence_in_group(self) -> None:
        df = pd.DataFrame({"a": [1, 1, 2], "id": [10, 11, 12]})
        result = DuplicateDetector(subset=["a"], keep=False).fit_transform(df)
        assert list(result["id"]) == [12]

    def test_no_duplicates_returns_all_rows(self) -> None:
        df = pd.DataFrame({"a": [1, 2, 3]})
        result = DuplicateDetector().fit_transform(df)
        assert len(result) == 3

    def test_subset_ignores_other_columns(self) -> None:
        df = pd.DataFrame(
            {"order_id": [1, 2, 3], "country": ["FR", "FR", "US"]}
        )
        result = DuplicateDetector(subset=["country"], keep="first").fit_transform(df)
        assert list(result["order_id"]) == [1, 3]

    def test_unknown_subset_column_raises(self) -> None:
        df = pd.DataFrame({"a": [1, 2]})
        with pytest.raises(KeyError):
            DuplicateDetector(subset=["nope"]).fit(df)

    def test_unknown_method_raises(self) -> None:
        df = pd.DataFrame({"a": [1, 2]})
        with pytest.raises(ValueError, match="Unknown method"):
            DuplicateDetector(method="bogus").fit(df)  # type: ignore[arg-type]

    def test_log_has_one_entry_per_dropped_row(self) -> None:
        df = pd.DataFrame({"a": [1, 1, 1, 2]})
        detector = DuplicateDetector(keep="first").fit(df)
        assert len(detector.log_) == 2
        assert all(r.step == "duplicates" for r in detector.log_)


class TestFittedStateIsReevaluated:
    def test_transform_redetects_on_new_data(self) -> None:
        train = pd.DataFrame({"a": [1, 2, 3]})
        detector = DuplicateDetector(keep="first").fit(train)

        new_data = pd.DataFrame({"a": [5, 5, 6]})
        result = detector.transform(new_data)
        # No duplicates in `train`, but duplicates in `new_data` are still dropped,
        # since detection is redone against whatever `X` transform() receives.
        assert list(result["a"]) == [5, 6]

    def test_transform_before_fit_raises(self) -> None:
        df = pd.DataFrame({"a": [1, 1]})
        with pytest.raises(NotFittedError):
            DuplicateDetector().transform(df)
