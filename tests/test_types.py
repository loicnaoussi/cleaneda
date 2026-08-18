from __future__ import annotations

import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError

from cleaneda.types.detector import TypeCorrector
from cleaneda.types.parsers import clean_numeric_token, to_boolean_series, to_numeric_series


class TestCleanNumericToken:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("1234", "1234"),
            ("1,234.56", "1234.56"),
            ("1.234,56", "1234.56"),
            ("1,234", "1234"),
            ("12,5", "12.5"),
            ("$1,234.00", "1234.00"),
            ("12%", "12"),
            ("(42)", "-42"),
            ("-42.5", "-42.5"),
            (" 1 234 ", "1234"),
            ("1.234.567", "1234567"),
        ],
    )
    def test_valid_tokens(self, raw: str, expected: str) -> None:
        result = clean_numeric_token(raw)
        assert result is not None
        assert float(result) == pytest.approx(float(expected))

    @pytest.mark.parametrize("raw", ["abc", "", "   ", "12-34-56", None])
    def test_invalid_tokens(self, raw: object) -> None:
        assert clean_numeric_token(raw) is None


class TestToNumericSeries:
    def test_high_confidence(self) -> None:
        series = pd.Series(["$1,200.50", "$980.00", "$1,050.25", "$2,300.00"])
        parsed, ratio = to_numeric_series(series)
        assert ratio == 1.0
        assert parsed.tolist() == [1200.50, 980.00, 1050.25, 2300.00]

    def test_mixed_confidence(self) -> None:
        series = pd.Series(["10", "20", "not_a_number"])
        parsed, ratio = to_numeric_series(series)
        assert ratio == pytest.approx(2 / 3)
        assert parsed.isna().sum() == 1


class TestToBooleanSeries:
    def test_all_known_tokens(self) -> None:
        series = pd.Series(["yes", "no", "oui", "non", "TRUE", "False"])
        parsed, ratio = to_boolean_series(series)
        assert ratio == 1.0
        assert parsed.tolist() == [True, False, True, False, True, False]

    def test_unknown_token_lowers_confidence(self) -> None:
        series = pd.Series(["yes", "no", "maybe"])
        _, ratio = to_boolean_series(series)
        assert ratio == pytest.approx(2 / 3)


class TestTypeCorrector:
    def test_auto_detection(self, messy_sales_df: pd.DataFrame) -> None:
        corrector = TypeCorrector()
        result = corrector.fit_transform(messy_sales_df)

        assert pd.api.types.is_float_dtype(result["price_text"])
        assert result["price_text"].iloc[0] == pytest.approx(1200.50)
        assert result["price_text"].isna().sum() == 1  # the original NaN stays NaN

        assert str(result["is_active"].dtype) == "boolean"
        assert result["is_active"].tolist() == [True, False, True, True, False, True]

        assert pd.api.types.is_datetime64_any_dtype(result["signup_date"])

        assert str(result["country"].dtype) == "category"

        assert pd.api.types.is_integer_dtype(result["order_id"])

    def test_type_map_and_log_populated(self, messy_sales_df: pd.DataFrame) -> None:
        corrector = TypeCorrector().fit(messy_sales_df)
        assert set(corrector.type_map_) == set(messy_sales_df.columns)
        assert len(corrector.log_) > 0
        assert corrector.type_map_["is_active"]["target"] == "boolean"

    def test_manual_override(self) -> None:
        df = pd.DataFrame({"flag": ["y", "n", "unclear", "unclear", "unclear"]})
        # Below the default 0.9 boolean confidence threshold, so auto-detection
        # would leave it as a (categorized) string; force it instead.
        corrector = TypeCorrector(columns={"flag": "boolean"})
        result = corrector.fit_transform(df)
        assert str(result["flag"].dtype) == "boolean"
        assert result["flag"].isna().sum() == 3

    def test_unknown_override_target_raises(self) -> None:
        df = pd.DataFrame({"a": ["1", "2"]})
        with pytest.raises(ValueError, match="Unknown target type"):
            TypeCorrector(columns={"a": "not_a_type"}).fit(df)  # type: ignore[dict-item]

    def test_transform_before_fit_raises(self) -> None:
        df = pd.DataFrame({"a": ["1", "2"]})
        with pytest.raises(NotFittedError):
            TypeCorrector().transform(df)

    def test_transform_is_reusable_on_new_data(self, messy_sales_df: pd.DataFrame) -> None:
        corrector = TypeCorrector().fit(messy_sales_df)

        new_df = pd.DataFrame(
            {
                "order_id": [7, 8],
                "price_text": ["$500.00", "garbage"],
                "is_active": ["no", "yes"],
                "signup_date": ["2023-07-01", "2023-08-15"],
                "country": ["FR", "ES"],  # "ES" unseen at fit time
                "age": [22, 31],
            }
        )
        result = corrector.transform(new_df)
        assert pd.api.types.is_float_dtype(result["price_text"])
        assert result["price_text"].iloc[0] == pytest.approx(500.00)
        assert pd.isna(result["price_text"].iloc[1])  # "garbage" -> NaN, not an error
        assert str(result["is_active"].dtype) == "boolean"

    def test_non_object_columns_are_left_alone(self) -> None:
        df = pd.DataFrame({"n": [1, 2, 3]})
        result = TypeCorrector().fit_transform(df)
        assert result["n"].dtype == df["n"].dtype

    def test_low_cardinality_categorization_can_be_disabled(self) -> None:
        df = pd.DataFrame({"country": ["FR", "US", "FR", "DE"]})
        result = TypeCorrector(categorize_low_cardinality=False).fit_transform(df)
        assert str(result["country"].dtype) != "category"
