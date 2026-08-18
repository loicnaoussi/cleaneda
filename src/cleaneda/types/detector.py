"""TypeCorrector: detect and fix columns whose dtype doesn't match their content."""

from __future__ import annotations

from typing import Any, Literal

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from cleaneda._records import TransformationRecord
from cleaneda.types.parsers import to_boolean_series, to_datetime_series, to_numeric_series
from cleaneda.utils.validation import check_is_dataframe

TargetType = Literal["integer", "float", "numeric", "boolean", "datetime", "category", "string"]

_VALID_TARGETS: set[str] = {
    "integer",
    "float",
    "numeric",
    "boolean",
    "datetime",
    "category",
    "string",
}


class TypeCorrector(BaseEstimator, TransformerMixin):
    """Detect columns whose values are stored as the wrong dtype and fix them.

    Typical cases handled: numbers stored as text (``"1,234.50"``, ``"12%"``,
    ``"(42)"``), booleans stored as text (``"yes"``/``"no"``, ``"oui"``/``"non"``),
    and dates stored as text in inconsistent formats.

    Detection runs per column on ``fit``, in this order: boolean, numeric,
    datetime, then (optionally) low-cardinality leftover strings become
    pandas ``category``. Only object/string columns are considered for
    auto-detection; already-typed columns (int64, float64, datetime64, ...)
    are left untouched. Use ``columns`` to force a specific target type for
    a given column, bypassing detection and confidence checks entirely.

    A column is only converted automatically if the fraction of non-null
    values that parse successfully under a given rule meets that rule's
    confidence threshold; values that fail to parse become null after
    conversion (tracked via ``log_``).

    Parameters
    ----------
    columns:
        Manual overrides, e.g. ``{"signup_date": "datetime", "price": "float"}``.
    date_formats:
        Explicit ``strftime`` formats to try (in order) before falling back
        to pandas' mixed-format datetime inference.
    dayfirst:
        Passed to the datetime fallback parser (European vs. US date order).
    numeric_confidence, boolean_confidence, datetime_confidence:
        Minimum fraction of non-null values that must parse successfully
        for the column to be auto-converted to that type.
    categorize_low_cardinality:
        If True, string columns that aren't converted to another type and
        have low cardinality are cast to ``category`` dtype (memory win,
        and needed by report/EDA distribution plots downstream).
    category_max_ratio, category_max_unique:
        Thresholds for "low cardinality": ``nunique / n_rows <= category_max_ratio``
        AND ``nunique <= category_max_unique``.
    verbose:
        Print a one-line summary per column decision during ``fit``.

    Attributes
    ----------
    type_map_ : dict[str, dict[str, Any]]
        Per-column decision: resolved target dtype, confidence, whether forced.
    log_ : list[TransformationRecord]
        Flat log of every action taken, feeding ``CleanEDA.log_``.

    Notes
    -----
    ``category`` conversion does not pin down the set of categories seen at
    fit time — calling ``transform`` on new data re-derives categories from
    that data. For strict train/test category consistency, fix categories
    downstream with ``pandas.Categorical`` after transforming.
    """

    def __init__(
        self,
        columns: dict[str, TargetType] | None = None,
        date_formats: list[str] | None = None,
        dayfirst: bool = False,
        numeric_confidence: float = 0.9,
        boolean_confidence: float = 0.9,
        datetime_confidence: float = 0.9,
        categorize_low_cardinality: bool = True,
        category_max_ratio: float = 0.5,
        category_max_unique: int = 50,
        verbose: bool = False,
    ) -> None:
        self.columns = columns
        self.date_formats = date_formats
        self.dayfirst = dayfirst
        self.numeric_confidence = numeric_confidence
        self.boolean_confidence = boolean_confidence
        self.datetime_confidence = datetime_confidence
        self.categorize_low_cardinality = categorize_low_cardinality
        self.category_max_ratio = category_max_ratio
        self.category_max_unique = category_max_unique
        self.verbose = verbose

    def fit(self, X: pd.DataFrame, y: Any = None) -> TypeCorrector:
        X = check_is_dataframe(X)
        overrides = self.columns or {}
        for override_target in overrides.values():
            if override_target not in _VALID_TARGETS:
                raise ValueError(
                    f"Unknown target type {override_target!r} in `columns`; "
                    f"expected one of {sorted(_VALID_TARGETS)}"
                )

        type_map: dict[str, dict[str, Any]] = {}
        log: list[TransformationRecord] = []
        n_rows = len(X)

        for col in X.columns:
            series = X[col]

            if col in overrides:
                forced_target = self._resolve_forced(series, overrides[col])
                confidence = self._confidence_for(series, forced_target)
                type_map[col] = {"target": forced_target, "confidence": confidence, "forced": True}
                log.append(
                    TransformationRecord(
                        step="type_correction",
                        column=col,
                        action=f"forced_to_{forced_target}",
                        details={"confidence": confidence},
                    )
                )
                self._maybe_print(col, f"forced -> {forced_target} (confidence={confidence:.2f})")
                continue

            if not (
                pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)
            ):
                type_map[col] = {"target": "kept", "confidence": 1.0, "forced": False}
                continue

            target, confidence = self._detect(series)

            if target is None:
                target = self._maybe_categorize(series, n_rows, col, log)
                type_map[col] = {"target": target, "confidence": 1.0, "forced": False}
                continue

            type_map[col] = {"target": target, "confidence": confidence, "forced": False}
            log.append(
                TransformationRecord(
                    step="type_correction",
                    column=col,
                    action=f"converted_to_{target}",
                    details={"confidence": confidence},
                )
            )
            self._maybe_print(col, f"converted -> {target} (confidence={confidence:.2f})")

        self.type_map_ = type_map
        self.log_ = log
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "type_map_")
        X = check_is_dataframe(X)
        out = X.copy()
        for col, decision in self.type_map_.items():
            if col not in out.columns or decision["target"] == "kept":
                continue
            out[col] = self._convert(out[col], decision["target"])
        return out

    def _detect(self, series: pd.Series) -> tuple[str | None, float]:
        _, bool_ratio = to_boolean_series(series)
        if bool_ratio >= self.boolean_confidence:
            return "boolean", bool_ratio

        num_parsed, num_ratio = to_numeric_series(series)
        if num_ratio >= self.numeric_confidence:
            return self._int_or_float(num_parsed), num_ratio

        _, dt_ratio = to_datetime_series(series, self.date_formats, self.dayfirst)
        if dt_ratio >= self.datetime_confidence:
            return "datetime", dt_ratio

        return None, 0.0

    def _maybe_categorize(
        self,
        series: pd.Series,
        n_rows: int,
        col: str,
        log: list[TransformationRecord],
    ) -> str:
        if self.categorize_low_cardinality and n_rows > 0:
            nunique = series.nunique(dropna=True)
            if nunique / n_rows <= self.category_max_ratio and nunique <= self.category_max_unique:
                log.append(
                    TransformationRecord(
                        step="type_correction",
                        column=col,
                        action="categorized",
                        details={"n_unique": int(nunique)},
                    )
                )
                self._maybe_print(col, f"kept as string -> categorized ({nunique} categories)")
                return "category"
        return "kept"

    def _resolve_forced(self, series: pd.Series, target: str) -> str:
        if target == "numeric":
            parsed, _ = to_numeric_series(series)
            return self._int_or_float(parsed)
        return target

    def _confidence_for(self, series: pd.Series, target: str) -> float:
        if target == "boolean":
            _, ratio = to_boolean_series(series)
            return ratio
        if target in ("integer", "float"):
            _, ratio = to_numeric_series(series)
            return ratio
        if target == "datetime":
            _, ratio = to_datetime_series(series, self.date_formats, self.dayfirst)
            return ratio
        return 1.0

    @staticmethod
    def _int_or_float(parsed: pd.Series) -> str:
        non_null = parsed.dropna()
        if non_null.empty:
            return "float"
        is_integer = bool((non_null == non_null.round()).all())
        return "integer" if is_integer else "float"

    def _convert(self, series: pd.Series, target: str) -> pd.Series:
        if target == "boolean":
            converted, _ = to_boolean_series(series)
            return converted
        if target == "integer":
            converted, _ = to_numeric_series(series)
            return converted.astype("Int64")
        if target == "float":
            converted, _ = to_numeric_series(series)
            return converted
        if target == "datetime":
            converted, _ = to_datetime_series(series, self.date_formats, self.dayfirst)
            return converted
        if target == "category":
            return series.astype("category")
        if target == "string":
            return series.astype("string")
        raise ValueError(f"Unknown target type: {target!r}")

    def _maybe_print(self, col: str, message: str) -> None:
        if self.verbose:
            print(f"[TypeCorrector] {col}: {message}")
