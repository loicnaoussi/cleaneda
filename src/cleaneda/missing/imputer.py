"""MissingValueHandler: per-column configurable missing value imputation."""

from __future__ import annotations

from typing import Any, Literal

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import KNNImputer
from sklearn.utils.validation import check_is_fitted

from cleaneda._records import TransformationRecord
from cleaneda.utils.validation import check_is_dataframe

Strategy = Literal[
    "auto", "mean", "median", "mode", "constant", "knn", "drop_rows", "drop_column"
]

_VALID_STRATEGIES: set[str] = {
    "auto",
    "mean",
    "median",
    "mode",
    "constant",
    "knn",
    "drop_rows",
    "drop_column",
}
_NUMERIC_ONLY_STRATEGIES = {"mean", "median", "knn"}


def _is_fillable_numeric(series: pd.Series) -> bool:
    """True for dtypes where mean/median/KNN make sense.

    Boolean columns are numeric as far as pandas is concerned
    (`is_numeric_dtype` is True), but filling them with a mean/median
    produces a float that can't be written back into a boolean column
    (`Series.fillna` raises on nullable ``"boolean"`` dtype). They're
    treated as categorical here and routed to ``mode`` instead.
    """
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)


class MissingValueHandler(BaseEstimator, TransformerMixin):
    """Fill or drop missing values with a strategy chosen per column.

    Every column gets a strategy, resolved as ``column_strategies.get(col,
    strategy)``. ``"auto"`` picks, per column: ``drop_column`` if the
    fraction of missing values exceeds ``auto_drop_column_threshold``,
    otherwise ``median`` for numeric columns and ``mode`` for everything
    else.

    Fill values (mean/median/mode/constant) are computed once on ``fit``
    and reapplied as-is on ``transform`` — the same pattern as
    scikit-learn's imputers — so a fitted handler can be exported via
    ``CleanEDA``'s config and replayed on a new, similar dataset without
    recomputing statistics from it.

    ``"knn"`` columns are imputed together with :class:`sklearn.impute.KNNImputer`,
    using all ``"knn"``-strategy numeric columns as the shared feature space.

    ``"drop_rows"`` and ``"drop_column"`` are evaluated at transform time
    against whatever data is passed in (row-dropping is inherently
    data-dependent, unlike a fitted statistic).

    Parameters
    ----------
    strategy:
        Default strategy applied to columns not listed in ``column_strategies``.
    column_strategies:
        Per-column strategy overrides, e.g. ``{"age": "median", "city": "mode",
        "income": "knn"}``.
    constant_value:
        Default fill value for the ``"constant"`` strategy.
    column_constants:
        Per-column overrides for the constant fill value.
    knn_neighbors:
        ``n_neighbors`` passed to :class:`sklearn.impute.KNNImputer`.
    auto_drop_column_threshold:
        Missing-fraction cutoff above which ``"auto"`` resolves to ``"drop_column"``.

    Attributes
    ----------
    column_plan_ : dict[str, dict[str, Any]]
        Per-column resolved strategy, fill value (if any), and missing ratio at fit time.
    log_ : list[TransformationRecord]
        Flat log of every action taken, feeding ``CleanEDA.log_``.
    """

    def __init__(
        self,
        strategy: Strategy = "auto",
        column_strategies: dict[str, Strategy] | None = None,
        constant_value: Any = 0,
        column_constants: dict[str, Any] | None = None,
        knn_neighbors: int = 5,
        auto_drop_column_threshold: float = 0.5,
    ) -> None:
        self.strategy = strategy
        self.column_strategies = column_strategies
        self.constant_value = constant_value
        self.column_constants = column_constants
        self.knn_neighbors = knn_neighbors
        self.auto_drop_column_threshold = auto_drop_column_threshold

    def fit(self, X: pd.DataFrame, y: Any = None) -> MissingValueHandler:
        X = check_is_dataframe(X)
        overrides = self.column_strategies or {}
        constants = self.column_constants or {}
        for strat in [self.strategy, *overrides.values()]:
            if strat not in _VALID_STRATEGIES:
                raise ValueError(
                    f"Unknown strategy {strat!r}; expected one of {sorted(_VALID_STRATEGIES)}"
                )

        n_rows = len(X)
        column_plan: dict[str, dict[str, Any]] = {}
        log: list[TransformationRecord] = []
        knn_columns: list[str] = []
        columns_to_drop: list[str] = []
        drop_rows_columns: list[str] = []

        for col in X.columns:
            series = X[col]
            missing_ratio = float(series.isna().mean()) if n_rows else 0.0
            requested = overrides.get(col, self.strategy)
            resolved = self._resolve_auto(series, requested, missing_ratio)
            is_numeric = _is_fillable_numeric(series)

            if resolved in _NUMERIC_ONLY_STRATEGIES and not is_numeric:
                raise ValueError(
                    f"Strategy {resolved!r} requested for column {col!r}, "
                    f"but it is not numeric (dtype={series.dtype})."
                )

            fill_value: Any = None
            if resolved == "mean":
                fill_value = series.mean()
            elif resolved == "median":
                fill_value = series.median()
            elif resolved == "mode":
                mode_values = series.mode(dropna=True)
                fill_value = mode_values.iloc[0] if not mode_values.empty else None
            elif resolved == "constant":
                fill_value = constants.get(col, self.constant_value)
            elif resolved == "knn":
                knn_columns.append(col)
            elif resolved == "drop_column":
                columns_to_drop.append(col)
            elif resolved == "drop_rows":
                drop_rows_columns.append(col)

            column_plan[col] = {
                "strategy": resolved,
                "fill_value": fill_value,
                "missing_ratio": missing_ratio,
            }
            log.append(
                TransformationRecord(
                    step="missing_values",
                    column=col,
                    action=resolved,
                    details={"missing_ratio": missing_ratio, "fill_value": fill_value},
                )
            )

        knn_imputer: KNNImputer | None = None
        if knn_columns:
            knn_imputer = KNNImputer(n_neighbors=self.knn_neighbors)
            knn_imputer.fit(X[knn_columns])

        self.column_plan_ = column_plan
        self.knn_columns_ = knn_columns
        self.knn_imputer_ = knn_imputer
        self.columns_to_drop_ = columns_to_drop
        self.drop_rows_columns_ = drop_rows_columns
        self.log_ = log
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "column_plan_")
        X = check_is_dataframe(X)
        out = X.copy()

        for col, plan in self.column_plan_.items():
            if col not in out.columns:
                continue
            if plan["strategy"] in ("mean", "median", "mode", "constant"):
                out[col] = out[col].fillna(plan["fill_value"])

        knn_cols_present = [c for c in self.knn_columns_ if c in out.columns]
        if knn_cols_present and self.knn_imputer_ is not None:
            out[knn_cols_present] = self.knn_imputer_.transform(out[knn_cols_present])

        drop_cols_present = [c for c in self.columns_to_drop_ if c in out.columns]
        if drop_cols_present:
            out = out.drop(columns=drop_cols_present)

        drop_rows_present = [c for c in self.drop_rows_columns_ if c in out.columns]
        if drop_rows_present:
            out = out.dropna(subset=drop_rows_present)

        return out

    def _resolve_auto(self, series: pd.Series, requested: str, missing_ratio: float) -> str:
        if requested != "auto":
            return requested
        if missing_ratio > self.auto_drop_column_threshold:
            return "drop_column"
        if _is_fillable_numeric(series):
            return "median"
        return "mode"
