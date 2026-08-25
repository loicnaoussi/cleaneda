"""OutlierDetector: row-level outlier detection via IQR bounds."""

from __future__ import annotations

from typing import Any, Literal

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import IsolationForest
from sklearn.utils.validation import check_is_fitted

from cleaneda._records import TransformationRecord
from cleaneda.utils.validation import check_columns_exist, check_is_dataframe

Method = Literal["iqr", "zscore", "isolation_forest"]
_VALID_METHODS: set[str] = {"iqr", "zscore", "isolation_forest"}


def _is_outlier_eligible(series: pd.Series) -> bool:
    """True for dtypes IQR/z-score bounds make sense on.

    Booleans are numeric as far as pandas is concerned, but "outlier"
    isn't a meaningful concept for a two-valued column.
    """
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)


class OutlierDetector(BaseEstimator, TransformerMixin):
    """Flag and drop rows with outlier values.

    ``"iqr"`` computes, per numeric column, ``[Q1 - iqr_multiplier * IQR,
    Q3 + iqr_multiplier * IQR]`` at `fit` time and flags any row outside
    those bounds on *any* considered column (a union of per-column
    outlier flags, not an intersection). ``"zscore"`` does the same
    with ``|(x - mean) / std| > zscore_threshold``. ``"isolation_forest"``
    instead fits a single :class:`sklearn.ensemble.IsolationForest` across
    all considered columns jointly, so it can catch multivariate outliers
    (an unusual *combination* of otherwise-normal values) that the
    per-column methods can't.

    Unlike `DuplicateDetector`, what's learned on `fit` — bounds, mean/std,
    or the forest — is reused as-is on `transform`, matching
    `MissingValueHandler`'s fill-value pattern, so a fitted detector flags
    outliers in new data relative to the *training* distribution, not the
    new data's own.

    Parameters
    ----------
    subset:
        Numeric columns to consider. ``None`` uses every eligible
        numeric column (see :func:`_is_outlier_eligible`).
    method:
        ``"iqr"`` (default), ``"zscore"``, or ``"isolation_forest"``.
    iqr_multiplier:
        Multiplier applied to the IQR to compute the outlier bounds.
        The conventional value is 1.5. Only used for ``"iqr"``.
    zscore_threshold:
        Absolute z-score above which a value is flagged. Only used for
        ``"zscore"``.
    contamination:
        Expected proportion of outliers, passed to `IsolationForest`.
        Only used for ``"isolation_forest"``.
    random_state:
        Passed to `IsolationForest` for reproducible results. Only used
        for ``"isolation_forest"``.

    Attributes
    ----------
    columns_ : list[str]
        Columns considered for outlier detection.
    column_bounds_ : dict[str, tuple[float, float]]
        Per-column ``(lower, upper)`` bounds learned at fit time.
        Populated for ``"iqr"`` and ``"zscore"`` (empty otherwise).
    model_ : IsolationForest | None
        The fitted forest, for ``"isolation_forest"`` only.
    outlier_mask_ : pd.Series[bool]
        Boolean mask over the fitted data's index, True for outlier rows.
    log_ : list[TransformationRecord]
        One record per row flagged as an outlier.
    """

    def __init__(
        self,
        subset: list[str] | None = None,
        method: Method = "iqr",
        iqr_multiplier: float = 1.5,
        zscore_threshold: float = 3.0,
        contamination: float | str = "auto",
        random_state: int | None = None,
    ) -> None:
        self.subset = subset
        self.method = method
        self.iqr_multiplier = iqr_multiplier
        self.zscore_threshold = zscore_threshold
        self.contamination = contamination
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any = None) -> OutlierDetector:
        X = check_is_dataframe(X)
        if self.subset is not None:
            check_columns_exist(X, self.subset)
        if self.method not in _VALID_METHODS:
            raise ValueError(
                f"Unknown method {self.method!r}; expected one of {sorted(_VALID_METHODS)}"
            )

        columns = self._resolve_columns(X)
        self.columns_ = columns
        self.column_bounds_ = {}
        self.model_: IsolationForest | None = None

        if self.method == "iqr":
            for col in columns:
                q1 = X[col].quantile(0.25)
                q3 = X[col].quantile(0.75)
                iqr = q3 - q1
                self.column_bounds_[col] = (
                    q1 - self.iqr_multiplier * iqr,
                    q3 + self.iqr_multiplier * iqr,
                )
        elif self.method == "zscore":
            for col in columns:
                mean = X[col].mean()
                std = X[col].std()
                self.column_bounds_[col] = (
                    mean - self.zscore_threshold * std,
                    mean + self.zscore_threshold * std,
                )
        elif self.method == "isolation_forest":
            self.model_ = IsolationForest(
                contamination=self.contamination, random_state=self.random_state
            )
            self.model_.fit(X[columns])

        mask = self._detect(X)
        self.outlier_mask_ = mask
        self.log_ = [
            TransformationRecord(
                step="outliers",
                column=None,
                action=f"drop_outlier_row[{self.method}]",
                details={"index": idx},
            )
            for idx in X.index[mask]
        ]
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "columns_")
        X = check_is_dataframe(X)
        mask = self._detect(X)
        return X.loc[~mask]

    def _resolve_columns(self, X: pd.DataFrame) -> list[str]:
        if self.subset is not None:
            ineligible = [c for c in self.subset if not _is_outlier_eligible(X[c])]
            if ineligible:
                raise ValueError(
                    f"Outlier detection requires numeric, non-boolean columns; "
                    f"got {ineligible}"
                )
            return list(self.subset)
        return [c for c in X.columns if _is_outlier_eligible(X[c])]

    def _detect(self, X: pd.DataFrame) -> pd.Series:
        if self.method == "isolation_forest":
            return self._detect_isolation_forest(X)
        mask = pd.Series(False, index=X.index)
        for col in self.columns_:
            if col not in X.columns:
                continue
            lower, upper = self.column_bounds_[col]
            # On nullable dtypes (Int64, Float64...), comparing a missing value
            # produces pd.NA rather than False. fillna(False) makes sure a
            # missing value is never treated as an outlier, and — since NA in
            # a boolean indexer isn't the same as False — never silently drops
            # the row from `transform`'s `X.loc[~mask]` either.
            col_mask = ((X[col] < lower) | (X[col] > upper)).fillna(False)
            mask |= col_mask
        return mask

    def _detect_isolation_forest(self, X: pd.DataFrame) -> pd.Series:
        columns = [c for c in self.columns_ if c in X.columns]
        predictions = self.model_.predict(X[columns])  # -1 for outliers, 1 otherwise
        return pd.Series(predictions == -1, index=X.index)
