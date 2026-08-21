"""OutlierDetector: row-level outlier detection via IQR bounds."""

from __future__ import annotations

from typing import Any, Literal

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from cleaneda._records import TransformationRecord
from cleaneda.utils.validation import check_columns_exist, check_is_dataframe

Method = Literal["iqr"]
_VALID_METHODS: set[str] = {"iqr"}


def _is_outlier_eligible(series: pd.Series) -> bool:
    """True for dtypes IQR/z-score bounds make sense on.

    Booleans are numeric as far as pandas is concerned, but "outlier"
    isn't a meaningful concept for a two-valued column.
    """
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)


class OutlierDetector(BaseEstimator, TransformerMixin):
    """Flag and drop rows with outlier values, via IQR bounds.

    ``"iqr"`` computes, per numeric column, ``[Q1 - iqr_multiplier * IQR,
    Q3 + iqr_multiplier * IQR]`` at `fit` time and flags any row outside
    those bounds on *any* considered column (a union of per-column
    outlier flags, not an intersection).

    Unlike `DuplicateDetector`, the bounds are a statistic learned on
    `fit` and reused as-is on `transform` — matching
    `MissingValueHandler`'s fill-value pattern — so a fitted detector
    flags outliers in new data relative to the *training* distribution,
    not the new data's own.

    Parameters
    ----------
    subset:
        Numeric columns to consider. ``None`` uses every eligible
        numeric column (see :func:`_is_outlier_eligible`).
    method:
        Outlier-detection method. Only ``"iqr"`` for now.
    iqr_multiplier:
        Multiplier applied to the IQR to compute the outlier bounds.
        The conventional value is 1.5.

    Attributes
    ----------
    columns_ : list[str]
        Columns considered for outlier detection.
    column_bounds_ : dict[str, tuple[float, float]]
        Per-column ``(lower, upper)`` bounds learned at fit time.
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
    ) -> None:
        self.subset = subset
        self.method = method
        self.iqr_multiplier = iqr_multiplier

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

        column_bounds: dict[str, tuple[float, float]] = {}
        for col in columns:
            q1 = X[col].quantile(0.25)
            q3 = X[col].quantile(0.75)
            iqr = q3 - q1
            column_bounds[col] = (
                q1 - self.iqr_multiplier * iqr,
                q3 + self.iqr_multiplier * iqr,
            )
        self.column_bounds_ = column_bounds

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
        check_is_fitted(self, "column_bounds_")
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
        mask = pd.Series(False, index=X.index)
        for col in self.columns_:
            if col not in X.columns:
                continue
            lower, upper = self.column_bounds_[col]
            mask |= (X[col] < lower) | (X[col] > upper)
        return mask
