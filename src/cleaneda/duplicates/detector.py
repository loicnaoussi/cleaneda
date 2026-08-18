"""DuplicateDetector: exact and approximate duplicate row detection."""

from __future__ import annotations

from typing import Any, Literal

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from cleaneda._records import TransformationRecord
from cleaneda.utils.validation import check_columns_exist, check_is_dataframe

Method = Literal["exact"]
Keep = Literal["first", "last", False]


class DuplicateDetector(BaseEstimator, TransformerMixin):
    """Detect and drop exact duplicate rows.

    A thin, loggable wrapper around :meth:`pandas.DataFrame.duplicated`.

    Duplicates are inherently relative to the data passed in — unlike
    `MissingValueHandler`'s fill values, there's no statistic learned on
    `fit` to replay on new data. `fit` validates parameters and records
    what it finds on the given data (for inspection via `log_`);
    `transform` re-detects duplicates on whatever `X` it receives, the
    same way `MissingValueHandler` re-evaluates `drop_rows`/`drop_column`
    at transform time rather than from a fitted statistic.

    Parameters
    ----------
    subset:
        Columns to compare. ``None`` compares all columns.
    keep:
        Which occurrence in a duplicate group to keep: ``"first"``,
        ``"last"``, or ``False`` to drop every row in the group.
    method:
        Duplicate-matching method. Only ``"exact"`` for now.

    Attributes
    ----------
    duplicate_mask_ : pd.Series[bool]
        Boolean mask over the fitted data's index, True for rows flagged
        as duplicates.
    log_ : list[TransformationRecord]
        One record per row flagged as a duplicate.
    """

    def __init__(
        self,
        subset: list[str] | None = None,
        keep: Keep = "first",
        method: Method = "exact",
    ) -> None:
        self.subset = subset
        self.keep = keep
        self.method = method

    def fit(self, X: pd.DataFrame, y: Any = None) -> DuplicateDetector:
        X = check_is_dataframe(X)
        if self.subset is not None:
            check_columns_exist(X, self.subset)
        if self.method != "exact":
            raise ValueError(f"Unknown method {self.method!r}; expected 'exact'.")

        mask = self._detect(X)
        self.duplicate_mask_ = mask
        self.log_ = [
            TransformationRecord(
                step="duplicates",
                column=None,
                action=f"drop_duplicate_row[{self.method}]",
                details={"index": idx},
            )
            for idx in X.index[mask]
        ]
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "duplicate_mask_")
        X = check_is_dataframe(X)
        mask = self._detect(X)
        return X.loc[~mask]

    def _detect(self, X: pd.DataFrame) -> pd.Series:
        columns = self.subset if self.subset is not None else list(X.columns)
        return X.duplicated(subset=columns, keep=self.keep)
