"""DuplicateDetector: exact and approximate duplicate row detection."""

from __future__ import annotations

from typing import Any, Literal

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from cleaneda._records import TransformationRecord
from cleaneda.utils.validation import check_columns_exist, check_is_dataframe

Method = Literal["exact", "fuzzy"]
Keep = Literal["first", "last", False]
_VALID_METHODS: set[str] = {"exact", "fuzzy"}


class DuplicateDetector(BaseEstimator, TransformerMixin):
    """Detect and drop exact or approximate ("fuzzy") duplicate rows.

    ``"exact"`` is a thin, loggable wrapper around
    :meth:`pandas.DataFrame.duplicated`. ``"fuzzy"`` normalizes the
    compared columns (cast to string, stripped, casefolded) and clusters
    rows whose pairwise similarity — via `rapidfuzz.fuzz.ratio`, 0-100 —
    is at or above ``fuzzy_threshold`` on *every* compared column;
    within each cluster, every row but the one ``keep`` selects is
    flagged as a duplicate. Requires the optional ``rapidfuzz``
    dependency (``pip install cleaneda[fuzzy]``).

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
        ``"exact"`` (default) or ``"fuzzy"``.
    fuzzy_threshold:
        Similarity score (0-100) at or above which two rows' compared
        columns are considered a match. Only used when ``method="fuzzy"``.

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
        fuzzy_threshold: float = 90.0,
    ) -> None:
        self.subset = subset
        self.keep = keep
        self.method = method
        self.fuzzy_threshold = fuzzy_threshold

    def fit(self, X: pd.DataFrame, y: Any = None) -> DuplicateDetector:
        X = check_is_dataframe(X)
        if self.subset is not None:
            check_columns_exist(X, self.subset)
        if self.method not in _VALID_METHODS:
            raise ValueError(
                f"Unknown method {self.method!r}; expected one of {sorted(_VALID_METHODS)}"
            )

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
        if self.method == "fuzzy":
            return self._detect_fuzzy(X, columns)
        return X.duplicated(subset=columns, keep=self.keep)

    def _detect_fuzzy(self, X: pd.DataFrame, columns: list[str]) -> pd.Series:
        try:
            from rapidfuzz import fuzz
        except ImportError as exc:
            raise ImportError(
                "Fuzzy duplicate detection requires rapidfuzz: pip install cleaneda[fuzzy]"
            ) from exc

        normalized = X[columns].astype(str).apply(lambda s: s.str.strip().str.casefold())
        rows = normalized.to_numpy().tolist()
        n = len(rows)
        mask = pd.Series(False, index=X.index)
        assigned = [False] * n

        # O(n^2) pairwise comparison: fine for the small/medium datasets this
        # targets, but not meant to scale to millions of rows.
        for i in range(n):
            if assigned[i]:
                continue
            group = [i]
            for j in range(i + 1, n):
                if not assigned[j] and self._row_matches(rows[i], rows[j], fuzz):
                    group.append(j)
                    assigned[j] = True
            if len(group) > 1:
                keep_pos = self._keep_position(group)
                for pos in group:
                    if pos != keep_pos:
                        mask.iloc[pos] = True

        return mask

    def _row_matches(self, a: list[str], b: list[str], fuzz: Any) -> bool:
        return all(fuzz.ratio(va, vb) >= self.fuzzy_threshold for va, vb in zip(a, b, strict=True))

    def _keep_position(self, group: list[int]) -> int | None:
        if self.keep == "first":
            return group[0]
        if self.keep == "last":
            return group[-1]
        return None  # keep=False: every row in the group is a duplicate
