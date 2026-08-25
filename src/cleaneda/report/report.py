"""EDAReport: distributions, correlations, and missingness for a DataFrame."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from cleaneda.utils.validation import check_is_dataframe


def _is_numeric(series: pd.Series) -> bool:
    """True for dtypes distribution/correlation stats make sense on.

    Booleans are numeric as far as pandas is concerned, but a mean or a
    correlation coefficient isn't a meaningful summary of a flag column.
    """
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)


@dataclass
class ColumnSummary:
    """Per-column profile: identity, missingness, cardinality, and distribution stats."""

    name: str
    dtype: str
    count: int
    missing: int
    missing_ratio: float
    n_unique: int
    stats: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "dtype": self.dtype,
            "count": self.count,
            "missing": self.missing,
            "missing_ratio": self.missing_ratio,
            "n_unique": self.n_unique,
            **self.stats,
        }


class EDAReport:
    """Profile a DataFrame: per-column summary, distributions, correlations, and missingness.

    Unlike the transformers in this package, `EDAReport` doesn't
    implement `fit`/`transform` — it's a read-only analyzer, not
    something that changes the data. `analyze(df)` computes everything
    and returns `self`.

    Parameters
    ----------
    correlation_method:
        Passed to :meth:`pandas.DataFrame.corr`: ``"pearson"``,
        ``"kendall"``, or ``"spearman"``.

    Attributes
    ----------
    n_rows_ : int
    n_columns_ : int
    columns_ : dict[str, ColumnSummary]
        Per-column summary, keyed by column name.
    correlation_ : pd.DataFrame
        Correlation matrix over numeric columns. Empty if fewer than 2.
    missingness_ : pd.DataFrame
        Per-column ``missing`` count and ``missing_ratio``, indexed by
        column name and sorted by ``missing_ratio`` descending.
    before_, after_ : EDAReport
        Only set after `compare()`: the fully-analyzed report for each
        side of the comparison.
    diff_ : dict[str, Any]
        Only set after `compare()`: row/column counts and per-column
        missingness/dtype/cardinality changes between `before_` and
        `after_`.
    """

    def __init__(self, correlation_method: str = "pearson") -> None:
        self.correlation_method = correlation_method

    def analyze(self, df: pd.DataFrame) -> EDAReport:
        df = check_is_dataframe(df)
        self.n_rows_ = len(df)
        self.n_columns_ = df.shape[1]
        self.columns_ = {str(col): self._summarize_column(df[col]) for col in df.columns}
        self.correlation_ = self._compute_correlation(df)
        self.missingness_ = self._compute_missingness(df)
        return self

    def compare(self, before: pd.DataFrame, after: pd.DataFrame) -> EDAReport:
        """Analyze `before` and `after` and compute a diff between them.

        Sets `before_` and `after_` to their own fully-analyzed
        `EDAReport` instances, and `diff_` to a summary of what changed
        between them — meant for a before/after cleaning report.
        """
        self.before_ = EDAReport(correlation_method=self.correlation_method).analyze(before)
        self.after_ = EDAReport(correlation_method=self.correlation_method).analyze(after)
        self.diff_ = self._compute_diff(self.before_, self.after_)
        return self

    def _compute_diff(self, before: EDAReport, after: EDAReport) -> dict[str, Any]:
        before_cols = set(before.columns_)
        after_cols = set(after.columns_)
        column_diffs = {
            name: {
                "missing_ratio_before": before.columns_[name].missing_ratio,
                "missing_ratio_after": after.columns_[name].missing_ratio,
                "dtype_before": before.columns_[name].dtype,
                "dtype_after": after.columns_[name].dtype,
                "n_unique_before": before.columns_[name].n_unique,
                "n_unique_after": after.columns_[name].n_unique,
            }
            for name in before_cols & after_cols
        }
        return {
            "n_rows_before": before.n_rows_,
            "n_rows_after": after.n_rows_,
            "rows_removed": before.n_rows_ - after.n_rows_,
            "columns_removed": sorted(before_cols - after_cols),
            "columns_added": sorted(after_cols - before_cols),
            "columns": column_diffs,
        }

    def summary(self) -> pd.DataFrame:
        """A tidy DataFrame with one row per column, for programmatic use."""
        if not hasattr(self, "columns_"):
            raise RuntimeError("EDAReport.analyze() must be called before summary().")
        return pd.DataFrame([col.to_dict() for col in self.columns_.values()])

    def _summarize_column(self, series: pd.Series) -> ColumnSummary:
        n = len(series)
        missing = int(series.isna().sum())
        return ColumnSummary(
            name=str(series.name),
            dtype=str(series.dtype),
            count=int(series.count()),
            missing=missing,
            missing_ratio=missing / n if n else 0.0,
            n_unique=int(series.nunique(dropna=True)),
            stats=self._distribution_stats(series),
        )

    def _distribution_stats(self, series: pd.Series) -> dict[str, Any]:
        if series.count() == 0:
            return {}
        if _is_numeric(series):
            described = series.describe()
            return {
                stat: float(described[stat])
                for stat in ("mean", "std", "min", "25%", "50%", "75%", "max")
                if stat in described
            }
        top_values = series.value_counts(dropna=True).head(5)
        return {"top_values": top_values.to_dict()}

    def _compute_correlation(self, df: pd.DataFrame) -> pd.DataFrame:
        numeric_cols = [c for c in df.columns if _is_numeric(df[c])]
        if len(numeric_cols) < 2:
            return pd.DataFrame()
        return df[numeric_cols].corr(method=self.correlation_method)

    def _compute_missingness(self, df: pd.DataFrame) -> pd.DataFrame:
        missing = df.isna().sum()
        missing.index = missing.index.astype(str)
        ratio = missing / len(df) if len(df) else missing * 0.0
        return pd.DataFrame({"missing": missing, "missing_ratio": ratio}).sort_values(
            "missing_ratio", ascending=False
        )
