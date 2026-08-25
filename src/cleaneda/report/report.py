"""EDAReport: distributions, correlations, and missingness for a DataFrame."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from cleaneda.utils.validation import check_is_dataframe

_HTML_TEMPLATE = """<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>{{ title }}</title>
<style>
body { font-family: system-ui, sans-serif; margin: 2rem; color: #1a1a1a; }
h1, h2 { border-bottom: 1px solid #ddd; padding-bottom: 0.3rem; }
table { border-collapse: collapse; margin-bottom: 1.5rem; }
th, td { border: 1px solid #ddd; padding: 0.4rem 0.8rem; text-align: left; font-size: 0.9rem; }
th { background: #f5f5f5; }
.figure { margin-bottom: 2rem; }
</style>
</head>
<body>
<h1>{{ title }}</h1>

{% if diff %}
<p>{{ diff.n_rows_before }} &rarr; {{ diff.n_rows_after }} rows
   ({{ diff.rows_removed }} removed),
   {{ diff.columns_added | length }} column(s) added,
   {{ diff.columns_removed | length }} column(s) removed.</p>
<h2>Column changes</h2>
<table>
<tr><th>Column</th><th>Dtype before</th><th>Dtype after</th>
<th>Missing % before</th><th>Missing % after</th></tr>
{% for name, d in diff.columns.items() %}
<tr><td>{{ name }}</td><td>{{ d.dtype_before }}</td><td>{{ d.dtype_after }}</td>
<td>{{ "%.1f"|format(d.missing_ratio_before * 100) }}%</td>
<td>{{ "%.1f"|format(d.missing_ratio_after * 100) }}%</td></tr>
{% endfor %}
</table>
{% else %}
<p>{{ n_rows }} rows &times; {{ n_columns }} columns</p>

<h2>Column summary</h2>
<table>
<tr><th>Column</th><th>Dtype</th><th>Missing</th><th>Missing %</th><th>Unique</th></tr>
{% for col in columns %}
<tr><td>{{ col.name }}</td><td>{{ col.dtype }}</td><td>{{ col.missing }}</td>
<td>{{ "%.1f"|format(col.missing_ratio * 100) }}%</td><td>{{ col.n_unique }}</td></tr>
{% endfor %}
</table>

{% if correlation_html %}
<h2>Correlations</h2>
<div class="figure">{{ correlation_html | safe }}</div>
{% endif %}

<h2>Missingness</h2>
<div class="figure">{{ missingness_html | safe }}</div>

<h2>Distributions</h2>
{% for name, fig_html in distribution_html.items() %}
<div class="figure">{{ fig_html | safe }}</div>
{% endfor %}
{% endif %}
</body>
</html>
"""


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
        self._data = df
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

    def to_html(self, path: str | Path, title: str = "EDA Report") -> Path:
        """Render this analysis as a self-contained HTML report.

        Includes the column summary table, a correlation heatmap (if at
        least 2 numeric columns), a missingness bar chart, and a
        distribution chart per column. If `compare()` was used instead
        of `analyze()`, a before/after column-change table is rendered
        instead.
        """
        if not hasattr(self, "columns_") and not hasattr(self, "diff_"):
            raise RuntimeError("EDAReport.analyze() or compare() must be called before to_html().")

        from jinja2 import Template

        diff = getattr(self, "diff_", None)
        figures = {} if diff is not None else self._build_figures_html()
        html = Template(_HTML_TEMPLATE).render(
            title=title,
            n_rows=getattr(self, "n_rows_", None),
            n_columns=getattr(self, "n_columns_", None),
            columns=[col.to_dict() for col in getattr(self, "columns_", {}).values()],
            diff=diff,
            **figures,
        )
        path = Path(path)
        path.write_text(html, encoding="utf-8")
        return path

    def _build_figures_html(self) -> dict[str, Any]:
        import plotly.express as px
        import plotly.io as pio

        rendered_any = False

        def render(fig: Any) -> str:
            nonlocal rendered_any
            html = pio.to_html(
                fig, include_plotlyjs="cdn" if not rendered_any else False, full_html=False
            )
            rendered_any = True
            return html

        correlation_html = None
        if not self.correlation_.empty:
            fig = px.imshow(self.correlation_, text_auto=".2f", title="Correlation matrix")
            correlation_html = render(fig)

        missingness_html = render(
            px.bar(
                self.missingness_.reset_index(names="column"),
                x="column",
                y="missing_ratio",
                title="Missing values by column",
            )
        )

        distribution_html: dict[str, str] = {}
        for name, col in self.columns_.items():
            if "mean" in col.stats:
                fig = px.histogram(self._data, x=name, title=f"Distribution of {name}")
            elif "top_values" in col.stats:
                top = col.stats["top_values"]
                fig = px.bar(x=list(top.keys()), y=list(top.values()), title=f"Top values of {name}")
            else:
                continue
            distribution_html[name] = render(fig)

        return {
            "correlation_html": correlation_html,
            "missingness_html": missingness_html,
            "distribution_html": distribution_html,
        }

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
