# cleaneda

Data cleaning and exploratory data analysis in one scikit-learn-style pipeline.

Most EDA tools (ydata-profiling, sweetviz) generate a read-only report and stop there.
Most cleaning code gets rewritten by hand for every new dataset. `cleaneda` does both,
with a `.fit()` / `.transform()` API, and — the part existing tools skip — it exports
the exact sequence of transformations it applied as a JSON/YAML config you can replay
on the next similar dataset.

> **Status: early development.** Type correction, missing-value handling,
> duplicate detection, outlier detection, the EDA report, and the top-level
> `CleanEDA` orchestrator are implemented and tested. Config export/import
> and the PyPI release are still to come — see [Roadmap](#roadmap).

## Install

```bash
pip install cleaneda
```

(Not yet published — see [Development](#development) to run it from source.)

## Quickstart

```python
import pandas as pd
from cleaneda import (
    TypeCorrector,
    MissingValueHandler,
    DuplicateDetector,
    OutlierDetector,
    EDAReport,
)

df = pd.DataFrame({
    "price": ["$1,200.50", "$980.00", "$1,050.25", None],
    "is_active": ["yes", "no", "yes", "yes"],
    "signup_date": ["2023-01-15", "2023-02-20", "2023-03-10", "2023-04-05"],
    "age": [25, None, 35, 40],
})

raw_df = df.copy()

types = TypeCorrector()
df = types.fit_transform(df)
# price -> float64, is_active -> boolean, signup_date -> datetime64

missing = MissingValueHandler(strategy="auto")
df = missing.fit_transform(df)
# price (numeric) -> filled with the training median
# age -> filled with the training median

print(missing.log_)  # every fill value and strategy chosen, per column

dedup = DuplicateDetector(keep="first")
df = dedup.fit_transform(df)
# exact row duplicates dropped; method="fuzzy" also catches near-duplicates
# like "Jean Dupont" vs "jean dupont " (requires `pip install cleaneda[fuzzy]`)

outliers = OutlierDetector(method="iqr")
df = outliers.fit_transform(df)
# rows outside [Q1 - 1.5*IQR, Q3 + 1.5*IQR] on any numeric column dropped;
# method="zscore" and method="isolation_forest" are also available

report = EDAReport().analyze(df)
print(report.summary())         # tidy per-column stats: dtype, missing %, unique, distribution
print(report.correlation_)      # numeric column correlations
report.to_html("report.html")   # self-contained HTML report with Plotly charts

# Or compare a dataset before/after cleaning:
EDAReport().compare(raw_df, df).to_html("before_after.html")
```

`TypeCorrector`, `MissingValueHandler`, and `OutlierDetector` are fitted on
one dataset and can be replayed on another with the same schema —
`transform()` reuses the statistics (or, for `OutlierDetector`, the fitted
bounds/model) learned during `fit()` rather than recomputing them, exactly
like a scikit-learn imputer. `DuplicateDetector` re-detects duplicates
against whatever data `transform()` receives, since duplicates are relative
to the data itself rather than a fitted statistic. `EDAReport` doesn't fit
or transform at all — it's a read-only analyzer over whatever DataFrame you
hand `analyze()` or `compare()`.

`CleanEDA` chains the four transformers above into a single `.fit()` /
`.transform()` call, so the same example collapses to:

```python
from cleaneda import CleanEDA

pipeline = CleanEDA()  # each step uses its defaults; pass an instance to
                        # configure one, or False to skip it entirely
df = pipeline.fit_transform(raw_df)
print(pipeline.log_)  # every step's log_, concatenated in pipeline order

pipeline.to_yaml("pipeline.yaml")  # or to_json(...) / to_dict()
# ...next week, on a new export of the same kind of data:
next_pipeline = CleanEDA.from_config("pipeline.yaml")
next_df = next_pipeline.fit_transform(raw_df)  # any DataFrame with the same schema
```

`to_yaml`/`to_json`/`to_dict` export the pipeline's *configuration* — which
strategy, which threshold, which columns — not its fitted state (fill
values, IQR bounds, the isolation forest). `from_config` rebuilds an
unfitted `CleanEDA` from that configuration, so it re-learns fresh
statistics from whatever dataset you `fit()` it on next, rather than
replaying numbers a previous, possibly different dataset happened to
produce.

## Roadmap

- [x] Type detection & correction (`TypeCorrector`) — numbers-as-text, booleans-as-text, dates-as-text
- [x] Missing value handling (`MissingValueHandler`) — mean/median/mode/constant/KNN, per-column, `auto` mode
- [x] Duplicate detection (`DuplicateDetector`) — exact + approximate (fuzzy, via `rapidfuzz`)
- [x] Outlier detection (`OutlierDetector`) — IQR, z-score, isolation forest
- [x] Before/after EDA report (`EDAReport`) — distributions, correlations, missingness matrix
- [x] `CleanEDA` orchestrator tying the above into one `.fit()`/`.transform()` pipeline
- [ ] Config export/import (`to_json` / `to_yaml` / `from_config`) for the full pipeline
- [ ] PyPI release

## Development

```bash
git clone https://github.com/loicnaoussi/cleaneda.git
cd cleaneda
python -m venv .venv
.venv\Scripts\activate   # Windows
pip install -e ".[dev]"
pytest
```

## License

MIT
