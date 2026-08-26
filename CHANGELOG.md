# Changelog

## Unreleased

- `TypeCorrector`: detects and fixes numbers/booleans/dates stored as text; low-cardinality strings become `category`.
- `MissingValueHandler`: per-column strategies (mean, median, mode, constant, KNN, drop rows/column) with an `auto` mode.
- `DuplicateDetector`: exact duplicate rows via `DataFrame.duplicated`, plus an approximate `"fuzzy"` method (via the optional `rapidfuzz` dependency) that clusters near-identical rows by per-column similarity.
- `OutlierDetector`: per-column IQR and z-score bounds, plus a jointly-fitted `IsolationForest` method for multivariate outliers.
- `EDAReport`: per-column summary stats, distributions, a correlation matrix, and a missingness matrix; `compare()` diffs two datasets (e.g. before/after cleaning); `to_html()` exports a self-contained report with Plotly charts.
- `CleanEDA`: orchestrates `TypeCorrector`, `MissingValueHandler`, `DuplicateDetector`, and `OutlierDetector` into one `fit`/`transform` pipeline; each step accepts a configured instance, `None` for defaults, or `False` to skip it, and `log_` concatenates every step's log in pipeline order.
- `CleanEDA.to_dict()`/`to_json()`/`to_yaml()`/`from_config()`: export and replay a pipeline's configuration (which strategy/threshold/columns per step) as a plain dict, JSON, or YAML file.

### Fixed

- `OutlierDetector`: rows with a missing value in a nullable-dtype numeric column (`Int64`, `Float64`, ...) were silently dropped instead of being kept, because comparing `pd.NA` produces `pd.NA` rather than `False`.
