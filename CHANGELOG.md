# Changelog

## Unreleased

- `TypeCorrector`: detects and fixes numbers/booleans/dates stored as text; low-cardinality strings become `category`.
- `MissingValueHandler`: per-column strategies (mean, median, mode, constant, KNN, drop rows/column) with an `auto` mode.
- `DuplicateDetector`: exact duplicate rows via `DataFrame.duplicated`, plus an approximate `"fuzzy"` method (via the optional `rapidfuzz` dependency) that clusters near-identical rows by per-column similarity.
- `OutlierDetector`: per-column IQR and z-score bounds, plus a jointly-fitted `IsolationForest` method for multivariate outliers.
