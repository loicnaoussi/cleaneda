# Getting started

`cleaneda` transformers follow the scikit-learn `.fit()` / `.transform()` convention:
fit learns statistics or rules from one DataFrame, transform reapplies them —
to that same DataFrame, or to a new one with the same schema.

## Type correction

```python
import pandas as pd
from cleaneda import TypeCorrector

df = pd.DataFrame({
    "price": ["$1,200.50", "$980.00", "$1,050.25"],
    "is_active": ["yes", "no", "yes"],
    "signup_date": ["2023-01-15", "2023-02-20", "2023-03-10"],
})

corrector = TypeCorrector()
clean = corrector.fit_transform(df)
print(clean.dtypes)
print(corrector.log_)  # what was converted, and with what confidence
```

Force a column's target type instead of relying on detection:

```python
TypeCorrector(columns={"price": "float"}).fit_transform(df)
```

## Missing values

```python
from cleaneda import MissingValueHandler

handler = MissingValueHandler(
    strategy="auto",  # per-column: median (numeric) / mode (categorical) / drop_column (>50% missing)
    column_strategies={"income": "knn"},
)
clean = handler.fit_transform(df)
print(handler.column_plan_)  # strategy + fill value used per column
```

Fill values are computed once on `fit` and reused on `transform`, so a handler
fitted on a training set can be applied to new data without leaking statistics
from that new data back into the fill values.

## What's next

Duplicate detection, outlier detection, the before/after EDA report, and the
`CleanEDA` orchestrator that ties everything together (plus JSON/YAML config
export) are covered in the [README roadmap](https://github.com/loicnaoussi/cleaneda#roadmap).
