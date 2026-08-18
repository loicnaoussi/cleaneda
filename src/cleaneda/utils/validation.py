"""Small validation helpers shared across transformers."""

from __future__ import annotations

import pandas as pd


def check_is_dataframe(X: object) -> pd.DataFrame:
    """Raise a clear error if `X` is not a DataFrame, otherwise return it."""
    if not isinstance(X, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(X).__name__} instead.")
    return X


def check_columns_exist(X: pd.DataFrame, columns: list[str]) -> None:
    missing = [c for c in columns if c not in X.columns]
    if missing:
        raise KeyError(f"Column(s) not found in DataFrame: {missing}")
