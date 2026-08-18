from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def messy_sales_df() -> pd.DataFrame:
    """A small, deliberately messy dataset reused across test modules.

    Mirrors the kind of mess described in the project brief: numbers
    stored as text, boolean-like text, inconsistently formatted dates,
    a low-cardinality string column, missing values, and (later) exact
    duplicates and an outlier.
    """
    return pd.DataFrame(
        {
            "order_id": [1, 2, 3, 4, 5, 6],
            "price_text": ["$1,200.50", "$980.00", "$1,050.25", "$2,300.00", np.nan, "$1,500.00"],
            "is_active": ["yes", "no", "yes", "yes", "no", "yes"],
            "signup_date": [
                "2023-01-15",
                "2023-02-20",
                "2023-03-10",
                "2023-04-05",
                "2023-05-01",
                "2023-06-12",
            ],
            "country": ["FR", "US", "FR", "DE", "FR", "US"],
            "age": [25, np.nan, 35, 40, 29, np.nan],
        }
    )
