"""Minimal before/after demo of the transformers built so far.

Run with: python examples/quickstart.py
"""

from __future__ import annotations

import pandas as pd

from cleaneda import MissingValueHandler, TypeCorrector

messy = pd.DataFrame(
    {
        "order_id": [1, 2, 3, 4, 5],
        "price": ["$1,200.50", "$980.00", "$1,050.25", "$2,300.00", None],
        "is_active": ["yes", "no", "yes", "yes", "no"],
        "signup_date": ["2023-01-15", "2023-02-20", "2023-03-10", "2023-04-05", "2023-05-01"],
        "country": ["FR", "US", "FR", "DE", "FR"],
        "age": [25, None, 35, 40, 29],
    }
)

print("BEFORE")
print(messy.dtypes)
print(messy)
print()

types = TypeCorrector()
step1 = types.fit_transform(messy)

missing = MissingValueHandler(strategy="auto")
clean = missing.fit_transform(step1)

print("AFTER")
print(clean.dtypes)
print(clean)
print()

print("TYPE CORRECTION LOG")
for record in types.log_:
    print(f"  {record.column}: {record.action} ({record.details})")

print("MISSING VALUE LOG")
for record in missing.log_:
    print(f"  {record.column}: {record.action} ({record.details})")
