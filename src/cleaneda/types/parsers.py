"""Pure parsing/detection functions used by `TypeCorrector`.

Kept separate from the transformer class so each heuristic can be unit
tested directly on strings/Series without going through `fit`/`transform`.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

_CURRENCY_CHARS = "€$£¥"
_WHITESPACE_CHARS = "   \t"

_TRUE_TOKENS = {"true", "yes", "y", "oui", "vrai", "t"}
_FALSE_TOKENS = {"false", "no", "n", "non", "faux", "f"}

_THOUSANDS_COMMA_RE = re.compile(r"\d{1,3}(,\d{3})+")
_DECIMAL_COMMA_RE = re.compile(r"\d+,\d{1,2}")
_THOUSANDS_DOT_RE = re.compile(r"\d{1,3}(\.\d{3})+")
_NUMERIC_CHARS_RE = re.compile(r"[0-9.,]+")


def clean_numeric_token(raw: object) -> str | None:
    """Normalize a single string token into something `float()` can parse.

    Handles currency symbols, percent signs, parentheses-as-negative,
    thousands separators and both '.'/',' decimal conventions. Returns
    None if the token does not look numeric at all.
    """
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return None
    s = str(raw).strip()
    if not s:
        return None

    negative = False
    if s.startswith("(") and s.endswith(")"):
        negative = True
        s = s[1:-1].strip()

    for ch in _CURRENCY_CHARS:
        s = s.replace(ch, "")
    s = s.strip()

    if s.endswith("%"):
        s = s[:-1].strip()

    for ch in _WHITESPACE_CHARS:
        s = s.replace(ch, "")

    if not s:
        return None

    sign = ""
    if s.startswith("-"):
        sign = "-"
        s = s[1:]
    elif s.startswith("+"):
        s = s[1:]

    if not s or not _NUMERIC_CHARS_RE.fullmatch(s):
        return None

    if "," in s and "." in s:
        if s.rfind(",") > s.rfind("."):
            s = s.replace(".", "").replace(",", ".")
        else:
            s = s.replace(",", "")
    elif "," in s:
        if _THOUSANDS_COMMA_RE.fullmatch(s):
            s = s.replace(",", "")
        elif _DECIMAL_COMMA_RE.fullmatch(s):
            s = s.replace(",", ".")
        else:
            s = s.replace(",", "")
    elif "." in s and _THOUSANDS_DOT_RE.fullmatch(s):
        s = s.replace(".", "")
    # a single '.' with anything else is treated as a decimal point

    result = sign + s
    try:
        float(result)
    except ValueError:
        return None
    if negative:
        result = "-" + result.lstrip("-")
    return result


def to_numeric_series(series: pd.Series) -> tuple[pd.Series, float]:
    """Attempt to parse `series` as numeric. Returns (parsed, success_ratio).

    `success_ratio` is the fraction of *non-null* original values that were
    successfully parsed. Values that fail to parse become NaN in the output.
    """
    non_null = series.dropna()
    if non_null.empty:
        return pd.Series(np.nan, index=series.index, dtype="float64"), 0.0

    cleaned = non_null.astype(str).map(clean_numeric_token)
    parsed = pd.to_numeric(cleaned, errors="coerce")
    success_ratio = float(parsed.notna().mean())

    full = pd.Series(np.nan, index=series.index, dtype="float64")
    full.loc[non_null.index] = parsed.to_numpy()
    return full, success_ratio


def is_boolean_like(series: pd.Series) -> bool:
    """True if every non-null value is a known true/false token."""
    non_null = series.dropna().astype(str).str.strip().str.lower()
    uniques = set(non_null.unique())
    if not uniques:
        return False
    return uniques.issubset(_TRUE_TOKENS | _FALSE_TOKENS)


def to_boolean_series(series: pd.Series) -> tuple[pd.Series, float]:
    """Attempt to parse `series` as boolean tokens (yes/no, oui/non, ...)."""
    non_null = series.dropna()
    if non_null.empty:
        return pd.Series(pd.NA, index=series.index, dtype="boolean"), 0.0

    normalized = non_null.astype(str).str.strip().str.lower()
    mapped = normalized.map(
        lambda v: True if v in _TRUE_TOKENS else (False if v in _FALSE_TOKENS else None)
    )
    success_ratio = float(mapped.notna().mean())

    full = pd.Series(pd.NA, index=series.index, dtype="boolean")
    full.loc[non_null.index] = mapped.to_numpy()
    return full, success_ratio


def to_datetime_series(
    series: pd.Series,
    date_formats: list[str] | None = None,
    dayfirst: bool = False,
) -> tuple[pd.Series, float]:
    """Attempt to parse `series` as datetimes, trying explicit formats first."""
    non_null = series.dropna()
    if non_null.empty:
        return pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]"), 0.0

    str_values = non_null.astype(str).str.strip()
    best_parsed: pd.Series | None = None
    best_ratio = -1.0

    for fmt in date_formats or []:
        parsed = pd.to_datetime(str_values, format=fmt, errors="coerce")
        ratio = float(parsed.notna().mean())
        if ratio > best_ratio:
            best_ratio, best_parsed = ratio, parsed
        if ratio >= 0.999:
            break

    if best_ratio < 0.999:
        parsed = pd.to_datetime(str_values, errors="coerce", format="mixed", dayfirst=dayfirst)
        ratio = float(parsed.notna().mean())
        if ratio > best_ratio:
            best_ratio, best_parsed = ratio, parsed

    assert best_parsed is not None  # the mixed-format fallback above always runs
    full = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    full.loc[non_null.index] = best_parsed.to_numpy()
    return full, float(best_ratio)
