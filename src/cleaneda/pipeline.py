"""CleanEDA: orchestrates the individual transformers into one fit/transform pipeline."""

from __future__ import annotations

from typing import Any, Literal, Union

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from cleaneda._records import TransformationRecord
from cleaneda.duplicates import DuplicateDetector
from cleaneda.missing import MissingValueHandler
from cleaneda.outliers import OutlierDetector
from cleaneda.types import TypeCorrector
from cleaneda.utils.validation import check_is_dataframe

StepConfig = Union[Any, None, Literal[False]]

_STEP_NAMES = ("type_corrector", "missing_handler", "duplicate_detector", "outlier_detector")


class CleanEDA(BaseEstimator, TransformerMixin):
    """Run type correction, missing-value handling, duplicate removal, and
    outlier removal as one fit/transform pipeline, in that order.

    Each step is a pre-configured transformer instance, `None` to use
    that step's defaults, or `False` to skip it entirely. `CleanEDA`
    doesn't reimplement any cleaning logic itself — it just chains the
    four transformers' own `fit_transform`/`transform` and concatenates
    their `log_` (in pipeline order) into one flat list.

    Parameters
    ----------
    type_corrector:
        A `TypeCorrector` instance, `None` for the default, or `False`
        to skip type correction.
    missing_handler:
        A `MissingValueHandler` instance, `None` for the default, or
        `False` to skip missing-value handling.
    duplicate_detector:
        A `DuplicateDetector` instance, `None` for the default, or
        `False` to skip duplicate removal.
    outlier_detector:
        An `OutlierDetector` instance, `None` for the default, or
        `False` to skip outlier removal.

    Config export/import: `to_dict()` (and `to_json()`/`to_yaml()`) serialize
    *configuration* — each configured step's class and constructor
    parameters — not any fitted state (fill values, IQR bounds, the
    isolation forest...). `from_config()` rebuilds an unfitted `CleanEDA`
    from that configuration, ready to `fit()` on a new, similar dataset;
    it replays the *choices* (which strategy, which threshold), not the
    exact numbers a previous dataset happened to produce.

    Attributes
    ----------
    steps_ : list[tuple[str, Any]]
        The resolved ``(name, transformer)`` pairs that `fit` ran, in order.
    log_ : list[TransformationRecord]
        Every step's `log_`, concatenated in pipeline order.
    """

    def __init__(
        self,
        type_corrector: StepConfig = None,
        missing_handler: StepConfig = None,
        duplicate_detector: StepConfig = None,
        outlier_detector: StepConfig = None,
    ) -> None:
        self.type_corrector = type_corrector
        self.missing_handler = missing_handler
        self.duplicate_detector = duplicate_detector
        self.outlier_detector = outlier_detector

    def fit(self, X: pd.DataFrame, y: Any = None) -> CleanEDA:
        X = check_is_dataframe(X)
        self.steps_ = self._build_steps()
        out = X
        for _, step in self.steps_:
            out = step.fit_transform(out)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "steps_")
        X = check_is_dataframe(X)
        out = X
        for _, step in self.steps_:
            out = step.transform(out)
        return out

    def to_dict(self) -> dict[str, Any]:
        """Serialize this pipeline's configuration to a plain, JSON/YAML-safe dict.

        Each step is encoded as ``False`` (skipped), ``None`` (defaults),
        or ``{"class": ..., "params": ...}`` for a configured transformer
        instance, using its own `get_params()`.
        """
        config: dict[str, Any] = {}
        for name in _STEP_NAMES:
            value = getattr(self, name)
            if value is None or value is False:
                config[name] = value
            else:
                config[name] = {"class": type(value).__name__, "params": value.get_params()}
        return config

    def _build_steps(self) -> list[tuple[str, Any]]:
        configured_steps: list[tuple[str, StepConfig, type]] = [
            ("type_correction", self.type_corrector, TypeCorrector),
            ("missing_values", self.missing_handler, MissingValueHandler),
            ("duplicates", self.duplicate_detector, DuplicateDetector),
            ("outliers", self.outlier_detector, OutlierDetector),
        ]
        steps: list[tuple[str, Any]] = []
        for name, configured, default_cls in configured_steps:
            if configured is False:
                continue
            steps.append((name, configured if configured is not None else default_cls()))
        return steps

    @property
    def log_(self) -> list[TransformationRecord]:
        check_is_fitted(self, "steps_")
        log: list[TransformationRecord] = []
        for _, step in self.steps_:
            log.extend(getattr(step, "log_", []))
        return log
