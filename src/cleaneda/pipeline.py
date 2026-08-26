"""CleanEDA: orchestrates the individual transformers into one fit/transform pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal, Union

import pandas as pd
import yaml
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
_STEP_CLASSES: dict[str, type] = {
    cls.__name__: cls
    for cls in (TypeCorrector, MissingValueHandler, DuplicateDetector, OutlierDetector)
}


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

    def to_json(self, path: str | Path) -> Path:
        """Write `to_dict()`'s config as JSON."""
        path = Path(path)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return path

    def to_yaml(self, path: str | Path) -> Path:
        """Write `to_dict()`'s config as YAML."""
        path = Path(path)
        path.write_text(yaml.safe_dump(self.to_dict(), sort_keys=False), encoding="utf-8")
        return path

    @classmethod
    def from_config(cls, source: dict[str, Any] | str | Path) -> CleanEDA:
        """Rebuild an unfitted `CleanEDA` from a config dict, or a ``.json``/``.yaml``/``.yml`` file.

        The result still needs `fit()` (or `fit_transform()`) called on
        it — see `to_dict()` for why this replays configuration rather
        than fitted state.
        """
        config = cls._load_config(source) if not isinstance(source, dict) else source
        kwargs: dict[str, Any] = {}
        for name in _STEP_NAMES:
            value = config.get(name)
            if value is None or value is False:
                kwargs[name] = value
            else:
                class_name = value["class"]
                if class_name not in _STEP_CLASSES:
                    raise ValueError(
                        f"Unknown transformer class {class_name!r} for step {name!r}; "
                        f"expected one of {sorted(_STEP_CLASSES)}"
                    )
                kwargs[name] = _STEP_CLASSES[class_name](**value["params"])
        return cls(**kwargs)

    @staticmethod
    def _load_config(path: str | Path) -> dict[str, Any]:
        path = Path(path)
        text = path.read_text(encoding="utf-8")
        if path.suffix == ".json":
            data: Any = json.loads(text)
        elif path.suffix in (".yaml", ".yml"):
            data = yaml.safe_load(text)
        else:
            raise ValueError(
                f"Can't infer config format from {path.suffix!r}; use a .json/.yaml/.yml path."
            )
        return data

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
