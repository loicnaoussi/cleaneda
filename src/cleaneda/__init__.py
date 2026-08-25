"""cleaneda: data cleaning and EDA in one scikit-learn-style pipeline.

`CleanEDA` will orchestrate the individual transformers below once the
reporting module lands; each transformer is also usable standalone.
"""

from cleaneda._version import __version__
from cleaneda.duplicates import DuplicateDetector
from cleaneda.missing import MissingValueHandler
from cleaneda.outliers import OutlierDetector
from cleaneda.report import EDAReport
from cleaneda.types import TypeCorrector

__all__ = [
    "__version__",
    "TypeCorrector",
    "MissingValueHandler",
    "DuplicateDetector",
    "OutlierDetector",
    "EDAReport",
]
