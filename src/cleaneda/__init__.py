"""cleaneda: data cleaning and EDA in one scikit-learn-style pipeline.

`CleanEDA` will orchestrate the individual transformers below once the
outlier detection and reporting modules land; each transformer is also
usable standalone.
"""

from cleaneda._version import __version__
from cleaneda.duplicates import DuplicateDetector
from cleaneda.missing import MissingValueHandler
from cleaneda.types import TypeCorrector

__all__ = ["__version__", "TypeCorrector", "MissingValueHandler", "DuplicateDetector"]
