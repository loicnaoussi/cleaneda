"""cleaneda: data cleaning and EDA in one scikit-learn-style pipeline.

`CleanEDA` will orchestrate the individual transformers below once the
duplicate/outlier detection and reporting modules land; each transformer
is also usable standalone.
"""

from cleaneda._version import __version__
from cleaneda.missing import MissingValueHandler
from cleaneda.types import TypeCorrector

__all__ = ["__version__", "TypeCorrector", "MissingValueHandler"]
