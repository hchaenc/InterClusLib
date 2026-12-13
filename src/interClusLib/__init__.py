"""
interClusLib: clustering, evaluation, preprocessing and visualization of interval-valued data.

Interval data are arrays of shape (n_samples, n_features, 2) holding [lower, upper] bounds, or an
IntervalData table with '<feature>_lower' / '<feature>_upper' columns.

Subpackages (imported on first use):
    clustering, metric, evaluation, model_selection, preprocessing, decomposition, visualization, datasets
"""
import importlib
import logging

__version__ = "0.1.0"

# Progress messages are logged at INFO level; enable them with logging.basicConfig(level=logging.INFO)
logging.getLogger(__name__).addHandler(logging.NullHandler())

from .interval_data import IntervalData  # noqa: E402
from ._compat import deprecated_modules as _deprecated_modules  # noqa: E402

# Old module name, still importable with a DeprecationWarning
_old_module_getattr = _deprecated_modules(__name__, {'IntervalData': 'interClusLib.interval_data'})

_SUBPACKAGES = ('clustering', 'metric', 'evaluation', 'model_selection', 'preprocessing', 'decomposition',
                'visualization', 'datasets', 'cluster_number_analysis')

__all__ = ['IntervalData', '__version__'] + [p for p in _SUBPACKAGES if p != 'cluster_number_analysis']


def __getattr__(name):
    # `import interClusLib; interClusLib.clustering.IntervalKMeans` works without importing every
    # subpackage (and matplotlib) up front
    if name in _SUBPACKAGES:
        return importlib.import_module(f".{name}", __name__)
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")


def __dir__():
    return sorted(set(globals()) | set(_SUBPACKAGES))
