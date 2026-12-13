"""Deprecated: renamed to interClusLib.model_selection."""
import warnings

from interClusLib._compat import deprecated_modules as _deprecated_modules
from interClusLib.model_selection import *  # noqa: F401,F403
from interClusLib.model_selection import __all__  # noqa: F401

warnings.warn("interClusLib.cluster_number_analysis is deprecated and will be removed in a future version; "
              "use interClusLib.model_selection", DeprecationWarning, stacklevel=2)

__getattr__ = _deprecated_modules(__name__, {
    'base_evaluator': 'interClusLib.model_selection.base',
    'elbow_method': 'interClusLib.model_selection.elbow',
    'l_method': 'interClusLib.model_selection.l_method',
    'gap_statistic': 'interClusLib.model_selection.gap_statistic',
    'max_min_evaluator': 'interClusLib.model_selection.max_min',
})
