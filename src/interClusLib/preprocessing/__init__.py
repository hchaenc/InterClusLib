from .data_normalizer import MinMaxNormalizer, ZScoreNormalizer, MidpointWidthNormalizer, RobustQuantileNormalizer
from .missing_value_imputer import MissingValueImputer
from .inverted_interval_handler import  InvertedIntervalHandler
from .data_check import check_interval_data, DataCheckReport

__all__ = ['MinMaxNormalizer', 'ZScoreNormalizer', 'MidpointWidthNormalizer', 'RobustQuantileNormalizer',
           'MissingValueImputer',
           'InvertedIntervalHandler', 'check_interval_data', 'DataCheckReport']


def __getattr__(name):
    # Old (misspelled) class name, still usable with a DeprecationWarning when instantiated
    if name == 'MissingValueImputor':
        from .missing_value_imputer import MissingValueImputor
        return MissingValueImputor
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")
