"""
Example data sets and generators of synthetic interval data.

Every function returns an IntervalData.
"""
from ._generators import make_interval_blobs, make_random_data
from ._loaders import load_china_temp, load_china_modified

__all__ = ['make_interval_blobs', 'make_random_data', 'load_china_temp', 'load_china_modified']
