"""Example data sets shipped with the library."""
import os

import pandas as pd

from interClusLib.interval_data import IntervalData

_DATA_DIR = os.path.join(os.path.dirname(__file__), 'data')


def load_china_temp():
    """
    Quarterly temperature intervals of Chinese weather stations (899 station-years, 4 interval features).

    The bounds are the ChinaTemp data set of the R package MAINT.Data (the [min, max] temperature of
    each quarter, features T1-T4). The rows are labeled '<station>_<year>' and a 'GeoReg' column
    gives the geographic region, which can serve as reference labels; IntervalData ignores it.
    """
    df = pd.read_csv(os.path.join(_DATA_DIR, 'ChinaTemp.csv'), index_col=0)

    def rename(col):
        if col[:3] in ('LB_', 'UB_'):
            return f"{col[3:]}_{'lower' if col.startswith('LB') else 'upper'}"
        return col

    return IntervalData(df.rename(columns=rename))


def load_china_modified():
    """
    A 135-row sample of seasonal temperature intervals (features Season_1-Season_4) with missing
    values and inverted intervals added on purpose, to demonstrate the preprocessing tools.

    The original row labels are kept as the index.
    """
    return IntervalData(pd.read_csv(os.path.join(_DATA_DIR, 'ChinaModified.csv'), index_col=0))
