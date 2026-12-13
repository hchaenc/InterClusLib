import numpy as np
import pandas as pd

from interClusLib import IntervalData
from interClusLib.datasets import load_china_modified, load_china_temp, make_interval_blobs, make_random_data


def test_china_temp():
    data = load_china_temp()
    assert isinstance(data, IntervalData)
    assert data.features == ["T1", "T2", "T3", "T4"]
    X = data.get_intervals()
    assert X.shape == (899, 4, 2) and np.isfinite(X).all() and (X[..., 0] <= X[..., 1]).all()
    assert data.data.index[0] == "AnQing_1974" and "GeoReg" in data.columns


def test_china_modified_keeps_labels_and_has_problems_to_fix():
    data = load_china_modified()
    assert data.features == ["Season_1", "Season_2", "Season_3", "Season_4"]
    assert data.data.index[:3].tolist() == [332, 811, 744]
    X = data.get_intervals()
    assert np.isnan(X).any() and (X[..., 0] > X[..., 1]).any()


def test_generators_return_interval_data_and_are_reproducible():
    a = make_interval_blobs(n_samples=30, n_clusters=3, n_dims=2, random_state=0)
    b = IntervalData.make_interval_blobs(n_samples=30, n_clusters=3, n_dims=2, random_state=0)
    assert isinstance(a, IntervalData) and a.data.equals(b.data)
    r1, r2 = make_random_data(10, 3, random_state=1), make_random_data(10, 3, random_state=1)
    assert r1.data.equals(r2.data) and (r1.get_intervals()[..., 0] <= r1.get_intervals()[..., 1]).all()


def test_features_are_complete_pairs_only():
    data = IntervalData(pd.DataFrame({"a_lower": [0.0], "a_upper": [1.0], "c_lower": [3.0], "note": ["x"]}))
    assert data.features == ["a"] and data.n_features == 1
    assert data.get_intervals().shape == (1, 1, 2)
    assert data.get_feature_columns("c") == (None, None)
