"""Regression tests for preprocessing bugs found in the review (one test group per bug)."""
import warnings

import numpy as np
import pandas as pd
import pytest

from interClusLib.IntervalData import IntervalData
from interClusLib.decomposition import IntervalPCA
from interClusLib.preprocessing import (InvertedIntervalHandler, MidpointWidthNormalizer, MinMaxNormalizer,
                                        MissingValueImputor, RobustQuantileNormalizer, ZScoreNormalizer)

ALL_NORMALIZERS = [MinMaxNormalizer, ZScoreNormalizer, MidpointWidthNormalizer, RobustQuantileNormalizer]


def data(**cols):
    return IntervalData(pd.DataFrame(cols))


# 1. fill_mode on continuous data used to fill with the minimum midpoint and width
def test_fill_mode_on_continuous_data_falls_back_to_median():
    rng = np.random.RandomState(0)
    lo = rng.rand(50) * 10
    up = lo + rng.rand(50) + 0.5
    lo[:3] = up[:3] = np.nan
    with pytest.warns(UserWarning, match="mode is undefined"):
        out = MissingValueImputor().fix_missing_values(data(a_lower=lo, a_upper=up), "fill_mode").data
    mid, width = (lo[3:] + up[3:]) / 2, up[3:] - lo[3:]
    assert (out.a_lower[0] + out.a_upper[0]) / 2 == pytest.approx(np.median(mid))
    assert out.a_upper[0] - out.a_lower[0] == pytest.approx(np.median(width))


def test_fill_mode_uses_repeated_values():
    d = data(a_lower=[0.0, 0.0, 0.0, 5.0, np.nan], a_upper=[2.0, 2.0, 2.0, 9.0, np.nan])
    with warnings.catch_warnings():
        warnings.simplefilter("error")                 # a real mode exists: no fallback warning
        out = MissingValueImputor().fix_missing_values(d, "fill_mode").data
    assert (out.a_lower[4], out.a_upper[4]) == (0.0, 2.0)


# 2. MinMax on a constant feature overwrote missing values
def test_minmax_constant_feature_keeps_missing_values():
    d = data(a_lower=[1.0, 1.0, np.nan], a_upper=[1.0, 1.0, 1.0], b_lower=[0.0, 1.0, 2.0], b_upper=[1.0, 2.0, 3.0])
    m = MinMaxNormalizer()
    out = m.fit_transform(d).data
    assert out.a_lower.isna().tolist() == [False, False, True]
    assert out.a_upper.tolist() == [0.0, 0.0, 0.0]
    assert m.inverse_transform(IntervalData(out)).data.a_lower.isna().tolist() == [False, False, True]


def test_robust_inverse_of_constant_feature_keeps_missing_values():
    d = data(a_lower=[1.0, 1.0, np.nan], a_upper=[1.0, 1.0, 1.0])
    r = RobustQuantileNormalizer()
    back = r.inverse_transform(r.fit_transform(d)).data
    assert back.a_lower.isna().tolist() == [False, False, True]


# 3. Dropping rows reset the index, so rows could not be traced back to the original samples
def test_dropping_rows_keeps_original_labels():
    df = pd.DataFrame({"a_lower": [0.0, np.nan, 2.0, 5.0], "a_upper": [1.0, 2.0, 3.0, 4.0]}, index=[332, 811, 744, 244])
    dropped = MissingValueImputor().fix_missing_values(IntervalData(df), "drop_rows")
    assert dropped.data.index.tolist() == [332, 744, 244]
    removed = InvertedIntervalHandler().fix_inverted_intervals(dropped, "remove")
    assert removed.data.index.tolist() == [332, 744]


# 4. Intervals inverted by less than the tolerance were left inverted
@pytest.mark.parametrize("action", ["swap", "remove", "set_nan"])
def test_no_inverted_interval_is_left_behind(action):
    d = data(x_lower=[1.0 + 5e-11, 0.0, 3.0], x_upper=[1.0, 1.0, 2.0])
    h = InvertedIntervalHandler()
    res = h.check_intervals(d)
    assert res["total_inverted"] == 1 and len(res["near_inverted_details"]) == 1
    out = h.fix_inverted_intervals(d, action)
    x = out.data.dropna()
    assert (x.x_lower <= x.x_upper).all()
    assert out.data.loc[0, "x_lower"] == out.data.loc[0, "x_upper"] == pytest.approx(1.0)
    IntervalPCA(1).fit(out.get_intervals()[~np.isnan(out.get_intervals()).any(axis=(1, 2))])


def test_ignore_keeps_near_inversions():
    d = data(x_lower=[1.0 + 5e-11, 0.0], x_upper=[1.0, 1.0])
    out = InvertedIntervalHandler().fix_inverted_intervals(d, "ignore")
    assert out.data.loc[0, "x_lower"] > out.data.loc[0, "x_upper"]


# 5. A normalizer silently left features it was not fitted on unscaled
@pytest.mark.parametrize("cls", ALL_NORMALIZERS)
def test_transform_refuses_unseen_features(cls):
    a = data(x_lower=[0.0, 1.0, 2.0], x_upper=[1.0, 2.0, 4.0])
    b = data(x_lower=[0.0, 1.0, 2.0], x_upper=[1.0, 2.0, 4.0], y_lower=[100.0, 200.0, 300.0], y_upper=[150.0, 300.0, 350.0])
    n = cls().fit(a)
    with pytest.raises(ValueError, match="not seen during fit"):
        n.transform(b)
    with pytest.raises(ValueError, match="not seen during fit"):
        n.inverse_transform(b)
    # a subset of the fitted features is fine
    cls().fit(b).transform(a)


# 6. Infinite bounds were not treated as missing, were "swapped" as inverted, and gave NaN after scaling
def test_infinite_bounds_are_missing_values():
    d = data(x_lower=[0.0, np.inf, 1.0, 2.0], x_upper=[1.0, 2.0, np.inf, 3.0])
    imp = MissingValueImputor()
    res = imp.check_missing_values(d)
    assert res["missing_rows"] == [1, 2] and imp.has_missing_values(d)
    assert not InvertedIntervalHandler().check_intervals(d)["has_inverted"]
    filled = imp.fix_missing_values(d, "fill_mean").get_intervals()
    assert np.isfinite(filled).all() and (filled[..., 0] <= filled[..., 1]).all()
    assert imp.fix_missing_values(d, "drop_rows").data.index.tolist() == [0, 3]
    kept = imp.fix_missing_values(d, "ignore").data
    assert np.isinf(kept.x_lower[1])


@pytest.mark.parametrize("cls", ALL_NORMALIZERS)
def test_normalizers_refuse_infinite_and_text_bounds(cls):
    with pytest.raises(ValueError, match="infinite"):
        cls().fit(data(x_lower=[0.0, np.inf], x_upper=[1.0, 2.0]))
    with pytest.raises(ValueError, match="infinite"):
        cls().fit(data(x_lower=[0.0, 1.0], x_upper=[1.0, 2.0])).transform(data(x_lower=[0.0, 1.0], x_upper=[np.inf, 2.0]))
    with pytest.raises(ValueError, match="non-numeric"):
        cls().fit(data(x_lower=["0", "x"], x_upper=[1.0, 2.0]))


# 7. Invalid parameters were accepted and produced inverted or NaN output
def test_parameter_validation():
    for bad in ((1, 1), (1, 0), (0, 1, 2)):
        with pytest.raises(ValueError):
            MinMaxNormalizer(feature_range=bad)
    for q_low, q_high in ((0.9, 0.1), (0.5, 0.5), (-0.1, 0.9), (0.1, 1.1)):
        with pytest.raises(ValueError):
            RobustQuantileNormalizer(q_low, q_high)


# 8. Forward/backward fill left leading/trailing gaps without any message
def test_forward_fill_warns_about_leading_gaps():
    d = data(x_lower=[np.nan, 0.0, 1.0], x_upper=[np.nan, 1.0, 2.0])
    with pytest.warns(UserWarning, match="left 2 missing"):
        out = MissingValueImputor().fix_missing_values(d, "fill_forward")
    assert out.data.isna().sum().sum() == 2


# 9. inplace=True did not modify the input
def test_inplace_modifies_the_input():
    d = data(a_lower=[2.0, 0.0], a_upper=[1.0, 1.0])
    assert InvertedIntervalHandler().fix_inverted_intervals(d, "swap", inplace=True) is d
    assert d.data.a_lower.tolist() == [1.0, 0.0]
    d = data(a_lower=[np.nan, 0.0, 1.0], a_upper=[1.0, 1.0, 3.0])
    assert MissingValueImputor().fix_missing_values(d, "fill_mean", inplace=True) is d
    assert not d.data.isna().any().any()
    d = data(a_lower=[2.0, 0.0], a_upper=[1.0, 1.0])
    out = InvertedIntervalHandler().fix_inverted_intervals(d, "swap")
    assert out is not d and d.data.a_lower.tolist() == [2.0, 0.0]
