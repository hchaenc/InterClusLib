import re

import numpy as np
import pandas as pd
import pytest

from interClusLib.IntervalData import IntervalData
from interClusLib.preprocessing import (check_interval_data, InvertedIntervalHandler, MissingValueImputor,
                                        MinMaxNormalizer)
from interClusLib.preprocessing.data_check import modified_z_scores, isolated_outliers


def clean(n=80, p=3, seed=0):
    df = IntervalData.make_interval_blobs(n_samples=n, n_clusters=3, n_dims=p, random_state=seed).data.copy()
    # make_interval_blobs names features Feature_1, Feature_2, ...: rename to f0, f1, ...
    return df.rename(columns=lambda c: re.sub(r"Feature_(\d+)", lambda m: f"f{int(m.group(1)) - 1}", c))


def checks(report):
    return {(f['check'], f['feature']) for f in report.findings}


def test_clean_data_has_no_findings():
    for metric in (None, "hausdorff", "jaccard"):
        r = check_interval_data(clean(), metric=metric)
        assert r.ok and r.findings == [], r.to_frame()


def test_inputs_array_dataframe_intervaldata_agree():
    df = clean()
    df.iloc[3, 0] = np.nan
    a = check_interval_data(df)
    b = check_interval_data(IntervalData(df))
    c = IntervalData(df).check()
    assert a.to_frame().drop(columns="rows").equals(b.to_frame().drop(columns="rows"))
    assert len(c.findings) == len(a.findings)
    arr = IntervalData(df).get_intervals()
    d = check_interval_data(arr)
    assert d.features == ["f0", "f1", "f2"] and d.get("missing")[0]["count"] == 1


def test_column_problems():
    df = clean()
    df["extra_lower"] = 1.0                                    # no partner
    df["LB_T1"], df["UB_T1"] = 0.0, 1.0                        # other naming
    df["region"] = "N"
    r = check_interval_data(df)
    assert ("unpaired_column", "extra") in checks(r) and not r.ok
    alt = r.get("unrecognized_bounds")[0]
    assert alt["feature"] == "T1" and alt["severity"] == "info" and "T1_lower" in alt["message"]
    assert "region" in r.get("ignored_columns")[0]["message"]
    only_alt = pd.DataFrame({"LB_T1": [0.0, 1.0], "UB_T1": [1.0, 2.0], "minA": [0.0, 1.0], "maxA": [1, 2]})
    r = check_interval_data(only_alt)
    assert not r.ok and {f["feature"] for f in r.get("unrecognized_bounds")} == {"T1", "A"}
    r = check_interval_data(pd.DataFrame({"x": [1, 2]}))
    assert r.get("no_interval_columns") and not r.ok


def test_value_problems_match_the_handlers():
    df = clean()
    df.loc[[1, 2], "f0_lower"] = np.nan
    df.loc[5, "f1_upper"] = np.inf
    df.loc[[7, 8], "f2_lower"] = df.loc[[7, 8], "f2_upper"] + 1.0
    df.loc[9, "f2_lower"] = df.loc[9, "f2_upper"] + 1e-12
    df["f1_lower"] = df["f1_lower"].astype(object)
    df.loc[11, "f1_lower"] = "n/a"
    r = check_interval_data(df)
    assert not r.ok
    assert r.get("non_numeric")[0]["rows"] == [11]
    assert sorted(f["rows"][0] for f in r.get("missing")) == [1, 11]
    assert r.get("infinite")[0]["rows"] == [5]
    assert r.get("inverted")[0]["rows"] == [7, 8]
    assert r.get("near_inverted")[0]["rows"] == [9]
    numeric = df.copy()
    numeric.loc[11, "f1_lower"] = np.nan
    numeric["f1_lower"] = numeric["f1_lower"].astype(float)
    data = IntervalData(numeric)
    inv = InvertedIntervalHandler().check_intervals(data)
    assert inv["inverted_rows"] == check_interval_data(numeric).get("inverted")[0]["rows"]
    mv = MissingValueImputor().check_missing_values(data)
    assert mv["missing_rows"] == sorted(r for f in check_interval_data(numeric).get("missing")
                                        + check_interval_data(numeric).get("infinite") for r in f["rows"])


def test_degenerate_constant_duplicates_empty_rows_labels():
    df = clean()
    df.loc[[0, 1, 2], "f0_upper"] = df.loc[[0, 1, 2], "f0_lower"]
    df["f2_lower"], df["f2_upper"] = 1.0, 2.0
    df.loc[10] = df.loc[20]
    df.loc[30, :] = np.nan
    r = check_interval_data(df, metric="jaccard")
    deg = r.get("degenerate")[0]
    assert deg["rows"] == [0, 1, 2] and "always get similarity 0" in deg["message"]
    assert ("constant", "f2") in checks(r)
    assert r.get("duplicates")[0]["rows"] == [20]
    assert r.get("empty_rows")[0]["rows"] == [30]
    df.index = [0] * 2 + list(range(2, len(df)))
    assert check_interval_data(df).get("duplicate_labels")


def test_outliers_are_found_at_the_right_rows():
    df = clean(n=200)
    df.loc[17, "f1_upper"] += 10 * (df["f1_upper"] - df["f1_lower"]).median()     # a typo-like wide interval
    df.loc[42, ["f2_lower", "f2_upper"]] += 1000                                   # a shifted interval
    r = check_interval_data(df)
    widths = {f["feature"]: f["rows"] for f in r.get("width_outlier")}
    mids = {f["feature"]: f["rows"] for f in r.get("midpoint_outlier")}
    assert widths == {"f1": [17]}
    assert mids["f2"] == [42]
    assert set(mids) <= {"f1", "f2"}          # widening row 17 also moves its midpoint


def test_modified_z_scores():
    x = np.array([1.0, 2.0, 3.0, 4.0, 100.0])
    z = modified_z_scores(x)
    assert z[2] == 0 and z[-1] == pytest.approx(0.6745 * 97 / 1.0)
    assert np.all(modified_z_scores(np.ones(5)) == 0)
    z = modified_z_scores(np.array([1.0, 1.0, 1.0, 1.0, 5.0]))          # MAD = 0: mean absolute deviation
    assert z[-1] == pytest.approx(4 / (1.253314 * 0.8))


def test_isolated_outliers_skip_whole_clusters():
    rng = np.random.RandomState(0)
    x = np.concatenate([rng.normal(0, 1, 150), rng.normal(12, 1, 20)])      # a small, far cluster
    assert np.abs(modified_z_scores(x))[150:].min() > 3.5                     # z-scores alone flag it
    assert not isolated_outliers(x).any()
    y = np.append(x, 60.0)                                                    # one isolated value
    assert np.where(isolated_outliers(y))[0].tolist() == [170]
    y = np.append(x, [60.0, 60.2])                                            # two equal entry errors
    assert np.where(isolated_outliers(y))[0].tolist() == [170, 171]
    assert not isolated_outliers(np.array([1.0, 50.0])).any()


def test_outlier_false_alarms_on_clustered_data_are_rare():
    flagged = 0
    for seed in range(20):
        df = IntervalData.make_interval_blobs(n_samples=200, n_clusters=4, n_dims=4, random_state=seed).data
        flagged += any(f["check"].endswith("outlier") for f in check_interval_data(df).findings)
    assert flagged <= 2


def test_scale_and_saturation_depend_on_the_metric():
    df = clean()
    df[["f1_lower", "f1_upper"]] *= 1000
    assert check_interval_data(df).get("scale")
    assert not check_interval_data(df, metric="jaccard").get("scale")    # overlap measures are scale-free per feature
    assert not check_interval_data(MinMaxNormalizer().fit_transform(IntervalData(df))).get("scale")
    rng = np.random.RandomState(0)
    mid = rng.rand(150, 2) * 100
    far = pd.DataFrame({"a_lower": mid[:, 0] - 0.1, "a_upper": mid[:, 0] + 0.1,
                        "b_lower": mid[:, 1] - 0.1, "b_upper": mid[:, 1] + 0.1})
    sat = check_interval_data(far, metric="jaccard").get("saturation")
    assert sat and sat[0]["share"] > 0.9
    assert not check_interval_data(far, metric="hausdorff").get("saturation")
    # clustered data: pairs from different clusters do not overlap, but neighbors do -> no warning
    blobs = IntervalData.make_interval_blobs(n_samples=200, n_clusters=4, n_dims=4, random_state=1).data
    assert not check_interval_data(blobs, metric="jaccard").get("saturation")


def test_report_output(capsys):
    df = clean()
    df.loc[list(range(8)), "f0_lower"] = np.nan
    r = check_interval_data(df)
    r.print(max_rows=3)
    out = capsys.readouterr().out
    assert "ERRORS" in out and "(+5)" in out and "1 errors" in out
    assert list(r.to_frame().columns) == ["severity", "check", "feature", "count", "share", "message", "rows"]
    assert "DataCheckReport" in repr(r)
    check_interval_data(clean()).print()
    assert "No problems found" in capsys.readouterr().out
