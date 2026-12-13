"""
Regression tests for known bugs that are scheduled to be fixed (steps 3 and 4 of the cleanup plan).

Every test here is marked ``xfail(strict=True)``: it fails today, which keeps the suite green.
When a bug is fixed the test starts passing, strict mode turns that into a failure, and the
``xfail`` marker should then be removed so the test guards against the bug coming back.
"""
import io
import contextlib
import numpy as np
import pandas as pd
import pytest

from interClusLib.IntervalData import IntervalData
from interClusLib.clustering import IntervalFuzzyCMeans, IntervalAgglomerativeClustering
from interClusLib.evaluation import silhouette_score, davies_bouldin_index, calinski_harabasz_index
from interClusLib.cluster_number_analysis import ElbowMethod, GapStatistic
from interClusLib.metric import SIMILARITY_FUNCTIONS
from interClusLib.preprocessing import MinMaxNormalizer, InvertedIntervalHandler, MissingValueImputor


def quiet(func, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return func(*args, **kwargs)


def blobs(n=300, k=3, d=3, seed=1):
    return IntervalData.make_interval_blobs(n_samples=n, n_clusters=k, n_dims=d, random_state=seed).get_intervals()


# ---------------------------------------------------------------- step 3: algorithms

@pytest.mark.xfail(strict=True, reason="3.1 FCM membership uses (sum d)^(2/(m-1)) instead of (sum d^2)^(1/(m-1))")
def test_fcm_objective_is_monotone_multidim():
    X = blobs(d=3)
    for seed in range(5):
        model = IntervalFuzzyCMeans(n_clusters=3, random_state=seed, tol=0, max_iter=40)
        objectives = []
        original = model._compute_objective
        model._compute_objective = lambda dist: objectives.append(original(dist)) or objectives[-1]
        quiet(model.fit, X)
        rises = [b for a, b in zip(objectives, objectives[1:]) if b > a * (1 + 1e-9)]
        assert not rises, f"seed {seed}: objective increased {len(rises)} times"


def test_fcm_objective_is_monotone_1d():
    """In 1-D the current formula is equivalent to the correct one, so this already passes."""
    X = blobs(d=1)
    model = IntervalFuzzyCMeans(n_clusters=3, random_state=0, tol=0, max_iter=40)
    objectives = []
    original = model._compute_objective
    model._compute_objective = lambda dist: objectives.append(original(dist)) or objectives[-1]
    quiet(model.fit, X)
    assert all(b <= a * (1 + 1e-9) for a, b in zip(objectives, objectives[1:]))


@pytest.mark.xfail(strict=True, reason="3.2 Gap statistic 'simplified mode' fabricates a reference distribution")
def test_gap_statistic_requires_raw_data():
    with pytest.raises((ValueError, TypeError)):
        quiet(GapStatistic(2, 8).evaluate, {k: 100.0 / k for k in range(2, 9)})


@pytest.mark.xfail(strict=True, reason="3.2 Gap statistic reference data samples bounds independently -> inverted intervals")
def test_gap_statistic_reference_intervals_are_valid():
    X = blobs(n=100, d=2)
    seen = []

    def cluster_func(data, k):
        seen.append(data.copy())
        labels = np.arange(len(data)) % k
        centers = np.stack([data[labels == c].mean(axis=0) for c in range(k)])
        return labels, centers

    eval_data = {k: float(k) for k in range(2, 6)}
    quiet(GapStatistic(2, 5, n_refs=2, random_state=0).evaluate, eval_data, raw_data=X, cluster_func=cluster_func)
    ref = np.concatenate(seen)
    assert np.all(ref[..., 0] <= ref[..., 1])


@pytest.mark.xfail(strict=True, reason="3.3 silhouette drops every zero distance, not just the sample itself")
def test_silhouette_matches_sklearn_with_duplicates():
    from sklearn.metrics import silhouette_score as sk_silhouette
    x = np.array([[[0, 1]], [[0, 1]], [[0, 3]], [[9, 10]], [[9.5, 10.5]]], dtype=float)
    labels = np.array([0, 0, 0, 1, 1])
    ours = silhouette_score(x, labels, 'manhattan')
    ref = sk_silhouette(x.reshape(len(x), -1), labels, metric='manhattan')
    assert ours == pytest.approx(ref)


@pytest.mark.xfail(strict=True, reason="3.4 elbow curvature is computed on un-normalised values")
def test_elbow_is_scale_invariant():
    base = {k: 1.0 / k + 0.02 * k for k in range(2, 11)}
    picks = {ElbowMethod(2, 10).evaluate({k: v * s for k, v in base.items()}) for s in (1, 1e3, 1e6)}
    assert len(picks) == 1


@pytest.mark.xfail(strict=True, reason="3.5 DB/CH index centers by position in unique(labels), not by label")
@pytest.mark.parametrize("index_func", [davies_bouldin_index, calinski_harabasz_index])
def test_db_ch_handle_unused_label(index_func):
    x = np.array([[[0, 1]], [[0.2, 1.2]], [[10, 11]], [[10.2, 11.2]]], dtype=float)
    centers = np.array([[[0.1, 1.1]], [[100, 101]], [[10.1, 11.1]]])
    with_gap = index_func(x, np.array([0, 0, 2, 2]), centers, 'euclidean')
    compact = index_func(x, np.array([0, 0, 1, 1]), centers[[0, 2]], 'euclidean')
    assert with_gap == pytest.approx(compact)


@pytest.mark.xfail(strict=True, reason="3.6 evaluation functions treat every custom callable as a distance")
def test_evaluation_accepts_custom_similarity():
    X = blobs(n=60, d=2)
    labels = np.arange(60) % 3
    jaccard = SIMILARITY_FUNCTIONS['jaccard']
    custom = silhouette_score(X, labels, lambda a, b: jaccard(a, b), is_similarity=True)
    assert custom == pytest.approx(silhouette_score(X, labels, 'jaccard'))


@pytest.mark.xfail(strict=True, reason="3.7 reusing the tree ignores the intervals passed in")
def test_agglomerative_metrics_use_given_intervals():
    A, B = blobs(n=60, d=2, seed=1), blobs(n=60, d=2, seed=7)
    fitted = IntervalAgglomerativeClustering(n_clusters=3, compute_full_tree=True)
    quiet(fitted.fit, A)
    reused = quiet(fitted.compute_metrics_for_k_range, B, 2, 4, metrics=['silhouette'])
    fresh = quiet(IntervalAgglomerativeClustering(n_clusters=3).compute_metrics_for_k_range, B, 2, 4, metrics=['silhouette'])
    assert reused['silhouette'] == pytest.approx(fresh['silhouette'])


@pytest.mark.xfail(strict=True, reason="3.8 FCM reseeds the global numpy RNG in __init__")
def test_fcm_does_not_touch_global_rng():
    np.random.seed(123)
    expected = np.random.rand()
    np.random.seed(123)
    IntervalFuzzyCMeans(n_clusters=2, random_state=0)
    assert np.random.rand() == expected


@pytest.mark.xfail(strict=True, reason="3.9 identical degenerate (point) intervals get similarity 0")
@pytest.mark.parametrize("name", ["jaccard", "dice", "bidirectional_min", "bidirectional_prod", "hedjazi"])
def test_identical_point_intervals_have_similarity_one(name):
    p = np.array([[3.0, 3.0]])
    assert SIMILARITY_FUNCTIONS[name](p, p) == pytest.approx(1.0)


# ---------------------------------------------------------------- step 4: preprocessing

@pytest.mark.xfail(strict=True, reason="4.1 feature columns are matched by substring ('Temp' matches 'MaxTemp_lower')")
def test_feature_column_matching_is_exact():
    df = pd.DataFrame({
        'MaxTemp_lower': [100.0, 200.0], 'MaxTemp_upper': [101.0, 201.0],
        'Temp_lower': [0.0, 10.0], 'Temp_upper': [1.0, 11.0],
    })
    out = quiet(MinMaxNormalizer().fit_transform, IntervalData(df))
    assert out.data['Temp_upper'].max() == pytest.approx(1.0)
    assert out.data['Temp_lower'].min() == pytest.approx(0.0)


@pytest.mark.xfail(strict=True, reason="4.2 rows are located by position but written by label")
def test_swap_with_non_default_index():
    df = pd.DataFrame({'a_lower': [2.0, 0.0, 5.0], 'a_upper': [1.0, 1.0, 6.0]}, index=[10, 11, 12])
    out = quiet(InvertedIntervalHandler().fix_inverted_intervals, IntervalData(df), action='swap')
    assert out.data.loc[10, 'a_lower'] == 1.0 and out.data.loc[10, 'a_upper'] == 2.0


@pytest.mark.xfail(strict=True, reason="4.4 mean imputation fills each bound independently and can invert intervals")
def test_fill_mean_keeps_intervals_valid():
    df = pd.DataFrame({'a_lower': [0.0, 1.0, 2.0, np.nan], 'a_upper': [10.0, 11.0, 12.0, 0.5]})
    out = quiet(MissingValueImputor().fix_missing_values, IntervalData(df), action='fill_mean')
    assert out.data.loc[3, 'a_lower'] <= out.data.loc[3, 'a_upper']
