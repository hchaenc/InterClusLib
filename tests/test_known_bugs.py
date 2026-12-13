"""
Regression tests for known bugs that are scheduled to be fixed (steps 3 and 4 of the cleanup plan).

Tests for bugs that are not fixed yet are marked ``xfail(strict=True)``: they fail today, which keeps
the suite green. When a bug is fixed the test starts passing, strict mode turns that into a failure,
and the ``xfail`` marker should then be removed so the test guards against the bug coming back.
Steps 3 (algorithms) and 4 (preprocessing) are fixed.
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


# ---------------------------------------------------------------- step 3: algorithms (fixed)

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


def test_gap_statistic_requires_raw_data():
    with pytest.raises((ValueError, TypeError)):
        quiet(GapStatistic(2, 8).evaluate, {k: 100.0 / k for k in range(2, 9)})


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


def test_silhouette_matches_sklearn_with_duplicates():
    from sklearn.metrics import silhouette_score as sk_silhouette
    x = np.array([[[0, 1]], [[0, 1]], [[0, 3]], [[9, 10]], [[9.5, 10.5]]], dtype=float)
    labels = np.array([0, 0, 0, 1, 1])
    ours = silhouette_score(x, labels, 'manhattan')
    ref = sk_silhouette(x.reshape(len(x), -1), labels, metric='manhattan')
    assert ours == pytest.approx(ref)


def test_elbow_is_scale_invariant():
    base = {k: 1.0 / k + 0.02 * k for k in range(2, 11)}
    picks = {ElbowMethod(2, 10).evaluate({k: v * s for k, v in base.items()}) for s in (1, 1e3, 1e6)}
    assert len(picks) == 1


@pytest.mark.parametrize("index_func", [davies_bouldin_index, calinski_harabasz_index])
def test_db_ch_handle_unused_label(index_func):
    x = np.array([[[0, 1]], [[0.2, 1.2]], [[10, 11]], [[10.2, 11.2]]], dtype=float)
    centers = np.array([[[0.1, 1.1]], [[100, 101]], [[10.1, 11.1]]])
    with_gap = index_func(x, np.array([0, 0, 2, 2]), centers, 'euclidean')
    compact = index_func(x, np.array([0, 0, 1, 1]), centers[[0, 2]], 'euclidean')
    assert with_gap == pytest.approx(compact)


def test_evaluation_accepts_custom_similarity():
    X = blobs(n=60, d=2)
    labels = np.arange(60) % 3
    jaccard = SIMILARITY_FUNCTIONS['jaccard']
    custom = silhouette_score(X, labels, lambda a, b: jaccard(a, b), is_similarity=True)
    assert custom == pytest.approx(silhouette_score(X, labels, 'jaccard'))


def test_agglomerative_metrics_use_given_intervals():
    A, B = blobs(n=60, d=2, seed=1), blobs(n=60, d=2, seed=7)
    fitted = IntervalAgglomerativeClustering(n_clusters=3, compute_full_tree=True)
    quiet(fitted.fit, A)
    reused = quiet(fitted.compute_metrics_for_k_range, B, 2, 4, metrics=['silhouette'])
    fresh = quiet(IntervalAgglomerativeClustering(n_clusters=3).compute_metrics_for_k_range, B, 2, 4, metrics=['silhouette'])
    assert reused['silhouette'] == pytest.approx(fresh['silhouette'])


def test_fcm_does_not_touch_global_rng():
    np.random.seed(123)
    expected = np.random.rand()
    np.random.seed(123)
    IntervalFuzzyCMeans(n_clusters=2, random_state=0)
    assert np.random.rand() == expected


@pytest.mark.parametrize("name", ["jaccard", "dice", "bidirectional_min", "bidirectional_prod", "hedjazi"])
def test_identical_point_intervals_have_similarity_one(name):
    p = np.array([[3.0, 3.0]])
    assert SIMILARITY_FUNCTIONS[name](p, p) == pytest.approx(1.0)


# ---------------------------------------------------------------- step 4: preprocessing (fixed)

def test_feature_column_matching_is_exact():
    df = pd.DataFrame({
        'MaxTemp_lower': [100.0, 200.0], 'MaxTemp_upper': [101.0, 201.0],
        'Temp_lower': [0.0, 10.0], 'Temp_upper': [1.0, 11.0],
    })
    out = quiet(MinMaxNormalizer().fit_transform, IntervalData(df))
    assert out.data['Temp_upper'].max() == pytest.approx(1.0)
    assert out.data['Temp_lower'].min() == pytest.approx(0.0)


def test_swap_with_non_default_index():
    df = pd.DataFrame({'a_lower': [2.0, 0.0, 5.0], 'a_upper': [1.0, 1.0, 6.0]}, index=[10, 11, 12])
    out = quiet(InvertedIntervalHandler().fix_inverted_intervals, IntervalData(df), action='swap')
    assert out.data.loc[10, 'a_lower'] == 1.0 and out.data.loc[10, 'a_upper'] == 2.0


def test_fill_mean_keeps_intervals_valid():
    df = pd.DataFrame({'a_lower': [0.0, 1.0, 2.0, np.nan], 'a_upper': [10.0, 11.0, 12.0, 0.5]})
    out = quiet(MissingValueImputor().fix_missing_values, IntervalData(df), action='fill_mean')
    assert out.data.loc[3, 'a_lower'] <= out.data.loc[3, 'a_upper']


# ---------------------------------------------------------------- step 7: messages
def test_progress_messages_go_to_logging_not_stdout(capsys, caplog):
    import logging
    from interClusLib.clustering import IntervalFuzzyCMeans
    with caplog.at_level(logging.INFO, logger="interClusLib"):
        IntervalFuzzyCMeans(n_clusters=2, random_state=0).fit(blobs(n=60, k=2))
    assert capsys.readouterr().out == ""
    assert any("Converged" in r.getMessage() or "Final objective" in r.getMessage() for r in caplog.records)


def test_metric_errors_are_warnings(monkeypatch):
    from interClusLib.clustering import IntervalKMeans
    from interClusLib.evaluation import EVALUATION

    def broken(**kwargs):
        raise RuntimeError("boom")

    monkeypatch.setitem(EVALUATION, "silhouette", broken)
    with pytest.warns(UserWarning, match="Error calculating silhouette"):
        res = IntervalKMeans(n_init=1, random_state=0).compute_metrics_for_k_range(
            blobs(n=60), min_clusters=2, max_clusters=2, metrics=["silhouette", "distortion"])
    assert 2 in res["distortion"] and 2 not in res["silhouette"]


# ---------------------------------------------------------------- exact K-Means centers
@pytest.mark.parametrize("name", ["hausdorff", "manhattan"])
def test_median_centers_never_increase_objective(name):
    from interClusLib.clustering import IntervalKMeans
    for seed in range(5):
        X = blobs(n=120, k=4, seed=seed)
        m = IntervalKMeans(n_clusters=4, n_init=1, distance_func=name, random_state=seed)
        assert m._center_kind == "median"
        C = m._init_centroids(X)
        prev = np.inf
        for _ in range(20):
            lab = m._assign_clusters(X, C)
            obj = m._compute_objective(X, lab, C)
            assert obj <= prev + 1e-9
            prev = obj
            C = np.stack([m._compute_centroid(X[lab == j]) if (lab == j).any() else C[j] for j in range(4)])


def test_median_center_formulas():
    from interClusLib.clustering import IntervalKMeans
    X = np.array([[[0.0, 2.0]], [[1.0, 5.0]], [[10.0, 11.0]]])
    haus = IntervalKMeans(n_clusters=1, distance_func="hausdorff")._compute_centroid(X)
    np.testing.assert_allclose(haus, [[3.0 - 1.0, 3.0 + 1.0]])     # median midpoint 3, median half-width 1
    manh = IntervalKMeans(n_clusters=1, distance_func="manhattan")._compute_centroid(X)
    np.testing.assert_allclose(manh, [[1.0, 5.0]])                 # median lower, median upper
    mean = IntervalKMeans(n_clusters=1, distance_func="hausdorff", center="mean")._compute_centroid(X)
    np.testing.assert_allclose(mean, X.mean(axis=0))


def test_kmeans_labels_match_final_centroids():
    from interClusLib.clustering import IntervalKMeans
    for seed in range(5):
        X = blobs(n=150, k=4, seed=seed)
        m = IntervalKMeans(n_clusters=4, distance_func="jaccard", random_state=seed).fit(X)
        np.testing.assert_array_equal(m.predict(X), m.labels_)
