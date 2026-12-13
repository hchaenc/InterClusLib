import warnings

import numpy as np
import pytest
from sklearn.metrics import adjusted_rand_score

from interClusLib.IntervalData import IntervalData
from interClusLib.clustering import IntervalSpectralClustering, IntervalKMeans
from interClusLib.metric import DISTANCE_FUNCTIONS, SIMILARITY_FUNCTIONS


def rings(seed=0, n=150):
    """Interval midpoints on two concentric rings: not separable by K-Means."""
    rng = np.random.RandomState(seed)
    t = rng.uniform(0, 2 * np.pi, 2 * n)
    r = np.r_[np.full(n, 1.0), np.full(n, 3.0)] + rng.randn(2 * n) * 0.12
    mid = np.c_[r * np.cos(t), r * np.sin(t)]
    half = rng.uniform(0.05, 0.25, (2 * n, 2))
    return np.stack([mid - half, mid + half], -1), np.r_[np.zeros(n), np.ones(n)]


def test_affinity_definitions():
    X = IntervalData.make_interval_blobs(n_samples=40, n_clusters=2, n_dims=3, random_state=0).get_intervals()
    d = DISTANCE_FUNCTIONS["hausdorff"](X, X)
    s = np.sort(d, axis=1)[:, 7]
    W = IntervalSpectralClustering(distance_func="hausdorff").compute_affinity(X)
    expected = np.exp(-d ** 2 / (s[:, None] * s[None, :]))
    np.fill_diagonal(expected, 1.0)
    np.testing.assert_allclose(W, expected)

    W = IntervalSpectralClustering(distance_func="hausdorff", gamma=0.5).compute_affinity(X)
    expected = np.exp(-0.5 * d ** 2)
    np.fill_diagonal(expected, 1.0)
    np.testing.assert_allclose(W, expected)

    W = IntervalSpectralClustering(distance_func="hedjazi").compute_affinity(X)
    expected = SIMILARITY_FUNCTIONS["hedjazi"](X, X)
    np.fill_diagonal(expected, 1.0)
    np.testing.assert_allclose(W, expected)


def test_separates_rings_where_kmeans_fails():
    X, y = rings()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        spectral = IntervalSpectralClustering(n_clusters=2, distance_func="hausdorff", random_state=0).fit(X)
    kmeans = IntervalKMeans(n_clusters=2, random_state=0).fit(X)
    assert adjusted_rand_score(y, spectral.labels_) > 0.95
    assert adjusted_rand_score(y, kmeans.labels_) < 0.1


@pytest.mark.parametrize("name", ["hausdorff", "hedjazi", "euclidean"])
def test_recovers_blobs(name):
    X = IntervalData.make_interval_blobs(n_samples=200, n_clusters=4, n_dims=3, random_state=1).get_intervals()
    ref = IntervalKMeans(n_clusters=4, random_state=0).fit(X).labels_
    m = IntervalSpectralClustering(n_clusters=4, distance_func=name, random_state=0).fit(X)
    assert adjusted_rand_score(ref, m.labels_) > 0.9
    for c in range(4):
        np.testing.assert_allclose(m.centroids_[c], X[m.labels_ == c].mean(axis=0))


def test_reproducible_metrics_and_validation():
    X = IntervalData.make_interval_blobs(n_samples=90, n_clusters=3, n_dims=3, random_state=2).get_intervals()
    a = IntervalSpectralClustering(n_clusters=3, random_state=4).fit(X).labels_
    b = IntervalSpectralClustering(n_clusters=3, random_state=4).fit(X).labels_
    np.testing.assert_array_equal(a, b)
    res = IntervalSpectralClustering(random_state=0).compute_metrics_for_k_range(
        X, min_clusters=2, max_clusters=4, metrics=["silhouette"])
    assert set(res["silhouette"]) == {2, 3, 4}
    assert IntervalSpectralClustering(random_state=0).cluster_and_return(X, 3)[1].shape == (3, 3, 2)
    with pytest.raises(ValueError):
        IntervalSpectralClustering(gamma=-1)
    with pytest.raises(ValueError):
        IntervalSpectralClustering(distance_func=lambda a, b: np.full(np.shape(a)[:1] + np.shape(b)[:1], 2.0),
                                   is_similarity=True).compute_affinity(X)
