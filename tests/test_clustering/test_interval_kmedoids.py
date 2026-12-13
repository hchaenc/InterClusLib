import itertools
import warnings

import numpy as np
import pytest

from interClusLib.IntervalData import IntervalData
from interClusLib.clustering import IntervalKMedoids
from interClusLib.metric import distance_matrix, DISTANCE_FUNCTIONS, SIMILARITY_FUNCTIONS
from interClusLib.cluster_number_analysis import GapStatistic


def blobs(n=120, k=3, d=3, seed=0):
    return IntervalData.make_interval_blobs(n_samples=n, n_clusters=k, n_dims=d, random_state=seed).get_intervals()


def full_distances(X, name):
    sim = name in SIMILARITY_FUNCTIONS
    D = distance_matrix((SIMILARITY_FUNCTIONS if sim else DISTANCE_FUNCTIONS)[name], X, None, sim)
    np.fill_diagonal(D, 0.0)
    return (D + D.T) / 2


@pytest.mark.parametrize("name", ["hausdorff", "euclidean", "jaccard", "hedjazi"])
def test_pam_matches_brute_force_on_small_data(name):
    hits = 0
    for seed in range(8):
        X = blobs(n=12, k=3, d=2, seed=seed)
        D = full_distances(X, name)
        opt = min(D[:, list(c)].min(axis=1).sum() for c in itertools.combinations(range(12), 3))
        model = IntervalKMedoids(n_clusters=3, distance_func=name, n_init=3, random_state=seed).fit(X)
        assert model.inertia_ >= opt - 1e-9
        hits += model.inertia_ <= opt + 1e-9
    assert hits >= 7


@pytest.mark.parametrize("method", ["pam", "alternate"])
def test_fitted_attributes_are_consistent(method):
    X = blobs()
    m = IntervalKMedoids(n_clusters=3, distance_func="jaccard", method=method, random_state=0).fit(X)
    D = full_distances(X, "jaccard")
    np.testing.assert_array_equal(m.centroids_, X[m.medoid_indices_])
    np.testing.assert_array_equal(m.labels_[m.medoid_indices_], np.arange(3))
    np.testing.assert_array_equal(m.predict(X), m.labels_)
    assert m.inertia_ == pytest.approx(D[np.arange(len(X)), m.medoid_indices_[m.labels_]].sum())


def test_pam_is_at_least_as_good_as_alternate():
    for seed in range(5):
        X = blobs(seed=seed)
        alt = IntervalKMedoids(n_clusters=4, distance_func="hausdorff", method="alternate", random_state=seed).fit(X)
        pam = IntervalKMedoids(n_clusters=4, distance_func="hausdorff", method="pam", random_state=seed).fit(X)
        assert pam.inertia_ <= alt.inertia_ + 1e-9


def test_reproducible_and_custom_callable():
    X = blobs()
    a = IntervalKMedoids(n_clusters=3, random_state=5).fit(X)
    b = IntervalKMedoids(n_clusters=3, random_state=5).fit(X)
    np.testing.assert_array_equal(a.labels_, b.labels_)

    def l1_pairs_only(u, v):
        if np.ndim(u) != 2 or np.ndim(v) != 2:
            raise TypeError("pairs only")
        return float(np.abs(u - v).sum())

    custom = IntervalKMedoids(n_clusters=3, distance_func=l1_pairs_only, random_state=5).fit(X[:40])
    builtin = IntervalKMedoids(n_clusters=3, distance_func="manhattan", random_state=5).fit(X[:40])
    np.testing.assert_array_equal(custom.labels_, builtin.labels_)


def test_metrics_and_gap_statistic_integration():
    X = blobs(n=90)
    m = IntervalKMedoids(n_clusters=3, distance_func="hedjazi", random_state=0)
    res = m.compute_metrics_for_k_range(X, min_clusters=2, max_clusters=4, metrics=["distortion", "silhouette"])
    assert set(res["silhouette"]) == {2, 3, 4}
    labels, centers = m.cluster_and_return(X, 3)
    assert centers.shape == (3, 3, 2) and len(labels) == 90
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        k = GapStatistic(min_clusters=2, max_clusters=5, n_refs=3, random_state=0).evaluate(
            {k: 0 for k in range(2, 6)}, raw_data=X, cluster_func=IntervalKMedoids(distance_func="euclidean", random_state=0).cluster_and_return)
    assert 2 <= k <= 5


def test_invalid_arguments():
    with pytest.raises(ValueError):
        IntervalKMedoids(method="clara")
    with pytest.raises(ValueError):
        IntervalKMedoids(n_clusters=5).fit(blobs(n=4))
