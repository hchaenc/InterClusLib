import numpy as np
import pytest

from interClusLib.IntervalData import IntervalData
from interClusLib.clustering import IntervalSOM, IntervalKMeans
from interClusLib.clustering.IntervalSOM import weighted_median, grid_coordinates
from interClusLib.metric import distance_matrix


def blobs(seed=0, n=150, k=4, p=3):
    return IntervalData.make_interval_blobs(n_samples=n, n_clusters=k, n_dims=p, random_state=seed).get_intervals()


def manifold(seed=0, n=600):
    """Intervals driven by a uniform 2-D latent variable (u, v): a well-ordered map should follow it."""
    rng = np.random.RandomState(seed)
    u, v = rng.rand(n), rng.rand(n)
    mid = np.column_stack([u * 10, v * 10, (u + v) * 5])
    half = np.column_stack([0.5 + u, 0.5 + v, np.ones(n)]) * rng.uniform(0.8, 1.2, (n, 3))
    return np.stack([mid - half, mid + half], axis=2), np.column_stack([u, v])


def test_weighted_median_is_a_minimizer():
    rng = np.random.RandomState(0)
    for _ in range(100):
        n = rng.randint(1, 12)
        values = rng.randn(n, 2).round(1)
        weights = rng.rand(3, n) * (rng.rand(3, n) > 0.3) + 1e-9
        m = weighted_median(values, weights)
        for r in range(3):
            for j in range(2):
                cost = lambda x: (weights[r] * np.abs(values[:, j] - x)).sum()
                assert cost(m[r, j]) <= min(cost(x) for x in values[:, j]) + 1e-9


def test_grid_coordinates_neighbors_at_distance_one():
    for topology, n_neighbors_interior in (("rectangular", 4), ("hexagonal", 6)):
        c = grid_coordinates(5, 5, topology)
        d = np.sqrt(((c[:, None] - c[None]) ** 2).sum(-1))
        assert np.isclose(d, 1).sum(axis=1).max() == n_neighbors_interior
        assert d[~np.eye(25, dtype=bool)].min() == pytest.approx(1.0)
    with pytest.raises(ValueError):
        grid_coordinates(2, 2, "triangle")


@pytest.mark.parametrize("dist", ["euclidean", "manhattan", "hausdorff", "jaccard", "hedjazi"])
@pytest.mark.parametrize("normalize", [True, False])
def test_objective_never_increases_at_a_fixed_temperature(dist, normalize):
    X = blobs(seed=1)
    for init in ("pca", "random"):
        m = IntervalSOM(grid=(4, 5), distance_func=dist, init=init, normalize_kernel=normalize, random_state=0).fit(X)
        h = m.objective_history_
        for (t1, a), (t2, b) in zip(h, h[1:]):
            if t1 == t2:
                assert b <= a + 1e-9 * max(1.0, abs(a))
        np.testing.assert_array_equal(m.predict(X), m.labels_)


@pytest.mark.parametrize("dist", ["euclidean", "manhattan", "hausdorff"])
def test_small_temperature_reduces_to_kmeans(dist):
    """As T -> 0 the kernel is the identity: the SOM fixed points are the K-Means fixed points."""
    X = blobs(seed=2, n=120)
    som = IntervalSOM(grid=(1, 4), distance_func=dist, T_max=1e-3, T_min=1e-3, n_iter=1, max_inner=500,
                      init="random", random_state=3).fit(X)
    km = IntervalKMeans(n_clusters=4, distance_func=dist, random_state=0)
    labels, P = som.labels_, som.centroids_
    # SOM prototypes are optimal K-Means centers for the SOM partition (medians can tie: compare objectives)
    centers = np.array([km._compute_centroid(X[labels == j]) for j in range(4)])
    assert km._compute_objective(X, labels, P) == pytest.approx(km._compute_objective(X, labels, centers), rel=1e-12)
    np.testing.assert_array_equal(km._assign_clusters(X, P), labels)
    # and a K-Means solution is left unchanged by one SOM iteration at T -> 0
    km.fit(X)
    F = som._features(X, dist)
    W = som._batch_prototypes(F, km.labels_, np.eye(4))
    assert km._compute_objective(X, km.labels_, som._to_intervals(W, dist, 3)) == pytest.approx(km.objective_, rel=1e-12)
    np.testing.assert_array_equal(som._assign(som._batch_dissimilarities(F, W), np.eye(4))[0], km.labels_)


def test_medoid_prototypes_are_training_samples():
    X = blobs(seed=3)
    m = IntervalSOM(grid=(3, 3), distance_func="jaccard", random_state=0).fit(X)
    assert m.prototype_indices_.shape == (9,)
    np.testing.assert_array_equal(m.centroids_, X[m.prototype_indices_])
    with pytest.raises(ValueError):
        IntervalSOM(distance_func="jaccard", method="batch")
    forced = IntervalSOM(grid=(3, 3), distance_func="hausdorff", method="medoid", random_state=0).fit(X)
    assert forced.prototype_indices_ is not None


@pytest.mark.parametrize("dist,method,min_r2", [("euclidean", "auto", 0.97), ("manhattan", "auto", 0.97),
                                                 ("hausdorff", "auto", 0.97), ("hausdorff", "medoid", 0.95),
                                                 ("hedjazi", "medoid", 0.9)])
def test_map_follows_a_two_dimensional_latent_structure(dist, method, min_r2):
    X, latent = manifold(seed=0, n=500)
    m = IntervalSOM(grid=(8, 8), distance_func=dist, method=method, random_state=0).fit(X)
    occupied = m.hits_ > 0
    assert (~occupied).sum() <= 2
    mean_latent = np.array([latent[m.labels_ == j].mean(axis=0) for j in np.where(occupied)[0]])
    A = np.column_stack([m.coordinates_[occupied], np.ones(occupied.sum())])
    resid = mean_latent - A @ np.linalg.lstsq(A, mean_latent, rcond=None)[0]
    r2 = 1 - (resid ** 2).sum() / ((mean_latent - mean_latent.mean(axis=0)) ** 2).sum()
    assert r2 > min_r2


def test_unscaled_kernel_favors_border_nodes():
    """The reason for normalize_kernel=True: without it, median prototypes leave most nodes empty."""
    X, _ = manifold(seed=1, n=500)
    scaled = IntervalSOM(grid=(8, 8), distance_func="manhattan", T_min=0.5, random_state=0).fit(X)
    unscaled = IntervalSOM(grid=(8, 8), distance_func="manhattan", T_min=0.5, normalize_kernel=False,
                           random_state=0).fit(X)
    assert (scaled.hits_ == 0).sum() <= 2
    assert (unscaled.hits_ == 0).sum() > 20


def test_quality_measures_and_u_matrix():
    X = blobs(seed=4)
    m = IntervalSOM(grid=(3, 4), distance_func="hausdorff", topology="hexagonal", random_state=0).fit(X)
    d = distance_matrix(m.distance_function, X, m.centroids_, False)
    assert m.quantization_error_ == pytest.approx(d[np.arange(len(X)), m.labels_].mean())
    assert 0 <= m.topographic_error_ <= 1
    assert m.hits_.sum() == len(X) and m.n_clusters == 12
    u = m.u_matrix()
    assert u.shape == (12,) and np.all(u >= 0)
    D = distance_matrix(m.distance_function, m.centroids_, None, False)
    nb = m.neighbors()
    assert u[0] == pytest.approx(D[0, nb[0]].mean())
    assert len(m.temperatures_) == m.n_iter and np.all(np.diff(m.temperatures_) < 0)


def test_parameter_validation():
    for kw in (dict(grid=(1, 1)), dict(method="online"), dict(init="kmeans"), dict(T_min=0),
               dict(T_max=0.1, T_min=0.3), dict(topology="triangle")):
        with pytest.raises(ValueError):
            IntervalSOM(**kw)
    with pytest.raises(RuntimeError):
        IntervalSOM().predict(blobs())
    with pytest.raises(ValueError):
        IntervalSOM().fit(np.zeros((5, 2)))


def test_k_range_and_cluster_and_return():
    X = blobs(seed=5)
    som = IntervalSOM(distance_func="hausdorff", random_state=0)
    res = som.compute_metrics_for_k_range(X, min_clusters=2, max_clusters=4, metrics=["distortion", "silhouette"])
    assert set(res["distortion"]) == {2, 3, 4}
    labels, protos = som.cluster_and_return(X, 3)
    assert labels.shape == (len(X),) and protos.shape == (3, 3, 2)
