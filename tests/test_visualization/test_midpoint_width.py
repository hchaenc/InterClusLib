import numpy as np
import pytest

from interClusLib import IntervalData
from interClusLib.clustering import IntervalKMeans
from interClusLib.visualization import IntervalMidpointWidth

X = IntervalData.make_interval_blobs(n_samples=90, n_clusters=3, n_dims=4, random_state=0).get_intervals()


def test_midpoint_width_points_are_midpoints_and_widths():
    km = IntervalKMeans(n_clusters=3, random_state=0).fit(X)
    fig, axes = IntervalMidpointWidth.visualize(X, centroids=km.centroids_, labels=km.labels_, feature_names=list("abcd"))
    assert len(axes) == 4
    pts = np.concatenate([c.get_offsets() for c in axes[1].collections[:3]])   # the 3 sample scatters
    expected = np.column_stack([X[:, 1].mean(axis=1), X[:, 1, 1] - X[:, 1, 0]])
    np.testing.assert_allclose(np.sort(pts, axis=0), np.sort(expected, axis=0))
    assert axes[1].get_xlabel() == "b midpoint"


def test_midpoint_width_options():
    fig, axes = IntervalMidpointWidth.visualize(X, features=[0, 2], max_samples_per_cluster=5,
                                                labels=np.repeat([0, 1, 2], 30), random_state=0)
    assert len(axes) == 2
    assert sum(len(c.get_offsets()) for c in axes[0].collections) == 15
    fig, axes = IntervalMidpointWidth.visualize(centroids=X[:3])
    assert len(axes) == 4
    with pytest.raises(ValueError):
        IntervalMidpointWidth.visualize()
