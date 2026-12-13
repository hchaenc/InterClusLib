import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from interClusLib.IntervalData import IntervalData
from interClusLib.clustering import IntervalFuzzyCMeans, IntervalKMeans
from interClusLib.visualization import IntervalMidpointWidth, FuzzyMembershipPlot

X = IntervalData.make_interval_blobs(n_samples=90, n_clusters=3, n_dims=4, random_state=0).get_intervals()


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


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


def test_membership_plot_from_model_and_matrix():
    fcm = IntervalFuzzyCMeans(n_clusters=3, random_state=0).fit(X)
    fig, ax, order = FuzzyMembershipPlot.visualize(fcm, threshold=0.9)
    assert sorted(order) == list(range(len(X)))
    crisp = fcm.U.argmax(axis=1)[order]
    assert np.all(np.diff(crisp) >= 0)                      # grouped by crisp cluster
    n_ambiguous = int((fcm.U.max(axis=1) < 0.9).sum())
    assert f"{n_ambiguous} of {len(X)}" in ax.get_title()

    U = np.array([[0.9, 0.1], [0.5, 0.5], [0.2, 0.8]])
    fig, ax, order = FuzzyMembershipPlot.visualize(U, threshold=None)
    np.testing.assert_array_equal(order, [0, 1, 2])
    with pytest.raises(ValueError):
        FuzzyMembershipPlot.visualize(np.ones(3))
