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


# ------------------------------------------------------------------ SOM plots
from interClusLib.clustering import IntervalSOM
from interClusLib.visualization import IntervalSOMPlot


@pytest.mark.parametrize("topology", ["rectangular", "hexagonal"])
def test_som_u_matrix_cells_and_hits(topology):
    som = IntervalSOM(grid=(3, 4), distance_func="hausdorff", topology=topology, random_state=0).fit(X)
    fig, ax = IntervalSOMPlot.u_matrix(som)
    cells = ax.collections[0]
    assert len(cells.get_paths()) == 12
    np.testing.assert_allclose(cells.get_array(), som.u_matrix())
    assert sorted(int(t.get_text()) for t in ax.texts) == sorted(int(h) for h in som.hits_ if h)
    fig, ax = IntervalSOMPlot.u_matrix(som, show_hits=False)
    assert not ax.texts


def test_som_prototype_bars_match_prototypes():
    som = IntervalSOM(grid=(2, 3), distance_func="euclidean", random_state=0).fit(X)
    fig, ax = IntervalSOMPlot.prototypes(som, features=[0, 2], feature_names=list("abcd"), background="hits")
    bars = ax.collections[1].get_paths()
    assert len(bars) == 6 * 2
    lo, hi = X[..., 0].min(axis=0), X[..., 1].max(axis=0)
    # first bar: node 0, feature 0; its width is the scaled prototype width times the cell width 0.8
    width = bars[0].get_extents().width
    expected = 0.8 * (som.centroids_[0, 0, 1] - som.centroids_[0, 0, 0]) / (hi[0] - lo[0])
    assert width == pytest.approx(max(expected, 0.01), rel=1e-6)
    assert "a  [" in ax.texts[0].get_text() and "c  [" in ax.texts[0].get_text()
    with pytest.raises(ValueError):
        IntervalSOMPlot.prototypes(som, background="pca")
    with pytest.raises(ValueError):
        IntervalSOMPlot.visualize(som, kind="hitmap")
    with pytest.raises(ValueError):
        IntervalSOMPlot.u_matrix(IntervalSOM())
    fig, ax = IntervalSOMPlot.visualize(som, kind="prototypes", legend=False, background=None)
    assert not ax.texts
