import numpy as np
import pytest

from interClusLib import IntervalData
from interClusLib.clustering import IntervalSOM
from interClusLib.visualization import IntervalSOMPlot

X = IntervalData.make_interval_blobs(n_samples=90, n_clusters=3, n_dims=4, random_state=0).get_intervals()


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
