import numpy as np
import pytest

from interClusLib import IntervalData
from interClusLib.clustering import IntervalKMeans
from interClusLib.visualization import DistanceEmbeddingPlot

X = IntervalData.make_interval_blobs(n_samples=90, n_clusters=3, n_dims=4, random_state=0).get_intervals()


@pytest.mark.parametrize("method", ["classical", "smacof", "tsne"])
def test_distance_embedding_plot(method):
    km = IntervalKMeans(n_clusters=3, distance_func="hausdorff", random_state=0).fit(X)
    fig, ax, coords, info = DistanceEmbeddingPlot.visualize(model=km, method=method, random_state=0)
    assert coords.shape == (len(X), 2) and info["method"] == method
    pts = np.concatenate([c.get_offsets() for c in ax.collections])
    np.testing.assert_allclose(np.sort(pts, axis=0), np.sort(coords, axis=0))
    assert "trustworthiness" in ax.get_title()
    assert ("stress-1" in ax.get_title()) == (method != "tsne")
    fig, ax, c2, info = DistanceEmbeddingPlot.visualize(coords=coords, labels=km.labels_)
    np.testing.assert_array_equal(c2, coords)
