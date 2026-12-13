import numpy as np
import pytest

from interClusLib import IntervalData
from interClusLib.clustering import IntervalKMeans
from interClusLib.evaluation import silhouette_samples
from interClusLib.visualization import SilhouettePlot

X = IntervalData.make_interval_blobs(n_samples=90, n_clusters=3, n_dims=4, random_state=0).get_intervals()


def test_silhouette_plot_bars_and_mean():
    km = IntervalKMeans(n_clusters=3, distance_func="hausdorff", random_state=0).fit(X)
    fig, ax, values = SilhouettePlot.visualize(model=km)
    np.testing.assert_allclose(values, silhouette_samples(X, km.labels_, "hausdorff"))
    assert len(ax.collections) == 3                               # one filled band per cluster
    mean_line = [l for l in ax.get_lines() if l.get_linestyle() == "--"][0]
    assert mean_line.get_xdata()[0] == pytest.approx(values.mean())
    assert "hausdorff" in ax.get_title()
    # an explicit metric overrides the model's
    fig, ax, v2 = SilhouettePlot.visualize(model=km, metric="euclidean")
    np.testing.assert_allclose(v2, silhouette_samples(X, km.labels_, "euclidean"))
    fig, ax, v3 = SilhouettePlot.visualize(X, km.labels_, max_samples=40, random_state=0)
    assert len(v3) == 40
    with pytest.raises(ValueError):
        SilhouettePlot.visualize(X)
