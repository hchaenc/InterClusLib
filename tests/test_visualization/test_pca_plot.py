import numpy as np
import pytest

from interClusLib import IntervalData
from interClusLib.clustering import IntervalKMeans
from interClusLib.decomposition import IntervalPCA
from interClusLib.visualization import IntervalPCAPlot

X = IntervalData.make_interval_blobs(n_samples=90, n_clusters=3, n_dims=4, random_state=0).get_intervals()


def test_interval_pca_plot_draws_projected_rectangles():
    km = IntervalKMeans(n_clusters=3, random_state=0).fit(X)
    fig, axes, pca = IntervalPCAPlot.visualize(X, km.labels_, centroids=km.centroids_, method="vertices",
                                               feature_names=list("abcd"))
    assert len(axes) == 2
    rects = axes[0].collections[0].get_paths()
    T = pca.transform(X)[:, :2]
    ext = rects[0].get_extents()
    assert (ext.x0, ext.x1, ext.y0, ext.y1) == pytest.approx((T[0, 0, 0], T[0, 0, 1], T[0, 1, 0], T[0, 1, 1]))
    assert [t.get_text() for t in axes[1].texts if t.get_text()] == list("abcd")
    assert axes[0].get_xlabel().startswith("PC1")
    fig, axes, _ = IntervalPCAPlot.visualize(X, pca=IntervalPCA(3).fit(X), components=(1, 2),
                                             correlation_circle=False, max_samples_per_cluster=5,
                                             labels=np.repeat([0, 1, 2], 30), random_state=0)
    assert len(axes) == 1 and len(axes[0].collections[0].get_paths()) == 15
    with pytest.raises(ValueError):
        IntervalPCAPlot.visualize(X, pca=IntervalPCA(2).fit(X), components=(0, 2))
