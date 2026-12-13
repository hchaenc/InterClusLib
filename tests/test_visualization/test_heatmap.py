import numpy as np
import pytest

from interClusLib.visualization import HeatMap


def test_heatmap_orders_by_label_and_outlines_clusters():
    labels = np.array([1, 0, 1, 0, 2])
    M = np.arange(25, dtype=float).reshape(5, 5)
    fig, ax, order = HeatMap.visualize(M, labels=labels, annot=True)
    assert order.tolist() == [1, 3, 0, 2, 4]
    np.testing.assert_array_equal(ax.images[0].get_array(), M[order][:, order])
    assert len(ax.patches) == 3 and len(ax.texts) == 25


def test_heatmap_plain_and_errors():
    fig, ax, order = HeatMap.visualize(np.eye(3), cbar=False, title="t")
    assert order.tolist() == [0, 1, 2] and ax.get_title() == "t"
    with pytest.raises(ValueError):
        HeatMap.visualize(np.zeros(3))
    with pytest.raises(ValueError):
        HeatMap.visualize(np.eye(3), labels=[0, 1])
    with pytest.warns(DeprecationWarning):
        HeatMap.draw_heat_map(np.eye(3))
