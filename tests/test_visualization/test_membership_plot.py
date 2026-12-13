import numpy as np
import pytest

from interClusLib import IntervalData
from interClusLib.clustering import IntervalFuzzyCMeans
from interClusLib.visualization import FuzzyMembershipPlot

X = IntervalData.make_interval_blobs(n_samples=90, n_clusters=3, n_dims=4, random_state=0).get_intervals()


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
