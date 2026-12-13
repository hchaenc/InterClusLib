import numpy as np
import pytest
from sklearn.metrics import silhouette_samples as sk_silhouette_samples

from interClusLib.IntervalData import IntervalData
from interClusLib.evaluation import silhouette_samples, silhouette_score
from interClusLib.metric import distance_matrix, DISTANCE_FUNCTIONS, SIMILARITY_FUNCTIONS

X = IntervalData.make_interval_blobs(n_samples=90, n_clusters=3, n_dims=3, random_state=0).get_intervals()
LABELS = np.random.RandomState(0).randint(0, 3, len(X))


@pytest.mark.parametrize("name", list(DISTANCE_FUNCTIONS) + list(SIMILARITY_FUNCTIONS))
def test_matches_scikit_learn_on_the_same_distance_matrix(name):
    is_sim = name in SIMILARITY_FUNCTIONS
    D = distance_matrix((SIMILARITY_FUNCTIONS if is_sim else DISTANCE_FUNCTIONS)[name], X, None, is_sim)
    np.fill_diagonal(D, 0.0)
    D = (D + D.T) / 2
    expected = sk_silhouette_samples(D, LABELS, metric="precomputed")
    np.testing.assert_allclose(silhouette_samples(X, LABELS, name), expected, atol=1e-12)
    np.testing.assert_allclose(silhouette_samples(None, LABELS, None, distances=D), expected, atol=1e-12)
    assert silhouette_score(X, LABELS, name) == pytest.approx(expected.mean())


def test_edge_cases():
    assert np.all(silhouette_samples(X, np.zeros(len(X)), "euclidean") == 0)
    labels = np.r_[np.zeros(len(X) - 1, int), 1]                 # a singleton cluster gets 0
    assert silhouette_samples(X, labels, "euclidean")[-1] == 0
    with pytest.raises(ValueError):
        silhouette_samples(X, LABELS[:-1], "euclidean")
    with pytest.raises(ValueError):
        silhouette_samples(None, LABELS, None, distances=np.zeros((3, 3)))
