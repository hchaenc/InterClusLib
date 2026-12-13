import numpy as np
from interClusLib.metric import distance_matrix
from interClusLib.evaluation._utils import resolve_metric

def silhouette_samples(data, labels, metric, is_similarity=False, distances=None) -> np.ndarray:
    """
    Silhouette value of every sample (Rousseeuw, 1987).

    a(i) is the mean distance of sample i to the other members of its cluster, b(i) the smallest mean
    distance to the members of another cluster, and s(i) = (b - a) / max(a, b). A sample alone in its
    cluster gets s(i) = 0, as in scikit-learn.

    Parameters
    ----------
    data : np.ndarray of shape (N, n_dims, 2), or None if distances is given
    labels : np.ndarray of shape (N,)
    metric : str or callable
        Distance or similarity name, or a function (a, b) -> float. Similarities are used as 1 - similarity.
    is_similarity : bool, default=False
        Only for a custom callable metric.
    distances : np.ndarray of shape (N, N), optional
        A precomputed distance matrix; data and metric are then ignored.

    Returns
    -------
    np.ndarray of shape (N,), values in [-1, 1]. All zeros if there are fewer than 2 clusters.
    """
    labels = np.asarray(labels)
    if distances is None:
        if len(data) != len(labels):
            raise ValueError("data and labels must have the same length.")
        distance_func, is_sim = resolve_metric(metric, is_similarity)
        dist = distance_matrix(distance_func, data, None, is_sim)
    else:
        dist = np.array(distances, dtype=float)
        if dist.shape != (len(labels), len(labels)):
            raise ValueError(f"distances must have shape ({len(labels)}, {len(labels)}), got {dist.shape}")

    n_samples = len(labels)
    unique_labels = np.unique(labels)
    if len(unique_labels) <= 1 or n_samples <= 1:
        return np.zeros(n_samples)

    # Ensure diagonal is zero and matrix is symmetric
    np.fill_diagonal(dist, 0.0)
    dist = (dist + dist.T) / 2.0

    label_idx = np.searchsorted(unique_labels, labels)
    one_hot = np.zeros((n_samples, len(unique_labels)))
    one_hot[np.arange(n_samples), label_idx] = 1.0

    sums = dist @ one_hot                     # (n_samples, n_clusters): summed distance to each cluster
    sizes = one_hot.sum(axis=0)               # (n_clusters,)
    own_size = sizes[label_idx]

    # The diagonal is zero, so the own-cluster sum already excludes the sample itself
    a = sums[np.arange(n_samples), label_idx] / np.maximum(own_size - 1, 1)

    mean_to_cluster = sums / sizes
    mean_to_cluster[np.arange(n_samples), label_idx] = np.inf
    b = mean_to_cluster.min(axis=1)

    max_ab = np.maximum(a, b)
    values = np.divide(b - a, max_ab, out=np.zeros(n_samples), where=max_ab > 1e-15)
    values[own_size == 1] = 0.0
    return values


def silhouette_score(data, labels, metric, centers=None, is_similarity=False) -> float:
    """
    Mean silhouette value over all samples (see silhouette_samples).

    Parameters
    ----------
    data : np.ndarray
        Shape (N, d, 2) interval data.
    labels : np.ndarray
        Shape (N,). The cluster label for each sample.
    metric : str or callable
        Distance/similarity function name, or a function (a, b) -> float.
    is_similarity : bool, default=False
        Only for a custom callable metric: True if it returns a similarity (used as 1 - similarity).
    centers : np.ndarray, optional
        Not used; accepted so that all evaluation indices share one signature.

    Returns
    -------
    float
        In [-1, 1]; 0 if there is only one cluster. Larger is better.
    """
    if len(data) != len(labels):
        raise ValueError("data and labels must have the same length.")
    if len(np.unique(labels)) <= 1 or len(data) <= 1:
        return 0.0
    return float(np.mean(silhouette_samples(data, labels, metric, is_similarity)))
