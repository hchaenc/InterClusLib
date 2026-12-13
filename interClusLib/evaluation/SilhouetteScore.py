import numpy as np
from interClusLib.metric import distance_matrix
from interClusLib.evaluation._utils import resolve_metric

def silhouette_score(data, labels, metric, centers=None, is_similarity=False) -> float:
    """
    Computes the silhouette score for a given clustering solution with vectorized distance calculations.

    Parameters
    ----------
    data : np.ndarray
        Shape (N, ...) data array. E.g. for interval data, (N, d, 2).
        If it's standard numeric data, shape (N, d).
    labels : np.ndarray
        Shape (N,). The cluster label for each sample.
    metric : str or callable
        Distance/similarity function name, or a function (a, b) -> float.
    is_similarity : bool, default=False
        Only for a custom callable metric: True if it returns a similarity (used as 1 - similarity).
    centers : np.ndarray, optional
        Cluster centers (not used in silhouette but kept for compatibility).

    Returns
    -------
    float
        The silhouette score in [-1, 1]. Usually > 0 indicates a reasonable 
        structure, closer to 1 is better.

    Example
    -------
        # Suppose you used an Interval K-Means or hierarchical clustering 
        # giving you 'labels' for data. Then:
        score = silhouette_score(data, labels, metric='euclidean')
        print("Silhouette:", score)
    """
    if len(data) != len(labels):
        raise ValueError("data and labels must have the same length.")

    n_samples = len(data)
    
    # Handle trivial cases
    unique_labels = np.unique(labels)
    n_clusters = len(unique_labels)
    
    if n_clusters <= 1:
        return 0.0  # Only one cluster
    
    if n_samples <= 1:
        return 0.0  # Only one sample

    # Get distance function
    distance_func, is_sim = resolve_metric(metric, is_similarity)

    # a(i) is the mean distance to the *other* members of i's cluster, b(i) the smallest mean distance
    # to another cluster, s(i) = (b - a) / max(a, b), and s(i) = 0 for a sample alone in its cluster
    # (Rousseeuw, 1987; same convention as scikit-learn).
    dist = distance_matrix(distance_func, data, None, is_sim)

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
    silhouette_vals = np.divide(b - a, max_ab, out=np.zeros(n_samples), where=max_ab > 1e-15)
    silhouette_vals[own_size == 1] = 0.0

    return float(np.mean(silhouette_vals))
