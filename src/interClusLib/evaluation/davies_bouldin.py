import numpy as np
from interClusLib.metric import distance_matrix
from interClusLib.metric import resolve_metric
from interClusLib.evaluation._utils import align_centers

def davies_bouldin_index(
        data: np.ndarray,
        labels: np.ndarray,
        centers: np.ndarray,
        metric,
        is_similarity: bool = False) -> float:
    """
    Compute the Davies-Bouldin Index for a clustering solution with vectorized distance calculations.

    Parameters
    ----------
    data : np.ndarray
        Shape (N, ...) dataset. E.g. for interval data, (N, n_dims, 2).
    labels : np.ndarray
        Shape (N,). The cluster label for each sample.
    centers : np.ndarray
        Shape (k, ...). The center (prototype) of each cluster.
        For interval data, might be shape (k, n_dims, 2).
    metric : str or callable
        Distance/similarity function name or callable.
    is_similarity : bool, default=False
        Only for a custom callable metric: True if it returns a similarity (used as 1 - similarity).

    Returns
    -------
    float
        The Davies-Bouldin Index. Smaller => better cluster separation.

    Example
    -------
    # Suppose we used IntervalKMeans => got labels, centers, etc.
    # data shape: (N, n_dims, 2)
    dbi = davies_bouldin_index(data, labels, centers, metric='euclidean')
    print("Davies-Bouldin =", dbi)
    """
    # Get distance function
    distance_func, is_sim = resolve_metric(metric, is_similarity)

    # centers[c] belongs to label c; relabel to 0..k-1 so unused labels cannot shift the pairing
    data = np.asarray(data, dtype=np.float64)
    labels, centers = align_centers(labels, centers)
    k = len(centers)

    if k < 2:
        return 0.0

    # S_i: mean distance of the samples of cluster i to its center
    to_own_center = distance_matrix(distance_func, data, centers, is_sim)[np.arange(len(data)), labels]
    scatter = np.bincount(labels, weights=to_own_center, minlength=k) / np.bincount(labels, minlength=k)

    # R_ij = (S_i + S_j) / d(c_i, c_j); pairs of coinciding centers are skipped
    center_dist = distance_matrix(distance_func, centers, centers, is_sim)
    valid = (np.abs(center_dist) >= 1e-15) & ~np.eye(k, dtype=bool)
    ratios = np.full((k, k), -np.inf)
    ratios[valid] = ((scatter[:, None] + scatter[None, :])[valid]) / center_dist[valid]

    # Average, over clusters that have at least one valid pair, of the worst-case ratio
    worst = ratios.max(axis=1)
    has_valid = valid.any(axis=1)
    if not has_valid.any():
        return 0.0
    return float(np.mean(worst[has_valid]))
