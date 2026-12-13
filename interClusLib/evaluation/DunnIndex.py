import numpy as np
from interClusLib.metric import distance_matrix
from interClusLib.evaluation._utils import resolve_metric

def dunn_index(data: np.ndarray,
                labels: np.ndarray,
                metric, centers=None, is_similarity: bool = False) -> float:
    """
    Computes the Dunn Index for clustering with vectorized distance calculations.
    
    Parameters
    ----------
    data : np.ndarray
        Shape (N, ...) dataset. For interval data, could be (N, n_dims, 2).
        For normal numeric data, (N,d).
    labels : np.ndarray
        Shape (N,). Each sample's cluster label.
    metric : str or callable
        Distance/similarity function name or callable.
    is_similarity : bool, default=False
        Only for a custom callable metric: True if it returns a similarity (used as 1 - similarity).
    centers : np.ndarray, optional
        Cluster centers (not used in Dunn but kept for compatibility).
    
    Returns
    -------
    dunn_value : float
        Dunn index. Larger => better separation between clusters & small intracluster diameter.
        If any cluster has <2 points, that cluster's diameter = 0.
        If a cluster is empty, it's skipped in the min inter-cluster distance loop.

    Example
    -------
        # Suppose you used IntervalKMeans => got labels
        # and have data shape (N, n_dims,2)
        dunn = dunn_index(data, labels, metric='euclidean')
        print("Dunn Index =", dunn)
    """
    if len(data) != len(labels):
        raise ValueError("data and labels must have same length.")
    
    # Get distance function
    distance_func, is_sim = resolve_metric(metric, is_similarity)

    data = np.asarray(data, dtype=np.float64)
    unique_labels, label_idx = np.unique(labels, return_inverse=True)
    k = len(unique_labels)
    if k < 2:
        return 0.0

    dist = distance_matrix(distance_func, data, None, is_sim)
    np.fill_diagonal(dist, 0.0)
    dist = (dist + dist.T) / 2.0

    members = [np.where(label_idx == c)[0] for c in range(k)]

    # Largest within-cluster distance (diameter) over all clusters
    max_diam = max(dist[np.ix_(m, m)].max() if len(m) > 1 else 0.0 for m in members)

    # Smallest distance between two samples of different clusters
    same_cluster = label_idx[:, None] == label_idx[None, :]
    min_inter = float(dist[~same_cluster].min())

    if max_diam < 1e-15:
        return float('inf') if min_inter > 0 else 0.0
    return min_inter / max_diam
