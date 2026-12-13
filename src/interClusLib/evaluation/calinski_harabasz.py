import numpy as np
from interClusLib.metric import distance_matrix
from interClusLib.metric import resolve_metric
from interClusLib.evaluation._utils import align_centers

def calinski_harabasz_index(
        data: np.ndarray,
        labels: np.ndarray,
        centers: np.ndarray,
        metric,
        is_similarity: bool = False,
    ) -> float:
    """
    Compute the Calinski-Harabasz (CH) Index for a given clustering with vectorized distance calculations.

    Parameters
    ----------
    data : np.ndarray
        Shape (N, ...). For interval data => (N, n_dims,2).
    labels : np.ndarray
        Shape (N,). The cluster label for each sample.
    centers : np.ndarray
        Shape (k, ...). The cluster centers (for numeric data or intervals).
        E.g. for interval data => shape(k, n_dims,2).
    metric : str or callable
        Distance/similarity function name or callable.
    is_similarity : bool, default=False
        Only for a custom callable metric: True if it returns a similarity (used as 1 - similarity).

    Returns
    -------
    float
        The Calinski-Harabasz index. Larger => better cluster separation.
        If only one cluster or other degenerate cases => returns 0.

    Notes
    -----
    CH = (B / (k - 1)) / (W / (n - k)),
        where B is "between-cluster scatter", W is "within-cluster scatter".
    For data shape => (N, d,2) in interval scenario:
        B = sum_c( n_c * dist^2(centroid_c, centroid_global) )
        W = sum_c sum_{x in c}( dist^2(x, centroid_c) )

    'centroid_global' = average of all data => shape(d,2). 
    'centroid_c' is from 'centers[c]'.
    """
    # Check shapes
    if len(data) != len(labels):
        raise ValueError("data and labels must have the same length.")

    # Get distance function
    distance_func, is_sim = resolve_metric(metric, is_similarity)

    # Basic definitions
    data = np.asarray(data, dtype=np.float64)
    n_samples = len(data)
    # centers[c] belongs to label c; relabel to 0..k-1 so unused labels cannot shift the pairing
    labels, centers = align_centers(labels, centers)
    k = len(centers)

    if k < 2 or n_samples == k:
        # CH index not well-defined if only 1 cluster or each sample in own cluster
        return 0.0

    sizes = np.bincount(labels, minlength=k)

    # Between-cluster dispersion: cluster sizes times squared distance of each center to the global center
    global_center = np.mean(data, axis=0)
    center_to_global = distance_matrix(distance_func, centers, global_center[None], is_sim)[:, 0]
    between = float(np.sum(sizes * center_to_global ** 2))

    # Within-cluster dispersion: squared distance of each sample to its own center
    to_own_center = distance_matrix(distance_func, data, centers, is_sim)[np.arange(n_samples), labels]
    within = float(np.sum(to_own_center ** 2))

    if abs(within) < 1e-15:
        return 0.0 if between == 0 else float('inf')

    return (between / (k - 1)) / (within / (n_samples - k))
