import numpy as np
from interClusLib.metric import distance_matrix
from interClusLib.evaluation._utils import resolve_metric

def distortion_score(data, labels, centers, metric, is_similarity=False) -> float:
    """
    Computes the distortion score for a given clustering solution with vectorized distance calculations.

    Parameters
    ----------
    data : np.ndarray
        Shape (N, ...) data array. E.g. for interval data, (N, d, 2).
        If it's standard numeric data, shape (N, d).
    labels : np.ndarray
        Shape (N,). The cluster label for each sample.
    centers : np.ndarray
        Shape (k, ...) array of cluster centers. For interval data, (k, d, 2).
    metric : str or callable
        Distance/similarity function name or callable.
    is_similarity : bool, default=False
        Only for a custom callable metric: True if it returns a similarity (used as 1 - similarity).

    Returns
    -------
    float
        The distortion score. Lower values indicate better clustering.
    """
    if len(data) != len(labels):
        raise ValueError("data and labels must have the same length.")

    # Get distance function
    distance_func, is_sim = resolve_metric(metric, is_similarity)

    data = np.asarray(data, dtype=np.float64)
    labels = np.asarray(labels)
    n_samples = len(data)
    if n_samples == 0:
        return 0.0

    # Squared distance of each sample to the center of its label (labels without a center are skipped)
    has_center = (labels >= 0) & (labels < len(centers))
    to_centers = distance_matrix(distance_func, data, centers, is_sim)
    to_own_center = to_centers[np.where(has_center)[0], labels[has_center]]
    return float(np.sum(to_own_center ** 2)) / n_samples
