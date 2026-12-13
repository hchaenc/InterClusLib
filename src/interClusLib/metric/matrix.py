import numpy as np
from .similarity import SIMILARITY_FUNCTIONS
from .distance import DISTANCE_FUNCTIONS


def resolve_metric(metric, is_similarity=False):
    """
    Turn a metric name or callable into ``(function, is_sim)``.

    Parameters
    ----------
    metric : str or callable
        A name from SIMILARITY_FUNCTIONS / DISTANCE_FUNCTIONS, or a custom function (a, b) -> float.
    is_similarity : bool, default=False
        Only used for a custom callable: True if it returns a similarity (converted to 1 - similarity),
        False if it returns a distance. Ignored for named metrics, whose kind is known.
    """
    if isinstance(metric, str):
        if metric in SIMILARITY_FUNCTIONS:
            return SIMILARITY_FUNCTIONS[metric], True
        if metric in DISTANCE_FUNCTIONS:
            return DISTANCE_FUNCTIONS[metric], False
        valid_metrics = ", ".join(list(SIMILARITY_FUNCTIONS.keys()) + list(DISTANCE_FUNCTIONS.keys()))
        raise ValueError(f"Invalid metric '{metric}'. Available options: {valid_metrics}")
    if not callable(metric):
        raise ValueError(f"metric must be a string or a callable, got {type(metric).__name__}")
    return metric, bool(is_similarity)


def distance_matrix(func, intervals_a, intervals_b=None, is_similarity=False):
    """
    Distance matrix of shape (n_a, n_b) for any distance or similarity function.

    The function is first called once on the whole batches, which every built-in metric supports.
    Only if that call is rejected (a custom function written for one pair of samples raises
    TypeError / ValueError / IndexError, or returns the wrong shape) is the matrix filled pair by pair.
    MemoryError and other errors are not caught, so running out of memory is reported instead of
    silently switching to a very slow Python loop.

    Parameters
    ----------
    func : callable
        func(a, b) -> distance or similarity, for samples of shape (n_dims, 2).
    intervals_a, intervals_b : array-like of shape (n_samples, n_dims, 2)
        If intervals_b is None, intervals_a is compared with itself.
    is_similarity : bool, default=False
        If True, func returns similarities, which are converted to distances as 1 - similarity.
    """
    a = np.asarray(intervals_a, dtype=np.float64)
    b = a if intervals_b is None else np.asarray(intervals_b, dtype=np.float64)
    expected = (a.shape[0], b.shape[0])

    try:
        matrix = np.asarray(func(a, b), dtype=np.float64)
        if matrix.shape != expected:
            raise ValueError(f"batch call returned shape {matrix.shape}, expected {expected}")
    except (TypeError, ValueError, IndexError):
        matrix = np.empty(expected)
        for i in range(expected[0]):
            for j in range(expected[1]):
                matrix[i, j] = func(a[i], b[j])

    return 1.0 - matrix if is_similarity else matrix


def _check(metric, functions):
    if metric not in functions:
        valid_metrics = ", ".join(functions.keys())
        raise ValueError(f"Unsupported metric: {metric}. Available options: {valid_metrics}")
    return functions[metric]


def pairwise_similarity(intervals, metric="jaccard"):
    """
    Computes a symmetric (n_samples, n_samples) similarity matrix using the specified metric.

    Parameters:
        intervals: array-like of shape (n_samples, n_dims, 2)
        metric: similarity metric to use ("jaccard", "dice", etc.).

    Returns:
        np.ndarray of shape (n_samples, n_samples): similarity matrix, with 1 on the diagonal.
    """
    func = _check(metric, SIMILARITY_FUNCTIONS)
    intervals = np.asarray(intervals, dtype=float)
    sim_matrix = np.array(func(intervals, intervals), dtype=float)
    np.fill_diagonal(sim_matrix, 1.0)  # self-similarity
    return sim_matrix


def pairwise_distance(intervals, metric="hausdorff"):
    """
    Computes a symmetric (n_samples, n_samples) distance matrix using the specified metric.

    Parameters:
        intervals: array-like of shape (n_samples, n_dims, 2)
        metric: distance metric to use ("hausdorff", "euclidean", etc.).

    Returns:
        np.ndarray of shape (n_samples, n_samples): distance matrix, with 0 on the diagonal.
    """
    func = _check(metric, DISTANCE_FUNCTIONS)
    intervals = np.asarray(intervals, dtype=float)
    dist_matrix = np.array(func(intervals, intervals), dtype=float)
    np.fill_diagonal(dist_matrix, 0.0)
    return dist_matrix


def cross_similarity(intervals_a, intervals_b, metric="jaccard"):
    """
    Computes an (M, N) similarity matrix between two sets of intervals.

    Parameters:
        intervals_a: array-like of shape (M, n_dims, 2)
        intervals_b: array-like of shape (N, n_dims, 2)
        metric: similarity metric to use.

    Returns:
        np.ndarray of shape (M, N)
    """
    func = _check(metric, SIMILARITY_FUNCTIONS)
    return np.asarray(func(np.asarray(intervals_a, dtype=float), np.asarray(intervals_b, dtype=float)), dtype=float)


def cross_distance(intervals_a, intervals_b, metric="hausdorff"):
    """
    Computes an (M, N) distance matrix between two sets of intervals.

    Parameters:
        intervals_a: array-like of shape (M, n_dims, 2)
        intervals_b: array-like of shape (N, n_dims, 2)
        metric: distance metric to use.

    Returns:
        np.ndarray of shape (M, N)
    """
    func = _check(metric, DISTANCE_FUNCTIONS)
    return np.asarray(func(np.asarray(intervals_a, dtype=float), np.asarray(intervals_b, dtype=float)), dtype=float)
