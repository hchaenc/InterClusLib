"""
Similarities between interval-valued samples, in [0, 1].

Every function accepts a single interval [lower, upper], a sample of shape (n_dims, 2), or a batch of
shape (n_samples, n_dims, 2) for each argument, and returns

    - a scalar if both inputs are single samples,
    - a vector if one input is a batch,
    - a matrix of shape (n_samples1, n_samples2) if both are batches.

The similarity is computed per dimension and averaged over dimensions. Batches are processed one
dimension (and one block of rows) at a time, so temporary memory grows with n_samples1 * n_samples2
only, not with the number of dimensions.

Degenerate intervals (points) are handled explicitly: two identical points have similarity 1.
"""
import numpy as np

from ._shapes import as_batch, format_output, row_chunks


def _safe_ratio(numerator, denominator, fallback):
    """
    numerator / denominator where denominator > 0, otherwise ``fallback``.

    Avoids the divide-by-zero warnings that ``np.where(d > 0, n / d, ...)`` produces, because
    np.where evaluates both branches.
    """
    numerator, denominator, fallback = np.broadcast_arrays(numerator, denominator, fallback)
    out = np.array(fallback, dtype=np.float64)
    np.divide(numerator, denominator, out=out, where=denominator > 0)
    return out


def _point_in(point_lower, lower, upper):
    """1.0 where the point lies inside [lower, upper], else 0.0 (used for degenerate intervals)."""
    return ((lower <= point_lower) & (point_lower <= upper)).astype(np.float64)


def _overlap(la, ua, lb, ub):
    """Intersection length and the two interval lengths."""
    intersection = np.maximum(0.0, np.minimum(ua, ub) - np.maximum(la, lb))
    return intersection, ua - la, ub - lb


def _jaccard(la, ua, lb, ub):
    intersection, len_a, len_b = _overlap(la, ua, lb, ub)
    union = len_a + len_b - intersection
    # Zero union: both intervals are points -> 1 for the same point, else 0
    return _safe_ratio(intersection, union, (la == lb).astype(np.float64))


def _dice(la, ua, lb, ub):
    intersection, len_a, len_b = _overlap(la, ua, lb, ub)
    return _safe_ratio(2 * intersection, len_a + len_b, (la == lb).astype(np.float64))


def _subset_ratios(la, ua, lb, ub):
    """|A∩B| / |A| and |A∩B| / |B|; for a point A, |A∩B| / |A| is 1 if A lies in B, else 0."""
    intersection, len_a, len_b = _overlap(la, ua, lb, ub)
    denom_a = intersection + np.maximum(0.0, len_a - intersection)
    denom_b = intersection + np.maximum(0.0, len_b - intersection)
    rec_a_b = _safe_ratio(intersection, denom_a, _point_in(la, lb, ub))
    rec_b_a = _safe_ratio(intersection, denom_b, _point_in(lb, la, ua))
    return rec_a_b, rec_b_a


def _bidirectional_min(la, ua, lb, ub):
    return np.minimum(*_subset_ratios(la, ua, lb, ub))


def _bidirectional_prod(la, ua, lb, ub):
    rec_a_b, rec_b_a = _subset_ratios(la, ua, lb, ub)
    return rec_a_b * rec_b_a


def _hedjazi(la, ua, lb, ub):
    intersection, len_a, len_b = _overlap(la, ua, lb, ub)
    union = len_a + len_b - intersection
    gap = np.maximum(0.0, np.maximum(la, lb) - np.minimum(ua, ub))
    domain = np.maximum(ua, ub) - np.minimum(la, lb)
    # Two points: overlap term is 1 for the same point, else 0;
    # a zero domain only happens for the same point, where the gap term is 0.
    overlap_term = _safe_ratio(intersection, union, (la == lb).astype(np.float64))
    gap_term = _safe_ratio(gap, domain, 0.0)
    return 0.5 * (overlap_term + 1 - gap_term)


def _mean_over_dims(per_dim, interval1, interval2):
    a, single1 = as_batch(interval1)
    b, single2 = as_batch(interval2)
    if a.shape[1] != b.shape[1]:
        raise ValueError(f"Inputs have different numbers of dimensions: {a.shape[1]} and {b.shape[1]}")

    n_dims = a.shape[1]
    result = np.zeros((a.shape[0], b.shape[0]))
    for rows in row_chunks(a.shape[0], b.shape[0]):
        block = result[rows]
        for j in range(n_dims):
            block += per_dim(a[rows, j, 0][:, None], a[rows, j, 1][:, None],
                             b[:, j, 0][None, :], b[:, j, 1][None, :])
    result /= n_dims
    return format_output(result, single1, single2)


def jaccard_similarity(interval1, interval2):
    """Jaccard similarity |A∩B| / |A∪B| per dimension, averaged over dimensions."""
    return _mean_over_dims(_jaccard, interval1, interval2)


def dice_similarity(interval1, interval2):
    """Dice similarity 2|A∩B| / (|A| + |B|) per dimension, averaged over dimensions."""
    return _mean_over_dims(_dice, interval1, interval2)


def bidirectional_similarity_min(interval1, interval2):
    """min(|A∩B| / |A|, |A∩B| / |B|) per dimension, averaged over dimensions."""
    return _mean_over_dims(_bidirectional_min, interval1, interval2)


def bidirectional_similarity_prod(interval1, interval2):
    """(|A∩B| / |A|) * (|A∩B| / |B|) per dimension, averaged over dimensions."""
    return _mean_over_dims(_bidirectional_prod, interval1, interval2)


def hedjazi_similarity(interval1, interval2):
    """
    Hedjazi (marginal) similarity per dimension, averaged over dimensions:
    0.5 * (|A∩B| / |A∪B| + 1 - gap(A, B) / span(A ∪ B)).
    """
    return _mean_over_dims(_hedjazi, interval1, interval2)


# Dictionary mapping similarity type to similarity function
SIMILARITY_FUNCTIONS = {
    "jaccard": jaccard_similarity,
    "dice": dice_similarity,
    "bidirectional_min": bidirectional_similarity_min,
    "bidirectional_prod": bidirectional_similarity_prod,
    "hedjazi": hedjazi_similarity,
}


# Convenience function to convert similarities to distances
def similarity_to_distance(similarity_func):
    """
    Convert a similarity function to a distance function.
    Distance = 1 - Similarity

    Parameters:
        similarity_func: A similarity function from SIMILARITY_FUNCTIONS

    Returns:
        function: A distance function with the same signature
    """
    def distance_wrapper(interval1, interval2):
        similarity = similarity_func(interval1, interval2)
        return 1.0 - similarity

    return distance_wrapper


# Distance versions of similarity functions
SIMILARITY_DISTANCE_FUNCTIONS = {
    "jaccard_distance": similarity_to_distance(jaccard_similarity),
    "dice_distance": similarity_to_distance(dice_similarity),
    "bidirectional_min_distance": similarity_to_distance(bidirectional_similarity_min),
    "bidirectional_prod_distance": similarity_to_distance(bidirectional_similarity_prod),
    "hedjazi_distance": similarity_to_distance(hedjazi_similarity),
}
