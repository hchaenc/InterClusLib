"""
Distances between interval-valued samples.

Every function accepts a single interval [lower, upper], a sample of shape (n_dims, 2), or a batch of
shape (n_samples, n_dims, 2) for each argument, and returns

    - a scalar if both inputs are single samples,
    - a vector if one input is a batch,
    - a matrix of shape (n_samples1, n_samples2) if both are batches.

Batches are computed with ``scipy.spatial.distance.cdist`` on the flattened bounds, so memory grows
with n_samples1 * n_samples2 only (no (n1, n2, n_dims, 2) intermediate array).
"""
import numpy as np
from scipy.spatial.distance import cdist

from ._shapes import as_batch, format_output


def _flat(batch):
    return batch.reshape(batch.shape[0], -1)


def _cdist(interval1, interval2, metric, transform=_flat):
    a, single1 = as_batch(interval1)
    b, single2 = as_batch(interval2)
    if a.shape[1] != b.shape[1]:
        raise ValueError(f"Inputs have different numbers of dimensions: {a.shape[1]} and {b.shape[1]}")
    return format_output(cdist(transform(a), transform(b), metric=metric), single1, single2)


def _midpoint_halfwidth(batch):
    """(n, n_dims, 2) bounds -> (n, 2 * n_dims) of [midpoints..., half-widths...]."""
    mid = (batch[..., 0] + batch[..., 1]) / 2
    half = (batch[..., 1] - batch[..., 0]) / 2
    return np.concatenate([mid, half], axis=1)


def hausdorff_distance(interval1, interval2):
    """
    Hausdorff distance between intervals, summed over dimensions.

    Per dimension this is max(|a1 - b1|, |a2 - b2|) for intervals [a1, a2] and [b1, b2], which equals
    |difference of midpoints| + |difference of half-widths|. It is therefore computed as the L1
    (cityblock) distance between (midpoint, half-width) vectors.
    """
    return _cdist(interval1, interval2, "cityblock", transform=_midpoint_halfwidth)


def euclidean_distance(interval1, interval2):
    """Euclidean distance between the flattened [lower, upper] bounds of all dimensions."""
    return _cdist(interval1, interval2, "euclidean")


# Kept as an alias for backwards compatibility: euclidean_distance is now the memory-efficient version.
euclidean_distance_optimized = euclidean_distance


def manhattan_distance(interval1, interval2):
    """Manhattan (L1) distance between the flattened [lower, upper] bounds of all dimensions."""
    return _cdist(interval1, interval2, "cityblock")


def chebyshev_distance(interval1, interval2):
    """Chebyshev (L-infinity) distance between the flattened [lower, upper] bounds of all dimensions."""
    return _cdist(interval1, interval2, "chebyshev")


def cosine_distance(interval1, interval2):
    """
    Cosine distance (1 - cosine similarity) between the flattened bounds, in [0, 2].

    A zero vector has no direction; its distance to anything is defined as 1.
    """
    a, single1 = as_batch(interval1)
    b, single2 = as_batch(interval2)
    if a.shape[1] != b.shape[1]:
        raise ValueError(f"Inputs have different numbers of dimensions: {a.shape[1]} and {b.shape[1]}")
    fa, fb = _flat(a), _flat(b)
    norms = np.linalg.norm(fa, axis=1)[:, None] * np.linalg.norm(fb, axis=1)[None, :]
    cosine = np.divide(fa @ fb.T, norms, out=np.zeros_like(norms), where=norms > 0)
    return format_output(np.clip(1.0 - cosine, 0.0, 2.0), single1, single2)


# Dictionary mapping distance type to distance function
DISTANCE_FUNCTIONS = {
    "hausdorff": hausdorff_distance,
    "manhattan": manhattan_distance,
    "euclidean": euclidean_distance,
    "euclidean_optimized": euclidean_distance_optimized,
    "chebyshev": chebyshev_distance,
    "cosine": cosine_distance,
}
