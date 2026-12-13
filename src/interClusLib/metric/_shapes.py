"""Input/output shape handling shared by the distance and similarity functions."""
import numpy as np


def as_batch(intervals):
    """
    Convert one interval [lower, upper], one sample of shape (n_dims, 2), or a batch of shape
    (n_samples, n_dims, 2) to a float batch of shape (n_samples, n_dims, 2).

    Returns
    -------
    (batch, is_single) : is_single tells whether the input was one sample (ndim <= 2).
    """
    x = np.asarray(intervals, dtype=np.float64)
    if x.ndim == 1:
        x = x[None, :]
    if x.ndim == 2:
        return x[None, :, :], True
    if x.ndim != 3 or x.shape[-1] != 2:
        raise ValueError(f"Expected intervals of shape (2,), (n_dims, 2) or (n_samples, n_dims, 2), got {np.shape(intervals)}")
    return x, False


def format_output(matrix, single1, single2):
    """Scalar for two single samples, vector if one side is single, matrix otherwise."""
    if single1 and single2:
        return matrix[0, 0]
    if single1:
        return matrix[0, :]
    if single2:
        return matrix[:, 0]
    return matrix


def row_chunks(n_rows, n_cols, max_elements=2 ** 22):
    """Yield row slices so that each block has at most ``max_elements`` entries (bounds temporary memory)."""
    step = max(1, max_elements // max(n_cols, 1))
    for start in range(0, n_rows, step):
        yield slice(start, min(start + step, n_rows))
