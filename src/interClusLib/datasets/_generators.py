"""Synthetic interval data."""
from typing import List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from interClusLib.interval_data import IntervalData


def make_random_data(n_samples: int, n_features: int, lower: float = 0, upper: float = 100,
                     random_state: Optional[int] = None) -> IntervalData:
    """
    Random intervals without cluster structure: both bounds uniform on [lower, upper], then sorted.

    Features are named Feature_1, Feature_2, ... random_state=None keeps the old behavior of using
    NumPy's global random state; an integer makes the result reproducible.
    """
    rng = np.random if random_state is None else np.random.RandomState(random_state)
    start = rng.uniform(lower, upper, (n_samples, n_features))
    end = rng.uniform(lower, upper, (n_samples, n_features))

    interval_start = np.minimum(start, end)
    interval_end = np.maximum(start, end)

    data = {}
    for i in range(n_features):
        data[f"Feature_{i+1}_lower"] = interval_start[:, i]
        data[f"Feature_{i+1}_upper"] = interval_end[:, i]

    return IntervalData(pd.DataFrame(data))


def make_interval_blobs(n_samples: Union[int, List[int]] = 100,
                        n_clusters: int = 3,
                        n_dims: int = 2,
                        cluster_centers: Optional[np.ndarray] = None,
                        cluster_std_center: float = 1.0,
                        cluster_std_width: float = 0.5,
                        center_range: Tuple[float, float] = (-10, 10),    
                        width_range: Tuple[float, float] = (0.1, 2.0),    
                        min_width: float = 0.05,            
                        shuffle: bool = True,
                        random_state: Optional[int] = None) -> IntervalData:
    """
    Intervals in clusters: each cluster has a center interval; samples get a normal offset of the
    midpoint (std cluster_std_center) and of the half-width (std cluster_std_width), and half-widths
    below min_width are raised to it. Features are named Feature_1, Feature_2, ...

    n_samples may be a list with the size of every cluster (n_clusters is then its length).
    """
    rng = np.random.default_rng(random_state)

    # Distribute samples among clusters
    if isinstance(n_samples, int):
        samples_per_cluster = [n_samples // n_clusters] * n_clusters
        remainder = n_samples % n_clusters
        for i in range(remainder):
            samples_per_cluster[i] += 1
    else:
        samples_per_cluster = n_samples
        n_clusters = len(samples_per_cluster)

    total_samples = sum(samples_per_cluster)

    # Create or use given cluster centers
    if cluster_centers is None:
        cluster_centers = []
        for k in range(n_clusters):
            midpoint = rng.uniform(center_range[0], center_range[1], size=n_dims)
            half_width = rng.uniform(width_range[0], width_range[1], size=n_dims)
            lower = midpoint - half_width
            upper = midpoint + half_width
            cluster_centers.append(np.stack([lower, upper], axis=-1))
        cluster_centers = np.array(cluster_centers)
    else:
        cluster_centers = np.array(cluster_centers)

    cluster_std_center = np.array(cluster_std_center, ndmin=1)
    if cluster_std_center.size == 1:
        cluster_std_center = np.full(n_dims, cluster_std_center[0])

    cluster_std_width = np.array(cluster_std_width, ndmin=1)
    if cluster_std_width.size == 1:
        cluster_std_width = np.full(n_dims, cluster_std_width[0])

    intervals = np.zeros((total_samples, n_dims, 2), dtype=float)

    # Generate data for each cluster
    current_idx = 0
    for c_idx in range(n_clusters):
        n_k = samples_per_cluster[c_idx]
        c_center = cluster_centers[c_idx]

        midpoint = 0.5 * (c_center[..., 0] + c_center[..., 1])
        halfw = 0.5 * (c_center[..., 1] - c_center[..., 0])

        offset_mid = rng.normal(0, cluster_std_center, size=(n_k, n_dims))
        offset_hw = rng.normal(0, cluster_std_width, size=(n_k, n_dims))

        final_mid = midpoint + offset_mid
        final_hw = halfw + offset_hw
        final_hw[final_hw < min_width] = min_width

        a = final_mid - final_hw
        b = final_mid + final_hw

        intervals[current_idx:current_idx+n_k] = np.stack([a, b], axis=-1)
        current_idx += n_k

    if shuffle:
        perm = rng.permutation(total_samples)
        intervals = intervals[perm]

    # Build DataFrame
    df_data = {}
    for i in range(n_dims):
        df_data[f"Feature_{i+1}_lower"] = intervals[:, i, 0]
        df_data[f"Feature_{i+1}_upper"] = intervals[:, i, 1]

    return IntervalData(pd.DataFrame(df_data))
