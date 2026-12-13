import numpy as np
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

    # Try vectorized distance computation first
    try:
        return _silhouette_score_vectorized(data, labels, distance_func, is_sim, unique_labels)
    except Exception as e:
        print(f"Vectorized computation failed ({e}), falling back to pairwise...")
        return _silhouette_score_pairwise(data, labels, distance_func, is_sim, unique_labels)


def _silhouette_score_vectorized(data, labels, distance_func, is_sim, unique_labels):
    """
    Vectorized silhouette computation using the full distance matrix.

    a(i) is the mean distance to the *other* members of i's cluster, b(i) the smallest mean distance
    to another cluster, s(i) = (b - a) / max(a, b), and s(i) = 0 for a sample alone in its cluster
    (Rousseeuw, 1987; same convention as scikit-learn).
    """
    n_samples = len(data)

    distance_matrix = distance_func(data, data)
    if is_sim:
        distance_matrix = 1.0 - distance_matrix

    # Ensure diagonal is zero and matrix is symmetric
    np.fill_diagonal(distance_matrix, 0.0)
    distance_matrix = (distance_matrix + distance_matrix.T) / 2.0

    label_idx = np.searchsorted(unique_labels, labels)
    one_hot = np.zeros((n_samples, len(unique_labels)))
    one_hot[np.arange(n_samples), label_idx] = 1.0

    sums = distance_matrix @ one_hot          # (n_samples, n_clusters): summed distance to each cluster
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


def _silhouette_score_pairwise(data, labels, distance_func, is_sim, unique_labels):
    """
    Fallback pairwise computation when vectorized method fails.
    """
    n_samples = len(data)
    
    # Build cluster indexing
    cluster_indices = {}
    for label in unique_labels:
        cluster_indices[label] = np.where(labels == label)[0]
    
    silhouette_vals = np.zeros(n_samples)
    
    for i in range(n_samples):
        current_label = labels[i]
        current_cluster_indices = cluster_indices[current_label]
        
        # Compute a(i) - average intra-cluster distance
        if len(current_cluster_indices) > 1:
            intra_distances = []
            for j in current_cluster_indices:
                if j != i:
                    dist = distance_func(data[i], data[j])
                    if is_sim:
                        dist = 1.0 - dist
                    intra_distances.append(dist)
            a_i = np.mean(intra_distances) if intra_distances else 0.0
        else:
            a_i = 0.0
        
        # Compute b(i) - minimum average inter-cluster distance
        b_candidates = []
        for other_label in unique_labels:
            if other_label == current_label:
                continue
            
            other_cluster_indices = cluster_indices[other_label]
            if len(other_cluster_indices) > 0:
                inter_distances = []
                for j in other_cluster_indices:
                    dist = distance_func(data[i], data[j])
                    if is_sim:
                        dist = 1.0 - dist
                    inter_distances.append(dist)
                
                avg_inter_dist = np.mean(inter_distances)
                b_candidates.append(avg_inter_dist)
        
        b_i = min(b_candidates) if b_candidates else 0.0
        
        # Compute silhouette value (0 for a sample alone in its cluster)
        max_ab = max(a_i, b_i)
        if len(current_cluster_indices) > 1 and max_ab > 1e-15:
            silhouette_vals[i] = (b_i - a_i) / max_ab
        else:
            silhouette_vals[i] = 0.0
    
    return np.mean(silhouette_vals)