"""
Distances and similarities between interval samples, and matrices of them.

Every function takes samples of shape (n_dims, 2) or batches of shape (n_samples, n_dims, 2).
"""
from .similarity import (SIMILARITY_FUNCTIONS, jaccard_similarity, dice_similarity, bidirectional_similarity_min,
                         bidirectional_similarity_prod, hedjazi_similarity)
from .distance import (DISTANCE_FUNCTIONS, hausdorff_distance, euclidean_distance, manhattan_distance,
                       chebyshev_distance, cosine_distance)
from .matrix import (resolve_metric, distance_matrix, pairwise_similarity, pairwise_distance, cross_similarity,
                     cross_distance)

__all__ = [
    "SIMILARITY_FUNCTIONS", "DISTANCE_FUNCTIONS", "resolve_metric",
    "jaccard_similarity", "dice_similarity", "bidirectional_similarity_min", "bidirectional_similarity_prod",
    "hedjazi_similarity",
    "hausdorff_distance", "euclidean_distance", "manhattan_distance", "chebyshev_distance", "cosine_distance",
    "distance_matrix", "pairwise_similarity", "pairwise_distance", "cross_similarity", "cross_distance",
]
