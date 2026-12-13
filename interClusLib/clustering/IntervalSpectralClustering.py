import logging
import warnings

import numpy as np

from interClusLib.metric import distance_matrix
from interClusLib.clustering.AbstractIntervalClustering import AbstractIntervalClustering

logger = logging.getLogger(__name__)


class IntervalSpectralClustering(AbstractIntervalClustering):
    """
    Spectral clustering of interval data from an interval similarity or distance.

    The affinity matrix W is built from the chosen measure and passed to scikit-learn's
    SpectralClustering with ``affinity='precomputed'`` (normalized spectral clustering,
    Ng, Jordan & Weiss, 2002; von Luxburg, 2007):

    - for a similarity (Jaccard, Dice, bidirectional, Hedjazi, or a callable with is_similarity=True),
      W is the similarity matrix itself;
    - for a distance, by default the self-tuning kernel of Zelnik-Manor & Perona (2004):
      W_ij = exp(-d_ij² / (s_i s_j)), where s_i is the distance from sample i to its
      ``n_neighbors``-th nearest neighbour. This local scale adapts to clusters of different
      density and to non-convex shapes. If ``gamma`` is given, the global kernel exp(-gamma * d²)
      is used instead.

    Spectral clustering of interval-valued symbolic data has been studied by Pełka & Dudek (2015) and
    Pełka (2016). Unlike K-Means it can find non-convex clusters. It has no cluster centers and no
    out-of-sample prediction; ``centroids_`` holds the mean lower and upper bounds of each cluster
    so that the evaluation indices and plots can be used, but these are descriptive only.

    With overlap-based similarities such as Jaccard, two intervals that do not overlap in any dimension
    have similarity 0, so the affinity graph can be disconnected; scikit-learn then warns that the
    spectral embedding may not work as expected. Hedjazi, or a distance with the Gaussian kernel,
    gives a connected graph.

    The full (n_samples, n_samples) affinity matrix is computed, so memory grows with n_samples².

    Parameters
    ----------
    n_clusters : int, default=2
    distance_func : str or callable, default='hedjazi'
        Name of a built-in distance or similarity, or a callable.
    is_similarity : bool, default=False
        Only for a custom callable: True if it returns a similarity in [0, 1].
    gamma : float or None, default=None
        If given, use the global kernel exp(-gamma * d²) for distances instead of local scaling.
        Ignored for similarities.
    n_neighbors : int, default=7
        Neighbour used for the local scale s_i (the value suggested by Zelnik-Manor & Perona).
        Ignored for similarities and when gamma is given.
    assign_labels : {'kmeans', 'discretize', 'cluster_qr'}, default='kmeans'
        How scikit-learn assigns labels in the spectral embedding.
    n_init : int, default=10
        Number of K-Means runs in the embedding (for assign_labels='kmeans').
    random_state : int, RandomState or None, default=None

    Attributes
    ----------
    labels_ : ndarray of shape (n_samples,)
    affinity_matrix_ : ndarray of shape (n_samples, n_samples)
    gamma_ : float or None
        The global kernel parameter, when gamma was given (None otherwise).
    scales_ : ndarray of shape (n_samples,) or None
        The local scales s_i, when local scaling was used (None otherwise).
    centroids_ : ndarray of shape (n_clusters, n_dims, 2)
        Mean lower and upper bounds of each cluster (descriptive only).
    """

    def __init__(self, n_clusters=2, distance_func='hedjazi', is_similarity=False, gamma=None,
                 n_neighbors=7, assign_labels='kmeans', n_init=10, random_state=None):
        super().__init__(n_clusters=n_clusters, distance_func=distance_func, is_similarity=is_similarity)
        if assign_labels not in ('kmeans', 'discretize', 'cluster_qr'):
            raise ValueError(f"assign_labels must be 'kmeans', 'discretize' or 'cluster_qr', got {assign_labels!r}")
        if gamma is not None and gamma <= 0:
            raise ValueError(f"gamma must be positive, got {gamma}")
        if n_neighbors < 1:
            raise ValueError(f"n_neighbors must be >= 1, got {n_neighbors}")
        self.gamma = gamma
        self.n_neighbors = n_neighbors
        self.assign_labels = assign_labels
        self.n_init = n_init
        self.random_state = random_state

    def compute_affinity(self, intervals):
        """Symmetric (n_samples, n_samples) affinity matrix with ones on the diagonal."""
        intervals = np.asarray(intervals, dtype=np.float64)
        raw = distance_matrix(self.distance_function, intervals)   # similarity or distance, unconverted
        raw = (raw + raw.T) / 2.0
        if self.isSim:
            if raw.min() < -1e-12 or raw.max() > 1 + 1e-12:
                raise ValueError("Similarity values must lie in [0, 1] to be used as an affinity")
            W = np.clip(raw, 0.0, 1.0)
            self.gamma_, self.scales_ = None, None
        elif self.gamma is not None:
            W = np.exp(-self.gamma * raw ** 2)
            self.gamma_, self.scales_ = float(self.gamma), None
        else:
            raw = np.maximum(raw, 0.0)
            np.fill_diagonal(raw, 0.0)
            k = min(self.n_neighbors, len(raw) - 1)
            scales = np.sort(raw, axis=1)[:, k]
            positive = scales[scales > 0]
            # Samples with k identical neighbours get the smallest positive scale (or 1 if none)
            scales = np.where(scales > 0, scales, positive.min() if len(positive) else 1.0)
            W = np.exp(-raw ** 2 / (scales[:, None] * scales[None, :]))
            self.gamma_, self.scales_ = None, scales
        np.fill_diagonal(W, 1.0)
        return W

    def fit(self, intervals):
        """Fit spectral clustering to interval data of shape (n_samples, n_dims, 2)."""
        from sklearn.cluster import SpectralClustering

        intervals = np.asarray(intervals, dtype=np.float64)
        n = intervals.shape[0]
        if n < self.n_clusters:
            raise ValueError(f"Number of samples ({n}) must be >= n_clusters ({self.n_clusters})")

        W = self.compute_affinity(intervals)
        model = SpectralClustering(n_clusters=self.n_clusters, affinity='precomputed',
                                   assign_labels=self.assign_labels, n_init=self.n_init,
                                   random_state=self.random_state)
        self.labels_ = model.fit_predict(W).astype(np.int32)
        self.affinity_matrix_ = W
        self.centroids_ = np.zeros((self.n_clusters, intervals.shape[1], 2))
        for c in range(self.n_clusters):
            members = intervals[self.labels_ == c]
            if len(members):
                self.centroids_[c] = members.mean(axis=0)
            else:
                warnings.warn(f"Cluster {c} is empty; its centroid is set to zero.")
        self.train_data = intervals
        return self

    def fit_predict(self, intervals):
        return self.fit(intervals).labels_

    def _clone(self, k, distance_func=None, is_similarity=None):
        same_func = distance_func is None or distance_func is self.distance_func
        return self.__class__(
            n_clusters=k,
            distance_func=self.distance_func if same_func else distance_func,
            is_similarity=self.isSim if same_func else bool(is_similarity),
            gamma=self.gamma, n_neighbors=self.n_neighbors, assign_labels=self.assign_labels, n_init=self.n_init,
            random_state=self.random_state,
        )

    def compute_metrics_for_k_range(self, intervals, min_clusters=2, max_clusters=10,
                                    metrics=['silhouette', 'calinski_harabasz', 'davies_bouldin', 'dunn'],
                                    distance_func=None, is_similarity=False, **kwargs):
        """
        Fit one model per k and compute the evaluation indices with the same measure.

        Returns
        -------
        dict
            {metric name: {k: value}}
        """
        from interClusLib.evaluation import EVALUATION
        for metric in metrics:
            if metric not in EVALUATION:
                raise ValueError(f"Unknown metric: {metric}. Available options: {list(EVALUATION.keys())}")

        results = {metric: {} for metric in metrics}
        for k in range(min_clusters, max_clusters + 1):
            logger.info(f"Computing metrics for k={k}...")
            model = self._clone(k, distance_func, is_similarity)
            try:
                model.fit(intervals)
            except Exception as e:
                warnings.warn(f"Error fitting model for k={k}: {e}")
                continue
            for metric in metrics:
                try:
                    results[metric][k] = EVALUATION[metric](
                        data=intervals, labels=model.labels_, centers=model.centroids_,
                        metric=model.distance_func, is_similarity=model.isSim,
                    )
                except Exception as e:
                    warnings.warn(f"Error calculating {metric} for k={k}: {e}")
        return results

    def cluster_and_return(self, data, k):
        """Fit with k clusters and return (labels, mean-bound centroids)."""
        model = self._clone(k).fit(data)
        return model.labels_, model.centroids_
