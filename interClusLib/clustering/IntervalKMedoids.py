import logging
import warnings

import numpy as np

from interClusLib.metric import distance_matrix
from interClusLib.clustering.AbstractIntervalClustering import AbstractIntervalClustering

logger = logging.getLogger(__name__)


class IntervalKMedoids(AbstractIntervalClustering):
    """
    K-Medoids clustering for interval data.

    Every cluster is represented by one of its own samples (the medoid), and the algorithm minimizes
    the sum of the distances of the samples to their medoid. Because no "average interval" has to be
    computed, the method is exact for any distance or similarity (similarities are used as
    1 - similarity), unlike K-Means, whose mean center is only exact for the Euclidean distance.

    The full (n_samples, n_samples) distance matrix is computed once, so memory grows with n_samples².

    Parameters
    ----------
    n_clusters : int, default=3
        Number of clusters.
    distance_func : str or callable, default='euclidean'
        Name of a built-in distance or similarity, or a callable.
    is_similarity : bool, default=False
        Only for a custom callable: True if it returns a similarity rather than a distance.
    method : {'pam', 'alternate'}, default='pam'
        - 'pam': greedy swap search (Kaufman & Rousseeuw's PAM). In each iteration the single
          (medoid, non-medoid) swap that lowers the objective most is applied, until no swap helps.
          Slower, usually better solutions.
        - 'alternate': assign samples to the nearest medoid, then make each cluster's medoid the
          member with the smallest summed distance to the other members (like Lloyd's K-Means).
    init : {'k-medoids++', 'random'}, default='k-medoids++'
        Initialization. 'k-medoids++' picks medoids with probability proportional to the squared
        distance to the nearest medoid already chosen.
    n_init : int, default=1
        Number of initializations; the run with the lowest objective is kept.
    max_iter : int, default=300
        Maximum number of iterations per run.
    random_state : int, RandomState or None, default=None

    Attributes
    ----------
    labels_ : ndarray of shape (n_samples,)
    medoid_indices_ : ndarray of shape (n_clusters,)
        Indices of the medoids in the training data.
    centroids_ : ndarray of shape (n_clusters, n_dims, 2)
        The medoid intervals (named like the other algorithms so evaluation and plotting work unchanged).
    inertia_ : float
        Sum of the distances of the samples to their medoid (the minimized objective).
    n_iter_ : int
    """

    def __init__(self, n_clusters=3, distance_func='euclidean', is_similarity=False, method='pam',
                 init='k-medoids++', n_init=1, max_iter=300, random_state=None):
        super().__init__(n_clusters=n_clusters, distance_func=distance_func, is_similarity=is_similarity)
        if method not in ('pam', 'alternate'):
            raise ValueError(f"method must be 'pam' or 'alternate', got {method!r}")
        if init not in ('k-medoids++', 'random'):
            raise ValueError(f"init must be 'k-medoids++' or 'random', got {init!r}")
        self.method = method
        self.init = init
        self.n_init = n_init
        self.max_iter = max_iter
        self.random_state = random_state
        self.medoid_indices_ = None
        self.inertia_ = None
        self.n_iter_ = None

    # ------------------------------------------------------------------ helpers
    def _distances(self, a, b=None):
        return distance_matrix(self.distance_function, a, b, self.isSim)

    def _init_medoids(self, D, rng):
        n = D.shape[0]
        if self.init == 'random':
            return rng.choice(n, self.n_clusters, replace=False)
        medoids = [rng.randint(n)]
        nearest = D[:, medoids[0]].copy()
        for _ in range(1, self.n_clusters):
            weights = nearest ** 2
            weights[medoids] = 0.0
            total = weights.sum()
            if total <= 0:  # all remaining samples coincide with a medoid
                candidates = np.setdiff1d(np.arange(n), medoids)
                nxt = rng.choice(candidates)
            else:
                nxt = rng.choice(n, p=weights / total)
            medoids.append(nxt)
            nearest = np.minimum(nearest, D[:, nxt])
        return np.array(medoids)

    @staticmethod
    def _objective(D, medoids):
        return float(D[:, medoids].min(axis=1).sum())

    def _alternate(self, D, medoids):
        n_iter = 0
        for n_iter in range(1, self.max_iter + 1):
            labels = np.argmin(D[:, medoids], axis=1)
            new = medoids.copy()
            for c in range(self.n_clusters):
                members = np.where(labels == c)[0]
                if len(members):
                    new[c] = members[np.argmin(D[np.ix_(members, members)].sum(axis=0))]
            if np.array_equal(np.sort(new), np.sort(medoids)):
                break
            medoids = new
        return medoids, n_iter

    def _pam(self, D, medoids):
        """Best-improvement swap search, vectorized over all candidate samples for each medoid."""
        n = D.shape[0]
        medoids = medoids.copy()
        n_iter = 0
        for n_iter in range(1, self.max_iter + 1):
            dm = D[:, medoids]                                   # (n, k)
            order = np.argsort(dm, axis=1)
            nearest = order[:, 0]
            d1 = dm[np.arange(n), nearest]
            d2 = dm[np.arange(n), order[:, 1]] if self.n_clusters > 1 else np.full(n, np.inf)
            current = d1.sum()

            best_cost, best_swap = current, None
            for c in range(self.n_clusters):
                # Distance of each sample to the remaining medoids if medoid c is removed
                without_c = np.where(nearest == c, d2, d1)
                # Total cost for every candidate h replacing c: sum_j min(D[j, h], without_c[j])
                cost = np.minimum(D, without_c[:, None]).sum(axis=0)
                cost[medoids] = np.inf
                h = int(np.argmin(cost))
                if cost[h] < best_cost - 1e-12 * max(abs(current), 1.0):
                    best_cost, best_swap = cost[h], (c, h)
            if best_swap is None:
                break
            medoids[best_swap[0]] = best_swap[1]
        return medoids, n_iter

    # ------------------------------------------------------------------ API
    def fit(self, intervals):
        """
        Fit K-Medoids to interval data of shape (n_samples, n_dims, 2).
        """
        intervals = np.asarray(intervals, dtype=np.float64)
        n = intervals.shape[0]
        if n < self.n_clusters:
            raise ValueError(f"Number of samples ({n}) must be >= n_clusters ({self.n_clusters})")

        D = self._distances(intervals)
        np.fill_diagonal(D, 0.0)
        D = (D + D.T) / 2.0
        rng = self.random_state if isinstance(self.random_state, np.random.RandomState) \
            else np.random.RandomState(self.random_state)

        best = None
        for run in range(self.n_init):
            medoids = self._init_medoids(D, rng)
            if self.method == 'pam':
                medoids, n_iter = self._pam(D, medoids)
            else:
                medoids, n_iter = self._alternate(D, medoids)
            obj = self._objective(D, medoids)
            logger.info(f"K-Medoids run {run}: objective = {obj:.6f} after {n_iter} iterations")
            if best is None or obj < best[0]:
                best = (obj, medoids, n_iter)

        obj, medoids, n_iter = best
        if n_iter == self.max_iter:
            warnings.warn(f"K-Medoids did not converge within max_iter={self.max_iter} iterations")

        self.medoid_indices_ = np.asarray(medoids)
        self.labels_ = np.argmin(D[:, self.medoid_indices_], axis=1).astype(np.int32)
        self.centroids_ = intervals[self.medoid_indices_].copy()
        self.inertia_ = obj
        self.n_iter_ = n_iter
        self.train_data = intervals
        return self

    def predict(self, intervals):
        """Assign new samples to the nearest medoid."""
        if self.centroids_ is None:
            raise RuntimeError("Model not fitted yet. Call fit() first.")
        intervals = np.asarray(intervals, dtype=np.float64)
        return np.argmin(self._distances(intervals, self.centroids_), axis=1).astype(np.int32)

    def fit_predict(self, intervals):
        return self.fit(intervals).labels_

    def _clone(self, k, distance_func=None, is_similarity=None):
        same_func = distance_func is None or distance_func is self.distance_func
        return self.__class__(
            n_clusters=k,
            distance_func=self.distance_func if same_func else distance_func,
            is_similarity=self.isSim if same_func else bool(is_similarity),
            method=self.method, init=self.init, n_init=self.n_init,
            max_iter=self.max_iter, random_state=self.random_state,
        )

    def compute_metrics_for_k_range(self, intervals, min_clusters=2, max_clusters=10,
                                    metrics=['distortion', 'silhouette', 'calinski_harabasz', 'davies_bouldin', 'dunn'],
                                    distance_func=None, is_similarity=False, **kwargs):
        """
        Fit one model per k in [min_clusters, max_clusters] and compute the requested evaluation indices.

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
        """Fit with k clusters and return (labels, medoid intervals); usable as GapStatistic's cluster_func."""
        model = self._clone(k).fit(data)
        return model.labels_, model.centroids_
