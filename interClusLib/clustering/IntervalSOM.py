import logging
import warnings

import numpy as np

from interClusLib.metric import distance_matrix
from interClusLib.clustering.AbstractIntervalClustering import AbstractIntervalClustering

logger = logging.getLogger(__name__)

# Distances whose prototype has an exact closed form (see the class docstring)
BATCH_DISTANCES = ('euclidean', 'manhattan', 'hausdorff')


def weighted_median(values, weights):
    """
    Weighted median of every column of `values` for every row of `weights`.

    values  : (n_samples, n_features)
    weights : (n_rows, n_samples), non-negative, every row with a positive sum
    returns : (n_rows, n_features); entry [r, j] minimizes sum_i weights[r, i] * |values[i, j] - m|

    The smallest minimizer is returned: the first sorted value at which the cumulative weight
    reaches half of the total weight.
    """
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    order = np.argsort(values, axis=0, kind='stable')                    # (n, m)
    sorted_values = np.take_along_axis(values, order, axis=0)             # (n, m)
    cols = np.arange(values.shape[1])
    out = np.empty((weights.shape[0], values.shape[1]))
    for r, w in enumerate(weights):                                      # one row at a time: O(n m) memory
        cum = np.cumsum(w[order], axis=0)                                 # (n, m)
        half = cum[-1] / 2.0
        out[r] = sorted_values[np.argmax(cum >= half - 1e-12 * np.abs(half), axis=0), cols]
    return out


def grid_coordinates(rows, cols, topology='rectangular'):
    """Planar coordinates of the map nodes, row by row. Neighboring nodes are at distance 1."""
    r, c = np.divmod(np.arange(rows * cols), cols)
    if topology == 'rectangular':
        return np.column_stack([c, r]).astype(float)
    if topology == 'hexagonal':
        return np.column_stack([c + 0.5 * (r % 2), r * np.sqrt(3) / 2])
    raise ValueError(f"topology must be 'rectangular' or 'hexagonal', got {topology!r}")


class IntervalSOM(AbstractIntervalClustering):
    """
    Batch self-organizing map (SOM) for interval data.

    The map is a grid of nodes, each with a prototype interval vector. Training minimizes

        J = sum_i sum_s K_T(delta(f(x_i), s)) * d(x_i, w_s)

    where f(x_i) is the node a sample is assigned to, delta is the distance between two nodes on the
    grid and K_T(delta) = exp(-delta^2 / (2 T^2)) is the neighborhood kernel (by default scaled so that
    every row sums to 1, see normalize_kernel). Every iteration alternates

        - assignment:      f(x_i) = argmin_r sum_s K_T(delta(r, s)) d(x_i, w_s)
        - representation:  w_s = argmin_w sum_i K_T(delta(f(x_i), s)) d(x_i, w)

    and the temperature T decreases geometrically from T_max to T_min. This is the batch SOM for interval
    data of de Carvalho, Bertrand & Simões (Neurocomputing, 2016), without its adaptive variable
    weights. For a fixed T neither step can increase J.

    How the prototype is computed depends on the distance:

    - 'euclidean': d is the squared Euclidean distance between the bounds; the prototype is the
      kernel-weighted mean of the bounds (exact).
    - 'manhattan': d is the L1 distance between the bounds; the prototype is the kernel-weighted
      median of each bound (exact).
    - 'hausdorff': d is the library's Hausdorff distance, i.e. L1 on (midpoint, half-width); the
      prototype is the kernel-weighted median midpoint ± the weighted median half-width (exact).
    - any other distance, any similarity (used as 1 - similarity) or a callable: the dissimilarity
      SOM ("median SOM", Kohonen & Somervuo 1998; El Golli, Conan-Guez & Rossi 2004). Prototypes are
      restricted to training samples: w_s is the sample that minimizes the weighted sum above. This
      needs the full (n_samples, n_samples) distance matrix. Force it for any distance with
      method='medoid'.

    As T approaches 0 the kernel becomes the identity, and the algorithm turns into K-Means with
    the same distance and exact center ('euclidean': mean, 'manhattan' / 'hausdorff': median) or,
    for the dissimilarity SOM, into the alternating K-Medoids.

    Parameters
    ----------
    grid : (int, int), default=(5, 5)
        Number of rows and columns of the map. n_clusters is rows * cols (one cluster per node).
    distance_func : str or callable, default='euclidean'
    is_similarity : bool, default=False
        Only for a custom callable.
    method : {'auto', 'batch', 'medoid'}, default='auto'
        'auto' uses 'batch' for 'euclidean', 'manhattan' and 'hausdorff' and 'medoid' otherwise.
    topology : {'rectangular', 'hexagonal'}, default='rectangular'
    T_max : float, optional
        Initial temperature. Default: half of the largest distance between two nodes, at least 1.
    T_min : float, default=0.3
        Final temperature. At 0.3 the kernel weight of a direct neighbor is exp(-1/0.18) ≈ 0.004 times
        that of the node itself, so the final map is close to a K-Means partition that keeps the
        topological order. A larger T_min gives a smoother map (lower topographic error) with more
        empty nodes and a higher quantization error.
    n_iter : int, default=30
        Number of temperature steps.
    max_inner : int, default=10
        At each temperature, the assignment and representation steps are repeated until the
        assignment no longer changes, at most this many times.
    init : {'pca', 'random'}, default='pca'
        'pca' places the initial prototypes on a regular grid in the plane of the first two principal
        components of the flattened bounds (for 'medoid': the sample nearest to each grid point);
        'random' uses randomly chosen samples.
    random_state : int, RandomState or None, default=None
    normalize_kernel : bool, default=True
        Scale each row of the kernel matrix to sum to 1. This is this library's choice: with the
        unscaled kernel, border and corner nodes have a smaller total weight and so win the assignment
        for many samples. In our tests on uniformly spread data (8 x 8 map), the unscaled kernel left up
        to 60 of 64 nodes empty with median and medoid prototypes, the scaled one none. Set False for the
        formula exactly as written above.

    Notes
    -----
    Median and medoid prototypes of different nodes can become identical while T is large; the
    scaled kernel lets the map unfold again as T decreases. Similarities that saturate (for example
    'jaccard', which is 0 for every pair of non-overlapping intervals, so the distance is 1) give the
    map little to order by and a noticeably weaker topological order.

    Attributes
    ----------
    labels_ : ndarray of shape (n_samples,)
        Node assigned to each sample (row-major index into the grid).
    centroids_ : ndarray of shape (n_nodes, n_dims, 2)
        Node prototypes.
    prototype_indices_ : ndarray of shape (n_nodes,) or None
        For the dissimilarity SOM, the training samples used as prototypes.
    coordinates_ : ndarray of shape (n_nodes, 2)
        Planar coordinates of the nodes (neighbors at distance 1).
    objective_ : float
        J at the final temperature.
    objective_history_ : list of (int, float)
        (temperature step, J) after every assignment and every representation step. Within one
        temperature step the values never increase.
    temperatures_ : ndarray of shape (n_iter,)
    quantization_error_ : float
        Mean distance (as given by distance_func) of the samples to their node prototype.
    topographic_error_ : float
        Share of the samples whose nearest and second-nearest prototypes are not neighbors on the grid.
    hits_ : ndarray of shape (n_nodes,)
        Number of samples assigned to each node.
    """

    def __init__(self, grid=(5, 5), distance_func='euclidean', is_similarity=False, method='auto',
                 topology='rectangular', T_max=None, T_min=0.3, n_iter=30, max_inner=10, init='pca',
                 random_state=None, normalize_kernel=True):
        rows, cols = (int(g) for g in grid)
        if rows < 1 or cols < 1 or rows * cols < 2:
            raise ValueError(f"grid must have at least 2 nodes, got {grid}")
        super().__init__(n_clusters=rows * cols, distance_func=distance_func, is_similarity=is_similarity)
        if method not in ('auto', 'batch', 'medoid'):
            raise ValueError(f"method must be 'auto', 'batch' or 'medoid', got {method!r}")
        if method == 'batch' and distance_func not in BATCH_DISTANCES:
            raise ValueError(f"method='batch' needs one of {BATCH_DISTANCES}; use 'medoid' for {distance_func!r}")
        if init not in ('pca', 'random'):
            raise ValueError(f"init must be 'pca' or 'random', got {init!r}")
        if T_min <= 0 or (T_max is not None and T_max < T_min):
            raise ValueError("Need 0 < T_min <= T_max")
        self.grid = (rows, cols)
        self.method = method
        self._method = method if method != 'auto' else (
            'batch' if distance_func in BATCH_DISTANCES else 'medoid')
        self.topology = topology
        self.coordinates_ = grid_coordinates(rows, cols, topology)
        diff = self.coordinates_[:, None, :] - self.coordinates_[None, :, :]
        self._grid_dist2 = (diff ** 2).sum(axis=2)
        self.T_max = T_max
        self.T_min = T_min
        self.n_iter = n_iter
        self.max_inner = max_inner
        self.init = init
        self.random_state = random_state
        self.normalize_kernel = normalize_kernel
        self.prototype_indices_ = None
        self.objective_ = None
        self.objective_history_ = None
        self.temperatures_ = None
        self.quantization_error_ = None
        self.topographic_error_ = None
        self.hits_ = None
        self._T_final = None

    # ------------------------------------------------------------------ geometry
    @property
    def n_nodes(self):
        return self.grid[0] * self.grid[1]

    def kernel(self, T):
        """
        (n_nodes, n_nodes) neighborhood weights K_T(delta(r, s)), each row scaled to sum to 1.

        Without the scaling, a border node r has a smaller sum_s K_T(delta(r, s)) than an interior
        node, so the assignment rule favors border and corner nodes for every sample.
        """
        K = np.exp(-self._grid_dist2 / (2.0 * T ** 2))
        return K / K.sum(axis=1, keepdims=True) if self.normalize_kernel else K

    def neighbors(self):
        """Boolean (n_nodes, n_nodes) matrix of directly adjacent nodes."""
        return np.isclose(self._grid_dist2, 1.0)

    def _temperatures(self):
        T_max = self.T_max
        if T_max is None:
            T_max = max(1.0, np.sqrt(self._grid_dist2.max()) / 2.0, self.T_min)
        if self.n_iter == 1:
            return np.array([self.T_min])
        return T_max * (self.T_min / T_max) ** (np.arange(self.n_iter) / (self.n_iter - 1))

    # ------------------------------------------------------------------ batch SOM
    @staticmethod
    def _features(intervals, distance):
        """Features in which the batch distance is a plain (squared) L2 or L1 distance."""
        if distance == 'hausdorff':
            mid = intervals.mean(axis=2)
            half = (intervals[..., 1] - intervals[..., 0]) / 2.0
            return np.concatenate([mid, half], axis=1)
        return intervals.reshape(len(intervals), -1)

    @staticmethod
    def _to_intervals(F, distance, n_dims):
        if distance == 'hausdorff':
            mid, half = F[:, :n_dims], F[:, n_dims:]
            return np.stack([mid - half, mid + half], axis=2)
        return F.reshape(len(F), n_dims, 2)

    def _batch_dissimilarities(self, F, W):
        """(n, n_nodes) values of d(x_i, w_s) used in the objective."""
        if self.distance_func == 'euclidean':
            d = (F ** 2).sum(1)[:, None] - 2 * F @ W.T + (W ** 2).sum(1)[None, :]
            return np.maximum(d, 0.0)
        from scipy.spatial.distance import cdist
        return cdist(F, W, 'cityblock')

    def _batch_prototypes(self, F, labels, K):
        """Exact representation step: weighted mean or weighted median, weights K[labels[i], s]."""
        weights = K[labels].T                                   # (n_nodes, n)
        if self.distance_func == 'euclidean':
            return (weights @ F) / weights.sum(axis=1, keepdims=True)
        return weighted_median(F, weights)

    # ------------------------------------------------------------------ shared
    @staticmethod
    def _assign(Dw, K):
        """Generalized assignment: the node r minimizing sum_s K[r, s] Dw[i, s]."""
        cost = Dw @ K.T
        labels = np.argmin(cost, axis=1)
        return labels, float(cost[np.arange(len(labels)), labels].sum())

    def _pca_grid(self, flat):
        """Initial prototypes on a grid in the plane of the first two principal components."""
        mean = flat.mean(axis=0)
        U, S, Vt = np.linalg.svd(flat - mean, full_matrices=False)
        n = len(flat)
        sd = S[:2] / np.sqrt(max(n - 1, 1))
        if len(sd) < 2:
            sd = np.append(sd, 0.0)
            Vt = np.vstack([Vt, np.zeros_like(Vt[0])])
        coords = self.coordinates_ - self.coordinates_.mean(axis=0)
        span = np.ptp(self.coordinates_, axis=0)
        span[span == 0] = 1.0
        coords = coords / span * 2.0                              # each axis in [-1, 1]
        # The longer map side follows the first principal component
        if span[1] > span[0]:
            coords = coords[:, ::-1]
        return mean + coords[:, :1] * 2 * sd[0] * Vt[0] + coords[:, 1:2] * 2 * sd[1] * Vt[1]

    def _rng(self):
        if isinstance(self.random_state, np.random.RandomState):
            return self.random_state
        return np.random.RandomState(self.random_state)

    def _distances(self, a, b=None):
        return distance_matrix(self.distance_function, a, b, self.isSim)

    # ------------------------------------------------------------------ API
    def fit(self, intervals):
        """Train the map on interval data of shape (n_samples, n_dims, 2)."""
        intervals = np.asarray(intervals, dtype=np.float64)
        if intervals.ndim != 3 or intervals.shape[2] != 2:
            raise ValueError(f"intervals must have shape (n_samples, n_dims, 2), got {intervals.shape}")
        n, n_dims = intervals.shape[:2]
        rng = self._rng()
        temps = self._temperatures()
        history = []

        if self._method == 'batch':
            F = self._features(intervals, self.distance_func)
            if self.init == 'pca':
                W = self._pca_grid(F)
            else:
                W = F[rng.choice(n, self.n_nodes, replace=n < self.n_nodes)].copy()
            labels = None
            for t, T in enumerate(temps):
                K = self.kernel(T)
                for _ in range(self.max_inner):
                    new_labels, J = self._assign(self._batch_dissimilarities(F, W), K)
                    history.append((t, J))
                    if labels is not None and np.array_equal(new_labels, labels):
                        break
                    labels = new_labels
                    W = self._batch_prototypes(F, labels, K)
                    history.append((t, self._assign_cost(self._batch_dissimilarities(F, W), K, labels)))
            self.centroids_ = self._to_intervals(W, self.distance_func, n_dims)
            self.prototype_indices_ = None
            Dw = self._batch_dissimilarities(F, W)
        else:
            D = self._distances(intervals)
            D = (D + D.T) / 2.0
            np.fill_diagonal(D, 0.0)
            if self.init == 'pca':
                targets = self._pca_grid(intervals.reshape(n, -1))
                flat = intervals.reshape(n, -1)
                proto = np.argmin(((flat[:, None, :] - targets[None]) ** 2).sum(2), axis=0)
            else:
                proto = rng.choice(n, self.n_nodes, replace=n < self.n_nodes)
            labels = None
            for t, T in enumerate(temps):
                K = self.kernel(T)
                for _ in range(self.max_inner):
                    new_labels, J = self._assign(D[:, proto], K)
                    history.append((t, J))
                    if labels is not None and np.array_equal(new_labels, labels):
                        break
                    labels = new_labels
                    # cost[j, s] = sum_i K[labels_i, s] D[i, j]: candidate j as prototype of node s
                    proto = np.argmin(D.T @ K[labels], axis=0)
                    history.append((t, self._assign_cost(D[:, proto], K, labels)))
            self.prototype_indices_ = proto
            self.centroids_ = intervals[proto].copy()
            Dw = D[:, proto]

        K = self.kernel(temps[-1])
        self.labels_, self.objective_ = self._assign(Dw, K)
        self.labels_ = self.labels_.astype(np.int32)
        self.objective_history_ = history
        self.temperatures_ = temps
        self._T_final = temps[-1]
        self.train_data = intervals
        self._quality(intervals)
        if np.any(self.hits_ == 0):
            logger.info(f"{int(np.sum(self.hits_ == 0))} of {self.n_nodes} nodes have no samples")
        return self

    @staticmethod
    def _assign_cost(Dw, K, labels):
        return float((Dw @ K.T)[np.arange(len(labels)), labels].sum())

    def _quality(self, intervals):
        d = self._distances(intervals, self.centroids_)            # library distance, not squared
        self.quantization_error_ = float(d[np.arange(len(d)), self.labels_].mean())
        order = np.argsort(d, axis=1)[:, :2]
        self.topographic_error_ = float(np.mean(~self.neighbors()[order[:, 0], order[:, 1]]))
        self.hits_ = np.bincount(self.labels_, minlength=self.n_nodes)

    def predict(self, intervals):
        """Assign samples to nodes with the same rule as training (kernel at the final temperature)."""
        if self.centroids_ is None:
            raise RuntimeError("Model not fitted yet. Call fit() first.")
        intervals = np.asarray(intervals, dtype=np.float64)
        if self._method == 'batch':
            Dw = self._batch_dissimilarities(self._features(intervals, self.distance_func),
                                             self._features(self.centroids_, self.distance_func))
        else:
            Dw = self._distances(intervals, self.centroids_)
        return self._assign(Dw, self.kernel(self._T_final))[0].astype(np.int32)

    def fit_predict(self, intervals):
        return self.fit(intervals).labels_

    def u_matrix(self):
        """
        Mean distance (as given by distance_func) of each node prototype to the prototypes of its
        direct neighbors, shape (n_nodes,). High values mark cluster borders on the map.
        """
        if self.centroids_ is None:
            raise RuntimeError("Model not fitted yet. Call fit() first.")
        d = self._distances(self.centroids_)
        nb = self.neighbors()
        return np.array([d[s, nb[s]].mean() if nb[s].any() else 0.0 for s in range(self.n_nodes)])

    def _clone(self, grid=None, distance_func=None, is_similarity=None):
        same_func = distance_func is None or distance_func is self.distance_func
        return self.__class__(
            grid=self.grid if grid is None else grid,
            distance_func=self.distance_func if same_func else distance_func,
            is_similarity=self.isSim if same_func else bool(is_similarity),
            method=self.method if same_func else 'auto', topology=self.topology, T_max=self.T_max,
            T_min=self.T_min, n_iter=self.n_iter, max_inner=self.max_inner, init=self.init,
            random_state=self.random_state, normalize_kernel=self.normalize_kernel,
        )

    def compute_metrics_for_k_range(self, intervals, min_clusters=2, max_clusters=10,
                                    metrics=['distortion', 'silhouette', 'calinski_harabasz', 'davies_bouldin', 'dunn'],
                                    distance_func=None, is_similarity=False, **kwargs):
        """
        Fit one map per number of nodes k in [min_clusters, max_clusters], using a 1 x k grid, and compute
        the requested indices on the node partition. A SOM is normally read with many more nodes than
        clusters (see u_matrix), so treat these values with care.
        """
        from interClusLib.evaluation import EVALUATION
        for metric in metrics:
            if metric not in EVALUATION:
                raise ValueError(f"Unknown metric: {metric}. Available options: {list(EVALUATION.keys())}")
        results = {metric: {} for metric in metrics}
        for k in range(min_clusters, max_clusters + 1):
            model = self._clone((1, k), distance_func, is_similarity)
            try:
                model.fit(intervals)
            except Exception as e:
                warnings.warn(f"Error fitting map for k={k}: {e}")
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
        """Fit a 1 x k map and return (labels, prototypes); usable as GapStatistic's cluster_func."""
        model = self._clone((1, k)).fit(data)
        return model.labels_, model.centroids_
