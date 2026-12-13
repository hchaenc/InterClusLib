import numpy as np
from interClusLib.metric import distance_matrix
from interClusLib.clustering.AbstractIntervalClustering import AbstractIntervalClustering
import warnings
import logging

logger = logging.getLogger(__name__)

class IntervalKMeans(AbstractIntervalClustering):
    """
    An optimized K-Means clustering algorithm for interval data.
    
    This implementation features vectorized operations, multiple initialization 
    strategies, and improved performance for large datasets.
    
    Parameters
    ----------
    n_clusters : int, default=3
        Number of clusters to find.
    max_iter : int, default=100
        Maximum number of iterations.
    tol : float, default=1e-4
        Tolerance for convergence.
    distance_func : str or callable, default='euclidean'
        Distance function name or custom function.
    is_similarity : bool, default=False
        Only for a custom callable: True if it returns a similarity rather than a distance.
    init : str, default='k-means++'
        Initialization method ('random' or 'k-means++').
    n_init : int, default=10
        Number of time the k-means algorithm will be run with different centroid seeds.
    random_state : int or RandomState, default=42
        Random seed or RandomState for initialization.
    center : {'auto', 'mean', 'median'}, default='auto'
        How a cluster center is computed from its samples.

        - 'mean': mean of the lower bounds and mean of the upper bounds. Exact for 'euclidean'
          (minimizes the sum of squared distances).
        - 'median': exact for 'hausdorff' and 'manhattan', which are L1 distances: for 'hausdorff'
          the median midpoint and median half-width, for any other measure the median lower and
          median upper bound. The algorithm then minimizes the sum of (unsquared) distances,
          as in Chavent & Lechevallier (2002) and de Souza & de Carvalho (2004).
        - 'auto': 'median' for 'hausdorff' and 'manhattan', 'mean' otherwise.

    Attributes
    ----------
    labels_ : ndarray of shape (n_samples,)
    centroids_ : ndarray of shape (n_clusters, n_dims, 2)
    inertia_ : float
        Sum of squared distances of the samples to their centers.
    objective_ : float
        The criterion the algorithm minimizes, used to pick the best of the ``n_init`` runs:
        equal to ``inertia_`` for mean centers, and the sum of (unsquared) distances for median centers.

    Notes
    -----
    With ``center='auto'``, the center update is exact for 'euclidean', 'hausdorff' and 'manhattan',
    so the objective never increases between iterations. For other distances and for similarities
    the mean center is an approximation and the objective can increase; use IntervalKMedoids for
    an exact method with any measure.
    """

    def __init__(self, n_clusters=3, max_iter=100, tol=1e-4, distance_func='euclidean', 
                 init='k-means++', n_init=10, random_state=42, is_similarity=False, center='auto'):
        # Call parent class constructor
        super().__init__(n_clusters=n_clusters, distance_func=distance_func, is_similarity=is_similarity)

        if center not in ('auto', 'mean', 'median'):
            raise ValueError(f"center must be 'auto', 'mean' or 'median', got {center!r}")
        self.center = center
        if center == 'auto':
            center = 'median' if distance_func in ('hausdorff', 'manhattan') else 'mean'
        self._center_kind = center
        
        self.max_iter = max_iter
        self.tol = tol
        self.init = init
        self.n_init = n_init
        
        if isinstance(random_state, np.random.RandomState):
            self.random_state = random_state
        else:
            try:
                self.random_state = np.random.RandomState(random_state)
            except:
                warnings.warn(f"Could not use random_state={random_state}, using default seed 42 instead")
                self.random_state = np.random.RandomState(42)

    def _init_centroids_random(self, intervals):
        """
        Initialize cluster centroids by randomly picking samples from 'intervals'.
        
        Parameters
        ----------
        intervals : ndarray
            Interval data with shape (n_samples, n_dims, 2)
            
        Returns
        -------
        ndarray
            Initial centroids with shape (n_clusters, n_dims, 2)
        """
        n_samples = intervals.shape[0]
        # Randomly choose k distinct samples as initial centroids
        indices = self.random_state.choice(n_samples, self.n_clusters, replace=False)
        centroids = intervals[indices].copy()
        return centroids

    def _init_centroids_plus_plus(self, intervals):
        """
        Initialize centroids using K-means++ algorithm for better initial placement.
        
        Parameters
        ----------
        intervals : ndarray
            Interval data with shape (n_samples, n_dims, 2)
            
        Returns
        -------
        ndarray
            Initial centroids with shape (n_clusters, n_dims, 2)
        """
        n_samples, n_dims, _ = intervals.shape
        centroids = np.zeros((self.n_clusters, n_dims, 2))
        
        # Choose first centroid randomly
        centroids[0] = intervals[self.random_state.randint(n_samples)]
        
        # Choose remaining centroids. The distance of every sample to its nearest centroid is updated
        # with one batch call per new centroid instead of n_samples * k single calls.
        min_dist = np.full(n_samples, np.inf)
        for k in range(1, self.n_clusters):
            new_dist = distance_matrix(self.distance_function, intervals, centroids[k - 1:k], self.isSim)[:, 0]
            min_dist = np.minimum(min_dist, new_dist)

            # Choose next centroid with probability proportional to squared distance
            distances_squared = min_dist ** 2
            probabilities = distances_squared / np.sum(distances_squared)
            cumulative_probs = np.cumsum(probabilities)
            r = self.random_state.rand()
            next_centroid_idx = np.searchsorted(cumulative_probs, r)
            centroids[k] = intervals[next_centroid_idx]
        
        return centroids

    def _init_centroids(self, intervals):
        """
        Initialize cluster centroids using the specified method.
        
        Parameters
        ----------
        intervals : ndarray
            Interval data with shape (n_samples, n_dims, 2)
            
        Returns
        -------
        ndarray
            Initial centroids with shape (n_clusters, n_dims, 2)
        """
        if self.init == 'k-means++':
            return self._init_centroids_plus_plus(intervals)
        elif self.init == 'random':
            return self._init_centroids_random(intervals)
        else:
            raise ValueError(f"Unknown initialization method: {self.init}")

    def _compute_centroid(self, intervals_in_cluster):
        """
        Compute the centroid of intervals in one cluster.
        
        Parameters
        ----------
        intervals_in_cluster : ndarray
            Interval data with shape (k, n_dims, 2)
            
        Returns
        -------
        ndarray
            Centroid with shape (n_dims, 2)
        """
        if len(intervals_in_cluster) == 0:
            # Return zero centroid if cluster is empty
            return np.zeros((intervals_in_cluster.shape[1], intervals_in_cluster.shape[2]))
        if self._center_kind == 'mean':
            # Mean of lower bounds, mean of upper bounds dimension-wise
            return np.mean(intervals_in_cluster, axis=0)
        if self.distance_func == 'hausdorff':
            # Hausdorff = |Δmidpoint| + |Δhalf-width| per dimension, minimized by the medians
            mid = np.median(intervals_in_cluster.mean(axis=2), axis=0)
            half = np.median((intervals_in_cluster[..., 1] - intervals_in_cluster[..., 0]) / 2, axis=0)
            return np.stack([mid - half, mid + half], axis=-1)
        # L1 on the bounds is minimized by the bound-wise median (lower <= upper is preserved)
        return np.median(intervals_in_cluster, axis=0)
    
    def _assign_clusters(self, intervals, centroids):
        """
        Assign each sample to the nearest centroid (highest similarity for similarity measures).
        
        Parameters
        ----------
        intervals : ndarray
            Interval data with shape (n_samples, n_dims, 2)
        centroids : ndarray
            Centroid data with shape (n_clusters, n_dims, 2)
            
        Returns
        -------
        ndarray
            Cluster labels with shape (n_samples,)
        """
        dist = distance_matrix(self.distance_function, intervals, centroids, self.isSim)
        return np.argmin(dist, axis=1).astype(np.int32)
    
    def _compute_inertia(self, intervals, labels, centroids):
        """
        Compute the within-cluster sum of squared distances (inertia).
        
        Parameters
        ----------
        intervals : ndarray
            Interval data with shape (n_samples, n_dims, 2)
        labels : ndarray
            Cluster labels with shape (n_samples,)
        centroids : ndarray
            Centroid data with shape (n_clusters, n_dims, 2)
            
        Returns
        -------
        float
            Inertia value
        """
        dist = distance_matrix(self.distance_function, intervals, centroids, self.isSim)
        return float(np.sum(dist[np.arange(len(intervals)), labels] ** 2))

    def _compute_objective(self, intervals, labels, centroids):
        """Criterion minimized by the algorithm: sum of squared distances (mean) or of distances (median)."""
        dist = distance_matrix(self.distance_function, intervals, centroids, self.isSim)
        own = dist[np.arange(len(intervals)), labels]
        return float(np.sum(own ** 2)) if self._center_kind == 'mean' else float(np.sum(own))

    def _fit_single(self, intervals):
        """
        Perform a single run of K-means clustering.
        
        Parameters
        ----------
        intervals : ndarray
            Interval data with shape (n_samples, n_dims, 2)
            
        Returns
        -------
        tuple
            (labels, centroids, inertia, n_iter) - Results of single run
        """
        # 1. Initialize centroids
        centroids = self._init_centroids(intervals)
        prev_labels = None

        for iteration in range(self.max_iter):
            # 2. Assign clusters using vectorized method
            labels = self._assign_clusters(intervals, centroids)

            # 3. Check for convergence (no change in labels)
            if prev_labels is not None and np.array_equal(labels, prev_labels):
                break
            prev_labels = labels.copy()

            # 4. Compute new centroids
            new_centroids = np.zeros_like(centroids)
            for k in range(self.n_clusters):
                cluster_points = intervals[labels == k]
                if len(cluster_points) > 0:
                    new_centroids[k] = self._compute_centroid(cluster_points)
                else:
                    # If no points assigned, keep previous centroid
                    new_centroids[k] = centroids[k]

            # 5. Check for convergence (centroid shift)
            centroid_shift = np.sum((centroids - new_centroids)**2)
            centroids = new_centroids
            if centroid_shift < self.tol:
                break

        # Assignment that matches the final centers, then the criteria
        labels = self._assign_clusters(intervals, centroids)
        inertia = self._compute_inertia(intervals, labels, centroids)
        objective = self._compute_objective(intervals, labels, centroids)
        
        return labels, centroids, inertia, objective, iteration + 1
    
    def fit(self, intervals):
        """
        Fit the K-Means model to the interval data.
        
        Parameters
        ----------
        intervals : ndarray
            Interval data to cluster with shape (n_samples, n_dims, 2)
            
        Returns
        -------
        self : object
            Fitted estimator.
        """
        intervals = np.asarray(intervals, dtype=np.float64)
        
        if intervals.shape[0] < self.n_clusters:
            raise ValueError(f"Number of samples ({intervals.shape[0]}) must be >= n_clusters ({self.n_clusters})")
        
        best_objective = np.inf
        best_inertia = np.inf
        best_labels = None
        best_centroids = None
        best_n_iter = 0
        
        # Run multiple initializations and keep the best result
        for init_run in range(self.n_init):
            try:
                # Use different random seed for each initialization
                original_state = self.random_state.get_state()
                self.random_state.seed(self.random_state.randint(0, 2**31) + init_run)
                
                labels, centroids, inertia, objective, n_iter = self._fit_single(intervals)
                
                # Restore random state
                self.random_state.set_state(original_state)
                
                if objective < best_objective:
                    best_objective = objective
                    best_inertia = inertia
                    best_labels = labels
                    best_centroids = centroids
                    best_n_iter = n_iter
                    
            except Exception as e:
                warnings.warn(f"Initialization {init_run} failed: {e}")
                continue

        if best_labels is None:
            raise RuntimeError("All initializations failed")

        # Save final results
        self.train_data = intervals
        self.centroids_ = best_centroids
        self.labels_ = best_labels
        self.inertia_ = best_inertia
        self.objective_ = best_objective
        self.n_iter_ = best_n_iter
        
        return self

    def predict(self, intervals):
        """
        Predict cluster labels for new interval data.
        
        Parameters
        ----------
        intervals : ndarray
            Interval data with shape (n_samples, n_dims, 2)
            
        Returns
        -------
        ndarray
            Predicted cluster labels with shape (n_samples,)
        """
        if self.centroids_ is None:
            raise RuntimeError("Model not fitted yet. Call fit() first.")
        
        intervals = np.asarray(intervals, dtype=np.float64)
        return self._assign_clusters(intervals, self.centroids_)

    def fit_predict(self, intervals):
        """
        Fit the model and predict cluster labels.
        
        Parameters
        ----------
        intervals : ndarray
            Interval data with shape (n_samples, n_dims, 2)
            
        Returns
        -------
        ndarray
            Cluster labels with shape (n_samples,)
        """
        return self.fit(intervals).labels_

    def compute_metrics_for_k_range(self, intervals, min_clusters=2, max_clusters=10, 
                               metrics=['distortion', 'silhouette', 'calinski_harabasz', 'davies_bouldin', 'dunn'],
                               distance_func=None, max_iter=None, tol=None, random_state=None, n_init=None):
        """
        Compute evaluation metrics for a range of cluster numbers.
        
        Parameters
        ----------
        intervals : ndarray
            Interval data with shape (n_samples, n_dims, 2)
        min_clusters : int, default=2
            Minimum number of clusters to evaluate
        max_clusters : int, default=10
            Maximum number of clusters to evaluate
        metrics : list, default=['distortion', 'silhouette', 'calinski_harabasz', 'davies_bouldin', 'dunn']
            Metrics to compute
        distance_func : str, default=None
            Distance function name. If None, uses the current instance's distance function.
        max_iter : int, default=None
            Maximum number of iterations. If None, uses the current instance's value.
        tol : float, default=None
            Convergence tolerance. If None, uses the current instance's value.
        random_state : int, default=None
            Random seed. If None, uses the current instance's value.
        n_init : int, default=None
            Number of initializations. If None, uses the current instance's value.
        
        Returns
        -------
        dict
            Dictionary where keys are metric names and values are dictionaries 
            mapping k values to metric results
        """
        from interClusLib.evaluation import EVALUATION
        
        # Check if requested metrics are valid
        for metric in metrics:
            if metric not in EVALUATION:
                raise ValueError(f"Unknown metric: {metric}. Available options: {list(EVALUATION.keys())}")
        
        # Use current instance parameters if not specified
        distance_func = distance_func or self.distance_func
        max_iter = max_iter or self.max_iter
        tol = tol or self.tol
        n_init = n_init or self.n_init
        random_state = random_state if random_state is not None else (
            self.random_state.randint(0, 10000) if isinstance(self.random_state, np.random.RandomState) 
            else self.random_state
        )
        
        # A custom callable keeps this model's similarity flag only if it is the same function
        metric_is_sim = self.isSim if distance_func is self.distance_func else False

        # Initialize results dictionary
        results = {metric: {} for metric in metrics}
        
        # Compute metrics for each k value
        for k in range(min_clusters, max_clusters + 1):
            logger.info(f"Computing metrics for k={k}...")
            
            try:
                model = self.__class__(
                    n_clusters=k,
                    max_iter=max_iter,
                    tol=tol,
                    distance_func=distance_func,
                    init=self.init,
                    n_init=n_init,
                    random_state=random_state,
                    is_similarity=metric_is_sim,
                    center=self.center
                )
                model.fit(intervals)
                
                # Calculate all requested metrics
                for metric in metrics:
                    try:
                        metric_func = EVALUATION[metric]
                        metric_value = metric_func(
                            data=intervals,
                            labels=model.labels_,
                            centers=model.centroids_,
                            metric=distance_func,
                            is_similarity=metric_is_sim
                        )
                        results[metric][k] = metric_value
                    except Exception as e:
                        warnings.warn(f"Error calculating {metric} for k={k}: {e}")
                        
            except Exception as e:
                warnings.warn(f"Error fitting model for k={k}: {e}")
        
        return results

    def cluster_and_return(self, data, k):
        """
        Run K-Means clustering algorithm on data and return labels and centroids.
        
        Parameters
        ----------
        data : ndarray
            Interval data with shape (n_samples, n_dims, 2)
        k : int
            Number of clusters
            
        Returns
        -------
        tuple
            (labels, centroids) - Cluster labels and centroids
        """
        model = self.__class__(
            n_clusters=k,
            max_iter=self.max_iter,
            tol=self.tol,
            distance_func=self.distance_func,
            init=self.init,
            n_init=self.n_init,
            random_state=self.random_state,
            is_similarity=self.isSim,
            center=self.center
        )
        model.fit(data)
        return model.labels_, model.centroids_