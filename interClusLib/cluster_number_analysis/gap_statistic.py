"""
Gap Statistic implementation module with modified optimal k selection
"""
import numpy as np
import matplotlib.pyplot as plt
from .base_evaluator import ClusterEvaluationMethod

class GapStatistic(ClusterEvaluationMethod):
    """Gap Statistic implementation class"""
    
    def __init__(self, min_clusters=2, max_clusters=20, n_refs=10, random_state=None):
        """
        Initialize the Gap Statistic.
        
        Parameters:
        min_clusters: int, minimum number of clusters to consider
        max_clusters: int, maximum number of clusters to consider
        n_refs: int, number of reference datasets
        random_state: int, random seed
        """
        super().__init__(min_clusters, max_clusters)
        self.n_refs = n_refs
        self.random_state = random_state
        self.gap_stats = None
        self.ref_dispersions = None
    
    def evaluate(self, eval_data, raw_data=None, cluster_func=None):
        """
        Use the Gap Statistic (Tibshirani, Walther & Hastie, 2001) to determine the optimal number of clusters.

        Gap(k) = E*[log W*_k] - log W_k, where W_k is the within-cluster dispersion of the data and
        E*[log W*_k] its expectation under a uniform reference distribution. Both are computed in the
        same way, by clustering with ``cluster_func``.

        Parameters:
        eval_data: dict {k: value} or array of (k, value); only the k values are used, to choose which
                   cluster numbers to evaluate
        raw_data: interval data with shape (n_samples, n_dims, 2)
        cluster_func: function(data, k) -> (labels, centers), e.g. ``model.cluster_and_return``

        Returns:
        int: smallest k such that Gap(k) >= Gap(k+1) - s_{k+1}
        """
        if raw_data is None or cluster_func is None:
            raise ValueError(
                "GapStatistic needs raw_data and cluster_func: the reference distribution is built "
                "by clustering uniformly generated reference data."
            )

        data = self._validate_and_format_data(eval_data)
        self.eval_results = data
        k_values = data[:, 0].astype(int)
        raw_data = np.asarray(raw_data, dtype=np.float64)

        self.gap_stats, self.ref_dispersions = self._compute_gap_statistic(raw_data, k_values, cluster_func)

        # s_k = sd_k * sqrt(1 + 1/B)
        sdk = np.std(self.ref_dispersions, axis=0) * np.sqrt(1 + 1 / self.n_refs)

        for i in range(len(k_values) - 1):
            if self.gap_stats[i] >= self.gap_stats[i + 1] - sdk[i + 1]:
                self.optimal_k = int(k_values[i])
                break
        else:
            self.optimal_k = int(k_values[-1])

        return self.optimal_k

    @staticmethod
    def _log_dispersion(data, labels, centers, k):
        """log of the within-cluster sum of squared (Euclidean, on both bounds) distances to the centers."""
        dispersion = 0.0
        for c in range(k):
            cluster_points = data[labels == c]
            if len(cluster_points) > 0:
                dispersion += np.sum((cluster_points - centers[c]) ** 2)
        return np.log(dispersion) if dispersion > 0 else 0.0

    def _reference_data(self, data, rng):
        """
        Uniform reference data over the range of the observed intervals.

        Midpoints and half-widths are drawn uniformly (per dimension) within their observed ranges,
        so every generated interval is valid (lower <= upper).
        """
        mid = (data[..., 0] + data[..., 1]) / 2
        half = (data[..., 1] - data[..., 0]) / 2
        ref_mid = rng.uniform(mid.min(axis=0), mid.max(axis=0), size=mid.shape)
        ref_half = rng.uniform(half.min(axis=0), half.max(axis=0), size=half.shape)
        return np.stack([ref_mid - ref_half, ref_mid + ref_half], axis=-1)

    def _compute_gap_statistic(self, data, k_values, cluster_func):
        """
        Compute the Gap Statistic using uniform reference data.

        Returns:
        tuple: (gap_stats, ref_log_dispersions) with shapes (n_k,) and (n_refs, n_k)
        """
        rng = np.random.RandomState(self.random_state)

        log_dispersions = np.zeros(len(k_values))
        for j, k in enumerate(k_values):
            labels, centers = cluster_func(data, k)
            log_dispersions[j] = self._log_dispersion(data, labels, centers, k)

        ref_log_dispersions = np.zeros((self.n_refs, len(k_values)))
        for i in range(self.n_refs):
            ref_data = self._reference_data(data, rng)
            for j, k in enumerate(k_values):
                labels, centers = cluster_func(ref_data, k)
                ref_log_dispersions[i, j] = self._log_dispersion(ref_data, labels, centers, k)

        self.log_dispersions = log_dispersions
        gap_stats = np.mean(ref_log_dispersions, axis=0) - log_dispersions
        return gap_stats, ref_log_dispersions

    def plot_gap(self, figsize=(10, 6)):
        """
        Plot Gap Statistic graph
        
        Parameters:
        figsize: tuple, figure size
        
        Returns:
        plt: matplotlib figure object
        """
        if self.gap_stats is None:
            raise ValueError("Must run evaluate method first")
        
        plt.figure(figsize=figsize)
        
        k_values = self.eval_results[:, 0].astype(int)
        
        # Calculate standard error
        sdk = np.std(self.ref_dispersions, axis=0) * np.sqrt(1 + 1/self.n_refs)
        
        plt.errorbar(k_values, self.gap_stats, yerr=sdk, fmt='o-', capsize=5)
        plt.axvline(x=self.optimal_k, color='red', linestyle='--', 
                  label=f'Optimal k={self.optimal_k}')
        
        # Annotate the change in gap statistic between consecutive k
        if len(k_values) > 1:
            gap_increases = np.diff(self.gap_stats)
            for i in range(len(gap_increases)):
                plt.annotate(f'{gap_increases[i]:+.2f}', 
                           xy=((k_values[i] + k_values[i+1])/2, 
                               (self.gap_stats[i] + self.gap_stats[i+1])/2),
                           xytext=(0, 10),
                           textcoords='offset points',
                           ha='center',
                           fontsize=8)
        
        plt.grid(True, alpha=0.3)
        plt.xlabel('Number of Clusters')
        plt.ylabel('Gap Statistic')
        plt.title('Gap Statistic Method')
        plt.legend()
        
        return plt