"""
Elbow Method implementation module
"""
import numpy as np
from scipy.signal import savgol_filter
from .base_evaluator import ClusterEvaluationMethod

class ElbowMethod(ClusterEvaluationMethod):
    """Elbow Method implementation class"""
    
    def __init__(self, min_clusters=2, max_clusters=20, second_derivative=False, smooth=False):
        """
        Initialize the Elbow Method.
        
        Parameters:
        min_clusters: int, minimum number of clusters to consider
        max_clusters: int, maximum number of clusters to consider
        second_derivative: bool, whether to use the second derivative method
        smooth: bool, whether to apply data smoothing
        """
        super().__init__(min_clusters, max_clusters)
        self.second_derivative = second_derivative
        self.smooth = smooth
    
    def evaluate(self, eval_data):
        """
        Use the Elbow Method to determine the optimal number of clusters.
        
        Parameters:
        eval_data: dict or array, containing cluster counts and corresponding evaluation metrics
        
        Returns:
        int: optimal number of clusters
        """
        data = self._validate_and_format_data(eval_data)
        
        x = data[:, 0]
        y = data[:, 1]
        
        # Apply data smoothing (optional)
        if self.smooth and len(y) >= 5:
            window_length = min(5, len(y) - 2)
            if window_length % 2 == 0:  # savgol_filter requires odd window length
                window_length += 1
            y_smooth = savgol_filter(y, window_length=window_length, polyorder=2)
        else:
            y_smooth = y
            
        # Rescale both axes to [0, 1] so the result does not depend on the metric's units
        x_n = self._rescale(x)
        y_n = self._rescale(y_smooth)

        if self.second_derivative:
            # Second differences of the rescaled curve; second_diffs[i] belongs to x[i + 1]
            diffs = np.diff(y_n) / np.diff(x_n)
            second_diffs = np.diff(diffs)

            # A convex curve (e.g. decreasing distortion) bends most where the second difference is
            # largest; a concave curve (e.g. increasing explained variance) where it is smallest.
            if np.sum(second_diffs) >= 0:
                idx = np.argmax(second_diffs) + 1
            else:
                idx = np.argmin(second_diffs) + 1
        else:
            # Maximum curvature  k = |y''| / (1 + y'^2)^(3/2)  of the rescaled curve
            dy = np.gradient(y_n, x_n)
            d2y = np.gradient(dy, x_n)
            curvature = np.abs(d2y) / (1 + dy ** 2) ** 1.5

            # The end points only have one-sided derivatives and cannot be an elbow
            if len(curvature) >= 3:
                idx = np.argmax(curvature[1:-1]) + 1
            else:
                idx = np.argmax(curvature)

        self.optimal_k = int(x[idx])

        self.eval_results = data
        return self.optimal_k

    @staticmethod
    def _rescale(values):
        """Linearly map values to [0, 1]; a constant series maps to all zeros."""
        values = np.asarray(values, dtype=float)
        span = values.max() - values.min()
        return (values - values.min()) / span if span > 0 else np.zeros_like(values)
