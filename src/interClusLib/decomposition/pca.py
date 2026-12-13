import numpy as np


class IntervalPCA:
    """
    Principal component analysis of interval data (Cazes, Chouakria, Diday & Schektman, 1997).

    Every sample is a hyperrectangle. The principal axes are computed from points that represent the
    rectangles, and each rectangle is then projected onto the axes with interval arithmetic: the
    projection of a rectangle on a unit axis c is the interval

        [ sum_j min(c_j l_j, c_j u_j),  sum_j max(c_j l_j, c_j u_j) ]

    (after centering and scaling), which is exactly the range of the projections of its vertices.
    On a principal plane every sample therefore becomes a rectangle.

    Methods
    -------
    'centers'  : PCA of the midpoints.
    'vertices' : PCA of all 2^p vertices of the rectangles. The vertices are never enumerated: their
                 mean is the (weighted) mean of the midpoints and their covariance is
                 Cov(midpoints) + diag(mean of squared half-widths), because the coordinates of the
                 vertices of one rectangle vary independently between lower and upper bound.

    Parameters
    ----------
    n_components : int or None, default=2
        Number of components to keep (None: all).
    method : {'centers', 'vertices'}, default='centers'
    scale : bool, default=True
        Divide every variable by its standard deviation (of the midpoints for 'centers', of the
        vertices for 'vertices'), i.e. a PCA of the correlation matrix. Population standard deviations
        (divided by n) are used.
    vertex_weighting : {'vertex', 'object'}, default='vertex'
        Only for 'vertices'. 'vertex' gives every distinct vertex the same weight, so a sample with
        k non-degenerate intervals (lower < upper) weighs 2^k; this is how R's RSDA (sym.pca with
        method='tops') computes it. 'object' gives every sample the same weight, whatever its number of
        distinct vertices. Both coincide when no interval is degenerate.

    Attributes
    ----------
    components_ : ndarray of shape (n_components, n_dims)
        Unit principal axes. The sign of every axis is chosen so that its largest absolute loading
        is positive.
    explained_variance_ : ndarray of shape (n_components,)
        Eigenvalues of the (scaled) covariance matrix of the centers or vertices.
    explained_variance_ratio_ : ndarray of shape (n_components,)
    correlations_ : ndarray of shape (n_dims, n_components)
        Correlation of every variable with every component, computed on the same points as the
        axes (midpoints or vertices); used for the correlation circle.
    mean_, scale_ : ndarray of shape (n_dims,)
        Centering and scaling applied to the bounds before projection.
    """

    def __init__(self, n_components=2, method='centers', scale=True, vertex_weighting='vertex'):
        if method not in ('centers', 'vertices'):
            raise ValueError(f"method must be 'centers' or 'vertices', got {method!r}")
        if vertex_weighting not in ('vertex', 'object'):
            raise ValueError(f"vertex_weighting must be 'vertex' or 'object', got {vertex_weighting!r}")
        self.n_components = n_components
        self.method = method
        self.scale = scale
        self.vertex_weighting = vertex_weighting
        self.components_ = None

    @staticmethod
    def _check(intervals):
        X = np.asarray(intervals, dtype=float)
        if X.ndim != 3 or X.shape[2] != 2:
            raise ValueError(f"intervals must have shape (n_samples, n_dims, 2), got {X.shape}")
        if np.isnan(X).any():
            raise ValueError("intervals contain missing values; impute them first")
        if np.any(X[..., 0] > X[..., 1]):
            raise ValueError("intervals contain lower > upper; fix them first (InvertedIntervalHandler)")
        return X

    def _weights(self, X):
        n = len(X)
        if self.method == 'centers' or self.vertex_weighting == 'object':
            return np.full(n, 1.0 / n)
        k = (X[..., 1] > X[..., 0]).sum(axis=1)                 # non-degenerate intervals per sample
        w = np.exp2(k - k.max())                                 # 2^k, rescaled to avoid overflow
        return w / w.sum()

    def fit(self, intervals):
        """Compute the principal axes from interval data of shape (n_samples, n_dims, 2)."""
        X = self._check(intervals)
        n, p = X.shape[:2]
        mid = X.mean(axis=2)
        half = (X[..., 1] - X[..., 0]) / 2.0
        w = self._weights(X)

        mean = w @ mid
        centered = mid - mean
        cov = (centered * w[:, None]).T @ centered
        if self.method == 'vertices':
            cov = cov + np.diag(w @ half ** 2)

        sd = np.sqrt(np.diag(cov))
        if self.scale:
            if np.any(sd <= 1e-12 * max(1.0, float(np.abs(X).max()))):
                raise ValueError("A variable is constant; it cannot be scaled (use scale=False or drop it)")
            scale = sd
        else:
            scale = np.ones(p)
        cov_s = cov / np.outer(scale, scale)

        values, vectors = np.linalg.eigh(cov_s)
        order = np.argsort(values)[::-1]
        values, vectors = np.clip(values[order], 0.0, None), vectors[:, order]
        flip = np.sign(vectors[np.argmax(np.abs(vectors), axis=0), np.arange(p)])
        vectors = vectors * np.where(flip == 0, 1.0, flip)

        k = p if self.n_components is None else int(self.n_components)
        if not 1 <= k <= p:
            raise ValueError(f"n_components must be between 1 and {p}, got {self.n_components}")
        self.mean_ = mean
        self.scale_ = scale
        self.components_ = vectors[:, :k].T
        self.explained_variance_ = values[:k]
        self.explained_variance_ratio_ = values[:k] / values.sum()
        sd_s = np.sqrt(np.diag(cov_s))
        self.correlations_ = vectors[:, :k] * np.sqrt(values[:k])[None, :] / sd_s[:, None]
        self.n_features_in_ = p
        return self

    def _scaled_bounds(self, intervals):
        if self.components_ is None:
            raise RuntimeError("Model not fitted yet. Call fit() first.")
        X = self._check(intervals)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} variables, got {X.shape[1]}")
        return ((X[..., 0] - self.mean_) / self.scale_, (X[..., 1] - self.mean_) / self.scale_)

    def transform(self, intervals):
        """
        Project the rectangles: returns intervals of shape (n_samples, n_components, 2), where
        [:, k] is the range of the projections of all vertices of each sample on component k.
        """
        lo, hi = self._scaled_bounds(intervals)
        pos = np.clip(self.components_, 0.0, None).T            # (p, k)
        neg = np.clip(self.components_, None, 0.0).T
        lower = lo @ pos + hi @ neg
        upper = hi @ pos + lo @ neg
        return np.stack([lower, upper], axis=2)

    def transform_centers(self, intervals):
        """Project the midpoints: returns points of shape (n_samples, n_components)."""
        lo, hi = self._scaled_bounds(intervals)
        return ((lo + hi) / 2.0) @ self.components_.T

    def fit_transform(self, intervals):
        return self.fit(intervals).transform(intervals)
