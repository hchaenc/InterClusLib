import numpy as np

from interClusLib.metric import distance_matrix

METHODS = ('classical', 'smacof', 'tsne')


def _distances(intervals, metric, is_similarity, distances):
    if distances is not None:
        D = np.array(distances, dtype=float)
        if D.ndim != 2 or D.shape[0] != D.shape[1]:
            raise ValueError(f"distances must be a square matrix, got shape {D.shape}")
    else:
        if intervals is None:
            raise ValueError("Provide intervals or a distance matrix")
        from interClusLib.evaluation._utils import resolve_metric
        func, is_sim = resolve_metric(metric, is_similarity)
        D = distance_matrix(func, np.asarray(intervals, dtype=float), None, is_sim)
    D = (D + D.T) / 2.0
    np.fill_diagonal(D, 0.0)
    if np.any(D < -1e-12):
        raise ValueError("Distances must be non-negative")
    return np.clip(D, 0.0, None)


def classical_mds(D, n_components=2):
    """
    Classical (Torgerson) MDS of a distance matrix.

    Returns the coordinates (n, n_components) and all eigenvalues of the double-centered matrix
    B = -1/2 J D² J, in decreasing order. Negative eigenvalues mean the distance is not Euclidean;
    their dimensions cannot be represented and are dropped.
    """
    n = len(D)
    J = np.eye(n) - 1.0 / n
    B = -0.5 * J @ (D ** 2) @ J
    values, vectors = np.linalg.eigh((B + B.T) / 2.0)
    order = np.argsort(values)[::-1]
    values, vectors = values[order], vectors[:, order]
    k = n_components
    coords = vectors[:, :k] * np.sqrt(np.clip(values[:k], 0.0, None))
    # deterministic signs: largest absolute coordinate of each axis positive
    flip = np.sign(coords[np.argmax(np.abs(coords), axis=0), np.arange(k)])
    return coords * np.where(flip == 0, 1.0, flip), values


def stress1(D, coords):
    """Kruskal's stress-1: sqrt(sum (d_ij - ||y_i - y_j||)² / sum d_ij²) over pairs i < j."""
    E = np.sqrt(((coords[:, None, :] - coords[None, :, :]) ** 2).sum(axis=2))
    iu = np.triu_indices(len(D), 1)
    denom = (D[iu] ** 2).sum()
    return float(np.sqrt(((D[iu] - E[iu]) ** 2).sum() / denom)) if denom > 0 else 0.0


def distance_embedding(intervals=None, metric='hausdorff', is_similarity=False, distances=None,
                       method='classical', n_components=2, random_state=None, perplexity=30.0, **kwargs):
    """
    Embed interval data in a low-dimensional space from an interval distance matrix.

    Parameters
    ----------
    intervals : ndarray of shape (n_samples, n_dims, 2), optional
    metric : str or callable, default='hausdorff'
        Any distance or similarity of the library (similarities are used as 1 - similarity).
    is_similarity : bool, default=False
        Only for a custom callable metric.
    distances : ndarray of shape (n_samples, n_samples), optional
        A precomputed distance matrix instead of intervals and metric.
    method : {'classical', 'smacof', 'tsne'}, default='classical'
        - 'classical': Torgerson MDS (eigendecomposition). Deterministic and fast; for the Euclidean
          distance it equals PCA of the flattened bounds.
        - 'smacof': metric MDS (scikit-learn's MDS), started from the classical solution; minimizes
          the stress, so distances are usually preserved better than by 'classical'.
        - 'tsne': scikit-learn's t-SNE on the distance matrix. It preserves neighborhoods only:
          distances between clusters and cluster sizes in the plot are not meaningful.
    n_components : int, default=2
    random_state : int, optional
        For 'tsne' (and 'smacof' only through scikit-learn's internals).
    perplexity : float, default=30.0
        For 'tsne'; reduced to (n_samples - 1) / 3 for small data sets.
    **kwargs
        Passed to scikit-learn's MDS or TSNE.

    Returns
    -------
    coords : ndarray of shape (n_samples, n_components)
    info : dict
        'method'; 'trustworthiness' (scikit-learn's measure of how well the 10 nearest neighbors of every
        sample are preserved, from 0 to 1, 1 is perfect); for the MDS methods 'stress1' (Kruskal's
        stress-1 of the embedding against the input distances: 0 is perfect, larger values mean the plot
        distorts the distances more; not reported for t-SNE, whose scale is arbitrary);
        for 'classical' also 'eigenvalues' and 'explained' (share of the positive eigenvalues kept)
        and 'negative_share' (sum of |negative eigenvalues| / sum of |all eigenvalues|, > 0 when the
        distance is not Euclidean); for 'tsne' also 'kl_divergence'.

    Notes
    -----
    All methods need the full n x n distance matrix (memory grows with n²); t-SNE becomes slow for
    several thousand samples.
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    D = _distances(intervals, metric, is_similarity, distances)
    n = len(D)
    if not 1 <= n_components < n:
        raise ValueError(f"n_components must be between 1 and n_samples - 1 = {n - 1}")

    info = {'method': method}
    coords, values = classical_mds(D, n_components)
    if method == 'classical':
        positive = values[values > 0].sum()
        info['eigenvalues'] = values
        info['explained'] = float(np.clip(values[:n_components], 0, None).sum() / positive) if positive > 0 else 0.0
        total = np.abs(values).sum()
        info['negative_share'] = float(-values[values < 0].sum() / total) if total > 0 else 0.0
    elif method == 'smacof':
        from sklearn.manifold import MDS
        params = dict(n_components=n_components, dissimilarity='precomputed', n_init=1, random_state=random_state,
                      normalized_stress=False)
        params.update(kwargs)
        coords = MDS(**params).fit_transform(D, init=coords)
    else:
        from sklearn.manifold import TSNE
        params = dict(n_components=n_components, metric='precomputed', init='random', random_state=random_state,
                      perplexity=min(perplexity, max(1.0, (n - 1) / 3.0)))
        params.update(kwargs)
        model = TSNE(**params)
        coords = model.fit_transform(D)
        info['kl_divergence'] = float(model.kl_divergence_)
    if method != 'tsne':
        info['stress1'] = stress1(D, coords)
    from sklearn.manifold import trustworthiness
    info['trustworthiness'] = float(trustworthiness(D, coords, n_neighbors=min(10, (n - 1) // 2 or 1),
                                                    metric='precomputed'))
    return coords, info
