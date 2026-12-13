import numpy as np
import matplotlib.pyplot as plt

from interClusLib.visualization.AbstractIntervalVisualization import AbstractIntervalVisualization


class DistanceEmbeddingPlot(AbstractIntervalVisualization):
    """
    Scatter plot of a 2-D embedding (classical MDS, metric MDS or t-SNE) of an interval distance
    matrix, colored by cluster. Each sample becomes a point: the interval widths only enter through
    the distances. The title reports how faithful the embedding is (stress-1 for MDS, the
    trustworthiness of the neighborhoods for every method).
    """

    @classmethod
    def visualize(cls, intervals=None, labels=None, metric='hausdorff', is_similarity=False, distances=None,
                  method='classical', model=None, coords=None, random_state=None, figsize=(7, 6), title=None,
                  cmap_name='tab10', alpha=0.8, point_size=18, ax=None, **kwargs):
        """
        Parameters
        ----------
        intervals : ndarray of shape (n_samples, n_dims, 2), optional
        labels : ndarray of shape (n_samples,), optional
        metric : str or callable, default='hausdorff'
            Replaced by the model's measure when a model is given.
        is_similarity : bool, default=False
        distances : ndarray of shape (n_samples, n_samples), optional
            Precomputed distance matrix.
        method : {'classical', 'smacof', 'tsne'}, default='classical'
        model : fitted clustering model, optional
            Provides intervals (train_data), labels (labels_) and the measure (distance_func, isSim) when
            those arguments are not given.
        coords : ndarray of shape (n_samples, 2), optional
            An embedding computed before (e.g. by distance_embedding), drawn as is.
        random_state : int, optional
        figsize, title, cmap_name, alpha, point_size, ax
        **kwargs : passed to distance_embedding

        Returns
        -------
        fig, ax, coords, info
        """
        from interClusLib.decomposition import distance_embedding

        if model is not None:
            intervals = model.train_data if intervals is None and distances is None else intervals
            labels = model.labels_ if labels is None else labels
            metric, is_similarity = model.distance_func, model.isSim
        if coords is None:
            coords, info = distance_embedding(intervals, metric=metric, is_similarity=is_similarity,
                                              distances=distances, method=method, n_components=2,
                                              random_state=random_state, **kwargs)
        else:
            coords = np.asarray(coords, dtype=float)
            info = {'method': 'given'}
        if coords.shape[1] < 2:
            raise ValueError("coords must have at least 2 columns")

        labels = np.zeros(len(coords), dtype=int) if labels is None else np.asarray(labels)
        clusters = np.unique(labels)
        colors = cls.generate_cluster_colors(max(len(clusters), 1), cmap_name)
        if ax is None:
            fig, ax = plt.subplots(figsize=figsize)
        else:
            fig = ax.figure
        for i, c in enumerate(clusters):
            sel = labels == c
            ax.scatter(coords[sel, 0], coords[sel, 1], s=point_size, alpha=alpha, color=colors[i % len(colors)],
                       label=f"Cluster {c}" if len(clusters) > 1 else None)
        if len(clusters) > 1:
            ax.legend(fontsize=8, loc='best')
        if info['method'] == 'tsne':
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xlabel("t-SNE 1 (distances between clusters are not meaningful)")
            ax.set_ylabel("t-SNE 2")
        else:
            ax.set_aspect('equal', adjustable='datalim')
            ax.set_xlabel("dimension 1")
            ax.set_ylabel("dimension 2")
            ax.grid(True, alpha=0.3)
        if title is None:
            name = {'classical': 'Classical MDS', 'smacof': 'Metric MDS', 'tsne': 't-SNE', 'given': 'Embedding'}[info['method']]
            measure = 'precomputed' if distances is not None else (metric if isinstance(metric, str) else 'custom')
            parts = [f"{name} ({measure})"]
            if 'stress1' in info:
                parts.append(f"stress-1 {info['stress1']:.3f}")
            if 'trustworthiness' in info:
                parts.append(f"trustworthiness {info['trustworthiness']:.3f}")
            title = ", ".join(parts)
        ax.set_title(title)
        return fig, ax, coords, info
