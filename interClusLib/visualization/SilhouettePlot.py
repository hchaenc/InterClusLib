import numpy as np
import matplotlib.pyplot as plt

from interClusLib.visualization.AbstractIntervalVisualization import AbstractIntervalVisualization


class SilhouettePlot(AbstractIntervalVisualization):
    """
    Silhouette plot in the style of the scikit-learn example: one horizontal bar per sample, grouped by
    cluster and sorted within each cluster, with a dashed line at the mean silhouette.

    Bars to the right of 0 are samples closer to their own cluster than to the nearest other cluster;
    bars to the left are samples that may be in the wrong cluster. Any interval distance or similarity
    can be used (similarities as 1 - similarity).
    """

    @classmethod
    def visualize(cls, intervals=None, labels=None, metric=None, is_similarity=False, distances=None,
                  model=None, figsize=(7, 6), title=None, cmap_name='tab10', alpha=0.85, gap=None,
                  max_samples=None, random_state=None, ax=None):
        """
        Parameters
        ----------
        intervals : ndarray of shape (n_samples, n_dims, 2), optional
        labels : ndarray of shape (n_samples,), optional
        metric : str or callable, optional
            Default: the model's measure if a model is given, else 'euclidean'.
        is_similarity : bool, default=False
            Only for a custom callable metric.
        distances : ndarray of shape (n_samples, n_samples), optional
            A precomputed distance matrix (then intervals and metric are not needed).
        model : fitted clustering model, optional
            Takes intervals, labels and metric from the model (train_data, labels_, distance_func, isSim),
            unless they are given explicitly.
        figsize, title, cmap_name, alpha, ax
        gap : int, optional
            Empty rows between clusters (default: 2% of the number of samples, at least 2).
        max_samples : int, optional
            Compute the silhouettes on at most this many randomly chosen samples (the distance matrix
            needs n_samples² memory). The plot then shows the subsample.
        random_state : int, optional
            Seed for the subsample.

        Returns
        -------
        fig, ax, values
            values: the silhouette of every plotted sample, in the order of the input (or subsample).
        """
        from interClusLib.evaluation.SilhouetteScore import silhouette_samples

        if model is not None:
            intervals = model.train_data if intervals is None and distances is None else intervals
            labels = model.labels_ if labels is None else labels
            if metric is None:
                metric, is_similarity = model.distance_func, model.isSim
        metric = 'euclidean' if metric is None else metric
        if labels is None:
            raise ValueError("labels (or a fitted model) are required")
        labels = np.asarray(labels)
        if intervals is None and distances is None:
            raise ValueError("Provide intervals, distances or a fitted model")

        if max_samples is not None and len(labels) > max_samples:
            keep = np.sort(np.random.RandomState(random_state).choice(len(labels), max_samples, replace=False))
            labels = labels[keep]
            if distances is not None:
                distances = np.asarray(distances)[np.ix_(keep, keep)]
            else:
                intervals = np.asarray(intervals)[keep]

        values = silhouette_samples(None if intervals is None else np.asarray(intervals, dtype=float), labels,
                                    metric, is_similarity, distances=distances)
        clusters = np.unique(labels)
        colors = cls.generate_cluster_colors(max(len(clusters), 1), cmap_name)
        n = len(labels)
        gap = max(2, int(round(0.02 * n))) if gap is None else gap

        if ax is None:
            fig, ax = plt.subplots(figsize=figsize)
        else:
            fig = ax.figure
        y = gap
        for i, c in enumerate(clusters):
            v = np.sort(values[labels == c])
            rows = np.arange(y, y + len(v))
            ax.fill_betweenx(rows, 0, v, facecolor=colors[i], edgecolor=colors[i], alpha=alpha, step=None)
            ax.text(-0.01, y + len(v) / 2, str(c), ha='right', va='center', fontsize=9,
                    transform=ax.get_yaxis_transform())
            y += len(v) + gap

        mean = float(values.mean())
        ax.axvline(mean, color='red', linestyle='--', linewidth=1.2, label=f"mean = {mean:.3f}")
        ax.axvline(0, color='black', linewidth=0.8)
        lo = min(-0.1, float(values.min()) - 0.05)
        ax.set_xlim(lo, 1.0)
        ax.set_ylim(0, y)
        ax.set_yticks([])
        ax.set_xlabel("silhouette value")
        ax.set_ylabel("cluster", labelpad=18)
        ax.legend(loc='lower right')
        metric_name = metric if isinstance(metric, str) else getattr(metric, '__name__', 'custom')
        if distances is not None:
            metric_name = 'precomputed'
        ax.set_title(title or f"Silhouette plot ({metric_name}, {len(clusters)} clusters, n = {n})")
        return fig, ax, values
