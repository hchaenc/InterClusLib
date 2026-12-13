import numpy as np
import matplotlib.pyplot as plt

from interClusLib.visualization.AbstractIntervalVisualization import AbstractIntervalVisualization


class IntervalMidpointWidth(AbstractIntervalVisualization):
    """
    Midpoint-width scatter plot: one panel per feature, with the interval midpoint on the x axis
    and the interval width on the y axis.

    This view is specific to interval data. Clusters that are separated horizontally differ in
    location; clusters that are separated vertically differ in spread (uncertainty), which a plot
    of the bounds or of the midpoints alone does not show.
    """

    @classmethod
    def visualize(cls, intervals=None, centroids=None, labels=None, max_samples_per_cluster=None,
                  figsize=None, title="Midpoint-Width Plot", feature_names=None, alpha=0.6,
                  centroid_alpha=1.0, margin=0.05, features=None, n_cols=3, random_state=None):
        """
        Parameters
        ----------
        intervals : ndarray of shape (n_samples, n_dims, 2), optional
        centroids : ndarray of shape (n_clusters, n_dims, 2), optional
            Drawn as large crosses, in the color of cluster i for row i.
        labels : ndarray of shape (n_samples,), optional
        max_samples_per_cluster : int, optional
            Draw at most this many randomly chosen samples per cluster.
        figsize : tuple, optional
            Defaults to 4 x 3.5 inches per panel.
        title : str
        feature_names : list of str, optional
        alpha, centroid_alpha : float
            Transparency of the samples and of the centroids.
        margin : float
            Fraction of the data range added around each panel.
        features : list of int, optional
            Indices of the features to draw (default: all).
        n_cols : int, default=3
            Maximum number of panels per row.
        random_state : int, optional
            Seed for the subsampling of max_samples_per_cluster.

        Returns
        -------
        fig, axes : matplotlib figure and a flat array of axes, one per drawn feature
        """
        if intervals is None and centroids is None:
            raise ValueError("At least one of 'intervals' or 'centroids' must be provided")
        intervals = None if intervals is None else np.asarray(intervals, dtype=float)
        centroids = None if centroids is None else np.asarray(centroids, dtype=float)
        cls.validate_intervals(intervals)
        cls.validate_centroids(centroids)

        n_dims = (intervals if intervals is not None else centroids).shape[1]
        features = list(range(n_dims)) if features is None else list(features)
        names = cls.generate_feature_names(n_dims, feature_names)

        labels, unique_labels, n_clusters = cls.setup_cluster_info(intervals, labels, centroids)
        if centroids is not None:
            n_clusters = max(n_clusters, centroids.shape[0])
        colors = cls.generate_cluster_colors(max(n_clusters, 1), 'tab10')
        color_of = {lab: colors[i % len(colors)] for i, lab in enumerate(unique_labels)}

        shown = None
        if intervals is not None:
            shown = np.arange(len(intervals))
            if max_samples_per_cluster is not None:
                rng = np.random.RandomState(random_state)
                keep = []
                for lab in unique_labels:
                    idx = np.where(labels == lab)[0]
                    if len(idx) > max_samples_per_cluster:
                        idx = rng.choice(idx, max_samples_per_cluster, replace=False)
                    keep.append(idx)
                shown = np.sort(np.concatenate(keep))

        n_panels = len(features)
        n_cols = max(1, min(n_cols, n_panels))
        n_rows = int(np.ceil(n_panels / n_cols))
        if figsize is None:
            figsize = (4 * n_cols, 3.5 * n_rows)
        fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize, squeeze=False)
        axes = axes.ravel()

        for panel, j in enumerate(features):
            ax = axes[panel]
            xs, ys = [], []
            if intervals is not None:
                mid = intervals[shown, j].mean(axis=1)
                width = intervals[shown, j, 1] - intervals[shown, j, 0]
                xs.append(mid)
                ys.append(width)
                for lab in unique_labels:
                    sel = labels[shown] == lab
                    ax.scatter(mid[sel], width[sel], s=14, alpha=alpha, color=color_of[lab],
                               label=f"Cluster {lab}" if len(unique_labels) > 1 else None)
            if centroids is not None:
                c_mid = centroids[:, j].mean(axis=1)
                c_width = centroids[:, j, 1] - centroids[:, j, 0]
                xs.append(c_mid)
                ys.append(c_width)
                for i in range(centroids.shape[0]):
                    ax.scatter(c_mid[i], c_width[i], s=160, marker='X', alpha=centroid_alpha,
                               color=colors[i % len(colors)], edgecolors='black', linewidths=1.0,
                               label="Centroids" if i == 0 else None, zorder=3)
            x, y = np.concatenate(xs), np.concatenate(ys)
            for setter, v in ((ax.set_xlim, x), (ax.set_ylim, y)):
                lo, hi = float(np.min(v)), float(np.max(v))
                pad = (hi - lo) * margin if hi > lo else 0.5
                setter(lo - pad, hi + pad)
            ax.set_xlabel(f"{names[j]} midpoint")
            ax.set_ylabel(f"{names[j]} width")
            ax.grid(True, alpha=0.3)

        for ax in axes[n_panels:]:
            ax.set_visible(False)
        handles, legend_labels = axes[0].get_legend_handles_labels()
        if handles:
            axes[0].legend(handles, legend_labels, fontsize=8, loc='best')
        fig.suptitle(title)
        fig.tight_layout()
        return fig, axes[:n_panels]
