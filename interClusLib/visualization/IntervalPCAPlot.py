import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.patches import Rectangle

from interClusLib.visualization.AbstractIntervalVisualization import AbstractIntervalVisualization


class IntervalPCAPlot(AbstractIntervalVisualization):
    """
    Interval PCA plot: every sample is drawn as a rectangle on a principal plane (the projection of its
    hyperrectangle, see IntervalPCA), colored by cluster, next to the correlation circle of the
    variables.

    The rectangles are the full range of the projections of each sample's vertices, so they overstate
    how spread out a sample is along each axis, and large rectangles can hide smaller ones; reduce
    alpha or draw only the centers when the plot is crowded.
    """

    @classmethod
    def visualize(cls, intervals=None, labels=None, pca=None, centroids=None, components=(0, 1),
                  method='centers', scale=True, feature_names=None, show_rectangles=True,
                  show_centers=True, correlation_circle=True, max_samples_per_cluster=None,
                  random_state=None, alpha=0.25, figsize=None, title=None, cmap_name='tab10'):
        """
        Parameters
        ----------
        intervals : ndarray of shape (n_samples, n_dims, 2)
        labels : ndarray of shape (n_samples,), optional
        pca : fitted IntervalPCA, optional
            Default: a new IntervalPCA(n_components=None, method=method, scale=scale) fitted on intervals.
        centroids : ndarray of shape (n_clusters, n_dims, 2), optional
            Projected and drawn as thick-edged rectangles in the cluster colors.
        components : (int, int), default=(0, 1)
            The principal plane to draw.
        method, scale : passed to IntervalPCA when pca is not given
        feature_names : list of str, optional
        show_rectangles, show_centers : bool
            Draw the projected rectangles and/or the projected midpoints.
        correlation_circle : bool, default=True
            Add a second panel with the correlations of the variables with the two components.
        max_samples_per_cluster : int, optional
        random_state : int, optional
        alpha : float
        figsize, title, cmap_name

        Returns
        -------
        fig, axes, pca
            axes: [plane] or [plane, correlation circle]
        """
        from interClusLib.decomposition import IntervalPCA

        if intervals is None:
            raise ValueError("intervals are required")
        X = np.asarray(intervals, dtype=float)
        if pca is None:
            pca = IntervalPCA(n_components=None, method=method, scale=scale).fit(X)
        a, b = components
        if max(a, b) >= len(pca.components_):
            raise ValueError(f"components {components} not available: the model has {len(pca.components_)}")

        labels = np.zeros(len(X), dtype=int) if labels is None else np.asarray(labels)
        clusters = np.unique(labels)
        colors = cls.generate_cluster_colors(max(len(clusters), 1), cmap_name)
        color_of = {c: colors[i % len(colors)] for i, c in enumerate(clusters)}

        shown = np.arange(len(X))
        if max_samples_per_cluster is not None:
            rng = np.random.RandomState(random_state)
            keep = []
            for c in clusters:
                idx = np.where(labels == c)[0]
                if len(idx) > max_samples_per_cluster:
                    idx = rng.choice(idx, max_samples_per_cluster, replace=False)
                keep.append(idx)
            shown = np.sort(np.concatenate(keep))

        rect = pca.transform(X[shown])[:, [a, b]]
        centers = pca.transform_centers(X[shown])[:, [a, b]]
        lab = labels[shown]

        n_panels = 2 if correlation_circle else 1
        fig, axes = plt.subplots(1, n_panels, figsize=figsize or (6.5 * n_panels, 6), squeeze=False)
        axes = axes.ravel()
        ax = axes[0]
        if show_rectangles:
            patches = [Rectangle((r[0, 0], r[1, 0]), r[0, 1] - r[0, 0], r[1, 1] - r[1, 0]) for r in rect]
            ax.add_collection(PatchCollection(patches, facecolor=[color_of[c] for c in lab],
                                              edgecolor=[color_of[c] for c in lab], alpha=alpha, linewidth=0.6))
        if show_centers:
            for c in clusters:
                sel = lab == c
                ax.scatter(centers[sel, 0], centers[sel, 1], s=10, color=color_of[c],
                           label=f"Cluster {c}" if len(clusters) > 1 else None, zorder=3)
        extent = [rect.reshape(-1, 4)]
        if centroids is not None:
            cr = pca.transform(np.asarray(centroids, dtype=float))[:, [a, b]]
            extent.append(cr.reshape(-1, 4))
            for i, r in enumerate(cr):
                c = clusters[i] if i < len(clusters) else i
                ax.add_patch(Rectangle((r[0, 0], r[1, 0]), r[0, 1] - r[0, 0], r[1, 1] - r[1, 0], fill=False,
                                       edgecolor=color_of.get(c, 'black'), linewidth=2.5, zorder=4,
                                       label="Centroids" if i == 0 else None))
        e = np.vstack(extent)
        for setter, lo, hi in ((ax.set_xlim, e[:, 0].min(), e[:, 1].max()), (ax.set_ylim, e[:, 2].min(), e[:, 3].max())):
            pad = 0.05 * (hi - lo) if hi > lo else 0.5
            setter(lo - pad, hi + pad)
        ratio = pca.explained_variance_ratio_
        ax.set_xlabel(f"PC{a + 1} ({100 * ratio[a]:.1f}%)")
        ax.set_ylabel(f"PC{b + 1} ({100 * ratio[b]:.1f}%)")
        ax.axhline(0, color='0.7', linewidth=0.6)
        ax.axvline(0, color='0.7', linewidth=0.6)
        ax.grid(True, alpha=0.3)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8, loc='best')
        ax.set_title(title or f"Interval PCA ({pca.method} method)")

        if correlation_circle:
            names = cls.generate_feature_names(X.shape[1], feature_names)
            cax = axes[1]
            t = np.linspace(0, 2 * np.pi, 200)
            cax.plot(np.cos(t), np.sin(t), color='0.5', linewidth=0.8)
            cax.axhline(0, color='0.7', linewidth=0.6)
            cax.axvline(0, color='0.7', linewidth=0.6)
            for j, (x, y) in enumerate(pca.correlations_[:, [a, b]]):
                cax.annotate("", xy=(x, y), xytext=(0, 0),
                             arrowprops=dict(arrowstyle="->", color='tab:red', linewidth=1.2))
                cax.text(x * 1.08, y * 1.08, names[j], ha='center', va='center', fontsize=9)
            cax.set_xlim(-1.15, 1.15)
            cax.set_ylim(-1.15, 1.15)
            cax.set_aspect('equal')
            cax.set_xlabel(f"PC{a + 1}")
            cax.set_ylabel(f"PC{b + 1}")
            cax.set_title("Correlation circle")
        fig.tight_layout()
        return fig, axes, pca
