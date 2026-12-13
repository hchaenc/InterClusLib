import numpy as np
import matplotlib.pyplot as plt

from interClusLib.visualization.base import AbstractIntervalVisualization


class FuzzyMembershipPlot(AbstractIntervalVisualization):
    """
    Membership plot for fuzzy clustering (for example IntervalFuzzyCMeans).

    Each sample is one vertical bar, stacked by its membership in every cluster. Samples are grouped
    by their crisp cluster (highest membership) and, within a group, sorted from most to least
    certain, so a cluster's bars start almost solid and fade into the samples that are shared with
    other clusters. Samples whose highest membership is below ``threshold`` are marked.
    """

    @classmethod
    def visualize(cls, membership, threshold=0.6, figsize=(12, 4), title="Fuzzy Membership",
                  cmap_name='tab10', show_boundaries=True):
        """
        Parameters
        ----------
        membership : ndarray of shape (n_samples, n_clusters), or a fitted model with a ``U`` attribute
            Membership degrees; each row should sum to 1.
        threshold : float or None, default=0.6
            Samples whose highest membership is below this value are counted as ambiguous and marked
            below the bars. None disables the marking.
        figsize : tuple
        title : str
        cmap_name : str, default='tab10'
        show_boundaries : bool, default=True
            Draw vertical lines between the groups of samples of different crisp clusters.

        Returns
        -------
        fig, ax, order : the figure, the axes, and the sample indices in plotted order
        """
        U = np.asarray(getattr(membership, 'U', membership), dtype=float)
        if U.ndim != 2:
            raise ValueError(f"membership should have shape (n_samples, n_clusters), got {U.shape}")
        n_samples, n_clusters = U.shape

        crisp = np.argmax(U, axis=1)
        top = U[np.arange(n_samples), crisp]
        order = np.lexsort((-top, crisp))          # by crisp cluster, then most certain first
        U_sorted = U[order]

        cmap = plt.get_cmap(cmap_name)
        colors = [cmap(i % cmap.N) for i in range(n_clusters)]

        fig, ax = plt.subplots(figsize=figsize)
        x = np.arange(n_samples)
        bottom = np.zeros(n_samples)
        for c in range(n_clusters):
            ax.bar(x, U_sorted[:, c], bottom=bottom, width=1.0, color=colors[c],
                   edgecolor='none', label=f"Cluster {c}")
            bottom += U_sorted[:, c]

        if show_boundaries:
            for b in np.where(np.diff(crisp[order]) != 0)[0]:
                ax.axvline(b + 0.5, color='black', linewidth=1.0)

        subtitle = ""
        if threshold is not None:
            ambiguous = top[order] < threshold
            if ambiguous.any():
                ax.scatter(x[ambiguous], np.full(ambiguous.sum(), -0.035), marker='^', s=12,
                           color='black', label=f"max membership < {threshold:g}")
            subtitle = f"  ({int(ambiguous.sum())} of {n_samples} samples below {threshold:g})"

        ax.set_xlim(-0.5, n_samples - 0.5)
        # A strip below 0 holds the markers of ambiguous samples
        ax.set_ylim(-0.07 if threshold is not None else 0, 1)
        ax.set_yticks(np.linspace(0, 1, 6))
        ax.set_xticks([])
        ax.set_xlabel("Samples (grouped by crisp cluster, most certain first)")
        ax.set_ylabel("Membership")
        ax.set_title(title + subtitle)
        ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1.0), fontsize=8)
        fig.tight_layout()
        return fig, ax, order
