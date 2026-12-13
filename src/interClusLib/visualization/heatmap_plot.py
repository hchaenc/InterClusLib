import warnings

import matplotlib.pyplot as plt
import numpy as np

from interClusLib.visualization.base import AbstractIntervalVisualization


class HeatMap(AbstractIntervalVisualization):
    """
    Heat map of a distance or similarity matrix, e.g. from interClusLib.metric.pairwise_distance.

    With cluster labels, rows and columns are ordered by cluster and the clusters are outlined, so
    well-separated clusters show up as dark (low-distance) blocks on the diagonal.
    """

    @classmethod
    def visualize(cls, matrix, labels=None, cmap='coolwarm', annot=False, fmt='.2f', cbar=True,
                  figsize=(7, 6), title=None, ax=None):
        """
        Parameters
        ----------
        matrix : array-like of shape (n, m)
        labels : array-like of shape (n,), optional
            Cluster labels of the rows (and columns, for a square matrix): rows and columns are sorted
            by label and every cluster's block is outlined.
        cmap : str, default='coolwarm'
        annot : bool, default=False
            Write the value in every cell (only readable for small matrices).
        fmt : str, default='.2f'
            Format of the annotations.
        cbar : bool, default=True
        figsize : tuple, default=(7, 6)
        title : str, optional
        ax : matplotlib Axes, optional
            Draw into this axes instead of a new figure.

        Returns
        -------
        fig, ax, order : the figure, the axes, and the row indices in plotted order
        """
        M = np.asarray(matrix, dtype=float)
        if M.ndim != 2:
            raise ValueError(f"matrix should be 2-dimensional, got shape {M.shape}")
        order = np.arange(M.shape[0])
        if labels is not None:
            labels = np.asarray(labels)
            if len(labels) != M.shape[0]:
                raise ValueError(f"labels has {len(labels)} entries, the matrix has {M.shape[0]} rows")
            order = np.argsort(labels, kind='stable')
            M = M[order][:, order] if M.shape[0] == M.shape[1] else M[order]

        fig, ax = (plt.subplots(figsize=figsize) if ax is None else (ax.figure, ax))
        image = ax.imshow(M, cmap=cmap, aspect='auto', interpolation='nearest')
        if cbar:
            fig.colorbar(image, ax=ax)
        if annot:
            mid = np.nanmean(M)
            for i in range(M.shape[0]):
                for j in range(M.shape[1]):
                    ax.text(j, i, format(M[i, j], fmt), ha='center', va='center', fontsize=8,
                            color='white' if M[i, j] < mid else 'black')
        if labels is not None:
            sorted_labels = labels[order]
            starts = np.r_[0, np.flatnonzero(sorted_labels[1:] != sorted_labels[:-1]) + 1, len(order)]
            for a, b in zip(starts[:-1], starts[1:]):
                width = b - a if M.shape[0] == M.shape[1] else M.shape[1]
                x0 = a - 0.5 if M.shape[0] == M.shape[1] else -0.5
                ax.add_patch(plt.Rectangle((x0, a - 0.5), width, b - a, fill=False, edgecolor='black', lw=1.5))
        if title:
            ax.set_title(title)
        return fig, ax, order

    @staticmethod
    def draw_heat_map(distance_matrix, ax=None, cmap='coolwarm', annot=False, cbar=True):
        """Deprecated: use HeatMap.visualize (returns fig, ax, order)."""
        warnings.warn("HeatMap.draw_heat_map is deprecated and will be removed in a future version; "
                      "use HeatMap.visualize", DeprecationWarning, stacklevel=2)
        HeatMap.visualize(distance_matrix, cmap=cmap, annot=annot, cbar=cbar, ax=ax)
