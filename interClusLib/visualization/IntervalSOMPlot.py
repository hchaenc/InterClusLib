import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.patches import Rectangle, RegularPolygon

from interClusLib.visualization.AbstractIntervalVisualization import AbstractIntervalVisualization


class IntervalSOMPlot(AbstractIntervalVisualization):
    """
    Plots of a fitted IntervalSOM.

    - u_matrix: every node colored by its U-matrix value, the mean distance of its prototype to the
      prototypes of its neighbors. Light regions are groups of similar nodes; dark bands are borders
      between them. The number of samples per node can be written on top.
    - prototypes: every node shows its prototype as one horizontal bar per feature, each feature
      scaled to the range of the training data, so the location and the width of the intervals can be
      compared across the map.
    """

    @staticmethod
    def _check(som):
        if getattr(som, 'centroids_', None) is None or not hasattr(som, 'coordinates_'):
            raise ValueError("Expected a fitted IntervalSOM")

    @staticmethod
    def _cells(som, values, cmap, alpha=1.0, norm=None):
        """One patch per node (squares or hexagons) colored by values."""
        if som.topology == 'hexagonal':
            patches = [RegularPolygon((x, y), numVertices=6, radius=1 / np.sqrt(3), orientation=0)
                       for x, y in som.coordinates_]
        else:
            patches = [Rectangle((x - 0.5, y - 0.5), 1.0, 1.0) for x, y in som.coordinates_]
        collection = PatchCollection(patches, cmap=cmap, norm=norm, edgecolor='white', linewidth=0.8,
                                     alpha=alpha)
        if values is not None:
            collection.set_array(np.asarray(values, dtype=float))
        else:
            collection.set_facecolor('#f2f2f2')
        return collection

    @staticmethod
    def _frame(ax, som):
        x, y = som.coordinates_[:, 0], som.coordinates_[:, 1]
        ax.set_xlim(x.min() - 0.7, x.max() + 0.7)
        ax.set_ylim(y.max() + 0.7, y.min() - 0.7)   # row 0 at the top, like the grid indices
        ax.set_aspect('equal')
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)

    @classmethod
    def u_matrix(cls, som, show_hits=True, cmap='Greys', figsize=None, title="U-matrix", ax=None):
        """
        Parameters
        ----------
        som : fitted IntervalSOM
        show_hits : bool, default=True
            Write the number of samples of each node on its cell (empty nodes are left blank).
        cmap : str, default='Greys'
            Dark = large distance to the neighbors.
        figsize : tuple, optional
        title : str
        ax : matplotlib axes, optional

        Returns
        -------
        fig, ax
        """
        cls._check(som)
        rows, cols = som.grid
        if ax is None:
            fig, ax = plt.subplots(figsize=figsize or (max(4, 0.7 * cols + 1.5), max(3.5, 0.7 * rows)))
        else:
            fig = ax.figure
        u = som.u_matrix()
        cells = cls._cells(som, u, cmap)
        ax.add_collection(cells)
        fig.colorbar(cells, ax=ax, fraction=0.046, pad=0.04, label="mean distance to neighbors")
        if show_hits:
            mid = (u.min() + u.max()) / 2
            for (x, y), h, value in zip(som.coordinates_, som.hits_, u):
                if h:
                    ax.text(x, y, str(int(h)), ha='center', va='center', fontsize=8,
                            color='white' if value > mid else 'black')
        cls._frame(ax, som)
        ax.set_title(title)
        return fig, ax

    @classmethod
    def prototypes(cls, som, features=None, feature_names=None, background='u_matrix', cmap='Greys',
                   figsize=None, title="Node prototypes", ax=None, bar_color='tab:blue', legend=True):
        """
        Parameters
        ----------
        som : fitted IntervalSOM
        features : list of int, optional
            Features to draw (default: all, top to bottom inside each cell).
        feature_names : list of str, optional
        background : {'u_matrix', 'hits', None}, default='u_matrix'
            Light shading of the cells, with the U-matrix or the number of samples per node.
        cmap : str
        figsize : tuple, optional
        title : str
        ax : matplotlib axes, optional
        bar_color : color
        legend : bool, default=True
            Explain the order of the features in a box beside the map.

        Returns
        -------
        fig, ax
        """
        cls._check(som)
        P = np.asarray(som.centroids_, dtype=float)
        n_dims = P.shape[1]
        features = list(range(n_dims)) if features is None else list(features)
        names = cls.generate_feature_names(n_dims, feature_names)

        # Scale every feature to [0, 1] with the training data (or the prototypes if not stored)
        ref = som.train_data if getattr(som, 'train_data', None) is not None else P
        lo, hi = ref[..., 0].min(axis=0), ref[..., 1].max(axis=0)
        span = np.where(hi > lo, hi - lo, 1.0)
        scaled = (P - lo[None, :, None]) / span[None, :, None]

        rows, cols = som.grid
        if ax is None:
            fig, ax = plt.subplots(figsize=figsize or (max(5, 1.1 * cols + 2.5), max(4, 1.1 * rows)))
        else:
            fig = ax.figure
        values = {'u_matrix': som.u_matrix, 'hits': lambda: som.hits_}.get(background)
        if background not in ('u_matrix', 'hits', None):
            raise ValueError(f"background must be 'u_matrix', 'hits' or None, got {background!r}")
        ax.add_collection(cls._cells(som, None if values is None else values(), cmap, alpha=0.35))

        width = 0.8 if som.topology == 'rectangular' else 0.7
        n_f = len(features)
        slot = width / n_f
        bars = []
        for (x, y), proto in zip(som.coordinates_, scaled):
            for k, j in enumerate(features):
                l, u = np.clip(proto[j], 0.0, 1.0)
                yy = y - width / 2 + k * slot + 0.15 * slot
                ax.plot([x - width / 2, x + width / 2], [yy + 0.35 * slot] * 2, color='0.6', lw=0.3)
                bars.append(Rectangle((x - width / 2 + width * l, yy), max(width * (u - l), 0.01), 0.7 * slot))
        ax.add_collection(PatchCollection(bars, facecolor=bar_color, edgecolor='none'))
        cls._frame(ax, som)
        ax.set_title(title)
        if legend:
            text = "In each cell, top to bottom:\n" + "\n".join(
                f"{names[j]}  [{lo[j]:.3g}, {hi[j]:.3g}]" for j in features)
            ax.text(1.02, 1.0, text, transform=ax.transAxes, va='top', ha='left', fontsize=8,
                    bbox=dict(boxstyle='round', facecolor='white', edgecolor='0.8'))
        return fig, ax

    @classmethod
    def visualize(cls, som=None, kind='u_matrix', **kwargs):
        """Dispatch to u_matrix (kind='u_matrix') or prototypes (kind='prototypes')."""
        if kind == 'u_matrix':
            return cls.u_matrix(som, **kwargs)
        if kind == 'prototypes':
            return cls.prototypes(som, **kwargs)
        raise ValueError(f"kind must be 'u_matrix' or 'prototypes', got {kind!r}")
