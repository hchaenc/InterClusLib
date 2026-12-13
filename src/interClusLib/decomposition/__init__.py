"""
Dimension reduction for interval data.

- IntervalPCA: principal component analysis by the centers or vertices method (Cazes et al., 1997);
  every sample is projected as a rectangle on the principal plane.
- distance_embedding: classical MDS, metric MDS (SMACOF) or t-SNE of an interval distance matrix.
"""

from .pca import IntervalPCA
from .embedding import distance_embedding, classical_mds, stress1

__all__ = ['IntervalPCA', 'distance_embedding', 'classical_mds', 'stress1']

# Old module names, still importable with a DeprecationWarning
from interClusLib._compat import deprecated_modules as _deprecated_modules  # noqa: E402

__getattr__ = _deprecated_modules(__name__, {
    'IntervalPCA': 'interClusLib.decomposition.pca',
})
