"""
Interval Clustering Algorithms

This package provides various clustering algorithms designed specifically for
interval-valued data. Interval data is structured as arrays with shape (n_samples, n_dims, 2),
where the last dimension represents the lower and upper bounds of each interval.

Available algorithms:
- IntervalKMeans: K-means clustering adapted for interval data
- IntervalFuzzyCMeans: Fuzzy C-means clustering for interval data
- IntervalAgglomerativeClustering: Agglomerative hierarchical clustering for interval data
- IntervalKMedoids: K-medoids (PAM) clustering, exact for any distance or similarity
- IntervalGaussianMixture: Gaussian model-based clustering on MidPoint / LogRange (Brito et al., 2015)
- IntervalSpectralClustering: spectral clustering from an interval similarity or distance
- IntervalSOM: batch self-organizing map (de Carvalho et al., 2016) and dissimilarity SOM
"""

from .kmeans import IntervalKMeans
from .fuzzy_cmeans import IntervalFuzzyCMeans
from .agglomerative import IntervalAgglomerativeClustering
from .kmedoids import IntervalKMedoids
from .gaussian_mixture import IntervalGaussianMixture
from .spectral import IntervalSpectralClustering
from .som import IntervalSOM
from .base import AbstractIntervalClustering

__all__ = [
    'IntervalKMeans',
    'IntervalFuzzyCMeans',
    'IntervalAgglomerativeClustering',
    'IntervalKMedoids',
    'IntervalGaussianMixture',
    'IntervalSpectralClustering',
    'IntervalSOM',
    'AbstractIntervalClustering'
]

# Old module names, still importable with a DeprecationWarning
from interClusLib._compat import deprecated_modules as _deprecated_modules  # noqa: E402

__getattr__ = _deprecated_modules(__name__, {
    'AbstractIntervalClustering': 'interClusLib.clustering.base',
    'IntervalKMeans': 'interClusLib.clustering.kmeans',
    'IntervalFuzzyCMeans': 'interClusLib.clustering.fuzzy_cmeans',
    'IntervalAgglomerativeClustering': 'interClusLib.clustering.agglomerative',
    'IntervalKMedoids': 'interClusLib.clustering.kmedoids',
    'IntervalGaussianMixture': 'interClusLib.clustering.gaussian_mixture',
    'IntervalSpectralClustering': 'interClusLib.clustering.spectral',
    'IntervalSOM': 'interClusLib.clustering.som',
})
